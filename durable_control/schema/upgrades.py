"""Offline schema steps from versions 5, 6 and 7 to version 8.

Everything else in this package refuses to rewrite a database. These steps are
the single exception, and only the application's offline upgrade tool may call
them — never an ordinary startup, which refuses an older database.

Version 5 → 6 is additive: two audit tables, two nullable columns, two indexes,
the Q23 triggers and a replaced archive gate.

Version 6 → 7 rebuilds ``durable_runs`` and ``durable_reconciliations``: both
gained enum members, and SQLite cannot change a ``CHECK``. Each table is copied
aside, dropped, recreated from exactly the statement a fresh installation runs,
and copied back — a rename would rewrite the stored ``CREATE`` text and break the
fingerprint comparison. Dropping a table that other tables reference with
``ON DELETE RESTRICT`` needs ``foreign_keys = OFF``, which SQLite only honours
outside a transaction, so the caller must switch it off before ``BEGIN`` and this
module verifies that it did. Before anything is rebuilt, every version-6
``REMOTE_CONFIRMABLE`` Run refuses the upgrade (S19): none of them has the policy
window version 7 requires.

Version 7 → 8 rebuilds Attempts to persist first Worker heartbeat evidence.
All steps run inside the caller's transaction, never use ``executescript``, and
verify their result before returning; on any mismatch the caller rolls back.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass

from durable_control.errors import DurableControlError, SchemaVersionMismatch
from durable_control.model.evidence import digest_of
from durable_control.persistence.queries import lookups
from durable_control.schema.bootstrap import (
    SCHEMA_VERSION,
    expected_structural_fingerprint,
    fingerprint_against,
    fingerprint_of_reference,
    read_schema_version,
    reference_objects_of,
    structural_fingerprint,
)
from durable_control.schema.ddl import (
    BASE_DDL_STATEMENTS, V6_DDL_STATEMENTS,
    V7_DDL_STATEMENTS, V7_REBUILT_TABLES, V8_REBUILT_TABLES,
)
from durable_control.schema.indexes import (
    BASE_INDEX_STATEMENTS,
    INDEX_STATEMENTS,
    V6_INDEX_STATEMENTS,
)
from durable_control.schema.triggers import (
    TRIGGER_STATEMENTS,
    V5_TRIGGER_STATEMENTS,
    V6_REPLACED_TRIGGERS,
    V6_TRIGGER_STATEMENTS,
)

#: The versions these steps upgrade from.
UPGRADABLE_FROM: frozenset[int] = frozenset({5, 6, 7})

#: The statements that turn a version-5 database into a version-6 one.
UPGRADE_FROM_V5: tuple[str, ...] = (
    *V6_DDL_STATEMENTS,
    *V6_INDEX_STATEMENTS,
    *(f"DROP TRIGGER {name}" for name in V6_REPLACED_TRIGGERS),
    *V6_TRIGGER_STATEMENTS,
)

#: Temporary table names used while a table is rebuilt. Never left behind: the
#: whole step is one transaction.
_COPY_PREFIX = "q24_upgrade_copy_"


class UpgradeRefusedByContent(DurableControlError):
    """The historical rows cannot be represented safely by the target schema.

Example:
    upgrade_participant raises this when a version-5 or version-6 database contains a REMOTE_CONFIRMABLE Run, because version 7 has no policy window for that Run."""


class UpgradeNeedsForeignKeysOff(DurableControlError):
    """The upgrade caller did not disable SQLite foreign-key enforcement before beginning its write transaction.

Example:
    upgrade_participant raises this when PRAGMA foreign_keys is still 1; the caller must set it to 0 before BEGIN and recheck foreign keys afterward."""


@dataclass(frozen=True, slots=True)
class UpgradeFindings:
    """Findings read from historical rows before the version-7 upgrade.

Attributes:
    remote_confirmable_runs: Sorted tuple of (run_id, stage) pairs for Runs whose cancellation capability is REMOTE_CONFIRMABLE; any pair makes refuses true.
    effect_closed_remote_doubts: Sorted reconciliation IDs for resolved REMOTE_UNCONFIRMED records closed with an EFFECT_* answer; report-only historical context.
    unregistered_cancel_losses: Sorted attempt IDs for cancelled Runs whose post-T2 worker loss has effect-capable semantics but no reconciliation row; report-only because the evidence is no longer available.

Example:
    UpgradeFindings((("run-novel7-ch12", "READY"),), ("recon-invoice-12",), ("attempt-ch12-a1",)) records one refusing Run and two report-only findings."""

    remote_confirmable_runs: tuple[tuple[str, str], ...]
    effect_closed_remote_doubts: tuple[str, ...]
    unregistered_cancel_losses: tuple[str, ...]

    @property
    def refuses(self) -> bool:
        """Whether any historical Run prevents the version-7 upgrade.

Returns:
    True when remote_confirmable_runs is non-empty; otherwise False. The two report-only finding tuples do not refuse the upgrade.

Example:
    UpgradeFindings((("run-novel7-ch12", "READY"),), (), ()).refuses is True, so upgrade_participant raises UpgradeRefusedByContent."""
        return bool(self.remote_confirmable_runs)


_V5_REFERENCE: dict[str, str] | None = None
_V6_REFERENCE: dict[str, str] | None = None
_V7_REFERENCE: dict[str, str] | None = None


def _v5_reference() -> dict[str, str]:
    """Return the cached schema-object reference for version 5.

Returns:
    Mapping from SQLite object name to its canonical CREATE statement, built once from the frozen base DDL/indexes and version-5 triggers.

Example:
    _v5_reference()["durable_runs"] is the CREATE statement used to fingerprint the version-5 durable_runs table."""
    global _V5_REFERENCE
    if _V5_REFERENCE is None:
        _V5_REFERENCE = reference_objects_of(
            BASE_DDL_STATEMENTS, BASE_INDEX_STATEMENTS, V5_TRIGGER_STATEMENTS
        )
    return _V5_REFERENCE


def _v6_reference() -> dict[str, str]:
    """Return the cached schema-object reference for version 6.

Returns:
    Mapping from object name to canonical CREATE statement, including the version-6 DDL/index additions and triggers.

Example:
    _v6_reference()["durable_runs"] lets is_upgradable compare the installed table against the frozen version-6 schema."""
    global _V6_REFERENCE
    if _V6_REFERENCE is None:
        _V6_REFERENCE = reference_objects_of(
            BASE_DDL_STATEMENTS + V6_DDL_STATEMENTS,
            BASE_INDEX_STATEMENTS + V6_INDEX_STATEMENTS,
            V6_TRIGGER_STATEMENTS,
        )
    return _V6_REFERENCE


def _v7_reference() -> dict[str, str]:
    """Return the cached frozen schema-object reference for version 7.

Returns:
    Mapping from object name to canonical CREATE statement; the mapping is built from version-7 DDL, indexes, and triggers.

Example:
    _v7_reference()["durable_runs"] is compared with sqlite_master when checking an untampered version-7 database."""
    global _V7_REFERENCE
    if _V7_REFERENCE is None:
        _V7_REFERENCE = reference_objects_of(
            V7_DDL_STATEMENTS, INDEX_STATEMENTS, TRIGGER_STATEMENTS
        )
    return _V7_REFERENCE


def _reference_of(version: int) -> dict[str, str]:
    """Select the canonical object mapping for a supported historical schema version.

Args:
    version: Historical version number; only 5, 6, and 7 have frozen references.

Returns:
    Mapping of object names to CREATE statements from the matching version reference.

Raises:
    KeyError: The version is not 5, 6, or 7.

Example:
    _reference_of(6)["durable_runs"] returns the expected CREATE statement for a version-6 durable_runs table."""
    return {5: _v5_reference, 6: _v6_reference, 7: _v7_reference}[version]()


def _later_objects(connection: sqlite3.Connection, version: int) -> set[str]:
    """Find installed schema objects that belong to a later known version than the version claimed by the database.

Args:
    connection: Open SQLite connection used to read sqlite_master.
    version: Claimed historical schema version with a frozen reference.

Returns:
    Set of later-version table, index, or trigger names that are actually present; unrelated unknown names are not included.

Example:
    For a database claiming version 5 but already containing a version-6 trigger, this returns that trigger name so is_upgradable rejects the mixed schema."""
    later = (set(_v6_reference()) | set(_v7_reference()) | set(reference_objects_of_current())) - set(
        _reference_of(version)
    )
    present = {
        str(row[0])
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'index', 'trigger')"
        ).fetchall()
    }
    return later & present


_CURRENT_REFERENCE: dict[str, str] | None = None


def reference_objects_of_current() -> dict[str, str]:
    """Return the cached current-schema mapping used by upgrade integrity checks.

Returns:
    Mapping from current table, index, and trigger names to their canonical CREATE statements.

Example:
    reference_objects_of_current()["durable_runs"] supplies the current table definition used to detect a later object in a claimed version-5 database."""
    global _CURRENT_REFERENCE
    if _CURRENT_REFERENCE is None:
        from durable_control.schema.ddl import DDL_STATEMENTS

        _CURRENT_REFERENCE = reference_objects_of(
            DDL_STATEMENTS, INDEX_STATEMENTS, TRIGGER_STATEMENTS
        )
    return _CURRENT_REFERENCE


def is_upgradable(connection: sqlite3.Connection) -> bool:
    """Check that an open database is an untampered version-5, 6, or 7 installation.

Args:
    connection: Open SQLite connection; sqlite_master must be readable.

Returns:
    True only when the stored version is in UPGRADABLE_FROM, the schema fingerprint matches that version's frozen reference, and no later-version object is present; otherwise False.

Example:
    A pristine version-6 database returns True, while the same database with a manually added version-7 trigger returns False."""
    version = read_schema_version(connection)
    if version not in UPGRADABLE_FROM:
        return False
    reference = _reference_of(version)
    if fingerprint_against(connection, reference) != fingerprint_of_reference(reference):
        return False
    return not _later_objects(connection, version)


def pre_r16_faults(connection: sqlite3.Connection) -> tuple[str, ...]:
    """Return run IDs that have a retry arrangement forbidden by the R16 recovery contract.

Args:
    connection: Open connection to a pre-R16 durable-control database.

Returns:
    Sorted tuple of subject Run IDs whose source Handler reported an uncertain effect in a retry arrangement; empty when no such arrangements exist.

Example:
    A pre-R16 retry for run-novel7-ch12 with a reported uncertain effect yields ("run-novel7-ch12",), allowing the offline upgrade tool to refuse instead of rewriting lifecycle rows."""
    return tuple(
        subject.subject for subject in lookups.reported_effect_retry_arrangements(connection)
    )


def upgrade_findings(connection: sqlite3.Connection) -> UpgradeFindings:
    """Collect historical findings relevant to the version-7 migration without changing rows.

Args:
    connection: Open connection to a version-5 or version-6 database; queries use columns shared by those versions. For version 7 or later, no historical findings are returned.

Returns:
    UpgradeFindings containing sorted remote-confirmable Run pairs, resolved remote-doubt reconciliation IDs, and unregistered cancellation-loss attempt IDs.

Example:
    When run-novel7-ch12 is REMOTE_CONFIRMABLE at READY, the result includes (("run-novel7-ch12", "READY"),) and refuses is true; a version-7 connection returns three empty tuples."""
    version = read_schema_version(connection)
    if version is not None and version >= 7:
        return UpgradeFindings((), (), ())
    confirmable = tuple(
        (str(row[0]), str(row[1]))
        for row in connection.execute(
            """
            SELECT run_id, stage FROM durable_runs
             WHERE cap_cancellation = 'REMOTE_CONFIRMABLE'
             ORDER BY run_id
            """
        ).fetchall()
    )
    effect_closed = tuple(
        str(row[0])
        for row in connection.execute(
            """
            SELECT reconciliation_id FROM durable_reconciliations
             WHERE reason_code = 'REMOTE_UNCONFIRMED' AND state = 'RESOLVED'
               AND resolution_kind LIKE 'EFFECT_%'
             ORDER BY reconciliation_id
            """
        ).fetchall()
    )
    unregistered = tuple(
        str(row[0])
        for row in connection.execute(
            """
            SELECT a.attempt_id
              FROM durable_attempts AS a
              JOIN durable_runs AS u ON u.run_id = a.run_id
             WHERE u.verdict = 'CANCELLED'
               AND a.started_at_us IS NOT NULL
               AND a.seal_reason IN ('WORKER_EXITED_WITHOUT_OUTCOME', 'LEASE_EXPIRED',
                                     'CONTAINMENT_LOST', 'FORCED_CANCEL')
               AND (u.cap_effect_kind <> 'NONE'
                    OR u.cap_cancellation IN ('REMOTE_CONFIRMABLE', 'BEST_EFFORT'))
               AND NOT EXISTS (SELECT 1 FROM durable_reconciliations AS r
                                WHERE r.source_attempt_id = a.attempt_id)
             ORDER BY a.attempt_id
            """
        ).fetchall()
    )
    return UpgradeFindings(confirmable, effect_closed, unregistered)


def upgrade_participant(connection: sqlite3.Connection, *, now_us: int) -> UpgradeFindings:
    """Upgrade a pristine version-5, 6, or 7 schema through version 8 inside the caller's transaction.

Args:
    connection: Caller-owned connection already inside a write transaction, with PRAGMA foreign_keys set to 0 before BEGIN.
    now_us: Timestamp written to durable_runtime_meta.updated_at_us at each version advance.

Returns:
    UpgradeFindings read before rebuilding version-5 or version-6 databases. A version-7 database returns empty finding tuples.

Raises:
    SchemaVersionMismatch: The starting schema is not an untampered supported version, an intermediate fingerprint differs, or final verification fails.
    UpgradeNeedsForeignKeysOff: Foreign-key enforcement was not disabled before the transaction.
    UpgradeRefusedByContent: A historical REMOTE_CONFIRMABLE Run has no safe target policy window.

Example:
    The offline ``upgrade_v2.upgrade`` runner calls this inside its locked transaction. For a version-7 database it receives ``UpgradeFindings((), (), ())`` after the version-8 fingerprint and integrity checks pass; it commits only after the participant returns."""
    found = read_schema_version(connection)
    if not is_upgradable(connection):
        raise SchemaVersionMismatch(expected=SCHEMA_VERSION, found=found)
    if int(connection.execute("PRAGMA foreign_keys").fetchone()[0]) != 0:
        raise UpgradeNeedsForeignKeysOff(
            "switch PRAGMA foreign_keys off before the upgrade transaction begins"
        )
    findings = upgrade_findings(connection) if found in (5, 6) else UpgradeFindings((), (), ())
    if findings.refuses:
        raise UpgradeRefusedByContent(
            "REMOTE_CONFIRMABLE runs have no policy window and cannot be carried to "
            "version 7: " + ", ".join(f"{run} ({stage})" for run, stage in findings.remote_confirmable_runs)
        )
    if found == 5:
        for statement in UPGRADE_FROM_V5:
            connection.execute(statement)
        _set_version(connection, from_version=5, to_version=6, now_us=now_us)
        reference = _v6_reference()
        if fingerprint_against(connection, reference) != fingerprint_of_reference(reference):
            raise SchemaVersionMismatch(expected=6, found=5)
    if found in (5, 6):
        _upgrade_v6_to_v7(connection)
        _set_version(connection, from_version=6, to_version=7, now_us=now_us)
        reference = _v7_reference()
        if fingerprint_against(connection, reference) != fingerprint_of_reference(reference):
            raise SchemaVersionMismatch(expected=7, found=6)
    _upgrade_v7_to_v8(connection)
    _set_version(connection, from_version=7, to_version=SCHEMA_VERSION, now_us=now_us)
    _verify_current(connection)
    return findings


def _upgrade_v7_to_v8(connection: sqlite3.Connection) -> None:
    """Rebuild durable_attempts so first-heartbeat evidence is nullable, preserving every historical row.

Args:
    connection: Caller-owned migration transaction; this function does not commit or roll back.

Raises:
    SchemaVersionMismatch: The copied version-7 columns differ after rebuilding; the outer migration transaction must roll back.

Returns:
    None. Existing heartbeat values, including NULL for historical rows, are preserved; current indexes and triggers are installed after rebuilding.

Example:
    When migrating a version-7 database, an old RUNNING attempt with no persisted heartbeat keeps NULL rather than receiving an invented timestamp."""
    for name in _trigger_names(TRIGGER_STATEMENTS):
        connection.execute(f"DROP TRIGGER {name}")
    columns = _columns(connection, "durable_attempts")
    before = _rows_digest(connection, "durable_attempts", columns)
    _rebuild(connection, "durable_attempts", V8_REBUILT_TABLES["durable_attempts"], columns)
    if _rows_digest(connection, "durable_attempts", columns) != before:
        raise SchemaVersionMismatch(expected=8, found=7)
    present = _object_names(connection, "index")
    for statement in INDEX_STATEMENTS:
        if _created_name(statement) not in present:
            connection.execute(statement)
    for statement in TRIGGER_STATEMENTS:
        connection.execute(statement)


def _upgrade_v6_to_v7(connection: sqlite3.Connection) -> None:
    """Rebuild the version-7 tables and install its indexes and triggers in the caller's transaction.

Args:
    connection: Caller-owned migration transaction.

Raises:
    SchemaVersionMismatch: A rebuilt table's version-6 column digest changed, causing the enclosing migration to abort.

Returns:
    None. The function drops version-6 triggers, rebuilds the declared version-7 tables, and installs the target indexes and triggers.

Example:
    During version-6 migration, durable_runs and durable_attempts retain their shared-column rows while gaining version-7 constraints and policy fields."""
    for name in _trigger_names(V6_TRIGGER_STATEMENTS):
        connection.execute(f"DROP TRIGGER {name}")
    for table, statement in V7_REBUILT_TABLES.items():
        columns = _columns(connection, table)
        before = _rows_digest(connection, table, columns)
        _rebuild(connection, table, statement, columns)
        if _rows_digest(connection, table, columns) != before:
            raise SchemaVersionMismatch(expected=SCHEMA_VERSION, found=6)
    present = _object_names(connection, "index")
    for statement in INDEX_STATEMENTS:
        if _created_name(statement) not in present:
            connection.execute(statement)
    for statement in TRIGGER_STATEMENTS:
        connection.execute(statement)


def _rebuild(
    connection: sqlite3.Connection, table: str, statement: str, columns: tuple[str, ...]
) -> None:
    """Replace one table definition while copying its selected existing columns through a temporary table.

Args:
    connection: Caller-owned transaction in which the schema replacement is atomic.
    table: Existing SQLite table to replace, such as durable_attempts.
    statement: Target CREATE TABLE statement for that same table.
    columns: Existing column names retained by both schemas, in declaration order.

Returns:
    None. New target columns use their declared defaults; the q24_upgrade_copy_ temporary table is dropped before return.

Example:
    _rebuild(connection, "durable_attempts", V8_REBUILT_TABLES["durable_attempts"], _columns(connection, "durable_attempts")) preserves version-7 attempt values while adding nullable heartbeat evidence."""
    listed = ", ".join(columns)
    copy = f"{_COPY_PREFIX}{table}"
    connection.execute(f"CREATE TABLE {copy} AS SELECT {listed} FROM {table}")
    connection.execute(f"DROP TABLE {table}")
    connection.execute(statement)
    connection.execute(f"INSERT INTO {table} ({listed}) SELECT {listed} FROM {copy}")
    connection.execute(f"DROP TABLE {copy}")


def _columns(connection: sqlite3.Connection, table: str) -> tuple[str, ...]:
    """Read a table's declared column names in SQLite declaration order.

Args:
    connection: Open SQLite connection with the table installed.
    table: Table name passed to PRAGMA table_info.

Returns:
    Tuple of column-name strings; an empty tuple is returned when SQLite reports no columns for the requested name.

Example:
    _columns(connection, "durable_attempts") returns the exact old-column sequence used by _rebuild and _rows_digest during migration."""
    return tuple(str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})"))


def _rows_digest(connection: sqlite3.Connection, table: str, columns: tuple[str, ...]) -> str:
    """Compute a stable digest of selected table rows in primary-key order.

Args:
    connection: Open SQLite connection.
    table: Table to read.
    columns: Non-empty ordered column tuple; its first name is used as the sort key.

Returns:
    Digest string over the JSON-serialized selected rows, including the row count through the serialized list.

Example:
    The migration records _rows_digest(connection, "durable_attempts", old_columns) before rebuilding and compares it afterward to detect any loss or alteration of retained values."""
    rows = connection.execute(
        f"SELECT {', '.join(columns)} FROM {table} ORDER BY {columns[0]}"
    ).fetchall()
    return digest_of(json.dumps([list(row) for row in rows], sort_keys=True, default=str))


def _object_names(connection: sqlite3.Connection, kind: str) -> set[str]:
    """Read installed SQLite object names for one sqlite_master object kind.

Args:
    connection: Open SQLite connection.
    kind: sqlite_master type value used by the migration, normally table, index, or trigger.

Returns:
    Set of names reported for that kind.

Example:
    After dropping version-6 triggers, _object_names(connection, "index") lets the upgrader skip index statements whose names already exist."""
    return {
        str(row[0])
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type = ?", (kind,))
    }


_CREATED = re.compile(r"CREATE\s+(?:UNIQUE\s+)?(?:TABLE|INDEX|TRIGGER)\s+(\w+)", re.IGNORECASE)


def _created_name(statement: str) -> str:
    """Extract the object name from a CREATE TABLE, CREATE INDEX, or CREATE TRIGGER statement.

Args:
    statement: SQL CREATE statement whose object name is required.

Returns:
    Name captured after CREATE, including optional UNIQUE for indexes.

Raises:
    ValueError: The input does not match the supported CREATE statement prefix.

Example:
    _created_name("CREATE TRIGGER archive_gate BEFORE INSERT ON session_events BEGIN SELECT RAISE(ABORT, 'blocked'); END") returns "archive_gate"."""
    match = _CREATED.search(statement)
    if match is None:
        raise ValueError(f"not a CREATE statement: {statement[:60]!r}")
    return match.group(1)


def _trigger_names(statements: tuple[str, ...]) -> tuple[str, ...]:
    """Extract trigger names from a sequence of CREATE TRIGGER statements, preserving statement order.

Args:
    statements: Tuple of CREATE TRIGGER SQL definitions.

Returns:
    Tuple of trigger-name strings corresponding to the input statements.

Raises:
    ValueError: Any statement does not contain a supported CREATE object name.

Example:
    _trigger_names(V6_TRIGGER_STATEMENTS) supplies the names the v6-to-v7 migration drops before rebuilding tables."""
    return tuple(_created_name(statement) for statement in statements)


def _set_version(
    connection: sqlite3.Connection, *, from_version: int, to_version: int, now_us: int
) -> None:
    """Compare-and-set the schema version and update its migration timestamp.

Args:
    connection: Caller-owned migration transaction.
    from_version: Version the singleton meta row must currently contain.
    to_version: Version recorded when the compare-and-set succeeds.
    now_us: Timestamp stored in updated_at_us.

Raises:
    SchemaVersionMismatch: The update did not affect exactly the singleton row at from_version.

Returns:
    None. The caller retains transaction ownership and decides whether the version advance commits.

Example:
    After applying V5-to-V6 statements, _set_version(connection, from_version=5, to_version=6, now_us=1_800_000_000_000_000) records the intermediate version before its fingerprint check."""
    cursor = connection.execute(
        """
        UPDATE durable_runtime_meta
           SET schema_version = ?, updated_at_us = ?
         WHERE singleton_id = 1 AND schema_version = ?
        """,
        (to_version, now_us, from_version),
    )
    if cursor.rowcount != 1:
        raise SchemaVersionMismatch(expected=from_version, found=read_schema_version(connection))


def _verify_current(connection: sqlite3.Connection) -> None:
    """Verify the completed migration before the caller commits its transaction.

Args:
    connection: Caller-owned connection still inside the migration transaction.

Raises:
    SchemaVersionMismatch: Foreign-key check, integrity check, temporary-copy check, structural fingerprint, or schema-version check fails.

Returns:
    None when the database passes every current-schema check.

Example:
    upgrade_participant calls this after recording SCHEMA_VERSION; a leftover q24_upgrade_copy_ table or FK violation prevents the caller from committing."""
    if connection.execute("PRAGMA foreign_key_check").fetchall():
        raise SchemaVersionMismatch(expected=SCHEMA_VERSION, found=6)
    if str(connection.execute("PRAGMA integrity_check").fetchone()[0]) != "ok":
        raise SchemaVersionMismatch(expected=SCHEMA_VERSION, found=6)
    if any(name.startswith(_COPY_PREFIX) for name in _object_names(connection, "table")):
        raise SchemaVersionMismatch(expected=SCHEMA_VERSION, found=6)
    if structural_fingerprint(connection) != expected_structural_fingerprint():
        raise SchemaVersionMismatch(expected=SCHEMA_VERSION, found=6)
    if read_schema_version(connection) != SCHEMA_VERSION:
        raise SchemaVersionMismatch(
            expected=SCHEMA_VERSION, found=read_schema_version(connection)
        )


__all__ = [
    "UPGRADABLE_FROM",
    "UPGRADE_FROM_V5",
    "UpgradeFindings",
    "UpgradeNeedsForeignKeysOff",
    "UpgradeRefusedByContent",
    "is_upgradable",
    "pre_r16_faults",
    "upgrade_findings",
    "upgrade_participant",
]
