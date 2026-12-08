"""Installing the durable control schema into the shared control database.

There is no migration path. A database either carries exactly this schema
version *and* this structure, or it is refused: a legacy database, an unknown
version, a partial installation and a same-version database whose structure was
tampered with all fail, and nothing is ever rewritten in place.

Per ADR-0029 the durable tables live in the **same** control database as the
Session schema, so ``durable_runs.session_id`` can carry a real foreign key.
This module verifies that the Session authority is already present; it never
installs it, and this package never imports ``main_agent``. Ordering is the
composition root's job, exactly as it already is for the legacy package.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from control_plane.database import ControlDatabase
from durable_control.errors import SchemaVersionMismatch, SessionAuthorityMissing
from durable_control.model.evidence import digest_of
from durable_control.schema.ddl import DDL_STATEMENTS, TABLE_NAMES
from durable_control.persistence.session_authority import EVENTS_COLUMNS, EVENTS_TABLE
from durable_control.schema.indexes import INDEX_STATEMENTS
from durable_control.schema.triggers import REFERENCE_EVENTS_STUB, TRIGGER_STATEMENTS

#: Version 6 adds the Q23 human decision channel (``ddl.V6_DDL_STATEMENTS``);
#: version 7 rebuilds two tables for the Q24 remote-stop exit
#: (``ddl.V7_REBUILT_TABLES``); version 8 persists the first Worker heartbeat.
SCHEMA_VERSION = 8

#: The Session authority this schema's foreign key depends on.
SESSION_AUTHORITY_TABLE = "sessions"
SESSION_AUTHORITY_COLUMN = "session_id"


class InstallOutcome(StrEnum):
    """Distinguish creating a schema from verifying an existing one.

Example:
    install_durable_control_schema returns INSTALLED for the first installation and ALREADY_INSTALLED on the next call with the same structure."""

    INSTALLED = "INSTALLED"
    ALREADY_INSTALLED = "ALREADY_INSTALLED"


@dataclass(frozen=True, slots=True)
class InstallResult:
    """Report whether installation created or verified the durable schema.

Attributes:
    outcome: INSTALLED for newly created tables, or ALREADY_INSTALLED for a verified existing schema.
    schema_version: Exact SCHEMA_VERSION accepted or installed by this code.
    structural_fingerprint: Digest of this package's persisted tables, indexes, and triggers.

Example:
    After a fresh installation, the result is InstallResult(INSTALLED, 8, expected_structural_fingerprint()); repeating installation returns ALREADY_INSTALLED with the same version and fingerprint."""

    outcome: InstallOutcome
    schema_version: int
    structural_fingerprint: str


def open_database(path: str | Path) -> ControlDatabase:
    """Create a ControlDatabase handle and enable SQLite WAL mode.

Args:
    path: Filesystem path for the shared application control database.

Returns:
    ControlDatabase configured by the shared database abstraction for foreign keys, bounded busy waits, and immediate write transactions.

Example:
    The composition root opens its shared session/control database once, installs the Session schema first, then passes this handle to install_durable_control_schema."""
    database = ControlDatabase(path)
    connection = database.connect()
    try:
        connection.execute("PRAGMA journal_mode = WAL")
    finally:
        connection.close()
    return database


def install_durable_control_schema(
    database: ControlDatabase, *, now_us: int
) -> InstallResult:
    """Install the durable tables beside the existing Session schema, or verify that exact schema is already present.

Args:
    database: Shared ControlDatabase; its sessions table must already provide the referenced session_id authority.
    now_us: Unix-microsecond instant stored in the singleton durable meta row on first installation.

Returns:
    InstallResult with INSTALLED on creation or ALREADY_INSTALLED after zero-write verification.

Raises:
    SessionAuthorityMissing: The Session table or referenced column is absent.
    SchemaVersionMismatch: Existing durable tables are partial, from another version, or structurally modified.

Example:
    The composition root calls this after installing sessions; a second call leaves all durable rows unchanged and reports ALREADY_INSTALLED."""
    with database.transaction() as connection:
        return install_participant(connection, now_us=now_us)


def install_participant(connection: sqlite3.Connection, *, now_us: int) -> InstallResult:
    """Install or verify this schema in the transaction supplied by the caller.

Args:
    connection: Caller-owned SQLite transaction; this participant never opens, commits, rolls back, or uses executescript.
    now_us: Creation instant recorded in durable_runtime_meta when tables are first installed.

Returns:
    InstallResult describing a new installation or a verified existing schema.

Raises:
    SessionAuthorityMissing: The pre-existing sessions(session_id) authority is missing or incompatible.
    SchemaVersionMismatch: Any durable table is partially present, version differs, or structural fingerprint is not exact.

Example:
    A transaction wrapping the first install creates all durable tables, indexes, triggers, and the meta row atomically; the same transaction path on a complete schema performs only verification reads."""
    _require_session_authority(connection)
    present = _present_durable_tables(connection)
    if present:
        return _verify_existing(connection, present)
    _create_contract(connection, now_us=now_us)
    return InstallResult(
        outcome=InstallOutcome.INSTALLED,
        schema_version=SCHEMA_VERSION,
        structural_fingerprint=structural_fingerprint(connection),
    )


def _require_session_authority(connection: sqlite3.Connection) -> None:
    """Require the application's Session table before installing durable foreign keys.

Args:
    connection: Open transaction used to inspect sqlite_master and table columns.

Raises:
    SessionAuthorityMissing: The sessions table is absent or lacks SESSION_AUTHORITY_COLUMN.

Returns:
    None when sessions(session_id) exists; this package does not create or repair Session tables.

Example:
    Installing into an empty database fails before durable DDL is issued because the Session-owned sessions(session_id) authority is absent."""
    if SESSION_AUTHORITY_TABLE not in _existing_table_names(connection):
        raise SessionAuthorityMissing(
            f"{SESSION_AUTHORITY_TABLE!r} must be installed before the durable "
            "control schema; this package never installs it"
        )
    columns = {
        str(row["name"])
        for row in connection.execute(
            f"PRAGMA table_info({SESSION_AUTHORITY_TABLE})"
        ).fetchall()
    }
    if EVENTS_TABLE not in _existing_table_names(connection):
        raise SessionAuthorityMissing(
            f"{EVENTS_TABLE!r} must be installed before the durable control schema: "
            "turn origins are verified and the archive gate is installed on it"
        )
    event_columns = {
        str(row["name"])
        for row in connection.execute(f"PRAGMA table_info({EVENTS_TABLE})").fetchall()
    }
    if not EVENTS_COLUMNS <= event_columns:
        raise SessionAuthorityMissing(
            f"{EVENTS_TABLE!r} lacks {sorted(EVENTS_COLUMNS - event_columns)}; "
            "the Session schema is incompatible with this durable schema"
        )
    if SESSION_AUTHORITY_COLUMN not in columns:
        raise SessionAuthorityMissing(
            f"{SESSION_AUTHORITY_TABLE!r} has no {SESSION_AUTHORITY_COLUMN!r} column; "
            "the Session schema is incompatible with this durable schema"
        )


def _verify_existing(
    connection: sqlite3.Connection, present: set[str]
) -> InstallResult:
    """Verify a pre-existing durable installation without modifying it.

Args:
    connection: Caller-owned transaction used for schema/version reads.
    present: Existing subset of this package's durable table names.

Returns:
    InstallResult with ALREADY_INSTALLED when every expected table and the exact current structure are present.

Raises:
    SchemaVersionMismatch: Any expected table is missing, version differs, or table/index/trigger fingerprint changed.

Example:
    A database with all schema-version-8 tables and the expected archive trigger is accepted; deleting one durable index makes verification refuse it."""
    missing = sorted(set(TABLE_NAMES) - present)
    if missing:
        raise SchemaVersionMismatch(expected=SCHEMA_VERSION, found=None)
    found = read_schema_version(connection)
    if found != SCHEMA_VERSION:
        raise SchemaVersionMismatch(expected=SCHEMA_VERSION, found=found)
    fingerprint = structural_fingerprint(connection)
    expected = expected_structural_fingerprint()
    if fingerprint != expected:
        raise SchemaVersionMismatch(expected=SCHEMA_VERSION, found=found)
    return InstallResult(
        outcome=InstallOutcome.ALREADY_INSTALLED,
        schema_version=found,
        structural_fingerprint=fingerprint,
    )


def _create_contract(connection: sqlite3.Connection, *, now_us: int) -> None:
    """Execute all current durable DDL, indexes, triggers, and the singleton version row.

Args:
    connection: Caller-owned transaction in which the complete schema installation is atomic.
    now_us: Timestamp written to durable_runtime_meta.updated_at_us for its initial version row.

Returns:
    None. The caller later computes the installed structural fingerprint or rolls back the entire transaction.

Example:
    First installation writes SCHEMA_VERSION 8 only after creating the required tables, constraints, indexes, and archive-gate trigger in the same transaction."""
    for statement in DDL_STATEMENTS:
        connection.execute(statement)
    for statement in INDEX_STATEMENTS:
        connection.execute(statement)
    for statement in TRIGGER_STATEMENTS:
        connection.execute(statement)
    connection.execute(
        """
        INSERT INTO durable_runtime_meta(
            singleton_id, schema_version, activity_version, created_at_us, updated_at_us
        ) VALUES (1, ?, 0, ?, ?)
        """,
        (SCHEMA_VERSION, now_us, now_us),
    )


def _existing_table_names(connection: sqlite3.Connection) -> set[str]:
    """Read non-internal table names from sqlite_master.

Args:
    connection: Open SQLite connection to the shared control database.

Returns:
    Set of table names excluding SQLite's sqlite_* bookkeeping tables; application-owned Session and durable tables are both included.

Example:
    The installer sees sessions alongside durable_runs without treating unrelated business tables as durable-control objects."""
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return {str(row[0]) for row in rows}


def _present_durable_tables(connection: sqlite3.Connection) -> set[str]:
    """Return the installed subset of this package's declared durable tables.

Args:
    connection: Open SQLite connection to the shared database.

Returns:
    Set intersection of existing non-internal table names and TABLE_NAMES; other application tables do not affect installation classification.

Example:
    A database containing sessions and durable_runs but not the rest of TABLE_NAMES yields a non-empty partial set, so installation refuses rather than silently filling the partial schema."""
    return _existing_table_names(connection) & set(TABLE_NAMES)


def _reference_objects() -> dict[str, str]:
    """Return the cached canonical mapping for the current durable schema.

Returns:
    Mapping from this package's table, index, and trigger names to their CREATE SQL, reconstructed in an isolated in-memory database.

Example:
    The archive-trigger SQL is included with durable_runs so structural_fingerprint detects removal or alteration of the gate."""
    global _REFERENCE_OBJECTS
    if _REFERENCE_OBJECTS is None:
        _REFERENCE_OBJECTS = reference_objects_of(
            DDL_STATEMENTS, INDEX_STATEMENTS, TRIGGER_STATEMENTS
        )
    return _REFERENCE_OBJECTS


def reference_objects_of(
    ddl: tuple[str, ...], indexes: tuple[str, ...], triggers: tuple[str, ...]
) -> dict[str, str]:
    """Build and read back a canonical mapping of schema objects from ordered SQL statements.

Args:
    ddl: CREATE TABLE statements to install first.
    indexes: CREATE INDEX statements applied after tables.
    triggers: CREATE TRIGGER statements applied after indexes; references to the shared Session events table use the test stub and are excluded from the durable mapping.

Returns:
    Mapping from each created durable object name to SQLite's stored CREATE SQL, normalized by SQLite's in-memory schema parser.

Example:
    Upgrade checks use the frozen v6 DDL/index/trigger statements here to fingerprint the exact schema a database must have before migration."""
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    try:
        for statement in ddl:
            connection.execute(statement)
        for statement in indexes:
            connection.execute(statement)
        connection.execute(REFERENCE_EVENTS_STUB)
        for statement in triggers:
            connection.execute(statement)
        return {
            str(row["name"]): str(row["sql"])
            for row in connection.execute(
                """
                SELECT name, sql FROM sqlite_master
                 WHERE type IN ('table', 'index', 'trigger') AND sql IS NOT NULL
                """
            ).fetchall()
            if str(row["name"]) != EVENTS_TABLE
        }
    finally:
        connection.close()


def fingerprint_against(connection: sqlite3.Connection, reference: dict[str, str]) -> str:
    """Digest the definitions currently stored for names in a reference mapping.

Args:
    connection: Open connection whose sqlite_master definitions are measured.
    reference: Expected object-name-to-CREATE-SQL mapping; missing expected names are represented as empty definitions.

Returns:
    Stable digest over sorted expected object names and their stored SQL, so missing objects change the result.

Example:
    validate_schema_version compares this digest with the current reference; dropping the archive trigger changes the actual fingerprint."""
    stored = {
        str(row["name"]): str(row["sql"])
        for row in connection.execute(
            """
            SELECT name, sql FROM sqlite_master
             WHERE type IN ('table', 'index', 'trigger') AND sql IS NOT NULL
            """
        ).fetchall()
        if str(row["name"]) in reference
    }
    return _fingerprint_of({name: stored.get(name, "") for name in reference})


def fingerprint_of_reference(reference: dict[str, str]) -> str:
    """Compute the expected digest from a canonical schema-object mapping.

Args:
    reference: Mapping produced by reference_objects_of for one schema version.

Returns:
    Stable name-sorted digest of the reference object definitions.

Example:
    The offline upgrader compares fingerprint_against(connection, _v6_reference()) with fingerprint_of_reference(_v6_reference()) before it accepts a v6 source."""
    return _fingerprint_of(reference)


def _fingerprint_of(objects: dict[str, str]) -> str:
    """Digest a name-to-definition mapping in deterministic name order.

Args:
    objects: Mapping of SQLite object name to its canonical CREATE statement.

Returns:
    Digest string over newline-separated name::definition pairs sorted by name.

Example:
    _reference_objects feeds the durable_runs table, its indexes, and its triggers through this helper so dictionary insertion order cannot affect schema identity."""
    return digest_of(
        "\n".join(f"{name}::{objects[name]}" for name in sorted(objects))
    )


def structural_fingerprint(connection: sqlite3.Connection) -> str:
    """Measure the installed durable schema as SQLite currently stores it.

Args:
    connection: Open connection to the database being checked.

Returns:
    Digest over this package's expected object names and actual stored definitions; absent expected objects contribute an empty definition.

Example:
    After removing the session archive gate trigger, structural_fingerprint differs from expected_structural_fingerprint even if durable_runtime_meta still says version 8."""
    return fingerprint_against(connection, _reference_objects())


def expected_structural_fingerprint() -> str:
    """Return the expected current-schema digest derived from this code's DDL.

Returns:
    Stable digest over the current durable tables, indexes, and triggers.

Example:
    install_participant stores this value in InstallResult after creating the schema; validate_schema_version requires the persisted database to produce the same digest."""
    return _fingerprint_of(_reference_objects())


_REFERENCE_OBJECTS: dict[str, str] | None = None


def read_schema_version(connection: sqlite3.Connection) -> int | None:
    """Read the singleton durable schema version without changing the database.

Args:
    connection: Open SQLite connection to either a current, historical, or legacy database.

Returns:
    Stored integer version when durable_runtime_meta and singleton_id=1 exist; otherwise None when the table or singleton row is absent.

Example:
    A legacy database without durable_runtime_meta returns None; a current database installed by this package returns 8."""
    if "durable_runtime_meta" not in _existing_table_names(connection):
        return None
    row = connection.execute(
        "SELECT schema_version FROM durable_runtime_meta WHERE singleton_id = 1"
    ).fetchone()
    return None if row is None else int(row[0])


def validate_schema_version(connection: sqlite3.Connection) -> None:
    """Require the database version and structure to match this code exactly.

Args:
    connection: Open SQLite connection, including row access used by structural fingerprinting.

Raises:
    SchemaVersionMismatch: Stored version is missing/different or any expected table, index, or trigger definition differs.

Returns:
    None after both version and structural digest match; this function never migrates or repairs the database.

Example:
    DurableHost startup calls this before serving; a version-8 database missing the archive trigger is refused despite its version number."""
    found = read_schema_version(connection)
    if found != SCHEMA_VERSION:
        raise SchemaVersionMismatch(expected=SCHEMA_VERSION, found=found)
    if structural_fingerprint(connection) != expected_structural_fingerprint():
        raise SchemaVersionMismatch(expected=SCHEMA_VERSION, found=found)


def require_installed(database: ControlDatabase) -> None:
    """Verify an installed durable schema using a connection opened and closed by this helper.

Args:
    database: ControlDatabase handle for the shared application database.

Raises:
    SchemaVersionMismatch: Schema version or structural fingerprint does not match this code.

Returns:
    None after validation; the temporary connection is closed even when validation raises.

Example:
    DurableHost construction calls require_installed before starting its Driver, so an outdated or tampered database never begins serving work."""
    connection = database.connect()
    try:
        validate_schema_version(connection)
    finally:
        connection.close()
