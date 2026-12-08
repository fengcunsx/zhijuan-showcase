"""Which kind of workspace database this is, decided before anything opens it for writing.

Constructing ``SessionStore`` already writes to a database — it switches the
journal mode to WAL and runs the Session DDL — and so does every later
initialisation. A database the v2 path must refuse therefore has to be
recognised first, reading only (phase-6 pre-check A.1, ruling D1). The rules are
evaluated in order and the first that matches decides; together they are
exhaustive, and anything they cannot place is refused as partial or unknown.

Only two kinds may start: a new database, which is the one situation where
production startup performs a first write, and a complete v2 database. A
session-only database and a legacy durable database are refused with the
retirement tool as their remedy; nothing here ever repairs or migrates.

Reading is done through a ``mode=ro`` URI. A missing file is never created. On a
WAL database SQLite still creates the ``-shm`` and ``-wal`` side files for a
read-only reader and leaves them behind; they do not change the logical
content, which is what acceptance compares.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from durable_control.schema.classify import DurableSchemaState, inspect_durable_schema
from main_agent.durable_v2.legacy_schema import LEGACY_REQUIRED_COLUMNS, LEGACY_TABLES
from main_agent.persistence.retirement_audit import RETIREMENT_AUDIT_DDL, RETIREMENT_AUDIT_TABLE
from main_agent.persistence.schema import RUN_CONTINUATION_SCHEMA_SQL, SESSION_SCHEMA_SQL
from main_agent.persistence.agent_journal import JOURNAL_SCHEMA_SQL
from main_agent.persistence.mailbox import MAILBOX_SCHEMA_SQL


class DatabaseKind(StrEnum):
    """Classify the on-disk workspace before startup opens any writable connection.

    ``NEW`` and ``V2_COMPLETE`` are startable. Session-only, legacy durable, outdated v2, and unknown files are refused and point to an explicit offline remedy; classification never repairs or upgrades the file.

    Example:
        ``classification = classify_workspace_database(workspace_db)`` returns kind ``V2_COMPLETE`` for a current workspace database and ``require_startable(workspace_db)`` permits startup."""

    NEW = "NEW"
    SESSION_ONLY = "SESSION_ONLY"
    LEGACY_DURABLE = "LEGACY_DURABLE"
    V2_COMPLETE = "V2_COMPLETE"
    #: A v2 database at an earlier, upgradable schema version (Q23 R14). Startup
    #: refuses it; the offline upgrade tool brings it to the current version.
    V2_OUTDATED = "V2_OUTDATED"
    UNKNOWN = "UNKNOWN"


#: What each refused kind should do instead.
_REMEDIES = {
    DatabaseKind.SESSION_ONLY: (
        "install the v2 schema with the retirement tool in install-only mode "
        "(python -m main_agent.durable_v2.retire_legacy <workspace> --install-only), "
        "which takes and verifies a backup first"
    ),
    DatabaseKind.LEGACY_DURABLE: (
        "retire the legacy durable tables with the retirement tool "
        "(python -m main_agent.durable_v2.retire_legacy <workspace> --report, then --retire); "
        "unfinished legacy Runs are not migrated"
    ),
    DatabaseKind.V2_OUTDATED: (
        "upgrade it offline with the upgrade tool "
        "(python -m main_agent.durable_v2.upgrade_v2 <workspace> --report, then --upgrade "
        "--no-other-process), which takes and verifies a backup first; startup never "
        "upgrades a database implicitly"
    ),
    DatabaseKind.UNKNOWN: (
        "inspect the listed mismatches; this database is neither repaired nor migrated"
    ),
}


@dataclass(frozen=True, slots=True)
class Classification:
    """Report a resolved workspace database path, its structural kind, and any reasons for refusal.

    Args:
        path: Resolved filesystem path inspected read-only.
        kind: First matching DatabaseKind classification.
        reasons: Ordered structural mismatches or migration details; empty for recognized startable or session-only schemas.

    Attributes:
        ``may_start`` is true only for NEW and V2_COMPLETE. ``remedy`` is empty for those kinds and otherwise gives the corresponding offline repair/retirement command.

    Example:
        A pre-v2 workspace with session tables is represented as ``Classification(path=Path("story/.state/agent.sqlite3"), kind=DatabaseKind.SESSION_ONLY)``; its remedy directs the operator to retirement-tool install-only mode."""

    path: Path
    kind: DatabaseKind
    reasons: tuple[str, ...] = ()

    @property
    def may_start(self) -> bool:
        """Whether normal v2 startup is allowed to open this classified database for writing.

        Returns:
            ``True`` only for ``DatabaseKind.NEW`` and ``DatabaseKind.V2_COMPLETE``; every refused or unknown kind returns ``False``.

        Example:
            A classification for the current chapter workspace with kind ``V2_COMPLETE`` has ``may_start is True``; a ``SESSION_ONLY`` classification has ``False``."""
        return self.kind in (DatabaseKind.NEW, DatabaseKind.V2_COMPLETE)

    @property
    def remedy(self) -> str:
        """Return the offline action recommended for this database kind.

        Returns:
            An operator-facing command/instruction for SESSION_ONLY, LEGACY_DURABLE, V2_OUTDATED, or UNKNOWN; the empty string for NEW and V2_COMPLETE.

        Example:
            A ``SESSION_ONLY`` classification's remedy names ``retire_legacy --install-only`` and its verified-backup requirement; a current ``V2_COMPLETE`` classification returns ``""``."""
        return _REMEDIES.get(self.kind, "")


class WorkspaceDatabaseRefused(RuntimeError):
    """Signal that startup refused a database before opening it for writes.

    Args:
        classification: Read-only structural classification, including why the database is not startable and the recommended offline remedy.

    Attributes:
        ``classification`` retains the exact object so callers can inspect its kind, reasons, and remedy.

    Example:
        When the preflight sees legacy durable tables, it raises ``WorkspaceDatabaseRefused(classification)`` with kind ``LEGACY_DURABLE``; no startup write or implicit migration has occurred."""

    def __init__(self, classification: Classification) -> None:
        """Format the preflight refusal and retain its structural evidence.

        Args:
            classification: Non-startable database classification produced before writable startup initialization.

        Returns:
            None; initializes the RuntimeError message and ``classification`` attribute.

        Example:
            A legacy-durable classification with reason ``"unfinished durable Runs"`` yields an error message including the retirement remedy, and remains available as ``error.classification``."""
        detail = "; ".join(classification.reasons) or "no detail"
        super().__init__(
            f"{classification.path} is a {classification.kind} database ({detail}); "
            f"{classification.remedy}"
        )
        self.classification = classification


@lru_cache(maxsize=1)
def _reference_columns() -> dict[str, frozenset[str]]:
    """Build the expected table-to-column map by executing the shipped Session, continuation, and retirement-audit DDL in memory.

    Returns:
        Mapping from each non-internal table name to a frozenset of its declared column names. This is a code-owned schema reference and does not read or modify a workspace file.

    Example:
        ``columns = _reference_columns()`` includes ``"sessions"`` and the ``"current_revision"`` column used by preflight checks."""
    connection = sqlite3.connect(":memory:")
    try:
        connection.executescript(SESSION_SCHEMA_SQL)
        connection.executescript(RUN_CONTINUATION_SCHEMA_SQL)
        connection.executescript(JOURNAL_SCHEMA_SQL)
        connection.executescript(MAILBOX_SCHEMA_SQL)
        connection.execute(RETIREMENT_AUDIT_DDL)
        return {
            str(name): frozenset(
                str(row[1]) for row in connection.execute(f"PRAGMA table_info({name})")
            )
            for (name,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
    finally:
        connection.close()


#: The Session tables every non-new database must have.
SESSION_TABLES: tuple[str, ...] = ("sessions", "session_events", "session_snapshots", "trace_events")
#: The continuation tables: installed together, lazily, so present in full or not at all.
CONTINUATION_TABLES: tuple[str, ...] = (
    "agent_run_checkpoints",
    "runtime_suspensions",
    "tool_execution_journal",
)
JOURNAL_TABLES: tuple[str, ...] = ("agent_records", "agent_batches")


def classify_workspace_database(path: str | Path) -> Classification:
    """Classify a workspace SQLite path without creating, upgrading, or writing to it.

    Args:
        path: Workspace database path as a string or Path; a missing or zero-length file classifies as NEW.

    Returns:
        Classification with resolved path, first matching DatabaseKind, and ordered structural reasons when refused.

    Example:
        ``classification = classify_workspace_database(Path("story/.state/agent.sqlite3"))`` reports V2_COMPLETE for a current schema-7 workspace; a nonempty unrecognized file reports UNKNOWN with its inspection reason."""
    location = Path(path).resolve()
    if not location.exists() or location.stat().st_size == 0:
        return Classification(location, DatabaseKind.NEW)
    try:
        connection = sqlite3.connect(f"{location.as_uri()}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
    except sqlite3.Error as error:
        return Classification(location, DatabaseKind.UNKNOWN, (f"cannot open: {error}",))
    try:
        return _classify_open(location, connection)
    except sqlite3.Error as error:
        return Classification(location, DatabaseKind.UNKNOWN, (f"cannot read: {error}",))
    finally:
        connection.close()


def require_startable(path: str | Path) -> Classification:
    """Run read-only preflight and refuse every database kind normal runtime startup cannot safely open.

    Args:
        path: Workspace SQLite database path to inspect.

    Returns:
        The same Classification when kind is NEW or V2_COMPLETE.

    Raises:
        WorkspaceDatabaseRefused: Session-only, legacy durable, outdated v2, unknown, or malformed databases; refusal occurs before writable SessionStore initialization.

    Example:
        ``classification = require_startable(workspace_db)`` returns the V2_COMPLETE classification before runtime construction; a legacy-durable path raises with the retirement command rather than migrating implicitly."""
    classification = classify_workspace_database(path)
    if not classification.may_start:
        raise WorkspaceDatabaseRefused(classification)
    return classification


def _classify_open(location: Path, connection: sqlite3.Connection) -> Classification:
    """Classify an already-open read-only SQLite file after checking its tables and schemas.

    Args:
        location: Resolved path associated with the open database.
        connection: Read-only SQLite connection; this function only queries schema and metadata.

    Returns:
        Classification distinguishing malformed/unknown, session-only, complete v2, outdated v2, and legacy durable schemas with diagnostics.

    Example:
        The preflight passes the read-only connection for a chapter workspace to this function; a session-only schema returns kind SESSION_ONLY without creating continuation tables."""
    tables = {
        str(row[0])
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    }
    if not tables:
        return Classification(
            location, DatabaseKind.UNKNOWN, ("non-empty file without any table",)
        )
    problems = _session_schema_problems(connection, tables)
    if problems:
        return Classification(location, DatabaseKind.UNKNOWN, problems)
    inspection = inspect_durable_schema(connection)
    if inspection.state is DurableSchemaState.ABSENT:
        return Classification(location, DatabaseKind.SESSION_ONLY)
    if inspection.state is DurableSchemaState.V2_COMPLETE:
        return Classification(location, DatabaseKind.V2_COMPLETE)
    if inspection.state is DurableSchemaState.V2_OUTDATED:
        return Classification(location, DatabaseKind.V2_OUTDATED, inspection.detail)
    if inspection.state is DurableSchemaState.FOREIGN:
        legacy = _legacy_problems(connection, set(inspection.durable_tables))
        if not legacy:
            return Classification(location, DatabaseKind.LEGACY_DURABLE)
        return Classification(location, DatabaseKind.UNKNOWN, legacy)
    return Classification(location, DatabaseKind.UNKNOWN, inspection.detail)


def _session_schema_problems(
    connection: sqlite3.Connection, tables: set[str]
) -> tuple[str, ...]:
    """Compare required Session-side tables and columns with the code-owned schema manifest.

    Args:
        connection: Read-only connection to the candidate workspace database.
        tables: Set of existing user table names discovered in sqlite_master.

    Returns:
        Tuple of mismatch descriptions; an empty tuple means all required session tables and columns match the shipped DDL.

    Example:
        A database missing ``trace_events`` produces a reason naming that missing table, which makes classification UNKNOWN instead of attempting to repair it."""
    reference = _reference_columns()
    problems: list[str] = []
    missing = [name for name in SESSION_TABLES if name not in tables]
    if missing:
        problems.append(f"missing session tables: {', '.join(missing)}")
    continuation = [name for name in CONTINUATION_TABLES if name in tables]
    if continuation and len(continuation) != len(CONTINUATION_TABLES):
        problems.append(f"partial continuation tables: {', '.join(continuation)}")
    journal = [name for name in JOURNAL_TABLES if name in tables]
    if journal and len(journal) != len(JOURNAL_TABLES):
        problems.append(f"partial journal tables: {', '.join(journal)}")
    for name in sorted(tables & set(reference)):
        found = frozenset(
            str(row[1]) for row in connection.execute(f"PRAGMA table_info({name})")
        )
        compatible = (name == "tool_execution_journal" and found == reference[name] - {"journal_seq"})
        if name == "tool_execution_journal":
            from main_agent.persistence.effect_migration import effect_table_shape
            if effect_table_shape(connection) not in {"legacy", "current"}:
                problems.append("unsupported effect journal shape")
        if found != reference[name] and not compatible:
            problems.append(f"{name} columns differ from this code's schema")
    known = set(reference) | {RETIREMENT_AUDIT_TABLE}
    foreign = sorted(name for name in tables - known if not name.startswith("durable_"))
    if foreign:
        problems.append(f"unexpected tables: {', '.join(foreign)}")
    return tuple(problems)


def _legacy_problems(connection: sqlite3.Connection, durable: set[str]) -> tuple[str, ...]:
    """Check whether a legacy durable database has the expected legacy tables and columns before retirement.

    Args:
        connection: Read-only candidate database connection.
        durable: Existing durable-control table names from the candidate database,
            such as ``{"runs", "waits"}``.

    Returns:
        Tuple of legacy schema mismatch reasons, empty when its legacy table/column structure is recognized.

    Example:
        If ``durable_runs`` exists but lacks required column ``state``, classification records that mismatch and refuses to treat the file as a supported legacy workspace."""
    problems: list[str] = []
    missing = sorted(set(LEGACY_TABLES) - durable)
    extra = sorted(durable - set(LEGACY_TABLES))
    if missing:
        problems.append(f"missing legacy durable tables: {', '.join(missing)}")
    if extra:
        problems.append(f"durable tables of neither schema: {', '.join(extra)}")
    for table, required in LEGACY_REQUIRED_COLUMNS.items():
        if table not in durable:
            continue
        found = {str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")}
        lacking = sorted(required - found)
        if lacking:
            problems.append(f"{table} lacks legacy columns {', '.join(lacking)} (older shape)")
    return tuple(problems)


__all__ = [
    "CONTINUATION_TABLES",
    "Classification",
    "DatabaseKind",
    "SESSION_TABLES",
    "WorkspaceDatabaseRefused",
    "classify_workspace_database",
    "require_startable",
]
