"""The logical state of a SQLite database, for comparisons that ignore file bytes.

In WAL mode the main file and its ``-wal``/``-shm`` side files can change bytes
while the logical content stays the same, so acceptance of anything that must
"not change a database" compares this instead: every schema definition, every
row of every table, ``journal_mode`` and ``user_version``.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class LogicalState:
    """Capture schema, table rows, journal mode, and SQLite user version for equality checks.

    The frozen value compares logical database content rather than file bytes, which can change when SQLite checkpoints or updates WAL bookkeeping.

    Attributes:
        schema: Sorted ``sqlite_master`` records shaped ``(type, name, tbl_name, sql)``.
        rows: Each table name paired with its rows sorted by ``repr``; values retain SQLite's returned Python scalar/byte types.
        journal_mode: Journal mode reported by SQLite, such as ``wal`` or ``delete``.
        user_version: Integer reported by ``PRAGMA user_version``.

    Args:
        schema: Tuple of four-field schema records, for example one table record ``("table", "chapter_extracts", "chapter_extracts", "CREATE TABLE chapter_extracts (chapter INTEGER, entity_uid TEXT)")``.
        rows: Tuple of table-name and row-tuples, for example ``("chapter_extracts", ((12, "entity-linyue"),))`` for a chapter-12 extraction record.
        journal_mode: SQLite journal mode string such as ``wal``.
        user_version: SQLite user-version integer, such as ``7`` after a schema migration.

    Example:
        A failure-path check compares the ``LogicalState`` captured before a rejected chapter-12 persistence operation with the state read afterward; equality proves schema, stored rows, journal mode, and user version were preserved."""

    schema: tuple[tuple[str, str, str, str | None], ...]
    rows: tuple[tuple[str, tuple[tuple[object, ...], ...]], ...]
    journal_mode: str
    user_version: int


def read_logical_state(connection: sqlite3.Connection) -> LogicalState:
    """Read the complete logical database state from the caller's SQLite connection.

    The helper performs read queries only and does not open, commit, roll back, or close the connection. Inside an active transaction it observes that transaction's snapshot, allowing a failed persistence operation to be compared before and after rollback.

    Args:
        connection: Open SQLite connection owned by the caller, such as the connection holding the chapter-workspace control database during a failure-path check.

    Returns:
        LogicalState containing every schema record, each table's rows sorted by ``repr``, current ``journal_mode``, and ``user_version``. Duplicate rows remain present in the sorted table tuple.

    Raises:
        sqlite3.Error: If SQLite cannot read a schema record, table, or pragma; the caller retains ownership of the connection.

    Example:
        In a control-database failure-path test, capture ``before = read_logical_state(connection)``, attempt the write, roll it back, and capture ``after = read_logical_state(connection)``; ``after == before`` confirms no logical database state changed."""
    schema = tuple(
        (str(kind), str(name), str(table), None if sql is None else str(sql))
        for kind, name, table, sql in connection.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name"
        ).fetchall()
    )
    rows = []
    for kind, name, _table, _sql in schema:
        if kind != "table":
            continue
        quoted = '"' + name.replace('"', '""') + '"'
        body = connection.execute(f"SELECT * FROM {quoted}").fetchall()
        rows.append((name, tuple(sorted((tuple(row) for row in body), key=repr))))
    journal = str(connection.execute("PRAGMA journal_mode").fetchone()[0])
    version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    return LogicalState(schema, tuple(rows), journal, version)


def logical_state_of(path: str | Path) -> LogicalState:
    """Read a SQLite database file's logical state through a temporary read-only connection.

    The input file must already exist. The URI connection uses ``mode=ro`` and is closed in a ``finally`` block before this function returns or propagates an error.

    Args:
        path: Existing SQLite database file, such as the backup database created by a control-database migration test; a workspace directory or absent file is not valid.

    Returns:
        LogicalState containing the file's schema, sorted table rows, journal mode, and user version. This can be compared with a pre-operation snapshot even when database file bytes changed due to WAL activity.

    Raises:
        sqlite3.Error: If the existing file is not a readable SQLite database or a schema/table/pragma query fails; SQLite reports a missing ``mode=ro`` file as an ``OperationalError``.

    Example:
        The migration acceptance flow captures ``before = logical_state_of(path)``, upgrades the control database, then asserts ``logical_state_of(result.backup_path) == before``; the helper closes the backup's read-only connection before that comparison."""
    location = Path(path).resolve()
    connection = sqlite3.connect(f"{location.as_uri()}?mode=ro", uri=True)
    try:
        return read_logical_state(connection)
    finally:
        connection.close()


__all__ = ["LogicalState", "logical_state_of", "read_logical_state"]
