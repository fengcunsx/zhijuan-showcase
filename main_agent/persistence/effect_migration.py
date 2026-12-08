"""Backed-up, atomic application-only migration of the effect journal."""

import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Callable

from control_plane import ControlDatabase
from .schema import RUN_CONTINUATION_SCHEMA_SQL


def effect_table_shape(connection: sqlite3.Connection) -> str:
    """Classify the two supported effect table shapes without modifying them."""
    columns = {row[1]: row for row in connection.execute("PRAGMA table_info(tool_execution_journal)")}
    if not columns:
        return "absent"
    if "checkpoint_id" not in columns or "suspension_id" not in columns:
        return "invalid"
    if "journal_seq" not in columns:
        return "legacy" if columns["checkpoint_id"][3] and columns["suspension_id"][3] else "invalid"
    sql = connection.execute("SELECT sql FROM sqlite_master WHERE name='tool_execution_journal'").fetchone()[0]
    if columns["checkpoint_id"][3] or columns["suspension_id"][3] or "tool_effect_anchor" not in sql:
        return "invalid"
    return "current"


def backup_effect_database(database: ControlDatabase) -> Path:
    """Take a consistent SQLite backup before rewriting any legacy effect row.

    A separate reader is used because backing up the writer's active transaction
    can wait forever. The caller holds BEGIN IMMEDIATE, excluding other writers.
    A unique file preserves earlier backups, including failed migration attempts.
    """
    handle, name = tempfile.mkstemp(prefix=database.path.name + ".effects-pre-v2-", suffix=".bak", dir=database.path.parent)
    os.close(handle)
    destination = Path(name)
    source = database.connect()
    target = sqlite3.connect(destination)
    try:
        source.backup(target)
        if target.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("effect journal pre-migration backup failed integrity check")
    finally:
        target.close()
        source.close()
    return destination


def ensure_effect_schema(database: ControlDatabase, *,
                         backup: Callable[[ControlDatabase], Path] = backup_effect_database,
                         after_copy: Callable[[], None] = lambda: None,
                         after_swap: Callable[[], None] = lambda: None) -> Path | None:
    """Migrate on open, preserving every legacy row and its approval semantics.

    The caller supplies the backup effect and optional fault seam. The migration
    owns one transaction; any error rolls back DDL, rows and indexes together.
    An already current or absent table causes no backup or schema writes.
    """
    with database.connect() as connection:
        shape = effect_table_shape(connection)
    if shape in {"absent", "current"}:
        return None
    if shape != "legacy":
        raise ValueError("unsupported application effect journal schema")
    with database.transaction() as connection:
        if effect_table_shape(connection) == "current":
            return None
        saved = backup(database)
        _rebuild_effect_table(connection, after_copy)
        after_swap()
    return saved


def _rebuild_effect_table(connection: sqlite3.Connection, after_copy: Callable[[], None]) -> None:
    start = RUN_CONTINUATION_SCHEMA_SQL.index("CREATE TABLE IF NOT EXISTS tool_execution_journal")
    ddl = RUN_CONTINUATION_SCHEMA_SQL[start:].split(";", 1)[0]
    connection.execute(ddl.replace("IF NOT EXISTS tool_execution_journal", "tool_execution_journal_new"))
    columns = [row[1] for row in connection.execute("PRAGMA table_info(tool_execution_journal)")]
    names = ",".join(columns)
    connection.execute(f"INSERT INTO tool_execution_journal_new ({names}) SELECT {names} FROM tool_execution_journal")
    after_copy()
    connection.execute("DROP TABLE tool_execution_journal")
    connection.execute("ALTER TABLE tool_execution_journal_new RENAME TO tool_execution_journal")
    connection.execute("CREATE INDEX idx_execution_recovery ON tool_execution_journal(session_id,state,updated_at)")
