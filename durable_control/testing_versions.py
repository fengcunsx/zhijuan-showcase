"""Test support: turn a current database into a genuine historical schema.

Upgrade tests need old databases that hold realistic rows. The rows are best
written through the real commands, but the commands write the current schema.
:func:`rewrite_as_version` bridges the two: fill a current database, then
rebuild ``durable_runs`` and ``durable_reconciliations`` into the exact text the
older version stored, restore that version's indexes and triggers, and record
its version number. It refuses when a column the older version lacks holds
anything but its default, so a fixture can never pass for an old database while
carrying data the old version could not have written. Callers then assert
``is_upgradable`` — the structural fingerprint proves the result is genuine.

Never used outside tests.
"""

from __future__ import annotations

import sqlite3

from durable_control.schema.frozen_v6 import (
    V5_RECONCILIATIONS,
    V5_RUNS,
    V6_RECONCILIATION_CLOSED_BY,
    V6_RECONCILIATION_DECISION_EVENT,
)
from durable_control.schema.ddl import V7_ATTEMPTS
from durable_control.schema.indexes import BASE_INDEX_STATEMENTS, INDEX_STATEMENTS, V6_INDEX_STATEMENTS
from durable_control.schema.triggers import (
    TRIGGER_STATEMENTS,
    V5_TRIGGER_STATEMENTS,
    V6_TRIGGER_STATEMENTS,
)
from durable_control.schema.upgrades import is_upgradable

#: Columns a version-5 or 6 table lacks, with the only value they may hold.
_DEFAULTS: dict[str, object] = {
    "policy_remote_stop_window_us": None,
    "remote_stop_deadline_at_us": None,
    "probe_due_at_us": None,
    "probe_lease_until_us": None,
    "probe_generation": 0,
    "probe_count": 0,
    "last_probe_json": None,
    "closed_by_kind": None,
    "decision_event_id": None,
}


class FixtureNotRepresentable(AssertionError):
    """Test fixture contains rows that the requested historical schema could not represent.

    Upgrade fixtures must not claim to model an old database when a removed column
    contains non-default data. Raising this assertion makes that mismatch explicit
    before the migration test can give a false result.

    Example:
        A version-5 fixture cannot retain a reconciliation-closure audit row; the
        helper raises this exception instead of silently dropping that history."""


def rewrite_as_version(connection: sqlite3.Connection, version: int) -> None:
    """Turn a populated current-schema test database into a genuine v5, v6, or v7 database.

    The current rows must already be created through the real commands. DDL rebuild,
    triggers, indexes, and version update are one ``BEGIN IMMEDIATE`` transaction;
    the connection must be in autocommit with foreign keys disabled because referenced
    tables are dropped and recreated.

    Args:
        connection: Open SQLite connection in autocommit mode with foreign keys off.
        version: Supported historical schema version, exactly 5, 6, or 7.

    Raises:
        ValueError: If the requested version is unsupported or foreign keys are enabled.
        FixtureNotRepresentable: If a removed column or v5-only absent table contains data.
        AssertionError: If the rebuilt schema fails the project's historical fingerprint check. This check runs after COMMIT, so the exception does not roll back the historical rewrite.

    Returns:
        ``None`` after the historical DDL and version marker commit successfully and the historical fingerprint check passes.

    Example:
        The Q24 upgrade test seeds a current database with real Runs and
        reconciliations, calls ``rewrite_as_version(connection, 6)``, then verifies
        that the v6-to-v7 upgrade preserves those rows. If the post-commit fingerprint
        assertion fails, the connection still contains the rewritten v6 fixture."""
    if version not in (5, 6, 7):
        raise ValueError("only versions 5, 6 and 7 can be rebuilt")
    if int(connection.execute("PRAGMA foreign_keys").fetchone()[0]) != 0:
        raise ValueError("switch foreign_keys off before rewriting")
    connection.execute("BEGIN IMMEDIATE")
    try:
        _rewrite(connection, version)
        connection.execute("COMMIT")
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    factory = connection.row_factory
    connection.row_factory = sqlite3.Row
    try:
        assert is_upgradable(connection), (
            f"the rewritten database is not a genuine version {version}"
        )
    finally:
        connection.row_factory = factory


def _rewrite(connection: sqlite3.Connection, version: int) -> None:
    """Apply the selected historical DDL inside the transaction opened by the caller.

    Args:
        connection: Connection already inside ``rewrite_as_version``'s write transaction.
        version: Target version 5, 6, or 7, after the public helper validates it.

    Returns:
        ``None`` after dropping current triggers, rebuilding versioned tables,
        restoring that version's indexes/triggers, and updating the schema marker.

    Raises:
        FixtureNotRepresentable: A version-5 fixture cannot retain waiver or conflict
            rows because those tables do not exist in that historical schema. The
            caller owns the surrounding transaction and must roll it back.

    Example:
        Rewriting a current fixture as version 5 raises
        ``FixtureNotRepresentable`` if ``durable_reconciliation_waivers`` still has
        rows; the public helper's transaction then rolls back the attempted rewrite."""
    for statement in TRIGGER_STATEMENTS:
        name = statement.split("CREATE TRIGGER", 1)[1].split()[0]
        connection.execute(f"DROP TRIGGER IF EXISTS {name}")
    _rebuild(connection, "durable_attempts", (V7_ATTEMPTS,))
    if version in (5, 6):
        reconciliations = (V5_RECONCILIATIONS,)
        if version == 6:
            reconciliations += (V6_RECONCILIATION_CLOSED_BY, V6_RECONCILIATION_DECISION_EVENT)
        _rebuild(connection, "durable_runs", (V5_RUNS,))
        _rebuild(connection, "durable_reconciliations", reconciliations)
    if version == 5:
        for table in ("durable_reconciliation_waivers", "durable_reconciliation_conflicts"):
            if connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]:
                raise FixtureNotRepresentable(f"{table} has rows version 5 cannot hold")
            connection.execute(f"DROP TABLE {table}")
    indexes = (
        BASE_INDEX_STATEMENTS + V6_INDEX_STATEMENTS if version == 6
        else BASE_INDEX_STATEMENTS if version == 5
        else INDEX_STATEMENTS
    )
    present = {
        str(row[0]) for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
    }
    for statement in indexes:
        name = statement.split("INDEX", 1)[1].split()[0]
        if name not in present:
            connection.execute(statement)
    triggers = (
        V5_TRIGGER_STATEMENTS if version == 5 else
        V6_TRIGGER_STATEMENTS if version == 6 else TRIGGER_STATEMENTS
    )
    for statement in triggers:
        connection.execute(statement)
    connection.execute(
        "UPDATE durable_runtime_meta SET schema_version = ? WHERE singleton_id = 1", (version,)
    )


def _rebuild(connection: sqlite3.Connection, table: str, statements: tuple[str, ...]) -> None:
    """Recreate one named table using the supplied historical CREATE/ALTER statements.

    Existing rows are copied only for columns in the historical schema. Before
    dropping any current-only field, the helper checks its values against the sole
    permitted default; the entire operation remains within the caller's transaction.

    Args:
        connection: Transaction connection owned by ``_rewrite``.
        table: Durable table being converted, such as ``durable_runs``.
        statements: Historical table creation and subsequent ALTER statements.

    Raises:
        FixtureNotRepresentable: If a current-only column contains a non-default value.
        KeyError: If a removed column has no declared compatibility default.

    Returns:
        ``None`` after replacing the table with its historical column set and copying
        only the rows' retained columns.

    Example:
        When converting ``durable_runs`` to v5, a populated remote-stop policy column
        is rejected because v5 could not store it; the test must seed the historical
        default before rebuilding."""
    current = [str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")]
    reference = sqlite3.connect(":memory:")
    try:
        for statement in statements:
            reference.execute(statement)
        kept = [str(row[1]) for row in reference.execute(f"PRAGMA table_info({table})")]
    finally:
        reference.close()
    for column in set(current) - set(kept):
        if column == "first_heartbeat_at_us":
            continue
        default = _DEFAULTS[column]
        offending = connection.execute(
            f"SELECT COUNT(*) FROM {table} WHERE {column} IS NOT ?", (default,)
        ).fetchone()[0]
        if offending:
            raise FixtureNotRepresentable(f"{table}.{column} holds values the old version lacks")
    listed = ", ".join(kept)
    connection.execute(f"CREATE TABLE fixture_copy AS SELECT {listed} FROM {table}")
    connection.execute(f"DROP TABLE {table}")
    for statement in statements:
        connection.execute(statement)
    connection.execute(f"INSERT INTO {table} ({listed}) SELECT {listed} FROM fixture_copy")
    connection.execute("DROP TABLE fixture_copy")


__all__ = ["FixtureNotRepresentable", "rewrite_as_version"]
