"""Whole-table snapshots for diagnostics and all-or-nothing assertions.

A fault-injection test must not assert on one column: a command that wrote three
of its five rows and then failed would still pass such a check. These functions
return the complete relevant state so a test can compare it byte for byte before
and after an injected failure.

Reading is all they do.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Mapping

from durable_control.schema.ddl import TABLE_NAMES

_PRIMARY_ORDER = {
    "durable_runtime_meta": "singleton_id",
    "durable_results": "result_ref",
    "durable_runs": "run_id",
    "durable_attempts": "attempt_id",
    "durable_execution_groups": "execution_group_id",
    "durable_waits": "wait_id",
    "durable_run_ownership": "owned_run_id",
    "durable_cancellation_requests": "request_id",
    "durable_cancellations": "cancellation_id",
    "durable_cancellation_members": "cancellation_id, run_id",
    "durable_reconciliations": "reconciliation_id",
    "durable_notifications": "notification_id",
    "durable_command_receipts": "command_kind, submission_identity",
    "durable_control_events": "event_seq",
    "durable_reconciliation_waivers": "reconciliation_id",
    "durable_reconciliation_conflicts": (
        "reconciliation_id, submitter_kind, submitter_ref, content_digest"
    ),
}


def table_snapshot(
    connection: sqlite3.Connection, table: str
) -> tuple[Mapping[str, Any], ...]:
    """Read every row from one authoritative durable-control table in stable primary-key order.

    Args:
        connection: Open SQLite connection with the durable-control schema installed. This helper starts no transaction and does not close the connection.
        table: Exact name from ``TABLE_NAMES``; ``durable_runs``, for example, is
            read in ``run_id`` order using its configured primary-key columns.

    Returns:
        Tuple of plain dictionaries, one per row, ordered by the table's primary key. An empty table returns (). Values are SQLite row values copied into ordinary mappings.

    Raises:
        KeyError: If table has no configured authoritative primary-key order; no SQL is issued for that name.
        sqlite3.Error: If the connection cannot execute the SELECT.

    Example:
        After ``run-novel7-ch12-export`` is persisted,
        ``table_snapshot(connection, "durable_runs")`` returns its row in the
        ordered tuple; the caller can compare that full row with its pre-command
        copy after an injected failure."""
    order = _PRIMARY_ORDER[table]
    rows = connection.execute(f"SELECT * FROM {table} ORDER BY {order}").fetchall()
    return tuple(dict(row) for row in rows)


def full_snapshot(
    connection: sqlite3.Connection,
) -> Mapping[str, tuple[Mapping[str, Any], ...]]:
    """Read every authoritative table into a deterministic state mapping for atomicity assertions.

    Args:
        connection: Open SQLite connection with the durable-control schema installed; ownership and transaction boundaries remain with the caller.

    Returns:
        Mapping from each TABLE_NAMES table to its table_snapshot tuple, including empty tuples for tables without rows. It is a read-only observation, not a transactional command.

    Raises:
        KeyError: If an authoritative table lacks a configured ordering in table_snapshot.
        sqlite3.Error: If any table read fails; no partial mapping is returned to the caller.

    Example:
        Save full_snapshot(connection) before an injected seal failure and compare it with a later snapshot; equality proves no results, events, receipts, or lifecycle rows were left partially written."""
    return {table: table_snapshot(connection, table) for table in TABLE_NAMES}


def query_plan(
    connection: sqlite3.Connection, statement: str, params: tuple[Any, ...]
) -> tuple[str, ...]:
    """Return SQLite's detail strings for the parameterized query plan of a statement.

    Args:
        connection: Open SQLite connection whose installed indexes determine the plan; it stays open after this read.
        statement: SELECT or other explainable SQL body. EXPLAIN QUERY PLAN is prepended by this helper.
        params: Positional values bound to the statement's placeholders, in placeholder order.

    Returns:
        Tuple containing the detail field from each EXPLAIN QUERY PLAN row, such as a SEARCH using idx_runs_claim_order. The tuple may contain multiple planner steps and is empty only if SQLite returns no plan rows.

    Raises:
        sqlite3.Error: If SQLite cannot prepare or execute the explained statement.

    Example:
        For the P5 READY-Run ordering query with parameters ("READY", 99, 99, 0, "", 10), the returned detail tuple names idx_runs_claim_order; test_db20 asserts the expected index appears in the joined plan."""
    rows = connection.execute(f"EXPLAIN QUERY PLAN {statement}", params).fetchall()
    return tuple(str(row["detail"]) for row in rows)
