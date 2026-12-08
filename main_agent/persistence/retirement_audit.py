"""The audit record of a legacy durable database's retirement (ruling Q22).

Retiring a legacy database drops its durable tables. Unresolved facts in them —
non-terminal Runs, Groups whose containment was never proven empty, open
recovery blockers — must stay queryable afterwards (core model section 13.5),
not only in a backup file outside the database. The retirement transaction
therefore writes one row here holding the locked snapshot it acted on, in full,
together with where the verified backup is and what the user confirmed.

This is an audit record, not lifecycle state: nothing reads it to decide what
to run. It is written only by the retirement tool, through
:func:`record_retirement_participant`, inside the tool's single transaction.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

#: The audit table's name; the startup classifier accepts it as a Session-side table.
RETIREMENT_AUDIT_TABLE = "legacy_durable_retirements"

#: Its definition. ``CREATE TABLE`` without ``IF NOT EXISTS``: the tool creates
#: it inside its transaction on a database that cannot have it yet.
RETIREMENT_AUDIT_DDL = f"""
CREATE TABLE {RETIREMENT_AUDIT_TABLE} (
    retirement_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL CHECK (mode IN ('RETIRE', 'INSTALL_ONLY')),
    retired_at TEXT NOT NULL,
    backup_path TEXT NOT NULL,
    backup_digest TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    confirmation_json TEXT NOT NULL
)
"""


@dataclass(frozen=True, slots=True)
class RetirementRecord:
    """Capture the evidence and confirmation committed for a retirement.

    Attributes:
        retirement_id: Stable ID for this audit row, such as
            ``"retire-novel-17"``.
        mode: ``"RETIRE"`` for legacy durable retirement or
            ``"INSTALL_ONLY"`` when only v2 tables are installed.
        retired_at: UTC ISO 8601 instant recorded by the retirement transaction.
        backup_path: Path to the backup verified before the live schema change.
        backup_digest: SHA-256 hex digest of the verified backup file.
        evidence_json: Canonical JSON containing the EMPTY evidence used for the
            retirement decision.
        snapshot_json: Canonical JSON of the locked database snapshot shown for
            confirmation, including unresolved legacy facts.
        confirmation_json: Canonical JSON recording what the operator confirmed.

    Example:
        The audit row for legacy workspace ``novel-17`` records mode
        ``"RETIRE"`` and the digest/path of the backup made under the write lock.
    """

    retirement_id: str
    mode: str
    retired_at: str
    backup_path: str
    backup_digest: str
    evidence_json: str
    snapshot_json: str
    confirmation_json: str


def record_retirement_participant(
    connection: sqlite3.Connection, record: RetirementRecord
) -> None:
    """Insert an audit record in the caller's existing retirement transaction.

    Creates the table if absent. This participant neither opens, commits nor
    rolls back the transaction, and uses ``execute`` rather than
    ``executescript`` so SQLite does not implicitly commit the caller's work.

    Args:
        connection: SQLite connection already inside the transaction that will
            drop legacy tables; e.g. the retirement transaction for workspace
            ``novel-17``.
        record: Complete immutable audit payload, including the locked snapshot
            and verified backup details for that workspace.

    Returns:
        ``None``. The row becomes durable only when the caller commits its
        larger schema-retirement transaction.

    Example:
        Immediately before dropping legacy tables, the retirement service calls
        ``record_retirement_participant(connection, record)`` using the same
        connection that has written the backup evidence and locked snapshot.
    """
    present = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (RETIREMENT_AUDIT_TABLE,),
    ).fetchone()
    if present is None:
        connection.execute(RETIREMENT_AUDIT_DDL)
    connection.execute(
        f"""
        INSERT INTO {RETIREMENT_AUDIT_TABLE}(
            retirement_id, mode, retired_at, backup_path, backup_digest,
            evidence_json, snapshot_json, confirmation_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.retirement_id,
            record.mode,
            record.retired_at,
            record.backup_path,
            record.backup_digest,
            record.evidence_json,
            record.snapshot_json,
            record.confirmation_json,
        ),
    )


__all__ = [
    "RETIREMENT_AUDIT_DDL",
    "RETIREMENT_AUDIT_TABLE",
    "RetirementRecord",
    "record_retirement_participant",
]
