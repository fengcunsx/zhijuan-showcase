"""Read the unknown-effect facts a retired legacy database keeps (ruling D2-A).

Retiring a legacy database keeps every ``tool_execution_journal`` row as it
was: an operation whose effect is unknown stays unknown, and nothing resumes
it. This module is the read path the phase-6 pre-check (section A.2, as revised
2026-09-24) promised for those facts: :func:`legacy_unknown_effects` returns,
for one session, the legacy journal rows in ``execution_started`` or
``uncertain``, field for field as stored.

What "legacy" means is fixed by provenance, not inferred from absence: a row is
legacy when its ``run_id`` is in the Run-id set (``snapshot.runs``) of a
``RETIRE`` record's locked snapshot in ``legacy_durable_retirements`` (ruling Q22). ``run_id`` not being a
v2 Run is only a cross-check. A retired Run id that appears in the v2 Run table,
or a snapshot unknown effect whose row is gone or changed, is an integrity
fault and raises; it is never filtered silently.

The result is a read-only projection, :class:`LegacyUnknownEffect`. It is not
an ``ExecutionRecord`` and carries nothing a continuation could act on.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from control_plane import ControlDatabase
from main_agent.persistence.retirement_audit import RETIREMENT_AUDIT_TABLE

#: The journal states that record an effect whose outcome is unknown.
UNKNOWN_EFFECT_STATES = ("execution_started", "uncertain")
#: The v2 Run table, read only for the integrity cross-check.
V2_RUN_TABLE = "durable_runs"


class LegacyEffectIntegrityError(RuntimeError):
    """The retired legacy facts and the database disagree; nothing is filtered.

    Example:
        The read path raises this instead of hiding an effect when a retired
        Run collides with a v2 Run or a journal row differs from its snapshot.
    """


@dataclass(frozen=True, slots=True)
class LegacyUnknownEffect:
    """Expose one retired legacy Tool effect whose outcome remains unknown.

    This is a read-only projection of the journal columns, not an
    ``ExecutionRecord`` that the continuation system can resume. In particular,
    ``outcome_json`` stays as stored text rather than being decoded.

    Attributes:
        retirement_id: Audit record whose locked snapshot contains this effect,
            such as ``"retire-novel-17"``.
        execution_id: Original journal identity, such as ``"exec-ch12-4"``.
        suspension_id: Legacy suspension that staged the effect.
        checkpoint_id: Legacy Agent checkpoint that contained the Tool call.
        session_id: Session that owns the retired Run.
        run_id: Retired Run that owned the effect.
        tool_call_id: Original Tool-call identity.
        state: Unknown-outcome journal state, either ``"execution_started"`` or
            ``"uncertain"``.
        idempotency: The Tool's stored idempotency declaration.
        version: Journal revision at retirement time.
        outcome_json: Original outcome JSON text; it is not parsed or inferred.
        created_at: Original journal creation timestamp.
        updated_at: Last journal update timestamp at retirement.

    Example:
        ``legacy_unknown_effects(database, "session-novel-17")`` can return a
        projection with ``execution_id == "exec-ch12-4"`` and
        ``state == "uncertain"`` while preserving its original ``outcome_json``.
    """

    retirement_id: str
    execution_id: str
    suspension_id: str
    checkpoint_id: str
    session_id: str
    run_id: str
    tool_call_id: str
    state: str
    idempotency: str
    version: int
    outcome_json: str
    created_at: str
    updated_at: str


def legacy_unknown_effects(database: ControlDatabase, session_id: str) -> tuple[LegacyUnknownEffect, ...]:
    """Return one session's legacy unknown-effect rows, in one consistent read.

    Args:
        database: Workspace ControlDatabase containing the retirement audit and
            legacy journal tables, such as the database for ``novel-17``.
        session_id: Session whose retired unknown effects are requested, e.g.
            ``"session-novel-17"``.

    Returns:
        Tuple of ``LegacyUnknownEffect`` rows ordered by ``execution_id``. It is
        empty when the database was not retired or that session had no unknown
        effects. The function owns a consistent read transaction and rolls it
        back after materializing the projection.

    Raises:
        LegacyEffectIntegrityError: If a retired Run id is also a v2 Run, a
        snapshot unknown effect of this session is missing or changed, or
        a legacy row of this session is unknown now but was not in the
        snapshot.

    Example:
        Reading ``"session-novel-17"`` after retirement returns its unresolved
        chapter-write journal rows without making them resumable.
    """
    connection = database.connect()
    try:
        connection.execute("BEGIN")
        return _read(connection, session_id)
    finally:
        connection.rollback()
        connection.close()


def _read(connection: sqlite3.Connection, session_id: str) -> tuple[LegacyUnknownEffect, ...]:
    """Read and cross-check inside the caller's read transaction.

    Args:
        connection: Open read-transaction connection on the workspace database.
        session_id: Session whose retirement snapshot and journal rows are being
            cross-checked, e.g. ``"session-novel-17"``.

    Returns:
        Tuple of projected rows ordered by execution ID. Returns empty if the
        retirement or legacy journal tables do not exist. Integrity mismatches
        raise ``LegacyEffectIntegrityError``.

    Example:
        ``legacy_unknown_effects`` calls this inside its read transaction for
        ``"session-novel-17"`` before rolling that transaction back.
    """
    tables = {str(row[0]) for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if RETIREMENT_AUDIT_TABLE not in tables or "tool_execution_journal" not in tables:
        return ()
    owner: dict[str, str] = {}
    expected: dict[str, dict[str, Any]] = {}
    for record in connection.execute(
        f"SELECT retirement_id, snapshot_json FROM {RETIREMENT_AUDIT_TABLE} WHERE mode = 'RETIRE' ORDER BY retirement_id"
    ):
        snapshot = json.loads(str(record["snapshot_json"]))["snapshot"]
        retired = set(snapshot.get("runs", {}))
        owner.update(dict.fromkeys(retired, str(record["retirement_id"])))
        for row in snapshot.get("unknown_effects", []):
            if row.get("run_id") in retired and row.get("session_id") == session_id:
                expected[str(row["execution_id"])] = dict(row)
    if not owner:
        return ()
    _require_no_v2_collision(connection, tables, sorted(owner))
    marks = ",".join("?" for _ in UNKNOWN_EFFECT_STATES)
    rows = [
        dict(row)
        for row in connection.execute(
            f"SELECT * FROM tool_execution_journal WHERE session_id = ? AND state IN ({marks}) ORDER BY execution_id",
            (session_id, *UNKNOWN_EFFECT_STATES),
        )
        if str(row["run_id"]) in owner
    ]
    _require_unchanged(connection, expected)
    unexpected = sorted({str(row["execution_id"]) for row in rows} - set(expected))
    if unexpected:
        raise LegacyEffectIntegrityError(f"legacy effects became unknown after retirement: {unexpected}")
    return tuple(_project(row, owner[str(row["run_id"])]) for row in rows)


def _require_no_v2_collision(connection: sqlite3.Connection, tables: set[str], retired: list[str]) -> None:
    """Raise if any retired Run id is also a v2 Run.

    Args:
        connection: Open read-transaction connection used to query the v2 Run table.
        tables: Table names found in ``sqlite_master`` for this same database.
        retired: Run IDs listed by all legacy retirement snapshots; for example,
            ``["run-novel-17-ch12"]``.

    Returns:
        ``None`` when no retired Run ID collides with a v2 Run.

    Example:
        If ``"run-novel-17-ch12"`` appears in both the retirement snapshot and
        ``durable_runs``, this check raises ``LegacyEffectIntegrityError``.
    """
    if V2_RUN_TABLE not in tables:
        return
    collisions: list[str] = []
    for start in range(0, len(retired), 500):
        chunk = retired[start:start + 500]
        marks = ",".join("?" for _ in chunk)
        collisions += [
            str(row[0]) for row in connection.execute(f"SELECT run_id FROM {V2_RUN_TABLE} WHERE run_id IN ({marks})", chunk)
        ]
    if collisions:
        raise LegacyEffectIntegrityError(f"retired legacy Run ids are also v2 Runs: {sorted(collisions)}")


def _require_unchanged(connection: sqlite3.Connection, expected: dict[str, dict[str, Any]]) -> None:
    """Raise if a snapshot unknown effect's journal row is gone or differs from the snapshot.

    Args:
        connection: Open read-transaction connection to the journal database.
        expected: Snapshot rows keyed by execution ID, as captured in the
            retirement audit; for example, the saved row for ``"exec-ch12-4"``.

    Returns:
        ``None`` if every expected row still exists byte-for-field as captured.

    Example:
        A changed ``outcome_json`` for ``"exec-ch12-4"`` raises
        ``LegacyEffectIntegrityError`` instead of silently hiding the row.
    """
    for execution_id, snapshot_row in sorted(expected.items()):
        row = connection.execute(
            "SELECT * FROM tool_execution_journal WHERE execution_id = ?", (execution_id,)
        ).fetchone()
        current = dict(row) if row is not None else None
        # ADR-0032 3.10 adds a nullable anchor. Historical retirement snapshots
        # predate it; NULL adds no fact, while a non-NULL anchor is a real change.
        if current is not None and "journal_seq" not in snapshot_row and current.get("journal_seq") is None:
            current.pop("journal_seq", None)
        if current != snapshot_row:
            raise LegacyEffectIntegrityError(
                f"legacy unknown effect {execution_id!r} no longer matches the retirement snapshot"
            )


def _project(row: dict[str, Any], retirement_id: str) -> LegacyUnknownEffect:
    """Copy a journal row into the read-only projection.

    Args:
        row: Journal row copied from SQLite, including the original state,
            outcome JSON, and timestamps; for example, the row for
            ``"exec-ch12-4"``.
        retirement_id: Retirement audit ID that owns the row, such as
            ``"retire-novel-17"``.

    Returns:
        A ``LegacyUnknownEffect`` with string IDs and timestamps, integer version,
        and the original outcome JSON text.

    Example:
        Projecting the stored row for ``"exec-ch12-4"`` attaches its owning
        ``"retire-novel-17"`` audit ID without changing the row's fields.
    """
    return LegacyUnknownEffect(
        retirement_id=retirement_id,
        execution_id=str(row["execution_id"]),
        suspension_id=str(row["suspension_id"]),
        checkpoint_id=str(row["checkpoint_id"]),
        session_id=str(row["session_id"]),
        run_id=str(row["run_id"]),
        tool_call_id=str(row["tool_call_id"]),
        state=str(row["state"]),
        idempotency=str(row["idempotency"]),
        version=int(row["version"]),
        outcome_json=str(row["outcome_json"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


__all__ = [
    "LegacyEffectIntegrityError",
    "LegacyUnknownEffect",
    "UNKNOWN_EFFECT_STATES",
    "legacy_unknown_effects",
]
