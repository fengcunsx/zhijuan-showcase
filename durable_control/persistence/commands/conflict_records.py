"""Committable conflict records for reconciliation submissions (Q23 design §5.3, R11).

A submission that loses — a person's answer that differs from one already
adopted, or any authenticated submission for an obligation another route has
closed — must leave a trace that survives the refusal. Raising inside the
transaction would roll the trace back with everything else, so the commands
write the record and **return** a conflict result; the caller commits and only
then reports the conflict outward.

The guarantee covers submissions that passed their source check only: a
person's ``EffectDecisionSubmitted`` verified against the session, or an
execution whose fence is live and authorised. An unauthorised or malformed
request is rolled back and leaves nothing.
"""

from __future__ import annotations

import sqlite3

from durable_control.model.enums import (
    EventType,
    ReconciliationClosedBy,
    ReconciliationConflictKind,
)
from durable_control.persistence import internals
from durable_control.ports import FaultPoints


def find_conflict(
    connection: sqlite3.Connection,
    *,
    submitter_kind: ReconciliationClosedBy,
    submitter_ref: str,
    content_digest: str | None = None,
) -> sqlite3.Row | None:
    """Find an earlier conflict record for the same submitter identity.

    Args:
        connection: Caller-owned transaction used for the read.
        submitter_kind: Human decision or execution that submitted the conclusion.
        submitter_ref: Human event ID, or the execution's stable Run/Attempt reference.
        content_digest: Optional losing-conclusion digest; ``None`` finds the first
            conflict for that submitter, otherwise the lookup is exact.

    Returns:
        Conflict row when one exists, otherwise ``None``. With no digest, the first
        deterministic record is ordered by reconciliation ID and digest.

    Example:
        A retry of the same human ``EffectDecisionSubmitted`` event can look up its
        prior conflict by event ID and answer digest; it does not append a duplicate
        conflict event."""
    if content_digest is None:
        return connection.execute(
            """
            SELECT * FROM durable_reconciliation_conflicts
             WHERE submitter_kind = ? AND submitter_ref = ?
             ORDER BY reconciliation_id, content_digest LIMIT 1
            """,
            (str(submitter_kind), submitter_ref),
        ).fetchone()
    return connection.execute(
        """
        SELECT * FROM durable_reconciliation_conflicts
         WHERE submitter_kind = ? AND submitter_ref = ? AND content_digest = ?
        """,
        (str(submitter_kind), submitter_ref, content_digest),
    ).fetchone()


def prevailing_of(occurrence: sqlite3.Row) -> tuple[ReconciliationConflictKind, str]:
    """Identify the conclusion that closed an obligation and how a later submission loses.

    Args:
        occurrence: Persisted RESOLVED reconciliation row including its closer fields.

    Returns:
        ``(CONFLICT, decision_event_id)`` when a human answer already prevailed;
        otherwise ``(SUPERSEDED, submitted_by)`` for the execution that closed it.

    Example:
        If a person already resolved the chapter export doubt, a later authenticated
        execution submission is recorded as conflicting with that decision event;
        if an execution closed it first, a later human submission is marked superseded."""
    if occurrence["closed_by_kind"] == str(ReconciliationClosedBy.HUMAN_DECISION):
        return ReconciliationConflictKind.CONFLICT, str(occurrence["decision_event_id"])
    return ReconciliationConflictKind.SUPERSEDED, str(occurrence["submitted_by"])


def record_conflict(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    occurrence: sqlite3.Row,
    submitter_kind: ReconciliationClosedBy,
    submitter_ref: str,
    principal_actor: str | None,
    content_digest: str,
    kind: ReconciliationConflictKind,
    prevailing_ref: str,
    now_us: int,
) -> None:
    """Persist a losing authenticated submission and its audit event together.

    The caller keeps this write in its transaction and returns a conflict result so
    the trace commits instead of being rolled back with a raised refusal. Source
    authorization must already have succeeded; malformed or unauthorized submissions
    are refused before this function is called.

    Args:
        connection: Caller-owned transaction for conflict row and audit event.
        faults: Fault-injection port checked at the conflict write and event append.
        command: Calling command name used to identify fault-injection points.
        occurrence: Resolved reconciliation row that the new submission lost against.
        submitter_kind: Whether the losing source is a person or an execution.
        submitter_ref: Human submitted-event ID or stable execution reference.
        principal_actor: Human principal for an answer, or ``None`` for an execution.
        content_digest: Digest of the losing conclusion.
        kind: ``CONFLICT`` or ``SUPERSEDED`` classification.
        prevailing_ref: Decision event or execution reference whose conclusion remains authoritative.
        now_us: Persisted instant used by both conflict record and event.

    Returns:
        ``None`` after inserting one conflict row and its
        ``RECONCILIATION_CONFLICT_RECORDED`` event; the caller commits both together.

    Example:
        While ``submit_reconciliation`` handles an authenticated worker submission
        for ``rec-ch12-export`` after a human decision prevailed, this helper inserts
        the worker's losing digest and the decision event reference into the caller's
        transaction. The command returns its conflict result so that transaction can
        commit the row and ``RECONCILIATION_CONFLICT_RECORDED`` event together."""
    faults.check(f"{command}.record_conflict")
    connection.execute(
        """
        INSERT INTO durable_reconciliation_conflicts(
            reconciliation_id, submitter_kind, submitter_ref, principal_actor,
            content_digest, kind, prevailing_ref, recorded_at_us
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(occurrence["reconciliation_id"]),
            str(submitter_kind),
            submitter_ref,
            principal_actor,
            content_digest,
            str(kind),
            prevailing_ref,
            now_us,
        ),
    )
    internals.append_event(
        connection,
        faults,
        command=command,
        event_id=(
            f"{occurrence['reconciliation_id']}:conflict:{submitter_kind}:"
            f"{submitter_ref}:{content_digest}"
        ),
        event_type=EventType.RECONCILIATION_CONFLICT_RECORDED,
        run_id=str(occurrence["run_id"]),
        attempt_id=str(occurrence["source_attempt_id"]),
        aggregate_version=int(occurrence["version"]),
        occurred_at_us=now_us,
        payload={
            "submitter_kind": str(submitter_kind),
            "kind": str(kind),
            "prevailing_ref": prevailing_ref,
        },
    )


__all__ = ["find_conflict", "prevailing_of", "record_conflict"]
