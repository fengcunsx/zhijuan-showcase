"""The caller API of the human decision channel (Q23 design §3, §5.1).

The application's trusted entry holds one transaction on the control database:
it appends ``EffectDecisionSubmitted`` to the session stream and, on the same
connection, calls :func:`decide_in_transaction`. This module is the only place
outside the command layer that builds a :class:`HumanDecision` — the ADR-0029
§19 exception — so an architecture test can hold that line, and it gives the
entry the few reads it needs without importing ``durable_control``'s internal
layers:

* :func:`obligation_binding` — what an answer to one obligation must be bound
  to (§2.1): its session, source Attempt and target digest;
* :func:`session_principal_actor` — the actor the entry must write under;
* :func:`decidable_obligations` — the obligations a person may answer now, for
  display.

Trust level: a guardrail for trusted code, exactly as strong as starting a user
turn; not authentication.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from control_plane.database import ControlDatabase
from durable_control.errors import PreconditionFailed
from durable_control.model.enums import ReconciliationReason
from durable_control.model.human_decision import DecisionResult, approval_id_of
from durable_control.persistence import session_authority
from durable_control.persistence.commands.decide_reconciliation import (
    decide_reconciliation_participant,
)
from durable_control.persistence.queries import lookups
from durable_control.persistence.reconciliation_authority import HumanDecision
from durable_control.persistence.reconciliation_authority import remote_stop_waivable


@dataclass(frozen=True, slots=True)
class ObligationBinding:
    """Identity and target facts that bind a human answer to one obligation.

    The values are read from the persisted reconciliation and its Run. The target
    digest is included in the answer authority so a person's decision cannot be
    replayed against a different external effect.

    Attributes:
        reconciliation_id: Open reconciliation identity, such as ``rec-ch12-export``.
        approval_id: Derived approval identity, e.g. ``reconcile:rec-ch12-export``.
        session_id: Session that owns the affected chapter-writing Run.
        source_attempt_id: Attempt whose uncertain effect created the obligation.
        target_identity_json: Canonical recorded effect target shown to the person.
        target_identity_digest: Digest binding the decision to that exact target.
        reason: Persisted reason the external effect remains uncertain.
        waivable: Whether current stage and Run contract allow a risk waiver.
        resolvable: Whether a person can assert an outcome; remote-stop doubts require proof instead.

    Example:
        A chapter export doubt for ``run-novel7-ch12-export`` binds its answer to
        ``rec-ch12-export``, the source Attempt and the digest of the export target."""

    reconciliation_id: str
    approval_id: str
    session_id: str
    source_attempt_id: str
    target_identity_json: str
    target_identity_digest: str
    reason: ReconciliationReason
    waivable: bool
    resolvable: bool


@dataclass(frozen=True, slots=True)
class DecidableObligation:
    """An open reconciliation currently eligible for a person's decision.

    This is a presentation snapshot. The write command rechecks eligibility and
    binding in its transaction before recording the decision.

    Attributes:
        binding: Obligation, session, source Attempt and target facts used to bind an answer.
        waived: Whether an earlier WAIVE decision has already been recorded.
        detail: Persisted human-readable explanation of the open obligation.

    Example:
        The chapter 12 decision screen can show ``rec-ch12-export`` together with
        its target binding and detail; a previous waiver sets ``waived=True`` while
        leaving a later RESOLVE decision available when the policy permits it."""

    binding: ObligationBinding
    waived: bool
    detail: str


def obligation_binding(connection: sqlite3.Connection, reconciliation_id: str) -> ObligationBinding:
    """Build the immutable answer binding from a persisted reconciliation and Run.

    Args:
        connection: Connection already inside the trusted entry's transaction or read scope.
        reconciliation_id: Persisted obligation identity, e.g. ``rec-ch12-export``.

    Returns:
        ``ObligationBinding`` containing the derived approval id, owning session,
        source Attempt, canonical target and digest, reason, and current waiver/resolve flags.

    Raises:
        PreconditionFailed: If the reconciliation or its Run does not exist.

    Example:
        Reading ``rec-ch12-export`` for ``run-novel7-ch12-export`` yields the
        session that owns the chapter Run and target digest the submission must cite."""
    occurrence = lookups.read_reconciliation(connection, reconciliation_id)
    run = lookups.read_run(connection, occurrence.run_id)
    return ObligationBinding(
        reconciliation_id=occurrence.reconciliation_id,
        approval_id=approval_id_of(occurrence.reconciliation_id),
        session_id=run.session_id,
        source_attempt_id=occurrence.source_attempt_id,
        target_identity_json=occurrence.target_identity_json,
        target_identity_digest=occurrence.target_identity_digest,
        reason=occurrence.reason,
        waivable=remote_stop_waivable(
            reason=str(occurrence.reason), stage=str(run.stage),
            cancellation=str(run.contract.cancellation),
            verdict=None if run.verdict is None else str(run.verdict.verdict),
            terminal_reason=None if run.verdict is None else str(run.verdict.terminal_reason),
        ),
        resolvable=occurrence.reason is not ReconciliationReason.REMOTE_UNCONFIRMED,
    )


def session_principal_actor(connection: sqlite3.Connection, session_id: str) -> str | None:
    """Read the principal actor recorded when a session was created.

    Args:
        connection: Caller-owned connection; this function performs no separate transaction.
        session_id: Session whose creator principal is required, e.g. ``session-novel7``.

    Returns:
        ``"principal:<id>"`` from the session's ``SessionCreated`` event, or
        ``None`` when no principal authority was recorded.

    Example:
        A trusted decision entry for ``session-novel7`` uses the returned actor on
        ``EffectDecisionSubmitted`` so the audit event is attributed to its principal."""
    return session_authority.principal_actor(connection, session_id)


def decide_in_transaction(
    connection: sqlite3.Connection,
    *,
    session_id: str,
    submitted_event_id: str,
    now_us: int,
) -> DecisionResult:
    """Apply a submitted effect-decision event on the transaction that appended it.

    The caller must append ``EffectDecisionSubmitted`` first on this same connection,
    then commit the event and decision result together. If deciding fails, the caller
    rolls back both; this helper never commits independently.

    Args:
        connection: Entry-owned write transaction containing the submitted event.
        session_id: Session whose stream contains the event.
        submitted_event_id: Exact event identity to verify and decide.
        now_us: Caller-supplied decision instant in microseconds.

    Returns:
        ``DecisionResult`` describing the disposition and delivery result for the
        answer; the trusted entry commits it with the appended event.

    Raises:
        PreconditionFailed: If the event is refused by the current obligation state
            or authority.
        DecisionIntegrityFault: If a persisted disposition conflicts with the
            submitted event.

    Example:
        For ``session-novel7`` the entry appends a RESOLVE assertion for
        ``rec-ch12-export`` and passes that event id here. On success, the entry
        commits the returned result with the event; on refusal, it rolls back both.
    """
    return decide_reconciliation_participant(
        connection,
        HumanDecision(session_id=session_id, submitted_event_id=submitted_event_id),
        now_us=now_us,
    )


def decidable_obligations(
    database: ControlDatabase, session_id: str, *, now_us: int
) -> tuple[DecidableObligation, ...]:
    """List currently answerable obligations owned by one session.

    This is a read-only display snapshot using the same opening predicate as the
    command. Eligibility can change after the read, so the deciding transaction
    rechecks it before writing.

    Args:
        database: Control database used for a short-lived read connection.
        session_id: Session whose open obligations to display, e.g. ``session-novel7``.
        now_us: Instant at which liveness and deadlines are evaluated.

    Returns:
        Tuple ordered by reconciliation id. Each item carries its binding, waiver
        status and detail; empty means no currently answerable item was found.

    Example:
        At the decision screen for ``session-novel7``, an open chapter export
        reconciliation appears with its target binding; a reconciliation owned by
        another session is filtered out."""
    connection = database.connect()
    try:
        found: list[DecidableObligation] = []
        for subject in lookups.open_reconciliation_subjects(connection, now_us=now_us):
            if not subject.human_may_decide:
                continue
            binding = obligation_binding(connection, subject.subject)
            if binding.session_id != session_id:
                continue
            found.append(
                DecidableObligation(binding=binding, waived=subject.waived, detail=subject.detail)
            )
        return tuple(found)
    finally:
        connection.close()


__all__ = [
    "DecidableObligation",
    "ObligationBinding",
    "PreconditionFailed",
    "decidable_obligations",
    "decide_in_transaction",
    "obligation_binding",
    "session_principal_actor",
]
