"""The trusted entry of the human decision channel (Q23 design §3.4, §5.1).

A person answers one durable reconciliation obligation: RESOLVE (what they
assert happened at the affected end) or WAIVE (they accept the effect stays
unknown). The entry makes the answer and the obligation's disposition one
commit, on the control database the session stream shares:

1. check the caller is the session's principal (§3.4 contract);
2. bind the answer to the obligation (session, source Attempt, target digest);
3. append ``EffectDecisionSubmitted`` under ``principal:<id>`` — the event id is
   derived from the answer's digest, so replaying the same answer names the
   same event and a different answer a different one;
4. let ``durable_control`` verify that event and decide it on this connection;
5. on a first decision, append ``EffectDecisionOutcome`` beside it;
6. commit, and only then report: APPLIED returns, SUPERSEDED or CONFLICT
   raises :class:`EffectDecisionConflict` — the conflict record is already
   committed (R11, R19).

A refusal rolls back both events. Answering never starts a turn and never
touches a running one (R3). The principal check is the same trust the entry
places in starting a user turn: a guardrail for trusted code, not
authentication.
"""

from __future__ import annotations

from collections.abc import Callable

from control_plane.database import ControlDatabase
from durable_control.caller.decisions import (
    DecidableObligation,
    decidable_obligations,
    decide_in_transaction,
    obligation_binding,
    session_principal_actor,
)
from durable_control.errors import PreconditionFailed
from durable_control.model.human_decision import (
    DecisionDelivery,
    DecisionKind,
    DecisionOutcome,
    DecisionResult,
    HumanAnswer,
    SubmittedDecision,
    answer_digest_of,
    outcome_event_id_of,
    submitted_event_id_of,
)
from main_agent.durable_v2.risk_notices import UnregisteredRiskNotice, require_registered
from main_agent.events import EventType, SessionEventDraft
from main_agent.session_store import SessionStore

#: Actor of the outcome event: the durable control plane's disposition.
OUTCOME_ACTOR = "durable_control"

#: Named points a test may fail at, in order (acceptance A-7).
FAULT_POINTS = ("after_submitted", "after_decision", "after_outcome")


class EffectDecisionRefused(Exception):
    """The decision was refused before anything was written; both events rolled back.

    Example:
        The decision entry raises this before any event commits when the
        caller is not the session principal or the answer fails validation.
    """


class EffectDecisionConflict(Exception):
    """The answer lost to a conclusion already adopted; its record was committed.

    Attributes:
        result: The committed outcome (SUPERSEDED or CONFLICT) and delivery.

    Args:
        result: Committed ``DecisionResult`` describing the obligation's
            ``SUPERSEDED`` or ``CONFLICT`` outcome and delivery state.

    Example:
        A late answer that loses to an already adopted reconciliation outcome
        raises this error with the committed conflict result on ``error.result``.
    """

    def __init__(self, result: DecisionResult) -> None:
        """Keep the committed result.

        Args:
            result: The already committed outcome and its delivery, attached to
                the exception for callers that need to explain the conflict.

        Returns:
            ``None``; the base exception message is initialized and
            ``self.result`` retains the committed decision.

        Example:
            The exception message identifies the reconciliation ID, outcome,
            and delivery from the supplied result.
        """
        super().__init__(
            f"decision on {result.reconciliation_id!r} recorded as {result.outcome} "
            f"({result.delivery})"
        )
        self.result = result


def _no_fault(point: str) -> None:
    """Fail nowhere.

    Args:
        point: Named fault-injection point reached by the decision flow, one of
            ``"after_submitted"``, ``"after_decision"``, or ``"after_outcome"``.

    Returns:
        ``None``; this production default fault hook never raises.

    Example:
        The decision service invokes ``_no_fault("after_submitted")`` by
        default and proceeds to the control-plane decision step.
    """
    del point


def decide_effect(
    store: SessionStore,
    database: ControlDatabase,
    *,
    session_id: str,
    principal_id: str,
    reconciliation_id: str,
    answer: HumanAnswer,
    now_us: int,
    fault: Callable[[str], None] = _no_fault,
) -> DecisionResult:
    """Record a person's answer and the obligation's disposition in one commit.

    Args:
        store: SessionStore whose event log uses the same database transaction
            as the reconciliation rows.
        database: ControlDatabase opened for the workspace whose principal and
            obligation are being checked.
        session_id: Session that owns the reconciliation, e.g.
            ``"session-novel-17"``.
        principal_id: Answering user; it must match the session's stored
            principal, e.g. ``"author-7"``.
        reconciliation_id: Open obligation being answered, e.g.
            ``"recon-ch12-write-4"``.
        answer: Structured ``HumanAnswer`` resolving the effect or waiving it
            under a registered risk notice.
        now_us: Decision timestamp in integer microseconds, supplied by the
            host's clock.
        fault: Test hook invoked at each named point in ``FAULT_POINTS``; the
            default ``_no_fault`` leaves execution unchanged.

    Returns:
        ``DecisionResult`` with ``APPLIED`` outcome for a first or identical
        replayed answer. The submitted answer and any first-decision outcome
        event are committed atomically before this result is returned.

    Raises:
        EffectDecisionRefused: If the caller is not the principal, the waiver
        names an unregistered notice, or the control database refuses;
        nothing was written.
        EffectDecisionConflict: If the answer lost; its record is committed.

    Example:
        When author ``author-7`` resolves ``recon-ch12-write-4`` for
        ``session-novel-17``, the function returns an ``APPLIED``
        ``DecisionResult`` after committing the submitted and outcome events
        together. A conflicting late response raises only after its conflict
        record has committed.
    """
    if answer.kind is DecisionKind.WAIVE:
        try:
            require_registered(answer.risk_notice_id, answer.risk_notice_digest)
        except UnregisteredRiskNotice as error:
            raise EffectDecisionRefused(str(error)) from error
    actor = f"principal:{principal_id}"
    try:
        with database.transaction() as connection:
            if session_principal_actor(connection, session_id) != actor:
                raise EffectDecisionRefused("only the session's principal may decide its effects")
            binding = obligation_binding(connection, reconciliation_id)
            if binding.session_id != session_id:
                raise EffectDecisionRefused("the obligation belongs to another session")
            digest = answer_digest_of(binding.approval_id, answer, actor)
            submitted = SubmittedDecision(
                approval_id=binding.approval_id,
                reconciliation_id=binding.reconciliation_id,
                source_attempt_id=binding.source_attempt_id,
                target_identity_digest=binding.target_identity_digest,
                answer=answer,
                answer_digest=digest,
            )
            event_id = submitted_event_id_of(binding.approval_id, digest)
            store.event_log.append_many_participant(
                connection,
                session_id,
                (
                    SessionEventDraft(
                        event_type=EventType.EFFECT_DECISION_SUBMITTED,
                        payload=submitted.payload(),
                        actor=actor,
                        event_id=event_id,
                    ),
                ),
            )
            fault("after_submitted")
            result = decide_in_transaction(
                connection, session_id=session_id, submitted_event_id=event_id, now_us=now_us
            )
            fault("after_decision")
            if result.delivery is DecisionDelivery.FIRST:
                store.event_log.append_many_participant(
                    connection,
                    session_id,
                    (
                        SessionEventDraft(
                            event_type=EventType.EFFECT_DECISION_OUTCOME,
                            payload={
                                "submitted_event_id": event_id,
                                "reconciliation_id": result.reconciliation_id,
                                "outcome": str(result.outcome),
                            },
                            actor=OUTCOME_ACTOR,
                            event_id=outcome_event_id_of(event_id),
                        ),
                    ),
                )
            fault("after_outcome")
    except PreconditionFailed as error:
        raise EffectDecisionRefused(str(error)) from error
    if result.outcome is not DecisionOutcome.APPLIED:
        raise EffectDecisionConflict(result)
    return result


def decidable_effects(
    database: ControlDatabase, session_id: str, *, now_us: int
) -> tuple[DecidableObligation, ...]:
    """Return the obligations a person may answer now, for display.

    Args:
        database: ControlDatabase containing the session and reconciliation
            state to display.
        session_id: Session whose currently answerable obligations are listed,
            e.g. ``"session-novel-17"``.
        now_us: Current host time in microseconds, used to exclude expired
            obligations.

    Returns:
        Tuple of ``DecidableObligation`` records safe to present for an answer
        at ``now_us``; an empty tuple means there are none.

    Example:
        The reconciliation screen asks this function for
        ``"session-novel-17"`` and shows only unresolved, unexpired obligations.
    """
    return decidable_obligations(database, session_id, now_us=now_us)


__all__ = [
    "EffectDecisionConflict",
    "EffectDecisionRefused",
    "FAULT_POINTS",
    "decidable_effects",
    "decide_effect",
]
