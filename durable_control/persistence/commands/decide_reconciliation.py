"""``decide_reconciliation``: apply a person's decision about one obligation (Q23 design §5.2).

The application's trusted entry holds the transaction: it appends
``EffectDecisionSubmitted`` under the session principal's actor and then calls
:func:`decide_reconciliation_participant` on the same connection — the mirror
of ruling D5, where ``create_run`` verifies ``AgentRunStarted`` in its own
transaction. Nothing here trusts the request beyond the event id it names: the
conclusion, the obligation and the principal are all read from that event and
checked against the session and the obligation row.

Order of the checks (R22):

1. **The submission's identity, which never changes** — the event exists in
   this session, was written under the session principal's actor, and its id,
   approval and answer digest agree with its payload. Checked on every call,
   including a replay, so a stored disposition is never handed to a request
   that names the wrong session or a tampered event.
2. **Replay** — if this event already has a disposition (an obligation it
   closed, a waiver it wrote, or a conflict it lost), the record is checked
   against the event and its original outcome is returned as ``REPLAYED``
   without re-checking what changes over time (archiving, the opening
   condition, the obligation's current state).
3. **A first decision** — the event must match the obligation row and the
   session must be open. An obligation already closed yields a committable
   conflict record (``CONFLICT`` against a person's adopted answer,
   ``SUPERSEDED`` against an execution); otherwise the opening condition
   (``human_decision_refusal``) must hold, and the obligation is RESOLVED as a
   ``HUMAN_ASSERTION`` or waived (W2: it stays OPEN).

A refusal raises and writes nothing; the caller's session event rolls back with
it. A conflict is *returned*, so the caller commits the record and reports the
conflict only afterwards (R11). No Run, Attempt or verdict is touched.
"""

from __future__ import annotations

import json
import sqlite3

from control_plane.database import ControlDatabase
from durable_control.errors import (
    DecisionIntegrityFault,
    InvariantViolation,
    PreconditionFailed,
)
from durable_control.model.enums import (
    EventType,
    EvidenceProvenance,
    ReconciliationClosedBy,
    ReconciliationConflictKind,
    ReconciliationReason,
    ReconciliationResolutionKind,
    ReconciliationState,
)
from durable_control.model.evidence import ResolutionEvidence, canonical_json, digest_of
from durable_control.model.human_decision import (
    DecisionDelivery,
    DecisionKind,
    DecisionOutcome,
    DecisionResult,
    SubmittedDecision,
    answer_digest_of,
    approval_id_of,
    split_submitted_event_id,
)
from durable_control.persistence import internals, session_authority
from durable_control.persistence.commands.conflict_records import prevailing_of, record_conflict
from durable_control.persistence.reconciliation_authority import (
    HumanDecision,
    human_decision_refusal,
    remote_stop_waivable,
)
from durable_control.ports import FaultPoints

COMMAND = "decide_reconciliation"

_OUTCOME_OF_CONFLICT = {
    ReconciliationConflictKind.CONFLICT: DecisionOutcome.CONFLICT,
    ReconciliationConflictKind.SUPERSEDED: DecisionOutcome.SUPERSEDED,
}


def open_decide_reconciliation(
    database: ControlDatabase,
    decision: HumanDecision,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> DecisionResult:
    """Open a write transaction and apply an existing session decision event.

    The event must already be persisted in the same control database. The wrapper
    verifies its actor and payload; it does not create or accept a free-form answer.

    Args:
        database: Durable control database containing the Session, submission event,
            and obligation rows.
        decision: Session id and immutable ``EffectDecisionSubmitted`` event id.
        now_us: Injected clock instant used for resolution, waiver, or conflict rows.
        faults: Optional named injector for disposition, event, and activity writes.

    Returns:
        ``DecisionResult``. A first accepted resolution or waiver is APPLIED; a valid
        answer that lost to an earlier disposition is CONFLICT or SUPERSEDED; an
        already recorded event returns its original result with REPLAYED delivery.

    Raises:
        PreconditionFailed: The event/session/actor/binding is invalid, the session is
            archived, the opening gate refuses a new answer, or a waiver is ineligible.
        DecisionIntegrityFault: A stored disposition disagrees with its immutable event.

    Example:
        The Q23 fixture commits ``EffectDecisionSubmitted`` for ``run-1-recon`` in
        ``session-1``; passing that event id here applies its ``RESOLVED_NOT`` answer,
        and repeating it returns the recorded result with REPLAYED delivery."""
    return internals.commit(
        database,
        lambda connection: decide_reconciliation_participant(
            connection, decision, now_us=now_us, faults=faults
        ),
    )


def decide_reconciliation_participant(
    connection: sqlite3.Connection,
    decision: HumanDecision,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> DecisionResult:
    """Verify the immutable event and apply, replay, or persist its disposition.

    This participant never begins, commits, or rolls back. A refusal raises so its
    caller can roll back the event and all work in the surrounding transaction. A
    losing answer returns a conflict result after writing the conflict, allowing the
    caller to commit and report that outcome.

    Args:
        connection: Caller-owned write transaction containing the submitted event.
        decision: Verified by lookup, a ``HumanDecision`` naming session and event id.
        now_us: Persisted-clock instant for a first resolution, waiver, or conflict.
        faults: Optional named injector for transactional writes.

    Returns:
        ``DecisionResult`` with obligation id, business outcome and FIRST/REPLAYED
        delivery. Only first dispositions bump activity; replay reads the original
        disposition without writes.

    Raises:
        PreconditionFailed: Event type, session, principal, approval, answer digest,
            target binding, session state, opening gate, or waiver eligibility fails.
        DecisionIntegrityFault: Existing disposition is inconsistent with the event.

    Example:
        The Q23 test appends the event for ``run-1-recon`` and calls this participant
        on that transaction's connection. Its ``RESOLVED_NOT`` answer commits with
        the resolution; a refused event raises so its Session row is rolled back too."""
    submitted, principal = _verified_submission(connection, decision)
    replay = _replayed(connection, decision.submitted_event_id, submitted, principal)
    if replay is not None:
        return replay
    occurrence = _matching_obligation(connection, decision, submitted)
    if ReconciliationState(str(occurrence["state"])) is ReconciliationState.RESOLVED:
        kind, prevailing = prevailing_of(occurrence)
        return _lose(
            connection, faults, occurrence, decision, submitted, principal,
            kind=kind, prevailing_ref=prevailing, now_us=now_us,
        )
    refusal = human_decision_refusal(connection, occurrence)
    if refusal is not None:
        raise PreconditionFailed(f"a person may not decide this obligation now: {refusal}")
    if submitted.answer.kind is DecisionKind.RESOLVE:
        _resolve(connection, faults, occurrence, decision, submitted, principal, now_us=now_us)
    else:
        waived = _existing_waiver(connection, str(occurrence["reconciliation_id"]))
        if waived is not None:
            return _lose(
                connection, faults, occurrence, decision, submitted, principal,
                kind=ReconciliationConflictKind.CONFLICT,
                prevailing_ref=str(waived["decision_event_id"]),
                now_us=now_us,
            )
        _waive(connection, faults, occurrence, decision, submitted, principal, now_us=now_us)
    internals.bump_activity_version(connection, faults, command=COMMAND, now_us=now_us)
    return DecisionResult(
        reconciliation_id=str(occurrence["reconciliation_id"]),
        outcome=DecisionOutcome.APPLIED,
        delivery=DecisionDelivery.FIRST,
    )


# --------------------------------------------------------------------------- #
# 1. The submission's identity
# --------------------------------------------------------------------------- #


def _verified_submission(
    connection: sqlite3.Connection, decision: HumanDecision
) -> tuple[SubmittedDecision, str]:
    """Validate event, principal, payload, approval and answer-digest bindings.

    This runs before replay lookup too, preventing a caller from using a stored
    disposition with a different session or a tampered event.

    Args:
        connection: Caller-owned transaction used to read the event and Session row.
        decision: Session id and submitted event id supplied by the application.

    Returns:
        A pair of parsed ``SubmittedDecision`` and the Session principal actor string.

    Raises:
        PreconditionFailed: Event is absent, has the wrong type/session/actor, has a
            malformed payload, binds another approval, disagrees with its event id,
            or carries an answer digest that does not verify.

    Example:
        For the Q23 ``run-1-recon`` invoice-42 answer, the submitted event id must
        encode the approval and digest from its payload, and its actor must equal
        ``principal:user-1``, the principal read for ``session-1``."""
    event = session_authority.read_event(connection, decision.submitted_event_id)
    if event is None:
        raise PreconditionFailed(f"no session event {decision.submitted_event_id!r}")
    if str(event["event_type"]) != session_authority.EFFECT_DECISION_SUBMITTED:
        raise PreconditionFailed(f"{decision.submitted_event_id!r} is not a submitted decision")
    if str(event["session_id"]) != decision.session_id:
        raise PreconditionFailed(
            f"{decision.submitted_event_id!r} belongs to another session than "
            f"{decision.session_id!r}"
        )
    principal = session_authority.principal_actor(connection, decision.session_id)
    if principal is None or str(event["actor"]) != principal:
        raise PreconditionFailed("the decision was not written under the session principal")
    try:
        submitted = SubmittedDecision.from_payload_json(str(event["payload_json"]))
        approval_id, digest = split_submitted_event_id(decision.submitted_event_id)
    except InvariantViolation as error:
        raise PreconditionFailed(f"malformed decision event: {error}") from error
    if submitted.approval_id != approval_id_of(submitted.reconciliation_id):
        raise PreconditionFailed("the decision's approval is not the obligation's")
    if (approval_id, digest) != (submitted.approval_id, submitted.answer_digest):
        raise PreconditionFailed("the decision's event id does not name its payload")
    if answer_digest_of(submitted.approval_id, submitted.answer, principal) != digest:
        raise PreconditionFailed("the decision's answer does not match its digest")
    return submitted, principal


# --------------------------------------------------------------------------- #
# 2. Replay
# --------------------------------------------------------------------------- #


def _replayed(
    connection: sqlite3.Connection,
    event_id: str,
    submitted: SubmittedDecision,
    principal: str,
) -> DecisionResult | None:
    """Rebuild a prior disposition for this verified event id, if one exists.

    Replay deliberately skips time-varying checks such as whether the Session is now
    archived or the obligation's opening gate still holds.

    Args:
        connection: Caller-owned transaction used to read resolution, waiver and
            conflict records for the submitted event.
        event_id: Immutable ``EffectDecisionSubmitted`` event id already verified.
        submitted: Parsed decision payload whose bindings and digest were verified.
        principal: Session principal actor verified against the event.

    Returns:
        ``DecisionResult`` with REPLAYED delivery when exactly one matching
        disposition exists; ``None`` when this event has no disposition yet.

    Raises:
        DecisionIntegrityFault: Multiple dispositions exist, or the stored obligation,
            answer digest, or principal differs from the verified event.

    Example:
        Retrying the Q23 ``run-1-recon`` event after its invoice-42 resolution returns
        the original APPLIED outcome with REPLAYED delivery and does not append a
        second reconciliation event."""
    found: list[tuple[DecisionOutcome, str, str, str]] = []
    for row in connection.execute(
        "SELECT * FROM durable_reconciliations WHERE decision_event_id = ?", (event_id,)
    ).fetchall():
        human = _human_block(row)
        found.append(
            (
                DecisionOutcome.APPLIED,
                str(row["reconciliation_id"]),
                str(human.get("answer_digest", "")),
                str(human.get("principal_actor", "")),
            )
        )
    for row in connection.execute(
        "SELECT * FROM durable_reconciliation_waivers WHERE decision_event_id = ?", (event_id,)
    ).fetchall():
        found.append(
            (
                DecisionOutcome.APPLIED,
                str(row["reconciliation_id"]),
                str(row["answer_digest"]),
                str(row["principal_actor"]),
            )
        )
    for row in connection.execute(
        """
        SELECT * FROM durable_reconciliation_conflicts
         WHERE submitter_kind = ? AND submitter_ref = ?
        """,
        (str(ReconciliationClosedBy.HUMAN_DECISION), event_id),
    ).fetchall():
        found.append(
            (
                _OUTCOME_OF_CONFLICT[ReconciliationConflictKind(str(row["kind"]))],
                str(row["reconciliation_id"]),
                str(row["content_digest"]),
                str(row["principal_actor"]),
            )
        )
    if not found:
        return None
    if len(found) > 1:
        raise DecisionIntegrityFault(f"decision {event_id!r} has {len(found)} dispositions")
    outcome, reconciliation_id, answer_digest, actor = found[0]
    if (reconciliation_id, answer_digest, actor) != (
        submitted.reconciliation_id,
        submitted.answer_digest,
        principal,
    ):
        raise DecisionIntegrityFault(
            f"the disposition of decision {event_id!r} does not match its event"
        )
    return DecisionResult(
        reconciliation_id=reconciliation_id,
        outcome=outcome,
        delivery=DecisionDelivery.REPLAYED,
    )


def _human_block(row: sqlite3.Row) -> dict[str, object]:
    """Read the optional human provenance object from a reconciliation row.

    Malformed JSON or a missing/non-object ``human`` field is treated as absent here;
    replay validation then detects that the required provenance does not match.

    Args:
        row: SQLite reconciliation row whose ``resolution_json`` may contain a
            ``human`` mapping.

    Returns:
        Mapping of the stored human fields, or an empty mapping when the JSON or
        nested field is not an object.

    Example:
        The Q23 ``run-1-recon`` resolution stores its event id, answer digest and
        ``principal:user-1`` in ``resolution_json['human']``; replay compares those
        values with the event and ``session-1`` principal."""
    try:
        body = json.loads(str(row["resolution_json"] or "{}"))
    except ValueError:
        return {}
    human = body.get("human") if isinstance(body, dict) else None
    return human if isinstance(human, dict) else {}


# --------------------------------------------------------------------------- #
# 3. A first decision
# --------------------------------------------------------------------------- #


def _matching_obligation(
    connection: sqlite3.Connection, decision: HumanDecision, submitted: SubmittedDecision
) -> sqlite3.Row:
    """Load the obligation and match all event-to-row identity bindings.

    The session must still be open for a first disposition. A closed obligation is
    returned here so the caller can record a losing answer as a conflict.

    Args:
        connection: Caller-owned transaction used for reconciliation, Run and Session reads.
        decision: Session id and verified event id submitted by the caller.
        submitted: Verified payload naming reconciliation, source Attempt and target digest.

    Returns:
        Persisted reconciliation ``sqlite3.Row`` after its Run session, source Attempt,
        target identity digest and open-session binding pass.

    Raises:
        PreconditionFailed: Obligation is missing, belongs to another session, has a
            different source Attempt or target, or its Session is archived.

    Example:
        A decision for Q23 ``run-1-recon`` is refused if its event names another
        source Attempt or invoice-42 target digest, even when the reconciliation id
        still matches."""
    occurrence = connection.execute(
        "SELECT * FROM durable_reconciliations WHERE reconciliation_id = ?",
        (submitted.reconciliation_id,),
    ).fetchone()
    if occurrence is None:
        raise PreconditionFailed(f"no reconciliation {submitted.reconciliation_id!r}")
    run = internals.load_run_row(connection, str(occurrence["run_id"]))
    if str(run["session_id"]) != decision.session_id:
        raise PreconditionFailed("the obligation belongs to another session")
    if str(occurrence["source_attempt_id"]) != submitted.source_attempt_id:
        raise PreconditionFailed("the decision names another source attempt")
    if str(occurrence["target_identity_digest"]) != submitted.target_identity_digest:
        raise PreconditionFailed("the decision names another target")
    session_authority.require_open_session(connection, decision.session_id)
    return occurrence


def _existing_waiver(connection: sqlite3.Connection, reconciliation_id: str) -> sqlite3.Row | None:
    """Find the existing waiver row for one obligation.

    Args:
        connection: Caller-owned transaction used to query waiver state.
        reconciliation_id: Stable identity of the obligation being decided.

    Returns:
        Waiver ``sqlite3.Row`` when one is stored, or ``None`` when no waiver exists.

    Example:
        If Q23 ``run-1-recon`` already has its ``effect-waiver/v1`` waiver event, a
        later contradictory waiver answer becomes a conflict referencing that event."""
    return connection.execute(
        "SELECT * FROM durable_reconciliation_waivers WHERE reconciliation_id = ?",
        (reconciliation_id,),
    ).fetchone()


def _lose(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    occurrence: sqlite3.Row,
    decision: HumanDecision,
    submitted: SubmittedDecision,
    principal: str,
    *,
    kind: ReconciliationConflictKind,
    prevailing_ref: str,
    now_us: int,
) -> DecisionResult:
    """Persist a valid answer that lost to a prior resolution or waiver.

    The winner remains authoritative. Returning a conflict result is intentional so
    the enclosing session transaction commits the conflict instead of rolling it back.

    Args:
        connection: Caller-owned write transaction for the conflict and its audit event.
        faults: Optional injector for conflict/event/activity write points.
        occurrence: Obligation row whose winning disposition must remain unchanged.
        decision: Verified session/event credential for the losing submission.
        submitted: Verified answer and answer digest from the immutable event.
        principal: Session principal actor verified for this event.
        kind: ``CONFLICT`` or ``SUPERSEDED`` classification of the prior winner.
        prevailing_ref: Winning decision event or execution reference retained in the record.
        now_us: Persisted-clock instant used for conflict and activity writes.

    Returns:
        FIRST-delivery ``DecisionResult`` with the mapped CONFLICT or SUPERSEDED
        outcome. It never replaces the winning resolution or waiver.

    Example:
        If Q23 ``run-1-recon`` was already resolved as ``EFFECT_NOT_OCCURRED``, a
        later contrary answer records a losing conflict against that resolution while
        preserving the stored invoice-42 finding."""
    record_conflict(
        connection,
        faults,
        command=COMMAND,
        occurrence=occurrence,
        submitter_kind=ReconciliationClosedBy.HUMAN_DECISION,
        submitter_ref=decision.submitted_event_id,
        principal_actor=principal,
        content_digest=submitted.answer_digest,
        kind=kind,
        prevailing_ref=prevailing_ref,
        now_us=now_us,
    )
    internals.bump_activity_version(connection, faults, command=COMMAND, now_us=now_us)
    return DecisionResult(
        reconciliation_id=str(occurrence["reconciliation_id"]),
        outcome=_OUTCOME_OF_CONFLICT[kind],
        delivery=DecisionDelivery.FIRST,
    )


def _resolve(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    occurrence: sqlite3.Row,
    decision: HumanDecision,
    submitted: SubmittedDecision,
    principal: str,
    *,
    now_us: int,
) -> None:
    """Resolve an eligible effect doubt with the human's event-backed assertion.

    Evidence uses the target identity already persisted on the obligation; the answer
    cannot substitute another target. The caller adds the activity bump after this
    resolution and commits it with the decision disposition.

    Args:
        connection: Caller-owned transaction for the obligation and audit event writes.
        faults: Optional injector for the resolution update and event append.
        occurrence: OPEN obligation row whose target is the one shown to the human.
        decision: Verified event credential stored as ``decision_event_id``.
        submitted: Verified structured answer and its digest.
        principal: Verified Session principal actor persisted as provenance.
        now_us: Persisted-clock instant for resolution and audit event.

    Returns:
        ``None`` after writing RESOLVED state, HUMAN_ASSERTION provenance, human
        metadata and the reconciliation event in the caller's transaction.

    Raises:
        PreconditionFailed: Obligation is a remote-stop doubt, answer claims
            REMOTE_STOP_CONFIRMED, or the optimistic OPEN/version update loses a race.

    Example:
        In the Q23 fixture, ``RESOLVED_NOT`` with statement ``I checked: no invoice
        was sent`` resolves ``run-1-recon`` against its stored ``{"invoice": "42"}``
        target and records the event and ``principal:user-1`` as provenance."""
    if ReconciliationReason(str(occurrence["reason_code"])) is ReconciliationReason.REMOTE_UNCONFIRMED:
        raise PreconditionFailed("a person's assertion cannot confirm a remote stop")
    answer = submitted.answer
    assert answer.resolution_kind is not None
    if answer.resolution_kind is ReconciliationResolutionKind.REMOTE_STOP_CONFIRMED:
        raise PreconditionFailed("remote-stop confirmation cannot resolve an effect doubt")
    evidence = ResolutionEvidence(
        kind=answer.resolution_kind,
        observed_target=str(occurrence["target_identity_json"]),
        detail=answer.statement,
    )
    body = canonical_json(
        {
            **evidence.payload(),
            "provenance": str(EvidenceProvenance.HUMAN_ASSERTION),
            "human": {
                "decision_event_id": decision.submitted_event_id,
                "answer_digest": submitted.answer_digest,
                "principal_actor": principal,
            },
        }
    )
    faults.check(f"{COMMAND}.resolve")
    cursor = connection.execute(
        """
        UPDATE durable_reconciliations
           SET state = ?, resolution_kind = ?, resolution_json = ?, resolution_digest = ?,
               submitted_by = ?, resolved_at_us = ?, closed_by_kind = ?,
               decision_event_id = ?, version = version + 1
         WHERE reconciliation_id = ? AND state = ? AND version = ?
        """,
        (
            str(ReconciliationState.RESOLVED),
            str(answer.resolution_kind),
            body,
            digest_of(body),
            f"human:{principal}",
            now_us,
            str(ReconciliationClosedBy.HUMAN_DECISION),
            decision.submitted_event_id,
            str(occurrence["reconciliation_id"]),
            str(ReconciliationState.OPEN),
            int(occurrence["version"]),
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("reconciliation was resolved by another connection")
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=f"{occurrence['reconciliation_id']}:resolved",
        event_type=EventType.RECONCILIATION_SUBMITTED,
        run_id=str(occurrence["run_id"]),
        attempt_id=str(occurrence["source_attempt_id"]),
        aggregate_version=int(occurrence["version"]) + 1,
        occurred_at_us=now_us,
        payload={
            "resolution_kind": str(answer.resolution_kind),
            "closed_by_kind": str(ReconciliationClosedBy.HUMAN_DECISION),
            "provenance": str(EvidenceProvenance.HUMAN_ASSERTION),
        },
    )


def _waive(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    occurrence: sqlite3.Row,
    decision: HumanDecision,
    submitted: SubmittedDecision,
    principal: str,
    *,
    now_us: int,
) -> None:
    """Record an eligible human waiver without resolving the obligation.

    The waiver row and audit event commit with the decision event. The reconciliation
    remains OPEN, so its uncertainty stays visible to later projections.

    Args:
        connection: Caller-owned transaction for waiver and audit writes.
        faults: Optional injector for waiver-row and event write points.
        occurrence: OPEN reconciliation row being waived.
        decision: Verified event credential used for waiver provenance.
        submitted: Verified waiver answer, notice id and answer digest.
        principal: Verified Session principal actor stored on the waiver.
        now_us: Persisted-clock instant for the waiver row and event.

    Returns:
        ``None`` after inserting the waiver and audit event; the occurrence remains OPEN.

    Raises:
        PreconditionFailed: Remote-stop doubt is not waivable under its Run capability
            and verdict, or the notice id uses the wrong prefix for the doubt type.

    Example:
        The Q23 fixture's ``WAIVE`` answer cites ``effect-waiver/v1`` and leaves
        ``run-1-recon`` OPEN; a remote-stop doubt follows its separate capability gate
        and uses the fixture's ``remote-stop-waiver/v1`` notice."""
    if ReconciliationReason(str(occurrence["reason_code"])) is ReconciliationReason.REMOTE_UNCONFIRMED:
        run = internals.load_run_row(connection, str(occurrence["run_id"]))
        if not remote_stop_waivable(
            reason=str(occurrence["reason_code"]), stage=str(run["stage"]),
            cancellation=str(run["cap_cancellation"]), verdict=run["verdict"],
            terminal_reason=run["terminal_reason_code"],
        ):
            raise PreconditionFailed("this remote-stop doubt is not eligible for waiver")
    answer = submitted.answer
    expected_notice = (
        "remote-stop-waiver/" if str(occurrence["reason_code"]) == "REMOTE_UNCONFIRMED"
        else "effect-waiver/"
    )
    if not answer.risk_notice_id.startswith(expected_notice):
        raise PreconditionFailed("the waiver cites a notice for another kind of doubt")
    faults.check(f"{COMMAND}.waive")
    connection.execute(
        """
        INSERT INTO durable_reconciliation_waivers(
            reconciliation_id, decision_event_id, principal_actor, risk_notice_id,
            risk_notice_digest, reason, answer_digest, waived_at_us
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(occurrence["reconciliation_id"]),
            decision.submitted_event_id,
            principal,
            answer.risk_notice_id,
            answer.risk_notice_digest,
            answer.reason,
            submitted.answer_digest,
            now_us,
        ),
    )
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=f"{occurrence['reconciliation_id']}:waived",
        event_type=EventType.RECONCILIATION_WAIVED,
        run_id=str(occurrence["run_id"]),
        attempt_id=str(occurrence["source_attempt_id"]),
        aggregate_version=int(occurrence["version"]),
        occurred_at_us=now_us,
        payload={"risk_notice_id": answer.risk_notice_id},
    )


__all__ = [
    "COMMAND",
    "decide_reconciliation_participant",
    "open_decide_reconciliation",
]
