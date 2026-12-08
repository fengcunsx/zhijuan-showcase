"""``submit_reconciliation``: close one uncertain-effect occurrence with evidence.

Write set: the occurrence's RESOLVED state, its typed resolution, evidence,
submitter and instant; one event; and the activity version.

Evidence must be about the end the occurrence recorded: the observed target is
compared, canonically, with the recorded target identity inside this
transaction, and a finding about any other end is refused before anything is
written (AD14, rework D2-A).

Who may submit is decided from persisted facts, never from the request: the
submission presents an execution's fence in one of two closed forms, and
``reconciliation_authority.authorize`` checks it is live and has authority over
this obligation; the recorded ``submitted_by`` is generated from that check
(AD14, rework D4). Nothing in the request names a person, a principal or a
binding.

Resolving a reconciliation closes a *fact*. It does not revive the old Run, does
not create an Attempt or a new Run, and does not grant a retry: the old Run may
already have ended in FAILURE, and that verdict stands.

A submission that loses (Q23 design §5.3, R20) is recorded, not merely refused.
The order keeps ADR-0029 §19's replay contract: (1) an identical submission is
answered from its receipt first, even once the fence expired; (2) a differing
submission this execution already lost is answered from its conflict record,
also before any fence check; (3) only a *new* differing submission is
authorized against the live fence, and if the obligation is already closed —
by an execution's receipt or by a person — a conflict record is written and
returned as a committable result. An unauthorized submission still writes
nothing.

The typed closer (``closed_by_kind``) and the evidence's provenance
(``ADAPTER_QUERY`` or ``EXECUTION_REPORTED``) are recorded with the resolution.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any, Mapping

from control_plane.database import ControlDatabase
from durable_control.errors import IdempotencyConflict, PreconditionFailed
from durable_control.model.enums import (
    EventType,
    EvidenceProvenance,
    ReconciliationClosedBy,
    ReconciliationConflictKind,
    ReconciliationResolutionKind,
    ReconciliationState,
)
from durable_control.model.evidence import ResolutionEvidence, canonical_json, digest_of
from durable_control.model.human_decision import DecisionOutcome
from durable_control.persistence.commands.conflict_records import (
    find_conflict,
    prevailing_of,
    record_conflict,
)
from durable_control.persistence import canonical, internals
from durable_control.persistence.reconciliation_authority import (
    OwnerExecution,
    ReconciliationAuthority,
    authorize,
)
from durable_control.persistence.commands.base import (
    CommandOutcome,
    record_submission,
    replayed_envelope,
)
from durable_control.persistence.submission import (
    ContentDigest,
    Replay,
    SubmissionIdentity,
    classify_submission,
    require_exact_keys,
    require_str,
)
from durable_control.ports import FaultPoints

COMMAND = "submit_reconciliation"


@dataclass(frozen=True, slots=True)
class ReconciliationSubmission:
    """Submit one authorized conclusion about an execution's uncertain effect.

    An occurrence is keyed by effect intent and source Attempt, so a later execution
    repeating the same intent is a distinct obligation. The request carries authority
    as a fence-bound closed type, never a free-form submitter identity.

    Args:
        effect_intent_id: Effect recorded by the seal, e.g. ``"charge-42"``. Shape:
            ``str``.
        source_attempt_id: Attempt that created this occurrence, e.g.
            ``"attempt-1"``. Shape: ``str``.
        evidence: Typed statement about the target; DB10 uses EFFECT_NOT_OCCURRED
            for invoice 42. Shape: ``ResolutionEvidence``.
        authority: Live owner execution or later session Agent execution fence.
            Shape: ``ReconciliationAuthority``.
        provenance: How the evidence was obtained. Shape: ``EvidenceProvenance``.

    Example:
        The DB10 ``run-1`` scenario submits evidence for ``charge-42`` from
        ``attempt-1`` with target ``{"invoice":"42"}`` and its live authority; the
        request identifies that occurrence without embedding a user name.
    """

    effect_intent_id: str
    source_attempt_id: str
    evidence: ResolutionEvidence
    authority: ReconciliationAuthority
    #: How the execution obtained the evidence (Q23 design §2.3).
    provenance: EvidenceProvenance = EvidenceProvenance.EXECUTION_REPORTED


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    """Report the durable occurrence and business outcome of one submission.

    Args:
        reconciliation_id: Obligation identity. Shape: ``str``.
        run_id: Run owning the obligation. Shape: ``str``.
        outcome: Command receipt metadata (APPLIED or REPLAYED). Shape:
            ``CommandOutcome``.
        conclusion: Business outcome, APPLIED by default or CONFLICT/SUPERSEDED when
            this authorized submission lost. Shape: ``DecisionOutcome``.

    Example:
        Resolving ``run-1-recon`` first returns APPLIED with its Run id; a later
        authorized conclusion that loses returns CONFLICT or SUPERSEDED while the
        original obligation remains unchanged.
    """

    reconciliation_id: str
    run_id: str
    outcome: CommandOutcome
    conclusion: DecisionOutcome = DecisionOutcome.APPLIED


def open_submit_reconciliation(
    database: ControlDatabase,
    submission: ReconciliationSubmission,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ReconciliationResult:
    """Submit one authorized resolution in a command-owned short transaction.

    The transaction verifies the occurrence, exact canonical target and live
    authority, then resolves it or records an authenticated losing conclusion as a
    durable conflict. Its row changes, event, activity bump, conflict trace and
    receipt commit together. Resolving the fact does not revive the source Run or
    grant it a retry.

    Args:
        database: ControlDatabase owning the reconciliation and receipt rows.
        submission: Typed evidence and execution/session-turn authority for the
            effect occurrence.
        now_us: Injected durable-clock instant used for resolution or conflict.
        faults: Optional write fault injector; production uses its no-fault default.

    Returns:
        ReconciliationResult identifying the occurrence and Run, with APPLIED,
        CONFLICT or SUPERSEDED business conclusion and the command receipt outcome.
        Exact replay returns the first result without a second write.

    Raises:
        FenceRejected: If the presented Worker fence is stale, not RUNNING, or its
            lease is expired.
        PreconditionFailed: If the occurrence/target is missing or mismatched, or
            the live execution/session-turn does not have authority to resolve it.
        IdempotencyConflict: If the same occurrence identity is submitted with
            different evidence or authority content.
        ReceiptCorrupted: If a stored replay result cannot be decoded. Any failure
            rolls back this wrapper's transaction.

    Example:
        ``result = open_submit_reconciliation(database, submission, now_us=5_000_000)``
        For DB10's ``charge-42`` / ``attempt-1`` invoice-42 occurrence, the live
        owner fence returns APPLIED when it resolves the doubt; replay returns the
        same receipt, while a stale fence raises FenceRejected."""
    return internals.commit(
        database,
        lambda connection: submit_reconciliation_participant(
            connection, submission, now_us=now_us, faults=faults
        ),
    )


def submit_reconciliation_participant(
    connection: sqlite3.Connection,
    submission: ReconciliationSubmission,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ReconciliationResult:
    """Authorize and resolve one occurrence inside the caller's transaction.

    Receipt replay is checked before current-state authorization so an identical
    accepted submission remains replayable after its fence expires. A new submission
    must pass live owner/session-turn authority and exact-target validation. If it
    loses to an earlier conclusion, its conflict trace is returned as a committable
    result rather than raised and rolled back; the caller owns commit/rollback.

    Args:
        connection: SQLite connection in the caller-owned transaction.
        submission: Evidence, effect/source Attempt identity and typed execution or
            session-turn authority.
        now_us: Persisted instant used for resolution, conflict and event writes.
        faults: Optional injector for resolution, event, activity and conflict writes.

    Returns:
        ReconciliationResult for an applied resolution, exact replay, or a committed
        CONFLICT/SUPERSEDED trace. Losing submissions do not replace the winning
        obligation resolution.

    Raises:
        FenceRejected: If a new submission's Worker authority is stale or expired.
        PreconditionFailed: If the occurrence, target or authority is invalid.
        IdempotencyConflict: If an identity's accepted evidence/authority content
            differs from the prior receipt.
        ReceiptCorrupted: If an exact replay's stored result is malformed.

    Example:
        The DB10 owner fence resolves ``run-1``'s ``charge-42`` occurrence for
        invoice 42 in the caller transaction. A different authorized conclusion
        arriving after it closes is recorded and returned as CONFLICT; an
        unauthorized or stale submission raises before writing any trace."""
    identity = _identity(submission)
    content = ContentDigest.of(_content(submission))
    try:
        decision = classify_submission(connection, identity, content)
    except IdempotencyConflict:
        decision = None  # another conclusion holds the receipt: this one may lose
    if isinstance(decision, Replay):
        return _decode_result(
            decision.result_payload, outcome=replayed_envelope(connection, decision)
        )
    row = _load_occurrence(connection, submission)
    if str(row["reason_code"]) == "REMOTE_UNCONFIRMED":
        raise PreconditionFailed("remote stop requires a trusted adapter probe")
    if submission.evidence.kind is ReconciliationResolutionKind.REMOTE_STOP_CONFIRMED:
        raise PreconditionFailed("remote-stop confirmation cannot resolve an effect doubt")
    lost = _earlier_loss(connection, row, submission, content)
    if lost is not None:
        return lost
    _check_target(row, submission)
    submitted_by = authorize(connection, submission.authority, row, now_us=now_us)
    if decision is None or ReconciliationState(str(row["state"])) is not ReconciliationState.OPEN:
        return _lose(connection, faults, row, submission, content, now_us=now_us)
    _resolve(
        connection, faults, row=row, submission=submission, submitted_by=submitted_by,
        now_us=now_us,
    )
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=f"{row['reconciliation_id']}:resolved",
        event_type=EventType.RECONCILIATION_SUBMITTED,
        run_id=str(row["run_id"]),
        attempt_id=submission.source_attempt_id,
        aggregate_version=int(row["version"]) + 1,
        occurred_at_us=now_us,
        payload={"resolution_kind": str(submission.evidence.kind)},
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = ReconciliationResult(
        reconciliation_id=str(row["reconciliation_id"]),
        run_id=str(row["run_id"]),
        outcome=CommandOutcome.applied(activity),
    )
    record_submission(
        connection,
        faults,
        identity=identity,
        content=content,
        result_payload=_encode_result(result),
        outcome=result.outcome,
        now_us=now_us,
    )
    return result


def _load_occurrence(
    connection: sqlite3.Connection, submission: ReconciliationSubmission
) -> sqlite3.Row:
    """Load the exact obligation named by the submitted effect and source Attempt.

    Args:
        connection: Caller-owned transaction used for the lookup. Shape:
            ``sqlite3.Connection``.
        submission: Pair of occurrence identities plus evidence. Shape:
            ``ReconciliationSubmission``.

    Returns:
        Persisted reconciliation row for the pair
        ``(effect_intent_id, source_attempt_id)``.

    Raises:
        PreconditionFailed when no such occurrence exists.

    Example:
        ``charge-42`` from ``attempt-1`` selects ``run-1-recon``; the same effect id
        from ``attempt-2`` does not match that earlier execution's obligation.
    """
    row = connection.execute(
        """
        SELECT * FROM durable_reconciliations
         WHERE effect_intent_id = ? AND source_attempt_id = ?
        """,
        (submission.effect_intent_id, submission.source_attempt_id),
    ).fetchone()
    if row is None:
        raise PreconditionFailed(
            f"no reconciliation for effect {submission.effect_intent_id!r} "
            f"from attempt {submission.source_attempt_id!r}"
        )
    return row


def _check_target(row: sqlite3.Row, submission: ReconciliationSubmission) -> None:
    """Require the submission's observed target to match the obligation's recorded identity.

    Args:
        row: Persisted reconciliation row with canonical target JSON. Shape:
            ``sqlite3.Row``.
        submission: Typed evidence and occurrence identity. Shape:
            ``ReconciliationSubmission``.

    Returns:
        ``None`` when canonicalized observed and recorded target identities match.

    Raises:
        PreconditionFailed when observed_target is not valid JSON or identifies a
        different target; irrelevant JSON key order and whitespace are normalized.

    Example:
        For ``charge-42``, evidence targeting invoice 42 matches the stored target;
        invoice 43 is refused before the caller can resolve ``run-1-recon``.
    """
    try:
        observed = canonical_json(json.loads(submission.evidence.observed_target))
    except ValueError as error:
        raise PreconditionFailed(
            "evidence observed target is not a JSON target identity"
        ) from error
    recorded = canonical_json(json.loads(str(row["target_identity_json"])))
    if observed != recorded:
        raise PreconditionFailed(
            "evidence is about another target than the one the reconciliation recorded"
        )


def _identity(submission: ReconciliationSubmission) -> SubmissionIdentity:
    """Build the receipt identity for the exact effect occurrence.

    Args:
        submission: Submitted effect id and source Attempt. Shape:
            ``ReconciliationSubmission``.

    Returns:
        ``SubmissionIdentity`` scoped to command plus
        ``(effect_intent_id, source_attempt_id)``; authority and evidence are content.

    Example:
        The ``charge-42``/``attempt-1`` answer replays under that same occurrence
        identity, while a later ``attempt-2`` occurrence has a separate receipt key.
    """
    return SubmissionIdentity.of(
        COMMAND, submission.effect_intent_id, submission.source_attempt_id
    )


#: What a reconciliation conclusion is addressed by, and what makes it *this* one.
CONTRACT = canonical.SubmissionContract.of(
    command_kind=COMMAND,
    request_type=ReconciliationSubmission,
    identity_paths=("effect_intent_id", "source_attempt_id"),
    exclusions={},
)


def _content(submission: ReconciliationSubmission) -> dict[str, object]:
    """Canonicalize evidence and authority facts that determine this conclusion.

    Args:
        submission: Full typed resolution/authority submission. Shape:
            ``ReconciliationSubmission``.

    Returns:
        JSON-compatible semantic content mapping used for idempotency comparison.

    Example:
        Replaying ``attempt-1``'s EFFECT_NOT_OCCURRED evidence with the same target
        and authority has identical content; changing to EFFECT_OCCURRED conflicts
        under that occurrence receipt.
    """
    return CONTRACT.content(submission)


def _encode_result(result: ReconciliationResult) -> dict[str, object]:
    """Encode the result fields stored in a reconciliation submission receipt.

    Args:
        result: Result from the first accepted submission. Shape:
            ``ReconciliationResult``.

    Returns:
        JSON-compatible mapping containing reconciliation id, state, conclusion,
        closing authority and command outcome fields required by the receipt.

    Example:
        The first ``run-1-recon`` resolution encodes RESOLVED/APPLIED and its typed
        closer so replay can return the same disposition.
    """
    return {"reconciliation_id": result.reconciliation_id, "run_id": result.run_id}


def _decode_result(
    payload: Mapping[str, Any], *, outcome: CommandOutcome
) -> ReconciliationResult:
    """Reconstruct the accepted reconciliation result from its stored receipt.

    Args:
        payload: Stored receipt mapping for the result. Shape: ``Mapping[str, Any]``.
        outcome: Current receipt delivery metadata. Shape: ``CommandOutcome``.

    Returns:
        ``ReconciliationResult`` preserving the original conclusion and closer.

    Raises:
        ReceiptCorrupted when required fields, enums or value shapes do not match
        the receipt contract.

    Example:
        An exact replay for ``run-1-recon`` reconstructs the original RESOLVED/APPLIED
        result instead of recalculating which authority would close it now.
    """
    context = f"{COMMAND} receipt"
    require_exact_keys(
        payload,
        expected=frozenset({"reconciliation_id", "run_id"}),
        context=context,
    )
    return ReconciliationResult(
        reconciliation_id=require_str(payload, "reconciliation_id", context=context),
        run_id=require_str(payload, "run_id", context=context),
        outcome=outcome,
    )


def _submitter_ref(authority: ReconciliationAuthority) -> str:
    """Render the presenting authority as a stable reference for conflict history.

    Args:
        authority: Owner or session-Agent execution authority. Shape:
            ``ReconciliationAuthority``.

    Returns:
        Stable source reference identifying the execution fence, not a human-readable
        submitter name. Shape: ``str``.

    Example:
        A conflict from owner execution ``owner-1-a1`` records that authority's
        stable reference alongside the prevailing conclusion for ``run-1-recon``.
    """
    return f"{authority.fence.run_id}/{authority.fence.attempt_id}"


def _earlier_loss(
    connection: sqlite3.Connection,
    row: sqlite3.Row,
    submission: ReconciliationSubmission,
    content: ContentDigest,
) -> ReconciliationResult | None:
    """Find an exact conflict receipt before current fence authorization.

    Args:
        connection: Caller-owned transaction for the conflict lookup. Shape:
            ``sqlite3.Connection``.
        row: Exact persisted occurrence row. Shape: ``sqlite3.Row``.
        submission: Resubmission to compare with the recorded losing answer. Shape:
            ``ReconciliationSubmission``.
        content: Canonical submission digest used to match the conflict record. Shape:
            ``ContentDigest``.

    Returns:
        Prior conflict ``ReconciliationResult`` when this exact submission already
        lost for the same reconciliation id; otherwise ``None`` and normal
        authorization proceeds.

    Example:
        An identical losing answer for ``run-1-recon`` replays its prior conflict
        after the owner fence expires; a changed answer does not match this digest.
    """
    record = find_conflict(
        connection,
        submitter_kind=_closed_by(submission.authority),
        submitter_ref=_submitter_ref(submission.authority),
        content_digest=content.value,
    )
    if record is None or str(record["reconciliation_id"]) != str(row["reconciliation_id"]):
        return None
    return ReconciliationResult(
        reconciliation_id=str(row["reconciliation_id"]),
        run_id=str(row["run_id"]),
        outcome=CommandOutcome.no_change(internals.read_activity_version(connection)),
        conclusion=_LOSS[ReconciliationConflictKind(str(record["kind"]))],
    )


def _lose(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    row: sqlite3.Row,
    submission: ReconciliationSubmission,
    content: ContentDigest,
    *,
    now_us: int,
) -> ReconciliationResult:
    """Record an authorized conclusion that lost to an existing resolution or waiver.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Fault injector for conflict/event/activity writes. Shape:
            ``FaultPoints``.
        row: Persisted obligation row. Shape: ``sqlite3.Row``.
        submission: Authorized later conclusion. Shape: ``ReconciliationSubmission``.
        content: Canonical semantic content digest for the losing submission. Shape:
            ``ContentDigest``.
        now_us: Conflict record instant. Shape: integer microseconds.

    Returns:
        ``ReconciliationResult`` with the original reconciliation and Run ids,
        CONFLICT or SUPERSEDED conclusion, and newly applied conflict-record outcome;
        it leaves the winning obligation resolution untouched.

    Example:
        If the owner already resolved ``run-1-recon``, an authorized contrary answer
        records a conflict with that prevailing reference but does not replace its
        EFFECT_NOT_OCCURRED result.
    """
    current = _load_occurrence(connection, submission)
    kind, prevailing = prevailing_of(current)
    record_conflict(
        connection,
        faults,
        command=COMMAND,
        occurrence=current,
        submitter_kind=_closed_by(submission.authority),
        submitter_ref=_submitter_ref(submission.authority),
        principal_actor=None,
        content_digest=content.value,
        kind=kind,
        prevailing_ref=prevailing,
        now_us=now_us,
    )
    activity = internals.bump_activity_version(connection, faults, command=COMMAND, now_us=now_us)
    return ReconciliationResult(
        reconciliation_id=str(current["reconciliation_id"]),
        run_id=str(current["run_id"]),
        outcome=CommandOutcome.applied(activity),
        conclusion=_LOSS[kind],
    )


_LOSS = {
    ReconciliationConflictKind.CONFLICT: DecisionOutcome.CONFLICT,
    ReconciliationConflictKind.SUPERSEDED: DecisionOutcome.SUPERSEDED,
}


def _closed_by(authority: ReconciliationAuthority) -> ReconciliationClosedBy:
    """Map the submitted execution authority to the typed occurrence closer.

    Args:
        authority: Fence-bound owner or session Agent authority. Shape:
            ``ReconciliationAuthority``.

    Returns:
        ``ReconciliationClosedBy`` describing which authority class closed the
        obligation.

    Example:
        A live ``OwnerExecution`` fence closing child ``run-1-recon`` records the
        owner closer; a later session Agent fence uses the session-turn closer.
    """
    if isinstance(authority, OwnerExecution):
        return ReconciliationClosedBy.OWNER_EXECUTION
    return ReconciliationClosedBy.SESSION_AGENT_EXECUTION


def _resolve(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    row: sqlite3.Row,
    submission: ReconciliationSubmission,
    submitted_by: str,
    now_us: int,
) -> None:
    """Write the authorized conclusion and provenance for one open occurrence.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Fault injector for the resolution update. Shape: ``FaultPoints``.
        row: OPEN obligation row selected by effect and source Attempt. Shape:
            ``sqlite3.Row``.
        submission: Target evidence and source identity being recorded. Shape:
            ``ReconciliationSubmission``.
        submitted_by: Actor/provenance returned by authority authorization. Shape:
            ``str``.
        now_us: Resolution instant. Shape: integer microseconds.

    Returns:
        ``None`` after updating the occurrence to RESOLVED with its evidence and
        provenance; the outer participant appends the event and activity version in
        the same transaction.

    Raises:
        PreconditionFailed: The row stopped being OPEN or its version changed
            before the conditional update; the caller must roll back the transaction.

    Example:
        In the DB10 owner-resolution case, the ``charge-42`` / ``attempt-1``
        invoice-42 occurrence is recorded as ``EFFECT_NOT_OCCURRED`` with its
        authorized provenance before the command commits the resolution event.
    """
    body = canonical_json(
        {**submission.evidence.payload(), "provenance": str(submission.provenance)}
    )
    faults.check(f"{COMMAND}.resolve")
    cursor = connection.execute(
        """
        UPDATE durable_reconciliations
           SET state = ?, resolution_kind = ?, resolution_json = ?,
               resolution_digest = ?, submitted_by = ?, resolved_at_us = ?,
               closed_by_kind = ?, version = version + 1
         WHERE reconciliation_id = ? AND state = ? AND version = ?
        """,
        (
            str(ReconciliationState.RESOLVED),
            str(submission.evidence.kind),
            body,
            digest_of(body),
            submitted_by,
            now_us,
            str(_closed_by(submission.authority)),
            str(row["reconciliation_id"]),
            str(ReconciliationState.OPEN),
            int(row["version"]),
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("reconciliation was resolved by another connection")
