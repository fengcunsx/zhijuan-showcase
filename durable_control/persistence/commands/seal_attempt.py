"""``seal_attempt``: fix what one execution produced and what the Run owes next.

Sealing does not release the execution position — the Group may still be running
— and it never publishes anything outward: a parent's Wait, a background
Notification and an Ownership release all belong to ``terminalize_run``, because
this Run may still retry.

Write set: the Attempt's seal facts, an optional immutable result and checkpoint
body, an optional reconciliation obligation, the Run's follow-up (accepted
verdict, pending retry, or entry into cancelling), one event, and the activity
version.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Mapping

from control_plane.database import ControlDatabase
from durable_control.errors import FenceRejected, PreconditionFailed, RunIsCancelling
from durable_control.model.enums import (
    AttemptStage,
    EventType,
    OutcomeKind,
    ReconciliationReason,
    ReconciliationState,
    ReconciliationTargetKind,
    RetryReason,
    RunStage,
    SealReason,
    TerminalReason,
    Verdict,
)
from durable_control.model.evidence import digest_of
from durable_control.model.recovery import (
    DoubtKind,
    RetryPermitted,
    RetryRefused,
    decide_recovery,
    lost_execution_doubts,
)
from durable_control.model.recovery import ReturnToAdmission as AdmissionDecision
from durable_control.persistence import canonical, internals, rows, session_authority
from durable_control.persistence.terminal_records import require_business_result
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
    require_enum,
    require_exact_keys,
    require_optional_str,
    require_str,
)
from durable_control.persistence.internals import ResultBody, WorkerFence
from durable_control.ports import FaultPoints

COMMAND = "seal_attempt"

_SEALABLE_STAGES = frozenset({AttemptStage.CLAIMED, AttemptStage.RUNNING})


# --------------------------------------------------------------------------- #
# Who is allowed to seal
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class WorkerAuthority:
    """Authority for a cooperative seal submitted by the Worker that still holds the lease.

    Args:
        fence: Current WorkerFence binding the run, attempt, worker and lease epoch.
            Shape: ``WorkerFence``.

    Example:
        After ``run-1`` is claimed as ``attempt-1``,
        ``WorkerAuthority(fence=scenario.fence("run-1"))`` carries the exact
        credential that permits that Worker to submit its outcome.
    """

    fence: WorkerFence


@dataclass(frozen=True, slots=True)
class SystemAuthority:
    """Authority for a system seal when no Worker outcome can be collected.

    A system seal still checks the Run's current execution position and epoch; it
    cannot use an expired or superseded Attempt as authority.

    Args:
        run_id: Durable Run whose current execution is being classified. Shape:
            ``str``.
        attempt_id: Current Attempt for that Run. Shape: ``str``.
        run_execution_epoch: Epoch recorded when the execution position was
            established. Shape: positive ``int``.

    Example:
        For the default first execution, the system seal identifies
        ``run-1``, ``attempt-1`` and execution epoch ``1``; P2 can use that
        identity after a startup timeout when there is no Worker result to submit.
    """

    run_id: str
    attempt_id: str
    run_execution_epoch: int


SealAuthority = WorkerAuthority | SystemAuthority


# --------------------------------------------------------------------------- #
# What the Run owes after the seal
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class AcceptVerdict:
    """Accept the Run's immutable success or failure verdict and move it to FINALIZING.

    Args:
        verdict: Business terminal verdict. For a successful chapter export use
            ``Verdict.SUCCESS``. Shape: ``Verdict``.
        terminal_reason: Reason for that verdict, such as
            ``TerminalReason.HANDLER_SUCCESS``. Shape: ``TerminalReason``.
        result_ref: Optional published result reference; the chapter export receipt
            uses ``"result:run-novel7-ch12-export"``. Shape: ``str | None``.

    Example:
        After the Worker returns the exported chapter, the seal uses
        ``AcceptVerdict(Verdict.SUCCESS, TerminalReason.HANDLER_SUCCESS,
        "result:run-novel7-ch12-export")``; the Run enters FINALIZING until its
        containment is reaped.
    """

    verdict: Verdict
    terminal_reason: TerminalReason
    result_ref: str | None = None


@dataclass(frozen=True, slots=True)
class ArrangeRetry:
    """Record one pending retry arrangement while the Run remains RUNNING.

    The arrangement authorizes a later claim; the retry budget is consumed by
    ``claim_run``, not by this seal. Reaping the current Group releases the position
    so P5 can claim the retry when its due time arrives.

    Args:
        not_before_at_us: Earliest injected-clock instant at which the retry may be
            claimed. Shape: positive ``int`` microseconds.
        reason: Recovery-policy reason for the retry, such as
            ``RetryReason.HANDLER_FAILURE``. Shape: ``RetryReason``.
        reason_ref: Attempt or evidence identity supporting this arrangement; the
            example cites ``"attempt-1"``. Shape: ``str``.

    Example:
        ``ArrangeRetry(not_before_at_us=scenario.clock.now_us(),
        reason=RetryReason.HANDLER_FAILURE, reason_ref="attempt-1")`` records the
        retry for ``run-1`` after its first Handler execution fails.
    """

    not_before_at_us: int
    reason: RetryReason
    reason_ref: str


@dataclass(frozen=True, slots=True)
class EnterCancelling:
    """Request the Run's cancellation follow-up without replacing an accepted verdict.

    Args:
        None.

    Example:
        When a cancellation wins while ``run-1`` has no verdict,
        ``EnterCancelling()`` keeps the Run in CANCELLING until its outstanding
        execution and owned work are settled. If a verdict was already accepted,
        this follow-up preserves FINALIZING and that verdict.
    """


@dataclass(frozen=True, slots=True)
class ReturnToAdmission:
    """Return an adapter-rejected Run to admission after the current Group is released.

    Only an ``ADAPTER_REJECTED`` seal may use this follow-up. It records no business
    verdict and spends no retry budget; P5 will report the unavailable adapter
    instead of repeatedly claiming the rejected work.

    Args:
        None.

    Example:
        If the registered adapter rejects ``run-1`` before Worker start,
        ``ReturnToAdmission()`` leaves it without a verdict or retry arrangement;
        the later reap makes it READY for the admission gate to classify.
    """


SealFollowUp = AcceptVerdict | ArrangeRetry | EnterCancelling | ReturnToAdmission


@dataclass(frozen=True, slots=True)
class ReconciliationSpec:
    """Describe one uncertain external effect left by this execution.

    The identifier and canonical payloads are persisted with the seal, in the same
    transaction as the outcome. An obligation is not evidence that the effect
    occurred; it records what later reconciliation must investigate.

    Args:
        reconciliation_id: Stable obligation id. In the occurrence contract case
            it is ``"recon-1"``. Shape: ``str``.
        effect_intent_id: Identity of the attempted external effect, such as
            ``"charge-42"``. Shape: ``str``.
        target_kind: Kind of affected target; the charge example is
            ``ReconciliationTargetKind.TOOL_EFFECT``. Shape:
            ``ReconciliationTargetKind``.
        target_identity_json: Canonical target locator; the test uses
            ``'{"invoice": "42"}'``. Shape: JSON ``str``.
        reason: Why outcome is uncertain; for a Worker that exited before sealing
            use ``ReconciliationReason.WORKER_EXITED_WITHOUT_OUTCOME``. Shape:
            ``ReconciliationReason``.
        reason_ref: Source attempt or report identity; the test binds
            ``"attempt-1"``. Shape: ``str``.
        evidence_json: Canonical observation details; the test records
            ``'{"observed": "nothing"}'``. Shape: JSON ``str``.

    Example:
        The DB10 charge case records
        ``ReconciliationSpec("recon-1", "charge-42", TOOL_EFFECT,
        '{"invoice": "42"}', WORKER_EXITED_WITHOUT_OUTCOME, "attempt-1",
        '{"observed": "nothing"}')`` as part of ``run-1``'s failure seal.
    """

    reconciliation_id: str
    effect_intent_id: str
    target_kind: ReconciliationTargetKind
    target_identity_json: str
    reason: ReconciliationReason
    reason_ref: str
    evidence_json: str


def canonical_reconciliations(
    primary: ReconciliationSpec | None,
    additional: tuple[ReconciliationSpec, ...],
) -> tuple[ReconciliationSpec, ...]:
    """Validate and order the primary and optional remote-stop obligations for one seal receipt.

    The canonical set is empty, a single primary obligation, or an EFFECT obligation
    followed by one ``REMOTE_UNCONFIRMED`` stop obligation. Other encodings are
    rejected before the request is accepted so an identical receipt has one
    representation.

    Args:
        primary: Optional primary effect obligation. Shape:
            ``ReconciliationSpec | None``.
        additional: Ordered extra obligations; when present there must be exactly
            one remote-stop obligation after a non-remote primary. Shape:
            ``tuple[ReconciliationSpec, ...]``.

    Returns:
        Canonical ordered tuple: ``()`` when neither field is supplied, ``(primary,)``
        for one obligation, or ``(effect, remote_stop)`` for the supported pair.

    Raises:
        PreconditionFailed: If extras have no primary or the pair is not in the
            effect-then-remote-stop form.

    Example:
        The DB10 ``recon-1`` charge case passes that primary with an empty additional
        tuple and receives ``(recon-1,)``; an extra tuple without a primary is refused.
    """
    if primary is None:
        if additional:
            raise PreconditionFailed("additional reconciliation requires a primary")
        return ()
    if not additional:
        return (primary,)
    if len(additional) != 1 or primary.reason is ReconciliationReason.REMOTE_UNCONFIRMED or additional[0].reason is not ReconciliationReason.REMOTE_UNCONFIRMED:
        raise PreconditionFailed("two reconciliations require EFFECT then REMOTE_STOP")
    return (primary, additional[0])


@dataclass(frozen=True, slots=True)
class SealAttemptRequest:
    """Describe the outcome one execution submits and the Run obligation to apply with it.

    Args:
        authority: Worker fence or system execution identity allowed to seal this
            current Attempt. For ``run-novel7-ch12-export`` the Worker uses
            ``WorkerAuthority(scenario.fence("run-novel7-ch12-export"))``. Shape:
            ``SealAuthority``.
        outcome_kind: Reported business outcome, such as ``OutcomeKind.SUCCESS``.
            Shape: ``OutcomeKind``.
        seal_reason: Why submissions close; a normal Worker return uses
            ``SealReason.HANDLER_RETURNED``. Shape: ``SealReason``.
        follow_up: Run transition such as ``AcceptVerdict`` or ``ArrangeRetry``.
            Shape: ``SealFollowUp``.
        result_body: Optional immutable business output; chapter export stores an
            inline body under ``"result:run-novel7-ch12-export"``. Shape:
            ``ResultBody | None``.
        checkpoint_body: Optional continuation state for a suspended execution;
            ordinary completed exports pass ``None``. Shape: ``ResultBody | None``.
        error_json: Canonical error details, default ``"{}"`` for success.
            Shape: JSON ``str``.
        reconciliation: Optional primary uncertain-effect obligation. Shape:
            ``ReconciliationSpec | None``.
        event_id: Optional stable submission event id for source-bound replay.
            Shape: ``str | None``.
        additional_reconciliations: Optional remote-stop obligation after the primary
            effect doubt. Shape: tuple of ``ReconciliationSpec`` values.

    Example:
        The test harness seals ``run-novel7-ch12-export`` with SUCCESS,
        HANDLER_RETURNED, an ``AcceptVerdict(SUCCESS, HANDLER_SUCCESS)``, and an
        inline receipt containing ``{"chapter_id":"ch.00012","uri":"exports/ch.00012.md"}``;
        the command binds that body and verdict atomically.
    """

    authority: SealAuthority
    outcome_kind: OutcomeKind
    seal_reason: SealReason
    follow_up: SealFollowUp
    result_body: ResultBody | None = None
    checkpoint_body: ResultBody | None = None
    error_json: str = "{}"
    reconciliation: ReconciliationSpec | None = None
    event_id: str | None = None
    additional_reconciliations: tuple[ReconciliationSpec, ...] = ()

    def __post_init__(self) -> None:
        """Reject noncanonical reconciliation placement before this request can be digested.

    Returns:
        ``None`` when primary and additional obligations follow the receipt encoding.

    Raises:
        PreconditionFailed: When an additional obligation lacks a primary or the
            effect/remote-stop pair is in the wrong order.

    Example:
        Constructing a request for ``run-1`` with ``reconciliation=None`` and
        ``additional_reconciliations=()`` passes; an additional item without a
        primary raises before any transaction begins.
    """
        canonical_reconciliations(self.reconciliation, self.additional_reconciliations)

    def target_ids(self) -> tuple[str, str]:
        """Return the Run and Attempt identity selected by this request's authority.

    Returns:
        ``(run_id, attempt_id)`` from the WorkerFence for Worker authority, or from
        the explicit SystemAuthority fields. Shape: ``tuple[str, str]``.

    Example:
        A Worker fence for the first chapter export execution yields
        ``("run-novel7-ch12-export", "attempt-1")``; the same pair identifies the
        receipt and conflict key for this seal.
    """
        authority = self.authority
        if isinstance(authority, WorkerAuthority):
            return authority.fence.run_id, authority.fence.attempt_id
        return authority.run_id, authority.attempt_id


@dataclass(frozen=True, slots=True)
class SealAttemptResult:
    """Return the accepted seal receipt and the Run state that followed it.

    Args:
        attempt_id: Attempt whose outcome was accepted. Shape: ``str``.
        outcome_kind: Accepted Worker/system outcome. Shape: ``OutcomeKind``.
        seal_reason: Classification that closed this Attempt. Shape: ``SealReason``.
        result_ref: Bound immutable result reference, or ``None`` when no result was
            published. Shape: ``str | None``.
        run_stage: Run stage after applying the follow-up, as read within the command.
            Shape: ``RunStage``.
        outcome: Whether this submission applied or replayed the original receipt.
            Shape: ``CommandOutcome``.

    Example:
        A successful chapter-12 export returns a receipt for ``attempt-1`` with
        ``result_ref="result:run-novel7-ch12-export"`` and the stage established by
        its accepted verdict; an identical replay returns the same receipt identity.
    """

    attempt_id: str
    outcome_kind: OutcomeKind
    seal_reason: SealReason
    result_ref: str | None
    run_stage: RunStage
    outcome: CommandOutcome


@dataclass(frozen=True, slots=True)
class SealFacts:
    """Carry the normalized values written to an Attempt's seal columns.

    Args:
        outcome_kind: Accepted business or system result. Shape: ``OutcomeKind``.
        seal_reason: Persisted reason submissions closed. Shape: ``SealReason``.
        result_ref: Published result pointer, or ``None``. Shape: ``str | None``.
        checkpoint_ref: Saved continuation pointer, or ``None``. Shape:
            ``str | None``.
        error_json: Canonical failure payload, normally ``"{}"`` on success. Shape:
            JSON ``str``.
        reconciliation_id: Primary obligation created by this seal, or ``None``.
            Shape: ``str | None``.

    Example:
        For a successful chapter export, the facts include SUCCESS,
        HANDLER_RETURNED, ``"result:run-novel7-ch12-export"``, no checkpoint,
        ``"{}"`` error JSON, and no reconciliation id.
    """

    outcome_kind: OutcomeKind
    seal_reason: SealReason
    result_ref: str | None = None
    checkpoint_ref: str | None = None
    error_json: str = "{}"
    reconciliation_id: str | None = None


def handler_reported_uncertain_effect(request: SealAttemptRequest) -> bool:
    """Check the request itself for a Handler-reported uncertain effect.

    It returns true only for a Handler FAILURE carrying an
    ``UNSAFE_EFFECT_UNKNOWN`` reconciliation; system-generated lost-execution
    obligations do not count as Handler reports.

    Args:
        request: Seal submission whose outcome and primary reconciliation are
            being classified. Shape: ``SealAttemptRequest``.

    Returns:
        ``True`` for the Handler FAILURE case described above, otherwise ``False``.

    Example:
        The Q23 direct-seal case supplies a FAILURE/HANDLER_RETURNED request with
        ``ReconciliationReason.UNSAFE_EFFECT_UNKNOWN`` tied to its Attempt; this
        helper returns ``True`` before deciding the Run follow-up.
    """
    return (
        request.outcome_kind is OutcomeKind.FAILURE
        and request.seal_reason is SealReason.HANDLER_RETURNED
        and request.reconciliation is not None
        and request.reconciliation.reason is ReconciliationReason.UNSAFE_EFFECT_UNKNOWN
    )


def open_seal_attempt(
    database: ControlDatabase,
    request: SealAttemptRequest,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> SealAttemptResult:
    """Execute one seal participant inside a command-owned short transaction.

    The wrapper commits the Attempt seal, Run follow-up, optional immutable result/
    checkpoint/reconciliation, event, activity version and receipt as one unit. A
    failure rolls back the complete write set; sealing does not release the physical
    execution position or publish parent notifications.

    Args:
        database: ControlDatabase owning the Attempt, Run and receipt tables.
        request: Complete Worker/system authority, execution outcome, follow-up and
            optional result/checkpoint/reconciliation data.
        now_us: Caller-supplied persisted-clock instant used for the seal and event.
        faults: Optional named write injector; normal P2/P5 flow uses no injected
            faults.

    Returns:
        SealAttemptResult with the accepted Attempt/outcome, immutable result ref,
        resulting Run stage and APPLIED or REPLAYED command envelope.

    Raises:
        FenceRejected: If the Worker fence is stale or the system identity no
            longer names the Run's current execution position.
        PreconditionFailed: If the Attempt stage, seal reason, result body,
            reconciliation or follow-up violates the seal contract.
        RunIsCancelling: If the accepted cancellation state rejects the requested
            verdict transition.
        IdempotencyConflict: If an existing submission identity is reused with
            different content.
        ReceiptCorrupted: If an existing replay receipt cannot reconstruct the
            original seal result. Database errors also propagate; this wrapper's
            transaction rolls back on any exception.

    Example:
        P5's chapter-export Worker submits its SUCCESS/HANDLER_RETURNED seal for
        ``run-novel7-ch12-export`` with an inline chapter result and
        ``AcceptVerdict(Verdict.SUCCESS, TerminalReason.HANDLER_SUCCESS)``. The
        returned receipt moves the Run to FINALIZING; it does not mark the Group
        REAPED or terminalize the Run."""
    return internals.commit(
        database,
        lambda connection: seal_attempt_participant(
            connection, request, now_us=now_us, faults=faults
        ),
    )


def seal_attempt_participant(
    connection: sqlite3.Connection,
    request: SealAttemptRequest,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> SealAttemptResult:
    """Accept an execution outcome inside the caller's transaction.

    The participant checks authority, the sealable Attempt stage and content-bound
    receipt before writing. Identical submissions replay the first receipt without
    another write; changed content at the same identity conflicts, and late or
    stale authority is rejected. The caller owns commit or rollback.

    Args:
        connection: Already-open transaction connection; this function never commits
            it. Shape: ``sqlite3.Connection``.
        request: Complete seal request, including the Worker/system authority and
            follow-up. Shape: ``SealAttemptRequest``.
        now_us: Persisted clock instant for the seal. Shape: integer microseconds.
        faults: Named fault points for atomic write testing. Shape: ``FaultPoints``.

    Returns:
        ``SealAttemptResult`` with the accepted Attempt identity, outcome, result
        reference, resulting Run stage and APPLIED/REPLAYED outcome.

    Raises:
        IdempotencyConflict for changed content at an existing receipt;
        FenceRejected for stale or mismatched authority; PreconditionFailed for an
        inadmissible stage, suspension routed through the wrong command, or invalid
        follow-up; RunIsCancelling when a verdict is refused by accepted cancellation;
        ReceiptCorrupted when a stored replay result is malformed. The caller's
        transaction must roll back these failures.

    Example:
        In the DB10 ``run-1`` flow, the Worker seals ``attempt-1`` as
        WORKER_EXITED_WITHOUT_OUTCOME and records ``recon-1``; replaying identical
        content returns the same seal receipt, while changed content is refused.
    """
    if request.outcome_kind is OutcomeKind.SUSPEND:
        raise PreconditionFailed("a SUSPEND outcome is sealed by suspend_with_waits")
    identity = _identity(request)
    content = ContentDigest.of(_content(request))
    decision = classify_submission(connection, identity, content)
    if isinstance(decision, Replay):
        return _decode_result(
            decision.result_payload, outcome=replayed_envelope(connection, decision)
        )
    run_row, attempt_row = resolve_seal_target(connection, request.authority)
    _require_reason_stage(request, attempt_row)
    facts = _publish_bodies(connection, faults, request, now_us=now_us)
    for spec in canonical_reconciliations(request.reconciliation, request.additional_reconciliations):
        insert_reconciliation(
            connection,
            faults,
            command=COMMAND,
            spec=spec,
            run_id=str(run_row["run_id"]),
            attempt_id=str(attempt_row["attempt_id"]),
            now_us=now_us,
        )
    apply_attempt_seal(
        connection,
        faults,
        command=COMMAND,
        attempt_id=str(attempt_row["attempt_id"]),
        facts=facts,
        now_us=now_us,
    )
    stage, version = apply_seal_follow_up(
        connection,
        faults,
        request.follow_up,
        run_row=run_row,
        attempt_row=attempt_row,
        facts=facts,
        handler_reported_uncertain_effect=handler_reported_uncertain_effect(request),
        reconciliations=canonical_reconciliations(request.reconciliation, request.additional_reconciliations),
        now_us=now_us,
        published_result_ref=facts.result_ref,
    )
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=request.event_id or f"{attempt_row['attempt_id']}:sealed",
        event_type=EventType.ATTEMPT_SEALED,
        run_id=str(run_row["run_id"]),
        attempt_id=str(attempt_row["attempt_id"]),
        aggregate_version=version,
        occurred_at_us=now_us,
        payload={
            "outcome_kind": str(request.outcome_kind),
            "seal_reason": str(request.seal_reason),
        },
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = SealAttemptResult(
        attempt_id=str(attempt_row["attempt_id"]),
        outcome_kind=request.outcome_kind,
        seal_reason=request.seal_reason,
        result_ref=facts.result_ref,
        run_stage=stage,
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


def resolve_seal_target(
    connection: sqlite3.Connection, authority: SealAuthority
) -> tuple[sqlite3.Row, sqlite3.Row]:
    """Verify authority against the current execution and return its Run/Attempt rows.

    Args:
        connection: Caller-owned transaction used to read the current rows. Shape:
            ``sqlite3.Connection``.
        authority: WorkerFence-backed or system execution identity. Shape:
            ``SealAuthority``.

    Returns:
        ``(run_row, attempt_row)`` after confirming the Run points at that Attempt
        and its execution epoch matches the authority.

    Raises:
        FenceRejected when authority is stale, foreign or superseded;
        PreconditionFailed when either durable row does not exist.

    Example:
        A fence from ``scenario.fence("run-1")`` resolves the current
        ``run-1``/``attempt-1`` pair; after a replacement claim, the old fence is
        rejected and cannot seal the replacement.
    """
    if isinstance(authority, WorkerAuthority):
        return internals.require_worker_fence(
            connection, authority.fence, allowed_stages=_SEALABLE_STAGES
        )
    run_row = internals.load_run_row(connection, authority.run_id)
    attempt_row = internals.load_attempt_row(connection, authority.attempt_id)
    if str(attempt_row["run_id"]) != authority.run_id:
        raise FenceRejected("attempt belongs to another run")
    if run_row["current_attempt_id"] != authority.attempt_id:
        raise FenceRejected("a superseded attempt may not be sealed by the system")
    if int(run_row["execution_epoch"]) != authority.run_execution_epoch:
        raise FenceRejected("run execution epoch has moved on")
    return run_row, attempt_row


def _require_reason_stage(request: SealAttemptRequest, attempt_row: sqlite3.Row) -> None:
    """Restrict startup-only seal reasons to an Attempt that never passed the T2 gate.

    Args:
        request: Proposed seal classification. Shape: ``SealAttemptRequest``.
        attempt_row: Current Attempt row read inside the sealing transaction. Shape:
            ``sqlite3.Row``.

    Returns:
        ``None`` when the reason is not startup-only or the Attempt is still CLAIMED.

    Raises:
        PreconditionFailed when STARTUP_FAILED or STARTUP_TIMEOUT races after the
        Attempt has moved out of CLAIMED.

    Example:
        A startup timeout may seal a still-CLAIMED ``attempt-1``; once T2 has made it
        RUNNING, the same startup classification is rejected and cannot rewrite the
        Handler's execution.
    """
    if request.seal_reason in (SealReason.STARTUP_FAILED, SealReason.STARTUP_TIMEOUT):
        if AttemptStage(str(attempt_row["stage"])) is not AttemptStage.CLAIMED:
            raise PreconditionFailed("startup seal requires a still-claimed attempt")


#: What a seal is addressed by, and what makes it *this* seal.
#:
#: The submitter is content, not merely incidental. ``seal_attempt`` consults
#: the receipt before it validates the fence, so if ``worker_id`` and
#: ``lease_epoch`` were left out, a request carrying a foreign fence would be
#: answered from the receipt and never reach ``require_worker_fence``.
CONTRACT = canonical.SubmissionContract.of(
    command_kind=COMMAND,
    request_type=SealAttemptRequest,
    identity_paths=(
        ("authority.fence.attempt_id", "authority.attempt_id"),
        ("authority.fence.run_execution_epoch", "authority.run_execution_epoch"),
    ),
    exclusions={"event_id": "audit identifier; names the record, not the fact"},
)


def _identity(request: SealAttemptRequest) -> SubmissionIdentity:
    """Build the stable receipt identity from the seal command and submitted execution epoch.

    Args:
        request: Seal request supplying either WorkerFence or system identity.
            Shape: ``SealAttemptRequest``.

    Returns:
        ``SubmissionIdentity`` keyed by command kind, Attempt id and Run execution
        epoch; worker and lease identity remain content so changed credentials do
        not bypass the receipt comparison.

    Example:
        For the first execution of ``run-1``, requests for ``attempt-1`` at epoch 1
        share the seal identity; different outcome or Worker credentials are
        compared as content under that receipt.
    """
    return SubmissionIdentity.of(COMMAND, *CONTRACT.identity_components(request))


def _content(request: SealAttemptRequest) -> dict[str, object]:
    """Canonicalize every declared fact that distinguishes one seal submission.

    Args:
        request: Complete request including authority, reported outcome, follow-up,
            published bodies and reconciliation obligations. Shape:
            ``SealAttemptRequest``.

    Returns:
        JSON-compatible mapping of the contract's content leaves, normalized by the
        shared submission canonicalizer; event_id is excluded as an audit label.

    Example:
        Replaying ``run-1``/``attempt-1`` with a different terminal follow-up changes
        this content mapping and conflicts instead of silently reusing the receipt.
    """
    return CONTRACT.content(request)


def _encode_result(result: SealAttemptResult) -> dict[str, object]:
    """Encode the accepted business fields stored in a seal receipt.

    Args:
        result: First accepted command result. Shape: ``SealAttemptResult``.

    Returns:
        JSON-serializable mapping with ``attempt_id``, ``outcome_kind``,
        ``seal_reason``, ``result_ref`` and ``run_stage``; delivery metadata is
        supplied by the receipt envelope.

    Example:
        A successful chapter export encodes ``attempt-1``, SUCCESS,
        HANDLER_RETURNED, ``result:run-novel7-ch12-export`` and the Run stage
        produced by its verdict.
    """
    return {
        "attempt_id": result.attempt_id,
        "outcome_kind": str(result.outcome_kind),
        "seal_reason": str(result.seal_reason),
        "result_ref": result.result_ref,
        "run_stage": str(result.run_stage),
    }


def _decode_result(
    payload: Mapping[str, Any], *, outcome: CommandOutcome
) -> SealAttemptResult:
    """Rebuild the first accepted seal result from its stored receipt payload.

    Args:
        payload: Stored mapping containing exactly the five business-result keys.
            Shape: ``Mapping[str, Any]``.
        outcome: Current APPLIED/REPLAYED envelope metadata. Shape:
            ``CommandOutcome``.

    Returns:
        ``SealAttemptResult`` preserving the original attempt, classification,
        result reference and Run stage, even if the Run has since changed stages.

    Raises:
        ReceiptCorrupted when keys are missing/extra or a stored value has the wrong
        type or enum value.

    Example:
        Replaying the chapter export seal reconstructs the original ``attempt-1``
        receipt and its accepted Run stage, rather than reading a later retry stage.
    """
    context = f"{COMMAND} receipt"
    require_exact_keys(
        payload,
        expected=frozenset(
            {"attempt_id", "outcome_kind", "seal_reason", "result_ref", "run_stage"}
        ),
        context=context,
    )
    return SealAttemptResult(
        attempt_id=require_str(payload, "attempt_id", context=context),
        outcome_kind=require_enum(
            payload, "outcome_kind", enum_type=OutcomeKind, context=context
        ),
        seal_reason=require_enum(
            payload, "seal_reason", enum_type=SealReason, context=context
        ),
        result_ref=require_optional_str(payload, "result_ref", context=context),
        run_stage=require_enum(
            payload, "run_stage", enum_type=RunStage, context=context
        ),
        outcome=outcome,
    )


def _publish_bodies(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: SealAttemptRequest,
    *,
    now_us: int,
) -> SealFacts:
    """Publish immutable result/checkpoint bodies and derive the seal facts that reference them.

    Args:
        connection: Caller-owned transaction for body and refcount writes. Shape:
            ``sqlite3.Connection``.
        faults: Named publication fault injector. Shape: ``FaultPoints``.
        request: Seal request containing optional result/checkpoint bodies. Shape:
            ``SealAttemptRequest``.
        now_us: Accepted seal instant for immutable body metadata. Shape: integer
            microseconds.

    Returns:
        ``SealFacts`` with content-addressed result/checkpoint references populated;
        ``None`` bodies remain absent.

    Example:
        The chapter-12 export request publishes its inline markdown receipt under
        ``result:run-novel7-ch12-export``; if the publication write faults, the
        caller's transaction rolls back without a partial seal.
    """
    result_ref = None
    if request.result_body is not None:
        require_business_result(request.result_body)
        result_ref = internals.publish_result(
            connection, faults, command=COMMAND, body=request.result_body, now_us=now_us
        )
    checkpoint_ref = None
    if request.checkpoint_body is not None:
        checkpoint_ref = internals.publish_result(
            connection,
            faults,
            command=COMMAND,
            body=request.checkpoint_body,
            now_us=now_us,
        )
    return SealFacts(
        outcome_kind=request.outcome_kind,
        seal_reason=request.seal_reason,
        result_ref=result_ref,
        checkpoint_ref=checkpoint_ref,
        error_json=request.error_json,
        reconciliation_id=(
            None if request.reconciliation is None else request.reconciliation.reconciliation_id
        ),
    )


def insert_reconciliation(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    spec: ReconciliationSpec,
    run_id: str,
    attempt_id: str,
    now_us: int,
) -> None:
    """Insert an uncertain-effect obligation in the same transaction as its seal.

    The obligation captures the current session revision, so only a later user turn
    can close it. A REMOTE_UNCONFIRMED obligation also receives its absolute stop
    deadline from the Run's creation-time window; that derived deadline is not part
    of the submitted request digest.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Named insert fault injector. Shape: ``FaultPoints``.
        command: Caller command name used to scope the fault point, such as
            ``"seal_attempt"``. Shape: ``str``.
        spec: Canonical uncertain-effect description. Shape: ``ReconciliationSpec``.
        run_id: Owning Run identity. Shape: ``str``.
        attempt_id: Execution that left the effect uncertain. Shape: ``str``.
        now_us: Seal instant in injected-clock microseconds. Shape: integer.

    Returns:
        ``None`` after inserting the obligation; errors propagate so the caller can
        roll back the whole seal transaction.

    Example:
        The DB10 ``run-1`` seal inserts ``recon-1`` for effect ``charge-42`` with
        ``attempt-1`` as reason_ref; it also captures the session revision in the
        same commit.
    """
    faults.check(f"{command}.insert_reconciliation")
    run_row = internals.load_run_row(connection, run_id)
    session_id = str(run_row["session_id"])
    opened_at = session_authority.current_session_revision(connection, session_id)
    deadline = None
    if (
        spec.reason is ReconciliationReason.REMOTE_UNCONFIRMED
        and run_row["policy_remote_stop_window_us"] is not None
    ):
        deadline = now_us + int(run_row["policy_remote_stop_window_us"])
    connection.execute(
        """
        INSERT INTO durable_reconciliations(
            reconciliation_id, effect_intent_id, run_id, source_attempt_id,
            target_kind, target_identity_json, target_identity_digest,
            opened_at_session_revision,
            state, reason_code, reason_ref, evidence_json, evidence_digest,
            resolution_kind, resolution_json, resolution_digest, submitted_by,
            created_at_us, resolved_at_us, version, remote_stop_deadline_at_us
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, ?, NULL, 1, ?)
        """,
        (
            spec.reconciliation_id,
            spec.effect_intent_id,
            run_id,
            attempt_id,
            str(spec.target_kind),
            spec.target_identity_json,
            digest_of(spec.target_identity_json),
            opened_at,
            str(ReconciliationState.OPEN),
            str(spec.reason),
            spec.reason_ref,
            spec.evidence_json,
            digest_of(spec.evidence_json),
            now_us,
            deadline,
        ),
    )


def apply_attempt_seal(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    attempt_id: str,
    facts: SealFacts,
    now_us: int,
) -> None:
    """Write the normalized seal facts to a still-sealable Attempt row.

    This shared participant is used by ordinary Worker seals, suspension and system
    sealing during reap. It changes only the Attempt; the caller's transaction also
    applies result/reconciliation and Run follow-up writes.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Named ``<command>.seal_attempt`` write-point injector. Shape:
            ``FaultPoints``.
        command: Command owning the write point. Shape: ``str``.
        attempt_id: Attempt to seal. Shape: ``str``.
        facts: Normalized outcome and references. Shape: ``SealFacts``.
        now_us: Accepted seal time. Shape: integer microseconds.

    Returns:
        ``None`` after the row update; the caller retains transaction ownership.

    Raises:
        FenceRejected if the Attempt is no longer CLAIMED or RUNNING when the update
        is applied.

    Example:
        In the ``run-novel7-ch12-export`` success transaction, this writes
        HANDLER_RETURNED and ``result:run-novel7-ch12-export`` to ``attempt-1`` before
        the same transaction advances the Run verdict.
    """
    faults.check(f"{command}.seal_attempt")
    cursor = connection.execute(
        """
        UPDATE durable_attempts
           SET candidacy_version = ?, stage = ?, sealed_at_us = ?, outcome_kind = ?, seal_reason = ?,
               result_ref = ?, checkpoint_ref = COALESCE(?, checkpoint_ref),
               error_json = ?, reconciliation_id = ?
         WHERE attempt_id = ? AND stage IN (?, ?)
        """,
        (
            internals.candidacy_stamp(connection),
            str(AttemptStage.SEALED),
            now_us,
            str(facts.outcome_kind),
            str(facts.seal_reason),
            facts.result_ref,
            facts.checkpoint_ref,
            facts.error_json,
            facts.reconciliation_id,
            attempt_id,
            str(AttemptStage.CLAIMED),
            str(AttemptStage.RUNNING),
        ),
    )
    if cursor.rowcount != 1:
        raise FenceRejected(f"attempt {attempt_id!r} no longer accepts a seal")


def apply_seal_follow_up(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    follow_up: SealFollowUp,
    *,
    run_row: sqlite3.Row,
    attempt_row: sqlite3.Row,
    facts: SealFacts,
    handler_reported_uncertain_effect: bool,
    reconciliations: tuple[ReconciliationSpec, ...] = (),
    now_us: int,
    published_result_ref: str | None = None,
) -> tuple[RunStage, int]:
    """Re-decide recovery from transaction rows, then write the accepted Run obligation.

    The proposed follow-up cannot override current policy: retry source, safety
    bounds, budget and window are checked again. Cancellation is sticky, and a
    verdict that requires uncertain-effect reconciliation is refused without its
    obligation. The caller owns the surrounding atomic seal transaction.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Follow-up write-point injector. Shape: ``FaultPoints``.
        follow_up: Proposed verdict, retry, cancellation or admission return. Shape:
            ``SealFollowUp``.
        run_row: Current owning Run row. Shape: ``sqlite3.Row``.
        attempt_row: Current Attempt row being sealed. Shape: ``sqlite3.Row``.
        facts: Normalized seal facts. Shape: ``SealFacts``.
        handler_reported_uncertain_effect: Whether Handler FAILURE reported an
            unknown effect. Shape: ``bool``.
        reconciliations: Canonical obligations included by this seal. Shape: tuple
            of ``ReconciliationSpec`` values.
        now_us: Persisted update time. Shape: integer microseconds.
        published_result_ref: Content-addressed published result if used by verdict.
            Shape: ``str | None``.

    Returns:
        ``(new_run_stage, new_version)`` after the Run-side obligation is written.

    Raises:
        RunIsCancelling when a cancelling Run is offered any follow-up except
        EnterCancelling; PreconditionFailed when policy or row state contradicts the
        proposed follow-up.

    Example:
        For ``run-1``'s Handler FAILURE, the recovery decision can authorize an
        ArrangeRetry citing ``attempt-1``; this function rechecks that decision and
        returns RUNNING with the incremented Run version while the Group is still
        reaped separately.
    """
    if (
        RunStage(str(run_row["stage"])) is RunStage.CANCELLING
        and not isinstance(follow_up, EnterCancelling)
    ):
        raise RunIsCancelling(
            f"run {run_row['run_id']!r} is cancelling; only EnterCancelling may follow a seal"
        )
    _check_follow_up_against_decision(
        follow_up,
        run_row=run_row,
        attempt_row=attempt_row,
        facts=facts,
        handler_reported_uncertain_effect=handler_reported_uncertain_effect,
        reconciliations=reconciliations,
    )
    if isinstance(follow_up, ReturnToAdmission):
        return _return_to_admission(connection, faults, run_row=run_row, now_us=now_us)
    if isinstance(follow_up, AcceptVerdict):
        return _accept_verdict(
            connection,
            faults,
            follow_up,
            run_row=run_row,
            now_us=now_us,
            published_result_ref=published_result_ref,
        )
    if isinstance(follow_up, ArrangeRetry):
        return _arrange_retry(connection, faults, follow_up, run_row=run_row, now_us=now_us)
    return _enter_cancelling(connection, faults, run_row=run_row, now_us=now_us)


def _accept_verdict(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    follow_up: AcceptVerdict,
    *,
    run_row: sqlite3.Row,
    now_us: int,
    published_result_ref: str | None,
) -> tuple[RunStage, int]:
    """Persist the Run's first verdict and transition it to FINALIZING.

    Args:
        connection: Caller-owned seal transaction. Shape: ``sqlite3.Connection``.
        faults: Named follow-up write-point injector. Shape: ``FaultPoints``.
        follow_up: Accepted verdict and terminal reason. Shape: ``AcceptVerdict``.
        run_row: Current Run row. Shape: ``sqlite3.Row``.
        now_us: Verdict acceptance instant. Shape: integer microseconds.
        published_result_ref: Bound result reference when the verdict uses one.
            Shape: ``str | None``.

    Returns:
        ``(RunStage.FINALIZING, new_version)`` after the immutable verdict is stored.

    Raises:
        PreconditionFailed if the Run already has a verdict.

    Example:
        A successful chapter export accepts HANDLER_SUCCESS and its published
        result reference; the Run becomes FINALIZING while P3/P4 still owe physical
        cleanup.
    """
    if run_row["verdict"] is not None:
        raise PreconditionFailed("a verdict has already been accepted and cannot be rewritten")
    faults.check(f"{COMMAND}.apply_follow_up")
    version = int(run_row["version"]) + 1
    connection.execute(
        """
        UPDATE durable_runs
           SET candidacy_version = ?, stage = ?, verdict = ?, verdict_at_us = ?, terminal_reason_code = ?,
               result_ref = ?, version = ?, updated_at_us = ?,
               retry_source_attempt_id = NULL, retry_not_before_at_us = NULL,
               retry_reason_code = NULL, retry_reason_ref = NULL
         WHERE run_id = ? AND version = ? AND verdict IS NULL
        """,
        (
            internals.candidacy_stamp(connection),
            str(RunStage.FINALIZING),
            str(follow_up.verdict),
            now_us,
            str(follow_up.terminal_reason),
            follow_up.result_ref or published_result_ref,
            version,
            now_us,
            str(run_row["run_id"]),
            int(run_row["version"]),
        ),
    )
    return RunStage.FINALIZING, version


def _arrange_retry(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    follow_up: ArrangeRetry,
    *,
    run_row: sqlite3.Row,
    now_us: int,
) -> tuple[RunStage, int]:
    """Record the one policy-approved retry arrangement without releasing execution ownership.

    Args:
        connection: Caller-owned seal transaction. Shape: ``sqlite3.Connection``.
        faults: Named follow-up write-point injector. Shape: ``FaultPoints``.
        follow_up: Retry due time, reason and source reference. Shape:
            ``ArrangeRetry``.
        run_row: Current Run row, including its current Attempt id. Shape:
            ``sqlite3.Row``.
        now_us: Arrangement write instant. Shape: integer microseconds.

    Returns:
        ``(RunStage.RUNNING, new_version)``; P4 still must reap the current Group
        before P5 can claim the arranged retry.

    Raises:
        PreconditionFailed if a verdict is already accepted or the source attempt is
        missing; the policy decision was checked immediately before this write.

    Example:
        The ``run-1`` Handler failure schedules a retry with reason HANDLER_FAILURE
        and source ``attempt-1``; the Run stays RUNNING until ``group-1`` is reaped.
    """
    run_id = str(run_row["run_id"])
    if run_row["verdict"] is not None:
        raise PreconditionFailed("a run with a verdict cannot arrange a retry")
    faults.check(f"{COMMAND}.apply_follow_up")
    version = int(run_row["version"]) + 1
    _, attempt_id = _source_of(run_row)
    connection.execute(
        """
        UPDATE durable_runs
           SET candidacy_version = ?, stage = ?, version = ?, updated_at_us = ?,
               retry_source_attempt_id = ?, retry_not_before_at_us = ?,
               retry_reason_code = ?, retry_reason_ref = ?
         WHERE run_id = ? AND version = ? AND verdict IS NULL
        """,
        (
            internals.candidacy_stamp(connection),
            str(RunStage.RUNNING),
            version,
            now_us,
            attempt_id,
            follow_up.not_before_at_us,
            str(follow_up.reason),
            follow_up.reason_ref,
            run_id,
            int(run_row["version"]),
        ),
    )
    return RunStage.RUNNING, version


def _source_of(run_row: sqlite3.Row) -> tuple[str, str]:
    """Return the Run/current-Attempt pair that a retry arrangement must cite.

    Args:
        run_row: Current Run row read inside the seal transaction. Shape:
            ``sqlite3.Row``.

    Returns:
        ``(run_id, current_attempt_id)`` as strings; for the first retry of the
        sample flow this is ``("run-1", "attempt-1")``.

    Raises:
        PreconditionFailed if the Run has no current Attempt to identify as retry
        source.

    Example:
        When ``run-1``'s failed ``attempt-1`` is arranged for retry, this pair is
        persisted so the replacement claim cannot cite a different failed execution.
    """
    current = run_row["current_attempt_id"]
    if current is None:
        raise PreconditionFailed("a retry arrangement must cite the failed attempt")
    return str(run_row["run_id"]), str(current)


def _enter_cancelling(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    run_row: sqlite3.Row,
    now_us: int,
) -> tuple[RunStage, int]:
    """Move an undecided Run into CANCELLING and clear retry arrangement fields.

    If a verdict already exists, preserve FINALIZING and the accepted verdict rather
    than rewriting history; this is how an ancestor cancellation avoids replacing a
    completed child decision.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Named follow-up write-point injector. Shape: ``FaultPoints``.
        run_row: Current Run row. Shape: ``sqlite3.Row``.
        now_us: Cancellation-follow-up instant. Shape: integer microseconds.

    Returns:
        ``(resulting_stage, new_version)``: CANCELLING without a verdict, or
        FINALIZING with an existing verdict.

    Example:
        A parent cancellation reaches undecided ``run-1`` and this update moves it
        to CANCELLING while clearing any retry due time; if it already accepted a
        verdict, the stage remains FINALIZING.
    """
    faults.check(f"{COMMAND}.apply_follow_up")
    version = int(run_row["version"]) + 1
    stage = (
        RunStage.FINALIZING if run_row["verdict"] is not None else RunStage.CANCELLING
    )
    connection.execute(
        """
        UPDATE durable_runs
           SET candidacy_version = ?, stage = ?, version = ?, updated_at_us = ?,
               retry_source_attempt_id = NULL, retry_not_before_at_us = NULL,
               retry_reason_code = NULL, retry_reason_ref = NULL
         WHERE run_id = ? AND version = ?
        """,
        (internals.candidacy_stamp(connection), str(stage), version, now_us, str(run_row["run_id"]), int(run_row["version"])),
    )
    return stage, version


def _check_follow_up_against_decision(
    follow_up: SealFollowUp,
    *,
    run_row: sqlite3.Row,
    attempt_row: sqlite3.Row,
    facts: SealFacts,
    handler_reported_uncertain_effect: bool,
    reconciliations: tuple[ReconciliationSpec, ...],
) -> None:
    """Reject a proposed Run follow-up that disagrees with current recovery policy or evidence.

    Args:
        follow_up: Proposed next Run obligation. Shape: ``SealFollowUp``.
        run_row: Owning Run row in this transaction. Shape: ``sqlite3.Row``.
        attempt_row: Attempt row being sealed. Shape: ``sqlite3.Row``.
        facts: Normalized seal facts used by the recovery decision. Shape:
            ``SealFacts``.
        handler_reported_uncertain_effect: Whether a Handler FAILURE reported an
            uncertain effect. Shape: ``bool``.
        reconciliations: Obligations the seal will insert. Shape: tuple of
            ``ReconciliationSpec`` values.

    Returns:
        ``None`` when the proposed transition agrees with recovery policy and all
        required doubts are present.

    Raises:
        PreconditionFailed if retry is refused/mis-cited, required doubt evidence is
        absent, or adapter rejection/return-to-admission is paired with an invalid
        follow-up.

    Example:
        A Handler FAILURE marked UNSAFE_EFFECT_UNKNOWN cannot be followed by a
        success verdict with no reconciliation; the check rejects that request
        before any write is committed.
    """
    if isinstance(follow_up, EnterCancelling):
        if facts.seal_reason is not SealReason.HANDLER_RETURNED:
            required = lost_execution_doubts(
                rows.to_run(run_row).contract,
                seal_reason=facts.seal_reason,
                attempt_started_at_us=attempt_row["started_at_us"],
                verification_expected=False,
            )
            supplied = frozenset(
                DoubtKind.REMOTE_STOP if item.reason is ReconciliationReason.REMOTE_UNCONFIRMED
                else DoubtKind.EFFECT for item in reconciliations
            )
            if supplied != required or len(reconciliations) != len(required):
                raise PreconditionFailed("system cancellation seal must record exactly its lost-execution doubts")
            named = reconciliations[0].reconciliation_id if reconciliations else None
            if facts.reconciliation_id != named:
                raise PreconditionFailed("attempt seal must cite its first reconciliation")
        return
    proposed = follow_up.not_before_at_us if isinstance(follow_up, ArrangeRetry) else None
    decision = decide_recovery(
        rows.recovery_inputs(
            run_row,
            outcome_kind=facts.outcome_kind,
            seal_reason=facts.seal_reason,
            handler_reported_uncertain_effect=handler_reported_uncertain_effect,
            attempt_started_at_us=attempt_row["started_at_us"],
            not_before_at_us=proposed,
        )
    )
    if isinstance(decision, AdmissionDecision):
        if not isinstance(follow_up, ReturnToAdmission):
            raise PreconditionFailed(
                "an adapter rejection is not a business failure; it may only return to admission"
            )
        return
    if isinstance(follow_up, ReturnToAdmission):
        raise PreconditionFailed("only an adapter rejection may return a run to admission")
    if isinstance(follow_up, ArrangeRetry):
        _require_permitted(decision, follow_up, run_id=str(run_row["run_id"]))
        return
    refused_before_gate = facts.seal_reason is SealReason.PREPARE_REFUSED
    if refused_before_gate != (follow_up.terminal_reason is TerminalReason.PREPARE_REFUSED) or (
        refused_before_gate and follow_up.verdict is not Verdict.FAILURE
    ):
        raise PreconditionFailed(
            "a prepare refusal ends only in FAILURE PREPARE_REFUSED, and only it does"
        )
    if (
        isinstance(decision, RetryRefused)
        and decision.requires_reconciliation
        and facts.reconciliation_id is None
    ):
        raise PreconditionFailed(
            "an execution lost after T2 with an unconfirmable effect must record a reconciliation"
        )


def _require_permitted(
    decision: RetryPermitted | RetryRefused, follow_up: ArrangeRetry, *, run_id: str
) -> None:
    """Require the recovery decision to authorize the exact retry arrangement being written.

    Args:
        decision: Fresh policy result for the current Run and Attempt. Shape:
            ``RetryPermitted | RetryRefused``.
        follow_up: Proposed due time, reason and source reference. Shape:
            ``ArrangeRetry``.
        run_id: Run identity used to explain a policy refusal. Shape: ``str``.

    Returns:
        ``None`` only when retry is permitted and its cited reason matches the
        decision.

    Raises:
        PreconditionFailed when policy refused retry or the reason code/reference
        differs from the decision.

    Example:
        For ``run-1`` with a Handler failure, a retry arrangement citing
        HANDLER_FAILURE and ``attempt-1`` passes only if the current retry budget,
        source, safety bound and time window all permit it.
    """
    if isinstance(decision, RetryRefused):
        raise PreconditionFailed(f"recovery of run {run_id!r} is refused: {decision.refusal}")
    if follow_up.reason is not decision.reason:
        raise PreconditionFailed(f"this retry must cite {decision.reason}, not {follow_up.reason}")


def _return_to_admission(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    run_row: sqlite3.Row,
    now_us: int,
) -> tuple[RunStage, int]:
    """Keep a rejected Run undecided until reaping releases it back to READY.

    This clears retry fields but records no verdict or retry arrangement; the later
    reap/finalize command performs the release and P5 reports adapter unavailability.

    Args:
        connection: Caller-owned seal transaction. Shape: ``sqlite3.Connection``.
        faults: Named follow-up write-point injector. Shape: ``FaultPoints``.
        run_row: Current Run row. Shape: ``sqlite3.Row``.
        now_us: Update instant. Shape: integer microseconds.

    Returns:
        ``(unchanged_stage, new_version)``. The Run remains RUNNING until cleanup;
        its Group release later makes it READY.

    Raises:
        PreconditionFailed if a verdict is already accepted.

    Example:
        An ADAPTER_REJECTED seal for ``run-1`` clears retry state but writes no
        business failure; after ``group-1`` reaps, the admission phase surfaces the
        missing adapter instead of claiming it again.
    """
    if run_row["verdict"] is not None:
        raise PreconditionFailed("a run with a verdict is not returned to admission")
    faults.check(f"{COMMAND}.apply_follow_up")
    version = int(run_row["version"]) + 1
    connection.execute(
        """
        UPDATE durable_runs
           SET candidacy_version = ?, version = ?, updated_at_us = ?
         WHERE run_id = ? AND version = ? AND verdict IS NULL
        """,
        (
            internals.candidacy_stamp(connection),
            version,
            now_us,
            str(run_row["run_id"]),
            int(run_row["version"]),
        ),
    )
    return RunStage(str(run_row["stage"])), version
