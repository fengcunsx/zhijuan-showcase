"""Every judgement the Engine makes, as pure functions over persisted values.

Nothing here reads a clock, opens a connection or calls a backend. That is
deliberate: the decisions are the part a reviewer has to be able to check by
reading, and the part a test has to be able to drive without building a world.

One rule governs the whole module. The Engine decides *which* command to call;
the command then re-proves the same precondition inside its own transaction. The
two checks are not redundant — they are a cross-check. Where they disagree, the
command wins and the disagreement is a defect, so the predicates here are written
to mirror the command's, field for field, rather than to approximate it.
"""

from __future__ import annotations

from dataclasses import dataclass

from durable_control.model.attempt import Attempt
from durable_control.model.cancellation import CancellationMember
from durable_control.model.enums import (
    CancellationMode,
    DesiredStop,
    ExecutionReason,
    Observation,
    OutcomeKind,
    ReconciliationReason,
    RunStage,
    SealReason,
    Verdict,
    WaitConclusion,
    WaitKind,
    WaitResolutionKind,
)
from durable_control.model.recovery import (
    DoubtKind,
    RecoveryInputs,
    RetryPermitted,
    decide_recovery,
    lost_execution_doubts,
    retry_backoff_us,
)
from durable_control.model.recovery import ReturnToAdmission as ReturnToAdmissionDecision
from durable_control.model.run import RecoveryPolicy, Run
from durable_control.persistence.commands import (
    AcceptVerdict,
    ArrangeRetry,
    EnterCancelling,
    ReconciliationSpec,
    ReturnToAdmission,
)
from durable_control.persistence.commands.seal_attempt import SealFollowUp
from durable_control.ports import EffectTargets


@dataclass(frozen=True, slots=True)
class SystemSealPlan:
    """The follow-up and effect obligations selected for one system seal.

    Args:
        follow_up: Command instruction that moves the Run toward retry, admission,
            cancellation or terminal verdict.
        reconciliation: Primary uncertain-effect occurrence, present when the lost
            execution may have applied a non-idempotent effect.
        additional_reconciliations: Other independent obligations this same seal must
            record, such as both uncertain work and unconfirmed remote stop.

    Example:
        A lost chapter worker may require ``EnterCancelling`` plus both an unsafe
        alias-write occurrence and a remote-stop occurrence; the seal persists both
        alongside the Attempt result."""

    follow_up: SealFollowUp
    reconciliation: ReconciliationSpec | None = None
    additional_reconciliations: tuple[ReconciliationSpec, ...] = ()

    def reconciliation_id(self) -> str | None:
        """Return the primary reconciliation identity cited by the seal facts.

    Returns:
        Primary ReconciliationSpec id, or None when this plan has no primary
        uncertain-effect occurrence.

    Example:
        A lost-effect plan returns ``attempt-novel7-ch12-1:lost-effect`` so the seal
        and its reconciliation row refer to the same obligation."""
        return None if self.reconciliation is None else self.reconciliation.reconciliation_id


def system_seal_plan(
    run: Run,
    *,
    attempt: Attempt,
    member: CancellationMember | None,
    now_us: int,
    seal_reason: SealReason,
    targets: EffectTargets,
    evidence_json: str = "{}",
) -> SystemSealPlan:
    """Translate the pure recovery/cancellation decision into the follow-up a system seal records.

    Cancellation takes precedence because retrying a Run being drained could recreate
    its execution. Otherwise this repeats the model recovery decision and maps its
    result to a command type; ``seal_attempt`` repeats the authoritative check inside
    its write transaction.

    Args:
        run: Run snapshot immediately before the seal transaction.
        attempt: Lost Attempt; ``started_at_us`` determines whether execution reached
            the persisted T2 handshake.
        member: Current ACTIVE cancellation membership, or None.
        now_us: Injected cycle instant used to calculate retry backoff.
        seal_reason: Durable reason the Attempt was lost.
        targets: Registry-backed target resolver for any required reconciliation.
        evidence_json: Canonical evidence body recorded on uncertain-effect rows.

    Returns:
        SystemSealPlan with the follow-up and zero or more obligations that must be
        inserted atomically with the Attempt seal.

    Example:
        If the chapter Run is being cancelled, the result is EnterCancelling even
        when its retry policy would otherwise permit recovery; any uncertain write or
        remote-stop effects are still attached as reconciliation obligations."""
    if member is not None or run.stage is RunStage.CANCELLING:
        doubts = lost_execution_doubts(
            run.contract, seal_reason=seal_reason,
            attempt_started_at_us=attempt.started_at_us,
            verification_expected=False,
        )
        obligations: list[ReconciliationSpec] = []
        if DoubtKind.EFFECT in doubts:
            obligations.append(_lost_effect_reconciliation(
                run, attempt, seal_reason=seal_reason, targets=targets,
                evidence_json=evidence_json,
            ))
        if DoubtKind.REMOTE_STOP in doubts:
            obligations.append(_lost_remote_stop_reconciliation(
                run, attempt, targets=targets, evidence_json=evidence_json,
            ))
        return SystemSealPlan(
            EnterCancelling(),
            obligations[0] if obligations else None,
            tuple(obligations[1:]),
        )
    not_before = now_us + retry_backoff_us(run.policy, run.retry_budget_used)
    decision = decide_recovery(
        RecoveryInputs(
            policy=run.policy,
            contract=run.contract,
            retry_budget_used=run.retry_budget_used,
            outcome_kind=OutcomeKind.FAILURE,
            seal_reason=seal_reason,
            # A lost execution has no Handler report; whether it leaves an
            # obligation is this decision's output (Q23 design R23).
            handler_reported_uncertain_effect=False,
            attempt_started_at_us=attempt.started_at_us,
            not_before_at_us=not_before,
        )
    )
    if isinstance(decision, ReturnToAdmissionDecision):
        return SystemSealPlan(ReturnToAdmission())
    if isinstance(decision, RetryPermitted):
        return SystemSealPlan(
            ArrangeRetry(
                not_before_at_us=not_before,
                reason=decision.reason,
                reason_ref=attempt.attempt_id,
            )
        )
    verdict = AcceptVerdict(verdict=Verdict.FAILURE, terminal_reason=decision.terminal_reason)
    if not decision.requires_reconciliation:
        return SystemSealPlan(verdict)
    return SystemSealPlan(
        verdict,
        _lost_effect_reconciliation(
            run, attempt, seal_reason=seal_reason, targets=targets, evidence_json=evidence_json
        ),
    )


def _lost_effect_reconciliation(
    run: Run,
    attempt: Attempt,
    *,
    seal_reason: SealReason,
    targets: EffectTargets,
    evidence_json: str,
) -> ReconciliationSpec:
    """Build the idempotent obligation for an effect a lost execution may have applied.

    Args:
        run: Run whose contract identifies the affected target.
        attempt: Lost Attempt supplying stable occurrence and source identities.
        seal_reason: Distinguishes worker-exit-without-outcome from other unsafe loss.
        targets: Resolver for the registered target identity to investigate.
        evidence_json: Canonical observations retained for the human/Agent resolver.

    Returns:
        ReconciliationSpec with deterministic ids derived from the Run and Attempt.

    Example:
        Losing ``attempt-novel7-ch12-1`` while an alias write may have committed
        produces its stable ``attempt-novel7-ch12-1:lost-effect`` occurrence for replay-safe sealing.
    """
    target = targets.target_of(run)
    reason = (
        ReconciliationReason.WORKER_EXITED_WITHOUT_OUTCOME
        if seal_reason is SealReason.WORKER_EXITED_WITHOUT_OUTCOME
        else ReconciliationReason.UNSAFE_EFFECT_UNKNOWN
    )
    return ReconciliationSpec(
        reconciliation_id=f"{attempt.attempt_id}:lost-effect",
        effect_intent_id=f"{run.run_id}:{attempt.attempt_id}",
        target_kind=target.target_kind,
        target_identity_json=target.identity_json,
        reason=reason,
        reason_ref=attempt.attempt_id,
        evidence_json=evidence_json,
    )


def _lost_remote_stop_reconciliation(
    run: Run, attempt: Attempt, *, targets: EffectTargets, evidence_json: str,
) -> ReconciliationSpec:
    """Build the separate obligation for remote work whose stop is unconfirmed.

    Args:
        run: Persisted Run that owns the remote execution.
        attempt: Lost Attempt whose remote stop request could not be confirmed.
        targets: Registry-backed resolver for the affected remote target.
        evidence_json: Canonical stop/probe evidence retained for reconciliation.

    Returns:
        ReconciliationSpec with an Attempt-derived stable identity and remote target.

    Example:
        If a chapter Agent's remote process was signalled before host loss but no
        stop confirmation was persisted, the seal records a remote-stop obligation
        distinct from any uncertain novel-content write."""
    target = targets.remote_stop_target_of(run)
    return ReconciliationSpec(
        reconciliation_id=f"{attempt.attempt_id}:remote-stop",
        effect_intent_id=f"{run.run_id}:{attempt.attempt_id}:remote-stop",
        target_kind=target.target_kind,
        target_identity_json=target.identity_json,
        reason=ReconciliationReason.REMOTE_UNCONFIRMED,
        reason_ref=attempt.attempt_id,
        evidence_json=evidence_json,
    )


def stop_strength(
    member: CancellationMember | None,
) -> tuple[DesiredStop, int | None]:
    """Choose the persisted stop intent and grace deadline for a lost execution.

    Args:
        member: ACTIVE cancellation member supplying the mode/deadline, or None when
            the execution was lost outside cancellation.

    Returns:
        DesiredStop and effective grace deadline. Without a cancellation it is FORCE
        with no grace; with one it uses the member's already-tightened values.

    Example:
        A lost worker under a FORCE cancellation remains FORCE; the seal cannot
        weaken its accepted stop mode back to graceful."""
    if member is None:
        return DesiredStop.FORCE, None
    if member.effective_mode is CancellationMode.FORCE:
        return DesiredStop.FORCE, member.effective_grace_deadline_at_us
    return DesiredStop.GRACEFUL, member.effective_grace_deadline_at_us


def stop_call_strength(
    desired_stop: DesiredStop, grace_deadline_at_us: int | None, now_us: int
) -> DesiredStop:
    """Choose the physical stop call from the stored stop intent and current time.

    Escalating a call after grace expires does not rewrite ``desired_stop``; only the
    stop-intent command can tighten that persisted authority.

    Args:
        desired_stop: Persisted graceful or force stop intent.
        grace_deadline_at_us: Persisted escalation instant, or None for no grace.
        now_us: Injected cycle instant in Unix microseconds.

    Returns:
        FORCE after a graceful deadline has arrived; otherwise the persisted intent.

    Example:
        A GRACEFUL intent with deadline 50 becomes a FORCE backend call at
        ``now_us=50`` while the Group row still records its original graceful intent."""
    if desired_stop is DesiredStop.FORCE:
        return DesiredStop.FORCE
    if grace_deadline_at_us is not None and now_us >= grace_deadline_at_us:
        return DesiredStop.FORCE
    return DesiredStop.GRACEFUL


def deadline_resolution(kind: WaitKind) -> WaitResolutionKind:
    """Choose the typed answer produced when an OPEN Wait deadline arrives.

    Args:
        kind: Wait condition kind persisted when the current generation opened.

    Returns:
        TIMER_ELAPSED for TIMER, whose deadline is the condition; otherwise
        DEADLINE_EXCEEDED, which represents timeout and does not satisfy success.

    Example:
        A chapter timer due at its scheduled instant resolves as TIMER_ELAPSED; an
        author-approval Wait due at its timeout resolves as DEADLINE_EXCEEDED."""
    if kind is WaitKind.TIMER:
        return WaitResolutionKind.TIMER_ELAPSED
    return WaitResolutionKind.DEADLINE_EXCEEDED


def execution_reason(run: Run) -> ExecutionReason:
    """Choose the persisted reason for creating a Run's next Attempt.

    Args:
        run: READY Run candidate before the claim transaction.

    Returns:
        RECOVERY_RETRY when it carries an arrangement, CONTINUATION when its previous
        Wait round concluded, otherwise INITIAL.

    Example:
        After the chapter's extraction Wait round concludes, a new Agent Attempt is
        CONTINUATION; a pending retry arrangement instead requires RECOVERY_RETRY and
        consumes retry budget."""
    if run.retry is not None:
        return ExecutionReason.RECOVERY_RETRY
    if run.wait is not None and run.wait.conclusion is not WaitConclusion.PENDING:
        return ExecutionReason.CONTINUATION
    return ExecutionReason.INITIAL


def is_claimable_now(run: Run, *, now_us: int) -> bool:
    """Cheaply filter whether a READY candidate is worth sending to the claim command now.

    This prefilter only avoids spending the phase action budget on a Run still in
    backoff. ``claim_run`` rechecks all admission rules transactionally; a candidate
    rejected here still advances the scan cursor.

    Args:
        run: Candidate Run projection from the P5 query.
        now_us: One injected cycle instant in Unix microseconds.

    Returns:
        True when the Run is READY and, if retrying, its not-before instant has
        arrived while its recovery deadline remains open.

    Example:
        A chapter retry with not-before 40 and deadline 90 returns False at time 39,
        True at 40, and False at 90."""
    if run.stage is not RunStage.READY:
        return False
    if run.retry is None:
        return True
    if now_us < run.retry.not_before_at_us:
        return False
    deadline = run.policy.recovery_deadline_at_us
    return deadline is None or now_us < deadline


def needs_physical_action(
    desired_stop: DesiredStop, observation: Observation, attempt_is_sealed: bool
) -> bool:
    """Filter a due Group candidate to decide whether P3 owes a backend call.

    A candidate rejected here is still examined and advances the query cursor; a
    healthy, unsealed, unstopped process is not repeatedly probed just because its
    retry instant is due.

    Args:
        desired_stop: Persisted stop authority for the Execution Group.
        observation: Last persisted physical observation.
        attempt_is_sealed: Whether the worker has lost submission authority.

    Returns:
        True when a stop intent exists, the Attempt is sealed and containment must be
        proven empty, or the current observation is UNKNOWN.

    Example:
        A sealed chapter Attempt with a RUNNING group requires an observation even
        when no stop intent exists; an unsealed healthy group with no stop intent does
        not consume a physical-action slot."""
    if desired_stop is not DesiredStop.NONE:
        return True
    if attempt_is_sealed:
        return True
    return observation is Observation.UNKNOWN
