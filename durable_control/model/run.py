"""The Run: one logical task, its current position, and its single verdict."""

from __future__ import annotations

from dataclasses import dataclass

from durable_control.errors import InvariantViolation
from durable_control.model.enums import (
    Acceptance,
    BackoffKind,
    CompletionDelivery,
    FailureAction,
    JoinMode,
    OrphanAction,
    RetryReason,
    RunKind,
    RunStage,
    TerminalReason,
    Verdict,
    WaitConclusion,
)
from durable_control.model.safety import SafetyContract

_STAGES_WITH_VERDICT = frozenset({RunStage.FINALIZING, RunStage.TERMINAL})
_STAGES_WITHOUT_CURRENT_ATTEMPT = frozenset({RunStage.READY, RunStage.TERMINAL})
_STAGES_ALLOWING_RETRY_ARRANGEMENT = frozenset({RunStage.RUNNING, RunStage.READY})
_TERMINAL_CONCLUSIONS = frozenset(
    {WaitConclusion.SATISFIED, WaitConclusion.UNSATISFIED, WaitConclusion.CANCELLED}
)


@dataclass(frozen=True, slots=True)
class RecoveryPolicy:
    """Immutable, versioned rules for what may happen after a failed execution.

        Invariants:
        ``max_retries`` counts recovery retries only: neither the initial
        execution nor an ordinary continuation consumes budget. The recovery
        deadline is the latest instant at which a *new* recovery claim may be
        taken; it never stops an execution already claimed.
        ``remote_stop_window_us`` is how long a confirmable remote stop may
        stay unconfirmed before the Run ends FAILURE / REMOTE_STOP_UNCONFIRMED
        (Q24 S5, S10); a Run carries one exactly when its contract is
        ``REMOTE_CONFIRMABLE`` (``create_run`` and the schema enforce it).

    Attributes:
        version: Positive policy revision. e.g. ``1`` for the
            first policy attached to the chapter Run.
        failure_action: Policy for explicit handler failures. e.g. ``FailureAction.RETRY``.
        orphan_action: Policy for lost execution ownership. e.g. ``OrphanAction.RETRY`` after lease expiry.
        max_retries: Recovery-retry allowance. e.g. ``2`` retries after the initial extraction attempt.
        backoff_kind: Growth rule for retry delay. e.g.
            ``BackoffKind.EXPONENTIAL``.
        backoff_base_us: First retry delay.
            e.g. ``1_000_000`` for one second.
        backoff_max_us: Maximum retry delay.
            e.g. ``8_000_000`` for an eight-second cap.
        recovery_deadline_at_us: Latest instant for claiming a new retry, or
            ``None`` for no deadline.
        remote_stop_window_us: Confirmation window for a REMOTE_CONFIRMABLE
            task, otherwise ``None``.

    Example:
        The chapter extractor may retry an explicit failure twice with capped
        exponential backoff using ``failure_action=RETRY``,
        ``orphan_action=RETRY``, a one-second base and eight-second maximum.

    Args:
        version: Policy revision; e.g. ``version=1``.
        failure_action: Explicit-failure decision; e.g.
            ``failure_action=FailureAction.RETRY``.
        orphan_action: Lost-worker decision; e.g.
            ``orphan_action=OrphanAction.RETRY``.
        max_retries: Recovery budget after the initial execution; e.g.
            ``max_retries=2``.
        backoff_kind: Retry-delay strategy; e.g.
            ``backoff_kind=BackoffKind.EXPONENTIAL``.
        backoff_base_us: Initial retry delay; e.g. ``1_000_000`` microseconds.
        backoff_max_us: Delay ceiling; e.g. ``8_000_000`` microseconds.
        recovery_deadline_at_us: Last retry-claim instant, or ``None`` when
            unbounded.
        remote_stop_window_us: Remote stop confirmation period only when the
            contract is REMOTE_CONFIRMABLE; otherwise ``None``.
    """

    version: int
    failure_action: FailureAction
    orphan_action: OrphanAction
    max_retries: int
    backoff_kind: BackoffKind
    backoff_base_us: int
    backoff_max_us: int
    recovery_deadline_at_us: int | None = None
    remote_stop_window_us: int | None = None

    def __post_init__(self) -> None:
        """Reject negative budgets and an inverted backoff range.

            Raises:
                InvariantViolation: If any bound is negative or ``backoff_max_us`` is
                below ``backoff_base_us``.


            Returns:
                None after the invariant check passes.

            Example:
                A policy with ``backoff_base_us=1_000_000`` and
                ``backoff_max_us=8_000_000`` passes validation; reversing those
                bounds raises ``InvariantViolation``.
        """
        if self.version <= 0:
            raise InvariantViolation("recovery policy version must be positive")
        if self.max_retries < 0:
            raise InvariantViolation("max_retries must not be negative")
        if self.backoff_base_us < 0 or self.backoff_max_us < 0:
            raise InvariantViolation("backoff bounds must not be negative")
        if self.backoff_max_us < self.backoff_base_us:
            raise InvariantViolation("backoff_max_us must not be below backoff_base_us")
        if self.remote_stop_window_us is not None and self.remote_stop_window_us <= 0:
            raise InvariantViolation("a remote-stop window must be positive")


@dataclass(frozen=True, slots=True)
class RetryArrangement:
    """The Run's one pending retry arrangement.

            Presence of this value *is* the arrangement: there is no separate decision
            row and no PENDING/APPLIED state machine. The four fields exist together or
            not at all, which is why they are modelled as one value rather than four
            nullable columns in the Python type.

        Attributes:
            source_attempt_id: Attempt whose outcome caused recovery. e.g. ``"attempt-run-novel7-ch12-1"``.
            not_before_at_us: Earliest instant at which the replacement can be
                claimed.  e.g. ``2_500_000``.
            reason: Typed cause for arranging retry. e.g.
                ``RetryReason.LEASE_EXPIRED``.
            reason_ref: Reference to the source event/fact. e.g.
                ``"event-lease-expired-attempt-run-novel7-ch12-1"``.

        Example:
            After the first chapter extraction worker's lease expires, a retry
            arrangement can name ``attempt-run-novel7-ch12-1`` as its source, use
            ``RetryReason.LEASE_EXPIRED``, and become claimable at
            ``not_before_at_us=2_500_000``.

        Args:
            source_attempt_id: Failed/lost execution identity; e.g.
                ``"attempt-run-novel7-ch12-1"``.
            not_before_at_us: Earliest retry claim instant; e.g. ``2_500_000``.
            reason: Retry cause; e.g. ``RetryReason.LEASE_EXPIRED``.
            reason_ref: Source-fact reference; e.g.
                ``"event-lease-expired-attempt-run-novel7-ch12-1"``.
    """

    source_attempt_id: str
    not_before_at_us: int
    reason: RetryReason
    reason_ref: str

    def __post_init__(self) -> None:
        """Reject an arrangement without a source or a reason reference.

            Raises:
                InvariantViolation: If the source Attempt or reason reference is
                empty, or the earliest claim instant is negative.


            Returns:
                None after the invariant check passes.

            Example:
                An arrangement with source attempt
                ``"attempt-run-novel7-ch12-1"`` and reason reference
                ``"event-lease-expired-attempt-run-novel7-ch12-1"`` passes; an
                empty reason reference raises ``InvariantViolation``.
        """
        if not self.source_attempt_id:
            raise InvariantViolation("retry arrangement must name a source attempt")
        if not self.reason_ref:
            raise InvariantViolation("retry arrangement must reference its reason fact")
        if self.not_before_at_us < 0:
            raise InvariantViolation("retry not_before must not be negative")


@dataclass(frozen=True, slots=True)
class WaitRound:
    """The waiter Run's projection of its current Wait generation.

        Invariants:
        PENDING carries no winner, result or resolved time. ``ANY`` records a
        winner only when it is SATISFIED; ``ALL`` never records one. Every
        terminal conclusion carries a result reference and a resolved time, so
        the round has exactly one immutable authoritative outcome.

    Attributes:
        generation: One-based Wait round. e.g. ``1``
            for the chapter Run's first child-work round.
        join_mode: Child aggregation rule. e.g.
            ``JoinMode.ALL`` when every child must finish.
        acceptance: Result rule for satisfying the round. e.g. ``Acceptance.SUCCESS`` when all child tasks must succeed.
        conclusion: Current/terminal round outcome. e.g. ``PENDING`` before children settle.
        winner_wait_id: Winning member for satisfied ANY rounds, otherwise
            ``None``.
        result_ref: Settled round result reference, or ``None`` while pending.
        resolved_at_us: Settlement instant, or ``None`` while pending.

    Example:
        A parent waiting for every chapter subtask starts with generation 1,
        ``join_mode=ALL``, ``acceptance=SUCCESS``, and ``conclusion=PENDING``;
        winner, result reference, and resolved instant are all absent.

    Args:
        generation: ``int``; shape example: ``generation=1``.
        join_mode: Child-join rule; e.g. ``JoinMode.ALL``.
        acceptance: Successful-result requirement; e.g. ``Acceptance.SUCCESS``.
        conclusion: Round state; e.g. ``WaitConclusion.PENDING`` before any
            child completes.
        winner_wait_id: ``str | None``; shape example: ``winner_wait_id=None``.
        result_ref: ``str | None``; shape example: ``result_ref=None``.
        resolved_at_us: ``int | None``; shape example: ``resolved_at_us=None``.
    """

    generation: int
    join_mode: JoinMode
    acceptance: Acceptance
    conclusion: WaitConclusion
    winner_wait_id: str | None = None
    result_ref: str | None = None
    resolved_at_us: int | None = None

    def __post_init__(self) -> None:
        """Enforce the closed combinations of a Wait round projection.

            Raises:
                InvariantViolation: If the generation is not positive, or the
                conclusion does not match the winner / result / time fields.


            Returns:
                None after the invariant check passes.

            Example:
                A pending ALL round with no winner/result/time is valid; an ALL round that names one winner raises ``InvariantViolation``.
        """
        if self.generation <= 0:
            raise InvariantViolation("a wait round generation starts at 1")
        is_terminal = self.conclusion in _TERMINAL_CONCLUSIONS
        if not is_terminal:
            if self.winner_wait_id is not None:
                raise InvariantViolation("a PENDING wait round has no winner")
            if self.result_ref is not None or self.resolved_at_us is not None:
                raise InvariantViolation("a PENDING wait round has no result or resolved time")
            return
        if self.result_ref is None or self.resolved_at_us is None:
            raise InvariantViolation("a settled wait round needs a result ref and resolved time")
        if self.join_mode is JoinMode.ALL and self.winner_wait_id is not None:
            raise InvariantViolation("ALL never records a single winner")
        wants_winner = (
            self.join_mode is JoinMode.ANY and self.conclusion is WaitConclusion.SATISFIED
        )
        if wants_winner and self.winner_wait_id is None:
            raise InvariantViolation("a satisfied ANY round must record its winner")
        if not wants_winner and self.winner_wait_id is not None:
            raise InvariantViolation("only a satisfied ANY round records a winner")


@dataclass(frozen=True, slots=True)
class RunVerdict:
    """The Run's single accepted business decision.

        The three fields are one value because the design requires them to be wholly
        absent or wholly present. ``result_ref`` stays optional: a cancelled Run may
        have no result body while still having a verdict.

    Attributes:
        verdict: Immutable business decision. e.g.
            ``Verdict.SUCCESS`` after the chapter extraction handler succeeds.
        verdict_at_us: Acceptance instant in the injected clock domain. Integer microseconds; e.g. ``4_200_000``.
        terminal_reason: Why the decision was reached. e.g. ``TerminalReason.HANDLER_SUCCESS``.
        result_ref: Optional stored output reference. e.g. ``"result-run-novel7-ch12"`` for the extracted facts.

    Example:
        A successfully completed chapter Run can carry ``Verdict.SUCCESS`` at
        ``4_200_000`` microseconds with reason
        ``TerminalReason.HANDLER_SUCCESS`` and a result reference to its
        extracted facts.

    Args:
        verdict: Accepted task outcome; e.g. ``Verdict.SUCCESS``.
        verdict_at_us: Acceptance timestamp; e.g. ``4_200_000``.
        terminal_reason: Typed completion cause; e.g.
            ``TerminalReason.HANDLER_SUCCESS``.
        result_ref: Stored output ID, or ``None`` when no body exists; e.g.
            ``"result-run-novel7-ch12"``.
    """

    verdict: Verdict
    verdict_at_us: int
    terminal_reason: TerminalReason
    result_ref: str | None = None

    def __post_init__(self) -> None:
        """Reject a verdict without an acceptance instant.

            Raises:
                InvariantViolation: If the acceptance instant is not positive.


            Returns:
                None after the invariant check passes.

            Example:
                A success verdict accepted at ``4_200_000`` passes; a verdict with timestamp ``0`` raises ``InvariantViolation``.
        """
        if self.verdict_at_us <= 0:
            raise InvariantViolation("a verdict needs the instant it was accepted")


@dataclass(frozen=True, slots=True)
class Run:
    """One logical task that keeps its identity across suspension and restart.

        Invariants enforced here are row-local only:
        * READY and TERMINAL hold no current Attempt.
        * A verdict exists exactly in FINALIZING and TERMINAL.
        * TERMINAL carries a terminal instant, other stages do not.
        * A pending retry arrangement excludes a verdict and only occurs in
        RUNNING or READY.
        * ``NOTIFY`` delivery names a recipient that is not this Run;
        ``NONE`` names nobody.
        * ``retry_budget_used`` never exceeds the policy's ``max_retries``.

        Cross-row rules (the current Attempt belongs to this Run, every Group is
        REAPED before TERMINAL, no LIVE outgoing Ownership at TERMINAL) belong to the
        DDL and to the commands.

    Attributes:
        run_id: Durable logical task identity. e.g.
            ``"run-novel7-ch12"`` for the chapter extraction task.
        session_id: Owning Agent session. e.g.
            ``"session-novel7"``.
        root_run_id: Root of this run tree. equal to
            ``run_id`` for that root extraction.
        created_by_run_id: Parent Run that spawned this child, or ``None`` for
            a root Run.
        turn_id: Owning conversational turn when the Run represents one;
            otherwise ``None``.
        turn_origin_revision: Verified user-message revision for a user-turn
            Agent Run; otherwise ``None``.
        task_id: Optional durable task identity associated with the Run. e.g. ``"extract-chapter-12"``.
        kind: Durable work category. use the kind selected
            for the chapter-extraction adapter.
        input_json: Canonical serialized adapter input. e.g.
            ``{"chapter_id":"ch.00012","novel_id":"novel-7"}``.
        input_digest: Digest of the canonical input. the stored
            digest for that serialized chapter request.
        idempotency_scope: Scope in which request keys are unique. e.g. ``"novel-7:chapter-extraction"``.
        idempotency_key: Optional caller-provided retry-safe key. e.g. ``"extract:ch.00012:v1"``.
        adapter_id: Registered executor identity. e.g.
            ``"agent.chapter-extract"``.
        adapter_version: Version of the selected adapter contract. e.g. ``"1"``.
        capability_digest: Digest of the capabilities captured for this Run.
            use the digest stored at submission time.
        contract: Immutable safety contract governing the work. use the chapter task's validated contract.
        authorization_ref: Reference to the authorization decision. e.g. ``"grant-novel7-ch12"``.
        stage: Current lifecycle stage. e.g.
            ``RunStage.RUNNING`` while its Attempt executes.
        version: Monotonic row version. e.g. ``2`` after one
            successful state transition from initial version 1.
        priority: Scheduling priority. e.g. ``10`` for a
            user-requested chapter task.
        created_at_us: Creation instant in the injected clock domain. Integer microseconds; e.g. ``1_000_000``.
        updated_at_us: Last transition instant in the same clock domain. Integer microseconds; e.g. ``1_500_000`` after dispatch.
        terminal_at_us: Terminal instant only after terminalization. ``None`` while the extraction is RUNNING.
        current_attempt_id: Current execution identity, or ``None`` in stages
            without an active Attempt. e.g.
            ``"attempt-run-novel7-ch12-1"`` while running.
        execution_epoch: Fencing epoch for execution ownership. e.g. ``1`` for the first execution.
        checkpoint_ref: Durable continuation reference, when suspended. e.g. ``"checkpoint-novel7-ch12"`` after a wait.
        policy: Recovery policy governing lease expiry/retry. use the policy persisted when this task was
            admitted.
        retry_budget_used: Number of consumed retries.
            ``int``; e.g. ``0`` before recovery.
        retry: Pending retry arrangement, otherwise ``None``.
        wait: Current Wait round, otherwise ``None``. populated while the parent waits for child
            work.
        completion_delivery: How completion is delivered. ``NONE`` for a root task with no recipient.
        completion_recipient_run_id: Recipient Run for notification delivery,
            otherwise ``None``.
        verdict: Terminal result, present only in FINALIZING/TERMINAL. ``None`` while work is running.

    Example:
        While chapter ``ch.00012`` is executing, its persisted Run can have
        ``run_id="run-novel7-ch12"``, ``session_id="session-novel7"``,
        ``stage=RunStage.RUNNING``, ``version=2``, and
        ``current_attempt_id="attempt-run-novel7-ch12-1"``. It has no verdict
        or terminal timestamp until terminalization.

    Args:
        run_id: Logical chapter-work identity; e.g. ``"run-novel7-ch12"``.
        session_id: Owning novel session; e.g. ``"session-novel7"``.
        root_run_id: Root task identity; equal to ``run_id`` for this root.
        created_by_run_id: Parent Run ID for child work, or ``None`` here.
        turn_id: Owning user turn if applicable; e.g. ``"turn-12"``.
        turn_origin_revision: Verified user-message revision, or ``None`` for
            work that is not a user-turn Run.
        task_id: Optional business task ID; e.g. ``"extract-chapter-12"``.
        kind: The adapter's selected ``RunKind`` for chapter extraction.
        input_json: Canonical chapter input JSON for novel ``novel-7``.
        input_digest: Digest of that canonical JSON from admission.
        idempotency_scope: Novel-scoped uniqueness boundary; e.g.
            ``"novel-7:chapter-extraction"``.
        idempotency_key: Caller retry key; e.g. ``"extract:ch.00012:v1"``.
        adapter_id: Registered chapter executor; e.g.
            ``"agent.chapter-extract"``.
        adapter_version: Executor contract version; e.g. ``"1"``.
        capability_digest: Captured capability-set digest for this request.
        contract: Validated safety contract selected for this chapter task.
        authorization_ref: Authorization record reference;
            e.g. ``"grant-novel7-ch12"``.
        stage: Current stage; e.g. ``RunStage.RUNNING`` during execution.
        version: Row version; e.g. ``2`` after dispatch.
        priority: Scheduler priority; e.g. ``10`` for the submitted task.
        created_at_us: Injected-clock creation instant; e.g. ``1_000_000``.
        updated_at_us: Last transition instant; e.g. ``1_500_000``.
        terminal_at_us: Terminal instant; ``None`` while RUNNING.
        current_attempt_id: Active attempt; e.g.
            ``"attempt-run-novel7-ch12-1"`` while RUNNING.
        execution_epoch: Fencing generation; e.g. ``1`` for the first attempt.
        checkpoint_ref: Suspension checkpoint ID; ``None`` before suspension.
        policy: Persisted recovery policy used by dispatch/recovery.
        retry_budget_used: Consumed recovery retries; e.g. ``0`` initially.
        retry: Pending retry arrangement, or ``None`` for ordinary execution.
        wait: Current child wait round, or ``None`` when not waiting.
        completion_delivery: Completion policy; ``NONE`` for the root Run.
        completion_recipient_run_id: Recipient for NOTIFY delivery, or
            ``None`` for this root task.
        verdict: Final outcome, or ``None`` while the Run is RUNNING.
    """

    run_id: str
    session_id: str
    root_run_id: str
    created_by_run_id: str | None
    turn_id: str | None
    #: The verified ``UserMessageReceived`` revision of a user-turn Agent Run
    #: (rework D4); ``None`` for every other Run.
    turn_origin_revision: int | None
    task_id: str | None
    kind: RunKind
    input_json: str
    input_digest: str
    idempotency_scope: str
    idempotency_key: str | None
    adapter_id: str
    adapter_version: str
    capability_digest: str
    contract: SafetyContract
    authorization_ref: str
    stage: RunStage
    version: int
    priority: int
    created_at_us: int
    updated_at_us: int
    terminal_at_us: int | None
    current_attempt_id: str | None
    execution_epoch: int
    checkpoint_ref: str | None
    policy: RecoveryPolicy
    retry_budget_used: int
    retry: RetryArrangement | None
    wait: WaitRound | None
    completion_delivery: CompletionDelivery
    completion_recipient_run_id: str | None
    verdict: RunVerdict | None

    def __post_init__(self) -> None:
        """Enforce every row-local Run invariant.

            Raises:
                InvariantViolation: If any field group is inconsistent with the
                stage, the verdict, or the recovery policy.


            Returns:
                None after the invariant check passes.

            Example:
                A RUNNING chapter Run with an active attempt and no verdict passes; a TERMINAL Run without a verdict raises ``InvariantViolation``.
        """
        self._check_identity()
        self._check_execution_position()
        self._check_verdict_and_terminal_time()
        self._check_retry_arrangement()
        self._check_delivery()

    def _check_identity(self) -> None:
        """Reject empty identity, definition and adapter binding fields.


        Raises:
            InvariantViolation: A required Run/session/root identity, input digest, idempotency scope, Adapter binding, or authorization reference is empty; the Run is its own creator; or ``version`` is not positive.

        Returns:
            None after the invariant check passes.

        Example:
            A Run with ``run_id="run-novel7-ch12"`` and a non-empty adapter binding passes; an empty ``authorization_ref`` raises ``InvariantViolation``.
        """
        if not self.run_id or not self.session_id or not self.root_run_id:
            raise InvariantViolation("a run needs run, session and root identities")
        if self.created_by_run_id == self.run_id:
            raise InvariantViolation("a run cannot be its own creator")
        if not self.input_digest or not self.idempotency_scope:
            raise InvariantViolation("a run needs an input digest and an idempotency scope")
        if not self.adapter_id or not self.adapter_version or not self.capability_digest:
            raise InvariantViolation("a run needs a complete adapter binding")
        if not self.authorization_ref:
            raise InvariantViolation("a run needs an authorization reference")
        if self.version <= 0:
            raise InvariantViolation("a run version starts at 1")

    def _check_execution_position(self) -> None:
        """Reject an execution position inconsistent with the stage or budget.


        Raises:
            InvariantViolation: Execution epoch or retry usage is negative, retry usage exceeds the persisted policy budget, or a stage that holds no execution has a current Attempt.

        Returns:
            None after the invariant check passes.

        Example:
            A RUNNING chapter Run may name its current attempt; a READY Run carrying ``current_attempt_id="attempt-run-novel7-ch12-1"`` raises ``InvariantViolation``.
        """
        if self.execution_epoch < 0:
            raise InvariantViolation("execution_epoch must not be negative")
        if self.retry_budget_used < 0:
            raise InvariantViolation("retry_budget_used must not be negative")
        if self.retry_budget_used > self.policy.max_retries:
            raise InvariantViolation("retry_budget_used must not exceed max_retries")
        if self.stage in _STAGES_WITHOUT_CURRENT_ATTEMPT and self.current_attempt_id is not None:
            raise InvariantViolation(f"{self.stage} holds no current attempt")

    def _check_verdict_and_terminal_time(self) -> None:
        """Reject a verdict outside FINALIZING/TERMINAL and a misplaced terminal time.


        Raises:
            InvariantViolation: Verdict presence does not match FINALIZING/TERMINAL, or ``terminal_at_us`` is present outside TERMINAL or absent within it.

        Returns:
            None after the invariant check passes.

        Example:
            A RUNNING Run with no verdict or terminal timestamp passes; a TERMINAL Run without ``terminal_at_us`` raises ``InvariantViolation``.
        """
        has_verdict = self.verdict is not None
        needs_verdict = self.stage in _STAGES_WITH_VERDICT
        if has_verdict != needs_verdict:
            raise InvariantViolation(f"{self.stage} and verdict presence disagree")
        if (self.stage is RunStage.TERMINAL) != (self.terminal_at_us is not None):
            raise InvariantViolation("terminal_at_us exists exactly in TERMINAL")

    def _check_retry_arrangement(self) -> None:
        """Reject a retry arrangement that coexists with a verdict or a wrong stage.


        Raises:
            InvariantViolation: A pending retry coexists with a verdict or the Run stage does not allow a retry arrangement.

        Returns:
            None after the invariant check passes.

        Example:
            A READY or RUNNING chapter Run may carry its pending retry arrangement; carrying that retry alongside a verdict raises ``InvariantViolation``.
        """
        if self.retry is None:
            return
        if self.verdict is not None:
            raise InvariantViolation("a pending retry cannot coexist with a verdict")
        if self.stage not in _STAGES_ALLOWING_RETRY_ARRANGEMENT:
            raise InvariantViolation(f"{self.stage} cannot hold a pending retry")

    def _check_delivery(self) -> None:
        """Reject a delivery contract whose recipient does not match its mode.


        Raises:
            InvariantViolation: NONE delivery names a recipient, NOTIFY lacks one, or the Run names itself as recipient.

        Returns:
            None after the invariant check passes.

        Example:
            A root chapter Run using ``CompletionDelivery.NONE`` with no recipient passes; NOTIFY without a recipient raises ``InvariantViolation``.
        """
        recipient = self.completion_recipient_run_id
        if self.completion_delivery is CompletionDelivery.NONE:
            if recipient is not None:
                raise InvariantViolation("NONE delivery names no recipient")
            return
        if recipient is None:
            raise InvariantViolation("NOTIFY delivery must name a recipient")
        if recipient == self.run_id:
            raise InvariantViolation("a run cannot notify itself")
