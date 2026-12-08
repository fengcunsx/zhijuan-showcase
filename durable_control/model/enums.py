"""Every closed enumeration of the durable control plane.

Each value here is mirrored by a ``CHECK`` constraint in the DDL. A value that
takes part in a scan, a compare-and-set, or an invariant decision never lives
only inside a JSON payload.
"""

from __future__ import annotations

import enum


class RunKind(enum.StrEnum):
    """What kind of handler a Run's Adapter drives. Script counts as SERVICE.

        Example:
            A chapter-writing invocation uses MAIN_AGENT; an approved Tool child uses TOOL.
    """

    MAIN_AGENT = "MAIN_AGENT"
    SUBAGENT = "SUBAGENT"
    SERVICE = "SERVICE"
    TOOL = "TOOL"


class RunStage(enum.StrEnum):
    """Lifecycle phase of a Run. It never encodes the business verdict.

        Example:
            An export awaiting editor input is WAITING; accepted output moves through FINALIZING to TERMINAL.
    """

    READY = "READY"
    RUNNING = "RUNNING"
    WAITING = "WAITING"
    CANCELLING = "CANCELLING"
    FINALIZING = "FINALIZING"
    TERMINAL = "TERMINAL"


class Verdict(enum.StrEnum):
    """The single immutable business decision about a Run.

        Example:
            A completed extraction stores SUCCESS once; later cancellation cannot rewrite it.
    """

    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    CANCELLED = "CANCELLED"


class TerminalReason(enum.StrEnum):
    """Why a Run reached its verdict, kept apart from the verdict itself.

        Example:
            Successful chapter output is SUCCESS/HANDLER_SUCCESS; an unconfirmed remote stop is FAILURE/REMOTE_STOP_UNCONFIRMED.
    """

    HANDLER_SUCCESS = "HANDLER_SUCCESS"
    HANDLER_FAILURE = "HANDLER_FAILURE"
    RECOVERY_EXHAUSTED = "RECOVERY_EXHAUSTED"
    RETRY_WINDOW_EXPIRED = "RETRY_WINDOW_EXPIRED"
    UNSAFE_EFFECT_UNRESOLVED = "UNSAFE_EFFECT_UNRESOLVED"
    CANCELLED_BY_REQUEST = "CANCELLED_BY_REQUEST"
    PREPARE_REFUSED = "PREPARE_REFUSED"
    #: The local execution stopped, but a remote side whose Adapter promised a
    #: confirmable stop was not confirmed stopped within the policy window (Q24
    #: S1). The verdict is FAILURE: CANCELLED would claim the remote side stopped.
    REMOTE_STOP_UNCONFIRMED = "REMOTE_STOP_UNCONFIRMED"


class AttemptStage(enum.StrEnum):
    """Lifecycle phase of one execution instance.

        Example:
            A chapter Attempt moves CLAIMED before launch, RUNNING after T2, SEALED after outcome, then FINALIZED after Group reap.
    """

    CLAIMED = "CLAIMED"
    RUNNING = "RUNNING"
    SEALED = "SEALED"
    FINALIZED = "FINALIZED"


class ExecutionReason(enum.StrEnum):
    """Why an Attempt was created. Only RECOVERY_RETRY consumes retry budget.

        Example:
            An approval continuation is CONTINUATION and does not spend recovery retry budget.
    """

    INITIAL = "INITIAL"
    CONTINUATION = "CONTINUATION"
    RECOVERY_RETRY = "RECOVERY_RETRY"


class OutcomeKind(enum.StrEnum):
    """What one execution produced.

        Example:
            An Agent that saves a checkpoint for editor approval reports SUSPEND, not terminal failure.
    """

    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    SUSPEND = "SUSPEND"
    CANCELLED = "CANCELLED"


class SealReason(enum.StrEnum):
    """Closed union of why an Attempt stopped accepting business submissions.

            ``HANDLER_RETURNED`` is the only cooperative reason; the rest are written by
            the system when there is no Worker outcome, so that a sealed Attempt is never
            left without a stated cause.

            ``ADAPTER_REJECTED`` is the one seal written by a Worker *before* the Handler
            gate: the Adapter's second check (exact binding, capability digest,
            authorization) failed, so the Handler was never called. It is not a business
            failure of the Run and never produces a verdict or a retry arrangement
            (core model AD04; open design question Q11). Since the 2026-09-23 revision
            of AD04 it is the **binding-scoped** refusal only.

            ``PREPARE_REFUSED`` is the Run-scoped refusal before the gate (input,
            authorization or checkpoint mismatch, or a precondition that no longer
            holds): the Handler was never called, and the Run ends FAILURE
            ``PREPARE_REFUSED`` without a retry (ADR-0029 §20).

        Example:
            A changed admitted prompt digest causes PREPARE_REFUSED before Handler execution; a missing host binding is ADAPTER_REJECTED and returns the Run to admission.
    """

    HANDLER_RETURNED = "HANDLER_RETURNED"
    STARTUP_FAILED = "STARTUP_FAILED"
    STARTUP_TIMEOUT = "STARTUP_TIMEOUT"
    WORKER_EXITED_WITHOUT_OUTCOME = "WORKER_EXITED_WITHOUT_OUTCOME"
    LEASE_EXPIRED = "LEASE_EXPIRED"
    CONTAINMENT_LOST = "CONTAINMENT_LOST"
    FORCED_CANCEL = "FORCED_CANCEL"
    ADAPTER_REJECTED = "ADAPTER_REJECTED"
    PREPARE_REFUSED = "PREPARE_REFUSED"


class GroupStage(enum.StrEnum):
    """Lifecycle phase of one Attempt's physical containment.

        Example:
            P5 stores ALLOCATING before backend create; P3 marks REAPED only after whole-containment EMPTY proof.
    """

    ALLOCATING = "ALLOCATING"
    TRACKING = "TRACKING"
    REAPED = "REAPED"


class DesiredStop(enum.StrEnum):
    """Persisted stop intent. It only ever strengthens.

        Example:
            A cancellation may strengthen GRACEFUL to FORCE, but never weaken back to NONE.
    """

    NONE = "NONE"
    GRACEFUL = "GRACEFUL"
    FORCE = "FORCE"


class Observation(enum.StrEnum):
    """Physical fact about a containment. UNKNOWN never stands in for EMPTY.

        Example:
            A host probe failure records UNKNOWN and keeps the chapter execution position occupied.
    """

    UNKNOWN = "UNKNOWN"
    LIVE = "LIVE"
    EMPTY = "EMPTY"


class BackendKind(enum.StrEnum):
    """Which containment technology holds an Execution Group.

        Example:
            A Linux production Worker can be held by CGROUP_V2; the deterministic test backend is IN_PROCESS.
    """

    JOB_OBJECT = "JOB_OBJECT"
    CGROUP_V2 = "CGROUP_V2"
    PROCESS_GROUP_DEGRADED = "PROCESS_GROUP_DEGRADED"
    IN_PROCESS = "IN_PROCESS"


class StopReason(enum.StrEnum):
    """Why a stop intent was recorded on an Execution Group.

        Example:
            If chapter startup misses its deadline before T2, the stop intent is STARTUP_TIMEOUT.
    """

    CANCELLATION = "CANCELLATION"
    STARTUP_TIMEOUT = "STARTUP_TIMEOUT"
    LEASE_EXPIRED = "LEASE_EXPIRED"
    SEALED_CLEANUP = "SEALED_CLEANUP"
    HOST_DRAINING = "HOST_DRAINING"


class WaitKind(enum.StrEnum):
    """What a Wait is waiting on.

        Example:
            Editor approval is HUMAN; a research child is CHILD_RUN; an elapsed delay is TIMER.
    """

    CHILD_RUN = "CHILD_RUN"
    HUMAN = "HUMAN"
    TIMER = "TIMER"
    EXTERNAL = "EXTERNAL"


class WaitState(enum.StrEnum):
    """Three-state Wait lifecycle. OPEN moves to exactly one terminal state.

        Example:
            An approval Wait stays OPEN until a human answer resolves it; parent cancellation cancels it instead.
    """

    OPEN = "OPEN"
    RESOLVED = "RESOLVED"
    CANCELLED = "CANCELLED"


class WaitResolutionKind(enum.StrEnum):
    """Closed union of definite answers a Wait can receive.

            ``RESOLVED`` means an answer arrived, not that the answer was favourable;
            :func:`resolution_counts_as_success` is the only place that maps an answer to
            the ``SUCCESS`` acceptance rule.

        Example:
            HUMAN_REJECTED is a definite answer but fails SUCCESS acceptance; TIMER_ELAPSED satisfies its timer condition.
    """

    CHILD_SUCCESS = "CHILD_SUCCESS"
    CHILD_FAILURE = "CHILD_FAILURE"
    CHILD_CANCELLED = "CHILD_CANCELLED"
    HUMAN_APPROVED = "HUMAN_APPROVED"
    HUMAN_REJECTED = "HUMAN_REJECTED"
    TIMER_ELAPSED = "TIMER_ELAPSED"
    EXTERNAL_ACCEPTED = "EXTERNAL_ACCEPTED"
    EXTERNAL_REJECTED = "EXTERNAL_REJECTED"
    DEADLINE_EXCEEDED = "DEADLINE_EXCEEDED"


_SUCCESSFUL_RESOLUTIONS = frozenset(
    {
        WaitResolutionKind.CHILD_SUCCESS,
        WaitResolutionKind.HUMAN_APPROVED,
        WaitResolutionKind.TIMER_ELAPSED,
        WaitResolutionKind.EXTERNAL_ACCEPTED,
    }
)


def resolution_counts_as_success(kind: WaitResolutionKind) -> bool:
    """Report whether a definite answer satisfies the ``SUCCESS`` acceptance rule.

        A TIMER that elapsed met its condition and counts as success. A rejected
        human decision and a non-timer deadline overrun are definite answers that do
        not.

    Args:
        kind: The persisted Wait answer, such as ``CHILD_SUCCESS`` for a child Run that finished chapter analysis or ``DEADLINE_EXCEEDED`` for a timer overrun.

    Returns:
        ``True`` when the answer satisfies ``Acceptance.SUCCESS``; a timer deadline overrun and a rejected human decision return ``False``.

    Example:
        ``resolution_counts_as_success(WaitResolutionKind.CHILD_SUCCESS)`` returns ``True``, while ``resolution_counts_as_success(WaitResolutionKind.DEADLINE_EXCEEDED)`` returns ``False``.
    """
    return kind in _SUCCESSFUL_RESOLUTIONS


class WaitCancelReason(enum.StrEnum):
    """Why an OPEN Wait was withdrawn rather than answered.

        Example:
            Cancelling the chapter Run withdraws its open approval Wait as PARENT_CANCELLED rather than recording a negative answer.
    """

    PARENT_CANCELLED = "PARENT_CANCELLED"
    GENERATION_CLOSED = "GENERATION_CLOSED"
    BARRIER_SETTLED = "BARRIER_SETTLED"


class WaitSubmissionSource(enum.StrEnum):
    """Authenticated origin allowed to resolve a Wait of a given kind.

        Example:
            A child result is submitted through CHILD_TERMINAL; an editor responds through HUMAN.
    """

    CHILD_TERMINAL = "CHILD_TERMINAL"
    HUMAN = "HUMAN"
    TIMER = "TIMER"
    EXTERNAL = "EXTERNAL"


class JoinMode(enum.StrEnum):
    """Flat aggregation rule of one Wait round.

        Example:
            A chapter waiting for both outline and research children uses ALL and waits for both.
    """

    ALL = "ALL"
    ANY = "ANY"


class Acceptance(enum.StrEnum):
    """What counts as satisfying a Wait round.

        Example:
            A caller that can use any child result selects ANY_RESULT; one requiring successful research selects SUCCESS.
    """

    ANY_RESULT = "ANY_RESULT"
    SUCCESS = "SUCCESS"


class WaitConclusion(enum.StrEnum):
    """Immutable outcome of one Wait round, projected onto the waiter Run.

        Example:
            An ALL round stays PENDING until every child settles, then publishes one SATISFIED or UNSATISFIED result ref.
    """

    PENDING = "PENDING"
    SATISFIED = "SATISFIED"
    UNSATISFIED = "UNSATISFIED"
    CANCELLED = "CANCELLED"


class OwnershipState(enum.StrEnum):
    """Whether a parent still carries lifecycle responsibility for a child.

        Example:
            A parent keeps LIVE ownership while responsible for cancelling its research child, then records RELEASED.
    """

    LIVE = "LIVE"
    RELEASED = "RELEASED"


class CancellationMode(enum.StrEnum):
    """Stop strength. It only ever strengthens.

        Example:
            A user can request GRACEFUL for a chapter Worker before escalation to FORCE.
    """

    GRACEFUL = "GRACEFUL"
    FORCE = "FORCE"


class CancellationState(enum.StrEnum):
    """Minimal lifecycle shared by a Cancellation and each of its Members.

        Example:
            The request stays ACTIVE while member cleanup is owed and becomes COMPLETED after obligations drain.
    """

    ACTIVE = "ACTIVE"
    COMPLETED = "COMPLETED"


class RequestDisposition(enum.StrEnum):
    """Stable receipt returned to a cancellation requester.

        Example:
            A second cancellation request for an already-cancelling Run returns JOINED_EXISTING.
    """

    ACCEPTED_NEW = "ACCEPTED_NEW"
    JOINED_EXISTING = "JOINED_EXISTING"
    ALREADY_TERMINAL = "ALREADY_TERMINAL"


class ReconciliationState(enum.StrEnum):
    """Two-state lifecycle of one uncertain-effect occurrence.

        Example:
            An export timeout without a response leaves the external-effect obligation OPEN until evidence arrives.
    """

    OPEN = "OPEN"
    RESOLVED = "RESOLVED"


class ReconciliationTargetKind(enum.StrEnum):
    """What kind of affected end a reconciliation is about.

        Example:
            An export write whose destination service may have committed is a SERVICE_EFFECT.
    """

    TOOL_EFFECT = "TOOL_EFFECT"
    SERVICE_EFFECT = "SERVICE_EFFECT"
    EXTERNAL_RESOURCE = "EXTERNAL_RESOURCE"


class ReconciliationReason(enum.StrEnum):
    """Why the effect of an execution is uncertain.

        Example:
            A Worker crash after sending an export but before sealing records WORKER_EXITED_WITHOUT_OUTCOME.
    """

    WORKER_EXITED_WITHOUT_OUTCOME = "WORKER_EXITED_WITHOUT_OUTCOME"
    UNSAFE_EFFECT_UNKNOWN = "UNSAFE_EFFECT_UNKNOWN"
    REMOTE_UNCONFIRMED = "REMOTE_UNCONFIRMED"


class ReconciliationResolutionKind(enum.StrEnum):
    """Closed union of what an investigation of the affected end established.

        Example:
            Destination readback yields EFFECT_OCCURRED; remote stop confirmation answers only whether the job stopped.
    """

    EFFECT_OCCURRED = "EFFECT_OCCURRED"
    EFFECT_NOT_OCCURRED = "EFFECT_NOT_OCCURRED"
    EFFECT_PARTIAL = "EFFECT_PARTIAL"
    EFFECT_COMPENSATED = "EFFECT_COMPENSATED"
    #: The remote side was machine-confirmed stopped (Q24 S6, S9). The only
    #: resolution a ``REMOTE_UNCONFIRMED`` obligation accepts, and it answers
    #: nothing else: whether an effect happened is a separate obligation.
    REMOTE_STOP_CONFIRMED = "REMOTE_STOP_CONFIRMED"


class ReconciliationClosedBy(enum.StrEnum):
    """Which authority closed an obligation (Q23 design §2.3).

            Recorded as a typed column; ``submitted_by`` stays a human-readable string
            and no decision reads it.

        Example:
            An owning Run closes through OWNER_EXECUTION; a later verified user decision records HUMAN_DECISION.
    """

    OWNER_EXECUTION = "OWNER_EXECUTION"
    SESSION_AGENT_EXECUTION = "SESSION_AGENT_EXECUTION"
    HUMAN_DECISION = "HUMAN_DECISION"
    #: A host probe asked the Run's own Adapter, and the command re-verified the
    #: binding, the target and the finding (Q24 S9). Only ``confirm_remote_stop``
    #: writes it.
    ADAPTER_PROBE = "ADAPTER_PROBE"


class EvidenceProvenance(enum.StrEnum):
    """Where the fact a resolution records came from (Q23 design §2.3).

        Example:
            A provider readback is ADAPTER_QUERY; a user assertion is HUMAN_ASSERTION, not machine verification.
    """

    ADAPTER_QUERY = "ADAPTER_QUERY"
    """The obligation Run's own Adapter was asked about the recorded target."""

    EXECUTION_REPORTED = "EXECUTION_REPORTED"
    """An execution with authority submitted evidence it obtained itself."""

    HUMAN_ASSERTION = "HUMAN_ASSERTION"
    """A person asserted it through the trusted entry. Never machine-verified."""


class ReconciliationConflictKind(enum.StrEnum):
    """Why an authenticated submission lost (Q23 design §5.3).

        Example:
            A late Worker report after the editor decision has won is recorded as SUPERSEDED before refusal.
    """

    CONFLICT = "CONFLICT"
    """It differs from a human conclusion already adopted for the obligation."""

    SUPERSEDED = "SUPERSEDED"
    """The obligation had already been closed by another route."""


class CompletionDelivery(enum.StrEnum):
    """How a Run's terminal result reaches an asynchronous recipient.

        Example:
            A root chapter Run uses NONE; a delegated research child can notify its parent with NOTIFY.
    """

    NONE = "NONE"
    NOTIFY = "NOTIFY"


class NotificationType(enum.StrEnum):
    """Closed union of inbox event semantics.

        Example:
            A completed background research Run creates BACKGROUND_RUN_COMPLETED for its recipient.
    """

    BACKGROUND_RUN_COMPLETED = "BACKGROUND_RUN_COMPLETED"


class NotificationState(enum.StrEnum):
    """Three-state inbox lifecycle. SUPPRESSED never impersonates CONSUMED.

        Example:
            A completion remains PENDING until the next safe Agent boundary consumes it; recipient policy may suppress it.
    """

    PENDING = "PENDING"
    CONSUMED = "CONSUMED"
    SUPPRESSED = "SUPPRESSED"


class SuppressionReason(enum.StrEnum):
    """Why a pending notification will never be injected.

        Example:
            If a parent chapter Run terminates first, its late child completion is suppressed as RECIPIENT_TERMINAL.
    """

    RECIPIENT_TERMINAL = "RECIPIENT_TERMINAL"
    RECIPIENT_CANCELLED = "RECIPIENT_CANCELLED"


class ResultKind(enum.StrEnum):
    """What role an immutable stored body plays.

        Example:
            Chapter output is RUN_OUTPUT; an approval round is WAIT_ROUND; resumable Agent state is CHECKPOINT.
    """

    RUN_OUTPUT = "RUN_OUTPUT"
    RUN_ERROR = "RUN_ERROR"
    WAIT_ROUND = "WAIT_ROUND"
    CHECKPOINT = "CHECKPOINT"
    EVIDENCE = "EVIDENCE"


class StorageKind(enum.StrEnum):
    """Where an immutable stored body lives.

        Example:
            A small verdict body may be INLINE; a large extraction artifact may be EXTERNAL.
    """

    INLINE = "INLINE"
    EXTERNAL = "EXTERNAL"


class FailureAction(enum.StrEnum):
    """What the RecoveryPolicy permits after an explicit handler failure.

        Example:
            A validation failure may RETRY under policy; END terminalizes the chapter Run.
    """

    RETRY = "RETRY"
    END = "END"


class OrphanAction(enum.StrEnum):
    """What the RecoveryPolicy permits after an execution is lost.

        Example:
            After an expired chapter Worker lease, RETRY arranges replacement only when policy allows it.
    """

    RETRY = "RETRY"
    END = "END"


class BackoffKind(enum.StrEnum):
    """How the delay before the next recovery claim grows.

        Example:
            With a one-second base, EXPONENTIAL doubles later chapter retry waits up to the configured maximum.
    """

    NONE = "NONE"
    FIXED = "FIXED"
    EXPONENTIAL = "EXPONENTIAL"


class RetryReason(enum.StrEnum):
    """Why a retry was arranged, referencing the source fact rather than copying it.

        Example:
            A lease-expiry arrangement records LEASE_EXPIRED and references the source Attempt event.
    """

    HANDLER_FAILURE = "HANDLER_FAILURE"
    STARTUP_FAILED = "STARTUP_FAILED"
    STARTUP_TIMEOUT = "STARTUP_TIMEOUT"
    WORKER_EXITED_WITHOUT_OUTCOME = "WORKER_EXITED_WITHOUT_OUTCOME"
    LEASE_EXPIRED = "LEASE_EXPIRED"
    CONTAINMENT_LOST = "CONTAINMENT_LOST"


class RetrySafety(enum.StrEnum):
    """Whether an execution that may have run can be re-executed automatically.

            Part of the trusted safety contract of core model section 17.3. It is an upper
            bound fixed on the Run at creation, never a claim about what happened.

        Example:
            Pure chapter parsing may be SAFE_REPLAY; an export requiring readback uses VERIFY_FIRST.
    """

    SAFE_REPLAY = "SAFE_REPLAY"
    VERIFY_FIRST = "VERIFY_FIRST"
    FORBID = "FORBID"


class EffectKind(enum.StrEnum):
    """What kind of outside effect an execution of this Adapter can have.

        Example:
            A summarizer with no external writes declares NONE; an export adapter with readback can declare QUERYABLE.
    """

    NONE = "NONE"
    QUERYABLE = "QUERYABLE"
    UNCONFIRMABLE = "UNCONFIRMABLE"


class CancellationCapability(enum.StrEnum):
    """How far a cancellation of this Adapter's work can be confirmed.

        Example:
            An export adapter with provider stop/query declares REMOTE_CONFIRMABLE; local process cleanup is LOCAL_FORCE.
    """

    LOCAL_FORCE = "LOCAL_FORCE"
    REMOTE_CONFIRMABLE = "REMOTE_CONFIRMABLE"
    BEST_EFFORT = "BEST_EFFORT"
    NONE = "NONE"


class ReconciliationCapability(enum.StrEnum):
    """Whether the Adapter can query an affected target by stable business identity.

        Example:
            An adapter able to query the destination chapter by stable identity declares SUPPORTED.
    """

    SUPPORTED = "SUPPORTED"
    NONE = "NONE"


class CheckpointCapability(enum.StrEnum):
    """How an execution of this Adapter can be resumed.

        Example:
            A MainAgent restoring the exact conversation snapshot uses EXACT_RESUME; a stateless parser uses NONE.
    """

    NONE = "NONE"
    EXACT_RESUME = "EXACT_RESUME"
    REPLAY_FROM_START = "REPLAY_FROM_START"


class ObservationEvidenceKind(enum.StrEnum):
    """Closed union of how a containment observation was obtained.

            Only ``CONTAINMENT_ENUMERATED`` and ``CONTAINMENT_NEVER_CREATED`` can carry an
            ``EMPTY`` observation: they are the two proofs that cover the whole
            containment and exclude a late join. A vanished root process or a successful
            kill call is diagnostic only.

        Example:
            Root exit alone is ROOT_PROCESS_EXITED and does not prove the whole chapter Worker Group EMPTY.
    """

    CONTAINMENT_ENUMERATED = "CONTAINMENT_ENUMERATED"
    CONTAINMENT_NEVER_CREATED = "CONTAINMENT_NEVER_CREATED"
    ROOT_PROCESS_EXITED = "ROOT_PROCESS_EXITED"
    KILL_RETURNED = "KILL_RETURNED"
    HOST_UNREACHABLE = "HOST_UNREACHABLE"
    BACKEND_ERROR = "BACKEND_ERROR"


EMPTY_PROVING_EVIDENCE = frozenset(
    {
        ObservationEvidenceKind.CONTAINMENT_ENUMERATED,
        ObservationEvidenceKind.CONTAINMENT_NEVER_CREATED,
    }
)


class EventType(enum.StrEnum):
    """Append-only audit record types, committed with the transition they describe.

        Example:
            The T1 claim commits ATTEMPT_CLAIMED; the later Worker-ready transaction appends ATTEMPT_STARTED.
    """

    RUN_CREATED = "run_created"
    RUN_SUSPENDED = "run_suspended"
    RUN_WAIT_SETTLED = "run_wait_settled"
    RUN_WAIT_CANCELLED = "run_wait_cancelled"
    RUN_RETRY_ARRANGED = "run_retry_arranged"
    RUN_RETRY_EXPIRED = "run_retry_expired"
    RUN_VERDICT_ACCEPTED = "run_verdict_accepted"
    RUN_TERMINAL = "run_terminal"
    RUN_CANCEL_REQUESTED = "run_cancel_requested"
    ATTEMPT_CLAIMED = "attempt_claimed"
    ATTEMPT_STARTED = "attempt_started"
    ATTEMPT_SEALED = "attempt_sealed"
    ATTEMPT_FINALIZED = "attempt_finalized"
    GROUP_ALLOCATION_INTENDED = "group_allocation_intended"
    GROUP_STOP_REQUESTED = "group_stop_requested"
    GROUP_REAPED = "group_reaped"
    CANCELLATION_BLOCKED = "cancellation_blocked"
    CANCELLATION_PROGRESSED = "cancellation_progressed"
    NOTIFICATIONS_CONSUMED = "notifications_consumed"
    RECONCILIATION_SUBMITTED = "reconciliation_submitted"
    RECONCILIATION_WAIVED = "reconciliation_waived"
    RECONCILIATION_CONFLICT_RECORDED = "reconciliation_conflict_recorded"


def check_values(enum_type: type[enum.StrEnum]) -> str:
    """Render an enum as a SQL ``IN`` list for a ``CHECK`` constraint.

    Args:
        enum_type: Closed persisted enumeration whose member values become SQL literals, such as ``RunStage`` for the run-stage check constraint.

    Returns:
        A parenthesised, comma-separated list of quoted SQL literals in
        declaration order, e.g. ``('READY','RUNNING')``.

    Example:
        ``check_values(RunStage)`` returns ``('READY','RUNNING','WAITING','CANCELLING','FINALIZING','TERMINAL')`` for the Run-stage CHECK constraint.
    """
    return "(" + ",".join(f"'{member.value}'" for member in enum_type) + ")"
