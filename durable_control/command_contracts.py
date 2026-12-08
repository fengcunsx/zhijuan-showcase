"""The per-command contract table the DB22 matrix is generated from.

The previous round wrote its tests from the implementation, so they encoded the
implementation's assumptions rather than the design's closed sets, and a whole
class of idempotency defects passed unnoticed. This table is the structural fix:
each command declares how to reach its precondition, how to invoke it, and — one
entry per idempotency-relevant field — how to perturb it. The acceptance tests
then walk the table mechanically instead of being hand-written per command.

Three classes, three protocols (ADR-0029):

* :data:`RECEIPT_CASES` — submission and single-shot commands. Identical content
  replays from the receipt; any field changed under the same identity conflicts.
* :data:`MONOTONIC_CASES` — commands decided against the current fact. A stronger
  or newer fact applies; an equal or weaker one is a no-op. No receipt exists.

Adding a command without adding it here is caught by
``test_db22_every_receipt_command_is_covered``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping

from durable_control.model.enums import (
    Acceptance,
    CancellationCapability,
    CancellationMode,
    CheckpointCapability,
    CompletionDelivery,
    DesiredStop,
    EffectKind,
    ExecutionReason,
    FailureAction,
    JoinMode,
    Observation,
    OutcomeKind,
    ReconciliationCapability,
    ReconciliationReason,
    ReconciliationResolutionKind,
    ReconciliationTargetKind,
    ResultKind,
    RetryReason,
    RetrySafety,
    RunKind,
    SealReason,
    StopReason,
    StorageKind,
    TerminalReason,
    Verdict,
    WaitCancelReason,
    WaitKind,
    WaitResolutionKind,
    WaitSubmissionSource,
)
from durable_control.model.evidence import ResolutionEvidence
from durable_control.model.safety import SafetyContract
from durable_control.contract_matrix import mutable_paths
from durable_control.persistence import commands
from durable_control.persistence.commands.base import CommandDisposition
from durable_control.persistence.internals import ResultBody
from durable_control.persistence.canonical import SubmissionContract
from durable_control.persistence.wait_mechanics import WaitSpec, WaitSubmission
from durable_control.ports import FaultPoints
from durable_control.testing import (
    RunPlan,
    Scenario,
    empty_evidence,
    external_body,
    inline_body,
    live_evidence,
)

#: A command invocation as a mapping of keyword arguments, so a mutator can
#: perturb one field without knowing the command's signature.
Kwargs = dict[str, Any]


@dataclass(frozen=True, slots=True)
class Variant:
    """One additional legal baseline for a command whose request contract has conditional fields.

    The primary builder covers the common request; each Variant selects another real construction path so the walker visits optional and union branches instead of inventing impossible shapes.

    Attributes:
        name: Stable label used in contract diagnostics, such as ``"fully-populated"``.
        build: Callable that creates the additional command kwargs for a fresh Scenario.

    Example:
        ``_create_run_case().variants[0]`` is named ``"fully-populated"`` and builds a create request with optional Run fields set.
    """

    name: str
    build: Callable[[Scenario], Kwargs]


@dataclass(frozen=True, slots=True)
class ReceiptCase:
    """Describe one receipt-backed command and the real request variants used to exercise its content contract.

    The matrix builds a fresh Scenario, invokes the command, extracts the submitted content, then applies a changed submission while retaining the same identity. Variants make the contract walker cover each legal branch.

    Attributes:
        name: Production command id, for example ``"create_run"``.
        build: Creates the primary invocation mapping for a Scenario.
        invoke: Calls the production command with the mapping and fault injector.
        submission: Extracts the request or payload whose digest/idempotency contract is checked.
        apply: Places changed content back into the invocation mapping.
        variants: Additional legal baseline constructors, such as the unsafe and confirmable-stop Run plans for create_run.
        advance: Optional state advance used to check late replay.
        records_losing_submission: True when an authorized differing submission is durably recorded as a conflict rather than simply refused.

    Example:
        ``_create_run_case()`` returns the ``"create_run"`` case; its primary request is ``RunPlan(run_id="run-1")``, while its variants cover populated, unsafe-effect and remote-confirmable contracts.
    """

    name: str
    build: Callable[[Scenario], Kwargs]
    invoke: Callable[[Scenario, Kwargs, FaultPoints], Any]
    submission: Callable[[Kwargs], Any]
    """Extracts the request or payload the production contract is declared over."""
    apply: Callable[[Kwargs, Any], Kwargs]
    """Puts a perturbed submission back into the invocation arguments."""
    variants: tuple[Variant, ...] = ()
    advance: Callable[[Scenario], None] | None = None
    """Pushes the Run past this command's state, for the late-replay test."""
    records_losing_submission: bool = False
    """A differing submission under the same identity is not a bare conflict.

    Set for ``submit_reconciliation`` (Q23 design §5.3, R20): a differing
    submission that passes its authority check writes a committable conflict
    record and leaves the obligation as it was; one that fails it is refused
    and writes nothing.
    """

    def contract(self) -> SubmissionContract:
        """Return the production submission contract registered for this case's command.

    Returns:
        The ``SubmissionContract`` used by the command to classify identity and content leaves.

    Example:
        ``_create_run_case().contract()`` returns the same ``create_run`` declaration that the digest and mutation matrix use, so tests do not duplicate its field list.
    """
        return commands.SUBMISSION_CONTRACTS[self.name]

    def baselines(self) -> tuple[Variant, ...]:
        """Return the primary constructor followed by every alternate legal constructor.

    Returns:
        Tuple whose first ``Variant`` is named ``"primary"`` and whose remaining entries are this case's declared variants, in order.

    Example:
        ``[item.name for item in _create_run_case().baselines()]`` yields ``["primary", "fully-populated", "unsafe-contract", "confirmable-remote-stop"]``.
    """
        return (Variant(name="primary", build=self.build), *self.variants)


@dataclass(frozen=True, slots=True)
class Step:
    """Specify one later request and the required disposition in a monotonic command sequence.

    Attributes:
        name: Diagnostic label for the step, such as ``"longer-lease"``.
        change: Function that changes the prior invocation kwargs to form this request.
        expected: Disposition the command must return after the prior accepted request.

    Example:
        The ``heartbeat_attempt`` case expects APPLIED when expiry advances by ``1_000`` microseconds, then NO_CHANGE when a later request supplies expiry ``1``.
    """

    name: str
    change: Callable[[Kwargs], Kwargs]
    expected: CommandDisposition


@dataclass(frozen=True, slots=True)
class MonotonicCase:
    """Describe a command whose accepted requests form a command-specific partial order.

    Lease extension, stop tightening, Reaper lease renewal and observation ordering have different monotonic directions, so each case declares its own sequence rather than relying on a generic weaker-request rule.

    Attributes:
        name: Production command id used in pytest ids.
        build: Creates the first invocation mapping from a fresh Scenario.
        invoke: Calls the production command for each mapping.
        steps: Ordered requests after the baseline, each paired with its expected disposition.

    Example:
        ``MONOTONIC_CASES`` includes heartbeat attempts whose later request extends the same ``attempt-1`` lease; each step preserves the case's Run and Attempt identity.
    """

    name: str
    build: Callable[[Scenario], Kwargs]
    invoke: Callable[[Scenario, Kwargs, FaultPoints], Any]
    steps: tuple[Step, ...]
    """Applied in order after the first request, which must always apply."""


def _kw(kwargs: Kwargs, **changes: Any) -> Kwargs:
    """Copy one command invocation mapping and replace selected keyword entries.

    Args:
        kwargs: Keyword-argument mapping returned by a contract case builder. The create-run case includes a ``request`` for ``run-chapter-12`` plus the command clock instant and fault port.
        **changes: Values that replace matching keys or add new keyword entries.

    Returns:
        A new dict with the original entries preserved except for keys named in ``changes``; the input mapping itself is untouched.

    Example:
        For the create_run baseline, ``_kw(kwargs, request=replace(kwargs["request"], idempotency_key="export:ch.00012:v2"))`` creates a request variant while preserving the other invocation arguments.
    """
    return {**kwargs, **changes}


# --------------------------------------------------------------------------- #
# Shared setup steps
# --------------------------------------------------------------------------- #

#: A contract with an outside effect that forbids replay. The default scenario
#: contract is pure computation, whose ``retry_safety`` has no legal alternative
#: (pure work cannot forbid replay), so a baseline carrying this one is what lets
#: every contract leaf be mutated.
UNSAFE_CONTRACT = SafetyContract(
    retry_safety=RetrySafety.FORBID,
    effect_kind=EffectKind.UNCONFIRMABLE,
    cancellation=CancellationCapability.BEST_EFFORT,
    reconciliation=ReconciliationCapability.SUPPORTED,
    checkpoint=CheckpointCapability.EXACT_RESUME,
)

REMOTE_DOUBLE_CONTRACT = SafetyContract(
    retry_safety=RetrySafety.SAFE_REPLAY,
    effect_kind=EffectKind.QUERYABLE,
    cancellation=CancellationCapability.REMOTE_CONFIRMABLE,
    reconciliation=ReconciliationCapability.SUPPORTED,
    checkpoint=CheckpointCapability.NONE,
)


def _double_obligations() -> tuple[commands.ReconciliationSpec, commands.ReconciliationSpec]:
    """Build the paired effect and remote-stop reconciliation records for lost Attempt ``attempt-1``.

    Returns:
        Two ``ReconciliationSpec`` values in order: the ordinary unsafe-effect doubt ``attempt-1:lost-effect`` and the remote-stop doubt ``attempt-1:remote-stop``. Both name Run ``run-1`` and source reason reference ``attempt-1``; their reason codes differ.

    Example:
        ``effect, remote = _double_obligations()`` lets the DB22 seal and reap cases assert that one lost Attempt atomically opens both the unknown effect and unconfirmed remote-stop obligations.
    """
    return (
        commands.ReconciliationSpec(
            reconciliation_id="attempt-1:lost-effect",
            effect_intent_id="run-1:attempt-1",
            target_kind=ReconciliationTargetKind.SERVICE_EFFECT,
            target_identity_json='{"run_id":"run-1"}',
            reason=ReconciliationReason.UNSAFE_EFFECT_UNKNOWN,
            reason_ref="attempt-1",
            evidence_json='{"lost":true}',
        ),
        commands.ReconciliationSpec(
            reconciliation_id="attempt-1:remote-stop",
            effect_intent_id="run-1:attempt-1:remote-stop",
            target_kind=ReconciliationTargetKind.SERVICE_EFFECT,
            target_identity_json='{"run_id":"run-1"}',
            reason=ReconciliationReason.REMOTE_UNCONFIRMED,
            reason_ref="attempt-1",
            evidence_json='{"lost":true}',
        ),
    )


def _prepare_double_loss(scenario: Scenario) -> None:
    """Create the running ``run-1`` Service execution that the DB22 two-obligation request will seal or reap.

    Args:
        scenario: Fresh Scenario whose Run, Attempt and Execution Group are created by this setup.

    Returns:
        ``None`` after ``run-1`` is READY with live ``attempt-1`` in ``group-1`` under the remote-confirmable ``REMOTE_DOUBLE_CONTRACT``.

    Example:
        After ``_prepare_double_loss(scenario)``, ``scenario.fence("run-1")`` identifies the execution whose loss is represented by both ``attempt-1:lost-effect`` and ``attempt-1:remote-stop``.
    """
    scenario.create_run(RunPlan(run_id="run-1", contract=REMOTE_DOUBLE_CONTRACT))
    scenario.claim("run-1", attempt_id="attempt-1", group_id="group-1")
    scenario.ready("run-1")


def _seal_with_double_obligation(scenario: Scenario) -> Kwargs:
    """Build a system seal request that enters cancellation and records both uncertainties from a lost Attempt.

    Args:
        scenario: Fresh Scenario; the helper creates and readies ``run-1`` before building the request.

    Returns:
        Invocation mapping with one ``SealAttemptRequest`` under ``"request"``. It uses system authority for ``run-1/attempt-1``, CANCELLED/FORCED_CANCEL, ``EnterCancelling``, and the two reconciliation specs.

    Example:
        Passing ``_seal_with_double_obligation(scenario)["request"]`` to the seal command yields one primary effect obligation and one additional remote-stop obligation in the same seal operation.
    """
    _prepare_double_loss(scenario)
    effect, remote = _double_obligations()
    return {"request": commands.SealAttemptRequest(
        authority=commands.SystemAuthority("run-1", "attempt-1", 1),
        outcome_kind=OutcomeKind.CANCELLED,
        seal_reason=SealReason.FORCED_CANCEL,
        follow_up=commands.EnterCancelling(),
        reconciliation=effect,
        additional_reconciliations=(remote,),
    )}


def _reap_with_double_obligation(scenario: Scenario) -> Kwargs:
    """Build a Reap request whose system seal records the paired effect and remote-stop doubts.

    Args:
        scenario: Fresh Scenario; setup creates ``run-1``/``attempt-1`` and obtains the reaper lease for ``group-1``.

    Returns:
        Invocation mapping with a ``ReapRequest`` under ``"request"``. Its empty evidence identifies ``containment-group-1`` and its system seal is CANCELLED/FORCED_CANCEL with both reconciliation specs.

    Example:
        The DB22 reap case submits ``_reap_with_double_obligation(scenario)["request"]`` and verifies that reaping the empty group opens both doubts while entering cancellation.
    """
    _prepare_double_loss(scenario)
    lease = scenario.take_reaper("group-1")
    effect, remote = _double_obligations()
    return {"request": commands.ReapRequest(
        execution_group_id="group-1",
        reaper_owner=lease.reaper_owner,
        reaper_epoch=lease.reaper_epoch,
        empty_evidence=empty_evidence("containment-group-1"),
        system_seal=commands.SystemSeal(
            facts=commands.SealFacts(
                outcome_kind=OutcomeKind.CANCELLED,
                seal_reason=SealReason.FORCED_CANCEL,
                reconciliation_id=effect.reconciliation_id,
            ),
            follow_up=commands.EnterCancelling(),
            reconciliation=effect,
            additional_reconciliations=(remote,),
        ),
    )}



def _claimed(scenario: Scenario) -> None:
    """Create ``run-1`` and claim it into ``attempt-1``/``group-1`` without marking the Worker ready.

    Args:
        scenario: Fresh Scenario receiving the Run and claim commands.

    Returns:
        ``None`` after the Run has a current Attempt and Execution Group but is not yet READY.

    Example:
        ``_claimed(scenario)`` leaves a CLAIMED ``run-1`` for tests that exercise readiness validation.
    """
    scenario.create_run(RunPlan(run_id="run-1"))
    scenario.claim("run-1", attempt_id="attempt-1", group_id="group-1")


def _running(scenario: Scenario) -> None:
    """Create, claim and mark the standard ``run-1`` execution READY.

    Args:
        scenario: Fresh Scenario used for the Run, Attempt and Group.

    Returns:
        ``None`` after ``run-1`` is ready with ``attempt-1`` in ``group-1`` and can accept Worker commands.

    Example:
        ``_running(scenario)`` establishes the precondition used by the seal, suspend and cancellation contract requests.
    """
    _claimed(scenario)
    scenario.ready("run-1")


def _sealed(scenario: Scenario) -> None:
    """Drive the standard execution through a successful seal while leaving its Group unreaped.

    Args:
        scenario: Fresh Scenario used to create and ready ``run-1``.

    Returns:
        ``None`` after ``run-1`` has a successful seal but its execution Group still awaits physical cleanup.

    Example:
        ``_sealed(scenario)`` is the setup for tests that need a sealed Run before the reaper completes it.
    """
    _running(scenario)
    scenario.seal_success("run-1")


def _suspended(scenario: Scenario) -> None:
    """Suspend the standard ``run-1`` execution on one unresolved HUMAN approval.

    Args:
        scenario: Fresh Scenario used to create and ready ``run-1``.

    Returns:
        ``None`` after the command stores an ALL round containing HUMAN Wait ``wait-1`` for participant ``approval``.

    Example:
        ``_suspended(scenario)`` leaves ``wait-1`` pending so a settle_wait contract case can submit an answer against it.
    """
    _running(scenario)
    commands.open_suspend_with_waits(
        scenario.database,
        commands.SuspendRequest(
            authority=commands.WorkerAuthority(scenario.fence("run-1")),
            join_mode=JoinMode.ALL,
            acceptance=Acceptance.ANY_RESULT,
            waits=(
                WaitSpec(
                    wait_id="wait-1",
                    participant_key="approval",
                    kind=WaitKind.HUMAN,
                    condition_json='{"ask": "approve?"}',
                ),
            ),
        ),
        now_us=scenario.clock.advance(1_000),
    )


def _arranged_retry(scenario: Scenario, *, deadline: int = 4_000_000) -> None:
    """Fail and reap ``run-1`` while leaving its retry arrangement at the supplied recovery deadline.

    Args:
        scenario: Fresh Scenario used for the first Run execution.
        deadline: Recovery deadline in the scenario's injected clock domain; default is ``4_000_000`` microseconds.

    Returns:
        ``None`` after ``attempt-1`` is sealed with HANDLER_FAILURE, its Group is reaped, and the clock is set to ``deadline``.

    Example:
        ``_arranged_retry(scenario, deadline=4_000_000)`` leaves a retry arrangement whose eligibility boundary is the current clock instant.
    """
    scenario.create_run(
        RunPlan(run_id="run-1", max_retries=2, recovery_deadline_at_us=deadline)
    )
    scenario.claim("run-1", attempt_id="attempt-1", group_id="group-1")
    scenario.ready("run-1")
    scenario.seal(
        "run-1",
        outcome_kind=OutcomeKind.FAILURE,
        seal_reason=SealReason.HANDLER_RETURNED,
        follow_up=commands.ArrangeRetry(
            not_before_at_us=scenario.clock.now_us(),
            reason=RetryReason.HANDLER_FAILURE,
            reason_ref="attempt-1",
        ),
    )
    scenario.reap("group-1")
    scenario.clock.set(deadline)


def _with_open_effect(scenario: Scenario) -> None:
    """Fail ``run-1`` after a possible invoice charge and retain the unresolved effect as an OPEN reconciliation.

    Args:
        scenario: Fresh Scenario used to create and ready ``run-1``.

    Returns:
        ``None`` after ``attempt-1`` is sealed as FAILURE with terminal reason UNSAFE_EFFECT_UNRESOLVED and obligation ``recon-1`` for ``charge-42`` / invoice 42 is OPEN.

    Example:
        ``_with_open_effect(scenario)`` sets up a query or submit-reconciliation case where the invoice outcome is unknown; it does not assert that the charge failed.
    """
    _running(scenario)
    scenario.seal(
        "run-1",
        outcome_kind=OutcomeKind.FAILURE,
        seal_reason=SealReason.WORKER_EXITED_WITHOUT_OUTCOME,
        follow_up=commands.AcceptVerdict(
            Verdict.FAILURE, TerminalReason.UNSAFE_EFFECT_UNRESOLVED
        ),
        reconciliation=commands.ReconciliationSpec(
            reconciliation_id="recon-1",
            effect_intent_id="charge-42",
            target_kind=ReconciliationTargetKind.TOOL_EFFECT,
            target_identity_json='{"invoice": "42"}',
            reason=ReconciliationReason.WORKER_EXITED_WITHOUT_OUTCOME,
            reason_ref="attempt-1",
            evidence_json='{"observed": "nothing"}',
        ),
    )


def _cancelled_scope(scenario: Scenario) -> None:
    """Request FORCE cancellation for a newly created Run with no claimed Attempt or physical resource to clean up.

    Args:
        scenario: Fresh Scenario receiving ``run-1`` and the cancellation request.

    Returns:
        ``None`` after request ``req-1`` with cancellation id ``cancel-1`` is accepted for ``run-1``; there is no Attempt or Group cleanup to await.

    Example:
        ``_cancelled_scope(scenario)`` creates the no-resource cancellation operation used by the ``progress_cancellation`` receipt case.
    """
    scenario.create_run(RunPlan(run_id="run-1"))
    commands.open_request_cancel(
        scenario.database,
        commands.CancelRequest(
            request_id="req-1",
            requested_by="operator",
            target_run_id="run-1",
            requested_mode=CancellationMode.FORCE,
            cause_json='{"why": "test"}',
            cancellation_id="cancel-1",
        ),
        now_us=scenario.clock.advance(1_000),
    )


def _recipient_with_pending(scenario: Scenario) -> None:
    """Create a running notification recipient and publish one pending background completion into its context.

    Args:
        scenario: Fresh Scenario used to create recipient ``run-1`` and notifying source Run ``source``.

    Returns:
        ``None`` after ``run-1`` is READY and successful completion of ``source`` creates its pending notification for that recipient.

    Example:
        ``_recipient_with_pending(scenario)`` establishes the unread notification consumed by the ``consume_notifications`` receipt case.
    """
    scenario.create_run(RunPlan(run_id="run-1"))
    scenario.create_run(
        RunPlan(
            run_id="source",
            completion_delivery=CompletionDelivery.NOTIFY,
            completion_recipient_run_id="run-1",
        )
    )
    scenario.claim("run-1", attempt_id="attempt-1", group_id="group-1")
    scenario.ready("run-1")
    scenario.run_to_success("source", attempt_id="attempt-s", group_id="group-s")


def _finish_run(scenario: Scenario) -> None:
    """Seal and reap ``run-1`` when it still has an execution, bringing its current Group to physical completion.

    Args:
        scenario: Scenario that already contains ``run-1``; its current Attempt may be unsealed or already sealed.

    Returns:
        ``None`` after an unsealed Attempt is successfully sealed and the Attempt's Group is reaped; when no current Attempt exists, the helper leaves the Run as-is.

    Example:
        After a cancellation test has arranged terminalization, ``_finish_run(scenario)`` completes the remaining execution cleanup for ``run-1``.
    """
    run = scenario.run("run-1")
    if run.current_attempt_id is not None:
        attempt = scenario.attempt(run.current_attempt_id)
        if attempt.seal is None:
            scenario.seal_success("run-1")
        scenario.reap(scenario.group_of(attempt.attempt_id).execution_group_id)


class _RecordingAppender:
    """Provide the context-appender port used by notification tests without writing to a database.

    The fake returns a deterministic commit reference from the recipient and next expected version, allowing tests to verify notification receipts without performing a context-store transaction.

    Example:
        ``_RecordingAppender().append_background_completions(conn, session_id="session-1", recipient_run_id="run-1", attempt_id="attempt-1", expected_context_version=0, events=())`` returns ``"context:run-1:1"``.
    """

    def append_background_completions(
        self,
        connection: Any,
        *,
        session_id: str,
        recipient_run_id: str,
        attempt_id: str,
        expected_context_version: int,
        events: Any,
    ) -> str:
        """Return the deterministic context commit reference the fake appender would produce for the recipient's next version.

    Args:
        connection: Caller-owned open transaction; required to model the port call but not queried by this fake.
        session_id: Session whose recipient context is being extended.
        recipient_run_id: Run receiving the completion events; used in the returned reference.
        attempt_id: Attempt at the current execution position; accepted to match the appender port.
        expected_context_version: Version the caller observed; the result refers to the next version.
        events: Canonical completion event bodies; accepted but not persisted by this fake.

    Returns:
        String ``"context:<recipient_run_id>:<expected_context_version + 1>"``.

    Example:
        For recipient ``run-1`` at expected version 0, appending one completion batch returns ``"context:run-1:1"``.
    """
        assert connection is not None
        return f"context:{recipient_run_id}:{expected_context_version + 1}"

    def current_context_version(self, connection: Any, *, session_id: str) -> int:
        """Report the baseline context version used by tests that supply versions explicitly.

    Args:
        connection: Unused connection argument required by the context-appender port.
        session_id: Unused session identity required by the context-appender port.

    Returns:
        Integer ``0`` for every session; this fake does not persist or advance context state.

    Example:
        ``_RecordingAppender().current_context_version(conn, session_id="session-1")`` returns ``0`` before the test submits its first completion batch.
    """
        del connection, session_id
        return 0


# --------------------------------------------------------------------------- #
# Receipt-backed cases: one per submission and single-shot command
# --------------------------------------------------------------------------- #



# --------------------------------------------------------------------------- #
# Further legal baselines
#
# One baseline instantiates one member of each union and one state of each
# optional, so on its own it hides every branch it does not take. These reach
# the rest; an assertion checks that together they reach all of them.
# --------------------------------------------------------------------------- #


def _create_run_fully_populated(scenario: Scenario) -> Kwargs:
    """Build a ``create_run`` request for child ``run-1`` with every optional request field populated.

    Args:
        scenario: Fresh Scenario in which the helper creates parent Run ``parent`` and builds the child request.

    Returns:
        ``{"request": CreateRunRequest}`` for ``run-1`` owned and created by ``parent``, with idempotency key ``key-1``, turn/task ids, NOTIFY delivery to ``parent``, and explicit retry timing policy.

    Example:
        The create_run case uses this baseline to verify that changing ``task_id`` or another optional field changes submitted content while retaining the same request identity.
    """
    scenario.create_run(RunPlan(run_id="parent"))
    base = scenario.create_request(RunPlan(run_id="run-1", owner_run_id="parent"))
    return {
        "request": replace(
            base,
            idempotency_key="key-1",
            created_by_run_id="parent",
            turn_id="turn-1",
            task_id="task-1",
            completion_delivery=CompletionDelivery.NOTIFY,
            completion_recipient_run_id="parent",
            policy=replace(
                base.policy,
                backoff_base_us=1_000,
                backoff_max_us=60_000,
                recovery_deadline_at_us=9_000_000,
            ),
        )
    }


def _create_run_with_an_unsafe_contract(scenario: Scenario) -> Kwargs:
    """Build a create request for ``run-1`` whose outside effect cannot safely be replayed.

    Args:
        scenario: Scenario used to resolve the request's default Adapter binding.

    Returns:
        ``{"request": CreateRunRequest}`` with ``UNSAFE_CONTRACT`` and ``FailureAction.END``; the policy does not offer retry for a non-replayable effect.

    Example:
        The create_run contract case includes this baseline so the contract walker can mutate the unsafe Adapter fields without constructing an illegal retry policy.
    """
    return {
        "request": scenario.create_request(
            RunPlan(
                run_id="run-1",
                contract=UNSAFE_CONTRACT,
                failure_action=FailureAction.END,
            )
        )
    }


#: A service-like Adapter whose remote side confirms a stop (Q24). Schema 7
#: requires its Runs to carry a remote-stop window, so these baselines are the
#: ones that instantiate ``policy.remote_stop_window_us``.
CONFIRMABLE_CONTRACT = SafetyContract(
    retry_safety=RetrySafety.SAFE_REPLAY,
    effect_kind=EffectKind.QUERYABLE,
    cancellation=CancellationCapability.REMOTE_CONFIRMABLE,
    reconciliation=ReconciliationCapability.SUPPORTED,
    checkpoint=CheckpointCapability.NONE,
)


def _create_run_with_a_confirmable_remote_stop(scenario: Scenario) -> Kwargs:
    """Build a Service Run request whose Adapter requires a remote-stop confirmation window.

    Args:
        scenario: Scenario used to construct the Service's persisted Adapter binding and policy defaults.

    Returns:
        Invocation mapping whose ``request`` is for ``run-1`` with ``CONFIRMABLE_CONTRACT``; its resolved policy carries the schema-required remote-stop window.

    Example:
        The create_run contract case uses this baseline to cover the ``policy.remote_stop_window_us`` field for a REMOTE_CONFIRMABLE Service.
    """
    return {
        "request": scenario.create_request(
            RunPlan(run_id="run-1", kind=RunKind.SERVICE, contract=CONFIRMABLE_CONTRACT)
        )
    }


def _suspend_with_a_confirmable_child(scenario: Scenario) -> Kwargs:
    """Build a suspension that atomically creates and waits for a remote-confirmable child Service.

    Args:
        scenario: Fresh Scenario with parent ``run-1`` READY and its live ``attempt-1`` fence.

    Returns:
        Invocation mapping with ``SuspendRequest`` under ``request``: an ALL round waits on CHILD_RUN ``child-1`` and includes the child's Service request with ``CONFIRMABLE_CONTRACT``.

    Example:
        The suspend contract case uses this baseline to mutate the child's remote-stop policy while checking that parent suspension, Wait and child creation share one command.
    """
    _running(scenario)
    child = scenario.create_request(
        RunPlan(
            run_id="child-1",
            kind=RunKind.SERVICE,
            owner_run_id="run-1",
            contract=CONFIRMABLE_CONTRACT,
        )
    )
    return {
        "request": commands.SuspendRequest(
            authority=commands.WorkerAuthority(scenario.fence("run-1")),
            join_mode=JoinMode.ALL,
            acceptance=Acceptance.ANY_RESULT,
            waits=(
                WaitSpec(
                    wait_id="wait-1",
                    participant_key="child",
                    kind=WaitKind.CHILD_RUN,
                    condition_json="{}",
                    target_run_id="child-1",
                ),
            ),
            children=(child,),
        )
    }


def _claim_run_in_a_slot(scenario: Scenario) -> Kwargs:
    """Build a claim request assigning the first Attempt to a concrete execution slot generation.

    Args:
        scenario: Fresh Scenario in which ``run-1`` is created.

    Returns:
        Invocation mapping containing the claim request for ``attempt-1`` in ``group-1``, with slot ``slot-1`` at generation 3.

    Example:
        The claim_run receipt matrix uses this request to verify slot identity is part of the content digest; a changed generation under the same claim identity conflicts.
    """
    scenario.create_run(RunPlan(run_id="run-1"))
    request = scenario.claim_request(
        "run-1", attempt_id="attempt-1", group_id="group-1"
    )
    return {"request": replace(request, slot_id="slot-1", slot_generation=3)}


def _seal_with_everything(scenario: Scenario) -> Kwargs:
    """Build a system seal request that publishes failure bodies, arranges retry and opens an effect obligation.

    Args:
        scenario: Fresh Scenario with ``run-1`` and live ``attempt-1`` in ``group-1``.

    Returns:
        Invocation mapping with a FAILURE/LEASE_EXPIRED ``SealAttemptRequest`` under ``request``. It carries an external result body, inline checkpoint, error JSON, a retry arrangement for ``attempt-1``, and reconciliation ``rec-1`` for ``charge-1``.

    Example:
        The seal_attempt case uses this baseline to exercise system authority and every optional seal content field in one atomic request.
    """
    _running(scenario)
    return {
        "request": commands.SealAttemptRequest(
            authority=commands.SystemAuthority(
                run_id="run-1", attempt_id="attempt-1", run_execution_epoch=1
            ),
            outcome_kind=OutcomeKind.FAILURE,
            seal_reason=SealReason.LEASE_EXPIRED,
            follow_up=commands.ArrangeRetry(
                not_before_at_us=scenario.clock.now_us() + 5_000,
                reason=RetryReason.LEASE_EXPIRED,
                reason_ref="attempt-1",
            ),
            result_body=external_body("seal-result"),
            checkpoint_body=inline_body("seal-checkpoint"),
            error_json='{"why": "lease"}',
            reconciliation=commands.ReconciliationSpec(
                reconciliation_id="rec-1",
                effect_intent_id="charge-1",
                target_kind=ReconciliationTargetKind.TOOL_EFFECT,
                target_identity_json='{"id": "charge-1"}',
                reason=ReconciliationReason.WORKER_EXITED_WITHOUT_OUTCOME,
                reason_ref="attempt-1",
                evidence_json='{"seen": false}',
            ),
        )
    }


def _suspend_with_children(scenario: Scenario) -> Kwargs:
    """Build one parent suspension request that creates child ``child-1`` and its ALL-round Wait.

    Args:
        scenario: Fresh Scenario with ``run-1`` READY and live ``attempt-1``.

    Returns:
        Invocation mapping with a ``SuspendRequest`` under ``request``. The request creates owned ``child-1`` with input ``{"v": 1}``, waits for its result by ``wait-1``, and publishes an external checkpoint.

    Example:
        The suspend_with_waits case uses this baseline to verify the Wait, child Run and checkpoint are persisted together rather than in separate writes.
    """
    _running(scenario)
    child = scenario.create_request(
        RunPlan(run_id="child-1", input_json='{"v": 1}', owner_run_id="run-1")
    )
    return {
        "request": commands.SuspendRequest(
            authority=commands.SystemAuthority(
                run_id="run-1", attempt_id="attempt-1", run_execution_epoch=1
            ),
            join_mode=JoinMode.ALL,
            acceptance=Acceptance.ANY_RESULT,
            waits=(
                WaitSpec(
                    wait_id="wait-1",
                    participant_key="child",
                    kind=WaitKind.CHILD_RUN,
                    condition_json="{}",
                    target_run_id="child-1",
                    deadline_at_us=scenario.clock.now_us() + 60_000_000,
                ),
            ),
            children=(child,),
            checkpoint_body=external_body("suspend-checkpoint"),
        )
    }


def _reap_with_a_system_seal(scenario: Scenario) -> Kwargs:
    """Build a Reap request whose system-authored seal records a lost lease and schedules retry.

    Args:
        scenario: Fresh Scenario with ready ``run-1``/``attempt-1`` and an empty ``group-1``.

    Returns:
        Invocation mapping containing the active Reaper owner/epoch, empty evidence for ``containment-group-1``, and a FAILURE/LEASE_EXPIRED system seal that arranges retry at 9,000,000 microseconds.

    Example:
        The reap_and_finalize receipt case uses this request to verify that one reaper transaction records the seal and physical-empty evidence under the current reaper fence.
    """
    _running(scenario)
    lease = scenario.take_reaper("group-1")
    return {
        "request": commands.ReapRequest(
            execution_group_id="group-1",
            reaper_owner=lease.reaper_owner,
            reaper_epoch=lease.reaper_epoch,
            empty_evidence=empty_evidence("containment-group-1"),
            system_seal=commands.SystemSeal(
                facts=commands.SealFacts(
                    outcome_kind=OutcomeKind.FAILURE,
                    seal_reason=SealReason.LEASE_EXPIRED,
                    error_json='{"e": 1}',
                ),
                follow_up=commands.ArrangeRetry(
                    not_before_at_us=9_000_000,
                    reason=RetryReason.LEASE_EXPIRED,
                    reason_ref="attempt-1",
                ),
            ),
        )
    }


def _terminalize_a_cancelled_run(scenario: Scenario) -> Kwargs:
    """Build a terminalization request for a FORCE-cancelled Run with a caller-supplied result body.

    Args:
        scenario: Fresh Scenario; setup requests cancellation of READY ``run-1`` before constructing terminalization.

    Returns:
        Invocation mapping with ``TerminalizeRequest`` for ``run-1``, reason CANCELLED_BY_REQUEST and inline result body ``cancel-result``.

    Example:
        The terminalize_run receipt case uses this baseline to verify the result reference and terminal reason are part of the accepted content.
    """
    _cancelled_scope(scenario)
    return {
        "request": commands.TerminalizeRequest(
            run_id="run-1",
            cancelled_terminal_reason=TerminalReason.CANCELLED_BY_REQUEST,
            cancelled_result_body=inline_body("cancel-result"),
        )
    }


def _settle_with_an_external_body(scenario: Scenario) -> Kwargs:
    """Build a Wait settlement request whose decision result is stored as an external body reference.

    Args:
        scenario: Fresh Scenario used to create and suspend ``run-1`` on ``wait-1``.

    Returns:
        Invocation mapping with a settlement request for the HUMAN Wait and an external decision body; the body is published through the configured body store rather than inline SQL JSON.

    Example:
        The settle_wait receipt case mutates this body reference while retaining the same Wait submission identity to check exact replay/conflict behavior.
    """
    _suspended(scenario)
    return {
        "submission": WaitSubmission(
            wait_id="wait-1",
            resolution_kind=WaitResolutionKind.HUMAN_APPROVED,
            resolution_json='{"by": "alice"}',
            submission_source=WaitSubmissionSource.HUMAN,
            accepted_submission_id="sub-1",
            result_body=external_body("decision"),
        )
    }


def _expire_citing_a_result(scenario: Scenario) -> Kwargs:
    """Build a retry-expiration request that cites the previously published failure result.

    Args:
        scenario: Fresh Scenario with a failed, reaped ``run-1`` retry arrangement and its result reference.

    Returns:
        Invocation mapping for expiring the retry arrangement at the configured boundary while carrying that exact result reference as evidence.

    Example:
        The expire_retry_arrangement case uses this baseline to prove the result citation is included in the receipt content and cannot be replaced on replay.
    """
    deadline = 4_000_000
    scenario.create_run(
        RunPlan(run_id="run-1", max_retries=2, recovery_deadline_at_us=deadline)
    )
    scenario.claim("run-1", attempt_id="attempt-1", group_id="group-1")
    scenario.ready("run-1")
    scenario.seal(
        "run-1",
        outcome_kind=OutcomeKind.FAILURE,
        seal_reason=SealReason.HANDLER_RETURNED,
        result_body=inline_body("expire-result"),
        follow_up=commands.ArrangeRetry(
            not_before_at_us=scenario.clock.now_us(),
            reason=RetryReason.HANDLER_FAILURE,
            reason_ref="attempt-1",
        ),
    )
    scenario.reap("group-1")
    scenario.clock.set(deadline)
    return {
        "run_id": "run-1",
        "source_attempt_id": "attempt-1",
        "result_ref": "expire-result",
    }



def _seal_accepting_its_own_result(scenario: Scenario) -> Kwargs:
    """Build a successful seal whose accepted verdict cites the result body published by that same seal.

    Args:
        scenario: Fresh Scenario with run-1 and live attempt-1.

    Returns:
        Mapping with a Worker-authorized successful SealAttemptRequest, inline result body seal-result, verdict reference seal-result and external checkpoint seal-checkpoint.

    Example:
        The seal_attempt case uses this baseline to verify the result foreign key may refer to the body in the same seal transaction.
    """
    _running(scenario)
    return {
        "request": commands.SealAttemptRequest(
            authority=commands.WorkerAuthority(scenario.fence("run-1")),
            outcome_kind=OutcomeKind.SUCCESS,
            seal_reason=SealReason.HANDLER_RETURNED,
            follow_up=commands.AcceptVerdict(
                Verdict.SUCCESS,
                TerminalReason.HANDLER_SUCCESS,
                result_ref="seal-result",
            ),
            result_body=inline_body("seal-result"),
            checkpoint_body=external_body("seal-checkpoint"),
        )
    }


def _suspend_with_a_populated_child(scenario: Scenario) -> Kwargs:
    """Build a suspension that creates a child Run with every optional creation field populated.

    Args:
        scenario: Fresh Scenario with ready parent run-1 and its live attempt-1.

    Returns:
        Mapping with SuspendRequest for an ALL round waiting on child-1, whose child request includes owner/creator run-1, input, idempotency key, turn/task ids, NOTIFY delivery back to run-1, explicit retry policy and inline checkpoint.

    Example:
        The suspend_with_waits contract case uses this child baseline to exercise optional child request fields in the same transaction as the parent Wait.
    """
    _running(scenario)
    base = scenario.create_request(
        RunPlan(
            run_id="child-1",
            input_json='{"v": 1}',
            owner_run_id="run-1",
            contract=UNSAFE_CONTRACT,
            failure_action=FailureAction.END,
        )
    )
    child = replace(
        base,
        idempotency_key="child-key",
        created_by_run_id="run-1",
        turn_id="turn-1",
        task_id="task-1",
        completion_delivery=CompletionDelivery.NOTIFY,
        completion_recipient_run_id="run-1",
        policy=replace(
            base.policy,
            backoff_base_us=1_000,
            backoff_max_us=60_000,
            recovery_deadline_at_us=9_000_000,
        ),
    )
    return {
        "request": commands.SuspendRequest(
            authority=commands.WorkerAuthority(scenario.fence("run-1")),
            join_mode=JoinMode.ALL,
            acceptance=Acceptance.ANY_RESULT,
            waits=(
                WaitSpec(
                    wait_id="wait-1",
                    participant_key="child",
                    kind=WaitKind.CHILD_RUN,
                    condition_json="{}",
                    target_run_id="child-1",
                ),
            ),
            children=(child,),
            checkpoint_body=inline_body("suspend-checkpoint"),
        )
    }


def _reap_citing_published_bodies(scenario: Scenario) -> Kwargs:
    """Build a Reap request whose system seal cites bodies and reconciliation already published by ``attempt-1``.

    Args:
        scenario: Fresh Scenario used to fail/reap ``attempt-1``, resolve its ``charge-1`` doubt, and claim ``attempt-2`` for ``group-2``.

    Returns:
        Mapping with a current Reaper lease and empty evidence for ``group-2``; the system seal cites ``published-result`` for result, checkpoint and terminal verdict, plus existing reconciliation ``rec-1``.

    Example:
        The reap case uses this baseline to prove cited result and checkpoint references must already exist; the helper publishes ``published-result`` before building the second execution's request.
    """
    scenario.create_run(RunPlan(run_id="run-1", max_retries=3))
    scenario.claim("run-1", attempt_id="attempt-1", group_id="group-1")
    scenario.ready("run-1")
    scenario.seal(
        "run-1",
        outcome_kind=OutcomeKind.FAILURE,
        seal_reason=SealReason.HANDLER_RETURNED,
        result_body=inline_body("published-result"),
        reconciliation=commands.ReconciliationSpec(
            reconciliation_id="rec-1",
            effect_intent_id="charge-1",
            target_kind=ReconciliationTargetKind.TOOL_EFFECT,
            target_identity_json='{"id": "charge-1"}',
            reason=ReconciliationReason.WORKER_EXITED_WITHOUT_OUTCOME,
            reason_ref="attempt-1",
            evidence_json='{"seen": false}',
        ),
        follow_up=commands.ArrangeRetry(
            not_before_at_us=scenario.clock.now_us(),
            reason=RetryReason.HANDLER_FAILURE,
            reason_ref="attempt-1",
        ),
    )
    scenario.reap("group-1")
    # An unresolved effect blocks automatic recovery, so the first execution's
    # uncertainty is settled before the replacement is claimed — by a later user
    # turn, the Run having no owner (rework D4). The row stays, which is what the
    # seal's foreign key needs.
    turn = scenario.later_turn_agent("agent-1", "turn-1")
    commands.open_submit_reconciliation(
        scenario.database,
        commands.ReconciliationSubmission(
            effect_intent_id="charge-1",
            source_attempt_id="attempt-1",
            evidence=ResolutionEvidence(
                kind=ReconciliationResolutionKind.EFFECT_NOT_OCCURRED,
                observed_target='{"id": "charge-1"}',
            ),
            authority=commands.SessionAgentExecution(turn),
        ),
        now_us=scenario.clock.advance(1_000),
    )
    scenario.claim(
        "run-1",
        attempt_id="attempt-2",
        group_id="group-2",
        reason=ExecutionReason.RECOVERY_RETRY,
    )
    scenario.ready("run-1")
    lease = scenario.take_reaper("group-2")
    return {
        "request": commands.ReapRequest(
            execution_group_id="group-2",
            reaper_owner=lease.reaper_owner,
            reaper_epoch=lease.reaper_epoch,
            empty_evidence=empty_evidence("containment-group-2"),
            system_seal=commands.SystemSeal(
                facts=commands.SealFacts(
                    outcome_kind=OutcomeKind.FAILURE,
                    seal_reason=SealReason.LEASE_EXPIRED,
                    result_ref="published-result",
                    checkpoint_ref="published-result",
                    error_json='{"e": 1}',
                    reconciliation_id="rec-1",
                ),
                follow_up=commands.AcceptVerdict(
                    Verdict.FAILURE,
                    TerminalReason.RECOVERY_EXHAUSTED,
                    result_ref="published-result",
                ),
            ),
        )
    }


def _terminalize_with_an_external_body(scenario: Scenario) -> Kwargs:
    """Build a terminalization request whose cancellation result payload is stored outside the control database.

    Args:
        scenario: Fresh Scenario; setup requests FORCE cancellation of ``run-1``.

    Returns:
        Invocation mapping with ``TerminalizeRequest`` for ``run-1``, reason CANCELLED_BY_REQUEST and external result body reference ``cancel-result``.

    Example:
        The terminalize_run case uses this baseline to verify that publishing the external body and terminal state happen as one command operation.
    """
    _cancelled_scope(scenario)
    return {
        "request": commands.TerminalizeRequest(
            run_id="run-1",
            cancelled_terminal_reason=TerminalReason.CANCELLED_BY_REQUEST,
            cancelled_result_body=external_body("cancel-result"),
        )
    }



def _seal_entering_cancelling(scenario: Scenario) -> Kwargs:
    """Build a Worker seal request that publishes cancellation without inventing a verdict or result.

    Args:
        scenario: Fresh Scenario with ``run-1`` READY and live ``attempt-1``.

    Returns:
        Invocation mapping with a CANCELLED/FORCED_CANCEL ``SealAttemptRequest`` using Worker authority and ``EnterCancelling``; it has no verdict or result body.

    Example:
        The seal_attempt case uses this baseline to exercise the cancellation branch in which the Run remains CANCELLING for physical stop confirmation.
    """
    _running(scenario)
    return {
        "request": commands.SealAttemptRequest(
            authority=commands.WorkerAuthority(scenario.fence("run-1")),
            outcome_kind=OutcomeKind.CANCELLED,
            seal_reason=SealReason.FORCED_CANCEL,
            follow_up=commands.EnterCancelling(),
        )
    }


def _seal_rejected_by_the_adapter(scenario: Scenario) -> Kwargs:
    """Build a seal request for an Adapter rejection that happened before the Handler gate.

    Args:
        scenario: Fresh Scenario with ``run-1`` CLAIMED as ``attempt-1`` but not READY, representing that T2 did not commit.

    Returns:
        Invocation mapping with FAILURE/ADAPTER_REJECTED, ``ReturnToAdmission`` and binding-drift error JSON; it carries no retry or verdict.

    Example:
        The seal contract case mutates this pre-gate request to verify that Adapter refusal returns the Run to admission without treating it as started work.
    """
    _claimed(scenario)
    return {
        "request": commands.SealAttemptRequest(
            authority=commands.WorkerAuthority(scenario.fence("run-1")),
            outcome_kind=OutcomeKind.FAILURE,
            seal_reason=SealReason.ADAPTER_REJECTED,
            follow_up=commands.ReturnToAdmission(),
            error_json='{"why": "binding drift"}',
        )
    }


def _seal_refused_before_the_gate(scenario: Scenario) -> Kwargs:
    """Build a pre-gate Run-scoped preparation refusal that terminates the Run with structured output.

    Args:
        scenario: Fresh Scenario with ``run-1`` CLAIMED as ``attempt-1`` and not READY.

    Returns:
        Invocation mapping with FAILURE/PREPARE_REFUSED, terminal failure verdict, inline RUN_OUTPUT ``refusal-1`` describing AUTHORIZATION_MISMATCH, and matching error JSON.

    Example:
        The seal contract case uses this baseline to verify that a Run-scoped refusal is terminal and that its structured result is persisted with the seal.
    """
    _claimed(scenario)
    return {
        "request": commands.SealAttemptRequest(
            authority=commands.WorkerAuthority(scenario.fence("run-1")),
            outcome_kind=OutcomeKind.FAILURE,
            seal_reason=SealReason.PREPARE_REFUSED,
            follow_up=commands.AcceptVerdict(Verdict.FAILURE, TerminalReason.PREPARE_REFUSED),
            result_body=ResultBody(
                result_ref="refusal-1",
                result_kind=ResultKind.RUN_OUTPUT,
                storage_kind=StorageKind.INLINE,
                payload_json='{"kind":"prepare_refused","reason":"AUTHORIZATION_MISMATCH"}',
            ),
            error_json='{"prepare_refused": "AUTHORIZATION_MISMATCH"}',
        )
    }


def _reap_returning_to_admission(scenario: Scenario) -> Kwargs:
    """Build a Reap request whose system seal records an Adapter rejection and returns the Run to admission.

    Args:
        scenario: Fresh Scenario with a ready execution and a current reaper lease for ``group-1``.

    Returns:
        ``ReapRequest`` mapping based on the empty-group evidence, with FAILURE/ADAPTER_REJECTED facts and ``ReturnToAdmission`` follow-up.

    Example:
        The reap contract case uses this branch to verify an unreported pre-gate rejection does not create a verdict or schedule retry.
    """
    kwargs = _reap_with_a_system_seal(scenario)
    return {
        "request": replace(
            kwargs["request"],
            system_seal=commands.SystemSeal(
                facts=commands.SealFacts(
                    outcome_kind=OutcomeKind.FAILURE,
                    seal_reason=SealReason.ADAPTER_REJECTED,
                ),
                follow_up=commands.ReturnToAdmission(),
            ),
        )
    }


def _reap_leaving_an_unsafe_loss(scenario: Scenario) -> Kwargs:
    """Build a Reap request for a started, unreplayable execution whose effect outcome is unknown.

    Args:
        scenario: Fresh Scenario used to create ``run-1`` with ``UNSAFE_CONTRACT`` and a live ``attempt-1``; the helper takes its Group's reaper lease.

    Returns:
        Mapping containing empty evidence for ``containment-group-1`` and a system seal with ``rec-loss`` for ``run-1:attempt-1``, failure outcome, UNSAFE_EFFECT_UNRESOLVED verdict and no retry.

    Example:
        The reap case submits this after worker loss and confirms the unsafe outside effect becomes an OPEN reconciliation rather than an automatic replay.
    """
    scenario.create_run(
        RunPlan(run_id="run-1", contract=UNSAFE_CONTRACT, failure_action=FailureAction.END)
    )
    scenario.claim("run-1", attempt_id="attempt-1", group_id="group-1")
    scenario.ready("run-1")
    lease = scenario.take_reaper("group-1")
    return {
        "request": commands.ReapRequest(
            execution_group_id="group-1",
            reaper_owner=lease.reaper_owner,
            reaper_epoch=lease.reaper_epoch,
            empty_evidence=empty_evidence("containment-group-1"),
            system_seal=commands.SystemSeal(
                facts=commands.SealFacts(
                    outcome_kind=OutcomeKind.FAILURE,
                    seal_reason=SealReason.WORKER_EXITED_WITHOUT_OUTCOME,
                    error_json='{"exit": 9}',
                    reconciliation_id="rec-loss",
                ),
                follow_up=commands.AcceptVerdict(
                    Verdict.FAILURE, TerminalReason.UNSAFE_EFFECT_UNRESOLVED
                ),
                reconciliation=commands.ReconciliationSpec(
                    reconciliation_id="rec-loss",
                    effect_intent_id="run-1:attempt-1",
                    target_kind=ReconciliationTargetKind.TOOL_EFFECT,
                    target_identity_json='{"run_id": "run-1"}',
                    reason=ReconciliationReason.WORKER_EXITED_WITHOUT_OUTCOME,
                    reason_ref="attempt-1",
                    evidence_json='{"exit": 9}',
                ),
            ),
        )
    }


def _reap_sealing_into_cancelling(scenario: Scenario) -> Kwargs:
    """Build a Reap request whose system seal moves the lost execution into cancellation.

    Args:
        scenario: Fresh Scenario with ready ``run-1``/``attempt-1`` and current reaper lease for ``group-1``.

    Returns:
        Mapping with empty-group evidence and a CANCELLED/FORCED_CANCEL system seal followed by ``EnterCancelling``; it publishes neither a terminal verdict nor a result body.

    Example:
        The reap contract case uses this branch to assert physical emptiness alone cannot terminalize a Run whose cancellation still needs confirmation.
    """
    kwargs = _reap_with_a_system_seal(scenario)
    request = kwargs["request"]
    return {
        "request": replace(
            request,
            system_seal=commands.SystemSeal(
                facts=commands.SealFacts(
                    outcome_kind=OutcomeKind.CANCELLED,
                    seal_reason=SealReason.FORCED_CANCEL,
                ),
                follow_up=commands.EnterCancelling(),
            ),
        )
    }



# --------------------------------------------------------------------------- #
# Baselines that exist for the *result* branches rather than the request ones
# --------------------------------------------------------------------------- #


def _suspend_on(
    scenario: Scenario, *, join_mode: JoinMode, waits: tuple[WaitSpec, ...]
) -> None:
    """Suspend the standard ready Run on the supplied Wait round using Worker authority.

    Args:
        scenario: Scenario containing ``run-1`` with live ``attempt-1``.
        join_mode: Round aggregation rule; ANY selects a first conclusive member, while ALL waits for every member.
        waits: Exact Wait members to persist in the round, such as ``(_human_spec("wait-1", "approval"),)``.

    Returns:
        ``None`` after ``open_suspend_with_waits`` commits the request using the current Worker fence.

    Example:
        ``_suspend_on(scenario, join_mode=JoinMode.ANY, waits=(_human_spec("wait-1", "approval"),))`` opens the one-member approval round used by the ANY winner test.
    """
    commands.open_suspend_with_waits(
        scenario.database,
        commands.SuspendRequest(
            authority=commands.WorkerAuthority(scenario.fence("run-1")),
            join_mode=join_mode,
            acceptance=Acceptance.ANY_RESULT,
            waits=waits,
        ),
        now_us=scenario.clock.advance(1_000),
    )


def _human_spec(wait_id: str, participant: str) -> WaitSpec:
    """Build a HUMAN approval Wait member with a concrete approval condition.

    Args:
        wait_id: Stable member identity, for example ``"wait-1"``.
        participant: Participant key recorded on the round, for example ``"approval"``.

    Returns:
        ``WaitSpec`` of kind HUMAN with the supplied ids and condition JSON ``{"ask": "approve?"}``.

    Example:
        ``_human_spec("wait-1", "approval")`` creates the approval member later answered by the ``settle_wait`` contract case.
    """
    return WaitSpec(
        wait_id=wait_id,
        participant_key=participant,
        kind=WaitKind.HUMAN,
        condition_json='{"ask": "approve?"}',
    )


def _settle_answer(wait_id: str, ref: str) -> WaitSubmission:
    """Build a human approval submission that publishes an inline decision result body.

    Args:
        wait_id: Existing HUMAN Wait member being answered, such as ``"wait-1"``.
        ref: Result-body reference derived by ``inline_body``, such as ``"decision"``.

    Returns:
        ``WaitSubmission`` with HUMAN_APPROVED resolution, HUMAN source, accepted submission id ``sub-1``, and inline result body at ``ref``.

    Example:
        ``_settle_answer("wait-1", "decision")`` is the exact submission used when the one-member ANY round chooses its winner.
    """
    return WaitSubmission(
        wait_id=wait_id,
        resolution_kind=WaitResolutionKind.HUMAN_APPROVED,
        resolution_json='{"by": "alice"}',
        submission_source=WaitSubmissionSource.HUMAN,
        accepted_submission_id="sub-1",
        result_body=inline_body(ref),
    )


def _settle_concluding_an_any_round(scenario: Scenario) -> Kwargs:
    """Build the submission that completes the single member of an ANY round and identifies its winner.

    Args:
        scenario: Fresh Scenario used to create and ready ``run-1`` before opening the round.

    Returns:
        Invocation mapping with a ``WaitSubmission`` for HUMAN Wait ``wait-1``; its ANY round contains only participant ``approval``.

    Example:
        The settle_wait contract invokes this baseline and expects the resulting round outcome to name ``wait-1`` as winner with result reference ``decision``.
    """
    _running(scenario)
    _suspend_on(
        scenario, join_mode=JoinMode.ANY, waits=(_human_spec("wait-1", "approval"),)
    )
    return {"submission": _settle_answer("wait-1", "decision")}


def _settle_leaving_the_round_pending(scenario: Scenario) -> Kwargs:
    """Build one answer for a two-member ALL round while the other member remains unresolved.

    Args:
        scenario: Fresh Scenario used to create and ready ``run-1`` before opening the round.

    Returns:
        Invocation mapping with submission for ``wait-1`` in an ALL round containing ``wait-1`` and ``wait-2``; the round remains pending because ``wait-2`` has no answer.

    Example:
        The settle_wait contract uses this baseline to verify a partial ALL submission binds no round winner or final result body.
    """
    _running(scenario)
    _suspend_on(
        scenario,
        join_mode=JoinMode.ALL,
        waits=(_human_spec("wait-1", "first"), _human_spec("wait-2", "second")),
    )
    return {"submission": _settle_answer("wait-1", "decision")}


def _terminal_child(scenario: Scenario, run_id: str, child_id: str, tag: str) -> None:
    """Create an owned child Run and drive its Attempt through success and physical cleanup.

    Args:
        scenario: Scenario receiving the child Run and its execution commands.
        run_id: Owning Run id, such as ``"run-1"``.
        child_id: Child Run id to create, such as ``"child-1"``.
        tag: Suffix used to make the child's Attempt and Group ids distinct.

    Returns:
        ``None`` after the child is TERMINAL with a successful verdict and its Group reaped.

    Example:
        ``_terminal_child(scenario, "run-1", "child-1", "c")`` leaves a completed child that can be subscribed to by a later suspension.
    """
    scenario.create_run(RunPlan(run_id=child_id, owner_run_id=run_id))
    scenario.run_to_success(child_id, attempt_id=f"attempt-{tag}", group_id=f"group-{tag}")


def _suspend_settling_a_terminal_child(scenario: Scenario) -> Kwargs:
    """Build an ANY suspension whose child Wait is already satisfied when the parent subscribes.

    Args:
        scenario: Fresh Scenario; the helper creates parent ``run-1`` and terminal child ``child-1``.

    Returns:
        Invocation mapping with a Worker-authorized ``SuspendRequest`` and one CHILD_RUN Wait ``wait-1`` targeting ``child-1``.

    Example:
        Submitting this request resolves the Wait from the child's stored terminal result during suspension instead of waiting for another child event.
    """
    scenario.create_run(RunPlan(run_id="run-1"))
    _terminal_child(scenario, "run-1", "child-1", "c")
    scenario.claim("run-1", attempt_id="attempt-1", group_id="group-1")
    scenario.ready("run-1")
    return {
        "request": commands.SuspendRequest(
            authority=commands.WorkerAuthority(scenario.fence("run-1")),
            join_mode=JoinMode.ANY,
            acceptance=Acceptance.ANY_RESULT,
            waits=(
                WaitSpec(
                    wait_id="wait-1",
                    participant_key="child",
                    kind=WaitKind.CHILD_RUN,
                    condition_json="{}",
                    target_run_id="child-1",
                ),
            ),
        )
    }


def _suspend_partly_settled(scenario: Scenario) -> Kwargs:
    """Build an ALL suspension with one already terminal child and one still-running child.

    Args:
        scenario: Fresh Scenario used to create parent ``run-1``, completed child ``child-1`` and running child ``child-2``.

    Returns:
        Invocation mapping with CHILD_RUN Waits ``wait-1`` and ``wait-2`` in one ALL round; only ``wait-1`` is settled when the parent suspends.

    Example:
        The settle_wait result cases use this baseline to verify the partially settled round has no final outcome until ``child-2`` completes.
    """
    scenario.create_run(RunPlan(run_id="run-1"))
    _terminal_child(scenario, "run-1", "child-1", "c")
    scenario.create_run(RunPlan(run_id="child-2", owner_run_id="run-1"))
    scenario.claim("child-2", attempt_id="attempt-d", group_id="group-d")
    scenario.claim("run-1", attempt_id="attempt-1", group_id="group-1")
    scenario.ready("run-1")
    return {
        "request": commands.SuspendRequest(
            authority=commands.WorkerAuthority(scenario.fence("run-1")),
            join_mode=JoinMode.ALL,
            acceptance=Acceptance.ANY_RESULT,
            waits=(
                WaitSpec(
                    wait_id="wait-1",
                    participant_key="done",
                    kind=WaitKind.CHILD_RUN,
                    condition_json="{}",
                    target_run_id="child-1",
                ),
                WaitSpec(
                    wait_id="wait-2",
                    participant_key="running",
                    kind=WaitKind.CHILD_RUN,
                    condition_json="{}",
                    target_run_id="child-2",
                ),
            ),
        )
    }


def _claim_a_retry(scenario: Scenario) -> Kwargs:
    """Build a claim request for the replacement Attempt after the first failure has been cleaned up.

    Args:
        scenario: Fresh Scenario used to create ``run-1`` with retry allowance and complete its first Attempt.

    Returns:
        Invocation mapping for a ``claim_run`` request assigning ``attempt-2`` to ``group-2`` with RECOVERY_RETRY reason and the first Attempt as retry source.

    Example:
        The claim_run receipt case uses this baseline to verify retry ordinal/source fields are part of the request content after ``attempt-1`` is sealed and reaped.
    """
    scenario.create_run(RunPlan(run_id="run-1", max_retries=3))
    scenario.claim("run-1", attempt_id="attempt-1", group_id="group-1")
    scenario.ready("run-1")
    scenario.seal(
        "run-1",
        outcome_kind=OutcomeKind.FAILURE,
        seal_reason=SealReason.HANDLER_RETURNED,
        follow_up=commands.ArrangeRetry(
            not_before_at_us=scenario.clock.now_us(),
            reason=RetryReason.HANDLER_FAILURE,
            reason_ref="attempt-1",
        ),
    )
    scenario.reap("group-1")
    return {
        "request": scenario.claim_request(
            "run-1",
            attempt_id="attempt-2",
            group_id="group-2",
            reason=ExecutionReason.RECOVERY_RETRY,
        )
    }


def _owned_notifying_child(scenario: Scenario) -> str:
    """Create parent ``parent`` and leave notifying child ``child-1`` sealed but not reaped.

    Args:
        scenario: Fresh Scenario receiving both Runs and the child's execution commands.

    Returns:
        Child Run id ``"child-1"`` after its success seal. The child has an owner edge to ``parent`` and NOTIFY delivery addressed to ``parent``; its Group ``group-c`` remains unreaped.

    Example:
        The terminalize and reap cases use the returned ``child-1`` to compare folded publication with the later separate terminalization path.
    """
    scenario.create_run(RunPlan(run_id="parent"))
    scenario.create_run(
        RunPlan(
            run_id="child-1",
            owner_run_id="parent",
            completion_delivery=CompletionDelivery.NOTIFY,
            completion_recipient_run_id="parent",
        )
    )
    scenario.claim("child-1", attempt_id="attempt-c", group_id="group-c")
    scenario.ready("child-1")
    scenario.seal_success("child-1")
    return "child-1"


def _terminalize_a_notifying_child(scenario: Scenario) -> Kwargs:
    """Build a separate terminal publication request for a sealed notifying child after physical cleanup.

    Args:
        scenario: Fresh Scenario; setup creates ``parent`` and notifying child ``child-1`` and seals the child's successful Attempt.

    Returns:
        Mapping with ``TerminalizeRequest(run_id="child-1")`` after ``group-c`` is reaped with ``publish_terminal=False``.

    Example:
        The terminalize_run case invokes this request to verify child publication notifies ``parent`` and releases the owner edge in the terminalization transaction.
    """
    child = _owned_notifying_child(scenario)
    scenario.reap("group-c", publish_terminal=False)
    return {"request": commands.TerminalizeRequest(run_id=child)}


def _reap_publishing_a_notifying_child(scenario: Scenario) -> Kwargs:
    """Build a Reap request that folds a notifying child's terminal publication into physical cleanup.

    Args:
        scenario: Fresh Scenario with sealed notifying child ``child-1`` owned by ``parent`` and its completion addressed to ``parent``.

    Returns:
        Mapping with a Reaper lease for ``group-c`` and empty evidence for ``containment-group-c``; normal publish_terminal behavior will notify the parent while releasing the child.

    Example:
        The reap case uses this request to cover the folded branch where Reap both proves containment empty and publishes the terminal child result.
    """
    _owned_notifying_child(scenario)
    lease = scenario.take_reaper("group-c")
    return {
        "request": commands.ReapRequest(
            execution_group_id="group-c",
            reaper_owner=lease.reaper_owner,
            reaper_epoch=lease.reaper_epoch,
            empty_evidence=empty_evidence("containment-group-c"),
        )
    }


def _reap_without_publishing(scenario: Scenario) -> Kwargs:
    """Build a Reap request that proves the Group empty but defers Run terminal publication.

    Args:
        scenario: Fresh Scenario with sealed ``run-1`` and its unreaped ``group-1``.

    Returns:
        Mapping with the current Reaper owner/epoch, empty evidence for ``containment-group-1``, and ``publish_terminal=False``.

    Example:
        The reap_and_finalize case uses this baseline to assert that cleanup can commit before a later terminalize_run call publishes the sealed Run.
    """
    _sealed(scenario)
    lease = scenario.take_reaper("group-1")
    return {
        "request": commands.ReapRequest(
            execution_group_id="group-1",
            reaper_owner=lease.reaper_owner,
            reaper_epoch=lease.reaper_epoch,
            empty_evidence=empty_evidence("containment-group-1"),
            publish_terminal=False,
        )
    }



def _cancel_an_already_terminal_run(scenario: Scenario) -> Kwargs:
    """Build a cancellation request targeting a Run that has already completed successfully.

    Args:
        scenario: Fresh Scenario; setup drives ``run-1`` through successful execution and terminal publication.

    Returns:
        Mapping with graceful request ``req-1`` and cancellation id ``cancel-1``; the command receipt is ALREADY_TERMINAL and opens no cancellation operation.

    Example:
        The request_cancel case submits this request and verifies the terminal Run's state stays unchanged while the request is recorded as too late.
    """
    scenario.create_run(RunPlan(run_id="run-1"))
    scenario.run_to_success("run-1", attempt_id="attempt-1", group_id="group-1")
    return {
        "request": commands.CancelRequest(
            request_id="req-1",
            requested_by="operator",
            target_run_id="run-1",
            requested_mode=CancellationMode.GRACEFUL,
            cause_json='{"why": "too late"}',
            cancellation_id="cancel-1",
        )
    }


def _reap_completing_a_cancellation_member(scenario: Scenario) -> Kwargs:
    """Build a Reap request for a force-cancelled child whose publication completes its parent's cancellation membership.

    Args:
        scenario: Fresh Scenario receiving parent ``parent`` and owned child ``child-1``.

    Returns:
        Mapping with the current reaper fence and empty evidence for ``containment-group-c``; setup requests FORCE cancellation and seals the child as CANCELLED before Reap.

    Example:
        The reap case uses this request to verify physical cleanup and folded child publication settle the parent's cancellation member together.
    """
    scenario.create_run(RunPlan(run_id="parent"))
    scenario.create_run(RunPlan(run_id="child-1", owner_run_id="parent"))
    scenario.claim("child-1", attempt_id="attempt-c", group_id="group-c")
    scenario.ready("child-1")
    commands.open_request_cancel(
        scenario.database,
        commands.CancelRequest(
            request_id="req-1",
            requested_by="operator",
            target_run_id="child-1",
            requested_mode=CancellationMode.FORCE,
            cause_json='{"why": "test"}',
            cancellation_id="cancel-1",
        ),
        now_us=scenario.clock.advance(1_000),
    )
    scenario.seal(
        "child-1",
        outcome_kind=OutcomeKind.CANCELLED,
        seal_reason=SealReason.FORCED_CANCEL,
        follow_up=commands.EnterCancelling(),
    )
    lease = scenario.take_reaper("group-c")
    return {
        "request": commands.ReapRequest(
            execution_group_id="group-c",
            reaper_owner=lease.reaper_owner,
            reaper_epoch=lease.reaper_epoch,
            empty_evidence=empty_evidence("containment-group-c"),
        )
    }


def _create_run_case() -> ReceiptCase:
    """Build the receipt contract case for creating a durable Run.

    Returns:
        ``ReceiptCase`` named ``create_run``. Its baseline creates ``run-1``; variants add populated optional fields, an unreplayable outside effect, or a remote-confirmable Service policy.

    Example:
        ``case = _create_run_case()`` gives the mutation matrix the production contract, invocation, request extractor and three legal RunPlan branches for ``create_run``.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Create the common request mapping for the create_run receipt case.

    Args:
        scenario: Fresh Scenario on which this builder stores the create_run baseline for run-1.

    Returns:
        Mapping with request set to a CreateRunRequest for run-1.

    Example:
        build(scenario)["request"].run_id is "run-1"; the case variants add owner, policy and Adapter-contract fields.
    """
        return {"request": scenario.create_request(RunPlan(run_id="run-1"))}

    return ReceiptCase(
        name="create_run",
        build=build,
        invoke=lambda s, kw, f: commands.open_create_run(
            s.database, kw["request"], now_us=s.clock.advance(1_000),
            faults=f,
        ),
        submission=lambda kw: kw["request"],
        apply=lambda kw, s: {**kw, "request": s},
        variants=(
            Variant("fully-populated", _create_run_fully_populated),
            Variant("unsafe-contract", _create_run_with_an_unsafe_contract),
            Variant("confirmable-remote-stop", _create_run_with_a_confirmable_remote_stop),
        ),
    )


def _claim_run_case() -> ReceiptCase:
    """Build the receipt contract case for claiming a Run execution.

    Returns:
        ``ReceiptCase`` named ``claim_run``. The primary request claims ``run-1`` as ``attempt-1``/``group-1``; variants cover slot generation and a recovery retry from ``attempt-1`` to ``attempt-2``.

    Example:
        ``case = _claim_run_case()`` lets the receipt runner replay the same claim request after ``_finish_run`` and compare its stored result.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Create the primary claim request for the claim_run receipt case.

    Args:
        scenario: Fresh Scenario on which this builder creates run-1 before requesting attempt-1 in group-1.

    Returns:
        Mapping with request claiming run-1 as attempt-1 in group-1.

    Example:
        The case invokes this request, then checks the receipt when the same attempt/group claim is replayed.
    """
        scenario.create_run(RunPlan(run_id="run-1"))
        return {
            "request": scenario.claim_request(
                "run-1", attempt_id="attempt-1", group_id="group-1"
            )
        }

    return ReceiptCase(
        name="claim_run",
        build=build,
        invoke=lambda s, kw, f: commands.open_claim_run(
            s.database, kw["request"], now_us=s.clock.advance(1_000),
            faults=f,
        ),
        submission=lambda kw: kw["request"],
        apply=lambda kw, s: {**kw, "request": s},
        advance=_finish_run,
        variants=(
            Variant("in-a-slot", _claim_run_in_a_slot),
            Variant("a-retry", _claim_a_retry),
        ),
    )


def _worker_ready_case() -> ReceiptCase:
    """Build the receipt contract case that marks a claimed Worker execution ready.

    Returns:
        ``ReceiptCase`` named ``worker_ready``. Its baseline first claims ``run-1``, writes a heartbeat, then submits its live fence, containment evidence and next lease expiry.

    Example:
        ``case = _worker_ready_case()`` supplies a request where ``live_evidence("containment-group-1")`` proves the execution is established before READY is committed.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Establish the live identity and evidence used by worker_ready.

    Args:
        scenario: Fresh Scenario this builder first leaves at CLAIMED, then heartbeats before submitting worker_ready.

    Returns:
        Mapping with the current fence, live evidence for containment-group-1 and expiry 10,000,000 microseconds after the scenario clock.

    Example:
        The command receives the same Run/Attempt fence that the helper heartbeated before READY.
    """
        _claimed(scenario)
        commands.open_heartbeat_attempt(
            scenario.database, scenario.fence("run-1"),
            now_us=scenario.clock.now_us(),
            lease_expires_at_us=scenario.clock.now_us() + 10_000_000,
        )
        return {
            "fence": scenario.fence("run-1"),
            "evidence": live_evidence("containment-group-1"),
            "lease_expires_at_us": scenario.clock.now_us() + 10_000_000,
        }

    return ReceiptCase(
        name="worker_ready",
        build=build,
        invoke=lambda s, kw, f: commands.open_worker_ready(
            s.database,
            kw["fence"],
            kw["evidence"],
            now_us=s.clock.advance(1_000),
            lease_expires_at_us=kw["lease_expires_at_us"],
            faults=f,
        ),
        submission=lambda kw: commands.ReadySubmission(
            fence=kw["fence"],
            evidence=kw["evidence"],
            lease_expires_at_us=kw["lease_expires_at_us"],
        ),
        apply=lambda kw, s: {
            **kw,
            "fence": s.fence,
            "evidence": s.evidence,
            "lease_expires_at_us": s.lease_expires_at_us,
        },
        advance=_finish_run,
    )


def _seal_attempt_case() -> ReceiptCase:
    """Build the receipt contract case for sealing an active Attempt.

    Returns:
        ``ReceiptCase`` named ``seal_attempt``. The primary case accepts a successful Worker result; variants cover a system retry, paired reconciliation doubts, self-published result references, cancellation and two pre-gate refusals.

    Example:
        ``case = _seal_attempt_case()`` exposes the same request identity/content contract exercised by the worker seal command, including its distinct system-authority branches.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Create the primary successful Worker seal request for receipt testing.

    Args:
        scenario: Fresh Scenario this builder advances to READY run-1 with live attempt-1 before building the seal.

    Returns:
        Mapping with a SealAttemptRequest using Worker authority, SUCCESS/HANDLER_RETURNED, SUCCESS verdict/HANDLER_SUCCESS and inline body seal-result.

    Example:
        The seal_attempt case uses this primary baseline; system, cancellation and refusal paths are separate Variants.
    """
        _running(scenario)
        return {
            "request": commands.SealAttemptRequest(
                authority=commands.WorkerAuthority(scenario.fence("run-1")),
                outcome_kind=OutcomeKind.SUCCESS,
                seal_reason=SealReason.HANDLER_RETURNED,
                follow_up=commands.AcceptVerdict(
                    Verdict.SUCCESS, TerminalReason.HANDLER_SUCCESS
                ),
                result_body=inline_body("seal-result"),
            )
        }

    return ReceiptCase(
        name="seal_attempt",
        build=build,
        invoke=lambda s, kw, f: commands.open_seal_attempt(
            s.database, kw["request"], now_us=s.clock.advance(1_000),
            faults=f,
        ),
        submission=lambda kw: kw["request"],
        apply=lambda kw, s: {**kw, "request": s},
        advance=_finish_run,
        variants=(
            Variant("system-retry", _seal_with_everything),
            Variant("double-obligation", _seal_with_double_obligation),
            Variant("accepting-its-result", _seal_accepting_its_own_result),
            Variant("entering-cancelling", _seal_entering_cancelling),
            Variant("adapter-rejected", _seal_rejected_by_the_adapter),
            Variant("prepare-refused", _seal_refused_before_the_gate),
        ),
    )


def _suspend_case() -> ReceiptCase:
    """Build the receipt contract case for atomically suspending a Run on Waits and optional children.

    Returns:
        ``ReceiptCase`` named ``suspend_with_waits``. Baselines cover one HUMAN Wait, a confirmable child, a newly created child with checkpoint, and both fully populated and child-result timing branches.

    Example:
        ``case = _suspend_case()`` lets the mutation matrix compare the Wait round and child requests under the same suspend receipt identity.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Create the primary suspension request for one human approval Wait.

    Args:
        scenario: Fresh Scenario this builder advances to READY run-1 with live attempt-1 before opening the approval Wait.

    Returns:
        Mapping with SuspendRequest under request: Worker authority, ALL mode, ANY_RESULT acceptance and HUMAN Wait wait-1 for participant approval.

    Example:
        This opens the Wait generation later used by settlement and cancellation contract checks.
    """
        _running(scenario)
        return {
            "request": commands.SuspendRequest(
                authority=commands.WorkerAuthority(scenario.fence("run-1")),
                join_mode=JoinMode.ALL,
                acceptance=Acceptance.ANY_RESULT,
                waits=(
                    WaitSpec(
                        wait_id="wait-1",
                        participant_key="approval",
                        kind=WaitKind.HUMAN,
                        condition_json='{"ask": "approve?"}',
                    ),
                ),
            )
        }

    return ReceiptCase(
        name="suspend_with_waits",
        build=build,
        invoke=lambda s, kw, f: commands.open_suspend_with_waits(
            s.database, kw["request"], now_us=s.clock.advance(1_000),
            faults=f,
        ),
        submission=lambda kw: kw["request"],
        apply=lambda kw, s: {**kw, "request": s},
        variants=(
            Variant("with-children", _suspend_with_children),
            Variant("populated-child", _suspend_with_a_populated_child),
            Variant("terminal-child", _suspend_settling_a_terminal_child),
            Variant("partly-settled", _suspend_partly_settled),
            Variant("confirmable-child", _suspend_with_a_confirmable_child),
        ),
    )


def _settle_wait_case() -> ReceiptCase:
    """Build the receipt contract case for settling a Wait submission.

    Returns:
        ``ReceiptCase`` named ``settle_wait``. Its variants cover an external decision body, an ANY winner, and one answer in an ALL round that remains pending.

    Example:
        ``case = _settle_wait_case()`` supplies concrete ``wait-1``/``wait-2`` submissions so the contract matrix sees both a conclusive decision body and a still-pending round.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Open run-1 approval Wait and build its accepted human answer.

    Args:
        scenario: Fresh Scenario this builder suspends on HUMAN Wait wait-1 before building the answer submission.

    Returns:
        Mapping with HUMAN_APPROVED submission for wait-1, source HUMAN, id sub-1 and inline result ref decision carrying {"d": "approve"}.

    Example:
        The settle_wait case applies it to the opened Wait; variants cover an ANY winner and a pending ALL round.
    """
        _suspended(scenario)
        return {
            "submission": WaitSubmission(
                wait_id="wait-1",
                resolution_kind=WaitResolutionKind.HUMAN_APPROVED,
                resolution_json='{"by": "alice"}',
                submission_source=WaitSubmissionSource.HUMAN,
                accepted_submission_id="sub-1",
                result_body=inline_body("decision", payload_json='{"d": "approve"}'),
            )
        }

    def mutate(kwargs: Kwargs, **changes: Any) -> Kwargs:
        """Copy the settlement invocation while replacing selected WaitSubmission fields.

    Args:
        kwargs: Existing invocation mapping with its submission field.
        **changes: Replacement values for fields on that request record.

    Returns:
        New mapping preserving other invocation keys and containing a dataclass-replaced submission; the input stays unchanged.

    Example:
        Changing sub-1 answer content while retaining wait-1 tests conflict with the original settlement identity.
    """
        return {**kwargs, "submission": replace(kwargs["submission"], **changes)}

    return ReceiptCase(
        name="settle_wait",
        build=build,
        invoke=lambda s, kw, f: commands.open_settle_wait(
            s.database, kw["submission"], now_us=s.clock.advance(1_000),
            faults=f,
        ),
        submission=lambda kw: kw["submission"],
        apply=lambda kw, s: {**kw, "submission": s},
        variants=(
            Variant("external-body", _settle_with_an_external_body),
            Variant("any-round", _settle_concluding_an_any_round),
            Variant("still-pending", _settle_leaving_the_round_pending),
        ),
    )


def _cancel_round_case() -> ReceiptCase:
    """Build the receipt contract case for cancelling a Wait generation.

    Returns:
        ``ReceiptCase`` named ``cancel_wait_generation`` with request variants for cancelling a pending round and for cases where members have already settled or been withdrawn.

    Example:
        ``case = _cancel_round_case()`` provides the active Run's generation identity; exact replay returns the stored cancellation receipt instead of withdrawing members a second time.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Open an approval round and return its generation identity for cancellation.

    Args:
        scenario: Fresh Scenario this builder suspends on the first approval round for run-1 before returning its generation identity.

    Returns:
        Mapping with waiter_run_id run-1, expected_generation 1 and reason GENERATION_CLOSED.

    Example:
        The cancel_wait_generation case closes this exact first Wait generation.
    """
        _suspended(scenario)
        return {
            "waiter_run_id": "run-1",
            "expected_generation": 1,
            "reason": WaitCancelReason.GENERATION_CLOSED,
        }

    return ReceiptCase(
        name="cancel_wait_generation",
        build=build,
        invoke=lambda s, kw, f: commands.open_cancel_wait_generation(
            s.database,
            waiter_run_id=kw["waiter_run_id"],
            expected_generation=kw["expected_generation"],
            reason=kw["reason"],
            now_us=s.clock.advance(1_000),
            faults=f,
        ),
        submission=lambda kw: commands.WithdrawalSubmission(
            waiter_run_id=kw["waiter_run_id"],
            expected_generation=kw["expected_generation"],
            reason=kw["reason"],
        ),
        apply=lambda kw, s: {
            **kw,
            "waiter_run_id": s.waiter_run_id,
            "expected_generation": s.expected_generation,
            "reason": s.reason,
        },
    )


def _reap_case() -> ReceiptCase:
    """Build the receipt contract case for proving a Group empty and applying its reaper publication.

    Returns:
        ``ReceiptCase`` named ``reap_and_finalize``. Its variants cover system failure/retry, dual reconciliation doubts, unsafe lost effects, cancellation, folded notification, deferred publication and pre-published body references.

    Example:
        ``case = _reap_case()`` makes the receipt runner exercise ``group-1`` empty evidence under the current reaper lease and compare one accepted Reap request with its replay.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Seal run-1 and prepare empty Group evidence for its Reap request.

    Args:
        scenario: Fresh Scenario this builder seals run-1 successfully and takes the reaper lease for group-1.

    Returns:
        Mapping with ReapRequest for group-1, current reaper owner/epoch and empty evidence for containment-group-1.

    Example:
        The reap case invokes and replays the same group evidence under the original receipt identity.
    """
        _sealed(scenario)
        lease = scenario.take_reaper("group-1")
        from durable_control.testing import empty_evidence

        return {
            "request": commands.ReapRequest(
                execution_group_id="group-1",
                reaper_owner=lease.reaper_owner,
                reaper_epoch=lease.reaper_epoch,
                empty_evidence=empty_evidence("containment-group-1"),
            )
        }

    def other_evidence() -> Any:
        """Build a distinct valid observation for the Reap receipt conflict case.

    Returns:
        ObservationEvidence of kind CONTAINMENT_NEVER_CREATED for containment-group-1 with scope "never created".

    Example:
        Replacing the original empty observation changes content while keeping the same Group identity.
    """
        from durable_control.model.enums import ObservationEvidenceKind
        from durable_control.model.evidence import ObservationEvidence

        return ObservationEvidence(
            kind=ObservationEvidenceKind.CONTAINMENT_NEVER_CREATED,
            containment_ref="containment-group-1",
            scope="never created",
        )

    return ReceiptCase(
        name="reap_and_finalize",
        build=build,
        invoke=lambda s, kw, f: commands.open_reap_and_finalize(
            s.database, kw["request"], now_us=s.clock.advance(1_000),
            faults=f,
        ),
        submission=lambda kw: kw["request"],
        apply=lambda kw, s: {**kw, "request": s},
        variants=(
            Variant("system-seal-retry", _reap_with_a_system_seal),
            Variant("system-seal-double-obligation", _reap_with_double_obligation),
            Variant("system-seal-verdict", _reap_citing_published_bodies),
            Variant("system-seal-cancelling", _reap_sealing_into_cancelling),
            Variant("system-seal-admission", _reap_returning_to_admission),
            Variant("system-seal-unsafe-loss", _reap_leaving_an_unsafe_loss),
            Variant("notifying-child", _reap_publishing_a_notifying_child),
            Variant("no-publication", _reap_without_publishing),
            Variant("cancelled-member", _reap_completing_a_cancellation_member),
        ),
    )


def _terminalize_case() -> ReceiptCase:
    """Build the receipt contract case for publishing a sealed or cancelled Run as TERMINAL.

    Returns:
        ``ReceiptCase`` named ``terminalize_run`` with variants for inline and external cancellation result bodies and separate child publication that releases an owner and notifies a recipient.

    Example:
        ``case = _terminalize_case()`` supplies ``run-1``'s terminalization request after its cancellation operation is already closed.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Seal run-1, reap its Group without publication, and build a separate terminalize request.

    Args:
        scenario: Fresh Scenario this builder seals run-1 and reaps group-1 without terminal publication.

    Returns:
        Mapping with TerminalizeRequest(run_id="run-1"); the sealed row awaits publication because Reap used publish_terminal=False.

    Example:
        The terminalize_run case publishes only after Group cleanup committed.
    """
        _sealed(scenario)
        scenario.reap("group-1", publish_terminal=False)
        return {"request": commands.TerminalizeRequest(run_id="run-1")}

    return ReceiptCase(
        name="terminalize_run",
        build=build,
        invoke=lambda s, kw, f: commands.open_terminalize_run(
            s.database, kw["request"], now_us=s.clock.advance(1_000),
            faults=f,
        ),
        submission=lambda kw: kw["request"],
        apply=lambda kw, s: {**kw, "request": s},
        variants=(
            Variant("cancelled", _terminalize_a_cancelled_run),
            Variant("cancelled-external", _terminalize_with_an_external_body),
            Variant("notifying-child", _terminalize_a_notifying_child),
        ),
    )


def _expire_case() -> ReceiptCase:
    """Build the receipt contract case for expiring an arranged retry after its deadline.

    Returns:
        ``ReceiptCase`` named ``expire_retry_arrangement``. The setup creates a failed ``attempt-1`` with a retry arrangement and supplies the published result citation for the expiration request.

    Example:
        ``case = _expire_case()`` lets the receipt matrix test whether the same expiry identity can be replayed after the retry state advances.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Create and reap a failed retry source at its recovery deadline.

    Args:
        scenario: Fresh Scenario this builder fails and reaps run-1, leaving attempt-1 result evidence at the retry deadline.

    Returns:
        Mapping with run_id run-1 and source_attempt_id attempt-1 for retry-arrangement expiry.

    Example:
        The expire_retry_arrangement case invokes this mapping when the injected clock equals the deadline.
    """
        _arranged_retry(scenario)
        return {"run_id": "run-1", "source_attempt_id": "attempt-1"}

    return ReceiptCase(
        name="expire_retry_arrangement",
        build=build,
        invoke=lambda s, kw, f: commands.open_expire_retry_arrangement(
            s.database,
            run_id=kw["run_id"],
            source_attempt_id=kw["source_attempt_id"],
            now_us=s.clock.now_us(),
            result_ref=kw.get("result_ref"),
            faults=f,
        ),
        submission=lambda kw: commands.ExpirySubmission(
            run_id=kw["run_id"],
            source_attempt_id=kw["source_attempt_id"],
            result_ref=kw.get("result_ref"),
        ),
        apply=lambda kw, s: {
            **kw,
            "run_id": s.run_id,
            "source_attempt_id": s.source_attempt_id,
            "result_ref": s.result_ref,
        },
        variants=(Variant("with-result", _expire_citing_a_result),),
    )


def _request_cancel_case() -> ReceiptCase:
    """Build the receipt contract case for requesting graceful or forced Run cancellation.

    Returns:
        ``ReceiptCase`` named ``request_cancel`` with baselines for an active target, a Run with no remaining cleanup, and an already terminal Run that yields ALREADY_TERMINAL.

    Example:
        ``case = _request_cancel_case()`` supplies request ``req-1`` against ``run-1`` so changed mode/cause content can be compared under one idempotency identity.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Create a claimed execution and build its graceful cancellation request.

    Args:
        scenario: Fresh Scenario this builder claims run-1 as attempt-1/group-1 before constructing the graceful cancellation request.

    Returns:
        Mapping with req-1 targeting run-1, operator, GRACEFUL, test cause, cancellation id cancel-1 and deadline 8,000,000 microseconds.

    Example:
        The request_cancel case changes mode or cause under req-1 to check the accepted operation content.
    """
        _claimed(scenario)
        return {
            "request": commands.CancelRequest(
                request_id="req-1",
                requested_by="operator",
                target_run_id="run-1",
                requested_mode=CancellationMode.GRACEFUL,
                cause_json='{"why": "test"}',
                cancellation_id="cancel-1",
                requested_deadline_at_us=8_000_000,
            )
        }

    return ReceiptCase(
        name="request_cancel",
        build=build,
        invoke=lambda s, kw, f: commands.open_request_cancel(
            s.database, kw["request"], now_us=s.clock.advance(1_000),
            faults=f,
        ),
        submission=lambda kw: kw["request"],
        apply=lambda kw, s: {**kw, "request": s},
        variants=(Variant("already-terminal", _cancel_an_already_terminal_run),),
    )


def _reconciliation_by_the_owner(scenario: Scenario) -> Kwargs:
    """Build an owner-authorized submission that resolves its child Run effect doubt.

    Args:
        scenario: Fresh Scenario used to create active owner-1 and owned child run-1.

    Returns:
        Mapping with ReconciliationSubmission for charge-42 from child attempt-1, observing invoice 42 as EFFECT_NOT_OCCURRED and carrying owner-1 live fence as OwnerExecution authority.

    Example:
        The submit_reconciliation case verifies the child obligation can be closed by its active owner rather than a later session Agent.
    """
    scenario.create_run(RunPlan(run_id="owner-1"))
    scenario.claim("owner-1", attempt_id="owner-attempt", group_id="owner-group")
    scenario.ready("owner-1")
    scenario.create_run(RunPlan(run_id="run-1", owner_run_id="owner-1"))
    scenario.claim("run-1")
    scenario.ready("run-1")
    scenario.seal(
        "run-1",
        outcome_kind=OutcomeKind.FAILURE,
        seal_reason=SealReason.WORKER_EXITED_WITHOUT_OUTCOME,
        follow_up=commands.AcceptVerdict(
            Verdict.FAILURE, TerminalReason.UNSAFE_EFFECT_UNRESOLVED
        ),
        reconciliation=commands.ReconciliationSpec(
            reconciliation_id="recon-1",
            effect_intent_id="charge-42",
            target_kind=ReconciliationTargetKind.TOOL_EFFECT,
            target_identity_json='{"invoice": "42"}',
            reason=ReconciliationReason.WORKER_EXITED_WITHOUT_OUTCOME,
            reason_ref="attempt-1",
            evidence_json='{"observed": "nothing"}',
        ),
    )
    return {
        "submission": commands.ReconciliationSubmission(
            effect_intent_id="charge-42",
            source_attempt_id="attempt-1",
            evidence=ResolutionEvidence(
                kind=ReconciliationResolutionKind.EFFECT_NOT_OCCURRED,
                observed_target='{"invoice": "42"}',
            ),
            authority=commands.OwnerExecution(scenario.fence("owner-1")),
        )
    }


def _reconciliation_case() -> ReceiptCase:
    """Build the receipt contract case for submitting evidence about an uncertain outside effect.

    Returns:
        ``ReceiptCase`` named ``submit_reconciliation``; its baseline uses owner execution authority and variants include later session-agent authority and a conflicting authorized conclusion.

    Example:
        ``case = _reconciliation_case()`` exercises occurrence ``charge-42`` from ``attempt-1`` and verifies APPLIED/REPLAYED or a persisted conflict according to the submitted evidence.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Open invoice-42 uncertainty and build a later session Agent resolution.

    Args:
        scenario: Fresh Scenario this builder fails run-1 with an open invoice-42 effect reconciliation before preparing the later resolution.

    Returns:
        Mapping with submission for charge-42 from attempt-1, EFFECT_NOT_OCCURRED evidence for invoice 42, and agent-1 SessionAgentExecution authority.

    Example:
        The submit_reconciliation case applies it after the later turn starts and expects an APPLIED receipt.
    """
        _with_open_effect(scenario)
        turn = scenario.later_turn_agent("agent-1", "turn-1")
        return {
            "submission": commands.ReconciliationSubmission(
                effect_intent_id="charge-42",
                source_attempt_id="attempt-1",
                evidence=ResolutionEvidence(
                    kind=ReconciliationResolutionKind.EFFECT_NOT_OCCURRED,
                    observed_target='{"invoice": "42"}',
                ),
                authority=commands.SessionAgentExecution(turn),
            )
        }

    def mutate(kwargs: Kwargs, **changes: Any) -> Kwargs:
        """Copy the reconciliation invocation while replacing selected submission fields.

    Args:
        kwargs: Existing invocation mapping with its submission field.
        **changes: Replacement values for fields on that request record.

    Returns:
        New mapping with dataclass-replaced ReconciliationSubmission and all other keys preserved.

    Example:
        Changing the observed target while retaining charge-42 and attempt-1 exercises receipt content conflict.
    """
        return {**kwargs, "submission": replace(kwargs["submission"], **changes)}

    return ReceiptCase(
        name="submit_reconciliation",
        build=build,
        invoke=lambda s, kw, f: commands.open_submit_reconciliation(
            s.database, kw["submission"], now_us=s.clock.advance(1_000),
            faults=f,
        ),
        submission=lambda kw: kw["submission"],
        apply=lambda kw, s: {**kw, "submission": s},
        advance=_reap_first_group,
        variants=(Variant("owner-execution", _reconciliation_by_the_owner),),
        records_losing_submission=True,
    )


def _reap_first_group(scenario: Scenario) -> None:
    """Prove the standard execution Group empty and publish the already sealed Run as terminal.

    Args:
        scenario: Scenario whose run-1 has group-1 ready for physical cleanup.

    Returns:
        None after the scenario Reap command consumes group-1 empty evidence and completes terminal publication.

    Example:
        After attempt-1 is sealed, this helper reaps group-1 and leaves run-1 terminal for the next contract case.
    """
    scenario.reap("group-1")


def _consume_case() -> ReceiptCase:
    """Build the receipt contract case for consuming pending background completion notifications.

    Returns:
        ``ReceiptCase`` named ``consume_notifications``. Setup gives READY recipient ``run-1`` a pending notification from successful notifying source ``source``.

    Example:
        ``case = _consume_case()`` invokes consumption at the recipient's observed context version and checks the published events and receipt on replay.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Create pending notification context and return the consumption identity.

    Args:
        scenario: Fresh Scenario this builder prepares READY recipient run-1 and its pending completion notification from source.

    Returns:
        Mapping with recipient fence, context id consume-1, the persisted pending notification id and expected context version 1.

    Example:
        The case reads the real inbox notification id before consuming it.
    """
        _recipient_with_pending(scenario)
        from durable_control.persistence import queries

        connection = scenario.connect()
        try:
            pending = queries.pending_notifications(
                connection, recipient_run_id="run-1"
            )
        finally:
            connection.close()
        return {
            "fence": scenario.fence("run-1"),
            "context_submission_id": "consume-1",
            "notification_ids": [pending[0].notification_id],
            "expected_context_version": 1,
        }

    return ReceiptCase(
        name="consume_notifications",
        build=build,
        invoke=lambda s, kw, f: commands.open_consume_notifications(
            s.database,
            _RecordingAppender(),
            fence=kw["fence"],
            context_submission_id=kw["context_submission_id"],
            notification_ids=kw["notification_ids"],
            expected_context_version=kw["expected_context_version"],
            now_us=s.clock.advance(1_000),
            faults=f,
        ),
        submission=lambda kw: commands.ConsumeSubmission(
            fence=kw["fence"],
            context_submission_id=kw["context_submission_id"],
            expected_context_version=kw["expected_context_version"],
            notification_ids=tuple(kw["notification_ids"]),
        ),
        apply=lambda kw, s: {
            **kw,
            "fence": s.fence,
            "context_submission_id": s.context_submission_id,
            "expected_context_version": s.expected_context_version,
            "notification_ids": list(s.notification_ids),
        },
    )


def _complete_a_delegated_member_of_a_published_run(scenario: Scenario) -> Kwargs:
    """Build completion of an ancestor cancellation member after the child controller has already published.

    Args:
        scenario: Fresh Scenario used to create ancestor run-a and owned child run-b.

    Returns:
        Mapping with CompleteMember for run-b under ancestor operation cancel-run-a; setup completed the controller member and published run-b, so this delegated completion must not publish again.

    Example:
        The progress_cancellation case checks that a late delegated member completes without duplicating terminal effects.
    """
    scenario.create_run(RunPlan(run_id="run-a"))
    scenario.create_run(RunPlan(run_id="run-b", owner_run_id="run-a"))
    for request_id, target in (("req-b", "run-b"), ("req-a", "run-a")):
        commands.open_request_cancel(
            scenario.database,
            commands.CancelRequest(
                request_id=request_id,
                requested_by="operator",
                target_run_id=target,
                requested_mode=CancellationMode.FORCE,
                cause_json='{"why": "test"}',
                cancellation_id="cancel-" + target,
            ),
            now_us=scenario.clock.advance(1_000),
        )
    commands.open_progress_cancellation(
        scenario.database,
        commands.CompleteMember(),
        cancellation_id="cancel-run-b",
        run_id="run-b",
        now_us=scenario.clock.advance(1_000),
    )
    return {
        "request": commands.CompleteMember(),
        "cancellation_id": "cancel-run-a",
        "run_id": "run-b",
    }


def _complete_a_notifying_owned_child(scenario: Scenario) -> Kwargs:
    """Build completion of a cancelled child member whose terminal publication will notify its parent.

    Args:
        scenario: Fresh Scenario used to create parent and owned child run-1 with NOTIFY delivery to parent.

    Returns:
        Mapping with CompleteMember for run-1 under cancellation cancel-1 after FORCE cancellation was requested.

    Example:
        The progress_cancellation case completes the child after physical stop and verifies publication notifies parent and releases ownership.
    """
    scenario.create_run(RunPlan(run_id="parent"))
    scenario.create_run(
        RunPlan(
            run_id="run-1",
            owner_run_id="parent",
            completion_delivery=CompletionDelivery.NOTIFY,
            completion_recipient_run_id="parent",
        )
    )
    commands.open_request_cancel(
        scenario.database,
        commands.CancelRequest(
            request_id="req-1",
            requested_by="operator",
            target_run_id="run-1",
            requested_mode=CancellationMode.FORCE,
            cause_json='{"why": "test"}',
            cancellation_id="cancel-1",
        ),
        now_us=scenario.clock.advance(1_000),
    )
    return {
        "request": commands.CompleteMember(),
        "cancellation_id": "cancel-1",
        "run_id": "run-1",
    }


def _progress_completion_case() -> ReceiptCase:
    """Build the receipt contract case for completing a cancellation after child publication.

    Returns:
        ``ReceiptCase`` named ``progress_cancellation``; its baseline includes the delegated child publication that settles an ancestor's member after the controller Run published.

    Example:
        ``case = _progress_completion_case()`` lets the mutation matrix verify the completion evidence and operation identity without reopening the parent's finished execution.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Create the cancellation operation and build its completion-member request.

    Args:
        scenario: Fresh Scenario this builder force-cancels run-1 without an active Attempt before building the completion request.

    Returns:
        Mapping with CompleteMember(), cancellation id cancel-1 and run id run-1.

    Example:
        The progress_cancellation case checks completion evidence against the exact operation identity.
    """
        _cancelled_scope(scenario)
        return {
            "request": commands.CompleteMember(),
            "cancellation_id": "cancel-1",
            "run_id": "run-1",
        }

    return ReceiptCase(
        name="progress_cancellation",
        build=build,
        invoke=lambda s, kw, f: commands.open_progress_cancellation(
            s.database,
            kw["request"],
            cancellation_id=kw["cancellation_id"],
            run_id=kw["run_id"],
            now_us=s.clock.advance(1_000),
            faults=f,
        ),
        submission=lambda kw: commands.CompletionSubmission(
            cancellation_id=kw["cancellation_id"], run_id=kw["run_id"]
        ),
        apply=lambda kw, s: {
            **kw,
            "cancellation_id": s.cancellation_id,
            "run_id": s.run_id,
        },
        variants=(
            Variant(
                "delegated-after-publication",
                _complete_a_delegated_member_of_a_published_run,
            ),
            Variant("notifying-owned-child", _complete_a_notifying_owned_child),
        ),
    )


class _JournalContractPublisher:
    """No-op application port: the matrix exercises command fences and receipts.

    Application row/anchor atomicity is covered separately with a real publisher.
    """

    def journal_head(self, connection, run_id):
        return 0

    def read_journal_checkpoint(self, connection, run_id, reference_json):
        """Reject checkpoint reads: this command-matrix fake owns no checkpoint data."""
        raise AssertionError("command-matrix journal publisher has no checkpoints")

    def publish_journal_batch(self, connection, **kwargs):
        pass


def _journal_case() -> ReceiptCase:
    """Exercise every field of the new RUNNING Worker journal submission."""
    def build(scenario: Scenario) -> Kwargs:
        _running(scenario)
        return {"request": commands.JournalSubmission(scenario.fence("run-1"), 1, "{}")}

    return ReceiptCase(name="append_journal_batch", build=build,
        invoke=lambda s, kw, f: commands.open_append_journal_batch(
            s.database, _JournalContractPublisher(), request=kw["request"],
            now_us=s.clock.advance(1_000), faults=f),
        submission=lambda kw: kw["request"], apply=lambda kw, request: {**kw, "request": request})


RECEIPT_CASES: tuple[ReceiptCase, ...] = (
    _journal_case(),
    _create_run_case(),
    _claim_run_case(),
    _worker_ready_case(),
    _seal_attempt_case(),
    _suspend_case(),
    _settle_wait_case(),
    _cancel_round_case(),
    _reap_case(),
    _terminalize_case(),
    _expire_case(),
    _request_cancel_case(),
    _reconciliation_case(),
    _consume_case(),
    _progress_completion_case(),
)


# --------------------------------------------------------------------------- #
# Monotonic cases
# --------------------------------------------------------------------------- #


def _heartbeat_case() -> MonotonicCase:
    """Build the monotonic-case contract for extending an Attempt lease.

    Returns:
        ``MonotonicCase`` named ``heartbeat_attempt`` whose requests target the same live ``run-1``/``attempt-1`` fence and move lease expiry forward.

    Example:
        ``case = _heartbeat_case()`` declares an increasing expiry as an accepted heartbeat step; an older expiry cannot move the lease backward.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Create a live run-1 Attempt and return its initial lease extension request.

    Args:
        scenario: Fresh Scenario this builder advances to READY run-1 with live attempt-1 before returning its lease fence.

    Returns:
        Mapping with live Worker fence and expiry 20,000,000 microseconds after the current clock.

    Example:
        The sequence extends by 1,000 microseconds, then checks that expiry 1 is NO_CHANGE.
    """
        _running(scenario)
        return {
            "fence": scenario.fence("run-1"),
            "lease_expires_at_us": scenario.clock.now_us() + 20_000_000,
        }

    return MonotonicCase(
        name="heartbeat_attempt",
        build=build,
        invoke=lambda s, kw, f: commands.open_heartbeat_attempt(
            s.database,
            kw["fence"],
            now_us=s.clock.now_us(),
            lease_expires_at_us=kw["lease_expires_at_us"],
            faults=f,
        ),
        steps=(
            Step(
                "extends-further",
                lambda kw: _kw(
                    kw, lease_expires_at_us=kw["lease_expires_at_us"] + 1_000
                ),
                CommandDisposition.APPLIED,
            ),
            Step(
                "extends-nothing",
                lambda kw: _kw(kw, lease_expires_at_us=1),
                CommandDisposition.NO_CHANGE,
            ),
        ),
    )


def _group_stop_case() -> MonotonicCase:
    """Build the monotonic-case contract for tightening an Execution Group stop request.

    Returns:
        ``MonotonicCase`` named ``request_group_stop`` with one weakening request and one earlier-deadline request for the same Group.

    Example:
        ``case = _group_stop_case()`` returns NO_CHANGE for a GRACEFUL request after FORCE was accepted, then APPLIED when the grace deadline tightens from ``2_000_000`` to ``1_000_000``.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Create a live execution and return a FORCE stop request for its Group.

    Args:
        scenario: Fresh Scenario this builder advances to READY run-1 with live attempt-1 in group-1.

    Returns:
        Mapping naming group-1, FORCE, CANCELLATION and grace deadline 2,000,000 microseconds.

    Example:
        The sequence tries a weaker GRACEFUL stop, then tightens the accepted deadline.
    """
        _running(scenario)
        return {
            "execution_group_id": "group-1",
            "desired_stop": DesiredStop.FORCE,
            "stop_reason": StopReason.CANCELLATION,
            "grace_deadline_at_us": 2_000_000,
        }

    return MonotonicCase(
        name="request_group_stop",
        build=build,
        invoke=lambda s, kw, f: commands.open_request_group_stop(
            s.database,
            execution_group_id=kw["execution_group_id"],
            desired_stop=kw["desired_stop"],
            stop_reason=kw["stop_reason"],
            grace_deadline_at_us=kw["grace_deadline_at_us"],
            now_us=s.clock.now_us(),
            faults=f,
        ),
        steps=(
            Step(
                "weaker-intent",
                lambda kw: _kw(
                    kw,
                    desired_stop=DesiredStop.GRACEFUL,
                    grace_deadline_at_us=9_000_000,
                ),
                CommandDisposition.NO_CHANGE,
            ),
            Step(
                "earlier-deadline",
                lambda kw: _kw(kw, grace_deadline_at_us=1_000_000),
                CommandDisposition.APPLIED,
            ),
        ),
    )


def _claim_reaper_case() -> MonotonicCase:
    """Build the monotonic-case contract for taking or renewing the Group reaper lease.

    Returns:
        ``MonotonicCase`` named ``claim_reaper`` with a baseline lease and two later expiry requests for the same owner and Group.

    Example:
        ``case = _claim_reaper_case()`` accepts expiry ``baseline + 1_000`` for ``reaper-1`` and returns NO_CHANGE for expiry ``1`` rather than rolling the lease backward.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Create a live Group and return the initial Reaper lease claim.

    Args:
        scenario: Fresh Scenario this builder advances run-1 to READY and uses its group-1 execution for the reaper claim.

    Returns:
        Mapping with group-1, owner reaper-1 and expiry 10,000,000 microseconds after current clock.

    Example:
        The sequence advances this owner expiry by 1,000 microseconds; a shorter expiry cannot roll it back.
    """
        _running(scenario)
        return {
            "execution_group_id": "group-1",
            "reaper_owner": "reaper-1",
            "lease_expires_at_us": scenario.clock.now_us() + 10_000_000,
        }

    return MonotonicCase(
        name="claim_reaper",
        build=build,
        invoke=lambda s, kw, f: commands.open_claim_reaper(
            s.database,
            execution_group_id=kw["execution_group_id"],
            reaper_owner=kw["reaper_owner"],
            lease_expires_at_us=kw["lease_expires_at_us"],
            now_us=s.clock.now_us(),
            faults=f,
        ),
        steps=(
            Step(
                "renews-further",
                lambda kw: _kw(
                    kw, lease_expires_at_us=kw["lease_expires_at_us"] + 1_000
                ),
                CommandDisposition.APPLIED,
            ),
            Step(
                "renews-nothing",
                lambda kw: _kw(kw, lease_expires_at_us=1),
                CommandDisposition.NO_CHANGE,
            ),
        ),
    )


def _observation_case() -> MonotonicCase:
    """Build the monotonic-case contract for recording physical Group observations.

    Returns:
        ``MonotonicCase`` named ``record_group_observation`` whose later observation requests are ordered by their observation evidence and time.

    Example:
        ``case = _observation_case()`` accepts a newer LIVE sample for ``group-1`` with the same ``containment-group-1`` evidence and returns NO_CHANGE for an identical sample at the same instant.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Create a live execution, take its reaper fence and record a LIVE observation.

    Args:
        scenario: Fresh Scenario this builder advances run-1 to READY, takes group-1 reaper ownership, and moves the clock past the READY observation.

    Returns:
        Mapping with group id, reaper owner/epoch, LIVE, containment-group-1 evidence and injected observation instant.

    Example:
        Identical evidence at the same instant is NO_CHANGE; a later sample advances the record.
    """
        _running(scenario)
        lease = scenario.take_reaper("group-1")
        # The READY handshake already stored a LIVE sample at the current
        # instant; move on so the first call here is a genuinely newer one.
        scenario.clock.advance(1_000)
        return {
            "execution_group_id": "group-1",
            "reaper_owner": lease.reaper_owner,
            "reaper_epoch": lease.reaper_epoch,
            "observation": Observation.LIVE,
            "evidence": live_evidence("containment-group-1"),
            "observed_at_us": scenario.clock.now_us(),
        }

    return MonotonicCase(
        name="record_group_observation",
        build=build,
        invoke=lambda s, kw, f: commands.open_record_group_observation(
            s.database,
            execution_group_id=kw["execution_group_id"],
            reaper_owner=kw["reaper_owner"],
            reaper_epoch=kw["reaper_epoch"],
            observation=kw["observation"],
            evidence=kw["evidence"],
            now_us=kw["observed_at_us"],
            faults=f,
        ),
        steps=(
            Step(
                "same-instant-same-content",
                lambda kw: dict(kw),
                CommandDisposition.NO_CHANGE,
            ),
            Step(
                "newer-sample",
                lambda kw: _kw(kw, observed_at_us=kw["observed_at_us"] + 1_000),
                CommandDisposition.APPLIED,
            ),
        ),
    )



def _blocked_case() -> MonotonicCase:
    """Build the monotonic-case contract for recording cancellation diagnostics while progress is blocked.

    Returns:
        ``MonotonicCase`` named ``progress_cancellation`` with baseline and later diagnostic requests tied to the same cancellation operation and member state.

    Example:
        ``case = _blocked_case()`` checks that repeated blocked reports preserve monotonic operation progress and do not publish terminal completion without the required evidence.
    """

    def build(scenario: Scenario) -> Kwargs:
        """Create parent with a cancelled child member and return its first blocked diagnostic.

    Args:
        scenario: Fresh Scenario this builder creates parent and owned child Runs, starts the child, then force-cancels the parent.

    Returns:
        Mapping with RecordBlocked(retry_at_us=5_000_000), operation cancel-1 and parent Run id parent.

    Example:
        The sequence repeats as NO_CHANGE, advances retry time earlier, then marks human intervention required.
    """
        scenario.create_run(RunPlan(run_id="parent"))
        scenario.create_run(RunPlan(run_id="child", owner_run_id="parent"))
        scenario.claim("child", attempt_id="attempt-c", group_id="group-c")
        scenario.ready("child")
        commands.open_request_cancel(
            scenario.database,
            commands.CancelRequest(
                request_id="req-1",
                requested_by="operator",
                target_run_id="parent",
                requested_mode=CancellationMode.FORCE,
                cause_json='{"why": "test"}',
                cancellation_id="cancel-1",
            ),
            now_us=scenario.clock.advance(1_000),
        )
        return {
            "request": commands.RecordBlocked(retry_at_us=5_000_000),
            "cancellation_id": "cancel-1",
            "run_id": "parent",
        }

    return MonotonicCase(
        name="progress_cancellation.blocked",
        build=build,
        invoke=lambda s, kw, f: commands.open_progress_cancellation(
            s.database,
            kw["request"],
            cancellation_id=kw["cancellation_id"],
            run_id=kw["run_id"],
            now_us=s.clock.advance(1_000),
            faults=f,
        ),
        steps=(
            Step(
                "identical-diagnostics",
                lambda kw: dict(kw),
                CommandDisposition.NO_CHANGE,
            ),
            Step(
                "earlier-retry",
                lambda kw: {
                    **kw,
                    "request": commands.RecordBlocked(retry_at_us=2_000_000),
                },
                CommandDisposition.APPLIED,
            ),
            Step(
                "needs-a-human",
                lambda kw: {
                    **kw,
                    "request": commands.RecordBlocked(
                        retry_at_us=2_000_000, intervention_required=True
                    ),
                },
                CommandDisposition.APPLIED,
            ),
        ),
    )


MONOTONIC_CASES: tuple[MonotonicCase, ...] = (
    _heartbeat_case(),
    _group_stop_case(),
    _claim_reaper_case(),
    _observation_case(),
    _blocked_case(),
)


#: Commands whose replay is decided from the current fact rather than a receipt.
#: The commands the monotonic table covers. A case may name one branch of a
#: command (``"progress_cancellation.blocked"``), so the command itself is the
#: part before the dot.
MONOTONIC_COMMANDS: frozenset[str] = frozenset(
    {case.name.split(".")[0] for case in MONOTONIC_CASES}
)

#: Commands replayed from the disposition their caller's session event names,
#: not from a receipt and not by a monotonic order. Their replay, conflict and
#: identity cases live in ``test_q23_decide_reconciliation`` (Q23 design §5.2).
EVENT_KEYED_COMMANDS: frozenset[str] = frozenset({"decide_reconciliation"})


def case_names(cases: tuple[Any, ...]) -> list[str]:
    """Return pytest parameter ids for an ordered sequence of receipt or monotonic contract cases.

    Args:
        cases: Ordered cases exposing their command or sequence name.

    Returns:
        List of each case.name in input order.

    Example:
        case_names(RECEIPT_CASES) starts with create_run, claim_run, worker_ready and seal_attempt.
    """
    return [case.name for case in cases]


@dataclass(frozen=True, slots=True)
class Mutation:
    """Identify one leaf of a production command content contract to change for a receipt test.

    Attributes:
        case: ReceiptCase whose registered production contract supplies the mutable path.
        path: Dotted content path within that command contract.

    Example:
        Mutation(_create_run_case(), "binding.contract.retry_safety") names a real create_run leaf; label() returns create_run.binding.contract.retry_safety.
    """

    case: ReceiptCase
    path: str

    def label(self) -> str:
        """Return the pytest id for this command and content path.

    Returns:
        String formed as the ReceiptCase command name, a dot, and the dotted content path.

    Example:
        Mutation(_create_run_case(), "binding.contract.retry_safety").label() returns "create_run.binding.contract.retry_safety".
    """
        return f"{self.case.name}.{self.path}"


def all_mutations() -> tuple[Mutation, ...]:
    """Enumerate every mutable content leaf in every receipt command contract.

    Returns:
        Tuple with one Mutation per command/content path, derived from each registered production SubmissionContract and its legal variants.

    Example:
        The first ids are create_run.authorization_ref, create_run.binding.adapter_id, create_run.binding.adapter_version and create_run.binding.contract.cancellation.
    """
    return tuple(
        Mutation(case=case, path=path)
        for case in RECEIPT_CASES
        for path in mutable_paths(case.contract())
    )


def mutation_ids() -> list[str]:
    """Return readable pytest ids for the full content-mutation matrix.

    Returns:
        List of Mutation.label() strings in the same order as all_mutations().

    Example:
        The first ids identify create_run.authorization_ref, create_run.binding.adapter_id and create_run.binding.adapter_version.
    """
    return [mutation.label() for mutation in all_mutations()]


__all__ = [
    "EVENT_KEYED_COMMANDS",
    "MONOTONIC_CASES",
    "MONOTONIC_COMMANDS",
    "MonotonicCase",
    "Step",
    "Mutation",
    "RECEIPT_CASES",
    "ReceiptCase",
    "Variant",
    "all_mutations",
    "case_names",
    "mutation_ids",
]
