"""The MAIN_AGENT and SUBAGENT Execution Adapters.

Both run one Agent attempt through the shared Handler core: a fresh invocation,
or — when the Run holds an accepted checkpoint — an exact resume of the *same*
Agent run with the decision its settled Wait round carries (core model 17.5,
AD09). They never restart a checkpointed Run from a blank context.

Return mapping, MAIN_AGENT (``normalize``; AD01):

===================================== =========================================
Native result (``AgentResult.status``) Outcome
===================================== =========================================
``completed``                         ``Succeeded`` with the Agent result payload
``failed``                            ``Failed`` with the same payload
``max_iterations``                    ``Failed`` — out of budget, still readable
``aborted``                           ``Cancelled`` — the Agent was stopped
``suspended``, tool route             ``Suspended``: checkpoint, one CHILD_RUN
                                      Wait on a Tool child the round creates
``suspended``, human/external route   ``Suspended``: checkpoint, one HUMAN or
                                      EXTERNAL Wait keyed by the suspension
anything else                         ``UnknownNativeResult``
===================================== =========================================

SUBAGENT maps through the shared projection: a structured completion is
``Succeeded``; a missing structured result, an Agent failure, or a suspension
its mode forbids is ``Failed``; an allowed suspension maps as above. An attempt
whose delegation drifted, or that exceeds its TaskBrief timeout, is ``Failed``
with ``task_brief_drift`` / ``input_revision_drift`` / ``run_timeout``.

The suspension's Waits and children are **only requests** here: they become
real — a human request displayable, a Tool child schedulable — when the
Worker's ``suspend_with_waits`` commits them, together with the checkpoint
(W03). The checkpoint also reaches the Agent continuation store in that same
transaction through the registration's ``CheckpointPublisher``.
"""

from __future__ import annotations

import asyncio
import json
import enum
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, Protocol, runtime_checkable

from agent.agent_types import AgentError, AgentResult
from agent.journal import JournalAgent, WorkerJournalSink
from agent.run_state import RunCheckpoint, SuspensionDecision
from agent.journal_checkpoint import checkpoint_reference, is_journal_checkpoint
from agent.subagents.errors import SubAgentError
from agent.suspension_policies import SuspensionWaitRoute, suspension_policy
from durable_control.adapters.contract import (
    AdapterPorts,
    AdapterRejected,
    Cancelled,
    ChildSpec,
    ExecutionContext,
    Failed,
    NormalizedOutcome,
    NotificationInbox,
    OutcomeBody,
    Succeeded,
    Suspended,
    UnknownNativeResult,
    WaitRequest,
)
from durable_control.model.rejection import RejectionReason
from durable_control.model.enums import (
    Acceptance,
    ExecutionReason,
    JoinMode,
    ReconciliationTargetKind,
    RunKind,
    WaitKind,
)
from durable_control.model.evidence import canonical_json, digest_of
from durable_control.model.reconciliation import Reconciliation
from durable_control.ports import EffectTarget
from main_agent.child_reconciliation import child_reconciliation_summaries
from main_agent.builtin_tools.projection import ToolViewCompatibilityError
from main_agent.durable_v2.contracts import (
    AGENT_CONTRACT,
    MAIN_AGENT_ID,
    SUBAGENT_ID,
    TOOL_ID,
    VERSION,
    LEGACY_AGENT_VERSION,
    LEGACY_AGENT_CONTRACT,
    TOOL_VERSION,
    agent_authorization_ref,
    subagent_authorization_ref,
    tool_authorization_ref,
)
from main_agent.persistence.task_dispatch import dispatch_guard
from main_agent.handler_cores.agent_attempt import (
    AgentRunner,
    agent_result_payload,
    run_agent_attempt,
    suspended_checkpoint,
)
from main_agent.durable_v2.agent_recovery import (
    MainAgentRecoveryFailure,
    checkpoint_tool_view_failure,
    guard_recovery,
    guard_recovery_prepare,
)
from main_agent.handler_cores.continuation import (
    external_decision,
    tool_child_input,
    tool_decision,
)
from main_agent.handler_cores.subagent import (
    SubAgentCompleted,
    SubAgentSuspended,
    project_subagent_result,
)

from agent.mailbox import MailboxSource
from agent.mailbox import MailboxControl
from agent.mailbox_tools import bind_mailbox
from main_agent.durable_v2.children import ChildrenWorkerPorts, ChildrenJournalSink


@runtime_checkable
class ChildReconciliationReader(Protocol):
    """Read reconciliation records scoped to the current parent execution."""

    def read_child_reconciliations(self, child_run_id: str) -> tuple[Reconciliation, ...]: ...


class AgentAttemptFactory(Protocol):
    """Reconstructs the Agent (and fresh invocation) for one attempt.

    The durable MainAgent adapter calls this with a chapter Run's fixed
    execution context. Implementations restore the saved prompt and return an
    invocation carrying the Run ID in metadata.

    Example:
        The adapter building ``run-novel7-ch12`` asks its factory for the
        process-local MainAgent and invocation before calling the Runner.
    """

    def build(self, context: ExecutionContext) -> tuple[Any, Any]:
        """Rebuild the process-local Agent and invocation for a Run.

        Args:
            context: Immutable basis for the claimed attempt. Shape:
                ``ExecutionContext``; for chapter 12 it has
                ``run_id="run-novel7-ch12"`` and the original prompt in its
                saved input.

        Returns:
            ``(agent, invocation)``. The invocation uses the recorded prompt
            and includes the same Run ID for durable result correlation.

        Example:
            Building the chapter-12 context returns the MainAgent and an
            invocation whose metadata names ``run-novel7-ch12``; it does not
            allocate a new logical Run.
        """
        ...


@dataclass(frozen=True, slots=True)
class SubAgentAttempt:
    """Runtime inputs needed to execute one isolated delegated Task.

    Attributes:
        agent: Isolated Agent created for the delegated Task. Shape: Agent
            instance; for a chapter research Task, this Agent has only that
            Task's granted Tools.
        invocation: Fresh invocation reconstructed from the saved TaskBrief.
            Shape: ``AgentInvocation``; it carries the child Run ID in
            metadata.
        structured_result: Zero-argument reader for the result collector after
            Runner completion. Shape: ``Callable[[], Any]``; a research Task
            can return its structured findings here.
        execute_mode: Whether the delegated Task was authorized for execute
            mode. Shape: ``bool``; ``False`` for read-only research.
        timeout_seconds: TaskBrief's per-attempt time budget, or ``None`` when
            no timeout is configured. Shape: ``float | None``; an exceeded
            timeout becomes a ``run_timeout`` failure.

    Example:
        A read-mode chapter-research attempt may use ``execute_mode=False`` and
        ``timeout_seconds=45.0``. After it completes,
        ``structured_result()`` returns the collector's findings for the
        parent Task result.

    Args:
        agent: Agent instance; example: the isolated chapter-research Agent
            with its Task-scoped Tool bindings.
        invocation: ``AgentInvocation``; example: invocation metadata carries
            the delegated child Run ID.
        structured_result: ``Callable[[], Any]``; example: reads the
            research collector's entity findings after execution.
        execute_mode: ``bool``; example: ``False`` for read-only research.
        timeout_seconds: ``float | None``; example: ``45.0`` from the saved
            TaskBrief timeout.
    """

    agent: Any
    invocation: Any
    structured_result: Callable[[], Any]
    execute_mode: bool
    timeout_seconds: float | None = None


class SubAgentAttemptFactory(Protocol):
    """Reconstructs the isolated SubAgent for one attempt.

    Example:
        For a delegated chapter-research Run, ``build(context)`` reconstructs
        the exact TaskBrief and returns an isolated Agent attempt. If the
        saved TaskBrief no longer matches, the implementation raises
        ``SubAgentError`` rather than running changed work.
    """

    def build(self, context: ExecutionContext) -> SubAgentAttempt:
        """Rebuild the isolated attempt described by the delegated Run.

        Args:
            context: The immutable child-Run basis, including its saved TaskBrief
                identity and definition digest. Shape: ``ExecutionContext``;
                for example, ``context.run_id`` names the delegated chapter
                research Run.

        Returns:
            A ``SubAgentAttempt`` containing the isolated Agent, its invocation,
            structured-result reader, execution-mode flag, and timeout.

        Example:
            ``attempt = factory.build(context)`` reconstructs the child Run
            from its immutable delegation input; a changed TaskBrief is
            rejected before the Runner starts.
        """
        ...


@dataclass(frozen=True, slots=True)
class PreparedAgent:
    """The immutable snapshot one Agent attempt runs from.

    Attributes:
        context: Immutable basis bound to the claimed attempt. Shape:
            ``ExecutionContext``; for chapter Run ``run-novel7-ch12`` it
            includes that Run ID and its saved input digest.
        resumes: Whether accepted checkpoint and concluded wait-result refs
            are present. Shape: ``bool``; ``True`` means execution consumes
            the selected result and resumes the checkpoint.

    Example:
        A chapter Run starting for the first time has ``resumes=False``. After
        a human decision concludes its wait round, the prepared retry has
        ``resumes=True`` and carries the accepted checkpoint/result refs.

    Args:
        context: ``ExecutionContext``; example: the immutable basis for
            ``run-novel7-ch12`` with its fixed input digest.
        resumes: ``bool``; example: ``False`` on the chapter Run's first
            attempt and ``True`` after its decision round concludes.
    """

    context: ExecutionContext
    resumes: bool
    verification_blocked: bool = False


@dataclass(frozen=True, slots=True)
class SubAgentNative:
    """A SubAgent's local result: the Agent result plus what it produced.

    Attributes:
        result: Agent loop outcome. Shape: ``AgentResult``; for a successful
            research Task its status is ``"completed"``.
        structured: Value captured by the SubAgent's result collector. Shape:
            domain-specific value; a chapter research Task may capture a list
            of candidate entities with evidence.
        execute_mode: Whether this Task ran with execute-mode authority.
            Shape: ``bool``; ``False`` indicates read-only work.

    Example:
        After a read-only chapter research Task succeeds, the value can be
        ``SubAgentNative(result=completed_result, structured=[{"name": "林晚", "evidence": "她推开旧书店的门。"}], execute_mode=False)``.
        The adapter projects both the Agent status and captured findings into
        the durable child Run outcome.

    Args:
        result: ``AgentResult``; example: completed research Agent result.
        structured: ``Any`` captured result; example: the cited candidate
            entity list returned by the Task's result collector.
        execute_mode: ``bool``; example: ``False`` for that read-mode Task.
    """

    result: AgentResult
    structured: Any
    execute_mode: bool


class AgentExecutionRoute(enum.StrEnum):
    """Mutually exclusive Agent entry points; journal recovery is K2's seam."""

    START = "start"
    RESUME = "resume"
    RECOVER_JOURNAL = "recover_journal"


def _journal_route(head: int, checkpoint: Mapping[str, Any] | None) -> AgentExecutionRoute | None:
    if head < 0:
        raise AdapterRejected(RejectionReason.CHECKPOINT_MISMATCH, "journal sequence cannot be negative")
    if checkpoint is None:
        return AgentExecutionRoute.RECOVER_JOURNAL if head else None
    if not is_journal_checkpoint(checkpoint):
        return AgentExecutionRoute.RECOVER_JOURNAL if head else None
    seq = int(checkpoint["seq"])
    if seq <= 0 or head < seq:
        raise AdapterRejected(RejectionReason.CHECKPOINT_MISMATCH, "journal is behind the referenced checkpoint")
    return AgentExecutionRoute.RECOVER_JOURNAL if head > seq else None


class _AgentAdapterBase:
    """Shared ``prepare``, resume and suspension mapping of both Agent Adapters.

    Example:
        ``MainAgentAdapter`` and ``SubAgentAdapter`` share the same checks:
        input digest and authorization must match the claimed Run, and a
        checkpoint can be resumed only with a concluded wait result.
    """

    adapter_version = VERSION
    contract = AGENT_CONTRACT
    transport_retry_limit = 0

    def _configure_version(self, version: str) -> None:
        if version not in {VERSION, LEGACY_AGENT_VERSION}:
            raise ValueError("unsupported Agent contract version")
        self.adapter_version = version
        self.contract = LEGACY_AGENT_CONTRACT if version == LEGACY_AGENT_VERSION else AGENT_CONTRACT

    def _prepare(self, context: ExecutionContext, expected_authorization: str) -> PreparedAgent:
        """Verify the fixed basis before T2.

        Args:
            context: Claimed Run's immutable execution basis. Shape:
                ``ExecutionContext``; the chapter-12 attempt carries its fixed
                input JSON and digest.
            expected_authorization: Authorization reference recomputed for
                this Run's session/turn or delegated TaskBrief. Shape: ``str``;
                for example, ``agent_authorization_ref("session-novel7",
                "turn-novel7-12")`` for a MainAgent Run.

        Returns:
            ``PreparedAgent(context=context, resumes=bool)``. ``resumes`` is
            true only when both the accepted checkpoint and concluded round
            result are available.

        Raises:
            AdapterRejected: If the input or authorization does not match, or a
            checkpoint is present without the round result that resumes it.

        Example:
            Preparing the chapter Run with the matching input digest and
            authorization returns ``resumes=False`` on its first attempt. If
            its checkpoint exists without a wait result, preparation raises
                ``AdapterRejected`` with reason
                ``RejectionReason.CHECKPOINT_MISMATCH``.
        """
        if digest_of(context.input_json) != context.input_digest:
            raise AdapterRejected(RejectionReason.INPUT_DIGEST_MISMATCH, "input does not match its digest")
        if context.authorization_ref != expected_authorization:
            raise AdapterRejected(RejectionReason.AUTHORIZATION_MISMATCH, "authorization does not match the Run's delegation")
        resumes = context.checkpoint_ref is not None
        if resumes and context.wait_result_ref is None and context.execution_reason is not ExecutionReason.RECOVERY_RETRY:
            raise AdapterRejected(RejectionReason.CHECKPOINT_MISMATCH, "a checkpoint without a concluded round cannot be resumed")
        return PreparedAgent(context=context, resumes=resumes)

    def execution_route(self, prepared: PreparedAgent, ports: AdapterPorts) -> AgentExecutionRoute:
        """Select a continuation before consuming decisions or producing effects.

        Recovery retries compare journal position even if their immediate source
        died before T2: an earlier retry may already have consumed the approval.
        An embedded legacy checkpoint has no comparable seq; any journal wins.

        Raises:
            AdapterRejected: Missing journal authority after T2, damaged sequence,
                or a checkpoint without the concluded decision it still needs.
        """
        context = prepared.context
        if context.execution_reason is ExecutionReason.RECOVERY_RETRY:
            if isinstance(ports, WorkerJournalSink) and ports.journal_enabled:
                head = ports.journal_head()
                checkpoint_json = ports.read_result(context.checkpoint_ref) if context.checkpoint_ref else None
                if checkpoint_json is not None:
                    self.validate_checkpoint(context, checkpoint_json)
                payload = json.loads(checkpoint_json) if checkpoint_json is not None else None
                route = _journal_route(head, payload)
                if route is not None:
                    return route
                if payload is None and context.source_attempt_started_at_us is not None:
                    return AgentExecutionRoute.RECOVER_JOURNAL
            elif context.source_attempt_started_at_us is not None:
                raise AdapterRejected(RejectionReason.PRECONDITION_NOT_MET,
                    "journal recovery requires the trusted Run journal reader; old approvals cannot be replayed")
        if prepared.resumes:
            if context.wait_result_ref is None:
                raise AdapterRejected(RejectionReason.CHECKPOINT_MISMATCH, "checkpoint requires a concluded wait result")
            return AgentExecutionRoute.RESUME
        return AgentExecutionRoute.START

    def validate_checkpoint(self, context: ExecutionContext, checkpoint_json: str) -> None:
        """Refuse a checkpoint that is not this Run's (``CheckpointResumption``).

        Args:
            context: Run whose attempt is resuming. Shape: ``ExecutionContext``;
                for example, ``context.run_id == "run-novel7-ch12"``.
            checkpoint_json: Serialized accepted ``RunCheckpoint``. Shape:
                JSON string; for this Run it contains
                a JSON object whose ``run_id`` is
                ``"run-novel7-ch12"``.

        Raises:
            AdapterRejected: If it belongs to another run.

        Returns:
            ``None`` when the checkpoint's ``run_id`` matches the execution
            context.

        Example:
            A chapter-12 checkpoint with ``run_id="run-novel7-ch12"`` passes;
            a checkpoint naming ``run-novel7-ch11`` raises
            ``AdapterRejected`` with reason
            ``RejectionReason.CHECKPOINT_MISMATCH``.
        """
        if json.loads(checkpoint_json).get("run_id") != context.run_id:
            raise AdapterRejected(RejectionReason.CHECKPOINT_MISMATCH, "checkpoint belongs to another Agent run")

    def _decision(self, prepared: PreparedAgent, ports: AdapterPorts) -> SuspensionDecision:
        """Build the resume decision from the accepted checkpoint and its round.

        Args:
            prepared: Snapshot whose context has checkpoint and wait-result
                refs. Shape: ``PreparedAgent``; for example,
                ``prepared.resumes is True`` after the decision round concludes.
            ports: Restricted result-reader ports. Shape: ``AdapterPorts``;
                they resolve the checkpoint, concluded round, and selected
                result refs saved by durable control.

        Returns:
            Version-bound ``SuspensionDecision`` built from exactly one
            selected result. A human approval round becomes an external
            decision; a Tool child result becomes a Tool decision.

        Raises:
            AdapterRejected: If the round does not select exactly one answer.

        Example:
            If the concluded round selects one approval result, the decision
            resumes that chapter checkpoint with the selected approval. Zero
            or multiple selected refs raise ``AdapterRejected``.
        """
        context = prepared.context
        assert context.checkpoint_ref is not None and context.wait_result_ref is not None
        checkpoint_json = ports.read_result(context.checkpoint_ref)
        self.validate_checkpoint(context, checkpoint_json)
        if is_journal_checkpoint(json.loads(checkpoint_json)):
            if not isinstance(ports, WorkerJournalSink) or not ports.journal_enabled:
                raise AdapterRejected(RejectionReason.CHECKPOINT_MISMATCH, "journal reader is unavailable")
            checkpoint_json = ports.read_journal_checkpoint(checkpoint_json)
        checkpoint = RunCheckpoint.from_dict(json.loads(checkpoint_json))
        selected = json.loads(ports.read_result(context.wait_result_ref)).get(
            "selected_result_refs"
        ) or []
        if len(selected) != 1:
            raise AdapterRejected(RejectionReason.PRECONDITION_NOT_MET, "the concluded round does not carry exactly one answer")
        answer = json.loads(ports.read_result(str(selected[0])))
        route = suspension_policy(checkpoint.suspension.kind).wait_route
        if route is SuspensionWaitRoute.CHILD_RUN:
            receipt = checkpoint.current_tool_call.get("prepared_tool")
            return tool_decision(checkpoint, _child_tool_result(answer, ports, receipt=receipt))
        return external_decision(checkpoint, answer)


def agent_suspension(result: AgentResult, run_id: str) -> Suspended:
    """Map a suspended Agent result to a suspension request.

    Args:
        result: Agent result whose status is ``"suspended"`` and whose
            checkpoint contains the pending approval or Tool call. Shape:
            ``AgentResult``.
        run_id: Durable Run that owns the checkpoint. Shape: ``str``; for
            chapter 12, ``"run-novel7-ch12"``.

    Returns:
        ``Suspended`` containing the serialized checkpoint and one Wait. For a
        Tool suspension it also includes a deterministic TOOL child Run whose
        ID derives from the parent Run and normalized Tool input.

    Example:
        If chapter Run ``run-novel7-ch12`` pauses for a human decision,
        ``agent_suspension(result, "run-novel7-ch12")`` creates one HUMAN Wait
        named from that Run and the checkpoint suspension ID. A pending Tool
        call instead produces a CHILD_RUN Wait and a TOOL child.
    """
    checkpoint = suspended_checkpoint(result)
    stored = (checkpoint_reference(checkpoint, int(result.output["journal_seq"]))
              if "journal_seq" in result.output else checkpoint.to_dict())
    body = OutcomeBody(canonical_json(stored))
    if 'journal_batch' in result.output:
        stored = {**stored, '_pending_journal': result.output['journal_batch']}
        body = OutcomeBody(canonical_json(stored))
    route = suspension_policy(checkpoint.suspension.kind).wait_route
    if route is SuspensionWaitRoute.CHILD_RUN:
        child_input = {**tool_child_input(checkpoint), "parent_run_id": run_id}
        child_run_id = f"{run_id}:tool:{digest_of(canonical_json(child_input))[:24]}"
        return Suspended(
            checkpoint=body,
            join_mode=JoinMode.ALL,
            acceptance=Acceptance.ANY_RESULT,
            waits=(
                WaitRequest(
                    wait_id=f"{child_run_id}:wait",
                    participant_key="tool",
                    kind=WaitKind.CHILD_RUN,
                    target_run_id=child_run_id,
                ),
            ),
            children=(
                ChildSpec(
                    run_id=child_run_id,
                    kind=RunKind.TOOL,
                    adapter_id=TOOL_ID,
                    adapter_version=TOOL_VERSION,
                    input_json=canonical_json(child_input),
                    authorization_ref=tool_authorization_ref(child_input["prepared_tool"]),
                ),
            ),
        )
    kind = WaitKind.HUMAN if route is SuspensionWaitRoute.HUMAN else WaitKind.EXTERNAL
    suspension = checkpoint.suspension
    return Suspended(
        checkpoint=body,
        join_mode=JoinMode.ALL,
        acceptance=Acceptance.ANY_RESULT,
        waits=(
            WaitRequest(
                wait_id=f"{run_id}:{suspension.suspension_id}",
                participant_key="decision",
                kind=kind,
                condition_json=canonical_json(
                    {
                        "checkpoint_id": checkpoint.checkpoint_id,
                        "checkpoint_version": checkpoint.version,
                        "checkpoint_digest": checkpoint.digest,
                        "subject_digest": suspension.subject_digest,
                        **({'kind': 'children_active', 'children': list(suspension.payload['children'])}
                           if suspension.kind == 'children_active' else {}),
                        **({'request_id': suspension.suspension_id,
                            'allowed': list(suspension.allowed_decisions)}
                           if suspension.kind == 'agent_decision' else {}),
                        **({'kind': 'user_question', 'request_id': suspension.suspension_id,
                            **suspension.payload} if suspension.kind == 'user_question' else {}),
                    }
                ),
            ),
        ),
    )


class MainAgentAdapter(_AgentAdapterBase):
    """Runs one MainAgent attempt.

    Args:
        factory: Rebuilds the process-local MainAgent and invocation for the
            claimed Run. Shape: ``AgentAttemptFactory``.
        runner: Executes or resumes the invocation loop. Shape: ``AgentRunner``.

    Example:
        The durable registry uses this Adapter for a MainAgent Run; a claimed
        chapter Run is prepared, executed, then normalized to a succeeded,
        failed, cancelled, or suspended durable outcome.
    """

    kind = RunKind.MAIN_AGENT
    adapter_id = MAIN_AGENT_ID

    def __init__(self, factory: AgentAttemptFactory, runner: AgentRunner, *, adapter_version: str = VERSION) -> None:
        """Bind the Adapter to its business dependencies.

        Args:
            factory: Rebuilds the Agent and invocation from the durable Run.
                Shape: ``AgentAttemptFactory``.
            runner: Runs the invocation and returns its terminal/suspended
                ``AgentResult``. Shape: ``AgentRunner``.

        Returns:
            ``None``; the Adapter retains these ports for its prepare/execute
            lifecycle.

        Example:
            Production registration supplies the MainAgent attempt factory and
            shared Runner used by chapter Runs.

        The Adapter stores these ports; no Run transition occurs until the
        durable worker calls ``prepare`` and ``execute``.
        """
        self._factory = factory
        self._runner = runner
        self._configure_version(adapter_version)

    @guard_recovery_prepare
    def prepare(self, context: ExecutionContext) -> PreparedAgent:
        """Verify identity, authorization and resume material.

        Args:
            context: Claimed MainAgent Run basis. Shape: ``ExecutionContext``;
                its session and turn identify the expected authorization ref.

        Returns:
            Prepared snapshot for the same Run, with ``resumes`` set according
            to whether it carries both checkpoint and concluded wait result.

        Example:
            Preparing the first attempt of ``run-novel7-ch12`` validates its
            immutable input digest and session/turn authorization, then returns
                a prepared snapshot whose ``resumes`` field is ``False``.
        """
        return self._prepare(context, agent_authorization_ref(context.session_id, context.turn_id))

    @guard_recovery
    async def execute(self, prepared: PreparedAgent, ports: AdapterPorts) -> AgentResult | MainAgentRecoveryFailure:
        """Consume pending completions, then start or resume the Agent.

        Args:
            prepared: Snapshot returned by ``prepare``. Shape:
                ``PreparedAgent``; ``resumes=True`` means a selected wait result
                will be applied to the saved checkpoint.
            ports: Restricted ports for reading selected results and consuming
                pending notifications. Shape: ``AdapterPorts``.

        Returns:
            Agent loop result. A completed chapter invocation returns status
            ``"completed"``; a pending approval or Tool call returns
            ``"suspended"`` with its checkpoint.

        Example:
            ``result = await adapter.execute(prepared, ports)`` runs the saved
            chapter prompt on its first attempt; on a resumed attempt it reads
            the concluded round and calls Runner resume with that decision.
        """
        token = dispatch_guard.set(getattr(ports, "validate_dispatch", None))
        try:
            route = self.execution_route(prepared, ports)
            if isinstance(ports, NotificationInbox) and not (isinstance(ports, WorkerJournalSink) and ports.journal_enabled):
                ports.consume_pending_notifications()
            decision = self._decision(prepared, ports) if route is AgentExecutionRoute.RESUME else None
            agent, invocation = self._factory.build(prepared.context)
            _bind_journal(agent, ports)
            if route is AgentExecutionRoute.RECOVER_JOURNAL:
                return await self._runner.recover(agent, prepared.context.run_id, verbose=False, persist_suspension=False)
            return await run_agent_attempt(
                self._runner,
                agent,
                run_id=prepared.context.run_id,
                invocation=None if decision is not None else invocation,
                decision=decision,
            )
        except ToolViewCompatibilityError as error:
            return checkpoint_tool_view_failure(
                prepared.context,
                cause_type=type(error).__name__,
                runner=self._runner,
                journal_enabled=isinstance(ports, WorkerJournalSink) and ports.journal_enabled,
            )
        finally:
            dispatch_guard.reset(token)

    def normalize(self, native: Any) -> NormalizedOutcome:
        """Map an Agent result (table in the module doc).

        Args:
            native: Value returned by ``execute``. Shape: ``AgentResult``;
                for example, a completed chapter attempt has
                ``native.status == "completed"``.

        Returns:
            ``Succeeded``, ``Failed``, ``Cancelled``, or ``Suspended``. A
            suspended approval is encoded as one Wait; a completed Agent
            result is encoded as a JSON ``OutcomeBody``.

        Raises:
            UnknownNativeResult: For anything outside the union.

        Example:
            ``adapter.normalize(completed_result)`` returns ``Succeeded``;
            ``adapter.normalize(suspended_result)`` returns ``Suspended`` with
            the checkpoint and its continuation Wait.
        """
        if isinstance(native, MainAgentRecoveryFailure):
            return Failed(
                OutcomeBody(canonical_json(agent_result_payload(native.result))),
                native.uncertain_effect,
            )
        if isinstance(native, Failed):
            return native
        if not isinstance(native, AgentResult):
            raise UnknownNativeResult(f"{type(native).__name__} is not an AgentResult")
        if native.status == "max_iterations" and native.error is None:
            native = replace(
                native,
                error=AgentError(
                    "max_iterations",
                    "主 Agent 已达到本次执行的步数上限。",
                    phase="react",
                ),
            )
        if native.status == "suspended":
            return agent_suspension(native, _run_of(native))
        body = OutcomeBody(canonical_json(agent_result_payload(native)))
        if native.status == "completed":
            return Succeeded(body)
        if native.status in ("failed", "max_iterations"):
            return Failed(body)
        if native.status == "aborted":
            return Cancelled("agent was stopped")
        raise UnknownNativeResult(f"agent status {native.status!r}")


class SubAgentAdapter(_AgentAdapterBase):
    """Runs one delegated SubAgent attempt.

    Args:
        factory: Rebuilds an isolated SubAgent from the delegated Run's saved
            TaskBrief. Shape: ``SubAgentAttemptFactory``.
        runner: Executes or resumes the isolated invocation. Shape:
            ``AgentRunner``.

    Example:
        The durable registry selects this Adapter for a delegated Task Run. A
        read-mode chapter research Task executes in isolation, then its
        structured findings are projected into the child Run outcome.
    """

    kind = RunKind.SUBAGENT
    adapter_id = SUBAGENT_ID

    def __init__(self, factory: SubAgentAttemptFactory, runner: AgentRunner, *, adapter_version: str = VERSION) -> None:
        """Bind the Adapter to its business dependencies.

        Args:
            factory: Rebuilds the isolated Agent and saved TaskBrief invocation.
                Shape: ``SubAgentAttemptFactory``.
            runner: Runs that invocation and returns its Agent result. Shape:
                ``AgentRunner``.

        Returns:
            ``None``; the Adapter retains these ports for delegated attempts.

        Example:
            The registry supplies the SubAgent attempt builder and shared
            Runner for chapter-research Tasks.

        The Adapter retains these ports; durable Run state remains owned by
        the control plane.
        """
        self._factory = factory
        self._runner = runner
        self._configure_version(adapter_version)

    @guard_recovery_prepare
    def prepare(self, context: ExecutionContext) -> PreparedAgent:
        """Verify the delegated brief and resume material.

        Args:
            context: Claimed delegated Run basis. Shape: ``ExecutionContext``;
                its input JSON must contain the saved ``task_brief`` mapping.

        Returns:
            Prepared snapshot after validating that the TaskBrief exists and
            that input digest, delegated authorization, and resume refs match.

        Raises:
            AdapterRejected: If the input carries no TaskBrief.

        Example:
            A delegated chapter-research Run with a mapping-valued
            ``task_brief`` returns its prepared snapshot; missing or malformed
            TaskBrief input raises ``AdapterRejected`` with reason
            ``RejectionReason.INPUT_MALFORMED``.
        """
        brief = json.loads(context.input_json).get("task_brief")
        if not isinstance(brief, Mapping):
            raise AdapterRejected(RejectionReason.INPUT_MALFORMED, "SubAgent input carries no TaskBrief")
        return self._prepare(context, subagent_authorization_ref(brief))

    @guard_recovery
    async def execute(self, prepared: PreparedAgent, ports: AdapterPorts) -> SubAgentNative:
        """Start or resume the SubAgent and capture its structured result.

        Args:
            prepared: Snapshot returned by ``prepare``. Shape:
                ``PreparedAgent``; it identifies the child Run and whether
                this is a checkpoint continuation.
            ports: Restricted result-reader ports for continuation decisions.
                Shape: ``AdapterPorts``.

        Returns:
            ``SubAgentNative`` pairing Agent status with captured structured
            findings and execute-mode. A timeout becomes a failed result with
            error code ``"run_timeout"`` and no structured value.

        Example:
            If the chapter research Task completes within its TaskBrief timeout,
            ``native.structured`` contains collector output. If it exceeds the
            timeout, ``native.result.error.code`` is ``"run_timeout"``.
        """
        route = self.execution_route(prepared, ports)
        decision = self._decision(prepared, ports) if route is AgentExecutionRoute.RESUME else None
        try:
            attempt = self._factory.build(prepared.context)
        except SubAgentError as error:
            # The delegation drifted since it was made: the attempt's business
            # failure, carrying the drift's code, exactly as before.
            drifted = AgentResult("failed", error=AgentError(error.code, error.message))
            return SubAgentNative(drifted, None, False)
        _bind_journal(attempt.agent, ports)
        if route is AgentExecutionRoute.RECOVER_JOURNAL:
            result = await asyncio.wait_for(self._runner.recover(attempt.agent, prepared.context.run_id,
                verbose=False, persist_suspension=False), timeout=attempt.timeout_seconds)
            return SubAgentNative(result, attempt.structured_result(), attempt.execute_mode)
        running = run_agent_attempt(
            self._runner,
            attempt.agent,
            run_id=prepared.context.run_id,
            invocation=None if decision is not None else attempt.invocation,
            decision=decision,
        )
        try:
            result = await asyncio.wait_for(running, timeout=attempt.timeout_seconds)
        except asyncio.TimeoutError:
            timed_out = AgentResult(
                "failed", error=AgentError("run_timeout", "SubAgent exceeded TaskBrief timeout")
            )
            return SubAgentNative(timed_out, None, attempt.execute_mode)
        return SubAgentNative(result, attempt.structured_result(), attempt.execute_mode)

    def normalize(self, native: Any) -> NormalizedOutcome:
        """Map a SubAgent result through the shared projection.

        Args:
            native: Value returned by ``execute``. Shape: ``SubAgentNative``;
                it carries Agent status, structured result, and execute mode.

        Returns:
            ``Succeeded``, ``Failed``, or ``Suspended`` according to the
            shared SubAgent projection. Read-mode results are normalized as
            findings; execute-mode results retain their mutation report.

        Raises:
            UnknownNativeResult: For anything but a :class:`SubAgentNative`.

        Example:
            Normalizing a completed read-mode chapter research attempt returns
            ``Succeeded`` containing its structured findings; an Agent failure
            returns ``Failed`` with the projected error.
        """
        if isinstance(native, Failed):
            return native
        if not isinstance(native, SubAgentNative):
            raise UnknownNativeResult(f"{type(native).__name__} is not a SubAgent result")
        projection = project_subagent_result(
            native.result, native.structured, execute_mode=native.execute_mode
        )
        if isinstance(projection, SubAgentSuspended):
            return agent_suspension(projection.result, projection.checkpoint.run_id)
        if isinstance(projection, SubAgentCompleted):
            return Succeeded(OutcomeBody(canonical_json(projection.payload)))
        return Failed(OutcomeBody(canonical_json(projection.error)))


def agent_effect_target(input_json: str) -> EffectTarget:
    """Name what a lost Agent execution may have affected (ruling Q12).

    Args:
        input_json: Serialized immutable Agent Run input. Shape: JSON string;
            for example it contains
            ``{"invocation_id": "invoke-novel7-ch12", "prompt": "抽取第12章中的新人物"}``.

    Returns:
        An external-resource ``EffectTarget`` whose identity JSON records the
        input's ``invocation_id`` and optional ``task_brief``. Tool side
        effects remain represented by their own targets.

    Example:
        For the saved chapter invocation above, the target identity contains
        ``{"invocation_id": "invoke-novel7-ch12", "task_brief": null}``,
        allowing reconciliation to identify which Agent execution may have
        been lost.
    """
    value = json.loads(input_json)
    return EffectTarget(
        target_kind=ReconciliationTargetKind.EXTERNAL_RESOURCE,
        identity_json=canonical_json(
            {"invocation_id": value.get("invocation_id"), "task_brief": value.get("task_brief")}
        ),
    )


def _bind_journal(agent: Any, ports: Any) -> None:
    """Bind the registration's fenced journal before starting or restoring a Run.

    Built-in production MainAgent/SubAgent registrations supply this capability.
    Only JournalAgent hosts own the generic ReAct state being journaled; other
    native Agent implementations and read-only adapter ports are left untouched.
    """
    if isinstance(ports, MailboxSource) and isinstance(ports, WorkerJournalSink) and ports.journal_enabled:
        ports.read_mailbox()  # Attempt-start preview; commit waits for the safe point.
    if not isinstance(ports, WorkerJournalSink) or not ports.journal_enabled:
        return
    if isinstance(agent, JournalAgent):
        if isinstance(ports, MailboxControl):
            bind_mailbox(agent, ports)
        sink = (ChildrenJournalSink(ports)
                if isinstance(ports, ChildrenWorkerPorts) and ports.children_enabled else ports)
        agent.bind_run_journal(sink, ports.journal_head())


def _child_tool_result(answer: Mapping[str, Any], ports: AdapterPorts, *, receipt: Any = None) -> Mapping[str, Any]:
    """Add actionable reconciliations from the exact child in the settled Wait."""
    result = _tool_result(answer, ports)
    child_run_id = answer.get("run_id")
    if not isinstance(child_run_id, str) or not isinstance(ports, ChildReconciliationReader):
        summaries = ()
    else:
        run = SimpleNamespace(kind="TOOL", input_json={"prepared_tool": receipt}) if receipt else None
        summaries = tuple(child_reconciliation_summaries(
            ports.read_child_reconciliations(child_run_id), run=run,
        ))
    if summaries:
        existing = tuple(item for item in (result.get("reconciliations") or ()) if isinstance(item, Mapping))
        result = {**result, "reconciliations": [*existing, *summaries]}
    data = result.get("data")
    if (
        result.get("error_code") in {"tool_effect_unknown", "tool_outcome_unknown"}
        or isinstance(data, Mapping)
        and data.get("effect_state") == "unknown"
    ):
        enriched = dict(data) if isinstance(data, Mapping) else {}
        context = receipt.get("context") if isinstance(receipt, Mapping) else None
        if not isinstance(context, Mapping):
            context = {}
        identity = {
            "run_id": str(context.get("run_id") or child_run_id),
            "child_run_id": str(child_run_id or ""),
            "tool_call_id": str(context.get("tool_call_id") or ""),
            "tool_name": str(
                receipt.get("tool_name") if isinstance(receipt, Mapping) else ""
            ),
        }
        enriched.update({key: value for key, value in identity.items() if value})
        if result.get("reconciliations"):
            enriched["reconciliations"] = list(result["reconciliations"])
        result = {**result, "data": enriched}
    return result


def _tool_result(answer: Mapping[str, Any], ports: AdapterPorts) -> Mapping[str, Any]:
    """Return the Tool result a settled Tool child left.

        A Tool child that ended without a result — lost with an unconfirmable
        effect, or cancelled — hands the Agent a typed failure rather than being
        run again (R17). A Tool child refused before its Handler gate for a
        Run-scoped reason (``PREPARE_REFUSED``) left a structured refusal; the
        Agent gets it as a failed Tool result with ``error_code = prepare_refused``
        (AD04 as revised).

    Args:
        answer: Settled Tool child's terminal body. Shape:
            ``{"verdict": str, "result_ref": str | None}``; a successful child
            names the stored result body by ``result_ref``.
        ports: Restricted result-reader ports. Shape: ``AdapterPorts``; used
            only to read the named child result.

    Returns:
        Tool result payload. A failed child without a result reference becomes
        ``status="failed"`` with ``error_code="tool_effect_unknown"`` and an
        ``effect_state="unknown"`` data marker; an explicitly cancelled child
        remains ``status="cancelled"``. A stored body is returned unless it is
        a typed refusal, which is projected as a failed Tool result.

    Example:
        A settled child with ``{"verdict": "SUCCEEDED", "result_ref": "body-tool-17"}``
        returns the JSON body stored at ``body-tool-17``. If the child ended
        without ``result_ref``, the parent receives ``tool_effect_unknown``
        and the Tool is not re-run blindly.
    """
    reference = answer.get("result_ref")
    if reference is None:
        verdict = str(answer.get("verdict") or "UNKNOWN")
        if verdict.upper() == "CANCELLED":
            return {
                "status": "cancelled",
                "error_code": "durable_tool_cancelled",
                "message": "宿主已取消工具运行，期间没有发布工具结果。",
                "data": {
                    "status": "cancelled",
                    "effect_state": "cancelled",
                    "reason": "宿主主动取消了执行。",
                    "run_id": str(answer.get("run_id") or ""),
                },
            }
        return {
            "status": "failed",
            "error_code": "tool_effect_unknown",
            "message": "工具运行中断，原操作可能已经生效。请先检查目标，再决定是否重试。",
            "data": {
                "status": "effect_unknown",
                "effect_state": "unknown",
                "reason": "工具运行结束时没有可核实的结果。",
                "run_id": str(answer.get("run_id") or ""),
                "verdict": verdict,
            },
        }
    body = json.loads(ports.read_result(str(reference)))
    if isinstance(body, Mapping) and body.get("kind") == "prepare_refused":
        return {
            "status": "failed",
            "error_code": "prepare_refused",
            "message": f"Tool Run was refused before execution: {body.get('reason')}",
            "data": dict(body),
        }
    if isinstance(body, Mapping) and body.get("kind") == "remote_stop_unconfirmed":
        return {
            "status": "failed",
            "error_code": "remote_stop_unconfirmed",
            "message": "远端可能仍在运行；系统不会重发，请勿以相同请求重试",
            "data": dict(body),
        }
    return body


def _run_of(result: AgentResult) -> str:
    """Return the run id a suspended result's checkpoint names.

    Args:
        result: Suspended Agent result containing a checkpoint. Shape:
            ``AgentResult``; its checkpoint carries the owning Run ID.

    Returns:
        Run ID stored in the suspended checkpoint, such as
        ``"run-novel7-ch12"``.

    Example:
        When a chapter-12 approval suspends, ``_run_of(result)`` returns
        ``"run-novel7-ch12"``; normalization uses that same ID to create its
        continuation Wait.
    """
    return suspended_checkpoint(result).run_id
