"""Required SubAgent control backend for MainAgent builtin tools."""

from __future__ import annotations
import inspect
from collections.abc import Awaitable

from main_agent.approval_preview import ApprovalPreviewPort

import json
from typing import Callable, Protocol

from agent.execution import ExecutionPolicyError
from main_agent.acceptance import CandidateEnvelope
from main_agent.builtin_tools.control import ControlContext
from main_agent.events import EventType
from main_agent.models import TaskStatus
from main_agent.session_store import SessionStore


class CandidateProjection(Protocol):
    """Optional host check/projection, synchronously or asynchronously evaluated."""

    def __call__(self, task_id: str) -> dict | Awaitable[dict]: ...


class SubAgentControlPort(Protocol):
    """Host-owned interface for durable SubAgent lifecycle operations.

    Every method is keyed by the child Agent Run ID after spawn. Implementations persist results; these calls do not directly accept the parent Task, whose acceptance remains in the control backend.

    Example:
        For child ``run-outline-50``, ``await port.wait(agent_run_id="run-outline-50", timeout_ms=5000)`` returns its public Run projection with ``wait_status="timeout"`` if it remains active; callers use that ID for ``stop`` and ``result``."""
    async def spawn(
        self,
        *,
        task_id: str,
        definition_id: str,
        parent_agent_run_id: str | None = None,
    ) -> dict:
        """Create or idempotently replay a delegated child Run for a durable ready Task.

        Args:
            task_id: Existing Task ID in the target session.
            definition_id: Registered SubAgent definition that governs mode and allowed capabilities.
            parent_agent_run_id: Optional parent Run identity stored as child provenance.

        Returns:
            Public child Run projection including ``agent_run_id``, ``task_id``, definition identity, public status, and acceptance state.

        Example:
            Spawning ``task-outline-50`` with the ``outline-check`` definition returns the durable child Run ID used by later ``wait`` and ``result`` calls."""
        ...

    async def send(self, *, agent_run_id: str, message: str) -> dict:
        """Send a follow-up instruction to a resumable EXECUTE-mode child Run.

        Args:
            agent_run_id: Existing child Run ID.
            message: Non-empty follow-up instruction text.

        Returns:
            Current public Run projection with a host-resume message status; it does not imply the child has completed the new instruction.

        Example:
            Sending ``"Check the ch.00050 outline's brass-key reveal."`` to the execute child returns its Run projection with ``message_status="resumed_by_host"``."""
        ...

    async def wait(self, *, agent_run_id: str, timeout_ms: int) -> dict:
        """Wait for the child to reach a boundary, bounded by the caller's timeout.

        Args:
            agent_run_id: Existing child Run ID.
            timeout_ms: Positive caller wait bound in milliseconds.

        Returns:
            Current public Run projection with ``wait_status`` set to ``"ready"`` when a boundary is observed or ``"timeout"`` when the deadline expires.

        Example:
            For ``run-outline-50`` still running after five seconds, ``await port.wait(agent_run_id="run-outline-50", timeout_ms=5000)`` returns that Run projection with ``wait_status="timeout"``."""
        ...

    async def stop(self, *, agent_run_id: str) -> dict:
        """Request cancellation of a child Run and the work it owns.

        Args:
            agent_run_id: Existing child Run ID to cancel.

        Returns:
            Public Run projection after the cancellation request; status may still be cancelling until a Worker reaches terminal state.

        Example:
            ``await port.stop(agent_run_id="run-outline-50")`` returns the child projection after requesting cancellation; a still-running Worker may report ``status="cancelling"``."""
        ...

    async def result(self, *, agent_run_id: str) -> dict:
        """Read the child's current public projection with any available terminal result fields.

        Args:
            agent_run_id: Existing child Run ID.

        Returns:
            Projection with identity/status/acceptance fields and, when available, ``result`` or ``error``; a pending child may instead expose checkpoint/wait metadata.

        Example:
            After ``run-outline-50`` submits its outline review, ``await port.result(agent_run_id="run-outline-50")`` returns its ``candidate_ready`` projection and findings; Task acceptance remains separate."""
        ...

    async def run_result(
        self, *, agent_run_id: str, requester_run_id: str
    ) -> dict:
        """Read a direct child through the unified SubAgent/Tool result view.

        Args:
            agent_run_id: Target direct-child Run ID.
            requester_run_id: Current Agent Run ID used for direct-child and
                session authorization.

        Returns:
            Common Run projection; SubAgent callers retain the legacy result
            fields and background Tool callers receive a bounded ToolResult.

        Example:
            ``await port.run_result(agent_run_id="tool-1", requester_run_id="main-1")``
            reads only ``tool-1`` when it was created by and notified ``main-1``.
        """
        ...

    def pending_approval_identity(self, agent_run_id: str) -> dict | None:
        """Read the exact checkpoint-bound Tool approval identity for a paused child.

        Args:
            agent_run_id: Child Run whose approval Wait should be inspected.

        Returns:
            Mapping identifying the persisted pending capability/tool call and approval/checkpoint digests, or None when no Tool approval is pending.

        Example:
            When the child pauses before writing an outline file, the identity lets the host bind an approval to that exact ToolView and normalized arguments; after resume it returns None."""
        ...


_UNBOUND = object()


class BoundSubAgentControlPort:
    """Bind a required SubAgent port exactly once during cyclic composition.

    Example:
        Composition creates ``proxy = BoundSubAgentControlPort()``, binds the durable controller once, then ``await proxy.wait(agent_run_id="run-outline-50", timeout_ms=5000)`` returns that child projection with ``wait_status="timeout"`` if the outline reviewer has not reached a boundary."""

    def __init__(self) -> None:
        """Create an unbound proxy for cyclic runtime composition.

                Args:
            None.

        Returns:
                    None; delegate operations raise RuntimeError until ``bind`` installs the concrete SubAgentControlPort exactly once.

                Example:
                    ``proxy = BoundSubAgentControlPort()`` creates the unbound proxy used during cyclic composition; calls for ``run-outline-50`` fail until the durable controller is bound."""
        self._target: SubAgentControlPort | object = _UNBOUND

    def bind(self, target: SubAgentControlPort) -> None:
        """Bind the concrete lifecycle port once after cyclic composition is assembled.

        Args:
            target: Fully constructed SubAgentControlPort implementation.

        Returns:
            None; subsequent proxy methods delegate to this target.

        Raises:
            RuntimeError: The proxy was already bound; the existing delegate remains unchanged.

        Example:
            After composition constructs the controller, ``proxy.bind(controller)`` returns ``None``; subsequent ``proxy.wait(agent_run_id="run-outline-50", timeout_ms=5000)`` delegates to that controller."""
        if self._target is not _UNBOUND:
            raise RuntimeError("SubAgent control port is already bound")
        self._target = target

    def _bound(self) -> SubAgentControlPort:
        """Return the bound delegate or fail fast if composition used the proxy too early.

                Args:
            None.

        Returns:
                    Concrete SubAgentControlPort previously supplied to ``bind``.

                Raises:
                    RuntimeError: No target has been bound.

                Example:
                    After ``proxy.bind(controller)``, ``proxy._bound() is controller``; before binding, lookup raises ``RuntimeError`` rather than dropping the child Run operation."""
        if self._target is _UNBOUND:
            raise RuntimeError("SubAgent control port was used before composition completed")
        return self._target  # type: ignore[return-value]

    async def spawn(self, **values) -> dict:
        """Forward spawn arguments to the bound SubAgent controller.

        Args:
            **values: Keyword arguments required by SubAgentControlPort.spawn, including task_id and definition_id.

        Returns:
            The delegate's public child Run projection with its durable agent_run_id.

        Example:
            ``await proxy.spawn(task_id="task-outline-50", definition_id="outline-check")`` returns a child projection containing ``task_id="task-outline-50"`` and the durable ``agent_run_id`` used by later calls."""
        return await self._bound().spawn(**values)

    async def send(self, **values) -> dict:
        """Forward a child follow-up message to the bound SubAgent controller.

        Args:
            **values: Keyword arguments required by the port, including agent_run_id and message.

        Returns:
            Delegate's latest public Run projection and message delivery/resume status.

        Example:
            For ``run-outline-50``, ``await proxy.send(agent_run_id="run-outline-50", message="Check chapter 50 citations.")`` returns the updated projection with ``message_status="resumed_by_host"`` when the EXECUTE child accepts the follow-up."""
        return await self._bound().send(**values)

    async def wait(self, **values) -> dict:
        """Forward a bounded child wait to the bound SubAgent controller.

        Args:
            **values: Port wait arguments, including agent_run_id and positive timeout_ms.

        Returns:
            Delegate's public Run projection with ready/timeout wait status.

        Example:
            With the proxy bound to the durable controller, ``await proxy.wait(agent_run_id="run-outline-50", timeout_ms=5000)`` returns the child projection with ``wait_status="timeout"`` if it remains active."""
        return await self._bound().wait(**values)

    async def stop(self, **values) -> dict:
        """Forward a cancellation request to the bound SubAgent controller.

        Args:
            **values: Port stop arguments, including target agent_run_id.

        Returns:
            Delegate's public projection after the stop request.

        Example:
            ``await proxy.stop(agent_run_id="run-outline-50")`` forwards cancellation and returns the current Run projection, which may still say ``status="cancelling"``."""
        return await self._bound().stop(**values)

    async def result(self, **values) -> dict:
        """Forward a child result lookup to the bound SubAgent controller.

        Args:
            **values: Port result arguments, including target agent_run_id.

        Returns:
            Delegate's public result projection, including terminal result/error when available.

        Example:
            ``await proxy.result(agent_run_id="run-outline-50")`` forwards the lookup and returns the same candidate findings projection as the bound controller."""
        return await self._bound().result(**values)

    async def run_result(self, **values) -> dict:
        """Forward a unified direct-child result lookup to the bound controller."""
        return await self._bound().run_result(**values)

    def pending_approval_identity(self, agent_run_id: str) -> dict | None:
        """Forward the exact pending-approval lookup to the bound child controller.

        Args:
            agent_run_id: Child Run whose suspended Tool approval is being inspected.

        Returns:
            Persisted approval identity mapping or None when the child is not paused for a Tool permission.

        Example:
            For a child paused before writing ``drafts/ch.00050.md``, ``proxy.pending_approval_identity("run-outline-50")`` returns the persisted capability, Tool-call, checkpoint, and argument-digest identity; after resume it returns ``None``."""
        return self._bound().pending_approval_identity(agent_run_id)


class SubAgentControlBackend:
    """Map exposed Agent-control tool calls to durable SubAgent Runs and correlated Session/Task transitions.

    Args:
        store: SessionStore owning the active Session's reduced Task/approval/grant state and append-only events.
        context: ControlContext with the session, turn, and parent Agent Run IDs.
        supervisor: Durable SubAgentControlPort used to spawn, message, wait, stop, and read children.
        max_message_chars: Maximum follow-up message length.
        max_wait_ms: Maximum permitted child wait in milliseconds.
        max_output_bytes: Maximum serialized UTF-8 result envelope size.

    Example:
        The builtin tool platform creates a backend for ``session-tcjbf`` and ``turn-ch50``; ``agent_spawn("task-outline-50", "outline-check")`` claims the ready Task and returns the durable child Run projection."""

    def __init__(
        self,
        store: SessionStore,
        context: ControlContext,
        supervisor: SubAgentControlPort,
        *,
        max_message_chars: int = 20_000,
        max_wait_ms: int = 60_000,
        max_output_bytes: int = 500_000,
        approval_preview: ApprovalPreviewPort | None = None,
        candidate_projection: CandidateProjection | None = None,
    ) -> None:
        """Bind session/event writes, current turn identity, durable child supervisor, and output/wait limits.

        Args:
            store: SessionStore that owns Task, AgentRun, approval, and grant event history.
            context: Current session, turn, and parent Agent Run correlation IDs.
            supervisor: Host port that creates and controls durable SubAgent Runs.
            max_message_chars: Maximum follow-up instruction length.
            max_wait_ms: Maximum bounded wait duration accepted from a Tool call.
            max_output_bytes: UTF-8 JSON size limit for supervisor result envelopes.
            approval_preview: Optional display-only formatter for exact child Tool arguments.
            candidate_projection: Optional host projection after candidate
                persistence; chapter drafts use it for checks and readable copies.


        Returns:
            None; retains dependencies after validating that all three limits are positive.

        Raises:
            ValueError: Any configured limit is zero or negative.

        Example:
            The MainAgent platform creates this backend with the current session/turn context and the configured 20,000-character message, 60,000-ms wait, and 500,000-byte output limits."""
        if min(max_message_chars, max_wait_ms, max_output_bytes) <= 0:
            raise ValueError("SubAgent control limits must be positive")
        self.store = store
        self.context = context
        self.supervisor = supervisor
        self.max_message_chars = max_message_chars
        self.max_wait_ms = max_wait_ms
        self.max_output_bytes = max_output_bytes
        self.approval_preview = approval_preview
        self.candidate_projection = candidate_projection

    def validate_model_spawn(self, task_id: str) -> None:
        """Deny the generic chapter spawn route before any permission request.

        The host chapter workflow calls agent_spawn through its injected port;
        only the model-facing generic binding uses this preflight validator.
        """
        if any(event.event_type == EventType.TASK_CREATED and event.actor == "chapter-draft-host"
               for event in self.store.events(self.context.session_id, task_id=task_id)):
            raise ExecutionPolicyError("chapter_spawn_forbidden", "章节 executor 仅在子 Run 内按创建时声明重做；请用 agent.wait/result 查询运行或 task.get 查看失败原因，不要手动 agent.spawn 或重新确认简报清零。")

    async def agent_spawn(self, task_id: str, definition_id: str) -> dict:
        """Validate Task readiness/dependencies, persist the attempt start, and spawn its durable child Run.

        Args:
            task_id: Existing Task in the current session.
            definition_id: Registered SubAgent definition assigned to that Task.

        Returns:
            Size-bounded public child Run envelope; its agent_run_id is also appended as AgentRunStarted and correlated with the current turn/task.

        Raises:
            ExecutionPolicyError: Task is absent/not ready, another task is active, dependencies are incomplete, or result exceeds size policy. A spawn exception first appends Task failure then propagates.

        Example:
            Starting ready Task ``task-outline-50`` with definition ``outline-check`` claims/starts the Task, creates one durable child Run, and returns its agent_run_id for later polling."""
        state = self.store.load_state(self.context.session_id)
        task = state.tasks.get(task_id)
        if task is None:
            raise ExecutionPolicyError(
                "task_not_found", "task does not exist in this session"
            )
        active = [
            item.task_id
            for item in state.tasks.values()
            if item.task_id != task_id
            and item.status in {
                TaskStatus.CLAIMED,
                TaskStatus.RUNNING,
                TaskStatus.VERIFYING,
            }
        ]
        if active:
            raise ExecutionPolicyError("sequential_task_busy", "another Task is active")
        if task.status == TaskStatus.PENDING:
            self._append_task(EventType.TASK_READY, task_id)
            task = self.store.load_state(self.context.session_id).tasks[task_id]
        if task.status != TaskStatus.READY:
            raise ExecutionPolicyError(
                "task_not_ready", f"cannot spawn Task from {task.status.value}"
            )
        state = self.store.load_state(self.context.session_id)
        incomplete = [
            dependency
            for dependency in task.dependencies
            if dependency not in state.tasks
            or state.tasks[dependency].status != TaskStatus.COMPLETED
        ]
        if incomplete:
            raise ExecutionPolicyError(
                "task_dependencies_incomplete", "Task dependencies are not accepted"
            )
        self._append_task(
            EventType.TASK_CLAIMED, task_id, payload={"assignee": definition_id}
        )
        self._append_task(EventType.TASK_STARTED, task_id)
        self._append_task(EventType.TASK_ATTEMPT_STARTED, task_id)
        try:
            result = await self.supervisor.spawn(
                task_id=task_id,
                definition_id=definition_id,
                parent_agent_run_id=self.context.agent_run_id,
            )
        except Exception as exc:
            self._append_task(
                EventType.TASK_FAILED,
                task_id,
                payload={
                    "reason": "subagent_spawn_failed",
                    "error": {"message": str(exc)},
                },
            )
            raise
        self.store.append(
            self.context.session_id,
            EventType.AGENT_RUN_STARTED,
            {
                "agent_run_id": result["agent_run_id"],
                "agent_id": definition_id,
                "task_id": task_id,
            },
            actor="turn-coordinator",
            turn_id=self.context.turn_id,
            task_id=task_id,
            agent_run_id=result["agent_run_id"],
        )
        return self._bounded(result)

    async def agent_send(self, agent_run_id: str, message: str) -> dict:
        """Send a size-bounded follow-up instruction to the identified child Run.

        Args:
            agent_run_id: Durable child Run ID.
            message: Non-empty instruction within ``max_message_chars``.

        Returns:
            Size-bounded public supervisor projection after delivery/resume.

        Raises:
            ExecutionPolicyError: Message exceeds the configured character limit; supervisor errors propagate.

        Example:
            Sending ``"Check the chapter-50 reveal against the accepted outline."`` resumes an EXECUTE-mode child and returns its updated Run projection."""
        if len(message) > self.max_message_chars:
            raise ExecutionPolicyError(
                "agent_message_too_large", "Agent message exceeds limit"
            )
        return self._bounded(
            await self.supervisor.send(agent_run_id=agent_run_id, message=message)
        )

    async def agent_wait(
        self, agent_run_id: str, *, timeout_ms: int = 30_000
    ) -> dict:
        """Wait within policy bounds, then persist any exact Tool approval discovered in the child projection.

        Args:
            agent_run_id: Durable child Run ID.
            timeout_ms: Positive wait duration no greater than configured ``max_wait_ms``.

        Returns:
            Size-bounded projection with the supervisor's ready/timeout status; if it reports a Tool-approval pause, the backend appends ApprovalRequested and TaskPaused before returning.

        Raises:
            ExecutionPolicyError: Timeout is nonpositive or exceeds the backend limit; a paused projection lacking its exact approval identity is also rejected.

        Example:
            For ``run-outline-50`` that remains active, ``await backend.agent_wait("run-outline-50", timeout_ms=5000)`` returns its bounded projection with ``wait_status="timeout"``; the timeout is only a wait boundary."""
        if timeout_ms <= 0 or timeout_ms > self.max_wait_ms:
            raise ExecutionPolicyError(
                "invalid_timeout", f"Agent wait timeout must be between 1 and {self.max_wait_ms} milliseconds; use repeated bounded waits and agent.result for longer drafting"
            )
        result = await self.supervisor.wait(
            agent_run_id=agent_run_id, timeout_ms=timeout_ms
        )
        self._record_paused_approval(agent_run_id, result)
        return self._bounded(result)

    async def agent_stop(self, agent_run_id: str) -> dict:
        """Request cancellation of the child and return its bounded current projection.

        Args:
            agent_run_id: Durable child Run ID.

        Returns:
            Size-bounded supervisor projection; stop acceptance does not imply the child is already terminal.

        Example:
            ``await backend.agent_stop("run-outline-50")`` returns the bounded current projection after requesting cancellation; ``status="cancelling"`` does not prove Worker exit."""
        return self._bounded(await self.supervisor.stop(agent_run_id=agent_run_id))

    async def agent_result(self, agent_run_id: str) -> dict:
        """Read the child projection and persist candidate, failure, approval, and grant-consumption transitions.

        Args:
            agent_run_id: Durable child Run ID.

        Returns:
            Size-bounded projection with any available candidate/result/error/checkpoint fields.

        Raises:
            ExecutionPolicyError: Supervisor envelope is not a JSON object or exceeds the configured byte limit; invalid persisted transition evidence also fails closed.

        Example:
            When ``run-outline-50`` returns ``candidate_ready``, ``await backend.agent_result("run-outline-50")`` returns its bounded findings/digest projection after recording submission; the parent Task is not accepted."""
        result = await self.supervisor.result(agent_run_id=agent_run_id)
        if result.get("task_id") and self._obsolete_chapter_result(agent_run_id, str(result["task_id"])):
            return self._bounded(result)
        self._record_paused_approval(agent_run_id, result)
        if result.get("status") == "completed" and result.get("definition_id") == "memory-edit":
            self._complete_memory_edit(agent_run_id, result)
        elif result.get("status") == "candidate_ready":
            self._record_candidate(agent_run_id, result)
        elif result.get("status") in {"failed", "cancelled"}:
            self._record_failure(agent_run_id, result)
        self._record_consumed_grants(agent_run_id, result)
        if result.get("status") == "candidate_ready" and self.candidate_projection is not None:
            projection = self.candidate_projection(str(result["task_id"]))
            if inspect.isawaitable(projection):
                projection = await projection
            if projection:
                result["chapter_draft"] = projection
        return self._bounded(result)

    def _complete_memory_edit(self, agent_run_id: str, result: dict) -> None:
        """Close the task from its durable report without an agent review."""
        from main_agent.builtin_tools.control import SessionControlBackend

        self._record_candidate(agent_run_id, result)
        task_id = str(result["task_id"])
        task = self.store.load_state(self.context.session_id).tasks[task_id]
        if task.status != TaskStatus.VERIFYING:
            return
        control = SessionControlBackend(self.store, self.context)
        verified = control.task_verify(task_id)
        control.task_decide(task_id, "accept", "MemoryEdit Run delivered its report.",
                            task.acceptance_spec_digest, task.candidate_digest,
                            verified["harness_report_digest"])

    async def run_result(self, run_id: str) -> dict:
        """Read a direct child as either a legacy SubAgent or background Tool.

        Args:
            run_id: Target direct-child Run ID supplied by the model.

        Returns:
            A size-bounded common Run envelope. SubAgent results flow through
            :meth:`agent_result` so existing candidate/failure bookkeeping is
            preserved; Tool results stay a bounded public ToolResult.

        Raises:
            ExecutionPolicyError: If the target is not an authorized direct
                child or the durable supervisor rejects its result evidence.

        Example:
            ``await backend.run_result("tool-main-1")`` returns the accepted
            ToolResult only after the child has terminalized and its NOTIFY row
            is present for the current MainAgent Run.
        """
        requester_run_id = self.context.agent_run_id
        if not requester_run_id:
            raise ExecutionPolicyError(
                "run_not_found", "run.result requires an active Agent Run",
            )
        projection = await self.supervisor.run_result(
            agent_run_id=run_id,
            requester_run_id=requester_run_id,
        )
        if projection.get("kind") == "SUBAGENT":
            legacy = await self.agent_result(run_id)
            return self._bounded({**legacy, **{
                key: projection[key]
                for key in ("run_id", "kind", "stage", "execution", "reconciliations")
                if key in projection
            }})
        return self._bounded(projection)

    def _obsolete_chapter_result(self, run_id, task_id):
        """An old closed executor is evidence about that Run, never its replacement."""
        if not self._is_chapter(task_id):
            return False
        runs = [run for run in self.store.load_state(self.context.session_id).agent_runs.values()
                if run.task_id == task_id and run.agent_id == 'executor']
        return bool(runs and runs[-1].agent_run_id != run_id)

    def _is_chapter(self, task_id: str) -> bool:
        """Trust host Task origin, never model goal text or ID prefixes."""
        return any(event.event_type == EventType.TASK_CREATED and event.actor == 'chapter-draft-host'
                   for event in self.store.events(self.context.session_id, task_id=task_id))

    def _record_candidate(self, agent_run_id: str, result: dict) -> None:
        """Persist a candidate-ready child result and its exact acceptance digest while its Task is running.

        Args:
            agent_run_id: Child Run ID being finalized as candidate_ready.
            result: Supervisor projection containing task_id, task_brief_digest, and structured result payload.

        Returns:
            None; appends AgentRunFinished and TaskCandidateSubmitted with the CandidateEnvelope and digest. It leaves non-running Tasks unchanged.

        Example:
            A completed outline-review candidate stores its findings, claimed checks, risks, and digest on the Task; the reducer marks it submitted, not accepted."""
        task_id = str(result["task_id"])
        task = self.store.load_state(self.context.session_id).tasks[task_id]
        if task.status != TaskStatus.RUNNING:
            return
        structured = dict(result.get("result") or {})
        envelope = CandidateEnvelope(
            task_id=task_id,
            task_brief_digest=str(result["task_brief_digest"]),
            acceptance_spec_digest=task.acceptance_spec_digest,
            result=structured,
            artifact_ids=tuple(structured.get("artifact_ids", ())),
            claimed_checks=tuple(structured.get("claimed_checks", ())),
            self_assessment=dict(structured.get("self_assessment", {})),
            remaining_risks=tuple(structured.get("remaining_risks", ())),
        )
        self.store.append(
            self.context.session_id,
            EventType.AGENT_RUN_FINISHED,
            {"agent_run_id": agent_run_id, "status": "candidate_ready"},
            actor="turn-coordinator",
            turn_id=self.context.turn_id,
            task_id=task_id,
            agent_run_id=agent_run_id,
        )
        self._append_task(
            EventType.TASK_CANDIDATE_SUBMITTED,
            task_id,
            payload={
                "candidate": envelope.to_dict(),
                "candidate_digest": envelope.digest,
                "output_artifact_ids": list(envelope.artifact_ids),
            },
            agent_run_id=agent_run_id,
        )
        result["candidate_digest"] = envelope.digest

    def _record_failure(self, agent_run_id: str, result: dict) -> None:
        """Persist a child failure and request retry or escalate its Task based on retryability and attempt limit.

        Args:
            agent_run_id: Failed/cancelled child Run ID.
            result: Supervisor projection containing task_id, status, and optional error mapping with retryable/message.

        Returns:
            None; records AgentRunFinished, then generic TaskRetryRequested or
            TaskEscalated. Chapter failures always escalate: their declared
            in-Run recovery is already exhausted. Observing a terminal chapter
            never creates another Run. Replayed terminal Tasks are unchanged.
            Non-running Tasks are left unchanged.

        Example:
            A retryable chapter review failure below ``max_attempts`` records a retry request; a nonretryable provider rejection escalates the Task with its message."""
        task_id = str(result["task_id"])
        task = self.store.load_state(self.context.session_id).tasks[task_id]
        if task.status != TaskStatus.RUNNING:
            return
        error = dict(result.get("error") or {})
        self.store.append(
            self.context.session_id,
            EventType.AGENT_RUN_FINISHED,
            {"agent_run_id": agent_run_id, "status": result["status"], "error": error},
            actor="turn-coordinator",
            turn_id=self.context.turn_id,
            task_id=task_id,
            agent_run_id=agent_run_id,
        )
        maximum = int(task.acceptance_spec.get("max_attempts", 3))
        if not self._is_chapter(task_id) and error.get("retryable") and task.attempt_count < maximum:
            self._append_task(
                EventType.TASK_RETRY_REQUESTED,
                task_id,
                payload={"error": error},
                agent_run_id=agent_run_id,
            )
        else:
            self._append_task(
                EventType.TASK_ESCALATED,
                task_id,
                payload={
                    "classification": (
                        "attempt_exhausted"
                        if error.get("retryable")
                        else "execution_failed"
                    ),
                    "reason": ("子 Run 已失败，未产生可审阅的完整稿件。请用 task.get 查看原因并由用户决定下一步；不要重建任务清零。"
                               + str(error.get("message", result["status"]))) if self._is_chapter(task_id) else error.get("message", result["status"]),
                },
                agent_run_id=agent_run_id,
            )

    def _record_paused_approval(self, agent_run_id: str, result: dict) -> None:
        """Persist a checkpoint-bound Tool permission as a Session approval and pause its Task.

        Args:
            agent_run_id: Paused child Run ID.
            result: Supervisor projection with status paused, task_id, and checkpoint indicating approval_required.

        Returns:
            None; records ApprovalRequested with capability, ToolView, arguments, assessment, resource, and call identities, then TaskPaused. A duplicate approval ID is idempotently left as-is.

        Raises:
            ExecutionPolicyError: The child reports a permission pause but the supervisor cannot recover its exact pending approval identity.

        Example:
            A chapter-50 child paused before a write records the approved Tool's exact capability/argument digest and tool_call_id; the host grant is bound to that identity rather than a broad capability."""
        checkpoint = dict(result.get("checkpoint") or {})
        if result.get("status") != "paused" or not checkpoint.get("approval_required"):
            return
        identity = self.supervisor.pending_approval_identity(agent_run_id)
        if identity is None:
            raise ExecutionPolicyError(
                "approval_identity_missing", "paused run lost its approval identity"
            )
        task_id = str(result["task_id"])
        state = self.store.load_state(self.context.session_id)
        approval_id = str(identity["approval_id"])
        if approval_id in state.approvals:
            return
        if identity.get("kind") == "uncertain_effect":
            self._record_subagent_effect_question(agent_run_id, task_id, identity)
            return
        self.store.append(
            self.context.session_id,
            EventType.APPROVAL_REQUESTED,
            {
                "approval_id": approval_id,
                "kind": "tool_permission",
                "identity": {
                    "capability_id": identity["capability_id"],
                    "tool_view_id": identity["tool_view_id"],
                    "arguments_digest": identity["arguments_digest"],
                    "assessment_fingerprint": identity["assessment_fingerprint"],
                    "resource_scope": list(identity.get("resolved_resources", ())),
                    "owner_skill_id": identity.get("owner_skill_id"),
                    "owner_skill_digest": identity.get("owner_skill_digest"),
                    "subject_digest": identity.get("subject_digest"),
                },
                "risk_summary": str(dict(identity.get("assessment") or {}).get("summary") or "Scoped SubAgent Tool call requires exact permission"),
                "parameter_preview": self.approval_preview(
                    str(identity["capability_id"]), str(identity["arguments_json"])
                ) if self.approval_preview else "",
                "task_id": task_id,
                "agent_run_id": agent_run_id,
                "tool_call_id": identity.get("tool_call_id"),
            },
            actor="turn-coordinator",
            turn_id=self.context.turn_id,
            task_id=task_id,
            agent_run_id=agent_run_id,
            tool_call_id=identity.get("tool_call_id"),
        )
        self._append_task(
            EventType.TASK_PAUSED,
            task_id,
            payload={"reason": "permission"},
            agent_run_id=agent_run_id,
        )

    def _record_subagent_effect_question(self, run_id: str, task_id: str, identity: dict) -> None:
        """Project a child effect finding request without suspending its Task for permission."""
        effect = identity["effect_identity"]
        self.store.append(
            self.context.session_id, EventType.APPROVAL_REQUESTED,
            {
                "approval_id": identity["approval_id"], "kind": "uncertain_effect",
                "identity": {name: identity[name] for name in (
                    "capability_id", "tool_view_id", "arguments_digest", "assessment_fingerprint",
                    "resource_scope", "owner_skill_id", "owner_skill_digest", "subject_digest",
                )},
                "effect_identity": effect,
                "inline_effect_choices": identity["inline_effect_choices"],
                "risk_summary": identity["risk_summary"],
            },
            actor="turn-coordinator", event_id=f"approval-requested:{identity['checkpoint_id']}",
            turn_id=self.context.turn_id, task_id=task_id, agent_run_id=run_id,
            tool_call_id=identity["tool_call_id"],
        )

    def _record_consumed_grants(self, agent_run_id: str, result: dict) -> None:
        """Append consumption events for active grants used by a child after it resumes from approval.

        Args:
            agent_run_id: Child Run whose approval-bound work has progressed.
            result: Supervisor projection; status paused suppresses consumption until resume.

        Returns:
            None; appends GRANT_CONSUMED for active grants whose approval names this child Run.

        Example:
            Once the approved chapter-50 write resumes and the child is no longer paused, its matching active grant receives one consumption event; unrelated session grants are untouched."""
        if result.get("status") == "paused":
            return
        state = self.store.load_state(self.context.session_id)
        for grant in state.grants.values():
            approval = state.approvals.get(grant.approval_id)
            if (
                grant.status.value == "active"
                and approval is not None
                and approval.agent_run_id == agent_run_id
            ):
                self.store.append(
                    self.context.session_id,
                    EventType.GRANT_CONSUMED,
                    {"grant_id": grant.grant_id},
                    actor="turn-coordinator",
                    turn_id=self.context.turn_id,
                    task_id=approval.task_id,
                    agent_run_id=agent_run_id,
                    tool_call_id=approval.tool_call_id,
                )

    def _append_task(
        self, kind, task_id, *, payload=None, agent_run_id=None
    ):
        """Append an event correlated with the current session, turn, Task, and child Run.

        Args:
            kind: Session EventType to append.
            task_id: Durable Task identity for reducer correlation.
            payload: Optional event-body mapping, copied to a plain dict; defaults to empty.
            agent_run_id: Optional child Run identity; defaults to the current parent Agent Run ID.

        Returns:
            SessionEvent returned by SessionStore.append, including assigned event ID, revision, actor, and correlation fields.

        Example:
            Appending TASK_READY for ``task-outline-50`` returns the event record at the new Session revision with actor ``turn-coordinator`` and current turn correlation."""
        return self.store.append(
            self.context.session_id,
            kind,
            dict(payload or {}),
            actor="turn-coordinator",
            turn_id=self.context.turn_id,
            task_id=task_id,
            agent_run_id=agent_run_id or self.context.agent_run_id,
        )

    def _bounded(self, value: dict) -> dict:
        """Validate a supervisor result envelope and enforce the configured UTF-8 JSON byte limit.

        Args:
            value: Supervisor return value expected to be a dictionary with JSON-compatible public fields.

        Returns:
            The same mapping unchanged when its serialized UTF-8 JSON size is at most ``max_output_bytes``.

        Raises:
            ExecutionPolicyError: Value is not a dict or serialized envelope exceeds the byte limit.

        Example:
            A public child projection within 500,000 bytes passes through unchanged; an oversized findings payload raises ``control_result_too_large`` before being exposed as a Tool result."""
        if not isinstance(value, dict):
            raise ExecutionPolicyError(
                "invalid_control_result", "control backend returned a non-object"
            )
        size = len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"))
        if size > self.max_output_bytes:
            raise ExecutionPolicyError(
                "control_result_too_large", "control result exceeds limit"
            )
        return value


__all__ = [
    "BoundSubAgentControlPort",
    "SubAgentControlBackend",
    "SubAgentControlPort",
]
