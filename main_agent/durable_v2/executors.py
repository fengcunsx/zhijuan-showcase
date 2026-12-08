"""The MainAgent and canonical-service executors the turn coordinator uses, on v2.

They replace the legacy ``DurableMainAgentExecutor`` and
``DurableServiceExecutor`` behind the same two protocols
(``MainRunExecutor``, ``ServiceRunExecutor``). What they no longer do is as
important as what they do:

* They do not execute anything. The Handlers are the registered Adapters, run
  by Worker processes the host starts; these executors only create Runs,
  answer them, and wait for a caller boundary.
* They do not drive the Engine. Waiting is ``BoundaryWaiter``'s.
* They do not choose recovery. A Run's recovery follows from its binding.

Boundary to ``AgentResult`` (MainAgent):

============== ============================================================
Boundary       Result
============== ============================================================
TERMINAL       SUCCESS: the stored Agent result. FAILURE with a body: the
               stored Agent result. FAILURE without a body (the system
               ended it — lost with an unresolved effect, refused before
               its gate): ``failed`` with the terminal reason as its code.
               CANCELLED: ``failed``, ``durable_main_cancelled``.
EXTERNAL_WAIT  ``suspended`` with the accepted checkpoint and its suspension
SCHEDULED_WAIT (the same)
BLOCKED        ``failed``, ``durable_main_blocked``, naming the blockers
============== ============================================================
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from agent.agent_types import AgentError, AgentResult
from agent.run_state import RunCheckpoint
from durable_control.caller import BoundaryKind, RunBoundary
from durable_control.model.enums import RunKind, RunStage, Verdict
from durable_control.model.run import Run
from durable_control.errors import IdempotencyConflict
from main_agent.runtime_contracts import ServiceNotExecuted
from main_agent.durable_v2.contracts import (
    MAIN_AGENT_ID,
    SERVICE_ID,
    agent_authorization_ref,
    service_authorization_ref,
)
from main_agent.durable_v2.gateway import DurableGateway
from main_agent.durable_v2.identity import derive_ref, derive_run_id
from main_agent.handler_cores.agent_attempt import agent_result_from_payload
from main_agent.main_attempt import BACKGROUND_TOOLS_INPUT
from main_agent.run_coordinator import AgentRunCoordinator
from main_agent.runtime_contracts import RemoteStopUnconfirmed


class V2MainAgentExecutor:
    """Implement MainRunExecutor by creating, answering, and awaiting a durable MainAgent Run; it never invokes the Agent or drives the Engine directly.

    Args:
        gateway: DurableGateway used to create the Run, submit a human Wait answer, and observe boundaries.
        run_coordinator: Coordinator whose continuation store exposes accepted MainAgent checkpoints to the turn layer.

    Example:
        With a composed v2 host, ``executor = V2MainAgentExecutor(gateway, run_coordinator)`` lets TurnCoordinator run chapter turns through registered Worker adapters."""

    def __init__(self, gateway: DurableGateway, run_coordinator: AgentRunCoordinator) -> None:
        """Bind the durable gateway and continuation coordinator for MainAgent turn execution.

        Args:
            gateway: DurableGateway used to create Runs, submit Wait decisions, and await boundaries.
            run_coordinator: AgentRunCoordinator whose continuation store exposes accepted checkpoints to the turn layer.

        Returns:
            None; retains both collaborators for this executor's start, resume, and checkpoint lookup methods.

        Example:
            V2 runtime composition passes its shared ``gateway`` and ``run_coordinator`` before TurnCoordinator starts a chapter attempt."""
        self.gateway = gateway
        self.run_coordinator = run_coordinator
        self._children_progress: dict[str, str] = {}

    def run_id(self, session_id: str, turn_id: str, prompt: str, *, sequence: int) -> str:
        """Derive the stable identity for a MainAgent attempt from turn identity, prompt, and sequence.

        Args:
            session_id: Owning durable Session ID.
            turn_id: User turn ID served by this attempt.
            prompt: Exact prompt used as part of identity derivation.
            sequence: One-based/retry sequence selected by the turn coordinator.

        Returns:
            Deterministic Run ID from the MAIN_AGENT namespace; the turn layer can persist it before creation and safely replay creation after recovery.

        Example:
            Calling ``executor.run_id("session-tcjbf", "turn-ch12", "Draft chapter 12", sequence=1)`` derives the same Run ID on recovery for that exact turn/prompt/sequence tuple."""
        return derive_run_id(
            RunKind.MAIN_AGENT,
            f"main:{session_id}:{turn_id}:{sequence}",
            {"prompt": prompt, "sequence": sequence},
        )

    async def start(
        self,
        session_id: str,
        turn_id: str,
        prompt: str,
        *,
        active_task_id: str | None,
        sequence: int,
    ) -> tuple[str, AgentResult]:
        """Create or replay the MainAgent Run for a turn, then wait until its next caller boundary.

        Args:
            session_id: Owning Session.
            turn_id: Turn whose interaction this Run serves.
            prompt: User/turn prompt stored in immutable Run input.
            active_task_id: Current Task ID, or None when the turn has no active Task.
            sequence: Attempt sequence included in deterministic Run identity.

        Returns:
            Tuple ``(run_id, AgentResult)``. The AgentResult is rendered from the first durable boundary: terminal output, suspended checkpoint/suspension output, or a synthetic durable failure.

        Example:
            Starting chapter 12 returns its deterministic MainAgent Run ID and, while alias approval is open, an AgentResult with status ``"suspended"`` whose output contains the accepted checkpoint and suspension mappings."""
        run_id = self.run_id(session_id, turn_id, prompt, sequence=sequence)
        run_input = {
            "prompt": prompt,
            "sequence": sequence,
            "active_task_id": active_task_id,
            "invocation_id": derive_ref("invocation", run_id),
        }
        existing = self.gateway.find(run_id)
        if existing is None or json.loads(existing.input_json).get(BACKGROUND_TOOLS_INPUT) is True:
            run_input[BACKGROUND_TOOLS_INPUT] = True
        self.gateway.create(
            run_id=run_id,
            kind=RunKind.MAIN_AGENT,
            adapter_id=MAIN_AGENT_ID,
            run_input=run_input,
            session_id=session_id,
            authorization_ref=agent_authorization_ref(session_id, turn_id),
            turn_id=turn_id,
            task_id=active_task_id,
        )
        return run_id, await self.drive(run_id)

    async def drive(self, run_id: str) -> AgentResult:
        """Wait through internal child boundaries on the same Run, then render a public result.

        Args:
            run_id: Existing MainAgent durable Run to observe.

        Returns:
            AgentResult rendered by ``_result`` after internal children_active
            generations have advanced. Internal waits never become permission
            pauses; user waits and failures retain their original rendering.

        Example:
            While chapter 12 awaits approval, ``await executor.drive(run_id)`` returns status ``"suspended"`` and includes the suspension checkpoint; after the Worker resumes and finishes, it returns the terminal Agent result."""
        boundary = await self.gateway.boundary(run_id)
        assert isinstance(boundary, RunBoundary)
        try:
            while boundary.kind is BoundaryKind.EXTERNAL_WAIT:
                checkpoint = self._checkpoint(boundary.run)
                if checkpoint is None or checkpoint.suspension.kind != 'children_active':
                    break
                self._children_progress[run_id] = checkpoint.suspension.reason
                boundary = await self.gateway.boundary(run_id, after_wait_generation=boundary.run.wait.generation if boundary.run.wait else None)
                assert isinstance(boundary, RunBoundary)
            return self._result(boundary)
        finally:
            self._children_progress.pop(run_id, None)

    def waiting_children(self) -> tuple[str, ...]:
        """Return transient display-only progress; never expose a user decision."""
        return tuple(self._children_progress.values())

    async def reattach(self, session_id: str, turn_id: str, run_id: str) -> AgentResult | None:
        """Read the original Run boundary after a host restart without issuing a new Run.

        Returns:
            The original Run's result or pause. None means the application
            persisted its Run reference before durable Run creation.

        Raises:
            RuntimeError: A persisted reference points outside the requested Turn.
        """
        run = self.gateway.find(run_id)
        if run is None:
            return None
        if (run.kind is not RunKind.MAIN_AGENT or run.session_id != session_id or run.turn_id != turn_id):
            raise RuntimeError("恢复记录与原对话轮次的身份不符。")
        return await self.drive(run_id)

    async def resume(
        self,
        run_id: str,
        *,
        approval_id: str,
        decision: str,
        reason: str = "",
    ) -> AgentResult:
        """Answer the Run's single matching open approval Wait and await the resulting boundary.

        Args:
            run_id: MainAgent Run expected to be waiting.
            approval_id: Suspension ID from the checkpoint/approval request; it must match the Run's accepted checkpoint.
            decision: Host decision word forwarded into the Agent answer body.
            reason: Optional human explanation stored as the answer payload's reason.

        Returns:
            AgentResult at the next boundary. If the Run is no longer waiting, it simply drives the existing Run without submitting another answer.

        Raises:
            RuntimeError: Run is waiting but its checkpoint/suspension ID or exactly-one-open-Wait invariant does not match.

        Example:
            ``await executor.resume(run_id, approval_id="approval-ch12", decision="approve", reason="alias matches")`` answers only that open chapter-12 approval and returns the result of the resumed Run."""
        run = self.gateway.run(run_id)
        if run.stage is not RunStage.WAITING:
            return await self.drive(run_id)
        checkpoint = self._checkpoint(run)
        if checkpoint is not None and checkpoint.suspension.kind == 'children_active':
            return await self.drive(run_id)
        waits = self.gateway.reader.open_waits(run_id)
        if checkpoint is None or (checkpoint.suspension.payload.get("approval_id") or checkpoint.suspension.suspension_id) != approval_id or len(waits) != 1:
            raise RuntimeError("durable MainAgent approval Wait identity mismatch")
        self.gateway.answer(
            waits[0],
            decision=decision,
            payload={"reason": reason},
            approved=decision not in ("reject", "cancel", "deny", "confirm_no_effect", "effect_unknown"),
        )
        return await self.drive(run_id)

    def open_checkpoint(self, run_id: str) -> RunCheckpoint | None:
        """Return the checkpoint attached to the Run's currently open suspension.

        Args:
            run_id: Logical MainAgent Run ID.

        Returns:
            RunCheckpoint when the store has an open suspension, otherwise None; decided/closed checkpoints are not returned by this open-only lookup.

        Example:
            During chapter-12 alias approval, ``executor.open_checkpoint(run_id)`` returns the checkpoint whose suspension ID the host must bind its decision to; after decision it returns None."""
        stored = self.run_coordinator.store.load_open(run_id)
        return None if stored is None else stored.checkpoint

    def latest_checkpoint(self, run_id: str) -> RunCheckpoint | None:
        """Return the highest-version checkpoint retained for the MainAgent Run, even after a suspension is decided.

        Args:
            run_id: Logical MainAgent Run ID.

        Returns:
            Latest RunCheckpoint for the Run, or None before any checkpoint has been persisted.

        Example:
            After chapter-12 approval closes checkpoint version 3 and resumed extraction saves version 4, ``executor.latest_checkpoint(run_id).version`` is 4."""
        stored = self.run_coordinator.store.load_latest(run_id)
        return None if stored is None else stored.checkpoint

    def _checkpoint(self, run: Run) -> RunCheckpoint | None:
        """Decode the checkpoint referenced by a durable Run, if it has one.

        Args:
            run: Durable Run model whose ``checkpoint_ref`` is resolved through the gateway.

        Returns:
            Validated RunCheckpoint parsed from the stored JSON, or None when no accepted checkpoint body is attached.

        Example:
            A waiting Run boundary contains the accepted chapter-12 checkpoint reference; ``_checkpoint(run)`` decodes it so the executor can verify that ``approval_id`` targets its suspension."""
        body = self.gateway.checkpoint_json(run)
        return None if body is None else RunCheckpoint.from_dict(json.loads(body))

    def _result(self, boundary: RunBoundary) -> AgentResult:
        """Translate one RunBoundary into the MainRunExecutor's AgentResult representation.

        Args:
            boundary: Observed boundary, including Run, kind, blockers, and terminal verdict where present.

        Returns:
            Suspended AgentResult with serialized checkpoint/suspension for external or scheduled waits; failed AgentResult for blocked/cancelled/failed terminal outcomes; or the decoded stored Agent result for successful/failed outcomes with a result body.

        Raises:
            RuntimeError: A waiting Run lacks its checkpoint, or a successful terminal Run lacks its required result body.

        Example:
            An EXTERNAL_WAIT boundary for chapter-12 alias approval becomes a suspended result whose output contains the serialized checkpoint and suspension, including the pending approval ID; a BLOCKED boundary becomes code ``durable_main_blocked`` naming the observed blockers."""
        run = boundary.run
        if boundary.kind in (BoundaryKind.EXTERNAL_WAIT, BoundaryKind.SCHEDULED_WAIT):
            checkpoint = self._checkpoint(run)
            if checkpoint is None:
                raise RuntimeError("waiting MainAgent Run is missing its checkpoint")
            return AgentResult(
                "suspended",
                output={"checkpoint": checkpoint.to_dict(), "suspension": checkpoint.suspension.to_dict()},
            )
        if boundary.kind is BoundaryKind.BLOCKED:
            return _failed("durable_main_blocked", f"blocked by {', '.join(boundary.blockers)}")
        assert run.verdict is not None
        body = self.gateway.result(run)
        if run.verdict.verdict is Verdict.CANCELLED:
            return _failed("durable_main_cancelled", "the MainAgent Run was cancelled")
        if body is not None:
            return agent_result_from_payload(body)
        if run.verdict.verdict is Verdict.SUCCESS:
            raise RuntimeError("completed MainAgent Run is missing its result")
        code = str(run.verdict.terminal_reason).lower()
        if code == "recovery_exhausted":
            used = run.retry_budget_used
            budget = run.policy.max_retries
            if used >= budget:
                return _failed("recovery_budget_exhausted", f"主 Agent 的故障重试次数已用尽（{used}/{budget}）。")
            return _failed(code, "主 Agent 的故障恢复已结束，原执行无法继续。")
        return _failed(code, f"MainAgent 运行结束，原因是 {run.verdict.terminal_reason}。")


class V2ServiceExecutor:
    """Execute an accepted canonical service request through a durable SERVICE Run.

    Args:
        gateway: DurableGateway for service Run creation and boundary/result reads.
        sessions: Session-state reader used to bind the Task's current candidate digest into immutable Run input.

    Example:
        The composed service executor uses the host gateway and session repository so acceptance is re-proved by the registered Service Adapter before its gate."""

    def __init__(self, gateway: DurableGateway, sessions: Any) -> None:
        """Retain the gateway and current-session-state reader for canonical SERVICE Runs.

        Args:
            gateway: DurableGateway sharing the host control database.
            sessions: SessionStore-like reader whose ``load_state`` exposes the accepted Task candidate digest.

        Returns:
            None; the dependencies are used by ``execute`` to bind accepted state and await service results.

        Example:
            Runtime composition passes the host ``gateway`` and ``sessions`` before an accepted canonical request is dispatched."""
        self._gateway = gateway
        self._sessions = sessions

    async def execute(
        self,
        session_id: str,
        task_id: str,
        service_request: Mapping[str, Any],
        *,
        turn_id: str | None,
    ) -> dict[str, Any]:
        """Create or replay the accepted canonical request's SERVICE Run and return its successful mapping result.

        The immutable input includes service ID, request/digest, idempotency key, and the Task's candidate digest, so the registered adapter verifies the exact accepted candidate before executing.

        Args:
            session_id: Session containing the accepted Task and durable Run.
            task_id: Task whose current candidate digest is bound into the service Run.
            service_request: Canonical request mapping with ``service_id``, ``request``, ``request_digest``, and ``idempotency_key``.
            turn_id: Optional originating user turn recorded on the Run.

        Returns:
            Copy of the decoded service result mapping after a SUCCESS verdict.

        Raises:
            RuntimeError: Result body is not a mapping or the service Run does not complete successfully; REMOTE_STOP_UNCONFIRMED is surfaced as its typed exception.

        Example:
            An accepted chapter-outline operation binds the exact candidate digest and request digest into its Run; after the adapter succeeds, ``execute`` returns the service payload mapping, while a changed candidate is refused by the adapter before its gate."""
        run_input = {
            "service_id": str(service_request["service_id"]),
            "request": dict(service_request.get("request") or {}),
            "request_digest": str(service_request["request_digest"]),
            "idempotency_key": str(service_request["idempotency_key"]),
            "candidate_digest": self._sessions.load_state(session_id).tasks[task_id].candidate_digest,
        }
        run_id = derive_run_id(RunKind.SERVICE, f"service:{session_id}:{task_id}", run_input)
        try:
            self._gateway.create(
                run_id=run_id,
                kind=RunKind.SERVICE,
                adapter_id=SERVICE_ID,
                run_input=run_input,
                session_id=session_id,
                authorization_ref=service_authorization_ref(run_input["request_digest"]),
                turn_id=turn_id,
                task_id=task_id,
                idempotency_key=run_input["idempotency_key"],
            )
        except IdempotencyConflict as error:
            raise ServiceNotExecuted(str(error)) from error
        boundary = await self._gateway.boundary(run_id)
        assert isinstance(boundary, RunBoundary)
        run = boundary.run
        if run.verdict is not None and run.verdict.verdict is Verdict.SUCCESS:
            result = self._gateway.result(run)
            if not isinstance(result, Mapping):
                raise RuntimeError("durable canonical service result is malformed")
            return dict(result)
        reason = run.verdict.terminal_reason if run.verdict is not None else boundary.kind
        if str(reason) == "REMOTE_STOP_UNCONFIRMED":
            raise RemoteStopUnconfirmed(
                "远端可能仍在运行；系统不会重发，请勿以相同请求重试"
            )
        raise RuntimeError(f"canonical service Run did not complete: {reason}")


def _failed(code: str, message: str) -> AgentResult:
    """Build a failed AgentResult with the supplied stable error code and message.

    Args:
        code: Machine-readable failure code consumed by the turn layer.
        message: Human-readable failure detail.

    Returns:
        AgentResult with status ``"failed"`` and an AgentError containing exactly those two values.

    Example:
        A cancelled MainAgent Run maps to ``_failed("durable_main_cancelled", "the MainAgent Run was cancelled")`` and yields status failed with code ``durable_main_cancelled``."""
    return AgentResult("failed", error=AgentError(code, message))


__all__ = ["V2MainAgentExecutor", "V2ServiceExecutor", "RemoteStopUnconfirmed"]
