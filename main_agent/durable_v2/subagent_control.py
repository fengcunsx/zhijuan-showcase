"""The SubAgent control port on v2: delegate, answer, wait for, stop and read SubAgent Runs.

It replaces the control half of the legacy ``DurableSubAgentSupervisor``; the
execution half is the registered ``SubAgentAdapter``. The business rules the
legacy supervisor applied are kept, each at the same point:

* a delegation's identity — definition id, version and digest, the TaskBrief and
  its digest — is fixed in the Run's input, and the Run id is derived from it,
  so delegating the same thing again replays the same Run and consumes no second
  concurrency slot;
* a new delegation is refused while the session already has ``max_concurrent``
  SubAgent Runs that are not TERMINAL;
* only an EXECUTE-mode SubAgent takes a follow-up message, and only when its
  suspension allows ``respond``; an approval must name the exact suspension;
* the projection handed back is the same bounded dictionary as before.

A delegated SubAgent belongs to the dispatching Run. Standalone calls without
a parent retain their independent root. Completion delivery is separate.

The session is always the Run's own or the one a bound view was made for
(ruling Q19).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
from typing import Any

from agent.run_state import RunCheckpoint
from agent.subagents.errors import SubAgentError
from agent.subagents.models import SubAgentMode, TaskBrief
from agent.subagents.registry import SubAgentRegistry
from agent.suspension_policies import suspension_policy
from durable_control.caller import RunBoundary
from durable_control.errors import PreconditionFailed
from durable_control.model.enums import (
    CompletionDelivery,
    NotificationState,
    RunKind,
    RunStage,
    Verdict,
    WaitKind,
)
from durable_control.model.run import Run
from durable_control.model.wait import Wait
from main_agent.persistence.task_dispatch import TaskDispatch
from main_agent.child_reconciliation import child_reconciliation_summaries
from main_agent.effect_approval import EffectApprovalSource
from main_agent.durable_v2.contracts import SUBAGENT_ID, subagent_authorization_ref
from main_agent.durable_v2.gateway import DurableGateway
from main_agent.durable_v2.identity import derive_run_id
from main_agent.tool_result_projection import project_tool_result

#: Public status of a TERMINAL SubAgent Run, by verdict.
_TERMINAL_STATUS = {
    Verdict.SUCCESS: "candidate_ready",
    Verdict.FAILURE: "failed",
    Verdict.CANCELLED: "cancelled",
}
#: Public status of a live SubAgent Run, by stage.
_LIVE_STATUS = {
    RunStage.READY: "created",
    RunStage.WAITING: "paused",
    RunStage.CANCELLING: "cancelling",
}


def _run_status(run: Run) -> str:
    """Map a durable lifecycle position to the common result status."""
    if run.stage is RunStage.TERMINAL:
        if run.verdict is None:
            return "unknown"
        return {
            Verdict.SUCCESS: "success",
            Verdict.FAILURE: "failed",
            Verdict.CANCELLED: "cancelled",
        }[run.verdict.verdict]
    return {
        RunStage.READY: "created",
        RunStage.RUNNING: "running",
        RunStage.WAITING: "paused",
        RunStage.CANCELLING: "cancelling",
        RunStage.FINALIZING: "finalizing",
    }.get(run.stage, "unknown")


def _execution_metadata(run: Run) -> dict[str, Any]:
    """Expose terminal evidence while omitting receipt/input internals."""
    terminal = run.verdict
    if terminal is None:
        verdict, reason = None, None
    else:
        verdict, reason = str(terminal.verdict), str(terminal.terminal_reason)
    return {
        "verdict": verdict,
        "terminal_reason": reason,
        "terminal_version": run.version if run.stage is RunStage.TERMINAL else None,
    }


def _business_body(gateway: DurableGateway, run: Run, terminal: Any) -> Any:
    """Resolve a terminal evidence body to the immutable business result."""
    if isinstance(terminal, Mapping) and {
        "run_id", "terminal_version", "verdict", "terminal_reason", "result_ref"
    } <= set(terminal):
        verdict = run.verdict
        if (
            verdict is None
            or terminal.get("run_id") != run.run_id
            or terminal.get("terminal_version") != run.version
            or terminal.get("verdict") != str(verdict.verdict)
            or terminal.get("terminal_reason") != str(verdict.terminal_reason)
        ):
            return None
        reference = terminal.get("result_ref")
        if reference is None:
            return None
        return json.loads(gateway.reader.result_payload(str(reference)))
    return terminal


class V2SubAgentControl:
    """Session-agnostic SubAgent control over the durable gateway.

        Args:
            gateway: ``DurableGateway``; Shape: ``DurableGateway``; example: ``gateway=durable_gateway``.
            definitions: ``SubAgentRegistry``; Shape: ``SubAgentRegistry``; example: ``definitions=subagent_registry``.
            task_briefs: ``Callable[[str], Callable[[str], TaskBrief]]``; Shape: ``Callable[[str], Callable[[str], TaskBrief]]``; example: ``task_briefs=task_brief_provider``.
            max_concurrent: ``int``; Shape: ``int``; example: ``max_concurrent=1``.

        Example:
            The host composition constructs this control with its trusted
            ``SubAgentRegistry`` and a provider that loads the session's saved
            ``TaskBrief`` by task ID.
    """

    def __init__(
        self,
        gateway: DurableGateway,
        definitions: SubAgentRegistry,
        task_briefs: Callable[[str], Callable[[str], TaskBrief]],
        *,
        max_concurrent: int = 1,
        effect_approval: EffectApprovalSource | None = None,
    ) -> None:
        """Bind the control.

        Args:
            gateway: The door into the control plane. Shape: ``DurableGateway``; example: ``gateway=durable_gateway``.
            definitions: The SubAgent definitions. Shape: ``SubAgentRegistry``; example: ``definitions=subagent_registry``.
            task_briefs: Returns the TaskBrief provider of a session. Shape: ``Callable[[str], Callable[[str], TaskBrief]]``; example: ``task_briefs=task_brief_provider``.
            max_concurrent: Live SubAgent Runs a session may hold. Shape: ``int``; example: ``max_concurrent=1``.

        Raises:
            ValueError: If ``max_concurrent`` is not positive.

        Returns:
            Returns ``None`` after binding the durable gateway, definition registry, TaskBrief provider, and per-Session concurrency limit.

            Construction does not create a Run or consume a concurrency slot.

        Example:
            ``control = V2SubAgentControl(durable_gateway, subagent_registry, task_brief_provider, max_concurrent=1)``
        """
        if max_concurrent <= 0:
            raise ValueError("max_concurrent must be positive")
        self._gateway = gateway
        self._definitions = definitions
        self._task_briefs = task_briefs
        self._max_concurrent = max_concurrent
        self._effect_approval = effect_approval

    def for_session(self, session_id: str) -> "SessionSubAgentControl":
        """Return the control port as a session's tools see it.

        Args:
            session_id: The session. Shape: ``str``; example: ``session_id="session-novel-17"``.

        Returns:
            Returns a ``SessionSubAgentControl`` that supplies ``session-novel-17`` to every delegated call.

        Example:
            ``session_control = control.for_session(session_id="session-novel-17")``
"""
        return SessionSubAgentControl(self, session_id)

    async def spawn(
        self,
        session_id: str,
        *,
        task_id: str,
        definition_id: str,
        parent_agent_run_id: str | None = None,
        dispatch: TaskDispatch | None = None,
    ) -> dict[str, Any]:
        """Delegate a Task to a SubAgent, or replay an identical delegation.

        Args:
            session_id: The session the Task belongs to. Shape: ``str``; example: ``session_id="session-novel-17"``.
            task_id: The Task. Shape: ``str``; example: ``task_id="task-outline-50"``.
            definition_id: The SubAgent definition. Shape: ``str``; example: ``definition_id="outline-check"``.
            parent_agent_run_id: The delegating Agent Run, if any. Shape: ``str | None``; example: ``parent_agent_run_id=None``.

        Returns:
            Returns the public projection of the deterministic SubAgent Run, including its run/task IDs, pinned definition identity, mode, and current status.

        Raises:
            SubAgentError: If the session's concurrency limit is reached.

        Example:
            ``projection = await control.spawn("session-novel-17", task_id="task-outline-50", definition_id="outline-check", parent_agent_run_id="run-novel17-turn50")``
            returns a projection with that Task ID, the pinned outline-check
            definition digest, and its initial durable Run status.
"""
        provider = self._task_briefs(session_id)
        if dispatch and hasattr(provider, "for_dispatch"):
            brief = provider.for_dispatch(task_id, dispatch.number)
        else:
            brief = provider(task_id)
        if parent_agent_run_id is not None:
            brief = replace(brief, parent_agent_run_id=parent_agent_run_id)
        definition = self._definitions.resolve(definition_id)
        identity = {
            "definition_id": definition.id,
            "definition_version": definition.version,
            "definition_digest": definition.digest,
            "task_brief": brief.identity_payload(),
            "task_brief_digest": brief.digest,
        }
        if dispatch is not None:
            identity["execution_attempt"] = dispatch.number
        run_id = derive_run_id(
            RunKind.SUBAGENT,
            f"subagent:{task_id}:{definition.id}:{definition.version}",
            identity,
        )
        existing = self._gateway.find(run_id)
        if existing is None:
            self._admit(brief.session_id)
        # Creation stays the authority on digest conflicts; an identical
        # replay returns the existing Run without taking another slot.
        self._gateway.create(
            run_id=run_id,
            kind=RunKind.SUBAGENT,
            adapter_id=SUBAGENT_ID,
            run_input=identity,
            session_id=brief.session_id,
            authorization_ref=subagent_authorization_ref(identity["task_brief"]),
            task_id=task_id,
            created_by_run_id=parent_agent_run_id,
            owner_run_id=(parent_agent_run_id if existing is None or existing.root_run_id != existing.run_id else None),
            attachment=dispatch, live_limit=self._max_concurrent,
            completion_delivery=(existing.completion_delivery if existing is not None else
                                 CompletionDelivery.NOTIFY if parent_agent_run_id else CompletionDelivery.NONE),
            completion_recipient_run_id=(existing.completion_recipient_run_id if existing is not None else parent_agent_run_id),
        )
        return self._public(self._run(run_id))

    async def send(self, *, agent_run_id: str, message: str) -> dict[str, Any]:
        """Decline the legacy unbound follow-up API with host repair guidance.

        New model notifications require a fenced ToolCallContext through mailbox
        bindings. This compatibility entry never answers or wakes a waiting Run.
        """
        return {"accepted": False, "message_status": "host_resume_required",
                "message": "Legacy waits require the user's host resume/approval entry. Model send is notification-only and requires a fenced ToolCallContext; use agent.ask/agent.reply for new decisions."}

    async def resume(
        self,
        agent_run_id: str,
        *,
        approval_id: str | None = None,
        approved: bool = True,
        reason: str = "",
        inline_decision: str | None = None,
    ) -> dict[str, Any]:
        """Answer the exact pending approval of a SubAgent Run.

        Args:
            agent_run_id: The SubAgent Run. Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.
            approval_id: The suspension being answered. Shape: ``str | None``; example: ``approval_id=None``.
            approved: Whether it was approved. Shape: ``bool``; example: ``approved=True``.
            reason: The person's reason. Shape: ``str``; example: ``reason="The chapter outline write is approved."``.

        Returns:
            Returns the public Run projection with ``message_status="resumed_by_host"`` after the exact pending approval is answered.

        Raises:
            SubAgentError: If the Run is not waiting on exactly that approval.

        Example:
            ``projection = await control.resume(agent_run_id="run-outline-check-1", approval_id="approval-outline-50", approved=True, reason="The chapter outline write is approved.")``
"""
        run = self._run(agent_run_id)
        wait, checkpoint = self._resumable_wait(run)
        if approval_id != checkpoint.suspension.suspension_id:
            raise SubAgentError("approval_identity_mismatch", "resume requires the exact pending approval ID")
        if inline_decision is not None and checkpoint.suspension.kind != "uncertain_effect":
            raise SubAgentError("invalid_approval_decision", "inline decision requires an uncertain effect checkpoint")
        decision = inline_decision or suspension_policy(checkpoint.suspension.kind).decision_for_approval(approved)
        if checkpoint.suspension.kind == "uncertain_effect" and inline_decision is None:
            if not approved and "effect_unknown" not in checkpoint.suspension.allowed_decisions:
                decision = "cancel"
        if decision not in checkpoint.suspension.allowed_decisions:
            raise SubAgentError("invalid_approval_decision", "decision is not allowed for this checkpoint")
        self._gateway.answer(wait, decision=decision, payload={"reason": reason}, approved=approved)
        return {**self._public(self._run(agent_run_id)), "message_status": "resumed_by_host"}

    async def wait(self, *, agent_run_id: str, timeout_ms: int) -> dict[str, Any]:
        """Wait until the SubAgent waits or terminates, bounded by the caller's timeout.

        Args:
            agent_run_id: The SubAgent Run. Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.
            timeout_ms: The caller's bound. Shape: ``int``; example: ``timeout_ms=5000``.

        Returns:
            Returns the latest public Run projection after waiting for the child to pause or terminate; ``status`` reflects that state.

            The projection with ``wait_status`` ``ready`` or ``timeout``.

        Raises:
            SubAgentError: If the timeout is not positive.

        Example:
            ``projection = await control.wait(agent_run_id="run-outline-check-1", timeout_ms=5000)``
        """
        if timeout_ms <= 0:
            raise SubAgentError("invalid_timeout", "wait timeout must be positive")
        self._run(agent_run_id)
        deadline = self._gateway.clock.now_us() + timeout_ms * 1000
        run = self._run(agent_run_id)
        answered_generation = (run.wait.generation if run.stage is RunStage.WAITING and run.wait is not None
            and not self._gateway.reader.open_waits(agent_run_id) else None)
        outcome = await self._gateway.boundary(agent_run_id, deadline_us=deadline, after_wait_generation=answered_generation)
        status = "ready" if isinstance(outcome, RunBoundary) else "timeout"
        return {**self._public(self._run(agent_run_id)), "wait_status": status}

    async def stop(self, *, agent_run_id: str) -> dict[str, Any]:
        """Request cancellation of the SubAgent Run and everything it owns.

            The projection reports acceptance and the current state; it does not
            claim the Run is already cancelled.

        Args:
            agent_run_id: The SubAgent Run. Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.

        Returns:
            Returns the public Run projection after requesting cancellation; it may remain ``cancelling`` until the worker reaches a terminal verdict.

        Example:
            ``projection = await control.stop(agent_run_id="run-outline-check-1")``
"""
        self._run(agent_run_id)
        self._gateway.cancel(agent_run_id, requested_by="subagent-control", reason="subagent_stop")
        return self._public(self._run(agent_run_id))

    async def result(self, *, agent_run_id: str) -> dict[str, Any]:
        """Return the projection including the stored result, if any.

        Args:
            agent_run_id: The SubAgent Run. Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.

        Returns:
            Returns the public projection with ``result`` and ``error`` fields populated from the terminal Run when available.

        Example:
            ``projection = await control.result(agent_run_id="run-outline-check-1")``
"""
        return self._public(self._run(agent_run_id), include_result=True)

    async def run_result(
        self,
        session_id: str,
        *,
        agent_run_id: str,
        requester_run_id: str,
    ) -> dict[str, Any]:
        """Return one authorized direct child through the unified result view.

        Args:
            session_id: Session supplied by the bound control port; it scopes
                both the requester and target Run.
            agent_run_id: Target direct-child Run ID.
            requester_run_id: Current Agent Run requesting the result.

        Returns:
            A bounded common Run envelope. SUBAGENT results preserve the
            existing projection fields; background TOOL results expose a
            public ``ToolResult`` only after exact NOTIFY delivery evidence is
            present.

        Raises:
            SubAgentError: If either Run is missing, cross-session, not a
                direct child, or a terminal background Tool has no committed
                notification/result evidence.

        Example:
            A parent ``run-main`` may query its background child only when the
            child records ``created_by_run_id=run-main`` and NOTIFY delivery to
            ``run-main``; an unrelated Run ID is rejected before result reads.
        """
        target = self._gateway.find(agent_run_id)
        requester = self._gateway.find(requester_run_id)
        if (
            target is None
            or requester is None
            or target.session_id != session_id
            or requester.session_id != session_id
            or target.created_by_run_id != requester_run_id
        ):
            raise SubAgentError(
                "run_not_found",
                "run.result accepts only a direct child in the current session",
            )
        if target.kind is RunKind.SUBAGENT:
            value = self._with_run_metadata(self._public(target, include_result=True), target)
        elif target.kind is RunKind.TOOL:
            value = self._tool_result_public(target, requester_run_id)
        else:
            raise SubAgentError(
                "run_result_forbidden",
                "run.result supports only direct SubAgent or background Tool children",
            )
        if target.stage is RunStage.TERMINAL:
            summaries = child_reconciliation_summaries(
                self._gateway.reader.open_child_reconciliations(requester_run_id, target.run_id),
                run=target,
            )
            if summaries:
                value["reconciliations"] = summaries
        return value

    async def restore(self, agent_run_id: str, *, approval_identity_valid: bool = False) -> dict[str, Any]:
        """Return the persisted projection; approval identity is checked by :meth:`resume`.

        Args:
            agent_run_id: The SubAgent Run. Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.
            approval_identity_valid: Ignored. Shape: ``bool``; example: ``approval_identity_valid=True``.

        Returns:
            Returns the persisted public Run projection; approval identity validity is checked by ``resume`` before an answer is recorded.

        Example:
            ``projection = await control.restore(agent_run_id="run-outline-check-1", approval_identity_valid=True)``
"""
        del approval_identity_valid
        return self._public(self._run(agent_run_id))

    def pending_approval_identity(self, agent_run_id: str) -> dict[str, Any] | None:
        """Return the checkpoint-bound approval a waiting SubAgent needs, if any.

        Args:
            agent_run_id: The SubAgent Run. Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.

        Returns:
            Returns the exact persisted approval identity mapping while that Run is paused for a Tool approval, otherwise ``None``.

        Example:
            ``identity = control.pending_approval_identity(agent_run_id="run-outline-check-1")``
"""
        run = self._run(agent_run_id)
        try:
            _wait, checkpoint = self._resumable_wait(run)
        except SubAgentError:
            return None
        current = dict(checkpoint.current_tool_call or {})
        if checkpoint.suspension.kind == "uncertain_effect" and self._effect_approval is not None:
            authority = self._effect_approval.resolve(run.session_id, checkpoint)
            choices = checkpoint.suspension.allowed_decisions
            return {
                **asdict(authority.identity()), "approval_id": checkpoint.suspension.suspension_id,
                "tool_call_id": current.get("id"), "kind": "uncertain_effect",
                "checkpoint_id": checkpoint.checkpoint_id,
                "inline_effect_choices": list(choices) if "effect_unknown" in choices else [],
                "effect_identity": asdict(authority), "risk_summary": checkpoint.suspension.reason,
            }
        pending = dict(current.get("pending_approval") or {})
        if not pending:
            return None
        return {
            **pending,
            "approval_id": checkpoint.suspension.suspension_id,
            "tool_call_id": current.get("id"),
            "subject_digest": checkpoint.suspension.subject_digest,
            "resolved_resources": list(dict(pending.get("assessment") or {}).get("resolved_resources", ())),
        }

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _admit(self, session_id: str) -> None:
        """Check that a Session has capacity for another live SubAgent.

        Args:
            session_id: Session whose nonterminal SubAgent Runs count toward the
                configured concurrency limit. ``spawn`` passes the session from its
                resolved ``TaskBrief``.

        Returns:
            ``None`` when the number of nonterminal SubAgent Runs is below the limit.

        Raises:
            SubAgentError: The live-run count is at or above the configured limit.

        Example:
            In ``main_agent/test_durable_subagents.py``, ``layer(tmp_path)`` creates
            session ``"S"`` with no live SubAgent Runs and returns its supervisor.
            ``await supervisor.spawn(task_id="task-1", definition_id="fixture")``
            invokes this check with ``session_id="S"``; it returns ``None`` and the
            spawn projection has ``status="created"``.
        """
        live = [
            run for run in self._gateway.reader.runs_of_session(session_id, RunKind.SUBAGENT)
            if run.stage is not RunStage.TERMINAL
        ]
        if len(live) >= self._max_concurrent:
            raise SubAgentError("concurrency_limit", "SubAgent concurrency limit reached")

    def execution_view(self, session_id: str, run_id: str) -> dict[str, Any] | None:
        """Read lifecycle metadata only for this Session's bound SubAgent."""
        run = self._gateway.find(run_id)
        if run is None or run.session_id != session_id or run.kind != RunKind.SUBAGENT:
            return None
        return {"run_id": run_id, "stage": str(run.stage), "status": _run_status(run),
                **_execution_metadata(run)}

    def _run(self, run_id: str) -> Run:
        """Run the internal ``run`` step.

        Args:
            run_id: ``str`` For example: ``run_id="run-outline-check-1"``. Shape: ``str``; example: ``run_id="run-outline-check-1"``.

        Returns:
            Returns the durable SubAgent ``Run`` with the requested ID.

            The stored ``Run`` matching ``run_id`` when it exists and has ``RunKind.SUBAGENT``; for example, a run returned by ``spawn`` has its derived ID, session ID, task ID, and SUBAGENT kind.

        Example:
            ``run = control._run(run_id="run-outline-check-1")``
        """
        run = self._gateway.find(run_id)
        if run is None or run.kind is not RunKind.SUBAGENT:
            raise SubAgentError("run_not_found", f"unknown SubAgent run: {run_id}")
        return run

    def _resumable_wait(self, run: Run) -> tuple[Wait, RunCheckpoint]:
        """Run the internal ``resumable wait`` step.

        Args:
            run: ``Run`` For example: ``run=waiting_run``. Shape: ``Run``; example: ``run=waiting_run``.

        Returns:
            The sole open decision ``Wait`` and deserialized ``RunCheckpoint`` for a WAITING Run, returned as the durable suspension pair consumed by ``resume``.

        Example:
            ``wait, checkpoint = control._resumable_wait(run=waiting_run)``
"""
        body = self._gateway.checkpoint_json(run)
        if run.stage is not RunStage.WAITING or body is None:
            raise SubAgentError("run_not_resumable", "only a waiting durable SubAgent can resume")
        waits = self._gateway.reader.open_waits(run.run_id)
        if len(waits) != 1:
            raise SubAgentError("checkpoint_invalid", "SubAgent decision Wait is missing")
        return waits[0], RunCheckpoint.from_dict(json.loads(body))

    def _public(self, run: Run, *, include_result: bool = False) -> dict[str, Any]:
        """Run the internal ``public`` step.

        Args:
            run: ``Run`` For example: ``run=child_run``. Shape: ``Run``; example: ``run=child_run``.
            include_result: ``bool`` Optional. For example: ``include_result=True``. Shape: ``bool``; example: ``include_result=True``.

        Returns:
            Returns a mapping with ``agent_run_id``, ``task_id``, definition ID/version/digest, public status, and acceptance status; waiting Runs may include checkpoint identity.

            With ``include_result=True``, also includes ``result`` and ``error`` projected from the durable terminal result.

        Example:
            ``projection = control._public(run=child_run, include_result=True)``
        """
        identity = json.loads(run.input_json)
        if run.stage is RunStage.TERMINAL:
            assert run.verdict is not None
            status = _TERMINAL_STATUS[run.verdict.verdict]
        else:
            status = _LIVE_STATUS.get(run.stage, "running")
        succeeded = run.verdict is not None and run.verdict.verdict is Verdict.SUCCESS
        value: dict[str, Any] = {
            "agent_run_id": run.run_id,
            "task_id": run.task_id,
            "definition_id": identity["definition_id"],
            "definition_version": identity["definition_version"],
            "definition_digest": identity["definition_digest"],
            "task_brief_digest": identity["task_brief_digest"],
            "mode": dict(identity["task_brief"])["mode"],
            "status": status,
            "acceptance_status": (
                "pending_external_acceptance"
                if run.stage is RunStage.TERMINAL and succeeded
                else "not_submitted"
            ),
        }
        if succeeded and identity["definition_id"] == "memory-edit":
            value.update(status="completed", acceptance_status="not_required")
        if run.stage is RunStage.WAITING:
            try:
                wait, checkpoint = self._resumable_wait(run)
                human = wait.kind is WaitKind.HUMAN
                value["checkpoint"] = {
                    "definition_digest": identity["definition_digest"],
                    "task_brief_digest": identity["task_brief_digest"],
                    "tool_view_id": checkpoint.tool_view_id,
                    "approval_required": human,
                    "approval_id": checkpoint.suspension.suspension_id if human else None,
                }
            except SubAgentError:
                value["checkpoint"] = {"approval_required": False, "approval_id": None}
        if include_result:
            body = self._gateway.result(run)
            payload = body if isinstance(body, Mapping) and succeeded else {}
            value["result"] = payload.get("structured_result")
            value["error"] = None if succeeded or run.verdict is None else _error(run, body)
        return value

    @staticmethod
    def _with_run_metadata(value: dict[str, Any], run: Run) -> dict[str, Any]:
        """Add the common unified-result fields without changing legacy keys."""
        return {
            **value,
            "run_id": run.run_id,
            "kind": str(run.kind),
            "stage": str(run.stage),
            "execution": _execution_metadata(run),
        }

    def _tool_result_public(self, run: Run, requester_run_id: str) -> dict[str, Any]:
        """Build the bounded public envelope for an exact background Tool child."""
        if (
            run.completion_delivery is not CompletionDelivery.NOTIFY
            or run.completion_recipient_run_id != requester_run_id
        ):
            raise SubAgentError(
                "run_result_forbidden",
                "the Tool Run is not a background notification child",
            )
        value: dict[str, Any] = {
            "run_id": run.run_id,
            "kind": str(run.kind),
            "stage": str(run.stage),
            "status": _run_status(run),
            "execution": _execution_metadata(run),
            "result": None,
            "error": None,
        }
        if run.stage is not RunStage.TERMINAL:
            return value
        notification = self._gateway.reader.notification(
            source_run_id=run.run_id,
            recipient_run_id=requester_run_id,
        )
        verdict = None if run.verdict is None else str(run.verdict.verdict)
        expected_refs = {
            f"runterminal:v1:{run.run_id}",
            None if run.verdict is None else run.verdict.result_ref,
        }
        if (
            notification is None
            or notification.state is NotificationState.SUPPRESSED
            or notification.result_ref not in expected_refs
            or (
                notification.state is NotificationState.CONSUMED
                and notification.context_commit_ref is None
            )
        ):
            raise SubAgentError(
                "run_result_unavailable",
                "the background Tool completion has no committed notification",
            )
        result = self._tool_result(run)
        value["result"] = result
        if isinstance(result, Mapping) and result.get("status") in {"failed", "cancelled"}:
            value["error"] = {
                "code": result.get("error_code") or "tool_failed",
                "message": str(result.get("message") or ""),
                "verdict": verdict,
            }
        return value

    def _tool_result(self, run: Run) -> dict[str, Any]:
        """Read and normalize a terminal Tool body without exposing host fields."""
        verdict = None if run.verdict is None else str(run.verdict.verdict)
        reason = None if run.verdict is None else str(run.verdict.terminal_reason)
        if run.verdict is None or run.verdict.result_ref is None:
            return project_tool_result(None, verdict=verdict, terminal_reason=reason)
        try:
            terminal = self._gateway.result(run)
            business = _business_body(self._gateway, run, terminal)
            return project_tool_result(
                business, verdict=verdict, terminal_reason=reason
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError, PreconditionFailed):
            pass
        return project_tool_result(None, verdict=verdict, terminal_reason=reason)


class SessionSubAgentControl:
    """The SubAgent control port bound to one session, as that session's tools use it.

        Args:
            control: ``V2SubAgentControl``; Shape: ``V2SubAgentControl``; example: ``control=durable_control``.
            session_id: ``str``; Shape: ``str``; example: ``session_id="session-novel-17"``.

        Example:
            ``item = SessionSubAgentControl(control=durable_control, session_id="session-novel-17")``
    """

    def __init__(self, control: V2SubAgentControl, session_id: str) -> None:
        """Bind the port.

        Args:
            control: The session-agnostic control. Shape: ``V2SubAgentControl``; example: ``control=durable_control``.
            session_id: The session. Shape: ``str``; example: ``session_id="session-novel-17"``.

        Returns:
            Returns ``None`` after binding the session-agnostic control and session ID.

            The wrapper performs no durable call until one of its lifecycle methods is invoked.

        Example:
            ``session_control = SessionSubAgentControl(durable_control, "session-novel-17")``
        """
        self._control = control
        self._session_id = session_id

    async def spawn(
        self, *, task_id: str, definition_id: str, parent_agent_run_id: str | None = None,
        dispatch: TaskDispatch | None = None,
    ) -> dict[str, Any]:
        """Delegate a Task of this session; see :meth:`V2SubAgentControl.spawn`.

        Args:
            task_id: ``str`` Shape: ``str``; example: ``task_id="task-outline-50"``.
            definition_id: ``str`` Shape: ``str``; example: ``definition_id="outline-check"``.
            parent_agent_run_id: ``str | None`` Shape: ``str | None``; example: ``parent_agent_run_id=None``.

        Returns:
            Returns the child Run projection produced by the durable control, scoped to this Session.

            Bounded child Run projection with fields such as
            ``agent_run_id``, ``task_id``, pinned definition identity,
            mode, and current status.

        Example:
            ``projection = await session_control.spawn(task_id="task-outline-50", definition_id="outline-check", parent_agent_run_id="run-novel17-turn50")``
            returns the same kind of bounded child Run projection while
            supplying the session ID captured by the wrapper.
        """
        return await self._control.spawn(
            self._session_id,
            task_id=task_id,
            definition_id=definition_id,
            parent_agent_run_id=parent_agent_run_id, dispatch=dispatch,
        )

    async def send(self, *, agent_run_id: str, message: str) -> dict[str, Any]:
        """See :meth:`V2SubAgentControl.send`.

        Args:
            agent_run_id: ``str`` Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.
            message: ``str`` Shape: ``str``; example: ``message="Check that the ch.00050 outline preserves the brass-key reveal."``.

        Returns:
            Returns the resumed child Run projection from the durable control.

            The wrapper forwards the message and child Run ID without changing the returned mapping.

        Example:
            ``projection = await session_control.send(agent_run_id="run-outline-check-1", message="Check that the ch.00050 outline preserves the brass-key reveal.")``
        """
        return await self._control.send(agent_run_id=agent_run_id, message=message)

    async def wait(self, *, agent_run_id: str, timeout_ms: int) -> dict[str, Any]:
        """See :meth:`V2SubAgentControl.wait`.

        Args:
            agent_run_id: ``str`` Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.
            timeout_ms: ``int`` Shape: ``int``; example: ``timeout_ms=5000``.

        Returns:
            Returns the latest public child Run projection after the bounded wait.

            The wrapper forwards the wait result unchanged.

        Example:
            ``projection = await session_control.wait(agent_run_id="run-outline-check-1", timeout_ms=5000)``
        """
        return await self._control.wait(agent_run_id=agent_run_id, timeout_ms=timeout_ms)

    async def stop(self, *, agent_run_id: str) -> dict[str, Any]:
        """See :meth:`V2SubAgentControl.stop`.

        Args:
            agent_run_id: ``str`` Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.

        Returns:
            Returns the public child Run projection after cancellation is requested.

            The wrapper forwards the cancellation result unchanged.

        Example:
            ``projection = await session_control.stop(agent_run_id="run-outline-check-1")``
        """
        return await self._control.stop(agent_run_id=agent_run_id)

    async def result(self, *, agent_run_id: str) -> dict[str, Any]:
        """See :meth:`V2SubAgentControl.result`.

        Args:
            agent_run_id: ``str`` Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.

        Returns:
            Returns the public child Run projection including terminal result/error fields when available.

            The wrapper forwards the result projection unchanged.

        Example:
            ``projection = await session_control.result(agent_run_id="run-outline-check-1")``
        """
        return await self._control.result(agent_run_id=agent_run_id)

    async def run_result(
        self, *, agent_run_id: str, requester_run_id: str
    ) -> dict[str, Any]:
        """Return a unified result for a direct child of this Session.

        Args:
            agent_run_id: Target direct-child Run ID.
            requester_run_id: Parent/current Agent Run requesting the result.

        Returns:
            Common Run projection produced by ``V2SubAgentControl``; legacy
            SubAgent fields remain present and background Tool output is bounded.

        Example:
            ``await session_control.run_result(agent_run_id="tool-1", requester_run_id="main-1")``
            reads the Tool only when it is a NOTIFY child of ``main-1``.
        """
        return await self._control.run_result(
            self._session_id,
            agent_run_id=agent_run_id,
            requester_run_id=requester_run_id,
        )

    def pending_approval_identity(self, agent_run_id: str) -> dict[str, Any] | None:
        """See :meth:`V2SubAgentControl.pending_approval_identity`.

        Args:
            agent_run_id: ``str`` Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.

        Returns:
            Returns the child Run's exact pending approval identity, or ``None`` when no approval is pending.

            The identity is forwarded unchanged from the durable control.

        Example:
            ``identity = session_control.pending_approval_identity(agent_run_id="run-outline-check-1")``
        """
        return self._control.pending_approval_identity(agent_run_id)

    async def resume(
        self,
        agent_run_id: str,
        *,
        approval_id: str | None = None,
        approved: bool = True,
        reason: str = "",
        inline_decision: str | None = None,
    ) -> dict[str, Any]:
        """See :meth:`V2SubAgentControl.resume`.

        Args:
            agent_run_id: ``str`` Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.
            approval_id: ``str | None`` Shape: ``str | None``; example: ``approval_id=None``.
            approved: ``bool`` Shape: ``bool``; example: ``approved=True``.
            reason: ``str`` Shape: ``str``; example: ``reason="The requested outline update is approved."``.

        Returns:
            Returns the child Run projection after the approval decision is recorded.

            The wrapper forwards the approval identity, decision, and reason unchanged.

        Example:
            ``projection = await session_control.resume(agent_run_id="run-outline-check-1", approval_id="approval-outline-50", approved=True, reason="The requested outline update is approved.")``
        """
        return await self._control.resume(
            agent_run_id, approval_id=approval_id, approved=approved, reason=reason,
            inline_decision=inline_decision,
        )

    async def restore(self, agent_run_id: str, *, approval_identity_valid: bool = False) -> dict[str, Any]:
        """See :meth:`V2SubAgentControl.restore`.

        Args:
            agent_run_id: ``str`` Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.
            approval_identity_valid: ``bool`` Shape: ``bool``; example: ``approval_identity_valid=True``.

        Returns:
            Returns the persisted child Run projection after the durable control validates restoration state.

            The wrapper forwards the restoration result unchanged.

        Example:
            ``projection = await session_control.restore(agent_run_id="run-outline-check-1", approval_identity_valid=True)``
        """
        return await self._control.restore(agent_run_id, approval_identity_valid=approval_identity_valid)


def _error(run: Run, body: Any) -> dict[str, Any]:
    """Project a failed or cancelled terminal Run's error mapping.

    Args:
        run: Terminal Run being projected by ``_public``.
        body: Value returned by ``gateway.result(run)``; a stored error may be a
            nonempty mapping, while empty, absent, or non-mapping bodies use the terminal
            verdict's reason and message.

    Returns:
        A copy of a nonempty mapping body. Otherwise, a mapping with ``code`` equal
        to the lowercased terminal reason and ``message`` equal to the verdict text.

    Example:
        In ``_public``'s ``include_result=True`` branch, the caller binds its local
        ``body`` from ``self._gateway.result(run)``, calls ``_error(run, body)``, and
        stores that mapping under ``value["error"]``. A nonempty stored error mapping
        is copied unchanged; for an empty or absent body, ``code`` and ``message`` come
        from that terminal Run's ``verdict.terminal_reason`` and ``verdict.verdict``.
    """
    if isinstance(body, Mapping) and body:
        return dict(body)
    assert run.verdict is not None
    return {"code": str(run.verdict.terminal_reason).lower(), "message": str(run.verdict.verdict)}


__all__ = ["SessionSubAgentControl", "V2SubAgentControl"]
