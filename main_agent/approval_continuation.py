"""Route approved/rejected suspensions to their exact owning Agent Run."""

from __future__ import annotations

from typing import Protocol

from agent.run_state import RunCheckpoint
from main_agent.approval_models import ResumedMainRun
from main_agent.approval_policies import approval_policy
from main_agent.models import ApprovalRecord
from main_agent.runtime_contracts import MainRunExecutor


class ApprovalContinuationHandler(Protocol):
    """Identify whether a suspended run belongs to a continuation handler and resume it after a trusted decision.

    Implementations are selected by ``ApprovalContinuationRouter`` using the saved checkpoint, so a handler must only claim checkpoints it can restore and resume. The MainAgent path is handled separately by ``MainRunExecutor``.

    Example:
        For a saved checkpoint of child ``run-extract-ch12-1`` with ``agent_id="memory-agent"``, the registered handler claims it. After loading the decided approval from the Session, ``await handler.resume(approval, approved=True, reason="Allow the chapter search")`` resumes that child and returns ``None``."""

    def owns(self, checkpoint: RunCheckpoint) -> bool:
        """Return whether this handler owns the suspended run described by ``checkpoint``.

        Args:
            checkpoint: The durable ``RunCheckpoint`` selected for continuation. Its ``agent_id`` identifies the execution owner; the checkpoint also binds the suspended tool call and version.

        Returns:
            ``True`` only when this handler can resume the checkpoint; ``False`` leaves routing to another handler. For example, ``SubAgentApprovalHandler`` returns ``True`` for an agent ID such as ``"memory-agent"`` and ``False`` for ``"main-agent"``.

        Example:
            During a chapter extraction approval, ``handler.owns(checkpoint)`` is ``True`` when ``checkpoint.agent_id == "memory-agent"`` and the handler is the SubAgent handler."""
        ...

    async def resume(
        self,
        approval: ApprovalRecord,
        *,
        approved: bool,
        reason: str,
        inline_decision: str | None = None,
    ) -> None:
        """Continue the run owned by this handler using the recorded approval decision.

        Args:
            approval: The durable approval after its status has been decided; its ``agent_run_id`` and ``approval_id`` correlate continuation with the suspended run.
            approved: ``True`` for an affirmative decision and ``False`` for denial.
            reason: The decision rationale passed to the owner and available to its continuation logic.

        Returns:
            ``None`` after the owner has accepted the continuation request. Implementations may raise if restoring or resuming the saved run fails.

        Example:
            A denied chapter-writing tool approval is passed as ``await handler.resume(approval, approved=False, reason="Do not write this draft")``; the child receives the same approval ID and denial rationale."""
        ...


class SubAgentApprovalPort(Protocol):
    """Lifecycle boundary used by approval handling to resume or restore a child Agent run.

    The port keeps continuation independent of the concrete SubAgent supervisor. ``resume`` may report ``run_not_found`` when the process-local child is absent; ``restore`` reconstructs it from durable state before the handler retries.

    Example:
        After ``run-outline-50`` was suspended for ``approval-outline-write-50``, ``await port.resume("run-outline-50", approval_id="approval-outline-write-50", approved=True, reason="Allow the revised outline")`` resumes that exact child and returns ``None``."""

    async def resume(
        self,
        agent_run_id: str,
        *,
        approval_id: str | None = None,
        approved: bool = True,
        reason: str = "",
        inline_decision: str | None = None,
    ) -> dict:
        """Resume the identified child run with the exact approval decision.

        Args:
            agent_run_id: Durable child Agent Run ID from the saved ``ApprovalRecord``.
            approval_id: Approval record ID being applied, or ``None`` when this resume is not tied to a durable approval.
            approved: Decision polarity supplied to the child; defaults to ``True`` for direct trusted continuation.
            reason: Decision rationale supplied to the child; defaults to an empty string.

        Returns:
            The SubAgent public run projection plus ``"message_status": "resumed_by_host"``. The projection includes run/task IDs, definition and TaskBrief digests, mode, status, and acceptance status; a waiting run also includes its checkpoint approval fields.

        Example:
            When approval ``approval-17`` resumes child run ``run-42``, the handler calls ``await port.resume("run-42", approval_id="approval-17", approved=True, reason="Chapter outline approved")`` and awaits the supervisor's result mapping."""
        ...

    async def restore(
        self, agent_run_id: str, *, approval_identity_valid: bool = False
    ) -> dict:
        """Restore a child run's durable continuation state before retrying a resume.

        Args:
            agent_run_id: Durable child Agent Run ID to restore.
            approval_identity_valid: Signal that the caller has revalidated the saved approval identity; defaults to ``False``. The durable-v2 control currently ignores this flag, so approval validation remains the caller's responsibility.

        Returns:
            The restored SubAgent public run projection: run/task IDs, definition and TaskBrief digests, mode, status, acceptance status, and checkpoint data when it is waiting. The concrete durable-v2 control does not include a result body in this projection.

        Example:
            If resuming child run ``run-42`` reports ``run_not_found`` after the approval record has already been validated, the handler calls ``await port.restore("run-42", approval_identity_valid=True)`` before its single retry."""
        ...


class SubAgentApprovalHandler:
    """Resume approvals owned by child Agent runs.

    The handler claims every checkpoint whose ``agent_id`` is not ``"main-agent"``. It first tries the live supervisor; only a ``run_not_found`` error triggers durable restore with the approval identity marked valid, followed by exactly one resume retry. Other failures propagate unchanged.

    Example:
        Load ``approval = store.load_state("session-novel-17").approvals["approval-outline-write-50"]`` and call ``await handler.resume(approval, approved=True, reason="Allow the chapter draft update")``. It resumes ``run-outline-50`` and returns ``None``; if that process-local Run is missing it restores once before retry."""

    def __init__(self, supervisor: SubAgentApprovalPort) -> None:
        """Bind the child-run lifecycle port used for approval continuation.

        Args:
            supervisor: Port that resumes a live child and restores durable state
                when that child is absent.

        Returns:
            ``None`` after retaining the supervisor for later child approval
            decisions.

        Example:
            Runtime composition supplies its SubAgent supervisor; a later approval
            resumes the live child or restores the missing ``run_not_found`` child.
        """
        self.supervisor = supervisor

    def owns(self, checkpoint: RunCheckpoint) -> bool:
        """Claim checkpoints owned by a non-MainAgent run.

        Args:
            checkpoint: Suspended checkpoint whose ``agent_id`` selects the execution owner.

        Returns:
            ``True`` when ``checkpoint.agent_id != "main-agent"``; otherwise ``False`` so the router uses the MainAgent executor.

        Example:
            For a chapter-extraction checkpoint with ``agent_id="memory-agent"``, ``handler.owns(checkpoint)`` returns ``True``; for a MainAgent checkpoint it returns ``False``."""
        return checkpoint.agent_id != "main-agent"

    async def resume(
        self,
        approval: ApprovalRecord,
        *,
        approved: bool,
        reason: str,
        inline_decision: str | None = None,
    ) -> None:
        """Resume the child run associated with a decided approval, restoring it only when its live process state is missing.

        Args:
            approval: Decided durable record; ``agent_run_id`` is converted to a string for the supervisor and ``approval_id`` is forwarded for exact correlation.
            approved: Whether the user approved the pending child action.
            reason: User's decision rationale forwarded to both resume attempts.

        Returns:
            ``None`` after the supervisor resumes successfully.

        Raises:
            Exception: Any initial resume error other than one whose ``code`` is ``"run_not_found"``. Restore errors and errors from the single retry also propagate.

        Example:
            If child run ``run-42`` was suspended while writing chapter 12, approval ``approval-17`` is continued with ``await handler.resume(approval, approved=True, reason="Keep the revised scene")``; a missing live run is restored once before retry."""
        run_id = str(approval.agent_run_id)
        extra = {"inline_decision": inline_decision} if inline_decision is not None else {}
        try:
            await self.supervisor.resume(
                run_id,
                approval_id=approval.approval_id,
                approved=approved,
                reason=reason,
                **extra,
            )
        except Exception as exc:
            if getattr(exc, "code", "") != "run_not_found":
                raise
            await self.supervisor.restore(run_id, approval_identity_valid=True)
            await self.supervisor.resume(
                run_id,
                approval_id=approval.approval_id,
                approved=approved,
                reason=reason,
                **extra,
            )


class ApprovalContinuationRouter:
    """Route a decided approval to the MainAgent executor or to the first specialized handler that claims the saved checkpoint.

    MainAgent tool approvals return a ``ResumedMainRun`` containing turn, run, task, and executor-result data. Child-run tool approvals resume through their owner and return ``None``. Task-acceptance approvals always use the MainAgent executor.

    Example:
        Load ``approval = store.load_state("session-novel-17").approvals["approval-outline-write-50"]`` and the saved ``RunCheckpoint`` for ``run-outline-50``. Calling ``await router.resume_tool(approval, checkpoint, approved=True, reason="Allow the outline write", turn_id="turn-ch50")`` routes to the owning child handler and returns ``None``; a MainAgent-owned checkpoint returns ``ResumedMainRun`` for its turn."""

    def __init__(
        self,
        main_executor: MainRunExecutor,
        handlers: tuple[ApprovalContinuationHandler, ...] = (),
    ) -> None:
        """Configure the MainAgent continuation port and ordered specialized handlers.

        Args:
            main_executor: Port that resumes MainAgent-owned Runs.
            handlers: Ordered handlers for other owners; defaults to an empty tuple.
                The first handler whose ``owns`` method returns true receives the
                decision.

        Returns:
            ``None`` after storing the executor and handler order.

        Example:
            Composition registers the SubAgent handler after the MainAgent
            executor; a child approval is routed to it when MainAgent ownership
            does not match.
        """
        self.main_executor = main_executor
        self.handlers = handlers

    async def resume_tool(
        self,
        approval: ApprovalRecord,
        checkpoint: RunCheckpoint,
        *,
        approved: bool,
        reason: str,
        turn_id: str,
        inline_decision: str | None = None,
    ) -> ResumedMainRun | None:
        """Resume the owner of a decided tool approval using the checkpoint saved for that suspension.

        Args:
            approval: Decided durable approval record. Its kind selects the Agent decision token and its run/task/tool IDs are carried into continuation.
            checkpoint: Exact suspended checkpoint used to distinguish MainAgent from specialized child ownership.
            approved: Human decision polarity passed through the approval-kind policy.
            reason: Human rationale passed to the continuation owner.
            turn_id: Durable turn correlated with a resumed MainAgent result.

        Returns:
            ``ResumedMainRun`` for ``agent_id == "main-agent"``; the record contains this ``turn_id``, the approval's run and task IDs, and the value returned by ``main_executor.resume``. Returns ``None`` after a specialized handler resumes a child run.

        Raises:
            RuntimeError: No configured specialized handler claims a non-MainAgent checkpoint. Main executor, policy, and handler errors otherwise propagate.

        Example:
            For an approved MainAgent tool call, the router calls ``main_executor.resume`` with the policy decision (``"approve"`` for ``TOOL_PERMISSION``) and returns ``ResumedMainRun(turn_id, run_id, task_id, executor_result)``; a SubAgent-owned chapter extraction returns ``None`` after its handler resumes."""

        if checkpoint.agent_id == "main-agent":
            result = await self.main_executor.resume(
                str(approval.agent_run_id),
                approval_id=approval.approval_id,
                decision=inline_decision or approval_policy(approval.kind).decision_for(approved),
                reason=reason,
            )
            return ResumedMainRun(
                turn_id,
                str(approval.agent_run_id),
                approval.task_id,
                result,
            )
        for handler in self.handlers:
            if handler.owns(checkpoint):
                extra = {"inline_decision": inline_decision} if inline_decision is not None else {}
                await handler.resume(approval, approved=approved, reason=reason, **extra)
                return None
        raise RuntimeError("approval continuation owner is not configured")

    async def resume_acceptance(
        self,
        approval: ApprovalRecord,
        *,
        approved: bool,
        reason: str,
        turn_id: str,
    ) -> ResumedMainRun:
        """Resume the MainAgent run suspended while awaiting a Task acceptance decision.

        Args:
            approval: Decided acceptance approval whose run and task IDs correlate the resumed result.
            approved: Whether the candidate Task was accepted; the approval policy converts this to the owning Agent's decision token.
            reason: Human rationale forwarded to the MainAgent executor.
            turn_id: Durable turn that owns the acceptance continuation.

        Returns:
            ``ResumedMainRun`` containing ``turn_id``, the approval's run ID and task ID, and the executor's result mapping.

        Example:
            If a proposed chapter-revision Task is accepted, ``resume_acceptance`` resumes its MainAgent run with the acceptance policy's ``"approve"`` decision and returns a ``ResumedMainRun`` correlated to that turn and Task."""

        run_id = str(approval.agent_run_id)
        result = await self.main_executor.resume(
            run_id,
            approval_id=approval.approval_id,
            decision=approval_policy(approval.kind).decision_for(approved),
            reason=reason,
        )
        return ResumedMainRun(turn_id, run_id, approval.task_id, result)


__all__ = [
    "ApprovalContinuationHandler",
    "ApprovalContinuationRouter",
    "SubAgentApprovalHandler",
    "SubAgentApprovalPort",
]
