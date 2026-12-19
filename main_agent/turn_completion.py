"""Project one root Agent result into durable Turn events and a public result."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from typing import Callable
from uuid import uuid4

from agent.agent_types import AgentResult
from agent.run_state import RunCheckpoint
from agent.suspension_policies import suspension_policy
from main_agent.events import EventType, SessionEventDraft
from main_agent.effect_approval import EffectApprovalSource
from main_agent.models import TurnStatus
from main_agent.service_commit import CanonicalServiceCoordinator
from main_agent.session_store import SessionStore
from main_agent.turn_blockers import TurnBlockers
from main_agent.turn_result import TurnResult
from main_agent.approval_preview import ApprovalPreviewPort
from agent.decision_requests import PENDING_DECISIONS_PREFIX
from agent.user_question import USER_QUESTION_PREFIX


def _suspension_turn_status(suspension_id: str) -> TurnStatus:
    return (TurnStatus.PAUSED_USER if suspension_id.startswith((PENDING_DECISIONS_PREFIX, USER_QUESTION_PREFIX))
            else TurnStatus.PAUSED_PERMISSION)


@dataclass(frozen=True)
class _StartedCompletionDecision:
    """Decision made after one started Agent run reaches a Turn barrier.

    Attributes:
        branch: Selected transition: ``"suspended"``, ``"pending"``, ``"failed"``, ``"active"``, or ``"reply"``.
        pending_approval_ids: Sorted approval IDs that still block final reply, such as ``("approval-tool-write-ch12",)``.
        active_task_ids: Sorted nonterminal Task IDs, such as ``("task-research-ch12",)``.
        status: Turn status to persist for the selected branch; ``None`` when reply commit is allowed.
        reason: Persisted pause/failure reason, such as ``"durable_decision_required"``.

    Example:
        A run with pending approval ``"approval-tool-write-ch12"`` and active Task ``"task-research-ch12"`` selects ``branch="pending"`` and ``status=TurnStatus.PAUSED_PERMISSION``.

    Args:
        branch: One of the branches returned by ``_decide_started_completion``; the final-reply path uses ``"reply"``.
        pending_approval_ids: Sorted pending approval IDs observed at the Turn barrier.
        active_task_ids: Sorted nonterminal Task IDs observed at the Turn barrier.
        status: Turn pause status for non-reply branches; ``None`` when reply commit is permitted.
        reason: Stable pause/failure reason selected by the branch logic.
    """

    branch: str
    pending_approval_ids: tuple[str, ...] = ()
    active_task_ids: tuple[str, ...] = ()
    status: TurnStatus | None = None
    reason: str = ""


class TurnCompletionService:
    """Own suspension projection, Run completion, barriers, and reply commit.

    Args:
        store: Session event/state boundary that owns transaction batches for Turn completion.
        services: Coordinator that prepares and executes only accepted canonical-service candidates.

    Example:
        MainAgent composition wires the SessionStore and service coordinator so completion can commit Session events only after service acceptance.
    """

    def __init__(
        self,
        *,
        store: SessionStore,
        services: CanonicalServiceCoordinator,
        approval_preview: ApprovalPreviewPort | None = None,
        effect_approval: EffectApprovalSource | None = None,
        approval_reply: Callable[[str, str], str | None] | None = None,
    ) -> None:
        """Initialize instance state and validate constructor inputs.

Args:
    store: Session event/state boundary used for atomic completion event batches.
    services: Canonical-service coordinator used to resolve work before completing the owning Turn.
    approval_preview: Optional redacted display formatter; never changes approval identity.
    effect_approval: Read-only effect-journal authority for reconciliation; no permission is granted.

Returns:
    ``None`` after storing the SessionStore and canonical-service coordinator used by completion transitions.

Example:
    The runtime composes ``TurnCompletionService(store, services)`` once and reuses it for started and resumed Agent runs."""
        self.store = store
        self.services = services
        self.approval_preview = approval_preview
        self.effect_approval = effect_approval
        self.approval_reply = approval_reply

    def _author_reply(self, session: str, turn: str, result: AgentResult) -> AgentResult:
        """Use one host acknowledgement for both the persisted and returned reply."""
        content = self.approval_reply(session, turn) if self.approval_reply else None
        return replace(result, answer=content) if content else result

    async def finish_started(
        self,
        session_id: str,
        turn_id: str,
        run_id: str,
        result: AgentResult,
        *,
        task_id: str | None,
    ) -> TurnResult:
        """Project a newly completed Agent run into the durable Turn state.

        Args:
            session_id: Durable Session receiving the completion events, such as ``"session-novel-17"``.
            turn_id: Turn whose Agent run produced this result, such as ``"turn-chapter-12"``.
            run_id: Durable Agent Run identity used to correlate completion events, such as ``"run-chapter-12"``.
            result: Completed, failed, or suspended Agent result. Shape: ``AgentResult``; example: ``result=AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``.
            task_id: Optional Task associated with the Agent run. Shape: ``str | None``; example: ``task_id=None``.

        Returns:
            Public ``TurnResult`` reloaded after the event branch commits; its status and reply fields reflect the committed Session events.

            A public Turn result reflecting suspension, pause, or final reply.

        Example:
            ``chapter_agent_result = AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``; ``turn_result = await completion.finish_started(session_id="session-novel-17", turn_id="turn-chapter-12", run_id="run-chapter-12", result=chapter_agent_result, task_id="task-research-ch12")`` projects the completed chapter result into the Turn.
        """

        await self._prepare_started_completion(
            session_id,
            turn_id,
            result,
            task_id=task_id,
        )
        decision = self._decide_started_completion(session_id, result)
        if decision.branch == "reply":
            result = self._author_reply(session_id, turn_id, result)
        reply_id = self._persist_started_completion(
            session_id,
            turn_id,
            run_id,
            task_id,
            result,
            decision,
        )
        return self._restore_started_result(
            session_id,
            turn_id,
            result,
            decision,
            reply_id=reply_id,
        )

    async def _prepare_started_completion(
        self,
        session_id: str,
        turn_id: str,
        result: AgentResult,
        *,
        task_id: str | None,
    ) -> None:
        """Apply pre-decision effects for a newly completed Agent run.

        Args:
            session_id: Durable Session receiving the completion events, such as ``"session-novel-17"``.
            turn_id: Turn whose Agent run produced this result, such as ``"turn-chapter-12"``.
            result: Completed or suspended Agent result. Shape: ``AgentResult``; example: ``result=AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``.
            task_id: Optional Task associated with the Agent run. Shape: ``str | None``; example: ``task_id=None``.

        Returns:
            ``None`` after projecting a suspension or completing authorized-service
            preparation before the durable blocker snapshot is read.

        Example:
            ``chapter_agent_result = AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``; ``await completion._prepare_started_completion(session_id="session-novel-17", turn_id="turn-chapter-12", result=chapter_agent_result, task_id="task-research-ch12")`` runs the authorized-service preparation for this completed result.
        """

        if result.status == "suspended":
            checkpoint = RunCheckpoint.from_dict(result.output["checkpoint"])
            self.publish_suspension(
                session_id, turn_id, checkpoint, task_id=task_id
            )
        else:
            await self.services.execute_authorized(session_id)

    def _decide_started_completion(
        self,
        session_id: str,
        result: AgentResult,
    ) -> _StartedCompletionDecision:
        """Choose the Turn branch from one durable blocker snapshot.

        Args:
            session_id: Session whose approvals and Tasks form the barrier. Shape: ``str``; example: ``session_id="session-novel-17"``.
            result: Terminal Agent result for this Run; a completed chapter response carries its final output, while an error result follows the failure path.

        Returns:
            The selected branch and the sorted approval/Task blockers observed from the materialized Session state.

            A typed internal decision describing the required persistence and
            public-result branch.

        Example:
            ``chapter_agent_result = AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``; ``decision = completion._decide_started_completion("session-novel-17", chapter_agent_result)`` selects ``branch="reply"`` when the Session has no pending approvals or active Tasks.
        """

        blockers = TurnBlockers.from_state(self.store.load_state(session_id))
        pending = blockers.pending_approval_ids
        active = blockers.active_task_ids
        if result.status == "suspended":
            reason = result.output.get("suspension", {}).get(
                "reason", "runtime_suspension"
            )
            return _StartedCompletionDecision(
                "suspended",
                pending_approval_ids=pending,
                active_task_ids=active,
                status=_suspension_turn_status(result.output['checkpoint']['suspension']['suspension_id']),
                reason=reason,
            )
        if pending:
            return _StartedCompletionDecision(
                "pending",
                pending_approval_ids=pending,
                active_task_ids=active,
                status=TurnStatus.PAUSED_PERMISSION,
                reason="durable_decision_required",
            )
        if result.status != "completed":
            return _StartedCompletionDecision(
                "failed",
                pending_approval_ids=pending,
                active_task_ids=active,
                status=TurnStatus.PAUSED_USER,
                reason=result.error.message if result.error else result.status,
            )
        if active:
            return _StartedCompletionDecision(
                "active",
                pending_approval_ids=pending,
                active_task_ids=active,
                status=TurnStatus.PAUSED_USER,
                reason="active_tasks_block_final_reply",
            )
        return _StartedCompletionDecision(
            "reply",
            pending_approval_ids=pending,
            active_task_ids=active,
        )

    def _persist_started_completion(
        self,
        session_id: str,
        turn_id: str,
        run_id: str,
        task_id: str | None,
        result: AgentResult,
        decision: _StartedCompletionDecision,
    ) -> str | None:
        """Persist the selected started-run branch at its event boundary.

        Args:
            session_id: Session receiving the events. Shape: ``str``; example: ``session_id="session-novel-17"``.
            turn_id: Turn being paused or completed. Shape: ``str``; example: ``turn_id="turn-chapter-12"``.
            run_id: Agent run used for idempotent event IDs. Shape: ``str``; example: ``run_id="run-chapter-12"``.
            task_id: Optional Task associated with the run. Shape: ``str | None``; example: ``task_id=None``.
            result: Agent result whose status is persisted. Shape: ``AgentResult``; example: ``result=AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``.
            decision: Branch snapshot returned by ``_decide_started_completion``; for a completed result and empty blocker state, it is ``_StartedCompletionDecision("reply")``.

        Returns:
            The committed reply ID, or ``None`` when the branch pauses or fails without publishing a reply.

            The committed reply ID for the final-reply branch, otherwise None.

        Raises:
            RuntimeError: If an internal decision is incomplete or unknown.

        Example:
            ``chapter_agent_result = AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``; with no pending approvals or active Tasks, ``decision = completion._decide_started_completion("session-novel-17", chapter_agent_result)`` has ``decision.branch == "reply"``; ``reply_id = completion._persist_started_completion("session-novel-17", "turn-chapter-12", "run-chapter-12", None, chapter_agent_result, decision)`` then returns the generated reply ID, so ``reply_id is not None``.
        """

        if decision.branch == "suspended":
            if decision.status is None:
                raise RuntimeError("suspended completion has no pause status")
            self._pause(
                session_id,
                turn_id,
                decision.status,
                decision.reason,
            )
            return None
        if decision.branch == "reply":
            return self._persist_reply(
                session_id,
                turn_id,
                run_id,
                task_id,
                result,
            )
        if decision.status is None:
            raise RuntimeError("started completion has no persistence status")
        self._finish_and_pause(
            session_id,
            turn_id,
            run_id,
            task_id,
            result,
            decision.status,
            decision.reason,
        )
        return None

    def _restore_started_result(
        self,
        session_id: str,
        turn_id: str,
        result: AgentResult,
        decision: _StartedCompletionDecision,
        *,
        reply_id: str | None,
    ) -> TurnResult:
        """Restore the public Turn result after branch persistence completes.

        Args:
            session_id: Session containing the Turn. Shape: ``str``; example: ``session_id="session-novel-17"``.
            turn_id: Turn being projected. Shape: ``str``; example: ``turn_id="turn-chapter-12"``.
            result: Agent result used for reply/error fields. Shape: ``AgentResult``; example: ``result=AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``.
            decision: Branch and sorted blocker snapshot produced by ``_decide_started_completion``.
            reply_id: ID returned by final-reply persistence, if any. Shape: ``str | None``; example: ``reply_id=None``.

        Returns:
            Public ``TurnResult`` reloaded after the event branch commits; its status and reply fields reflect the committed Session events.

            The public ``TurnResult`` for the selected branch.

        Raises:
            RuntimeError: If the reply branch did not return a reply ID.

        Example:
            ``chapter_agent_result = AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``; ``decision = completion._decide_started_completion("session-novel-17", chapter_agent_result)``; ``reply_id = completion._persist_started_completion("session-novel-17", "turn-chapter-12", "run-chapter-12", "task-research-ch12", chapter_agent_result, decision)``; ``turn_result = completion._restore_started_result("session-novel-17", "turn-chapter-12", chapter_agent_result, decision, reply_id=reply_id)`` reloads the public responded result.
        """

        if decision.branch == "suspended":
            if decision.status is None:
                raise RuntimeError("Suspended completion requires its persisted Turn status.")
            return TurnResult(
                session_id,
                turn_id,
                decision.status.value,
                reply=result.answer,
                pending_approval_ids=decision.pending_approval_ids,
                active_task_ids=decision.active_task_ids,
            )
        if decision.branch == "pending":
            return TurnResult(
                session_id,
                turn_id,
                TurnStatus.PAUSED_PERMISSION.value,
                pending_approval_ids=decision.pending_approval_ids,
                active_task_ids=decision.active_task_ids,
            )
        if decision.branch == "failed":
            return TurnResult(
                session_id,
                turn_id,
                TurnStatus.PAUSED_USER.value,
                active_task_ids=decision.active_task_ids,
                error=self._error(result),
            )
        if decision.branch == "active":
            return TurnResult(
                session_id,
                turn_id,
                TurnStatus.PAUSED_USER.value,
                active_task_ids=decision.active_task_ids,
            )
        if decision.branch != "reply" or reply_id is None:
            raise RuntimeError("started completion reply was not persisted")
        return self._responded_result(
            session_id,
            turn_id,
            result,
            reply_id,
            pending=decision.pending_approval_ids,
            active=decision.active_task_ids,
        )

    async def finish_resumed(
        self,
        session_id: str,
        turn_id: str,
        run_id: str,
        result: AgentResult,
        *,
        task_id: str | None,
    ) -> TurnResult:
        """Project a resumed Agent run after resolving authorized services.

        Args:
            session_id: Session containing the paused Turn. Shape: ``str``; example: ``session_id="session-novel-17"``.
            turn_id: Turn whose run resumed. Shape: ``str``; example: ``turn_id="turn-chapter-12"``.
            run_id: Durable Agent Run identity used to correlate completion events, such as ``"run-chapter-12"``.
            result: Completed, failed, or suspended resumed result. Shape: ``AgentResult``; example: ``result=AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``.
            task_id: Optional Task associated with the Agent run. Shape: ``str | None``; example: ``task_id=None``.

        Returns:
            Public ``TurnResult`` reloaded after the event branch commits.
            Pending-decision guard waits are PAUSED_USER; genuine candidate
            approvals remain PAUSED_PERMISSION. No approval is inferred from a
            guard pause.

            A public Turn result reflecting renewed suspension, pause, or reply.

        Raises:
            Exception: Validation, persistence or authorized-service failures
                propagate; already committed events remain durable.

        Transactions:
            The store owns event commits and blocker read snapshots. Approval
            publication precedes the Turn pause; no model or wait is resumed here.

        Example:
            ``chapter_agent_result = AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``; ``turn_result = await completion.finish_resumed(session_id="session-novel-17", turn_id="turn-chapter-12", run_id="run-chapter-12", result=chapter_agent_result, task_id="task-research-ch12")`` projects the resumed completed result.
        """

        if result.status == "suspended":
            checkpoint = RunCheckpoint.from_dict(result.output["checkpoint"])
            self.publish_suspension(
                session_id, turn_id, checkpoint, task_id=task_id
            )
            blockers = TurnBlockers.from_state(self.store.load_state(session_id))
            status = _suspension_turn_status(checkpoint.suspension.suspension_id)
            self._pause(
                session_id,
                turn_id,
                status,
                checkpoint.suspension.reason,
            )
            return TurnResult(
                session_id,
                turn_id,
                status.value,
                pending_approval_ids=blockers.pending_approval_ids,
                active_task_ids=blockers.active_task_ids,
            )
        if result.error is None or result.error.code != "durable_main_cancelled":
            await self.services.execute_authorized(session_id)
        active = TurnBlockers.from_state(
            self.store.load_state(session_id)
        ).active_task_ids
        if result.status != "completed" or active:
            self._finish_and_pause(
                session_id,
                turn_id,
                run_id,
                task_id,
                result,
                TurnStatus.PAUSED_USER,
                (
                    "active_tasks_block_final_reply"
                    if active
                    else (result.error.message if result.error else result.status)
                ),
            )
            return TurnResult(
                session_id,
                turn_id,
                TurnStatus.PAUSED_USER.value,
                active_task_ids=active,
                error=self._error(result),
            )
        result = self._author_reply(session_id, turn_id, result)
        return self._finish_and_commit_reply(
            session_id,
            turn_id,
            run_id,
            task_id,
            result,
        )

    def publish_suspension(
        self,
        session_id: str,
        turn_id: str,
        checkpoint: RunCheckpoint,
        *,
        task_id: str | None,
    ) -> None:
        """Persist an approval request represented by a runtime suspension.

        Args:
            session_id: Session receiving the approval request. Shape: ``str``; example: ``session_id="session-novel-17"``.
            turn_id: Turn that owns the suspended Tool call. Shape: ``str``; example: ``turn_id="turn-chapter-12"``.
            checkpoint: Suspended Agent checkpoint whose current Tool call contains the pending approval and exact capability identity.
            task_id: Optional Task associated with the suspended Tool call. Shape: ``str | None``; example: ``task_id=None``.

        Returns:
            ``None`` after appending an approval event for a permission-bearing
            suspension; unrelated suspensions leave Session state unchanged.

        Example:
            When a write Tool suspends, this publishes its approval record from the checkpoint and associates it with ``turn-chapter-12`` and the owning Task.
        """

        suspension = checkpoint.suspension
        if not suspension_policy(suspension.kind).publishes_approval:
            return
        if suspension.kind == 'uncertain_effect':
            self._publish_effect_suspension(session_id, turn_id, checkpoint, task_id)
            return
        current = checkpoint.current_tool_call
        pending = dict(current["pending_approval"])
        assessment = dict(pending.get("assessment") or {})
        self.store.append(
            session_id,
            EventType.APPROVAL_REQUESTED,
            {
                "approval_id": suspension.suspension_id,
                "kind": suspension.kind,
                "identity": {
                    "capability_id": pending["capability_id"],
                    "tool_view_id": pending["tool_view_id"],
                    "arguments_digest": pending["arguments_digest"],
                    "assessment_fingerprint": pending["assessment_fingerprint"],
                    "resource_scope": list(
                        assessment.get("resolved_resources") or ()
                    ),
                    "owner_skill_id": pending.get("owner_skill_id"),
                    "owner_skill_digest": pending.get("owner_skill_digest"),
                    "subject_digest": suspension.subject_digest,
                },
                "risk_summary": str(
                    assessment.get("summary") or suspension.reason
                ),
                "parameter_preview": self.approval_preview(
                    str(pending["capability_id"]), str(pending["arguments_json"])
                ) if self.approval_preview else "",
                "requested_by": "agent-run-coordinator",
            },
            actor="agent-run-coordinator",
            event_id=f"approval-requested:{checkpoint.checkpoint_id}",
            turn_id=turn_id,
            task_id=task_id,
            agent_run_id=checkpoint.run_id,
            tool_call_id=str(current["id"]),
        )

    def _publish_effect_suspension(
        self, session_id: str, turn_id: str, checkpoint: RunCheckpoint,
        task_id: str | None,
    ) -> None:
        if self.effect_approval is None:
            raise ValueError('Effect reconciliation authority is not configured')
        authority = self.effect_approval.resolve(session_id, checkpoint)
        arguments = checkpoint.current_tool_call.get('arguments', {})
        argument_json = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
        self.store.append(
            session_id, EventType.APPROVAL_REQUESTED,
            {
                'approval_id': checkpoint.suspension.suspension_id,
                'kind': checkpoint.suspension.kind,
                'identity': asdict(authority.identity()),
                'effect_identity': asdict(authority),
                'inline_effect_choices': list(checkpoint.suspension.allowed_decisions)
                if 'effect_unknown' in checkpoint.suspension.allowed_decisions else [],
                'risk_summary': checkpoint.suspension.reason,
                'parameter_preview': self.approval_preview(authority.capability_id, argument_json)
                if self.approval_preview else '',
                'requested_by': 'agent-run-coordinator',
            },
            actor='agent-run-coordinator',
            event_id=f'approval-requested:{checkpoint.checkpoint_id}',
            turn_id=turn_id, task_id=task_id, agent_run_id=checkpoint.run_id,
            tool_call_id=authority.tool_call_id,
        )

    def _pause(
        self,
        session_id: str,
        turn_id: str,
        status: TurnStatus,
        reason: str,
    ) -> None:
        """Append a TurnPaused event for a non-final response path.

        Args:
            session_id: Session containing the Turn. Shape: ``str``; example: ``session_id="session-novel-17"``.
            turn_id: Turn to pause. Shape: ``str``; example: ``turn_id="turn-chapter-12"``.
            status: Durable pause status. Shape: ``TurnStatus``; example: ``status=TurnStatus.PAUSED_PERMISSION``.
            reason: Human-readable pause reason. Shape: ``str``; example: ``reason="pending_approval"``.

        Returns:
            ``None`` after appending the TurnPaused event with the supplied status
            and reason.

        Example:
            ``completion._pause("session-novel-17", "turn-chapter-12", TurnStatus.PAUSED_PERMISSION, "durable_decision_required")`` appends the pause event for the unresolved write approval.
        """

        self.store.append(
            session_id,
            EventType.TURN_PAUSED,
            {"status": status.value, "reason": reason},
            actor="turn-coordinator",
            turn_id=turn_id,
        )

    def _finish_and_pause(
        self,
        session_id: str,
        turn_id: str,
        run_id: str,
        task_id: str | None,
        result: AgentResult,
        status: TurnStatus,
        reason: str,
    ) -> None:
        """Atomically finish the Agent run and pause its parent Turn.

        Args:
            session_id: Session receiving both events. Shape: ``str``; example: ``session_id="session-novel-17"``.
            turn_id: Turn being paused. Shape: ``str``; example: ``turn_id="turn-chapter-12"``.
            run_id: Agent run being finished. Shape: ``str``; example: ``run_id="run-chapter-12"``.
            task_id: Optional Task associated with the run. Shape: ``str | None``; example: ``task_id=None``.
            result: Agent result whose status is recorded. Shape: ``AgentResult``; example: ``result=AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``.
            status: Durable Turn pause status. Shape: ``TurnStatus``; example: ``status=TurnStatus.PAUSED_PERMISSION``.
            reason: Explanation persisted with the pause event. Shape: ``str``; example: ``reason="pending_approval"``.

        Returns:
            ``None`` after appending Agent-run completion and TurnPaused events in
            one Session batch.

        Example:
            ``chapter_agent_result = AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``; ``completion._finish_and_pause(session_id="session-novel-17", turn_id="turn-chapter-12", run_id="run-chapter-12", task_id="task-research-ch12", result=chapter_agent_result, status=TurnStatus.PAUSED_PERMISSION, reason="durable_decision_required")`` records completion and pauses the parent Turn while approval remains pending.
        """

        finished: dict[str, str] = {"status": result.status}
        if result.error is not None:
            finished["failure_code"] = result.error.code
        elif result.status == "max_iterations":
            finished["failure_code"] = "max_iterations"

        self.store.append_many(
            session_id,
            (
                SessionEventDraft(
                    EventType.AGENT_RUN_FINISHED,
                    finished,
                    "turn-coordinator",
                    event_id=f"agent-run-finished:{run_id}",
                    turn_id=turn_id,
                    task_id=task_id,
                    agent_run_id=run_id,
                ),
                SessionEventDraft(
                    EventType.TURN_PAUSED,
                    {"status": status.value, "reason": reason},
                    "turn-coordinator",
                    event_id=f"turn-paused:{turn_id}:{run_id}",
                    turn_id=turn_id,
                ),
            ),
        )

    def _persist_reply(
        self,
        session_id: str,
        turn_id: str,
        run_id: str,
        task_id: str | None,
        result: AgentResult,
    ) -> str:
        """Atomically publish Agent-run completion and the final reply event.

        Args:
            session_id: Session receiving both events. Shape: ``str``; example: ``session_id="session-novel-17"``.
            turn_id: Turn receiving the reply. Shape: ``str``; example: ``turn_id="turn-chapter-12"``.
            run_id: Agent run being finished. Shape: ``str``; example: ``run_id="run-chapter-12"``.
            task_id: Optional Task associated with the run. Shape: ``str | None``; example: ``task_id=None``.
            result: Completed Agent result whose answer becomes the reply. Shape: ``AgentResult``; example: ``result=AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``.

        Returns:
            Newly generated reply message ID in the form ``"reply-"`` followed by a 16-character lowercase UUID prefix.

            The generated reply message ID.

        Example:
            ``chapter_agent_result = AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``; ``reply_id = completion._persist_reply(session_id="session-novel-17", turn_id="turn-chapter-12", run_id="run-chapter-12", task_id="task-research-ch12", result=chapter_agent_result)`` atomically appends run completion and the chapter reply.
        """

        reply_id = f"reply-{uuid4().hex[:16]}"
        self.store.append_many(
            session_id,
            (
                SessionEventDraft(
                    EventType.AGENT_RUN_FINISHED,
                    {"status": result.status},
                    "turn-coordinator",
                    event_id=f"agent-run-finished:{run_id}",
                    turn_id=turn_id,
                    task_id=task_id,
                    agent_run_id=run_id,
                ),
                SessionEventDraft(
                    EventType.MAIN_REPLY_COMMITTED,
                    {"message_id": reply_id, "content": result.answer},
                    "main-agent",
                    turn_id=turn_id,
                    event_id=f"reply-event:{session_id}:{turn_id}",
                ),
            ),
        )
        return reply_id

    @staticmethod
    def _responded_result(
        session_id: str,
        turn_id: str,
        result: AgentResult,
        reply_id: str,
        *,
        pending: tuple[str, ...] = (),
        active: tuple[str, ...] = (),
    ) -> TurnResult:
        """Restore the public responded result from a committed reply ID.

        Args:
            session_id: Session containing the Turn. Shape: ``str``; example: ``session_id="session-novel-17"``.
            turn_id: Turn that received the reply. Shape: ``str``; example: ``turn_id="turn-chapter-12"``.
            result: Completed Agent result carrying the answer. Shape: ``AgentResult``; example: ``result=AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``.
            reply_id: Durable reply message ID returned by ``_persist_reply``; it has the form ``"reply-"`` plus 16 lowercase UUID hex characters, e.g. ``"reply-0123456789abcdef"``.
            pending: Approval IDs observed before persistence; this is empty for a committed final reply.
            active: Active Task IDs observed before persistence; reply commit is allowed only when this tuple is empty.

        Returns:
            Public ``TurnResult`` reloaded after the event branch commits; its status and reply fields reflect the committed Session events.

            A responded ``TurnResult`` with the original reply payload.

        Example:
            ``chapter_agent_result = AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``; ``reply_id = completion._persist_reply("session-novel-17", "turn-chapter-12", "run-chapter-12", None, chapter_agent_result)`` yields the production form ``"reply-"`` followed by 16 lowercase UUID hex characters; ``turn_result = TurnCompletionService._responded_result("session-novel-17", "turn-chapter-12", chapter_agent_result, reply_id, pending=(), active=())`` uses that exact bound ID in the public result.
        """

        return TurnResult(
            session_id,
            turn_id,
            "responded",
            result.answer,
            reply_id,
            pending_approval_ids=pending,
            active_task_ids=active,
        )

    def _finish_and_commit_reply(
        self,
        session_id: str,
        turn_id: str,
        run_id: str,
        task_id: str | None,
        result: AgentResult,
        pending: tuple[str, ...] = (),
        active: tuple[str, ...] = (),
    ) -> TurnResult:
        """Atomically finish the Agent run and commit its final reply.

        Args:
            session_id: Session receiving both events. Shape: ``str``; example: ``session_id="session-novel-17"``.
            turn_id: Turn receiving the reply. Shape: ``str``; example: ``turn_id="turn-chapter-12"``.
            run_id: Agent run being finished. Shape: ``str``; example: ``run_id="run-chapter-12"``.
            task_id: Optional Task associated with the run. Shape: ``str | None``; example: ``task_id=None``.
            result: Completed Agent result whose answer becomes the reply. Shape: ``AgentResult``; example: ``result=AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``.
            pending: Approval IDs still pending at the decision point; final reply commit requires this tuple to be empty.
            active: Task IDs still active at the decision point; the reply branch receives an empty tuple.

        Returns:
            Public ``TurnResult`` reloaded after the event branch commits; its status and reply fields reflect the committed Session events.

            A responded ``TurnResult`` containing the generated reply ID.

        Example:
            ``chapter_agent_result = AgentResult(status="completed", answer="Chapter facts saved", iterations=1, output={"chapter_id": "ch.00012"})``; ``turn_result = completion._finish_and_commit_reply("session-novel-17", "turn-chapter-12", "run-chapter-12", "task-research-ch12", chapter_agent_result)`` records the completed run and commits its answer as the Turn reply.
        """

        reply_id = self._persist_reply(
            session_id,
            turn_id,
            run_id,
            task_id,
            result,
        )
        return self._responded_result(
            session_id,
            turn_id,
            result,
            reply_id,
            pending=pending,
            active=active,
        )

    @staticmethod
    def _error(result: AgentResult) -> dict[str, str] | None:
        """Convert an Agent error object to the public result shape.

        Args:
            result: Agent result whose structured error, if any, is projected into the public Turn error mapping.

        Returns:
            Error mapping with stable ``code`` and ``message`` strings, or ``None`` when the Agent result has no error.

            A code/message mapping, or None when the result has no error.

        Example:
            ``from agent.agent_types import AgentError``; ``failed_result = AgentResult(status="failed", error=AgentError("provider_unavailable", "model request failed"))``; ``error = completion._error(failed_result)`` returns the structured code/message mapping.
        """

        if result.error is None:
            return None
        return {"code": result.error.code, "message": result.error.message}


__all__ = ["TurnCompletionService"]
