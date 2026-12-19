"""Plan and execute durable Turn recovery without owning new Turn execution."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, runtime_checkable

from agent.agent_types import AgentResult
from main_agent.approval_identity import GrantIdentityProvider
from main_agent.acceptance_decision import CandidateDecisionContinuation
from main_agent.approval_models import ResumedMainRun
from main_agent.approval_policies import approval_policy
from main_agent.approval_resolution import ApprovalCoordinator
from main_agent.events import EventType, SessionEventDraft
from main_agent.candidate_rejection import record_candidate_rejection
from main_agent.models import RecoveryPlan, SessionState, TaskStatus, TurnRecord, TurnStatus
from main_agent.run_human_view import main_run_failure_message
from main_agent.runtime_contracts import MainRunExecutor
from main_agent.service_commit import CanonicalServiceCoordinator
from main_agent.session_store import SessionStore
from main_agent.turn_blockers import TurnBlockers
from main_agent.turn_completion import TurnCompletionService
from main_agent.turn_result import TurnResult


@runtime_checkable
class ExistingMainRun(Protocol):
    """Optional durable port that attaches to an existing Run without creating one."""

    async def reattach(self, session_id: str, turn_id: str, run_id: str) -> AgentResult | None: ...


_CONTINUE_PROMPT = "Resume the durable turn from current host state; do not replay completed actions."


def _continue_prompt(state, turn) -> str:
    """Attach the last reported failure while preserving the existing resume prefix."""
    prior = next((
        run for run_id in reversed(turn.agent_run_ids)
        if (run := state.agent_runs.get(run_id)) is not None and run.agent_id == "main-agent"
        and run.status != "running"
    ), None)
    if prior is None or not prior.failure_code:
        return _CONTINUE_PROMPT
    reason = main_run_failure_message(prior.failure_code)
    return f"{_CONTINUE_PROMPT}\nPrevious MainAgent failure: {reason}"


@dataclass(frozen=True)
class TurnRecoveryOutcome:
    """Select the recovery result: completed Turn, resumed MainAgent run, or prompt to continue driving.

    Attributes:
        result: Public Turn result when recovery finds a committed reply or pending pause; otherwise ``None``.
        resumed_main: MainAgent continuation returned after the exact approval decision is applied, or ``None``.
        drive_prompt: Instruction for the host to continue driving an interrupted but resumable Turn, or ``None``.

    Example:
        If a write approval is still pending, recovery returns a paused ``TurnResult``; after the approval is decided, it returns ``resumed_main`` for the exact checkpoint or a drive prompt when no run needs resuming.

    Args:
        result: Recovered public Turn result, if one was reconstructed.
        resumed_main: Resumed MainAgent run, if recovery continued one.
        drive_prompt: Host instruction for continuing a resumable Turn, when applicable.
    """
    result: TurnResult | None = None
    resumed_main: ResumedMainRun | None = None
    drive_prompt: str | None = None
    reserved_sequence: int | None = None


class TurnRecoveryService:
    """Recover semantic crash gaps and identify exactly one continuation action.

    Args:
        store: Durable Session state and append-only event boundary used to plan recovery and record semantic repairs.
        main_executor: Durable execution boundary for reading an open MainAgent checkpoint and resuming its exact run.
        approvals: Approval service that revalidates and records the exact persisted approval decision.
        services: Canonical-service coordinator used to resolve accepted service work before MainAgent continuation.
        completion: Completion service used to publish a suspension recovered from an unpublished checkpoint.
        grant_identity_provider: ``GrantIdentityProvider | None``; Shape: ``GrantIdentityProvider | None``; example: ``grant_identity_provider=None``.

    Example:
        Runtime composition supplies the same SessionStore, durable executor, approval coordinator, service coordinator, and completion service used by normal Turn execution.
    """

    def __init__(
        self,
        *,
        store: SessionStore,
        main_executor: MainRunExecutor,
        approvals: ApprovalCoordinator,
        services: CanonicalServiceCoordinator,
        completion: TurnCompletionService,
        grant_identity_provider: GrantIdentityProvider | None,
        accepted_candidate: CandidateDecisionContinuation | None = None,
    ) -> None:
        """Bind the collaborators that own each phase of semantic Turn recovery.

        Args:
            store: Session boundary used to classify persisted state and append recovery events.
            main_executor: Durable executor used to inspect open checkpoints and resume the exact owning Run.
            approvals: Approval service that revalidates decisions against stored checkpoint identity.
            services: Canonical-service coordinator that settles accepted service work before parent continuation.
            completion: Turn-completion boundary used to publish suspensions found in checkpoints but not projected into Session events.
            grant_identity_provider: Optional live validator for whether a persisted grant still matches its capability, view, arguments, and resource scope.

        Returns:
            None. Stores these recovery collaborators; no session state is loaded or changed until ``recover`` is called.

        Example:
            Runtime composition passes the same SessionStore, durable executor, approval coordinator, service coordinator, and completion service used by normal turn handling.
        """
        self.store = store
        self.accepted_candidate = accepted_candidate
        self.main_executor = main_executor
        self.approvals = approvals
        self.services = services
        self.completion = completion
        self.grant_identity_provider = grant_identity_provider

    async def recover(
        self, session_id: str, turn_id: str, *,
        on_continue: Callable[[SessionState, TurnRecord], tuple[SessionEventDraft, ...]] | None = None,
    ) -> TurnRecoveryOutcome:
        """Recover a durable turn and select its single continuation action.

        Args:
            session_id: Durable Session containing the Turn, such as ``"session-novel-17"``.
            turn_id: Identifier of the Turn to recover.
            on_continue: Plan executor releases under the same Session revision
                as TurnResumed, only when creating a fresh MainAgent attempt.

        Returns:
            One ``TurnRecoveryOutcome``: a public Turn result, a resumed MainAgent run, or a prompt for host-driven continuation.

            The committed response, resumed run, or prompt for host-driven recovery.

        Raises:
            RuntimeError: If the turn is completed without a reply or is not resumable.

        Example:
            After restart, ``await recovery.recover("session-novel-17", "turn-chapter-12")`` returns the pending approval result if a write approval is still unresolved; it does not replay the Tool effect.
        """
        plan = self.store.recover(
            session_id,
            grant_identity_provider=self.grant_identity_provider,
        )
        if turn_id in plan.completed_turn_ids:
            turn = plan.state.turns[turn_id]
            reply_message_id = turn.reply_message_id
            if reply_message_id is None:
                raise RuntimeError("completed Turn is missing its committed reply")
            message = plan.state.messages[reply_message_id]
            return TurnRecoveryOutcome(result=TurnResult(
                session_id,
                turn_id,
                "responded",
                message.content,
                message.message_id,
            ))
        chat = await self._resume_review_message(session_id, turn_id, plan)
        if chat is not None:
            return TurnRecoveryOutcome(resumed_main=chat)
        recovered_pause = self._recover_unpublished_suspension(
            session_id, turn_id, plan
        )
        if recovered_pause is not None:
            return TurnRecoveryOutcome(result=recovered_pause)
        if turn_id not in plan.resumable_turn_ids:
            raise RuntimeError("turn is not resumable")
        turn = plan.state.turns[turn_id]
        if turn.status == TurnStatus.PAUSED_PERMISSION and plan.pending_approval_ids:
            blockers = TurnBlockers.from_state(plan.state)
            return TurnRecoveryOutcome(result=TurnResult(
                session_id,
                turn_id,
                TurnStatus.PAUSED_PERMISSION.value,
                pending_approval_ids=plan.pending_approval_ids,
                active_task_ids=blockers.active_task_ids,
            ))

        for run_id in reversed(turn.agent_run_ids):
            resumed = await self._resume_approved_run(
                session_id,
                turn_id,
                turn,
                plan,
                run_id,
            )
            if resumed is not None:
                return TurnRecoveryOutcome(resumed_main=resumed)

        existing = await self._reattach_running_main(session_id, turn_id, plan)
        if existing is not None:
            return existing

        if turn.status in {TurnStatus.PAUSED_PERMISSION, TurnStatus.PAUSED_USER}:
            releases = on_continue(plan.state, turn) if on_continue else ()
            resumed = SessionEventDraft(EventType.TURN_RESUMED, {}, actor="turn-coordinator", turn_id=turn_id)
            self.store.append_many(session_id, (*releases, resumed),
                                   expected_revision=plan.state.session.event_revision)
        return TurnRecoveryOutcome(drive_prompt=_continue_prompt(plan.state, turn))

    async def _reattach_running_main(self, session_id: str, turn_id: str,
                                    plan: RecoveryPlan) -> TurnRecoveryOutcome | None:
        """Project the latest unreported Run before considering any new attempt."""
        if not isinstance(self.main_executor, ExistingMainRun):
            return None
        turn = plan.state.turns[turn_id]
        if not turn.agent_run_ids:
            message = plan.state.messages.get(turn.user_message_id)
            return TurnRecoveryOutcome(drive_prompt=message.content) if message is not None else None
        run_id = next((key for key in reversed(turn.agent_run_ids)
                       if key in plan.state.agent_runs and plan.state.agent_runs[key].agent_id == "main-agent"), None)
        reference = plan.state.agent_runs.get(run_id)
        if reference is None or reference.status != "running":
            return None
        result = await self.main_executor.reattach(session_id, turn_id, run_id)
        if result is not None:
            return TurnRecoveryOutcome(resumed_main=ResumedMainRun(turn_id, run_id, reference.task_id, result))
        sequence = len(turn.agent_run_ids)
        original = plan.state.messages.get(turn.user_message_id)
        prompt = original.content if sequence == 1 and original is not None else _continue_prompt(plan.state, turn)
        if self.main_executor.run_id(session_id, turn_id, prompt, sequence=sequence) != run_id:
            raise RuntimeError("无法从原轮次重建尚未创建的 Run，请检查持久化记录。")
        return TurnRecoveryOutcome(drive_prompt=prompt, reserved_sequence=sequence)

    async def _resume_review_message(self, session_id, turn_id, plan):
        """Resume only a host-recorded chat bound to this exact human checkpoint."""
        for run_id in reversed(plan.state.turns[turn_id].agent_run_ids):
            checkpoint = self.main_executor.open_checkpoint(run_id)
            if checkpoint is None or not checkpoint.suspension.payload.get('human_review'):
                continue
            message = plan.state.messages.get('review-message:' + checkpoint.checkpoint_id)
            approval_id = str(checkpoint.suspension.payload['approval_id'])
            approval = plan.state.approvals.get(approval_id)
            if message is None or approval is None or approval.status.value != 'pending':
                continue
            if plan.state.turns[turn_id].status in {TurnStatus.PAUSED_PERMISSION, TurnStatus.PAUSED_USER}:
                self.store.append(session_id, EventType.TURN_RESUMED, {}, actor='review-chat-host', turn_id=turn_id)
            result = await self.main_executor.resume(run_id, approval_id=approval_id, decision='respond', reason=message.content)
            return ResumedMainRun(turn_id, run_id, None, result)
        return None

    async def _resume_approved_run(
        self,
        session_id: str,
        turn_id: str,
        turn,
        plan: RecoveryPlan,
        run_id: str,
    ) -> ResumedMainRun | None:
        """Resume a MainAgent run whose exact approval has been decided.

        Args:
            session_id: Session containing the durable Turn. Shape: ``str``; example: ``session_id="session-novel-17"``.
            turn_id: Turn being recovered. Shape: ``str``; example: ``turn_id="turn-chapter-12"``.
            turn: Materialized Turn record from the recovery plan, including its status and Agent Run IDs.
            plan: RecoveryPlan containing current Session state, resumable/completed Turn IDs, and pending approvals.
            run_id: MainAgent Run ID considered for exact-checkpoint continuation.

        Returns:
            Resumed run when its decided approval and checkpoint identity still match; otherwise ``None``.

            The resumed run result, or None when this run is not resumable.

        Example:
            When a decided approval still matches ``run-chapter-12``'s checkpoint, recovery resumes that exact run and returns its ``ResumedMainRun``; stale identity returns ``None``.
        """
        run_ref = plan.state.agent_runs.get(run_id)
        if run_ref is None or run_ref.status != "running":
            return None
        checkpoint = (
            self.main_executor.open_checkpoint(run_id)
            or self.main_executor.latest_checkpoint(run_id)
        )
        if checkpoint is None or checkpoint.agent_id != "main-agent":
            return None
        approval = plan.state.approvals.get(
            str(checkpoint.suspension.payload.get("approval_id") or checkpoint.suspension.suspension_id)
        )
        if approval is None or approval.status.value not in {"approved", "denied"}:
            return None
        policy = approval_policy(approval.kind)
        if policy.binds_task_acceptance and approval.task_id:
            await self._settle_recovered_acceptance(
                session_id,
                turn_id,
                approval,
            )
        if turn.status in {TurnStatus.PAUSED_PERMISSION, TurnStatus.PAUSED_USER}:
            self.store.append(
                session_id,
                EventType.TURN_RESUMED,
                {},
                actor="recovery-coordinator",
                turn_id=turn_id,
            )
        result = await self.main_executor.resume(
            run_id,
            approval_id=approval.approval_id,
            decision=self._decision_for_approval(approval),
            reason=approval.decision_reason,
        )
        if approval.status.value == "approved":
            self._consume_active_grant(session_id, turn_id, run_id, approval)
        return ResumedMainRun(
            turn_id,
            run_id,
            approval.task_id,
            result,
        )

    async def _settle_recovered_acceptance(
        self,
        session_id: str,
        turn_id: str,
        approval,
    ) -> None:
        """Complete an approved Task acceptance before resuming its Agent Run.

        Args:
            session_id: Session containing the Task and approval. Shape: ``str``; example: ``session_id="session-novel-17"``.
            turn_id: Turn being recovered. Shape: ``str``; example: ``turn_id="turn-chapter-12"``.
            approval: Decided Task-acceptance record bound to the candidate and acceptance-spec digests.

        Returns:
            ``None`` after executing an accepted service Task or appending ``TASK_ACCEPTED``; stale or non-verifying approvals are a no-op.

            None.

        Example:
            For the accepted chapter candidate, this commits the Task acceptance before the owning MainAgent Run resumes.
        """


        task = self.store.load_state(session_id).tasks[approval.task_id]
        if approval.status.value == 'denied':
            record_candidate_rejection(self.store, session_id, approval, turn_id)
            return
        if approval.status.value != "approved":
            return
        if task.status == TaskStatus.COMPLETED:
            if self.accepted_candidate:
                await self.accepted_candidate(session_id, task.task_id)
            return
        if not task.has_candidate:
            return
        if task.mode.value == "service":
            await self.services.execute(session_id, task.task_id)
            return
        self.store.append(
            session_id,
            EventType.TASK_ACCEPTED,
            {},
            actor="recovery-coordinator",
            turn_id=turn_id,
            task_id=task.task_id,
        )
        if self.accepted_candidate:
            await self.accepted_candidate(session_id, task.task_id)

    @staticmethod
    def _decision_for_approval(approval) -> str:
        """Translate durable approval state into an Agent resume decision.

        Args:
            approval: Durable approval projection with its kind and decided status.

        Returns:
            Policy-selected continuation token, such as ``"approve"`` for a granted tool request or ``"deny"`` for a refused one.

        Example:
            For a decided chapter write approval, ``_decision_for_approval(approval)`` returns the continuation token selected by that approval kind's policy.
        """
        return approval.inline_effect_decision or approval_policy(approval.kind).decision_for(
            approval.status.value == "approved"
        )

    def _recover_unpublished_suspension(
        self,
        session_id: str,
        turn_id: str,
        plan: RecoveryPlan,
    ) -> TurnResult | None:
        """Run the internal ``recover unpublished suspension`` step.

        Args:
            session_id: Durable Session containing the paused Turn, such as ``"session-novel-17"``.
            turn_id: Turn whose checkpoint may have an unpublished approval, such as ``"turn-chapter-12"``.
            plan: RecoveryPlan snapshot containing the Turn and its Agent Run references.

        Returns:
            A paused ``TurnResult`` when an open checkpoint has an unpublished pending approval; otherwise ``None``.

        Example:
            If the checkpoint for ``run-chapter-12`` is suspended but its approval event was not committed, this publishes the approval and returns the paused chapter Turn result.
        """
        turn = plan.state.turns.get(turn_id)
        if turn is None:
            return None
        for run_id in reversed(turn.agent_run_ids):
            run_ref = plan.state.agent_runs.get(run_id)
            if run_ref is None or run_ref.status != "running":
                continue
            checkpoint = self.main_executor.open_checkpoint(run_id)
            if checkpoint is None or checkpoint.agent_id != "main-agent":
                continue
            approval = plan.state.approvals.get(
                str(checkpoint.suspension.payload.get("approval_id") or checkpoint.suspension.suspension_id)
            )
            if approval is None:
                self.completion.publish_suspension(
                    session_id,
                    turn_id,
                    checkpoint,
                    task_id=run_ref.task_id,
                )
                approval = self.store.load_state(session_id).approvals.get(
                    str(checkpoint.suspension.payload.get("approval_id") or checkpoint.suspension.suspension_id)
                )
            if approval is None or approval.status.value != "pending":
                continue
            current = self.store.load_state(session_id)
            if current.turns[turn_id].status != TurnStatus.PAUSED_PERMISSION:
                self.store.append(
                    session_id,
                    EventType.TURN_PAUSED,
                    {
                        "status": TurnStatus.PAUSED_PERMISSION.value,
                        "reason": checkpoint.suspension.reason,
                    },
                    actor="recovery-coordinator",
                    turn_id=turn_id,
                )
                current = self.store.load_state(session_id)
            blockers = TurnBlockers.from_state(current)
            return TurnResult(
                session_id,
                turn_id,
                TurnStatus.PAUSED_PERMISSION.value,
                pending_approval_ids=blockers.pending_approval_ids,
                active_task_ids=blockers.active_task_ids,
            )
        return None

    def _consume_active_grant(
        self,
        session_id: str,
        turn_id: str,
        run_id: str,
        approval,
    ) -> None:
        """Run the internal ``consume active grant`` step.

        Args:
            session_id: Durable Session containing the paused Turn, such as ``"session-novel-17"``.
            turn_id: Turn whose checkpoint may have an unpublished approval, such as ``"turn-chapter-12"``.
            run_id: Durable Agent Run that owns the grant-consuming call, such as ``"run-chapter-12"``.
            approval: Decided approval record whose grant matches the active grant to consume.

        Returns:
            ``None`` after consuming the matching active grant with a Session event; if no active grant matches the approval, no event is appended.

        Example:
            After the approved chapter write resumes, this appends one grant-consumed event correlated to its Session, Turn, Run, and approval.
        """

        for grant in self.store.load_state(session_id).grants.values():
            if grant.approval_id != approval.approval_id or grant.status.value != "active":
                continue
            self.store.append(
                session_id,
                EventType.GRANT_CONSUMED,
                {"grant_id": grant.grant_id},
                actor="recovery-coordinator",
                turn_id=turn_id,
                task_id=approval.task_id,
                agent_run_id=run_id,
                tool_call_id=approval.tool_call_id,
            )


__all__ = ["TurnRecoveryOutcome", "TurnRecoveryService"]
