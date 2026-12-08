"""Apply user-gated candidate decisions and resume their owning Turn."""

from agent.run_state import RunCheckpoint
from typing import Protocol
from main_agent.approval_continuation import ApprovalContinuationRouter
from main_agent.approval_models import ApprovalOutcome
from main_agent.approval_transitions import ApprovalTransitions
from main_agent.events import EventType
from main_agent.candidate_rejection import record_candidate_rejection
from main_agent.models import ApprovalRecord, TurnStatus
from main_agent.service_commit import CanonicalServiceCoordinator
from main_agent.session_store import SessionStore


class CandidateDecisionContinuation(Protocol):
    """Application workflow after a recorded decision, before MainAgent resumes.

    The decision is already committed. A hook error never rolls it back; the
    recovery owner must invoke the same idempotent workflow after a restart.
    """

    async def __call__(self, session_id: str, task_id: str) -> str | None: ...


class AcceptanceDecisionService:
    """Apply a user's decision to a pending acceptance approval and continue its owning durable turn when possible.

    An approved candidate consumes the supplied grant and either executes a service-mode Task or appends ``TASK_ACCEPTED``. A rejection appends ``TASK_REVISION_REQUESTED`` until the configured revision limit is reached, then appends ``TASK_ESCALATED``. Rejection records feedback only; it never dispatches a replacement executor. The resumed MainAgent relays the recorded decision. If an owning Agent checkpoint is available, the MainAgent run is resumed; otherwise the outcome may identify a paused turn for the caller to resume.

    Example:
        Load ``approval = store.load_state("session-novel-17").approvals["approval-17"]`` and ``checkpoint = main_executor.open_checkpoint("run-ch12-2")``; calling ``await service.resolve("session-novel-17", approval, checkpoint=checkpoint, approved=True, reason="Chapter 12 is ready", grant_id="grant-approval-17")`` records acceptance and returns an outcome naming ``approval-17`` and the resumed MainAgent result."""
    def __init__(
        self,
        *,
        store: SessionStore,
        services: CanonicalServiceCoordinator,
        transitions: ApprovalTransitions,
        continuations: ApprovalContinuationRouter,
        accepted_candidate: CandidateDecisionContinuation | None = None,
    ) -> None:
        """Bind the session store, service-mode executor, transition service, and MainAgent continuation router.

        Args:
            store: Durable session state and event boundary.
            services: Canonical executor for accepted Tasks whose mode is ``service``.
            transitions: Approval transition service shared with the outer approval coordinator.
            continuations: Router that resumes the MainAgent acceptance run.
            accepted_candidate: Optional idempotent host continuation starting
                background commit after exact user acceptance.

        Returns:
            ``None``; stores the supplied collaborators for later decisions.

        Example:
            Composition supplies the shared session store, canonical service coordinator, transition service, and continuation router before routing chapter-candidate approvals to ``resolve``."""
        self.store = store
        self.services = services
        self.transitions = transitions
        self.continuations = continuations
        self.accepted_candidate = accepted_candidate

    async def resolve(
        self,
        session_id: str,
        approval: ApprovalRecord,
        *,
        checkpoint: RunCheckpoint | None,
        approved: bool,
        reason: str,
        grant_id: str,
    ) -> ApprovalOutcome:
        """Apply an already validated acceptance decision, record the Task consequence, and resume or identify the owning turn.

        Args:
            session_id: Session containing the Task and turn.
            approval: Decided acceptance approval; its ``task_id`` selects the candidate Task and its run ID is used for continuation.
            checkpoint: Revalidated MainAgent checkpoint, or ``None`` when no checkpoint is available.
            approved: Whether to accept the candidate. Approval consumes ``grant_id`` and accepts/executes the Task; denial requests revision until the configured maximum, then escalates.
            reason: Human decision rationale. An empty rejection reason becomes ``"user rejected candidate"`` in revision/escalation events.
            grant_id: Grant issued by the outer approval transition; consumed only on an affirmative decision.

        Returns:
            ``ApprovalOutcome`` with approval ID, decision, and grant ID when approved. If an active turn and checkpoint/run are available, ``resumed_main`` contains the resumed MainAgent run; if the turn remains paused without a resumable run, ``resume_turn_id`` identifies it; otherwise those optional fields are ``None``.

        Raises:
            KeyError: The approval's Task ID is absent from the session state. Store, service execution, grant, or continuation errors propagate; writes that occurred before a later error remain governed by the store's append/transaction semantics.

        Example:
            When editor approval accepts candidate chapter 12 and its MainAgent checkpoint is active, ``await service.resolve("session-1", approval, checkpoint=checkpoint, approved=True, reason="Chapter 12 is ready", grant_id="grant-approval-17")`` consumes the grant, records acceptance, resumes the run, and returns an outcome with ``resumed_main`` set."""
        task_id = str(approval.task_id)
        task = self.store.load_state(session_id).tasks[task_id]
        state = self.store.load_state(session_id)
        turn_id = state.session.active_turn_id or task.last_touched_turn_id
        continuation_reason = reason
        if approved:
            self.transitions.consume_grant(
                session_id,
                grant_id,
                approval,
                turn_id=turn_id,
                actor="acceptance-coordinator",
            )
            if task.mode.value == "service":
                await self.services.execute(session_id, task_id)
            else:
                self.store.append(
                    session_id,
                    EventType.TASK_ACCEPTED,
                    {},
                    actor="acceptance-coordinator",
                    turn_id=turn_id,
                    task_id=task_id,
                )
                if self.accepted_candidate is not None:
                    host_notice = await self.accepted_candidate(session_id, task_id)
                    if host_notice:
                        continuation_reason = reason + '\n' + host_notice
        else:
            record_candidate_rejection(self.store, session_id, approval, turn_id)

        current = self.store.load_state(session_id)
        active_turn_id = current.session.active_turn_id
        if active_turn_id and checkpoint is not None and approval.agent_run_id:
            self.transitions.resume_turn_if_paused(session_id, active_turn_id)
            resumed = await self.continuations.resume_acceptance(
                approval,
                approved=approved,
                reason=continuation_reason,
                turn_id=active_turn_id,
            )
            return ApprovalOutcome(
                approval.approval_id,
                approved,
                grant_id if approved else None,
                resumed_main=resumed,
            )
        if (
            active_turn_id
            and current.turns[active_turn_id].status
            in {TurnStatus.PAUSED_PERMISSION, TurnStatus.PAUSED_USER}
        ):
            return ApprovalOutcome(
                approval.approval_id,
                approved,
                grant_id if approved else None,
                resume_turn_id=active_turn_id,
            )
        return ApprovalOutcome(
            approval.approval_id, approved, grant_id if approved else None
        )


__all__ = ["AcceptanceDecisionService"]
