"""Trusted approval use-case orchestration."""

from agent.run_state import INLINE_EFFECT_DECISIONS, RunCheckpoint
from main_agent.acceptance_decision import AcceptanceDecisionService, CandidateDecisionContinuation
from main_agent.approval_continuation import (
    ApprovalContinuationHandler,
    ApprovalContinuationRouter,
)
from main_agent.approval_identity import (
    ApprovalIdentityResolver,
    GrantIdentityProvider,
)
from main_agent.approval_models import ApprovalOutcome, ResumedMainRun
from main_agent.effect_approval import EffectApprovalSource
from main_agent.models import ApprovalKind
from main_agent.approval_policies import (
    ApprovalContinuationRoute,
    ApprovalPolicy,
    approval_policy,
)
from main_agent.approval_transitions import ApprovalTransitions
from main_agent.runtime_contracts import MainRunExecutor
from main_agent.service_commit import CanonicalServiceCoordinator
from main_agent.session_store import SessionStore


class ApprovalCoordinator:
    """Coordinate trusted approval decisions across identity checks, durable events, and continuation owners.

    The approval is looked up from the session store and must still be pending. An affirmative decision is rejected when its saved identity no longer revalidates. After recording the decision, the coordinator dispatches by the registered approval continuation route.

    Example:
        Approving ``approval-17`` for the chapter-12 MainAgent checkpoint with ``await coordinator.decide("session-novel-17", "approval-17", approved=True, decided_by="author-7", reason="The revised scene is ready")`` returns an ``ApprovalOutcome`` naming that approval and its continuation result."""

    def __init__(
        self,
        *,
        store: SessionStore,
        identities: ApprovalIdentityResolver,
        transitions: ApprovalTransitions,
        continuations: ApprovalContinuationRouter,
        acceptance: AcceptanceDecisionService,
    ) -> None:
        """Bind the durable store and services that revalidate, record, and continue approvals.

        Args:
            store: Session boundary for pending approvals and active turns.
            identities: Resolver checking approval identity against its Task,
                checkpoint, or external authority.
            transitions: Service appending approval, Task, Turn, and Grant events.
            continuations: Router for MainAgent and specialized child-run continuation.
            acceptance: Application service for candidate Task decisions.

        Returns:
            ``None`` after retaining collaborators used to process approval decisions.

        Example:
            Composition provides the same continuation router used by acceptance
            decisions, so both paths resume MainAgent-owned Runs through one executor.
        """

        self.store = store
        self.identities = identities
        self.transitions = transitions
        self.continuations = continuations
        self.acceptance = acceptance

    async def decide(
        self,
        session_id: str,
        approval_id: str,
        *,
        approved: bool,
        decided_by: str,
        reason: str = "",
        inline_decision: str | None = None,
    ) -> ApprovalOutcome:
        """Revalidate and durably record a pending approval, then route its continuation.

        Args:
            session_id: Session that owns the approval.
            approval_id: Exact approval key in the loaded session state.
            approved: Human decision polarity. Approval requires successful identity
                revalidation; denial is recorded even if revalidation fails.
            decided_by: Principal recorded as the decision actor.
            reason: Rationale persisted with the decision and passed to continuation;
                defaults to an empty string.

        Returns:
            ``ApprovalOutcome`` containing the approval ID and polarity, an affirmative
            grant ID only when approved, and a resumed MainAgent result for a MainAgent
            tool continuation. Child-run continuation does not populate that MainAgent
            result; external routing returns the decision outcome alone.

        Raises:
            RuntimeError: If the approval is absent/already decided, an affirmative
            identity cannot be revalidated, a required owner/checkpoint/turn is missing,
            or continuation rejects it. Decision events may already be durable when a
            continuation error propagates.

        Example:
            Approving pending chapter-save approval ``approval-17`` records the actor
            and rationale, resumes its exact owning run, and returns an outcome whose
            ``approval_id`` is ``"approval-17"`` and whose ``grant_id`` is the newly
            issued grant when the continuation route consumes one.
        """

        state = self.store.load_state(session_id)
        approval = state.approvals.get(approval_id)
        if approval is None or approval.status.value != "pending":
            raise RuntimeError("approval is missing or already decided")

        validation = self.identities.resolve(state, approval)
        if (approved or approval.kind is ApprovalKind.UNCERTAIN_EFFECT) and not validation.valid:
            raise RuntimeError("approval identity could not be revalidated")
        inline_decision = self._inline_decision(approval.kind, validation.checkpoint, approved, inline_decision)

        turn_id = state.session.active_turn_id
        grant_id = self.transitions.decide(
            session_id,
            approval,
            approved=approved,
            decided_by=decided_by,
            reason=reason,
            turn_id=turn_id,
            inline_decision=inline_decision,
        )
        policy = approval_policy(approval.kind)
        if policy.continuation_route == ApprovalContinuationRoute.TASK_ACCEPTANCE:
            assert grant_id is not None
            return await self._resolve_acceptance(
                session_id, approval, validation.checkpoint,
                approved=approved, reason=reason, grant_id=grant_id,
            )
        if policy.continuation_route == ApprovalContinuationRoute.AGENT_TOOL:
            return await self._resolve_agent_tool(
                session_id, approval, validation.checkpoint, policy,
                approved=approved, reason=reason, grant_id=grant_id,
                turn_id=turn_id, inline_decision=inline_decision,
            )
        return ApprovalOutcome(approval_id, approved, grant_id if approved else None)

    @staticmethod
    def _inline_decision(
        kind: ApprovalKind, checkpoint: RunCheckpoint | None, approved: bool, choice: str | None,
    ) -> str | None:
        """Validate the choice against the exact suspension, including legacy requests."""
        if kind is not ApprovalKind.UNCERTAIN_EFFECT:
            if choice is not None:
                raise ValueError("inline effect decisions require an uncertain effect approval")
            return None
        if checkpoint is None:
            raise ValueError("inline effect approval has no owning checkpoint")
        allowed = checkpoint.suspension.allowed_decisions
        if choice is None:
            choice = "confirm_effect" if approved else "effect_unknown"
            if choice == "effect_unknown" and choice not in allowed:
                choice = "cancel"
        elif choice not in INLINE_EFFECT_DECISIONS or approved != (choice == "confirm_effect"):
            raise ValueError("invalid inline effect decision")
        if choice not in allowed:
            raise ValueError("inline effect decision is not allowed for this checkpoint")
        return choice

    async def _resolve_acceptance(
        self,
        session_id,
        approval,
        checkpoint,
        *,
        approved: bool,
        reason: str,
        grant_id: str,
    ) -> ApprovalOutcome:
        """Delegate a candidate-acceptance decision to the application service after requiring its owning Task.

        Args:
            session_id: Session that contains the acceptance Task.
            approval: Decided acceptance approval; its Task ID must be present.
            checkpoint: Revalidated MainAgent checkpoint, or ``None`` when no run checkpoint was recovered.
            approved: Whether the candidate was accepted.
            reason: Human rationale for acceptance or requested revision.
            grant_id: One-use grant created while recording an affirmative decision; the acceptance service consumes it only on approval.

        Returns:
            The ``ApprovalOutcome`` produced by ``AcceptanceDecisionService.resolve``. It may contain a resumed MainAgent result, a turn ID to resume later, or only the durable decision identifiers.

        Raises:
            RuntimeError: The approval has no owning Task; service or continuation errors propagate.

        Example:
            Accepting the candidate for chapter-revision Task ``task-12`` delegates the exact approval, its revalidated checkpoint, and ``grant-approval-17`` to the acceptance service; a successful result carries the resumed turn/run if that checkpoint is still active."""

        if not approval.task_id:
            raise RuntimeError("Task acceptance approval has no owning Task")
        return await self.acceptance.resolve(
            session_id,
            approval,
            checkpoint=checkpoint,
            approved=approved,
            reason=reason,
            grant_id=grant_id,
        )

    async def _resolve_agent_tool(
        self,
        session_id,
        approval,
        checkpoint,
        policy: ApprovalPolicy,
        *,
        approved: bool,
        reason: str,
        grant_id: str | None,
        turn_id: str | None,
        inline_decision: str | None,
    ) -> ApprovalOutcome:
        """Resume a tool approval through the exact validated checkpoint and consume its grant when policy requires it.

        Args:
            session_id: Session containing the approval and owning turn.
            approval: Decided tool approval with an Agent Run ID and correlated tool call.
            checkpoint: Revalidated checkpoint for that Agent Run; it must not be ``None``.
            policy: Policy for the approval kind, including whether a successful resume consumes the grant.
            approved: Decision polarity passed to the continuation router.
            reason: Human rationale passed to the resumed Agent.
            grant_id: Grant produced by the durable decision event.
            turn_id: Active owning turn; required for tool approval continuation.

        Returns:
            ``ApprovalOutcome`` containing the approval ID, decision, an affirmative grant ID (otherwise ``None``), and the ``ResumedMainRun`` when the MainAgent owned the checkpoint. A child-run result is represented by ``resumed_main=None``.

        Raises:
            RuntimeError: The Agent Run ID/checkpoint is missing or no active owning turn exists. Continuation failures propagate after the turn-resume event may have been appended.

        Example:
            An approved ``TOOL_PERMISSION`` for the chapter save resumes the checkpoint with the policy token ``"approve"`` and, because that policy consumes grants, appends ``GRANT_CONSUMED`` before returning the outcome."""

        if not approval.agent_run_id or checkpoint is None:
            raise RuntimeError("Tool approval has no owning Agent checkpoint")
        if turn_id is None:
            raise RuntimeError("Tool approval has no active owning turn")
        self.transitions.resume_turn_if_paused(session_id, turn_id)
        resumed = await self.continuations.resume_tool(
            approval,
            checkpoint,
            approved=approved,
            reason=reason,
            turn_id=turn_id,
            inline_decision=inline_decision,
        )
        if approved and policy.consumes_grant_on_resume:
            assert grant_id is not None
            self.transitions.consume_grant(
                session_id,
                grant_id,
                approval,
                turn_id=turn_id,
                actor="agent-run-coordinator",
            )
        return ApprovalOutcome(
            approval.approval_id,
            approved,
            grant_id if approved else None,
            resumed_main=resumed,
        )


def create_approval_coordinator(
    *,
    store: SessionStore,
    main_executor: MainRunExecutor,
    services: CanonicalServiceCoordinator,
    continuation_handlers: tuple[ApprovalContinuationHandler, ...] = (),
    grant_identity_provider: GrantIdentityProvider | None = None,
    accepted_candidate: CandidateDecisionContinuation | None = None,
    effect_approval: EffectApprovalSource | None = None,
) -> ApprovalCoordinator:
    """Compose the approval application service from a shared store, MainAgent executor, canonical service coordinator, and optional child handlers.

    Args:
        store: Durable SessionStore used for approval and Task events.
        main_executor: MainAgent run-resume port used by identity validation and continuation routing.
        services: Canonical service executor used for accepted service-mode Tasks.
        continuation_handlers: Ordered handlers for non-MainAgent checkpoints; defaults to no specialized handlers.
        grant_identity_provider: Optional authority that revalidates externally backed grants.
        effect_approval: Read-only authority binding reconciliation to its effect
            journal and current checkpoint. It cannot issue permissions.
        accepted_candidate: Optional idempotent host continuation after exact
            candidate acceptance; rejection only records revision feedback.

    Returns:
        An ``ApprovalCoordinator`` wired to an ``ApprovalIdentityResolver``, one shared ``ApprovalTransitions`` object, one ``ApprovalContinuationRouter``, and an ``AcceptanceDecisionService`` that shares those transitions and continuations.

    Example:
        Runtime composition calls ``create_approval_coordinator(store=session_store, main_executor=main_executor, services=service_coordinator, continuation_handlers=(subagent_handler,))``; the returned coordinator routes a chapter Task acceptance and child tool approvals through the same durable session boundary."""
    transitions = ApprovalTransitions(store)
    continuations = ApprovalContinuationRouter(
        main_executor, continuation_handlers
    )
    return ApprovalCoordinator(
        store=store,
        identities=ApprovalIdentityResolver(
            main_executor, external_identity=grant_identity_provider,
            effect_approval=effect_approval,
        ),
        transitions=transitions,
        continuations=continuations,
        acceptance=AcceptanceDecisionService(
            store=store,
            services=services,
            transitions=transitions,
            continuations=continuations,
            accepted_candidate=accepted_candidate,
        ),
    )


__all__ = [
    "ApprovalCoordinator",
    "ApprovalOutcome",
    "GrantIdentityProvider",
    "ResumedMainRun",
    "create_approval_coordinator",
]
