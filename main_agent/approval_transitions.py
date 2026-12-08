"""Session-semantic transitions caused by trusted approval decisions."""

from main_agent.events import EventType
from main_agent.approval_policies import approval_policy
from main_agent.models import ApprovalRecord, TaskStatus, TurnStatus
from main_agent.session_store import SessionStore


class ApprovalTransitions:
    """Append session events that represent trusted approval decisions, paused-task transitions, turn resumption, and one-use grant consumption.

    Each operation delegates event durability to ``SessionStore.append``. This service does not itself wrap the decision event and task transition in a new transaction; the store's event append semantics remain authoritative.

    Example:
        Deciding chapter-save approval ``approval-17`` affirmatively returns ``"grant-approval-17"`` and appends the decision before the paused Task transition."""

    def __init__(self, store: SessionStore) -> None:
        """Bind approval transitions to the durable session store.

        Args:
            store: Boundary used to read current Task and Turn state and append
                correlated Session events.

        Returns:
            ``None`` after retaining the store used by transition methods.

        Example:
            After identity and authorization checks pass, the Turn coordinator
            uses this instance to append approval and related Task events to the
            same Session store.
        """
        self.store = store

    def decide(
        self,
        session_id: str,
        approval: ApprovalRecord,
        *,
        approved: bool,
        decided_by: str,
        reason: str,
        turn_id: str | None,
        inline_decision: str | None = None,
    ) -> str | None:
        """Record a human decision and apply the existing paused-task consequence.

        Effect confirmation records reconciliation only; it never issues a grant.

        Args:
            session_id: Session whose event stream owns the approval.
            approval: Approval record being decided; its approval, task, run, and tool-call IDs are copied into event correlation fields.
            approved: Whether the trusted decision grants the request.
            decided_by: Actor ID recorded both in the decision payload and event actor field.
            reason: Decision rationale stored in the decision event and, on denial, in the task error message.
            turn_id: Owning turn ID for event correlation, or ``None`` when no turn owns the decision.

        Returns:
            Deterministic grant ID for permission-bearing decisions, or ``None``
            for uncertain-effect reconciliation. Each event append owns its
            transaction; continuation remains the caller's responsibility.

        Example:
            Deciding approval ``approval-17`` affirmatively for chapter 12 returns ``"grant-approval-17"`` and appends ``APPROVAL_DECIDED`` before any paused Task transition."""
        grant_id = (
            f"grant-{approval.approval_id}"
            if approval_policy(approval.kind).issues_grant else None
        )
        self.store.append(
            session_id,
            EventType.APPROVAL_DECIDED,
            {
                "approval_id": approval.approval_id,
                "approved": approved,
                **({'grant_id': grant_id, 'remaining_uses': 1} if grant_id else {}),
                "decided_by": decided_by,
                "reason": reason,
                **({"inline_effect_decision": inline_decision} if inline_decision else {}),
            },
            actor=decided_by,
            turn_id=turn_id,
            task_id=approval.task_id,
            agent_run_id=approval.agent_run_id,
            tool_call_id=approval.tool_call_id,
        )
        if not approval_policy(approval.kind).issues_grant:
            return grant_id
        self.transition_paused_task(
            session_id,
            approval,
            approved=approved,
            reason=reason,
            turn_id=turn_id,
        )
        return grant_id

    def transition_paused_task(
        self,
        session_id: str,
        approval: ApprovalRecord,
        *,
        approved: bool,
        reason: str,
        turn_id: str | None,
    ) -> None:
        """Apply the Task consequence of a decision only when the approval names a Task that is currently paused.

        Args:
            session_id: Session containing the Task state and event stream.
            approval: Decision record. A missing ``task_id`` makes this a no-op; a present ID is looked up in the loaded session state.
            approved: ``True`` appends ``TASK_RESUMED`` with an empty payload; ``False`` appends ``TASK_FAILED`` with ``reason="permission_denied"`` and the supplied rationale (or ``"user denied permission"`` when empty).
            reason: Human rationale used in the denial error payload.
            turn_id: Turn ID correlated to the transition, or ``None``.

        Returns:
            ``None``. No task event is appended when ``task_id`` is absent or the stored Task is not ``PAUSED``.

        Example:
            If a chapter-draft Task is ``PAUSED``, denying its approval with reason ``"The scene contradicts the outline"`` appends ``TASK_FAILED`` and records that message; an already completed Task remains unchanged."""
        if not approval.task_id:
            return
        task = self.store.load_state(session_id).tasks[approval.task_id]
        if task.status != TaskStatus.PAUSED:
            return
        event = EventType.TASK_RESUMED if approved else EventType.TASK_FAILED
        payload = {} if approved else {
            "reason": "permission_denied",
            "error": {"message": reason or "user denied permission"},
        }
        self.store.append(
            session_id,
            event,
            payload,
            actor="turn-coordinator",
            turn_id=turn_id,
            task_id=approval.task_id,
            agent_run_id=approval.agent_run_id,
        )

    def resume_turn_if_paused(self, session_id: str, turn_id: str) -> None:
        """Append ``TURN_RESUMED`` only for a turn paused on permission or user input.

        Args:
            session_id: Session containing the turn.
            turn_id: Turn whose current status determines whether the resume event is allowed.

        Returns:
            ``None``; appends an empty-payload ``TURN_RESUMED`` event only when status is ``PAUSED_PERMISSION`` or ``PAUSED_USER``. Other statuses produce no event.

        Example:
            After a chapter-writing permission is approved, a turn in ``PAUSED_PERMISSION`` gets one ``TURN_RESUMED`` event; a turn already ``ACTIVE`` does not get a duplicate resume event."""
        turn = self.store.load_state(session_id).turns[turn_id]
        if turn.status in {TurnStatus.PAUSED_PERMISSION, TurnStatus.PAUSED_USER}:
            self.store.append(
                session_id,
                EventType.TURN_RESUMED,
                {},
                actor="turn-coordinator",
                turn_id=turn_id,
            )

    def consume_grant(
        self,
        session_id: str,
        grant_id: str,
        approval: ApprovalRecord,
        *,
        turn_id: str | None,
        actor: str,
    ) -> None:
        """Append the event that consumes an approval grant and correlate it to the originating approval.

        Args:
            session_id: Session whose event stream owns the grant.
            grant_id: Grant identifier returned by ``decide``.
            approval: Issuing approval record; its task, run, and tool-call IDs are attached to the event.
            turn_id: Turn using the grant, or ``None`` when the use is not associated with a turn.
            actor: Actor ID recorded as the event author.

        Returns:
            ``None``. This method records ``GRANT_CONSUMED`` with payload ``{"grant_id": grant_id}``; it does not itself validate remaining uses.

        Example:
            When the approved chapter save resumes, consuming ``grant-approval-17`` appends ``GRANT_CONSUMED`` correlated to the approval's run and tool call."""
        self.store.append(
            session_id,
            EventType.GRANT_CONSUMED,
            {"grant_id": grant_id},
            actor=actor,
            turn_id=turn_id,
            task_id=approval.task_id,
            agent_run_id=approval.agent_run_id,
            tool_call_id=approval.tool_call_id,
        )


__all__ = ["ApprovalTransitions"]
