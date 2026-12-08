"""Idempotent user-rejection consequence shared by live and recovered review."""
from typing import Any, Mapping, Protocol

from main_agent.events import EventType, SessionEventDraft
from main_agent.models import ApprovalRecord, ApprovalStatus, SessionState, TaskRecord, TaskStatus


class RejectionEvents(Protocol):
    """Event/CAS port; the application event store owns transactions."""
    def load_state(self, session_id: str) -> SessionState:
        """Read the decision and Task on one application state projection.

        Args:
            session_id: Session owning the rejection.

        Returns:
            Current projection, including the recorded human decision.

        Raises:
            Exception: Missing session or read failures propagate.

        Transactions:
            Implementation owns its read snapshot; this port opens no writes.
        """
        ...
    def append(self, session_id: str, event_type: EventType | str, payload: Mapping[str, Any], *,
               actor: str, event_id: str | None = None, expected_revision: int | None = None,
               turn_id: str | None = None, task_id: str | None = None) -> Any:
        """Commit one stable rejection consequence at its observed revision.

        Args:
            session_id: Session whose event stream is updated.
            event_type: Revision request or exhausted-budget escalation.
            payload: Candidate feedback or escalation data.
            actor: Trusted application consequence owner.
            event_id: Stable approval-derived idempotency key.
            expected_revision: Observed session head for CAS.
            turn_id: Owning Turn correlation.
            task_id: Exact denied candidate's Task.

        Returns:
            Persisted event, including an identical prior append on replay.

        Raises:
            Exception: Identity conflict, CAS or storage failure propagates.

        Transactions:
            Event store owns append/reducer validation and commit/rollback.
        """
        ...


def record_candidate_rejection(store: RejectionEvents, session: str, approval: ApprovalRecord,
                               turn_id: str | None) -> None:
    """Settle a committed denial once, without dispatching an executor.

    Args:
        store: Application event/CAS authority, shared by live and recovery paths.
        session: Session owning the user decision and Task.
        approval: Exact denied candidate identity; persisted decision is authoritative.
        turn_id: Owning Turn for the consequence event.

    Returns:
        None after recording one revision or cap escalation. Already settled or
        superseded candidates are unchanged, including on repeated recovery.

    Raises:
        Exception: Read/CAS/append failures propagate; the decision stays durable
            and the same consequence can be recovered later.

    Transactions:
        Reads state and appends one stable event at its expected revision. The
        event store owns commit/rollback; no wait, model, or child is started.
    """
    state = store.load_state(session)
    task = _unsettled_rejection(state, approval)
    if task is None:
        return
    decided = state.approvals[approval.approval_id]
    draft = _rejection_draft(session, task, decided, turn_id)
    store.append(session, draft.event_type, draft.payload, actor=draft.actor,
        event_id=draft.event_id, expected_revision=state.session.event_revision,
        turn_id=turn_id, task_id=task.task_id)


def _unsettled_rejection(state: SessionState, approval: ApprovalRecord) -> TaskRecord | None:
    decided = state.approvals.get(approval.approval_id)
    task = state.tasks.get(approval.task_id or '')
    if (decided is None or decided.status != ApprovalStatus.DENIED or task is None
            or task.status != TaskStatus.VERIFYING
            or task.candidate_digest != decided.identity.subject_digest):
        return None
    return task


def _rejection_draft(session: str, task: TaskRecord, approval: ApprovalRecord,
                     turn_id: str | None) -> SessionEventDraft:
    reason = approval.decision_reason or 'user rejected candidate'
    if task.revision_count < int(task.acceptance_spec.get('max_revisions', 2)):
        kind = EventType.TASK_REVISION_REQUESTED
        payload = {'candidate_digest': task.candidate_digest,
                   'feedback': {'reason': reason, 'classification': 'user_rejected'}}
    else:
        kind = EventType.TASK_ESCALATED
        payload = {'classification': 'user_rejected', 'reason': reason}
    return SessionEventDraft(kind, payload, 'acceptance-coordinator',
        event_id=f'candidate-rejected:{session}:{approval.approval_id}',
        turn_id=turn_id, task_id=task.task_id)
