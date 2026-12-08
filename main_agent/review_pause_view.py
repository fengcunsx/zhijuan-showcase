"""Read-only presentation of the host's unanswered-decision pause."""
from typing import Any

from agent.decision_requests import PENDING_DECISIONS_PREFIX


def pending_decision_notice(state: Any, turn_id: str | None = None) -> str:
    """Return the persisted guard explanation separately from candidate approval.

    Args:
        state: Reduced session snapshot; model narration is never consulted.
        turn_id: Owning Turn, or the session's active Turn when omitted.

    Returns:
        Host reason including request IDs, exact Run/suspension and recovery
        instructions, or an empty string for approval and other pause kinds.

    Raises:
        None for missing Turn/session data.

    Transactions:
        Pure presentation of a supplied snapshot; no reads or writes are opened.
    """
    session = getattr(state, 'session', None)
    identifier = turn_id or getattr(session, 'active_turn_id', None)
    turn = getattr(state, 'turns', {}).get(identifier)
    status = getattr(turn, 'status', '')
    if turn is None or getattr(status, 'value', status) not in {'paused_user', 'paused_permission'}:
        return ''
    reason = getattr(turn, 'pause_reason', '')
    return reason if PENDING_DECISIONS_PREFIX in reason else ''
