"""Public result returned by sequential MainAgent Turn use cases."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TurnResult:
    """Return the durable Turn identity, status, reply, pending approvals, active tasks, and error.

    Attributes:
        session_id: Durable Session identity, such as ``"session-novel-17"``.
        turn_id: Turn identity within that Session, such as ``"turn-chapter-12"``.
        status: Public result status, such as ``"responded"`` after reply commit or ``"paused"`` while an approval is pending.
        reply: Committed assistant reply text; empty while the Turn is paused or failed before reply publication.
        reply_message_id: Committed assistant message ID; ``None`` while paused or when no reply was committed, and a ``reply-`` ID after the reply event is appended.
        pending_approval_ids: Pending approval IDs in the public snapshot, for example ``("approval-tool-write-ch12",)``.
        active_task_ids: Nonterminal Task IDs, for example ``("task-research-ch12",)``.
        error: Structured public error information, or ``None`` when no error occurred.

    Example:
        ``paused = TurnResult("session-novel-17", "turn-chapter-12", "paused", reply="", reply_message_id=None, pending_approval_ids=("approval-tool-write-ch12",))`` has no committed reply ID. After the approval is resolved and the reply event is appended, ``committed = TurnResult("session-novel-17", "turn-chapter-12", "responded", reply="The brass mark appears in the chapter 12 record.", reply_message_id="reply-0123456789abcdef")`` names the concrete committed message.

    Args:
        session_id: Durable Session receiving the Turn, such as ``"session-novel-17"``.
        turn_id: Turn identity within the Session, such as ``"turn-chapter-12"``.
        status: Public status such as ``"paused"``, ``"responded"``, or ``"failed"``.
        reply: Committed assistant reply; leave empty until the final reply event is committed.
        reply_message_id: The committed reply ID, or ``None`` before reply publication; for example, pause results use ``None`` and a committed reply uses an ID such as ``reply-0123456789abcdef``.
        pending_approval_ids: Pending approval IDs blocking final reply, if any.
        active_task_ids: Nonterminal Task IDs blocking final reply, if any.
        error: Structured error mapping for a failed result, or ``None`` on success and pause.
    """
    session_id: str
    turn_id: str
    status: str
    reply: str = ""
    reply_message_id: str | None = None
    pending_approval_ids: tuple[str, ...] = ()
    active_task_ids: tuple[str, ...] = ()
    error: dict[str, Any] | None = None


__all__ = ["TurnResult"]
