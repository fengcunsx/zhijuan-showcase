"""Typed projection of durable state that can block a final MainAgent reply."""
from __future__ import annotations

from dataclasses import dataclass

from main_agent.models import ApprovalStatus, SessionState, TaskStatus


_TERMINAL_TASK_STATUSES = frozenset(
    {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}
)


@dataclass(frozen=True)
class TurnBlockers:
    """Pending control-plane work observed at one durable state revision.

        A final reply is legal only when both collections are empty.  Keeping this
        projection independent from event writes makes it safe to reuse in normal,
        resumed, and crash-recovery paths without changing their event ordering.

    Attributes:
        pending_approval_ids: Sorted IDs of approvals still awaiting a decision; for a chapter write requiring review, this may be ``("approval-tool-write-ch12",)``.
        active_task_ids: Sorted IDs of Tasks that have not completed, failed, or been cancelled; for example ``("task-research-ch12",)``.

    Example:
        While chapter research is running and a draft-write approval is pending, the projection can be ``TurnBlockers(("approval-tool-write-ch12",), ("task-research-ch12",))``; final reply is blocked until both finish.

    Args:
        pending_approval_ids: Approval IDs in the pending state, sorted for deterministic equality and event decisions.
        active_task_ids: Nonterminal Task IDs, sorted for deterministic selection of the next active Task.
    """

    pending_approval_ids: tuple[str, ...] = ()
    active_task_ids: tuple[str, ...] = ()

    @classmethod
    def from_state(cls, state: SessionState) -> "TurnBlockers":
        """Build a deterministic snapshot from a materialized session state.

        Args:
            state: Materialized Session projection after applying the current semantic events; for a chapter Turn it contains that Turn's approvals and Tasks.

        Returns:
            A ``TurnBlockers`` snapshot whose approval and Task IDs are sorted; terminal Tasks are excluded.

        Example:
            ``TurnBlockers.from_state(state)`` returns one sorted snapshot for the currently materialized Session state.
        """

        return cls(
            pending_approval_ids=tuple(
                sorted(
                    approval.approval_id
                    for approval in state.approvals.values()
                    if approval.status == ApprovalStatus.PENDING
                )
            ),
            active_task_ids=tuple(
                sorted(
                    task.task_id
                    for task in state.tasks.values()
                    if task.status not in _TERMINAL_TASK_STATUSES
                )
            ),
        )

    @property
    def primary_active_task_id(self) -> str | None:
        """Return the stable task selected for a new MainAgent attempt.

        Returns:
            The lexicographically first active Task ID, such as ``"task-research-ch12"``, or ``None`` when no Task is active.

        Example:
            For active IDs ``("task-outline-ch12", "task-research-ch12")``, ``blockers.primary_active_task_id`` is ``"task-outline-ch12"``.
        """

        return self.active_task_ids[0] if self.active_task_ids else None

    @property
    def allows_final_reply(self) -> bool:
        """Whether no durable approval or task currently blocks a final reply.

        Returns:
            ``True`` only when no approval is pending and no Task is active; otherwise the final reply remains blocked.

        Example:
            ``TurnBlockers((), ()).allows_final_reply`` is ``True``; a projection containing ``"task-research-ch12"`` returns ``False``.
        """

        return not self.pending_approval_ids and not self.active_task_ids


__all__ = ["TurnBlockers"]
