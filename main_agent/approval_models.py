"""Typed outcomes shared by approval application components."""

from dataclasses import dataclass

from agent.agent_types import AgentResult


@dataclass(frozen=True)
class ResumedMainRun:
    """Carry the result of resuming a MainAgent run after an approval decision.

    Attributes:
        turn_id: Durable turn that owns the resumed run.
        run_id: MainAgent run identifier passed to the executor.
        task_id: Task associated with the approval, or ``None`` when the approval is not Task-scoped.
        result: Exact ``AgentResult`` returned by the MainAgent executor; its payload is not reshaped by this record.

    Example:
        The router constructs ``ResumedMainRun("turn-12", "run-42", "task-12", result)`` from the owning turn, approval IDs, and the executor's returned ``AgentResult``."""
    turn_id: str
    run_id: str
    task_id: str | None
    result: AgentResult


@dataclass(frozen=True)
class ApprovalOutcome:
    """Report a durable approval decision and any MainAgent continuation that followed it.

    Attributes:
        approval_id: Approval record that was decided.
        approved: Whether the user granted the request.
        grant_id: One-use grant ID for an affirmative decision, or ``None`` for a denial/external outcome that grants no authority.
        resumed_main: MainAgent run result when the MainAgent was resumed, otherwise ``None``.
        resume_turn_id: Paused turn the caller should resume when no MainAgent run result was returned, otherwise ``None``.

    Example:
        A child-run tool approval can return ``ApprovalOutcome("approval-17", True, "grant-approval-17")`` with both continuation fields left ``None``; a resumed MainAgent path fills ``resumed_main`` instead."""
    approval_id: str
    approved: bool
    grant_id: str | None
    resumed_main: ResumedMainRun | None = None
    resume_turn_id: str | None = None


__all__ = ["ApprovalOutcome", "ResumedMainRun"]
