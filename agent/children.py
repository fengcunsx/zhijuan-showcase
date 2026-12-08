"""Optional child-boundary port; no durable implementation enters the runner."""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from agent.agent_types import AgentResult


@dataclass(frozen=True)
class ChildrenStatus:
    """Current direct children and mail that takes priority over sleeping."""

    children: tuple[str, ...]
    pending_decisions: bool = False
    pending_completions: bool = False


@runtime_checkable
class ChildrenBoundary(Protocol):
    """A fenced, transactionally rechecked internal suspension capability."""

    def children_status(self) -> ChildrenStatus: ...

    def try_suspend_children(self, result: AgentResult) -> bool:
        """Commit the entire suspension or return False after complete rollback."""
        ...
