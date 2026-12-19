"""Application half of durable SubAgent creation and exact dispatch replay."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Protocol, Callable
from sqlite3 import Connection

from agent.execution import ExecutionPolicyError
from main_agent.events import EventType, SessionEventDraft
from main_agent.session_store import SessionStore


class CreationIdentity(Protocol):
    @property
    def owner_run_id(self) -> str | None: ...


# Bound by the attempt adapter only while executing the parent, including async tasks.
dispatch_guard: ContextVar[Callable[[Connection, str], None] | None] = ContextVar(
    "dispatch_guard", default=None)


@dataclass(frozen=True)
class TaskDispatch:
    """Bind only the Session revision that was validated before preparing the brief."""
    store: SessionStore
    session_id: str
    turn_id: str
    parent_id: str | None
    task_id: str
    definition_id: str
    revision: int
    number: int
    call_id: str = ""

    def validate(self, connection: Connection, request: CreationIdentity) -> None:
        guard = dispatch_guard.get()
        if request.owner_run_id != self.parent_id:
            raise ExecutionPolicyError("stale_parent", "dispatch parent changed")
        if guard is not None:
            guard(connection, self.parent_id or "")

    def events(self, run_id: str) -> tuple[SessionEventDraft, ...]:
        common = dict(actor="turn-coordinator", turn_id=self.turn_id, task_id=self.task_id,
                      agent_run_id=run_id, tool_call_id=self.call_id or None)
        return (
            SessionEventDraft(EventType.TASK_DISPATCHED,
                {"parent_id": self.parent_id, "definition_id": self.definition_id,
                 "attempt": self.number}, event_id=f"dispatch:{run_id}", **common),
            SessionEventDraft(EventType.AGENT_RUN_STARTED,
                {"agent_run_id": run_id, "agent_id": self.definition_id, "task_id": self.task_id},
                event_id=f"started:{run_id}", **common),
        )

    def publish(self, connection: Connection, run_id: str) -> None:
        """Write both events on the caller connection, including the revision CAS."""
        self.store.event_log.append_many_participant(connection, self.session_id, self.events(run_id),
                                                      expected_revision=self.revision)

    def replay(self) -> str | None:
        """Resolve a committed call before using the next business attempt number."""
        if self.call_id:
            for event in self.store.events(self.session_id, turn_id=self.turn_id):
                if (event.event_type == EventType.TASK_DISPATCHED and event.tool_call_id == self.call_id
                        and event.payload.get("parent_id") == self.parent_id):
                    if event.task_id != self.task_id or event.payload["definition_id"] != self.definition_id:
                        raise ExecutionPolicyError("dispatch_conflict", "call already dispatched different work")
                    return event.agent_run_id
        return None
