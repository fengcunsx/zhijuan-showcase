"""Read-only, revision-exact receipts for atomic session task mutations."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from agent.run_state import content_digest
from agent.tool_effects import EffectVerification, VerificationState
from agent.tools import ToolCallContext
from main_agent.events import SessionEvent, SessionReducer
from main_agent.models import record_to_dict


class MutationEvents(Protocol):
    """Read ordered events without writing or opening a new transaction."""

    def events(self, session_id: str, *, after_revision: int = 0,
               turn_id: str | None = None, task_id: str | None = None,
               ) -> tuple[SessionEvent, ...]: ...


@dataclass(frozen=True)
class SessionMutationReceipt:
    """A call's immutable identity; embedded in its single mutation event."""

    operation: str
    run_id: str
    tool_call_id: str
    arguments_digest: str

    @property
    def event_id(self) -> str:
        """Derive event identity from caller identity, independent of intent."""
        return 'session-mutation:' + content_digest({
            'run_id': self.run_id, 'tool_call_id': self.tool_call_id,
        })


def mutation_receipt_arguments(
    arguments: Mapping[str, Any], context: ToolCallContext,
) -> dict[str, Any]:
    """Inject trusted call identity after model argument validation.

    Returns:
        Handler arguments with a receipt unavailable in the model schema.
    """
    normalized = {**arguments, 'reason': arguments.get('reason', '')}
    return {**arguments, '_receipt': SessionMutationReceipt(
        operation=context.capability_id, run_id=context.run_id,
        tool_call_id=context.tool_call_id, arguments_digest=content_digest(normalized),
    )}


def verify_mutation_receipt(
    reader: MutationEvents, session_id: str, receipt: SessionMutationReceipt,
    task_id: str,
) -> EffectVerification:
    """Read the exact committed result; never infer success from latest state.

    All mutation data and receipt metadata occupy the same event row. No row
    means NOT_DONE; a conflicting row means UNKNOWN. DONE reconstructs state
    at that row's revision, so subsequent task transitions cannot alter replay.
    This function owns no write transaction.
    """
    events = reader.events(session_id)
    matched = next((event for event in events if event.event_id == receipt.event_id), None)
    if matched is None:
        return EffectVerification(VerificationState.NOT_DONE)
    if (matched.payload.get('_tool_receipt') != asdict(receipt)
            or matched.task_id != task_id or matched.agent_run_id != receipt.run_id
            or matched.tool_call_id != receipt.tool_call_id):
        return EffectVerification(VerificationState.UNKNOWN)
    state = None
    reducer = SessionReducer()
    for event in events:
        state = reducer.apply(state, event)
        if event.event_id == matched.event_id:
            return EffectVerification(VerificationState.DONE, {
                'task': record_to_dict(state.tasks[task_id]), 'revision': event.revision,
            })
    raise ValueError('Mutation event disappeared from an immutable event snapshot')
