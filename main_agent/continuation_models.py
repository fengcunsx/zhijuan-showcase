"""Persisted continuation and Tool-effect record contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from agent.run_state import RunCheckpoint


class ExecutionState(str, Enum):
    """Enumerate the persisted lifecycle states of a durable tool execution.

    A prepared call may wait for approval, become authorized, start execution, then finish as succeeded or failed. Recovery may mark a started non-idempotent effect ``UNCERTAIN`` rather than replay it.

    Example:
        After a chapter-save call is prepared and paused for approval, ``ExecutionState.WAITING_APPROVAL.value == "waiting_approval"`` is the persisted execution state until a trusted decision authorizes it."""
    PREPARED = "prepared"
    WAITING_APPROVAL = "waiting_approval"
    AUTHORIZED = "authorized"
    EXECUTION_STARTED = "execution_started"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class StoredSuspension:
    """Pair one durable Agent checkpoint with its suspension status and optional serialized decision.

    Attributes:
        checkpoint: Exact ``RunCheckpoint`` holding the suspended invocation, ToolView identity, pending call, and run-local state.
        status: Stored lifecycle string such as ``"open"`` or ``"decided"``.
        decision: Serialized ``SuspensionDecision`` mapping after decision, or ``None`` while open.

    Example:
        After the host records a permission pause, ``StoredSuspension(checkpoint, "open")`` represents that exact checkpoint before the user's decision."""
    checkpoint: RunCheckpoint
    status: str
    decision: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ExecutionRecord:
    """Represent the durable identity, state, version, and result payload for one tool execution.

    Attributes:
        execution_id: Stable ID also used to correlate a suspension/effect journal record.
        session_id: Owning durable Session.
        run_id: Agent Run that issued the call.
        tool_call_id: Provider/tool-call identity within that run.
        state: Persisted lifecycle state from ``ExecutionState``.
        idempotency: Execution replay class, such as ``"idempotent"`` or ``"non_idempotent"``.
        version: Monotonic record version used for state transitions.
        outcome: Structured result mapping retained after execution.

    Example:
        After a chapter-search tool succeeds, its record can have ``state=ExecutionState.SUCCEEDED`` and ``outcome={"tool_status": "success", "matches": ["林弦"]}``; a started non-idempotent chapter write recovered after a crash is instead marked ``UNCERTAIN``."""
    execution_id: str
    session_id: str
    run_id: str
    tool_call_id: str
    state: ExecutionState
    idempotency: str
    version: int
    outcome: Mapping[str, Any]
