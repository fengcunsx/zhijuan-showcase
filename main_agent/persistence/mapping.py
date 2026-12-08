"""Persistence-owned row decoders for Session control and diagnostics."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from main_agent.events import EventType, SessionEvent


def session_event_from_row(row: sqlite3.Row) -> SessionEvent:
    """Reconstruct a typed lifecycle event from one SQLite event-log row.

    Event names are restored to ``EventType`` and JSON payload text becomes a
    mapping. Correlation IDs and the persisted schema version are preserved.

    Args:
        row: Row selected from ``session_events``. Shape: ``sqlite3.Row``; e.g.,
            the revision-2 ``TurnStarted`` row for ``turn-outline-50``.

    Returns:
        Typed persisted event. Shape: ``SessionEvent``; e.g., an event with
        ``session_id="session-novel-17"``, ``revision=2``,
        ``event_type=EventType.TURN_STARTED``, and ``turn_id="turn-outline-50"``.

    Example:
        ``event = session_event_from_row(row)``
        The reducer consumes this event while replaying state after a snapshot.
    """
    return SessionEvent(
        event_id=str(row["event_id"]),
        session_id=str(row["session_id"]),
        revision=int(row["revision"]),
        event_type=EventType(row["event_type"]),
        occurred_at=str(row["occurred_at"]),
        actor=str(row["actor"]),
        payload=json.loads(row["payload_json"]),
        turn_id=row["turn_id"],
        task_id=row["task_id"],
        agent_run_id=row["agent_run_id"],
        tool_call_id=row["tool_call_id"],
        correlation_id=row["correlation_id"],
        schema_version=int(row["schema_version"]),
    )


def trace_from_row(row: sqlite3.Row) -> dict[str, Any]:
    """Reconstruct one persisted diagnostic trace row as its public mapping.

    The payload is decoded from canonical JSON; sequence and correlation fields
    remain available to ordered trace readers.

    Args:
        row: Row selected from ``trace_events``. Shape: ``sqlite3.Row``; e.g.,
            the ``ToolCallFinished`` trace for the outline write task.

    Returns:
        Trace mapping with sequence, trace/session IDs, type, timestamp,
        correlation IDs, phase/status, and decoded payload. Shape:
        ``dict[str, Any]``; e.g., ``{"trace_seq": 41, "trace_id": "trace-outline-write-50", "session_id": "session-novel-17", "event_type": "ToolCallFinished", "turn_id": "turn-outline-50", "task_id": "task-outline-50", "phase": "tool", "status": "completed", "payload": {"name": "fs.write", "runtime_status": "success"}}``.

    Example:
        ``trace = trace_from_row(row)``
        ``SessionTraceLog.read`` returns these mappings in trace-sequence order.
    """
    return {
        "trace_seq": int(row["trace_seq"]),
        "trace_id": str(row["trace_id"]),
        "session_id": str(row["session_id"]),
        "event_type": str(row["event_type"]),
        "occurred_at": str(row["occurred_at"]),
        "turn_id": row["turn_id"],
        "task_id": row["task_id"],
        "agent_run_id": row["agent_run_id"],
        "tool_call_id": row["tool_call_id"],
        "correlation_id": row["correlation_id"],
        "phase": row["phase"],
        "status": row["status"],
        "payload": json.loads(row["payload_json"]),
    }
