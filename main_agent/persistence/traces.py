"""Diagnostic Session trace persistence."""

from __future__ import annotations

from typing import Any

from control_plane import ControlDatabase
from .mapping import trace_from_row
from .primitives import SessionNotFound, canonical_json


class SessionTraceLog:
    """Persist redacted diagnostic traces separately from authoritative session events.

    Trace IDs are unique. Re-appending an existing trace ID returns its original
    sequence number; reads preserve insertion order, and pruning touches only
    diagnostic rows.

    Args:
        database: Control database containing session heads and trace rows. Shape:
            ``ControlDatabase``; e.g., the workspace MainAgent database.

    Example:
        ``traces = SessionTraceLog(database)``
        ``SessionStore`` uses this log for observability traces correlated to turns and tasks.
    """
    def __init__(self, database: ControlDatabase) -> None:
        """Bind the trace log to the database containing session and trace tables.

        Args:
            database: Control database used for trace reads and writes. Shape:
                ``ControlDatabase``; e.g., the novel workspace session database.

        Returns:
            ``None``; stores the database reference.

        Example:
            ``trace_log = SessionTraceLog(database)``
        """
        self.database = database

    def append(self, event: Any) -> int:
        """Persist one redacted trace for an existing session or return its prior sequence.

        Events with ``to_dict`` are serialized through that method, which redacts
        sensitive payload values. Mapping inputs must already supply the trace
        fields. This diagnostic write does not append a lifecycle event.

        Args:
            event: Trace event object or mapping. Shape: ``TraceEvent | Mapping[str, Any]``;
                e.g., ``TraceEvent(trace_id="trace-outline-write-50", session_id="session-novel-17", event_type="tool.completed", occurred_at="2026-10-08T09:04:00+08:00", payload={"capability": "fs.write", "resource": "outline.md", "status": "success"}, turn_id="turn-outline-50", task_id="task-outline-50")``.

        Returns:
            Trace sequence number assigned by SQLite, or the existing number if
            that trace ID was already stored. Shape: ``int``; e.g., ``41``.

        Raises:
            SessionNotFound: If the trace references a session that does not exist.
            KeyError: If required trace fields such as ``session_id``, ``trace_id``,
                ``event_type``, or ``occurred_at`` are absent.

        Example:
            ``sequence = trace_log.append(trace_event)``
            Retrying the same trace ID returns the same sequence instead of inserting another row.
        """
        data = event.to_dict() if hasattr(event, "to_dict") else dict(event)
        session_id = str(data["session_id"])
        with self.database.connect() as connection:
            exists = connection.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if exists is None:
                raise SessionNotFound(session_id)
            duplicate = connection.execute(
                "SELECT trace_seq FROM trace_events WHERE trace_id = ?",
                (str(data["trace_id"]),),
            ).fetchone()
            if duplicate is not None:
                return int(duplicate["trace_seq"])
            cursor = connection.execute(
                """
                INSERT INTO trace_events(
                    trace_id, session_id, event_type, occurred_at, turn_id, task_id,
                    agent_run_id, tool_call_id, correlation_id, phase, status,
                    payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(data["trace_id"]),
                    session_id,
                    str(data["event_type"]),
                    str(data["occurred_at"]),
                    data.get("turn_id"),
                    data.get("task_id"),
                    data.get("agent_run_id"),
                    data.get("tool_call_id"),
                    data.get("correlation_id"),
                    data.get("phase"),
                    data.get("status"),
                    canonical_json(data.get("payload", {})),
                ),
            )
            return int(cursor.lastrowid)

    def read(
        self,
        session_id: str,
        *,
        turn_id: str | None = None,
        task_id: str | None = None,
        agent_run_id: str | None = None,
    ) -> tuple[dict[str, Any], ...]:
        """Read traces for a session in insertion order, optionally scoped to an execution.

        Args:
            session_id: Owning session. Shape: ``str``; e.g., ``"session-novel-17"``.
            turn_id: Optional turn filter. Shape: ``str | None``; e.g.,
                ``"turn-outline-50"``.
            task_id: Optional task filter. Shape: ``str | None``; e.g.,
                ``"task-outline-50"``.
            agent_run_id: Optional worker-run filter. Shape: ``str | None``; e.g.,
                ``"agent-run-outline-50"``.

        Returns:
            Trace mappings reconstructed from persisted rows. Shape:
            ``tuple[dict[str, Any], ...]``; each mapping includes trace/session IDs,
            event type, timestamp, correlation fields, phase/status, and redacted payload.

        Example:
            ``rows = trace_log.read("session-novel-17", turn_id="turn-outline-50", task_id="task-outline-50")``
            Use these records to inspect tool progress without changing the event stream.
        """
        clauses = ["session_id = ?"]
        params: list[Any] = [session_id]
        for column, value in (
            ("turn_id", turn_id),
            ("task_id", task_id),
            ("agent_run_id", agent_run_id),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        query = (
            f"SELECT * FROM trace_events WHERE {' AND '.join(clauses)} "
            "ORDER BY trace_seq"
        )
        with self.database.connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return tuple(trace_from_row(row) for row in rows)

    def prune(self, *, before: str, session_id: str | None = None) -> int:
        """Delete trace rows earlier than a cutoff, optionally limited to one session.

        Args:
            before: Exclusive timestamp cutoff. Shape: ``str``; e.g.,
                ``"2026-09-01T00:00:00+08:00"``.
            session_id: Optional session filter. Shape: ``str | None``; e.g.,
                ``"session-novel-17"`` to retain other sessions' traces.

        Returns:
            Number of deleted diagnostic trace rows. Shape: ``int``; e.g., ``41``.

        Example:
            ``deleted = trace_log.prune(before="2026-09-01T00:00:00+08:00", session_id="session-novel-17")``
            Session events and snapshots are not deleted.
        """
        query = "DELETE FROM trace_events WHERE occurred_at < ?"
        params: list[Any] = [before]
        if session_id is not None:
            query += " AND session_id = ?"
            params.append(session_id)
        with self.database.connect() as connection:
            cursor = connection.execute(query, params)
            return int(cursor.rowcount)
