"""Merged chronological projection of control events and traces."""

from __future__ import annotations

from typing import Any

from main_agent.persistence.session_events import SessionEventLog
from main_agent.persistence.traces import SessionTraceLog


class SessionTimeline:
    """Merge authoritative control events and diagnostic traces into one chronological session view.

    The projection preserves each source record, adds ``stream`` and ``order``,
    and sorts by timestamp. At equal timestamps, control events precede traces;
    revision or trace sequence breaks ties within each stream.

    Args:
        events: Session event reader. Shape: ``SessionEventLog``; e.g., the log
            for ``session-novel-17``.
        traces: Diagnostic trace reader. Shape: ``SessionTraceLog``; e.g., the
            trace log correlated to the same session database.

    Example:
        ``timeline = SessionTimeline(event_log, trace_log)``
        ``SessionStore`` uses it to present turn/task events alongside tool traces.
    """
    def __init__(self, events: SessionEventLog, traces: SessionTraceLog) -> None:
        """Bind the event and trace readers used to build merged timeline projections.

        Args:
            events: Authoritative control-event reader. Shape: ``SessionEventLog``;
                e.g., events for ``session-novel-17``.
            traces: Diagnostic trace reader. Shape: ``SessionTraceLog``; e.g.,
                traces from the same session database.

        Returns:
            ``None``; stores the two readers without loading session data.

        Example:
            ``timeline = SessionTimeline(event_log, trace_log)``
        """
        self.events = events
        self.traces = traces

    def read(
        self,
        session_id: str,
        *,
        turn_id: str | None = None,
        task_id: str | None = None,
    ) -> tuple[dict[str, Any], ...]:
        """Return filtered control events and traces in chronological order.

        Args:
            session_id: Session whose activity is projected. Shape: ``str``; e.g.,
                ``"session-novel-17"``.
            turn_id: Optional turn filter. Shape: ``str | None``; e.g.,
                ``"turn-outline-50"``.
            task_id: Optional task filter. Shape: ``str | None``; e.g.,
                ``"task-outline-50"``.

        Returns:
            Immutable tuple of merged mappings. Shape: ``tuple[dict[str, Any], ...]``;
            each item contains ``stream`` (``control`` or ``trace``), ``order``,
            source fields, and ``occurred_at``. For example, the turn-start event
            has ``stream="control"`` and revision order 2; its tool-completion
            trace has ``stream="trace"`` and its trace sequence.

        Example:
            ``items = timeline.read("session-novel-17", turn_id="turn-outline-50", task_id="task-outline-50")``
            The returned order puts the approval pause and outline write trace at their timestamps.
        """
        control = [
            {"stream": "control", "order": event.revision, **event.to_dict()}
            for event in self.events.read(
                session_id, turn_id=turn_id, task_id=task_id
            )
        ]
        trace = [
            {"stream": "trace", "order": item["trace_seq"], **item}
            for item in self.traces.read(
                session_id, turn_id=turn_id, task_id=task_id
            )
        ]
        return tuple(
            sorted(
                (*control, *trace),
                key=lambda item: (
                    item["occurred_at"],
                    0 if item["stream"] == "control" else 1,
                    item["order"],
                ),
            )
        )
