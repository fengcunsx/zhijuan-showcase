"""Composed persistence boundary for durable MainAgent Sessions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

from control_plane import ControlDatabase
from main_agent.persistence.schema import SESSION_SCHEMA_SQL
from main_agent.persistence.effect_migration import ensure_effect_schema
from main_agent.persistence.agent_journal import JOURNAL_SCHEMA_SQL
from main_agent.persistence.mailbox import MAILBOX_SCHEMA_SQL
from main_agent.events import EventType, SessionEvent, SessionEventDraft, SessionReducer
from main_agent.models import ApprovalIdentity, GrantRecord, RecoveryPlan, SessionState
from main_agent.persistence.session_events import SessionEventLog
from main_agent.persistence.primitives import (
    IdempotencyConflict,
    RevisionConflict,
    SessionNotFound,
    utc_now,
)
from main_agent.persistence.session_state import SessionStateRepository
from main_agent.session_timeline import SessionTimeline
from main_agent.persistence.traces import SessionTraceLog


class SessionStore:
    """Composed persistence facade for durable session events, snapshots, traces, and timeline reads.

    The event log is authoritative; materialized state and periodic snapshots
    accelerate recovery, while trace rows remain diagnostic observability data.

    Args:
        database_path: SQLite path. Shape: ``str | Path``; e.g.,
            ``Path("novel-workspace/.novelagi/control/main_sessions.sqlite3")``.
        reducer: Event reducer for rebuilding session state. Shape:
            ``SessionReducer | None``; use ``None`` to install the default reducer.
        snapshot_interval: Number of appended events between snapshot checkpoints,
            or ``None`` to disable interval snapshots. Shape: ``int | None``;
            e.g., ``100``.

    Example:
        ``store = SessionStore(database_path=Path("novel-workspace/.novelagi/control/main_sessions.sqlite3"), snapshot_interval=100)``
        A workspace-specific factory can choose the same path with ``for_workspace``.
    """

    def review_returns(self, session_id: str, task_id: str, revision: int) -> tuple[str, ...]:
        """Read persisted MainAgent return reasons across executors in one revision.

        Args:
            session_id: Owning session.
            task_id: Host draft Task.
            revision: User revision whose separate parent returns are shown.

        Returns:
            Ordered reasons from committed MainAgent revise answers.

        Raises:
            ValueError: Persisted mailbox JSON is malformed.
            Exception: Database read errors propagate.

        Transactions:
            Opens a read connection only; no decision or count is written.
        """
        return self.states.review_returns(session_id, task_id, revision)

    def __init__(
        self,
        database_path: str | Path,
        *,
        reducer: SessionReducer | None = None,
        snapshot_interval: int | None = 100,
    ) -> None:
        """Initialize the SQLite session schema and its event, state, trace, and timeline facades.

        Args:
            database_path: Control database path. Shape: ``str | Path``; e.g.,
                ``Path("novel-workspace/.novelagi/control/main_sessions.sqlite3")``.
            reducer: Optional session event reducer. Shape: ``SessionReducer | None``;
                ``None`` creates the default reducer.
            snapshot_interval: Positive event count between snapshots, or ``None``
                to disable them. Shape: ``int | None``; e.g., ``100``.

        Returns:
            ``None``; ``self`` owns the initialized repositories and logs.

        Raises:
            ValueError: If the snapshot interval is zero or negative.

        Example:
            ``store = SessionStore(Path("novel-workspace/.novelagi/control/main_sessions.sqlite3"), snapshot_interval=100)``
            Initialization creates the session schema in that workspace database.
        """
        if snapshot_interval is not None and snapshot_interval <= 0:
            raise ValueError("snapshot_interval must be positive or None")
        self.database = ControlDatabase(database_path)
        ensure_effect_schema(self.database)
        self.path = self.database.path
        self.reducer = reducer or SessionReducer()
        self.snapshot_interval = snapshot_interval
        self.database.initialize(SESSION_SCHEMA_SQL + JOURNAL_SCHEMA_SQL + MAILBOX_SCHEMA_SQL, write_ahead_log=True)
        self.states = SessionStateRepository(self.database, self.reducer)
        self.event_log = SessionEventLog(
            self.database,
            self.reducer,
            self.states,
            snapshot_interval=snapshot_interval,
        )
        self.trace_log = SessionTraceLog(self.database)
        self.timeline_view = SessionTimeline(self.event_log, self.trace_log)

    @staticmethod
    def workspace_database_path(workspace_root: str | Path) -> Path:
        """Return the control database location for a workspace without opening it.

        Args:
            workspace_root: Workspace root path. Shape: ``str | Path``; e.g.,
                ``Path("novel-workspace")`` for a novel workspace checkout.

        Returns:
            Resolved SQLite path. Shape: ``Path``; e.g.,
            ``Path("<resolved>/novel-workspace/.novelagi/control/main_sessions.sqlite3")``.

        Example:
            ``db_path = SessionStore.workspace_database_path(Path("novel-workspace"))``
            The method only computes the path; ``SessionStore`` opens and initializes it.
        """
        root = Path(workspace_root).resolve()
        return root / ".novelagi" / "control" / "main_sessions.sqlite3"

    @classmethod
    def for_workspace(cls, workspace_root: str | Path) -> "SessionStore":
        """Open the workspace's standard MainAgent control database.

        Args:
            workspace_root: Novel workspace root. Shape: ``str | Path``; e.g.,
                ``Path("novel-workspace")``.

        Returns:
            Initialized ``SessionStore`` bound to the workspace control database.
            Shape: ``SessionStore``.

        Example:
            ``store = SessionStore.for_workspace(Path("novel-workspace"))``
            Use the returned store for that workspace's durable user sessions.
        """
        return cls(cls.workspace_database_path(workspace_root))

    def create_session(
        self,
        *,
        session_id: str,
        principal_id: str,
        project_id: str,
        workspace_id: str,
        novel_id: str | None = None,
        primary_world_id: str | None = None,
        permission_profile: Mapping[str, Any] | None = None,
        actor: str = "host",
        event_id: str | None = None,
        occurred_at: str | None = None,
    ) -> SessionEvent:
        """Create the session and its initial durable lifecycle event.

        Args:
            session_id: Stable session ID. Shape: ``str``; e.g., ``"session-novel-17"``.
            principal_id: User or principal owning the session. Shape: ``str``;
                e.g., ``"author-7"``.
            project_id: Project scope. Shape: ``str``; e.g., ``"novel-project"``.
            workspace_id: Workspace scope. Shape: ``str``; e.g., ``"novel-workspace"``.
            novel_id: Optional novel identity. Shape: ``str | None``; e.g., ``"tcjbf"``.
            primary_world_id: Optional primary graph world. Shape: ``str | None``;
                e.g., ``"W0"``.
            permission_profile: Session capability profile. Shape:
                ``Mapping[str, Any] | None``; e.g.,
                ``{"profile_id": "novel-editor", "capabilities": ["fs.read", "fs.write"]}``.
            actor: Event actor. Shape: ``str``; e.g., ``"host"``.
            event_id: Optional idempotency identity for the creation event. Shape:
                ``str | None``; e.g., ``"event-create-session-novel-17"``.
            occurred_at: Optional event timestamp. Shape: ``str | None``; e.g.,
                ``"2026-10-08T09:00:00+08:00"``.

        Returns:
            The persisted ``SessionEvent`` for session creation, including its
            assigned revision. Shape: ``SessionEvent``; revision begins the new
            session's event stream.

        Example:
            ``created = store.create_session(session_id="session-novel-17", principal_id="author-7", project_id="novel-project", workspace_id="novel-workspace", novel_id="tcjbf", primary_world_id="W0", permission_profile={"profile_id": "novel-editor", "capabilities": ["fs.read", "fs.write"]}, actor="host", occurred_at="2026-10-08T09:00:00+08:00")``
            The resulting event establishes the stream before turns are appended.
        """
        return self.event_log.create_session(
            session_id=session_id,
            principal_id=principal_id,
            project_id=project_id,
            workspace_id=workspace_id,
            novel_id=novel_id,
            primary_world_id=primary_world_id,
            permission_profile=permission_profile,
            actor=actor,
            event_id=event_id,
            occurred_at=occurred_at,
        )

    def append(
        self,
        session_id: str,
        event_type: EventType | str,
        payload: Mapping[str, Any],
        *,
        actor: str,
        event_id: str | None = None,
        occurred_at: str | None = None,
        expected_revision: int | None = None,
        turn_id: str | None = None,
        task_id: str | None = None,
        agent_run_id: str | None = None,
        tool_call_id: str | None = None,
        correlation_id: str | None = None,
    ) -> SessionEvent:
        """Append one lifecycle event to a session stream with optional compare-and-swap protection.

        Args:
            session_id: Target session. Shape: ``str``; e.g., ``"session-novel-17"``.
            event_type: Event enum or persisted event name. Shape: ``EventType | str``;
                e.g., ``EventType.TURN_STARTED``.
            payload: Event-specific data. Shape: ``Mapping[str, Any]``; for a turn
                start, ``{}`` is the payload.
            actor: Component or user causing the event. Shape: ``str``; e.g.,
                ``"turn-coordinator"``.
            event_id: Optional idempotency identity. Shape: ``str | None``; e.g.,
                ``"event-start-turn-outline-50"``.
            occurred_at: Optional event timestamp. Shape: ``str | None``; e.g.,
                ``"2026-10-08T09:01:00+08:00"``.
            expected_revision: Optional stream revision for CAS. Shape:
                ``int | None``; e.g., ``1`` when the session was read at revision 1.
            turn_id: Correlated turn. Shape: ``str | None``; e.g., ``"turn-outline-50"``.
            task_id: Correlated task, if applicable. Shape: ``str | None``; e.g.,
                ``"task-outline-50"``.
            agent_run_id: Correlated worker run, if applicable. Shape:
                ``str | None``; e.g., ``"agent-run-outline-50"``.
            tool_call_id: Correlated tool call, if applicable. Shape: ``str | None``;
                e.g., ``"call-outline-write-50"``.
            correlation_id: Cross-system correlation key. Shape: ``str | None``;
                e.g., ``"outline:tcjbf:ch.00050"``.

        Returns:
            Persisted event with assigned revision and correlation fields. Shape:
            ``SessionEvent``.

        Raises:
            SessionNotFound: If the session does not exist.
            RevisionConflict: If ``expected_revision`` no longer matches.
            IdempotencyConflict: If the event ID is reused for different content.

        Example:
            ``event = store.append("session-novel-17", EventType.TURN_STARTED, {}, actor="turn-coordinator", expected_revision=1, turn_id="turn-outline-50", correlation_id="outline:tcjbf:ch.00050")``
            The event advances the session stream by one revision.
        """
        return self.event_log.append(
            session_id,
            event_type,
            payload,
            actor=actor,
            event_id=event_id,
            occurred_at=occurred_at,
            expected_revision=expected_revision,
            turn_id=turn_id,
            task_id=task_id,
            agent_run_id=agent_run_id,
            tool_call_id=tool_call_id,
            correlation_id=correlation_id,
        )

    def current_revision(self, session_id: str) -> int:
        """Read the current event-stream revision for a session.

        Args:
            session_id: Session whose stream is read. Shape: ``str``; e.g.,
                ``"session-novel-17"``.

        Returns:
            Latest committed revision. Shape: ``int``; e.g., ``3`` after session
            creation, turn start, and task creation events.

        Example:
            ``revision = store.current_revision("session-novel-17")``
            Pass this revision as ``expected_revision`` when appending against the same read.
        """
        return self.event_log.current_revision(session_id)

    def append_many(
        self,
        session_id: str,
        drafts: tuple[SessionEventDraft, ...],
        *,
        expected_revision: int | None = None,
    ) -> tuple[SessionEvent, ...]:
        """Append an ordered semantic batch atomically through the event log.

        Args:
            session_id: Session receiving the batch. Shape: ``str``; e.g.,
                ``"session-novel-17"``.
            drafts: Events in semantic order, without assigned revisions. Shape:
                ``tuple[SessionEventDraft, ...]``; e.g.,
                ``(turn_started_draft, task_created_draft)`` for the outline request.
            expected_revision: Optional compare-and-swap revision. Shape:
                ``int | None``; e.g., ``2`` if the batch follows revision 2.

        Returns:
            Persisted events in input order, each with a stream-assigned revision.
            Shape: ``tuple[SessionEvent, ...]``; the two-draft example returns two
            events at consecutive revisions.

        Raises:
            IdempotencyConflict: If draft identities or prior content conflict.
            RevisionConflict: If the expected revision is stale.
            SessionNotFound: If the target session does not exist.

        Example:
            ``events = store.append_many("session-novel-17", (turn_started_draft, task_created_draft), expected_revision=2)``
            The drafts are committed as one event-log transaction.
        """

        return self.event_log.append_many(
            session_id,
            drafts,
            expected_revision=expected_revision,
        )

    def session_ids(self) -> tuple[str, ...]:
        """List stable IDs of sessions present in the event store.

        Returns:
            Session IDs as an immutable tuple. Shape: ``tuple[str, ...]``; e.g.,
            ``("session-novel-17", "session-novel-18")``.

        Example:
            ``ids = store.session_ids()``
            Use the IDs to enumerate recoverable sessions without loading each state.
        """
        return self.event_log.session_ids()

    def events(
        self,
        session_id: str,
        *,
        after_revision: int = 0,
        turn_id: str | None = None,
        task_id: str | None = None,
    ) -> tuple[SessionEvent, ...]:
        """Read persisted events, optionally scoped by revision, turn, or task.

        Args:
            session_id: Session stream to query. Shape: ``str``; e.g.,
                ``"session-novel-17"``.
            after_revision: Exclusive lower revision bound. Shape: ``int``; e.g.,
                ``2`` to read events after the task-created event.
            turn_id: Optional turn filter. Shape: ``str | None``; e.g.,
                ``"turn-outline-50"``.
            task_id: Optional task filter. Shape: ``str | None``; e.g.,
                ``"task-outline-50"``.

        Returns:
            Matching events in stream order. Shape: ``tuple[SessionEvent, ...]``;
            e.g., the chapter-outline turn's ``TurnStarted`` and ``TaskCreated``
            records after revision 2.

        Example:
            ``events = store.events("session-novel-17", after_revision=2, turn_id="turn-outline-50")``
            The returned tuple preserves assigned revision order.
        """
        return self.event_log.read(
            session_id,
            after_revision=after_revision,
            turn_id=turn_id,
            task_id=task_id,
        )

    def load_state(self, session_id: str) -> SessionState:
        """Load the latest materialized state for one session from its events and valid snapshot.

        Args:
            session_id: Session identity to restore. Shape: ``str``; e.g.,
                ``"session-novel-17"``.

        Returns:
            Reconstructed ``SessionState`` with session, turn, task, approval,
            artifact, and other ID-keyed projections. Shape: ``SessionState``.

        Raises:
            SessionNotFound: If the session has no event stream.

        Example:
            ``state = store.load_state("session-novel-17")``
            The task map can then be inspected for ``task-outline-50`` before recovery.
        """
        return self.states.load(session_id)

    def save_snapshot(
        self, session_id: str, *, expected_revision: int | None = None
    ) -> int:
        """Persist a snapshot of the state at the current or expected session revision.

        Args:
            session_id: Session to snapshot. Shape: ``str``; e.g.,
                ``"session-novel-17"``.
            expected_revision: Optional revision that must still be current. Shape:
                ``int | None``; e.g., ``12`` after loading revision 12.

        Returns:
            Revision captured by the persisted snapshot. Shape: ``int``; e.g.,
            ``12`` when the chapter-outline approval event is included.

        Example:
            ``snapshot_revision = store.save_snapshot("session-novel-17", expected_revision=12)``
            The event log remains authoritative if a later snapshot is written.
        """
        return self.states.save_snapshot(
            session_id, expected_revision=expected_revision
        )

    def recover(
        self,
        session_id: str,
        *,
        grant_identity_provider: Callable[
            [GrantRecord], ApprovalIdentity | bool | None
        ]
        | None = None,
        now: str | None = None,
    ) -> RecoveryPlan:
        """Classify interrupted session work without replaying an already committed reply.

        Args:
            session_id: Session whose state is classified. Shape: ``str``; e.g.,
                ``"session-novel-17"``.
            grant_identity_provider: Optional live revalidator for stored grants.
                Shape: ``Callable[[GrantRecord], ApprovalIdentity | bool | None] | None``;
                e.g., a callback that recomputes the outline write identity and
                returns it only if the installed tool view and digest still match.
            now: Optional timestamp used to evaluate expiration. Shape:
                ``str | None``; e.g., ``"2026-10-08T09:10:00+08:00"``.

        Returns:
            ``RecoveryPlan`` separating resumable turns, retryable read tasks,
            unresolved execute tasks, pending approvals, invalidated grants, and
            completed turns. Shape: ``RecoveryPlan``.

        Example:
            ``plan = store.recover("session-novel-17", grant_identity_provider=revalidate_outline_grant, now="2026-10-08T09:10:00+08:00")``
            A pending outline write remains unresolved until its exact approval/grant is revalidated.
        """
        return self.states.recover(
            session_id,
            grant_identity_provider=grant_identity_provider,
            now=now,
        )

    def append_trace(self, event: Any) -> int:
        """Persist one correlated, redacted observability event.

        Args:
            event: Trace event to append. Shape: ``TraceEvent``; e.g., an event
                with ``event_type="tool.completed"``, ``turn_id="turn-outline-50"``,
                ``task_id="task-outline-50"``, and a bounded payload describing
                the outline write result.

        Returns:
            SQLite row ID assigned to the trace. Shape: ``int``; e.g., ``41``.

        Example:
            ``row_id = store.append_trace(TraceEvent(trace_id="trace-outline-write-50", session_id="session-novel-17", event_type="tool.completed", occurred_at="2026-10-08T09:04:00+08:00", payload={"capability": "fs.write", "resource": "outline.md", "status": "success"}, turn_id="turn-outline-50", task_id="task-outline-50"))``
            Sensitive payload values are redacted when persisted.
        """
        return self.trace_log.append(event)

    def traces(
        self,
        session_id: str,
        *,
        turn_id: str | None = None,
        task_id: str | None = None,
        agent_run_id: str | None = None,
    ) -> tuple[dict[str, Any], ...]:
        """Read redacted trace records for a session, optionally filtered by execution identity.

        Args:
            session_id: Session that owns the traces. Shape: ``str``; e.g.,
                ``"session-novel-17"``.
            turn_id: Optional turn filter. Shape: ``str | None``; e.g.,
                ``"turn-outline-50"``.
            task_id: Optional task filter. Shape: ``str | None``; e.g.,
                ``"task-outline-50"``.
            agent_run_id: Optional isolated run filter. Shape: ``str | None``; e.g.,
                ``"agent-run-outline-50"``.

        Returns:
            Trace mappings ordered by insertion. Shape: ``tuple[dict[str, Any], ...]``;
            each mapping includes event identity, correlation IDs, timestamp,
            payload, phase, and status.

        Example:
            ``rows = store.traces("session-novel-17", turn_id="turn-outline-50", task_id="task-outline-50")``
            The result can explain which tool step ran without loading provider traces.
        """
        return self.trace_log.read(
            session_id,
            turn_id=turn_id,
            task_id=task_id,
            agent_run_id=agent_run_id,
        )

    def prune_traces(self, *, before: str, session_id: str | None = None) -> int:
        """Delete trace rows older than a timestamp, optionally for one session only.

        Args:
            before: Exclusive timestamp cutoff. Shape: ``str``; e.g.,
                ``"2026-09-01T00:00:00+08:00"``.
            session_id: Optional session scope. Shape: ``str | None``; e.g.,
                ``"session-novel-17"`` to prune only that session.

        Returns:
            Number of removed trace rows. Shape: ``int``; e.g., ``41``.

        Example:
            ``removed = store.prune_traces(before="2026-09-01T00:00:00+08:00", session_id="session-novel-17")``
            Session events and recovery snapshots are unaffected.
        """
        return self.trace_log.prune(before=before, session_id=session_id)

    def timeline(
        self,
        session_id: str,
        *,
        turn_id: str | None = None,
        task_id: str | None = None,
    ) -> tuple[dict[str, Any], ...]:
        """Read the user-facing lifecycle timeline for a session, turn, or task.

        Args:
            session_id: Session to project. Shape: ``str``; e.g.,
                ``"session-novel-17"``.
            turn_id: Optional turn filter. Shape: ``str | None``; e.g.,
                ``"turn-outline-50"``.
            task_id: Optional task filter. Shape: ``str | None``; e.g.,
                ``"task-outline-50"``.

        Returns:
            Ordered timeline mappings combining lifecycle events and correlated
            traces. Shape: ``tuple[dict[str, Any], ...]``; entries carry a kind,
            timestamp, event/trace identity, and relevant summary fields.

        Example:
            ``items = store.timeline("session-novel-17", turn_id="turn-outline-50")``
            The result shows the user turn, task progress, approval pause, and completion in order.
        """
        return self.timeline_view.read(
            session_id, turn_id=turn_id, task_id=task_id
        )


__all__ = [
    "IdempotencyConflict",
    "RevisionConflict",
    "SessionNotFound",
    "SessionStore",
    "utc_now",
]
