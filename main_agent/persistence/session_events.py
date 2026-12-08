"""Append-only Session control-event log and revision index."""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Mapping, Sequence
from uuid import uuid4

from control_plane import ControlDatabase
from main_agent.events import EventType, SessionEvent, SessionEventDraft, SessionReducer
from .mapping import session_event_from_row
from .primitives import (
    IdempotencyConflict,
    RevisionConflict,
    SessionNotFound,
    canonical_json,
    utc_now,
)
from .session_state import SessionStateRepository


class SessionEventLog:
    """Append-only lifecycle event log for durable MainAgent sessions.

    It normalizes event drafts, validates idempotent replay and expected
    revisions, applies each event through the reducer, then inserts the event
    rows and updates the session head within one transaction. Snapshot writes
    share that transaction when an interval boundary is reached.

    Args:
        database: Control database owning session tables. Shape:
            ``ControlDatabase``; e.g., the workspace MainAgent SQLite database.
        reducer: Event reducer applied before each event is committed. Shape:
            ``SessionReducer``; the reducer used by the matching state repository.
        states: State repository for consistent load/rebuild and snapshots. Shape:
            ``SessionStateRepository``.
        snapshot_interval: Revision interval for automatic snapshots. Shape:
            ``int | None``; e.g., ``100`` or ``None`` to disable automatic snapshots.

    Example:
        ``log = SessionEventLog(database, reducer, states, snapshot_interval=100)``
        ``SessionStore`` delegates session event writes and reads to this log.
    """
    def __init__(
        self,
        database: ControlDatabase,
        reducer: SessionReducer,
        states: SessionStateRepository,
        *,
        snapshot_interval: int | None,
    ) -> None:
        """Bind the event log to the database, reducer, state repository, and snapshot cadence.

        Args:
            database: Control database used by the caller-owned write transaction.
                Shape: ``ControlDatabase``; e.g., the workspace session database.
            reducer: Semantic event reducer. Shape: ``SessionReducer``; same
                reducer used to rebuild session state.
            states: Repository used to read current state and write snapshots. Shape:
                ``SessionStateRepository``.
            snapshot_interval: Number of revisions between snapshots, or ``None``.
                Shape: ``int | None``; e.g., ``100``.

        Returns:
            ``None``; stores these collaborators without opening a transaction.

        Example:
            ``log = SessionEventLog(database, reducer, states, snapshot_interval=100)``
        """
        self.database = database
        self.reducer = reducer
        self.states = states
        self.snapshot_interval = snapshot_interval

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
        """Create a session by appending its first ``SessionCreated`` event at revision 1.

        Args:
            session_id: New stable session ID. Shape: ``str``; e.g.,
                ``"session-novel-17"``.
            principal_id: User who owns the session. Shape: ``str``; e.g.,
                ``"author-7"``.
            project_id: Project identity. Shape: ``str``; e.g., ``"novel-project"``.
            workspace_id: Workspace identity. Shape: ``str``; e.g.,
                ``"novel-workspace"``.
            novel_id: Optional novel identity. Shape: ``str | None``; e.g., ``"tcjbf"``.
            primary_world_id: Optional graph world. Shape: ``str | None``; e.g.,
                ``"W0"``.
            permission_profile: Capabilities recorded with the new session. Shape:
                ``Mapping[str, Any] | None``; e.g.,
                ``{"profile_id": "novel-editor", "capabilities": ["fs.read", "fs.write"]}``.
            actor: Event actor. Shape: ``str``; e.g., ``"host"``.
            event_id: Optional idempotency ID. Shape: ``str | None``; e.g.,
                ``"event-create-session-novel-17"``.
            occurred_at: Optional event timestamp. Shape: ``str | None``; e.g.,
                ``"2026-10-08T09:00:00+08:00"``.

        Returns:
            Persisted creation event with revision 1. Shape: ``SessionEvent``;
            its payload contains the principal, project, workspace, novel, world,
            and permission profile.

        Raises:
            IdempotencyConflict: If the creation event ID was reused with different data.
            RevisionConflict: If this session ID already exists.

        Example:
            ``event = log.create_session(session_id="session-novel-17", principal_id="author-7", project_id="novel-project", workspace_id="novel-workspace", novel_id="tcjbf", primary_world_id="W0", permission_profile={"profile_id": "novel-editor", "capabilities": ["fs.read", "fs.write"]}, occurred_at="2026-10-08T09:00:00+08:00")``
        """
        return self.append(
            session_id,
            EventType.SESSION_CREATED,
            {
                "principal_id": principal_id,
                "project_id": project_id,
                "workspace_id": workspace_id,
                "novel_id": novel_id,
                "primary_world_id": primary_world_id,
                "permission_profile": dict(permission_profile or {}),
            },
            actor=actor,
            event_id=event_id,
            occurred_at=occurred_at,
            expected_revision=0,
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
        """Append one semantic event by delegating to the atomic batch path.

        Args:
            session_id: Target session. Shape: ``str``; e.g., ``"session-novel-17"``.
            event_type: Lifecycle event. Shape: ``EventType | str``; e.g.,
                ``EventType.TURN_STARTED``.
            payload: Event transition data. Shape: ``Mapping[str, Any]``; e.g.,
                ``{}`` for ``TurnStarted``.
            actor: Component or principal producing the event. Shape: ``str``; e.g.,
                ``"turn-coordinator"``.
            event_id: Optional idempotency identity. Shape: ``str | None``; e.g.,
                ``"event-start-turn-outline-50"``.
            occurred_at: Optional timestamp. Shape: ``str | None``; e.g.,
                ``"2026-10-08T09:01:00+08:00"``.
            expected_revision: Optional revision CAS. Shape: ``int | None``; e.g.,
                ``1`` after session creation.
            turn_id: Correlated turn. Shape: ``str | None``; e.g.,
                ``"turn-outline-50"``.
            task_id: Correlated task. Shape: ``str | None``; e.g.,
                ``"task-outline-50"``.
            agent_run_id: Correlated run. Shape: ``str | None``; e.g.,
                ``"agent-run-outline-50"``.
            tool_call_id: Correlated tool call. Shape: ``str | None``; e.g.,
                ``"call-outline-write-50"``.
            correlation_id: Cross-system correlation key. Shape: ``str | None``;
                e.g., ``"outline:tcjbf:ch.00050"``.

        Returns:
            Persisted event with assigned stream revision. Shape: ``SessionEvent``.

        Raises:
            IdempotencyConflict: If an event ID already names different content.
            RevisionConflict: If expected revision is stale.
            SessionNotFound: If the session does not exist.

        Example:
            ``event = log.append("session-novel-17", EventType.TURN_STARTED, {}, actor="turn-coordinator", expected_revision=1, turn_id="turn-outline-50", correlation_id="outline:tcjbf:ch.00050")``
        """
        return self.append_many(
            session_id,
            (
                SessionEventDraft(
                    event_type=event_type,
                    payload=payload,
                    actor=actor,
                    event_id=event_id,
                    occurred_at=occurred_at,
                    turn_id=turn_id,
                    task_id=task_id,
                    agent_run_id=agent_run_id,
                    tool_call_id=tool_call_id,
                    correlation_id=correlation_id,
                ),
            ),
            expected_revision=expected_revision,
        )[0]

    def append_many(
        self,
        session_id: str,
        drafts: Sequence[SessionEventDraft],
        *,
        expected_revision: int | None = None,
    ) -> tuple[SessionEvent, ...]:
        """Validate and append an ordered event batch atomically.

        Empty batches return an empty tuple. A complete identical batch is
        returned idempotently; otherwise drafts are normalized, reduced in order,
        inserted, and indexed in one database transaction.

        Args:
            session_id: Session stream receiving the events. Shape: ``str``; e.g.,
                ``"session-novel-17"``.
            drafts: Semantic event drafts without stream revisions. Shape:
                ``Sequence[SessionEventDraft]``; e.g.,
                ``(turn_started_draft, task_created_draft)`` for an outline task.
            expected_revision: Optional stream revision CAS. Shape: ``int | None``;
                e.g., ``1`` if the session was read at revision 1.

        Returns:
            Persisted events in draft order with consecutive revisions. Shape:
            ``tuple[SessionEvent, ...]``; an empty input returns ``()``.

        Raises:
            IdempotencyConflict: If IDs/content conflict or a prior batch is only partly present.
            RevisionConflict: If expected revision differs from the session head.
            SessionNotFound: If a non-creation batch targets no session.
            InvalidTransition: If the reducer rejects an event in sequence.

        Example:
            ``events = log.append_many("session-novel-17", (turn_started_draft, task_created_draft), expected_revision=1)``
            Both records either commit together or are rolled back together.
        """

        if not drafts:
            return ()
        with self.database.transaction() as connection:
            return self.append_many_participant(
                connection, session_id, drafts, expected_revision=expected_revision
            )

    def append_many_participant(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        drafts: Sequence[SessionEventDraft],
        *,
        expected_revision: int | None = None,
    ) -> tuple[SessionEvent, ...]:
        """Append a normalized event batch inside the caller's existing transaction.

        This method does not open, commit, or roll back the transaction. It lets
        a higher-level operation include session events in its larger atomic unit.

        Args:
            connection: Caller-owned transaction connection. Shape:
                ``sqlite3.Connection``; e.g., the connection opened by a workspace
                retirement transaction.
            session_id: Target session. Shape: ``str``; e.g., ``"session-novel-17"``.
            drafts: Drafts to append in order. Shape: ``Sequence[SessionEventDraft]``;
                e.g., a ``SessionCreated`` draft followed by ``TurnStarted``.
            expected_revision: Optional session-head CAS. Shape: ``int | None``;
                e.g., ``0`` when creating a new session.

        Returns:
            Persisted events with assigned revisions. Shape: ``tuple[SessionEvent, ...]``.

        Raises:
            IdempotencyConflict: If a batch identity conflicts with persisted data.
            RevisionConflict: If the expected revision does not match.
            SessionNotFound: If a non-creation batch has no session head.
            InvalidTransition: If reduction rejects any draft.

        Example:
            ``events = log.append_many_participant(connection, "session-novel-17", (turn_started_draft,), expected_revision=1)``
            The outer transaction decides whether these writes become durable.
        """
        if not drafts:
            return ()
        pending = self._normalize_drafts(drafts)
        existing = self._existing_batch(connection, session_id, pending)
        if existing is not None:
            return existing
        row = connection.execute(
            "SELECT current_revision FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        current = int(row["current_revision"]) if row else 0
        if expected_revision is not None and expected_revision != current:
            raise RevisionConflict(
                f"session {session_id!r} is at revision {current}, "
                f"expected {expected_revision}"
            )
        self._ensure_session(connection, session_id, row, pending[0])
        state = self.states.load_conn(connection, session_id, current_revision=current)
        events = self._append_new_events(connection, session_id, current, state, pending)
        last = events[-1]
        connection.execute(
            """UPDATE sessions SET current_revision = ?, updated_at = ?
               WHERE session_id = ?""",
            (last.revision, last.occurred_at, session_id),
        )
        return events

    @staticmethod
    def _normalize_drafts(
        drafts: Sequence[SessionEventDraft],
    ) -> tuple[SessionEventDraft, ...]:
        """Canonicalize event types, payload JSON, IDs, and timestamps before persistence.

        Args:
            drafts: Caller-created semantic drafts. Shape: ``Sequence[SessionEventDraft]``;
                e.g., a ``TurnStarted`` draft for ``turn-outline-50`` with empty payload.

        Returns:
            Immutable drafts with enum event types, canonical JSON payloads, and
            concrete event IDs/timestamps. Shape: ``tuple[SessionEventDraft, ...]``;
            the example contains a generated ID if the draft omitted one.

        Raises:
            IdempotencyConflict: If multiple drafts in one batch share an event ID.

        Example:
            ``pending = SessionEventLog._normalize_drafts((turn_started_draft,))``
            The normalized tuple is used for both idempotency comparison and insertion.
        """
        pending = tuple(
            SessionEventDraft(
                event_type=EventType(draft.event_type),
                payload=json.loads(canonical_json(dict(draft.payload))),
                actor=draft.actor,
                event_id=draft.event_id or uuid4().hex,
                occurred_at=draft.occurred_at or utc_now(),
                turn_id=draft.turn_id,
                task_id=draft.task_id,
                agent_run_id=draft.agent_run_id,
                tool_call_id=draft.tool_call_id,
                correlation_id=draft.correlation_id,
            )
            for draft in drafts
        )
        event_ids = tuple(str(draft.event_id) for draft in pending)
        if len(set(event_ids)) != len(event_ids):
            raise IdempotencyConflict("atomic event batch contains duplicate event IDs")
        return pending

    def _existing_batch(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        pending: Sequence[SessionEventDraft],
    ) -> tuple[SessionEvent, ...] | None:
        """Return a complete matching event batch already persisted under the draft IDs.

        A partial batch, noncontiguous revisions, or content mismatch is an
        idempotency conflict; the caller must not append only the missing suffix.

        Args:
            connection: Open batch transaction connection. Shape: ``sqlite3.Connection``.
            session_id: Expected event-stream owner. Shape: ``str``; e.g.,
                ``"session-novel-17"``.
            pending: Normalized drafts whose event IDs are checked. Shape:
                ``Sequence[SessionEventDraft]``; e.g., the two drafts for a turn/task batch.

        Returns:
            Existing events in draft order, or ``None`` when none of their IDs
            exist. Shape: ``tuple[SessionEvent, ...] | None``.

        Raises:
            IdempotencyConflict: If any matching ID has changed content, only part
                of the batch exists, or its revisions are not contiguous.

        Example:
            ``existing = log._existing_batch(connection, "session-novel-17", pending_drafts)``
            A complete match is replayed without adding duplicate events.
        """
        existing_events: list[SessionEvent] = []
        for draft in pending:
            duplicate = connection.execute(
                "SELECT * FROM session_events WHERE event_id = ?",
                (draft.event_id,),
            ).fetchone()
            if duplicate is None:
                continue
            existing = session_event_from_row(duplicate)
            if not self._matches_draft(existing, session_id, draft):
                raise IdempotencyConflict(
                    f"event_id {draft.event_id!r} was reused with different data"
                )
            existing_events.append(existing)
        if not existing_events:
            return None
        if len(existing_events) != len(pending):
            raise IdempotencyConflict("atomic event batch is only partially present")
        revisions = tuple(event.revision for event in existing_events)
        first = revisions[0]
        if revisions != tuple(range(first, first + len(revisions))):
            raise IdempotencyConflict(
                "atomic event batch is not contiguous in the event stream"
            )
        return tuple(existing_events)

    @staticmethod
    def _ensure_session(
        connection: sqlite3.Connection,
        session_id: str,
        row: sqlite3.Row | None,
        first: SessionEventDraft,
    ) -> None:
        """Ensure an event batch targets an existing session or starts one with SessionCreated.

        Args:
            connection: Open transaction connection. Shape: ``sqlite3.Connection``.
            session_id: Session being written. Shape: ``str``; e.g.,
                ``"session-novel-17"``.
            row: Current session head row, or ``None`` if absent. Shape:
                ``sqlite3.Row | None``; ``None`` is valid only for initial creation.
            first: First normalized draft. Shape: ``SessionEventDraft``; e.g.,
                ``SessionEventDraft(event_type=EventType.SESSION_CREATED, payload={"principal_id": "author-7", "project_id": "novel-project", "workspace_id": "novel-workspace", "novel_id": "tcjbf", "primary_world_id": "W0", "permission_profile": {}}, actor="host")``.

        Returns:
            ``None``; inserts a revision-zero session head only for a creation event.

        Raises:
            RevisionConflict: If SessionCreated targets an existing session.
            SessionNotFound: If another event targets a missing session.

        Example:
            ``SessionEventLog._ensure_session(connection, "session-novel-17", None, session_created_draft)``
            A subsequent appended creation event receives stream revision 1.
        """
        if EventType(first.event_type) == EventType.SESSION_CREATED:
            if row is not None:
                raise RevisionConflict(f"session already exists: {session_id}")
            connection.execute(
                """INSERT INTO sessions(
                       session_id, current_revision, created_at, updated_at
                   ) VALUES (?, 0, ?, ?)""",
                (session_id, first.occurred_at, first.occurred_at),
            )
        elif row is None:
            raise SessionNotFound(session_id)

    def _append_new_events(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        current: int,
        state,
        pending: Sequence[SessionEventDraft],
    ) -> tuple[SessionEvent, ...]:
        """Reduce and insert normalized events in order, assigning contiguous revisions.

        Each event is applied to the evolving state before insertion; interval
        snapshots are written through the same connection at configured revisions.

        Args:
            connection: Open transaction connection. Shape: ``sqlite3.Connection``.
            session_id: Owning event stream. Shape: ``str``; e.g.,
                ``"session-novel-17"``.
            current: Last committed revision before this batch. Shape: ``int``;
                e.g., ``1`` after session creation.
            state: State reduced through ``current``. Shape: ``SessionState | None``;
                e.g., the active session state at revision 1.
            pending: Normalized drafts in append order. Shape:
                ``Sequence[SessionEventDraft]``; e.g., ``(turn_started_draft, task_created_draft)``.

        Returns:
            Newly materialized events at revisions ``current + 1`` onward. Shape:
            ``tuple[SessionEvent, ...]``.

        Raises:
            InvalidTransition: If the reducer rejects a draft; the caller's
                transaction then rolls back all preceding inserts in the batch.

        Example:
            ``events = log._append_new_events(connection, "session-novel-17", 1, state, pending_drafts)``
            With two drafts, the returned events receive revisions 2 and 3.
        """
        events: list[SessionEvent] = []
        next_state = state
        for offset, draft in enumerate(pending, start=1):
            event = SessionEvent(
                event_id=str(draft.event_id),
                session_id=session_id,
                revision=current + offset,
                event_type=EventType(draft.event_type),
                occurred_at=str(draft.occurred_at),
                actor=draft.actor,
                payload=draft.payload,
                turn_id=draft.turn_id,
                task_id=draft.task_id,
                agent_run_id=draft.agent_run_id,
                tool_call_id=draft.tool_call_id,
                correlation_id=draft.correlation_id,
            )
            next_state = self.reducer.apply(next_state, event)
            self._insert_event(connection, event)
            if (
                self.snapshot_interval
                and event.revision % self.snapshot_interval == 0
            ):
                self.states.write_snapshot_conn(connection, next_state, event.revision)
            events.append(event)
        return tuple(events)

    @staticmethod
    def _insert_event(
        connection: sqlite3.Connection,
        event: SessionEvent,
    ) -> None:
        """Insert one fully materialized event row into the caller's transaction.

        Args:
            connection: Open transaction connection. Shape: ``sqlite3.Connection``.
            event: Event with final ID, revision, timestamp, actor, and payload.
                Shape: ``SessionEvent``; e.g., ``TurnStarted`` at revision 2 for
                ``turn-outline-50``.

        Returns:
            ``None``; the row is staged but is durable only when the caller commits.

        Example:
            ``SessionEventLog._insert_event(connection, turn_started_event)``
            The event payload is stored as canonical JSON.
        """
        connection.execute(
            """
            INSERT INTO session_events(
                event_id, session_id, revision, event_type, occurred_at, actor,
                turn_id, task_id, agent_run_id, tool_call_id, correlation_id,
                schema_version, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                event.session_id,
                event.revision,
                event.event_type.value,
                event.occurred_at,
                event.actor,
                event.turn_id,
                event.task_id,
                event.agent_run_id,
                event.tool_call_id,
                event.correlation_id,
                event.schema_version,
                canonical_json(event.payload),
            ),
        )

    @staticmethod
    def _matches_draft(
        event: SessionEvent,
        session_id: str,
        draft: SessionEventDraft,
    ) -> bool:
        """Compare a persisted event with a normalized draft for idempotent replay.

        Args:
            event: Existing row reconstructed as an event. Shape: ``SessionEvent``;
                e.g., the persisted ``TurnStarted`` event for ``turn-outline-50``.
            session_id: Expected owner. Shape: ``str``; e.g., ``"session-novel-17"``.
            draft: Normalized retry draft. Shape: ``SessionEventDraft``; e.g., the
                same event ID, type, payload, actor, and turn correlation.

        Returns:
            ``True`` only when session, event type, payload, actor, and all
            correlation IDs match. Shape: ``bool``.

        Example:
            ``matches = log._matches_draft(existing_event, "session-novel-17", retry_draft)``
            Timestamp and assigned revision do not change the semantic retry identity.
        """
        return (
            event.session_id == session_id
            and event.event_type == EventType(draft.event_type)
            and dict(event.payload) == dict(draft.payload)
            and event.actor == draft.actor
            and event.turn_id == draft.turn_id
            and event.task_id == draft.task_id
            and event.agent_run_id == draft.agent_run_id
            and event.tool_call_id == draft.tool_call_id
            and event.correlation_id == draft.correlation_id
        )

    def current_revision(self, session_id: str) -> int:
        """Read the latest committed revision for a session stream.

        Args:
            session_id: Session to inspect. Shape: ``str``; e.g.,
                ``"session-novel-17"``.

        Returns:
            Latest committed event revision. Shape: ``int``; e.g., ``3`` after
            session creation, turn start, and task creation.

        Raises:
            SessionNotFound: If there is no session head row.

        Example:
            ``revision = log.current_revision("session-novel-17")``
        """
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT current_revision FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            raise SessionNotFound(session_id)
        return int(row["current_revision"])

    def session_ids(self) -> tuple[str, ...]:
        """List session IDs ordered by most recently updated, then by ID.

        Returns:
            Immutable tuple of session IDs. Shape: ``tuple[str, ...]``; e.g.,
            ``("session-novel-17", "session-novel-18")``.

        Example:
            ``ids = log.session_ids()``
            This reads only the session head table, not event payloads.
        """
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT session_id FROM sessions ORDER BY updated_at DESC, session_id"
            ).fetchall()
        return tuple(str(row["session_id"]) for row in rows)

    def read(
        self,
        session_id: str,
        *,
        after_revision: int = 0,
        turn_id: str | None = None,
        task_id: str | None = None,
    ) -> tuple[SessionEvent, ...]:
        """Read events after an exclusive revision, optionally filtered by turn or task.

        Args:
            session_id: Event stream to query. Shape: ``str``; e.g.,
                ``"session-novel-17"``.
            after_revision: Exclusive lower bound. Shape: ``int``; e.g., ``1`` to
                read turn/task events after session creation.
            turn_id: Optional turn filter. Shape: ``str | None``; e.g.,
                ``"turn-outline-50"``.
            task_id: Optional task filter. Shape: ``str | None``; e.g.,
                ``"task-outline-50"``.

        Returns:
            Matching events in ascending revision order. Shape:
            ``tuple[SessionEvent, ...]``; an empty match returns ``()``.

        Example:
            ``events = log.read("session-novel-17", after_revision=1, turn_id="turn-outline-50")``
            The filter is applied in SQL before rows are reconstructed.
        """
        clauses = ["session_id = ?", "revision > ?"]
        params: list[Any] = [session_id, after_revision]
        if turn_id is not None:
            clauses.append("turn_id = ?")
            params.append(turn_id)
        if task_id is not None:
            clauses.append("task_id = ?")
            params.append(task_id)
        query = (
            f"SELECT * FROM session_events WHERE {' AND '.join(clauses)} "
            "ORDER BY revision"
        )
        with self.database.connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return tuple(session_event_from_row(row) for row in rows)
