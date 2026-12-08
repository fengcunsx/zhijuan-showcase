"""Session state reconstruction, snapshots, and recovery classification."""

from __future__ import annotations

import json
import sqlite3
from main_agent.persistence.mailbox_review import task_review_returns
from typing import Callable

from control_plane import ControlDatabase
from main_agent.approval_policies import approval_policy
from main_agent.events import SessionReducer
from main_agent.models import (
    ApprovalIdentity,
    ApprovalStatus,
    GrantRecord,
    GrantStatus,
    RecoveryPlan,
    SessionState,
    TaskMode,
    TaskStatus,
    TurnStatus,
    state_from_dict,
    state_to_dict,
)
from .mapping import session_event_from_row
from .primitives import (
    RevisionConflict,
    SessionNotFound,
    canonical_json,
    digest_text,
    expired,
    utc_now,
)


class SessionStateRepository:
    """Reconstruct session state from snapshots and events, write snapshots, and classify recovery work.

    Event rows remain authoritative. A snapshot is accepted only when its digest,
    session identity, and revision agree with the database; remaining events are
    replayed through the supplied reducer.

    Args:
        database: Control database containing session event and snapshot tables.
            Shape: ``ControlDatabase``; e.g., the workspace's
            ``.novelagi/control/main_sessions.sqlite3`` database.
        reducer: Event reducer used to rebuild ``SessionState``. Shape:
            ``SessionReducer``; e.g., the reducer configured by ``SessionStore``.

    Example:
        ``states = SessionStateRepository(database, SessionReducer())``
        ``SessionStore`` uses this repository for state loading and recovery.
    """
    def __init__(self, database: ControlDatabase, reducer: SessionReducer) -> None:
        """Bind the repository to the session database and its event reducer.

        Args:
            database: Control database with session tables. Shape:
                ``ControlDatabase``; e.g., the novel workspace's session database.
            reducer: Reducer for persisted session events. Shape:
                ``SessionReducer``; the same reducer used by ``SessionEventLog``.

        Returns:
            ``None``; stores the database and reducer for subsequent reads/writes.

        Example:
            ``states = SessionStateRepository(database, reducer)``
            The repository does not open a separate transaction during construction.
        """
        self.database = database
        self.reducer = reducer

    def review_returns(self, session_id: str, task_id: str, revision: int) -> tuple[str, ...]:
        """Read committed parent return reasons on one application snapshot.

        Args:
            session_id: Owning session.
            task_id: Host draft Task across executor replacements.
            revision: User revision number whose separate parent returns are read.

        Returns:
            Ordered verbatim MainAgent return reasons, excluding user decisions.

        Raises:
            ValueError: Persisted mailbox evidence is malformed.
            sqlite3.DatabaseError: The query cannot be completed.

        Transactions:
            Owns a read connection only; the participant performs no mutations.
        """
        with self.database.connect() as connection:
            return task_review_returns(connection, session_id, task_id, revision)

    def load(self, session_id: str) -> SessionState:
        """Load a session's latest state using a valid snapshot plus later event replay.

        Args:
            session_id: Stable session identity. Shape: ``str``; e.g.,
                ``"session-novel-17"`` for the chapter-outline conversation.

        Returns:
            Latest materialized state. Shape: ``SessionState``; its session
            revision matches the current event-stream revision.

        Raises:
            SessionNotFound: If the session row or reconstructable state is absent.

        Example:
            ``state = states.load("session-novel-17")``
            A valid snapshot at revision 10 is followed by replay of later events.
        """
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT current_revision FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                raise SessionNotFound(session_id)
            state = self.load_conn(
                connection, session_id, current_revision=int(row["current_revision"])
            )
        if state is None:
            raise SessionNotFound(session_id)
        return state

    def load_conn(
        self,
        connection: sqlite3.Connection,
        session_id: str,
        *,
        current_revision: int,
    ) -> SessionState | None:
        """Rebuild state using a caller-owned connection, snapshot, and bounded event replay.

        A snapshot is used only if its digest, session ID, and embedded revision
        all validate. If it is absent or corrupt, replay starts at revision zero.

        Args:
            connection: Existing SQLite connection owned by the caller's
                transaction. Shape: ``sqlite3.Connection``; e.g., the connection
                inside ``ControlDatabase.transaction``.
            session_id: Session whose records are reconstructed. Shape: ``str``;
                e.g., ``"session-novel-17"``.
            current_revision: Upper revision bound read for this session. Shape:
                ``int``; e.g., ``12``.

        Returns:
            Rebuilt state or ``None`` if there is no valid snapshot and no event
            capable of creating the state. Shape: ``SessionState | None``; a
            reconstructed example has ``state.session.event_revision == 12``.

        Example:
            ``state = states.load_conn(connection, "session-novel-17", current_revision=12)``
            Use this when a caller already owns the transaction and must keep the read consistent.
        """
        state: SessionState | None = None
        base_revision = 0
        snapshot = connection.execute(
            "SELECT * FROM session_snapshots WHERE session_id = ?", (session_id,)
        ).fetchone()
        if snapshot is not None and int(snapshot["revision"]) <= current_revision:
            text = str(snapshot["state_json"])
            try:
                candidate = state_from_dict(json.loads(text))
                revision = int(snapshot["revision"])
                if (
                    digest_text(text) == snapshot["state_digest"]
                    and candidate.session.session_id == session_id
                    and candidate.session.event_revision == revision
                ):
                    state = candidate
                    base_revision = revision
            except (TypeError, ValueError, KeyError, json.JSONDecodeError):
                state = None
                base_revision = 0
        rows = connection.execute(
            """SELECT * FROM session_events
               WHERE session_id = ? AND revision > ? AND revision <= ?
               ORDER BY revision""",
            (session_id, base_revision, current_revision),
        ).fetchall()
        for row in rows:
            state = self.reducer.apply(state, session_event_from_row(row))
        return state

    def save_snapshot(
        self, session_id: str, *, expected_revision: int | None = None
    ) -> int:
        """Write a snapshot for the session at its current revision under one database transaction.

        Args:
            session_id: Session to snapshot. Shape: ``str``; e.g.,
                ``"session-novel-17"``.
            expected_revision: Optional compare-and-swap revision. Shape:
                ``int | None``; e.g., ``12`` if the caller loaded revision 12.

        Returns:
            Revision captured by the snapshot. Shape: ``int``; e.g., ``12``.

        Raises:
            SessionNotFound: If the session is absent or cannot be reconstructed.
            RevisionConflict: If ``expected_revision`` differs from the current stream revision.

        Example:
            ``revision = states.save_snapshot("session-novel-17", expected_revision=12)``
            Serialization and snapshot-row replacement commit atomically.
        """
        with self.database.transaction() as connection:
            row = connection.execute(
                "SELECT current_revision FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                raise SessionNotFound(session_id)
            current = int(row["current_revision"])
            if expected_revision is not None and expected_revision != current:
                raise RevisionConflict(
                    f"session {session_id!r} is at revision {current}, "
                    f"expected {expected_revision}"
                )
            state = self.load_conn(
                connection, session_id, current_revision=current
            )
            if state is None:
                raise SessionNotFound(session_id)
            self.write_snapshot_conn(connection, state, current)
            return current

    @staticmethod
    def write_snapshot_conn(
        connection: sqlite3.Connection,
        state: SessionState,
        revision: int,
    ) -> None:
        """Serialize and upsert a snapshot using the connection owned by the caller.

        This method does not begin or commit a transaction. It sets the snapshot
        revision on the in-memory state, computes the canonical JSON digest, and
        writes both in the caller's transaction.

        Args:
            connection: Caller-owned SQLite transaction connection. Shape:
                ``sqlite3.Connection``; e.g., the connection used by
                ``save_snapshot``.
            state: Materialized state to persist. Shape: ``SessionState``; e.g.,
                ``session-novel-17`` at event revision 12.
            revision: Event revision represented by the snapshot. Shape: ``int``;
                e.g., ``12``.

        Returns:
            ``None``; the snapshot row is staged in the caller's transaction.

        Example:
            ``SessionStateRepository.write_snapshot_conn(connection, state, revision=12)``
            The enclosing transaction decides whether this snapshot becomes durable.
        """
        state.session.snapshot_revision = revision
        text = canonical_json(state_to_dict(state))
        connection.execute(
            """
            INSERT INTO session_snapshots(
                session_id, revision, state_json, state_digest, created_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                revision = excluded.revision,
                state_json = excluded.state_json,
                state_digest = excluded.state_digest,
                created_at = excluded.created_at
            """,
            (state.session.session_id, revision, text, digest_text(text), utc_now()),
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
        """Classify session work and invalidate expired or stale grants without persisting changes.

        Recovery operates on a serialized copy of the loaded state. It separates
        resumable turns, retryable read tasks, unresolved execute/service tasks,
        pending approvals, invalidated grants, and turns whose reply is committed.
        Grant identity revalidation is fail-closed when no provider is supplied.

        Args:
            session_id: Session to classify. Shape: ``str``; e.g.,
                ``"session-novel-17"``.
            grant_identity_provider: Optional callback that recalculates the
                current identity for a grant. Shape:
                ``Callable[[GrantRecord], ApprovalIdentity | bool | None] | None``;
                e.g., ``lambda grant: current_outline_write_identity`` only when
                the live tool view and assessed resource still match.
            now: Optional comparison time for grant expiry. Shape: ``str | None``;
                e.g., ``"2026-10-08T09:10:00+08:00"``.

        Returns:
            Recovery classification and copied state. Shape: ``RecoveryPlan``; for
            example, it can list ``"turn-outline-50"`` as resumable,
            ``"task-outline-50"`` as unresolved execute work, and its pending
            approval ID separately.

        Example:
            ``plan = states.recover("session-novel-17", grant_identity_provider=revalidate_grant, now="2026-10-08T09:10:00+08:00")``
            Persist any resulting lifecycle transitions through the event log; this method only classifies.
        """
        state = state_from_dict(state_to_dict(self.load(session_id)))
        now = now or utc_now()
        invalidated: list[str] = []
        for grant in state.grants.values():
            if grant.status != GrantStatus.ACTIVE:
                continue
            if grant.expires_at and expired(grant.expires_at, now):
                grant.status = GrantStatus.EXPIRED
                invalidated.append(grant.grant_id)
                continue
            approval = state.approvals.get(grant.approval_id)
            if (
                approval is not None
                and approval_policy(approval.kind).binds_task_acceptance
            ):
                task = state.tasks.get(approval.task_id or "")
                valid = bool(
                    task is not None
                    and task.status == TaskStatus.VERIFYING
                    and task.candidate_digest == grant.identity.subject_digest
                    and task.acceptance_spec.get("user_approval_required") is True
                )
            else:
                current = (
                    grant_identity_provider(grant) if grant_identity_provider else None
                )
                valid = current is True or (
                    isinstance(current, ApprovalIdentity)
                    and grant.identity.matches(current)
                )
            if not valid:
                grant.status = GrantStatus.INVALIDATED
                grant.revalidation_required = True
                invalidated.append(grant.grant_id)
            else:
                grant.revalidation_required = False
        return RecoveryPlan(
            state=state,
            resumable_turn_ids=tuple(
                sorted(
                    turn.turn_id
                    for turn in state.turns.values()
                    if not turn.reply_committed
                    and turn.status not in {TurnStatus.RESPONDED, TurnStatus.FAILED}
                )
            ),
            retryable_read_task_ids=tuple(
                sorted(
                    task.task_id
                    for task in state.tasks.values()
                    if task.mode == TaskMode.READ
                    and task.status in {TaskStatus.CLAIMED, TaskStatus.RUNNING}
                )
            ),
            unresolved_execute_task_ids=tuple(
                sorted(
                    task.task_id
                    for task in state.tasks.values()
                    if task.mode in {TaskMode.EXECUTE, TaskMode.SERVICE}
                    and task.status
                    not in {
                        TaskStatus.COMPLETED,
                        TaskStatus.FAILED,
                        TaskStatus.CANCELLED,
                    }
                )
            ),
            pending_approval_ids=tuple(
                sorted(
                    approval.approval_id
                    for approval in state.approvals.values()
                    if approval.status == ApprovalStatus.PENDING
                )
            ),
            invalidated_grant_ids=tuple(sorted(invalidated)),
            completed_turn_ids=tuple(
                sorted(
                    turn.turn_id
                    for turn in state.turns.values()
                    if turn.reply_committed
                )
            ),
        )
