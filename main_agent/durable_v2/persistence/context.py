"""The real ``ContextAppender`` and ``CheckpointPublisher`` for ``durable_control``.

Schema design section 13 and core model 12.4: consuming a background
notification into an Agent's context, and publishing the checkpoint a
suspension cites, must commit in the **same** SQLite transaction as the control
state that records them. Both classes here are therefore connection-scoped
participants: they write through the caller's connection and never commit,
roll back or open a transaction of their own.

* Consumed completions become ``BackgroundRunCompleted`` events in the
  recipient session's ``session_events`` stream; the stream revision is the
  context version the caller compares against.
* A suspension's checkpoint is recorded in ``agent_run_checkpoints`` (and its
  open suspension) through the existing continuation store's participant, so
  the legacy and v2 paths write the same rows the same way.

Both require the control tables and the session tables to live in one database
file; a separate file would turn one commit into two, which is not allowed.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Sequence

from durable_control.errors import PreconditionFailed
from main_agent.approval_preview import ApprovalPreviewPort
from main_agent.events import EventType, SessionEventDraft
from main_agent.persistence.continuations import AgentContinuationStore
from main_agent.persistence.primitives import utc_now

from main_agent.persistence.agent_journal import AgentJournalPublisher
from main_agent.persistence.children import check_children_checkpoint
from main_agent.persistence.journal_checkpoint import materialize_checkpoint

#: Actor recorded on context events the control plane appends.
CONTEXT_ACTOR = "durable_control"


class SessionContextAppender:
    """Append canonical BackgroundRunCompleted bodies to the recipient Session event stream.

    Writes are connection-scoped participants: the caller owns commit/rollback, and event revisions advance from the session's current revision. Event IDs are derived from recipient Run and notification IDs, preventing a completion from being consumed twice by that Run.

    Args:
        now: Optional timestamp factory; each batch uses one timestamp for its inserted events and session update.

    Example:
        ``appender = SessionContextAppender(now=lambda: "2026-10-08T12:00:00Z")`` binds deterministic event time for a chapter-12 background completion batch."""

    __slots__ = ("_now",)

    def __init__(self, *, now: Callable[[], str] = utc_now) -> None:
        """Bind this participant to the timestamp source used for the next appended batch.

        Args:
            now: Zero-argument callable returning an ISO timestamp string. It is invoked once for each append batch.

        Returns:
            None; the callable is retained for later ``append_background_completions`` calls.

        Example:
            ``appender = SessionContextAppender(now=lambda: "2026-10-08T12:00:00Z")`` uses that timestamp for each event in the upcoming batch."""
        self._now = now

    def append_background_completions(
        self,
        connection: sqlite3.Connection,
        *,
        session_id: str,
        recipient_run_id: str,
        attempt_id: str,
        expected_context_version: int,
        events: Sequence[str],
    ) -> str:
        """Append consumed completion events and advance the session revision in the caller's transaction.

        Args:
            connection: Open SQLite connection owned by the surrounding transaction; this method does not commit or open a transaction.
            session_id: Existing recipient session whose event stream is being extended.
            recipient_run_id: Logical Agent Run consuming the completions; it also scopes deterministic event IDs.
            attempt_id: Consuming control-plane Attempt ID, stored as event correlation ID.
            expected_context_version: Session revision observed by the caller before selecting completions; acts as a compare-and-swap precondition.
            events: Ordered canonical JSON bodies for BackgroundRunCompleted, each containing a ``notification_id``.

        Returns:
            New context version as ``"session:<session_id>:revision:<n>"``. With the chapter-12 session at revision 40 and two completion bodies, it is ``"session:session-tcjbf:revision:42"``.

        Raises:
            PreconditionFailed: The session is absent, its revision differs, a body lacks ``notification_id``, or the conditional revision update loses a race. The enclosing transaction must roll back partial inserts.

        Example:
            On revision 40, append two completion bodies for ``run-tcjbf-ch12`` with expected version 40; the returned context version ends in ``revision:42`` and both events carry the same batch timestamp."""
        current = _current_revision(connection, session_id)
        if current != expected_context_version:
            raise PreconditionFailed(
                f"session {session_id!r} is at revision {current}, "
                f"not {expected_context_version}"
            )
        occurred_at = self._now()
        for offset, body in enumerate(events, start=1):
            _insert_completion(
                connection,
                session_id=session_id,
                revision=current + offset,
                occurred_at=occurred_at,
                recipient_run_id=recipient_run_id,
                attempt_id=attempt_id,
                body=body,
            )
        revision = current + len(events)
        cursor = connection.execute(
            "UPDATE sessions SET current_revision = ?, updated_at = ? "
            "WHERE session_id = ? AND current_revision = ?",
            (revision, occurred_at, session_id, current),
        )
        if cursor.rowcount != 1:
            raise PreconditionFailed(f"session {session_id!r} moved during the append")
        return f"session:{session_id}:revision:{revision}"

    def current_context_version(self, connection: sqlite3.Connection, *, session_id: str) -> int:
        """Read the current Session event-stream revision through the caller's connection.

        Args:
            connection: Open connection reading the same database as the Session and control records.
            session_id: Session whose revision will guard a subsequent completion append.

        Returns:
            Integer ``current_revision`` used as the compare-and-swap context version.

        Raises:
            PreconditionFailed: No Session row has this ID.

        Example:
            ``version = appender.current_context_version(connection, session_id="session-tcjbf")`` returns ``40`` when that session has 40 committed event revisions."""
        return _current_revision(connection, session_id)


class ContinuationCheckpointPublisher:
    """Adapt AgentContinuationStore publication to the durable control plane's connection-scoped CheckpointPublisher port.

    The adapter decodes the serialized Agent checkpoint and delegates to the continuation store's transaction participant, so checkpoint, suspension, and surrounding control writes commit together.

    Args:
        store: AgentContinuationStore sharing the exact SQLite database/connection used by the control tables.

    Example:
        ``publisher = ContinuationCheckpointPublisher(continuations)`` supplies the v2 host with the same checkpoint persistence used by the legacy RunCoordinator."""

    __slots__ = ("_store", "_journal", "_approval_preview")

    def __init__(
        self,
        store: AgentContinuationStore,
        *,
        approval_preview: ApprovalPreviewPort | None = None,
    ) -> None:
        """Bind the Agent continuation store used to persist suspended checkpoints.

        Args:
            store: AgentContinuationStore sharing the exact SQLite connection
                used by the durable control tables. Its writes participate in
                the caller's transaction.
            approval_preview: Optional redacted display formatter for a child
                Tool's canonical arguments. It changes only the Session-facing
                preview, never the checkpoint or approval identity.

        Returns:
            ``None``; retains the transaction participant for later
            ``publish_checkpoint`` calls.

        Example:
            ``publisher = ContinuationCheckpointPublisher(continuations)`` lets
            the suspension transaction publish the child's serialized
            ``RunCheckpoint`` through the same connection as its control rows."""
        self._store = store
        self._journal = AgentJournalPublisher(store.sessions.event_log)
        self._approval_preview = approval_preview

    def publish_worker_checkpoint(self, connection, *, fence_json, now_us, session_id,
        run_id, root_run_id, parent_run_id, checkpoint_ref, checkpoint_json):
        """Publish a staged ask batch and request on the checked suspension transaction.

        Worker fence and time are supplied by suspend_with_waits after authority
        validation. No second connection or command receipt is opened here.
        """
        value = json.loads(checkpoint_json)
        batch = value.pop('_pending_journal', None)
        if batch is not None:
            if batch['state']['suspension']['kind'] == 'children_active':
                check_children_checkpoint(connection, run_id, batch['state']['suspension']['payload'])
            if (batch.get('run_id') != run_id or batch['next_step']['action'] != 'suspend'
                or batch['state']['suspension']['kind'] not in {'agent_decision', 'children_active', 'candidate_acceptance', 'user_question'} or batch.get('mailbox')):
                raise PreconditionFailed('only an ask/children suspension may carry a staged batch')
            self._journal.publish_journal_batch(connection, session_id=session_id, run_id=run_id,
                seq=batch['seq'], attempt_id=json.loads(fence_json)['attempt_id'], fence_json=fence_json,
                batch_json=json.dumps(batch), now_us=now_us)
        self.publish_checkpoint(connection, session_id=session_id, run_id=run_id, root_run_id=root_run_id,
            parent_run_id=parent_run_id, checkpoint_ref=checkpoint_ref, checkpoint_json=json.dumps(value))

    def check_internal_suspension(self, checkpoint_json: str) -> None:
        """Authorize an internal publication before its transactional recheck.

        Args:
            checkpoint_json: Serialized checkpoint carrying its staged batch.

        Returns:
            None for staged children_active only; no transaction is opened.
            The Worker command owns the later fenced publish transaction.

        Raises:
            PreconditionFailed: The checkpoint is not an internal child wait.
            ValueError: JSON is invalid.
            KeyError: Required staged batch fields are absent.
        """
        value = json.loads(checkpoint_json)
        batch = value.get('_pending_journal')
        if batch is None or batch['state']['suspension']['kind'] != 'children_active':
            raise PreconditionFailed('internal publication requires children_active')

    def publish_checkpoint(
        self,
        connection: sqlite3.Connection,
        *,
        session_id: str,
        run_id: str,
        root_run_id: str,
        parent_run_id: str | None,
        checkpoint_ref: str,
        checkpoint_json: str,
    ) -> None:
        """Validate the serialized Agent checkpoint and enlist it in the caller's transaction.

        Args:
            connection: Existing control transaction connection; the publisher does not commit it.
            session_id: Session identifier supplied by the control plane. The decoded checkpoint invocation remains authoritative for its host session.
            run_id: Run ID the suspension claims to checkpoint; it must equal ``checkpoint.run_id``.
            root_run_id: Control-plane root Run identity, accepted to satisfy the port; checkpoint metadata is persisted by the continuation store.
            parent_run_id: Parent Run identity from the control model, or ``None`` for a root.
            checkpoint_ref: Immutable checkpoint reference from the suspension record.
            checkpoint_json: Legacy embedded checkpoint or a versioned journal
                reference; the store validates/materializes it before any insert.

        Returns:
            None. The participant inserts checkpoint and open-suspension rows on ``connection``; they become durable only when its owner commits.

        Raises:
            PreconditionFailed: JSON is not a valid Agent checkpoint or its Run ID differs from ``run_id``; the transaction must roll back.
            SessionNotFound: The checkpoint invocation resolves to a session absent from the database.
            RevisionConflict: The checkpoint ID/version conflicts with already-persisted state.

        Example:
            The control plane passes the chapter-12 checkpoint JSON and matching ``run_id="run-tcjbf-ch12"`` while applying the suspension; after commit, continuation lookup can restore its exact RunCheckpoint."""
        del session_id, root_run_id, parent_run_id, checkpoint_ref
        try:
            if '_pending_journal' in json.loads(checkpoint_json):
                raise ValueError('a staged journal batch requires a checked Worker publication')
            value = json.loads(checkpoint_json)
            self._store.publish_checkpoint_payload(connection, value, run_id)
            self._publish_child_tool_approval(connection, run_id, value)
        except (ValueError, KeyError, TypeError) as error:
            raise PreconditionFailed(f"not an Agent checkpoint: {error}") from error

    def _publish_child_tool_approval(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        value: dict,
    ) -> None:
        """Project a child Agent's Tool-permission checkpoint into its Session.

        A delegated SubAgent can pause for a Tool permission while its parent is
        already parked on ``children_active``.  Waiting for the parent to call
        ``agent.wait`` before appending ``ApprovalRequested`` leaves the human
        UI with no actionable approval.  The checkpoint publisher is the first
        durable boundary that sees the child's exact pending identity, so it
        appends the approval and task pause in the same transaction as the
        checkpoint and its Wait.

        Args:
            connection: Caller-owned control transaction.  The event batch is
                committed or rolled back together with the child checkpoint.
            run_id: Child Agent Run being checkpointed; shape ``str``.
            value: Serialized checkpoint mapping, already validated by the
                continuation store; shape ``dict``.

        Returns:
            ``None``.  Non-child, non-permission, and task-less checkpoints are
            intentionally ignored because there is no Session Task to pause.

        Raises:
            PreconditionFailed: If a child permission checkpoint has no exact
                pending approval identity or its suspension ID disagrees with
                that identity.

        Example:
            A memory-edit child paused on ``memory.edit.patch.apply`` publishes
            ``ApprovalRequested`` and ``TaskPaused`` before the parent learns
            that the child is waiting; approving that ID can therefore resume
            the child without a parent polling round.
        """
        checkpoint = materialize_checkpoint(connection, value)
        if checkpoint.suspension.kind != "tool_permission":
            return

        run = connection.execute(
            """
            SELECT child.session_id, child.task_id, child.turn_id,
                   child.created_by_run_id, child.kind,
                   parent.turn_id AS parent_turn_id
            FROM durable_runs AS child
            LEFT JOIN durable_runs AS parent
              ON parent.run_id = child.created_by_run_id
            WHERE child.run_id = ?
            """,
            (run_id,),
        ).fetchone()
        if run is None or str(run["kind"]) != "SUBAGENT" or run["created_by_run_id"] is None:
            return
        task_id = str(run["task_id"] or "")
        if not task_id:
            return

        current_tool_call = checkpoint.current_tool_call
        pending = current_tool_call.get("pending_approval")
        if not isinstance(pending, dict):
            raise PreconditionFailed(
                "child tool-permission checkpoint has no pending approval identity"
            )
        approval_id = str(pending.get("approval_id") or "")
        if not approval_id or approval_id != checkpoint.suspension.suspension_id:
            raise PreconditionFailed(
                "child tool-permission checkpoint approval identity is inconsistent"
            )

        session_id = str(run["session_id"] or checkpoint.invocation.get("session_id") or "")
        if not session_id:
            return
        row = connection.execute(
            "SELECT current_revision FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            raise PreconditionFailed(
                f"child tool-permission checkpoint names unknown Session {session_id!r}"
            )
        current_revision = int(row["current_revision"])
        state = self._store.sessions.states.load_conn(
            connection, session_id, current_revision=current_revision
        )
        if state is None or approval_id in state.approvals:
            return
        task = state.tasks.get(task_id)
        if task is None:
            return

        assessment = pending.get("assessment")
        assessment = assessment if isinstance(assessment, dict) else {}
        arguments_json = str(pending.get("arguments_json") or "")
        capability_id = str(pending.get("capability_id") or current_tool_call.get("name") or "")
        tool_call_id = str(current_tool_call.get("id") or "")
        turn_id = run["turn_id"] or run["parent_turn_id"]
        parameter_preview = ""
        if self._approval_preview and arguments_json:
            try:
                parameter_preview = self._approval_preview(
                    capability_id, arguments_json
                )
            except (TypeError, ValueError):
                # Preview is display-only.  A malformed optional formatter must
                # not make a validated checkpoint impossible to persist.
                parameter_preview = ""
        identity = {
            "capability_id": capability_id,
            "tool_view_id": str(pending.get("tool_view_id") or checkpoint.tool_view_id),
            "arguments_digest": str(pending.get("arguments_digest") or ""),
            "assessment_fingerprint": str(pending.get("assessment_fingerprint") or ""),
            "resource_scope": list(assessment.get("resolved_resources") or ()),
            "owner_skill_id": pending.get("owner_skill_id"),
            "owner_skill_digest": pending.get("owner_skill_digest"),
            "subject_digest": checkpoint.suspension.subject_digest,
        }
        approval_payload = {
            "approval_id": approval_id,
            "kind": "tool_permission",
            "identity": identity,
            "risk_summary": str(
                assessment.get("summary")
                or "Scoped SubAgent Tool call requires exact permission"
            ),
            # Reuse the host's redacted, bounded formatter.  Never expose the
            # canonical argument JSON directly to the Session/UI: parent
            # polling may never happen while it is already waiting on the
            # child, so this is the only preview that users may see.
            "parameter_preview": parameter_preview,
            "task_id": task_id,
            "agent_run_id": run_id,
            "tool_call_id": tool_call_id,
        }
        drafts = [
            SessionEventDraft(
                event_type=EventType.APPROVAL_REQUESTED,
                payload=approval_payload,
                actor="durable-control:child-tool",
                event_id=f"approval-requested:{approval_id}",
                turn_id=str(turn_id) if turn_id else None,
                task_id=task_id,
                agent_run_id=run_id,
                tool_call_id=tool_call_id or None,
            )
        ]
        status = getattr(task.status, "value", str(task.status))
        # ``PENDING`` is not an executable state and the Session reducer
        # intentionally rejects ``TaskPaused`` from it.  A child Tool can only
        # reach this checkpoint after its owning task has become runnable.
        if status in {"ready", "claimed", "running", "verifying"}:
            drafts.append(
                SessionEventDraft(
                    event_type=EventType.TASK_PAUSED,
                    payload={"reason": "permission"},
                    actor="durable-control:child-tool",
                    event_id=f"task-paused:{approval_id}",
                    turn_id=str(turn_id) if turn_id else None,
                    task_id=task_id,
                    agent_run_id=run_id,
                )
            )
        self._store.sessions.event_log.append_many_participant(
            connection,
            session_id,
            tuple(drafts),
            expected_revision=current_revision,
        )



def _current_revision(connection: sqlite3.Connection, session_id: str) -> int:
    """Read one Session row's committed stream revision using an existing connection.

    Args:
        connection: Open SQLite connection, typically the control plane's active transaction.
        session_id: Existing host Session ID.

    Returns:
        Integer value from ``sessions.current_revision``.

    Raises:
        PreconditionFailed: The Session row is absent.

    Example:
        With session ``session-tcjbf`` at revision 40, ``_current_revision(connection, "session-tcjbf")`` returns ``40``."""
    row = connection.execute(
        "SELECT current_revision FROM sessions WHERE session_id = ?", (session_id,)
    ).fetchone()
    if row is None:
        raise PreconditionFailed(f"session {session_id!r} does not exist")
    return int(row[0])


def _insert_completion(
    connection: sqlite3.Connection,
    *,
    session_id: str,
    revision: int,
    occurred_at: str,
    recipient_run_id: str,
    attempt_id: str,
    body: str,
) -> None:
    """Insert one context event using the provided revision and transaction connection.

    The event ID is ``<recipient_run_id>:context:<notification_id>``, so the same notification cannot be appended twice for one recipient Run.

    Args:
        connection: Caller-owned SQLite transaction connection.
        session_id: Session event stream receiving the context event.
        revision: Next stream revision assigned to this event.
        occurred_at: Timestamp shared by the current append batch.
        recipient_run_id: Agent Run consuming the completion and event-ID prefix.
        attempt_id: Attempt ID stored as correlation ID.
        body: Canonical BackgroundRunCompleted JSON; it must include ``notification_id``.

    Returns:
        None; one ``session_events`` row is inserted with type ``BACKGROUND_RUN_COMPLETED`` and actor ``durable_control``.

    Raises:
        PreconditionFailed: The body is invalid JSON or has no ``notification_id``. SQLite uniqueness/constraint failures propagate to the transaction owner.

    Example:
        In the chapter-12 stream, a body containing notification ID ``notify-search-12`` for revision 41 inserts event ID ``run-tcjbf-ch12:context:notify-search-12``."""
    try:
        payload = json.loads(body)
        notification_id = str(payload["notification_id"])
    except (ValueError, KeyError, TypeError) as error:
        raise PreconditionFailed(f"malformed context event: {error}") from error
    source = connection.execute(
        '''
        SELECT n.source_terminal_version, r.task_id, r.input_json, r.kind,
               r.created_by_run_id, r.completion_delivery,
               r.completion_recipient_run_id
          FROM durable_notifications n
          JOIN durable_runs r ON r.run_id = n.source_run_id
         WHERE n.notification_id = ?
        ''',
        (notification_id,),
    ).fetchone()
    payload['recipient_run_id'] = recipient_run_id
    if source is not None:
        identity = json.loads(source['input_json'])
        payload.update(task_id=source['task_id'], source_terminal_version=source['source_terminal_version'],
                       agent_id=identity.get('definition_id') or identity.get('agent_id') or 'subagent',
                       run_kind=str(source['kind']))
        if (
            str(source['kind']) == 'TOOL'
            and source['created_by_run_id'] is not None
            and (
                source['created_by_run_id'] != recipient_run_id
                or str(source['completion_delivery']) != 'NOTIFY'
                or source['completion_recipient_run_id'] != recipient_run_id
            )
        ):
            raise PreconditionFailed('background Tool notification identity does not match its recipient')
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    connection.execute(
        """
        INSERT INTO session_events(
            event_id, session_id, revision, event_type, occurred_at, actor,
            turn_id, task_id, agent_run_id, tool_call_id, correlation_id,
            schema_version, payload_json
        ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?, NULL, ?, 1, ?)
        """,
        (
            f"{recipient_run_id}:context:{notification_id}",
            session_id,
            revision,
            EventType.BACKGROUND_RUN_COMPLETED.value,
            occurred_at,
            CONTEXT_ACTOR,
            recipient_run_id,
            attempt_id,
            body,
        ),
    )
