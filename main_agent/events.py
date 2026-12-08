"""Semantic control events and deterministic Session state reduction."""
from __future__ import annotations

from main_agent.models import BackgroundCompletion

from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from main_agent.acceptance import AcceptanceSpec, content_digest
from main_agent.approval_policies import approval_policy
from main_agent.memory_reference import MemoryReference
from main_agent.models import (
    AcceptanceDecision,
    AcceptanceRecord,
    AgentRunRef,
    EffectDecisionRecord,
    ApprovalIdentity,
    ApprovalKind,
    ApprovalRecord,
    ApprovalStatus,
    ArtifactRef,
    GrantRecord,
    GrantStatus,
    MainSession,
    MessageRecord,
    SessionState,
    SessionStatus,
    TaskMode,
    TaskRecord,
    TaskStatus,
    TurnRecord,
    TurnStatus,
)


class EventType(str, Enum):
    """Names of semantic control events in the persisted Session event schema.

    Each value selects one ``SessionReducer`` handler; values are serialized exactly as their CamelCase strings, so changing them would change stored event compatibility.

    Example:
        ``EventType.TURN_STARTED.value`` is ``"TurnStarted"``, the event recorded after the user message creates a new chapter turn."""

    SESSION_CREATED = "SessionCreated"
    SESSION_SCOPED = "SessionScoped"
    SESSION_ARCHIVED = "SessionArchived"
    USER_MESSAGE_RECEIVED = "UserMessageReceived"
    REVIEW_MESSAGE_RECEIVED = "ReviewMessageReceived"
    TURN_STARTED = "TurnStarted"
    TURN_PAUSED = "TurnPaused"
    TURN_RESUMED = "TurnResumed"
    MAIN_REPLY_COMMITTED = "MainReplyCommitted"
    TURN_FINISHED = "TurnFinished"
    TASK_CREATED = "TaskCreated"
    TASK_TOUCHED = "TaskTouched"
    TASK_DEPENDENCY_ADDED = "TaskDependencyAdded"
    TASK_READY = "TaskReady"
    TASK_CLAIMED = "TaskClaimed"
    TASK_STARTED = "TaskStarted"
    TASK_ATTEMPT_STARTED = "TaskAttemptStarted"
    TASK_RETRY_REQUESTED = "TaskRetryRequested"
    TASK_PAUSED = "TaskPaused"
    TASK_RESUMED = "TaskResumed"
    TASK_CANDIDATE_SUBMITTED = "TaskCandidateSubmitted"
    ACCEPTANCE_RECORDED = "AcceptanceRecorded"
    TASK_REVISION_REQUESTED = "TaskRevisionRequested"
    TASK_ESCALATED = "TaskEscalated"
    TASK_ACCEPTED = "TaskAccepted"
    TASK_FAILED = "TaskFailed"
    TASK_CANCELLED = "TaskCancelled"
    AGENT_RUN_STARTED = "AgentRunStarted"
    AGENT_RUN_FINISHED = "AgentRunFinished"
    APPROVAL_REQUESTED = "ApprovalRequested"
    APPROVAL_DECIDED = "ApprovalDecided"
    APPROVAL_INVALIDATED = "ApprovalInvalidated"
    GRANT_CONSUMED = "GrantConsumed"
    ARTIFACT_PUBLISHED = "ArtifactPublished"
    CONTEXT_COMPACTED = "ContextCompacted"
    #: A background child's completion was consumed into an Agent's context by
    #: the durable control plane (core model 12.4). Written only by the v2
    #: ``ContextAppender``, inside the consumption transaction.
    BACKGROUND_RUN_COMPLETED = "BackgroundRunCompleted"
    #: A person's structured decision about one durable reconciliation
    #: obligation — an assertion, not yet adopted (Q23 design §2.4). Written only
    #: by the trusted effect-decision entry, in the transaction that decides it.
    EFFECT_DECISION_SUBMITTED = "EffectDecisionSubmitted"
    REMOTE_STOP_CONFIRMED = "RemoteStopConfirmed"
    #: What the durable control plane did with that decision: APPLIED,
    #: SUPERSEDED or CONFLICT. Written beside it, in the same transaction.
    EFFECT_DECISION_OUTCOME = "EffectDecisionOutcome"


@dataclass(frozen=True)
class SessionEvent:
    """One immutable versioned event in a Session's append-only stream.

    Attributes:
        event_id: Stable event identity used for idempotent append behavior.
        session_id: Session whose stream contains this event.
        revision: Positive one-based stream revision, used to order and CAS writes.
        event_type: Semantic event kind from the persisted schema.
        occurred_at: Event timestamp used by state projection.
        actor: Principal or host component that caused the event.
        payload: Event-specific mapping consumed by the matching reducer handler.
        turn_id: Optional turn correlation.
        task_id: Optional Task correlation.
        agent_run_id: Optional Agent Run correlation.
        tool_call_id: Optional Tool call correlation.
        correlation_id: Optional cross-record correlation string.
        schema_version: Persisted event schema version; currently 1.

    Example:
        ``SessionEvent(event_id="event-turn-start-ch50", session_id="session-novel-17", revision=2, event_type=EventType.TURN_STARTED, occurred_at="2026-10-08T09:01:00+08:00", actor="turn-coordinator", payload={}, turn_id="turn-ch50")`` records the second event for that chapter turn."""

    event_id: str
    session_id: str
    revision: int
    event_type: EventType
    occurred_at: str
    actor: str
    payload: Mapping[str, Any]
    turn_id: str | None = None
    task_id: str | None = None
    agent_run_id: str | None = None
    tool_call_id: str | None = None
    correlation_id: str | None = None
    schema_version: int = 1

    def __post_init__(self) -> None:
        """Reject malformed event identity or unsupported persisted schema before the event can enter a stream.

        Returns:
            ``None`` when ``event_id``, ``session_id``, and ``actor`` are nonempty, ``revision`` is positive, and ``schema_version`` is 1.

        Raises:
            ValueError: Any required string is empty, revision is not positive, or schema version is unsupported.

        Example:
            A ``TURN_STARTED`` event at revision 2 with actor ``"turn-coordinator"`` passes; the same event with revision 0 raises ``ValueError``."""
        if not self.event_id or not self.session_id or not self.actor:
            raise ValueError("event_id, session_id and actor are required")
        if self.revision <= 0:
            raise ValueError("event revision must be positive")
        if self.schema_version != 1:
            raise ValueError("unsupported event schema version")

    def to_dict(self) -> dict[str, Any]:
        """Serialize all event identity, ordering, payload, correlation, and schema fields into a JSON-compatible mapping.

        Returns:
            Mapping with keys ``event_id``, ``session_id``, ``revision``, ``event_type`` (string value), ``occurred_at``, ``actor``, a plain ``payload`` dict, each optional correlation ID, and ``schema_version``.

        Example:
            Serializing the chapter-50 ``TURN_STARTED`` event yields ``{"event_id": "event-turn-start-ch50", "session_id": "session-novel-17", "revision": 2, "event_type": "TurnStarted", "occurred_at": "2026-10-08T09:01:00+08:00", "actor": "turn-coordinator", "payload": {}, "turn_id": "turn-ch50", "task_id": None, "agent_run_id": None, "tool_call_id": None, "correlation_id": None, "schema_version": 1}``."""
        return {
            "event_id": self.event_id,
            "session_id": self.session_id,
            "revision": self.revision,
            "event_type": self.event_type.value,
            "occurred_at": self.occurred_at,
            "actor": self.actor,
            "payload": dict(self.payload),
            "turn_id": self.turn_id,
            "task_id": self.task_id,
            "agent_run_id": self.agent_run_id,
            "tool_call_id": self.tool_call_id,
            "correlation_id": self.correlation_id,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SessionEvent":
        """Rebuild a typed event from its persisted mapping.

        Args:
            payload: Mapping produced by ``to_dict``; ``event_type`` must be a valid persisted EventType string and required constructor fields must be present.

        Returns:
            ``SessionEvent`` with ``event_type`` converted back to its enum member and remaining fields preserved.

        Raises:
            KeyError: A required event field is missing.
            ValueError: Event type is unknown or event identity/schema validation fails.

        Example:
            Restoring the chapter-50 serialized event with ``event_type="TurnStarted"`` returns an event where ``event.event_type is EventType.TURN_STARTED``."""
        data = dict(payload)
        data["event_type"] = EventType(data["event_type"])
        return cls(**data)


@dataclass(frozen=True)
class SessionEventDraft:
    """Describe a semantic event before the event log assigns its revision.

    Attributes:
        event_type: EventType enum or persisted event-name string.
        payload: Event-specific state-transition mapping.
        actor: Principal/host author of the event.
        event_id: Optional caller-supplied idempotency identity.
        occurred_at: Optional caller-supplied event timestamp.
        turn_id: Optional Turn correlation.
        task_id: Optional Task correlation.
        agent_run_id: Optional Agent Run correlation.
        tool_call_id: Optional tool-call correlation.
        correlation_id: Optional caller-defined cross-record correlation.

    Example:
        ``SessionEventDraft(EventType.TURN_STARTED, {}, "turn-coordinator", turn_id="turn-ch50")`` gives ``SessionStore.append_many`` an event description; the store assigns its stream revision."""

    event_type: EventType | str
    payload: Mapping[str, Any]
    actor: str
    event_id: str | None = None
    occurred_at: str | None = None
    turn_id: str | None = None
    task_id: str | None = None
    agent_run_id: str | None = None
    tool_call_id: str | None = None
    correlation_id: str | None = None


class InvalidTransition(ValueError):
    """Raised when an event cannot be applied to the current Session state or violates a durable lifecycle invariant.

    Examples include a stale/nonsequential revision, resuming a nonpaused Turn, accepting a Task without matching acceptance evidence, or consuming an exhausted grant.

    Example:
        ``InvalidTransition("expected revision 3, got 5")`` carries that lifecycle failure message; the reducer raises it without mutating the prior Session snapshot."""

    pass


_TERMINAL_TURNS = frozenset({TurnStatus.RESPONDED, TurnStatus.FAILED})
_TERMINAL_TASKS = frozenset({TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED})


def _unique(items, value):
    """Return the original tuple when ``value`` already exists; otherwise return a new tuple with it appended.

    Args:
        items: Existing tuple of stable IDs.
        value: Hashable ID to include once.

    Returns:
        The unchanged tuple object when membership already holds, otherwise ``(*items, value)``.

    Example:
        ``_unique(("turn-ch49",), "turn-ch50")`` returns ``("turn-ch49", "turn-ch50")``; appending ``"turn-ch49"`` again leaves the tuple unchanged."""
    return items if value in items else (*items, value)


def _identity(payload: Mapping[str, Any]) -> ApprovalIdentity:
    """Parse an ApprovalIdentity from the nested ``identity`` mapping or from identity fields directly.

    Args:
        payload: Event payload with ``identity`` or fields ``capability_id``, ``tool_view_id``, ``arguments_digest``, and ``assessment_fingerprint``; optional resource/skill/subject fields are copied too.

    Returns:
        ``ApprovalIdentity`` with string ID/digest fields and ``resource_scope`` converted to a tuple.

    Raises:
        ValueError: The selected nested/direct identity value is not a mapping.

    Example:
        Parsing a chapter-write approval payload with capability ``"fs.write"`` and resource scope ``["workspace://novel/outline.md#write"]`` returns an identity whose resource scope is the tuple ``("workspace://novel/outline.md#write",)``."""
    value = payload.get("identity", payload)
    if not isinstance(value, Mapping):
        raise ValueError("approval identity must be an object")
    return ApprovalIdentity(
        capability_id=str(value.get("capability_id", "")),
        tool_view_id=str(value.get("tool_view_id", "")),
        arguments_digest=str(value.get("arguments_digest", "")),
        assessment_fingerprint=str(value.get("assessment_fingerprint", "")),
        resource_scope=tuple(value.get("resource_scope", ())),
        owner_skill_id=value.get("owner_skill_id"),
        owner_skill_digest=value.get("owner_skill_digest"),
        subject_digest=value.get("subject_digest"),
    )


class SessionReducer:
    """Deterministically fold ordered semantic events into the materialized SessionState aggregate.

    The reducer validates session identity and exact next revision before dispatch. It deep-copies an existing aggregate so a rejected event cannot partially mutate the caller's state; the first event must be ``SESSION_CREATED`` at revision 1.

    Example:
        ``event = SessionEvent(event_id="event-session-created-novel-17", session_id="session-novel-17", revision=1, event_type=EventType.SESSION_CREATED, occurred_at="2026-10-08T09:00:00+08:00", actor="turn-coordinator", payload={"principal_id": "author-7", "project_id": "novel-project", "workspace_id": "workspace-novel-17", "novel_id": "tcjbf", "primary_world_id": "W0"})``
        ``state = SessionReducer().apply(None, event)`` returns revision 1; applying a later event with a skipped revision raises ``InvalidTransition`` and leaves this snapshot unchanged."""

    def apply(self, state: SessionState | None, event: SessionEvent) -> SessionState:
        """Apply one event to the matching Session state and return the next aggregate snapshot.

        Args:
            state: Current ``SessionState`` or ``None`` for the initial event.
            event: Event for the same session at exactly the next revision; its type selects the transition handler.

        Returns:
            A new ``SessionState``: for an initial SessionCreated event it creates the aggregate; otherwise it deep-copies the current state, applies the handler, then advances ``event_revision`` and ``updated_at``. The provided state object is not mutated.

        Raises:
            InvalidTransition: The initial event is not SessionCreated/revision 1, session IDs differ, revision is not exactly next, SessionCreated repeats, the event type has no handler, or the handler rejects the current lifecycle state.

        Example:
            Applying revision-2 ``TURN_STARTED`` to the revision-1 state containing the newly created ``turn-ch50`` returns a new aggregate with that turn RUNNING and ``session.event_revision == 2``."""
        if state is None:
            if event.event_type != EventType.SESSION_CREATED or event.revision != 1:
                raise InvalidTransition("the first event must be SessionCreated at revision 1")
            return self._create(event)
        if state.session.session_id != event.session_id:
            raise InvalidTransition("event session_id does not match state")
        expected = state.session.event_revision + 1
        if event.revision != expected:
            raise InvalidTransition(f"expected revision {expected}, got {event.revision}")
        if event.event_type == EventType.SESSION_CREATED:
            raise InvalidTransition("SessionCreated cannot be repeated")

        result = deepcopy(state)
        handler = getattr(self, f"_on_{event.event_type.value}", None)
        if handler is None:
            raise InvalidTransition(f"unsupported event type: {event.event_type.value}")
        handler(result, event)
        result.session.event_revision = event.revision
        result.session.updated_at = event.occurred_at
        return result

    @staticmethod
    def _create(event: SessionEvent) -> SessionState:
        """Construct the initial aggregate from the first SessionCreated event.

        Args:
            event: Revision-1 creation event. Its payload requires ``principal_id``, ``project_id``, and ``workspace_id``; optional ``novel_id``, ``primary_world_id``, and permission profile are copied into MainSession.

        Returns:
            New ``SessionState`` containing a MainSession whose created/updated timestamps come from the event and whose event revision is 1.

        Example:
            A first event for ``session-novel-17`` with principal ``author-7``, project ``novel-project``, and workspace ``novel-workspace`` creates the initial state at revision 1."""
        p = event.payload
        session = MainSession(
            session_id=event.session_id,
            principal_id=str(p["principal_id"]),
            project_id=str(p["project_id"]),
            workspace_id=str(p["workspace_id"]),
            novel_id=p.get("novel_id"),
            primary_world_id=p.get("primary_world_id"),
            created_at=event.occurred_at,
            updated_at=event.occurred_at,
            permission_profile=dict(p.get("permission_profile", {})),
            event_revision=1,
        )
        return SessionState(session=session)

    @staticmethod
    def _turn(state: SessionState, event: SessionEvent) -> TurnRecord:
        """Resolve the Turn identified by the event correlation or payload.

        Args:
            state: Session aggregate with its turn map.
            event: Event whose top-level ``turn_id`` takes precedence over payload ``turn_id``.

        Returns:
            The matching mutable ``TurnRecord`` from ``state.turns``.

        Raises:
            InvalidTransition: The resolved Turn ID is absent.

        Example:
            A chapter-50 approval event with ``turn_id="turn-ch50"`` returns the existing turn record that the handler will update."""
        turn_id = event.turn_id or str(event.payload.get("turn_id", ""))
        try:
            return state.turns[turn_id]
        except KeyError as exc:
            raise InvalidTransition(f"unknown turn: {turn_id}") from exc

    @staticmethod
    def _task(state: SessionState, event: SessionEvent) -> TaskRecord:
        """Resolve the Task identified by the event correlation or payload.

        Args:
            state: Session aggregate with its Task map.
            event: Event whose top-level ``task_id`` takes precedence over payload ``task_id``.

        Returns:
            The matching mutable ``TaskRecord`` from ``state.tasks``.

        Raises:
            InvalidTransition: The resolved Task ID is absent.

        Example:
            A candidate-submission event correlated to ``task-outline-ch50`` returns that Task record for its transition to verification."""
        task_id = event.task_id or str(event.payload.get("task_id", ""))
        try:
            return state.tasks[task_id]
        except KeyError as exc:
            raise InvalidTransition(f"unknown task: {task_id}") from exc

    def _touch_task(self, state: SessionState, task: TaskRecord, turn_id: str, at: str) -> None:
        """Update the Task and Turn timestamps and maintain their unique touched-ID references.

        Args:
            state: Mutable Session aggregate containing the target Turn.
            task: Mutable TaskRecord being touched.
            turn_id: Existing Turn ID to associate with the Task.
            at: Event timestamp copied to both records.

        Returns:
            ``None``; updates ``task.last_touched_turn_id``, its unique ``touched_turn_ids``, and its timestamp, plus the Turn's unique ``touched_task_ids`` and timestamp.

        Raises:
            InvalidTransition: ``turn_id`` is unknown.

        Example:
            Touching ``task-outline-ch50`` from ``turn-ch50`` records each correlation once even when the same event is replayed into a reconstructed state."""
        if turn_id not in state.turns:
            raise InvalidTransition(f"unknown turn: {turn_id}")
        task.last_touched_turn_id = turn_id
        task.touched_turn_ids = _unique(task.touched_turn_ids, turn_id)
        task.updated_at = at
        turn = state.turns[turn_id]
        turn.touched_task_ids = _unique(turn.touched_task_ids, task.task_id)
        turn.updated_at = at

    def _on_SessionScoped(self, state, event):
        """Apply the ``SessionScoped`` event to the mutable session aggregate.

        Update only the session scope fields present in the payload: project, workspace, novel, or primary world. Unspecified scope fields are preserved.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.
            The handler reads optional payload keys read: ``project_id``, ``workspace_id``, ``novel_id``, ``primary_world_id``.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Example:
            For the novel session, a scope event setting ``novel_id="tcjbf"`` and ``primary_world_id="W0"`` changes those fields while preserving an omitted ``workspace_id``."""
        p = event.payload
        for name in ("project_id", "workspace_id", "novel_id", "primary_world_id"):
            if name in p:
                setattr(state.session, name, p[name])

    def _on_SessionArchived(self, state, event):
        """Apply the ``SessionArchived`` event to the mutable session aggregate.

        Mark the session archived only after its active turn has cleared; an active turn prevents archival.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: cannot archive a session with an active turn.

        Example:
            After ``turn-ch50`` has completed and ``active_turn_id`` is clear, archival changes the session status to ``ARCHIVED``."""
        if state.session.active_turn_id:
            raise InvalidTransition("cannot archive a session with an active turn")
        state.session.status = SessionStatus.ARCHIVED

    def _on_ReviewMessageReceived(self, state, event):
        """Append user chat to an existing paused review without deciding it."""
        approval = state.approvals.get(str(event.payload.get('approval_id', '')))
        turn = state.turns.get(event.turn_id or '')
        if (turn is None or state.session.active_turn_id != event.turn_id
                or turn.status != TurnStatus.PAUSED_PERMISSION or approval is None
                or approval.status != ApprovalStatus.PENDING
                or approval.agent_run_id != event.agent_run_id
                or event.actor != 'principal:' + state.session.principal_id):
            raise InvalidTransition('review chat requires the principal and a pending approval on the active paused Run')
        message_id = str(event.payload['message_id'])
        if message_id in state.messages:
            raise InvalidTransition('review message already exists')
        state.messages[message_id] = MessageRecord(message_id=message_id, session_id=event.session_id,
            turn_id=event.turn_id, role='user', content=str(event.payload['content']), created_at=event.occurred_at)
        state.message_order.append(message_id)

    def _on_UserMessageReceived(self, state, event):
        """Apply the ``UserMessageReceived`` event to the mutable session aggregate.

        Create the user MessageRecord and new TurnRecord, append the message ID to durable conversation order, and make that turn active. The session must be active and cannot already own another turn.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: session is not active; another turn is still active.

        Example:
            Submitting the question about the brass key in ``ch.00050`` creates its user message, creates ``turn-ch50``, and sets that turn as active."""
        turn_id = event.turn_id or str(event.payload["turn_id"])
        if state.session.status != SessionStatus.ACTIVE:
            raise InvalidTransition("session is not active")
        if state.session.active_turn_id and state.session.active_turn_id != turn_id:
            raise InvalidTransition("another turn is still active")
        if turn_id in state.turns:
            raise InvalidTransition(f"turn already exists: {turn_id}")
        message_id = str(event.payload["message_id"])
        if message_id in state.messages:
            raise InvalidTransition(f"message already exists: {message_id}")
        reference = event.payload.get("memory_reference")
        state.messages[message_id] = MessageRecord(
            message_id=message_id,
            session_id=event.session_id,
            turn_id=turn_id,
            role="user",
            content=str(event.payload.get("content", "")),
            created_at=event.occurred_at,
            memory_reference=MemoryReference(**reference) if reference is not None else None,
        )
        state.message_order.append(message_id)
        state.turns[turn_id] = TurnRecord(
            turn_id=turn_id,
            session_id=event.session_id,
            created_at=event.occurred_at,
            updated_at=event.occurred_at,
            user_message_id=message_id,
        )
        state.session.active_turn_id = turn_id

    def _on_TurnStarted(self, state, event):
        """Apply the ``TurnStarted`` event to the mutable session aggregate.

        Move the referenced turn from RECEIVED to RUNNING and update its timestamp.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Example:
            Applying ``TURN_STARTED`` to the newly received ``turn-ch50`` changes its status to ``RUNNING``."""
        turn = self._turn(state, event)
        if turn.status != TurnStatus.RECEIVED:
            raise InvalidTransition(f"cannot start turn from {turn.status.value}")
        turn.status = TurnStatus.RUNNING
        turn.updated_at = event.occurred_at

    def _on_TurnPaused(self, state, event):
        """Apply the ``TurnPaused`` event to the mutable session aggregate.

        Move a nonterminal turn to PAUSED_USER or PAUSED_PERMISSION and retain the supplied pause reason.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: cannot pause a terminal turn; TurnPaused requires a paused status.

        Example:
            When the chapter-outline write awaits authorization, ``TURN_PAUSED`` stores ``PAUSED_PERMISSION`` and its rationale on ``turn-ch50``."""
        turn = self._turn(state, event)
        if turn.status in _TERMINAL_TURNS:
            raise InvalidTransition("cannot pause a terminal turn")
        status = TurnStatus(event.payload.get("status", TurnStatus.PAUSED_USER.value))
        if status not in {TurnStatus.PAUSED_USER, TurnStatus.PAUSED_PERMISSION}:
            raise InvalidTransition("TurnPaused requires a paused status")
        turn.status = status
        turn.pause_reason = str(event.payload.get("reason", ""))
        turn.updated_at = event.occurred_at

    def _on_TurnResumed(self, state, event):
        """Apply the ``TurnResumed`` event to the mutable session aggregate.

        Move a paused user/permission turn back to RUNNING, clear its pause reason, and update its timestamp.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: only a paused turn can resume.

        Example:
            After the chapter-write approval is decided, ``TURN_RESUMED`` changes the paused turn to ``RUNNING`` and clears its pause reason."""
        turn = self._turn(state, event)
        if turn.status not in {TurnStatus.PAUSED_USER, TurnStatus.PAUSED_PERMISSION}:
            raise InvalidTransition("only a paused turn can resume")
        turn.status = TurnStatus.RUNNING
        turn.pause_reason = ""
        turn.updated_at = event.occurred_at

    def _on_MainReplyCommitted(self, state, event):
        """Apply the ``MainReplyCommitted`` event to the mutable session aggregate.

        Append one assistant MessageRecord, set the turn reply ID/status to RESPONDED, and clear the session active-turn pointer when it points to this turn. A turn can commit only one terminal reply.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: turn already has a terminal reply.

        Example:
            Committing the answer about the chapter-50 clue adds one assistant message, marks ``turn-ch50`` responded, and clears it as the session active turn."""
        turn = self._turn(state, event)
        if turn.status in _TERMINAL_TURNS or turn.reply_message_id:
            raise InvalidTransition("turn already has a terminal reply")
        message_id = str(event.payload["message_id"])
        if message_id in state.messages:
            raise InvalidTransition(f"message already exists: {message_id}")
        state.messages[message_id] = MessageRecord(
            message_id=message_id,
            session_id=event.session_id,
            turn_id=turn.turn_id,
            role="assistant",
            content=str(event.payload.get("content", "")),
            created_at=event.occurred_at,
        )
        state.message_order.append(message_id)
        turn.reply_message_id = message_id
        turn.status = TurnStatus.RESPONDED
        turn.updated_at = event.occurred_at
        if state.session.active_turn_id == turn.turn_id:
            state.session.active_turn_id = None

    def _on_TurnFinished(self, state, event):
        """Apply the ``TurnFinished`` event to the mutable session aggregate.

        Set the turn to a terminal status and clear the active-turn pointer. RESPONDED requires a prior MainReplyCommitted event.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: responded turn requires MainReplyCommitted; TurnFinished requires a terminal status.

        Example:
            Finishing a failed chapter-50 turn records the terminal status and clears the active-turn pointer; a responded status is refused until its reply event exists."""
        turn = self._turn(state, event)
        requested = TurnStatus(event.payload.get("status", turn.status.value))
        if requested == TurnStatus.RESPONDED and not turn.reply_message_id:
            raise InvalidTransition("responded turn requires MainReplyCommitted")
        if requested not in _TERMINAL_TURNS:
            raise InvalidTransition("TurnFinished requires a terminal status")
        turn.status = requested
        turn.updated_at = event.occurred_at
        if state.session.active_turn_id == turn.turn_id:
            state.session.active_turn_id = None

    def _on_TaskCreated(self, state, event):
        """Apply the ``TaskCreated`` event to the mutable session aggregate.

        Create a TaskRecord from its goal, mode, resource/capability scope, acceptance specification, and dependency metadata; associate it with its creating turn.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.
            The handler reads required payload keys: ``created_turn_id``, ``goal``, ``task_id``; optional payload keys read: ``acceptance_spec``, ``dependencies``, ``idempotency_key``, ``input_artifact_ids``, ``input_revision``, ``isolation``, ``mode``, ``parent_task_id``, ``read_set``, ``required_capabilities``, ``write_set``.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: creating turn is unknown or acceptance specification is invalid.

        Example:
            Creating ``task-outline-ch50`` from ``turn-ch50`` records its execute mode, chapter read/write sets, and acceptance checks, and touches the creating turn."""
        p = event.payload
        task_id = event.task_id or str(p["task_id"])
        turn_id = event.turn_id or str(p["created_turn_id"])
        if task_id in state.tasks:
            raise InvalidTransition(f"task already exists: {task_id}")
        if turn_id not in state.turns:
            raise InvalidTransition(f"unknown creating turn: {turn_id}")
        spec = AcceptanceSpec.from_dict(p.get("acceptance_spec"))
        task = TaskRecord(
            task_id=task_id,
            session_id=event.session_id,
            created_turn_id=turn_id,
            goal=str(p["goal"]),
            mode=TaskMode(p.get("mode", TaskMode.READ.value)),
            created_at=event.occurred_at,
            updated_at=event.occurred_at,
            last_touched_turn_id=turn_id,
            touched_turn_ids=(turn_id,),
            parent_task_id=p.get("parent_task_id"),
            dependencies=tuple(p.get("dependencies", ())),
            input_artifact_ids=tuple(p.get("input_artifact_ids", ())),
            required_capabilities=tuple(p.get("required_capabilities", ())),
            read_set=tuple(p.get("read_set", ())),
            write_set=tuple(p.get("write_set", ())),
            input_revision=p.get("input_revision"),
            isolation=str(p.get("isolation", "shared_read")),
            idempotency_key=p.get("idempotency_key"),
            acceptance_spec=spec.to_dict(),
            acceptance_spec_digest=spec.digest,
        )
        state.tasks[task_id] = task
        state.turns[turn_id].touched_task_ids = _unique(
            state.turns[turn_id].touched_task_ids, task_id
        )

    def _on_TaskTouched(self, state, event):
        """Apply the ``TaskTouched`` event to the mutable session aggregate.

        Update the Task and referenced Turn timestamps and add their reciprocal touched-task/turn IDs without duplicating an existing reference.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Example:
            Touching ``task-outline-ch50`` from ``turn-ch50`` updates both timestamps and adds each ID to the other's touched-ID history once."""
        task = self._task(state, event)
        turn_id = event.turn_id or str(event.payload["turn_id"])
        self._touch_task(state, task, turn_id, event.occurred_at)

    def _on_TaskDependencyAdded(self, state, event):
        """Apply the ``TaskDependencyAdded`` event to the mutable session aggregate.

        Add the dependency ID once to a nonterminal Task; self-dependency and edits to a terminal Task are refused.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: cannot change a terminal task; task cannot depend on itself.

        Example:
            Adding ``task-read-ch50`` to ``task-outline-ch50`` records that the outline work depends on the chapter-reading Task; adding itself as a dependency is refused."""
        task = self._task(state, event)
        if task.status in _TERMINAL_TASKS:
            raise InvalidTransition("cannot change a terminal task")
        dependency_id = str(event.payload["dependency_id"])
        if dependency_id == task.task_id:
            raise InvalidTransition("task cannot depend on itself")
        task.dependencies = _unique(task.dependencies, dependency_id)
        task.updated_at = event.occurred_at

    def _set_task_status(self, state, event, allowed, target):
        """Apply a TaskStatus change after checking the event-specific allowed source states.

        Args:
            state: Mutable Session aggregate containing the Task.
            event: Event carrying the Task ID, event timestamp, and optional turn correlation.
            allowed: Set of TaskStatus values from which this transition is valid.
            target: Status to store after validation.

        Returns:
            The updated ``TaskRecord``; also updates its timestamp and, when ``event.turn_id`` exists, touches both Task and Turn references.

        Raises:
            InvalidTransition: The Task's current status is not in ``allowed`` or its correlated Turn does not exist.

        Example:
            Applying the ready transition passes ``{TaskStatus.PENDING}`` and ``TaskStatus.READY``; the helper returns the Task after changing its status and timestamp."""
        task = self._task(state, event)
        if task.status not in allowed:
            raise InvalidTransition(
                f"cannot move task {task.task_id} from {task.status.value} to {target.value}"
            )
        task.status = target
        task.updated_at = event.occurred_at
        if event.turn_id:
            self._touch_task(state, task, event.turn_id, event.occurred_at)
        return task

    def _on_TaskReady(self, state, event):
        """Apply the ``TaskReady`` event to the mutable session aggregate.

        Transition a PENDING Task to READY.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: current Task status is not an allowed source status.

        Example:
            When its prerequisites are satisfied, ``task-outline-ch50`` transitions from ``PENDING`` to ``READY``."""
        self._set_task_status(state, event, {TaskStatus.PENDING}, TaskStatus.READY)

    def _on_TaskClaimed(self, state, event):
        """Apply the ``TaskClaimed`` event to the mutable session aggregate.

        Transition a READY Task to CLAIMED and assign its worker/assignee.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: current Task status is not an allowed source status.

        Example:
            Assigning ``task-outline-ch50`` to ``outline-agent`` transitions it from ``READY`` to ``CLAIMED``."""
        task = self._set_task_status(state, event, {TaskStatus.READY}, TaskStatus.CLAIMED)
        task.assignee = str(event.payload["assignee"])

    def _on_TaskStarted(self, state, event):
        """Apply ``TaskStarted`` to the mutable session aggregate.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy.
            event: ``TaskStarted`` event identifying the Task through event correlation or payload and carrying the event timestamp.

        Returns:
            ``None``; changes only a ``CLAIMED`` Task to ``RUNNING`` and updates its timestamp. ``SessionReducer.apply`` returns the resulting aggregate with revision/time advanced.

        Raises:
            InvalidTransition: The Task is not currently ``CLAIMED``.

        Example:
            Starting claimed ``task-outline-ch50`` changes it to ``RUNNING``; a ready but unclaimed Task must first receive ``TaskClaimed``."""
        self._set_task_status(state, event, {TaskStatus.CLAIMED}, TaskStatus.RUNNING)

    def _on_TaskAttemptStarted(self, state, event):
        """Apply the ``TaskAttemptStarted`` event to the mutable session aggregate.

        Increment attempt tracking for a RUNNING Task, subject to its attempt budget.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: attempt requires a running task; task attempt budget exhausted.

        Example:
            A new worker attempt for the running outline Task increments its attempt counter while within the configured budget."""
        task = self._task(state, event)
        if task.status != TaskStatus.RUNNING:
            raise InvalidTransition("attempt requires a running task")
        maximum = int(task.acceptance_spec.get("max_attempts", 3))
        if task.attempt_count >= maximum:
            raise InvalidTransition("task attempt budget exhausted")
        task.attempt_count += 1
        task.updated_at = event.occurred_at

    def _on_TaskRetryRequested(self, state, event):
        """Apply ``TaskRetryRequested`` to the mutable session aggregate.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy.
            event: Retry event identifying a Task and carrying an optional structured ``error`` payload.

        Returns:
            ``None``; for a running Task within its attempt budget, clears its assignee, stores the error mapping, and returns the Task to ``READY``. It does not increment ``attempt_count``; the next ``TaskAttemptStarted`` does that.

        Raises:
            InvalidTransition: The Task is not ``RUNNING`` or its attempt budget is exhausted.

        Example:
            After an outline worker fails within budget, retry moves ``task-outline-ch50`` to ``READY`` and clears its assignee; the next worker claim/start increments the attempt count."""
        task = self._task(state, event)
        if task.status != TaskStatus.RUNNING:
            raise InvalidTransition("retry requires a running task")
        maximum = int(task.acceptance_spec.get("max_attempts", 3))
        if task.attempt_count >= maximum:
            raise InvalidTransition("task attempt budget exhausted")
        task.status = TaskStatus.READY
        task.assignee = None
        task.error = dict(event.payload.get("error", {}))
        task.updated_at = event.occurred_at

    def _on_TaskPaused(self, state, event):
        """Apply the ``TaskPaused`` event to the mutable session aggregate.

        Pause active Task execution while preserving the status needed for a later resume.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: current Task status is not an allowed source status.

        Example:
            When an outline Task waits for its write approval, the Task is marked ``PAUSED`` and remembers the status to restore later."""
        task = self._task(state, event)
        if task.status not in {
            TaskStatus.READY, TaskStatus.CLAIMED, TaskStatus.RUNNING, TaskStatus.VERIFYING
        }:
            raise InvalidTransition(f"cannot pause task from {task.status.value}")
        task.paused_from_status = task.status
        task.status = TaskStatus.PAUSED
        task.updated_at = event.occurred_at
        if event.turn_id:
            self._touch_task(state, task, event.turn_id, event.occurred_at)

    def _on_TaskResumed(self, state, event):
        """Apply ``TaskResumed`` to the mutable session aggregate.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy.
            event: Resume event for a paused Task; optional payload ``status`` can select a restore status explicitly.

        Returns:
            ``None``; restores the Task to its remembered pre-pause status unless payload ``status`` overrides it with one of READY, CLAIMED, RUNNING, or VERIFYING, then clears ``paused_from_status`` and updates its timestamp.

        Raises:
            InvalidTransition: The Task is not paused with a saved status, the requested target is not resumable, or the correlated turn cannot be touched.

        Example:
            After chapter-outline approval, a paused Task returns to its remembered ``RUNNING`` status and clears its saved pause status."""
        task = self._task(state, event)
        if task.status != TaskStatus.PAUSED or task.paused_from_status is None:
            raise InvalidTransition("only a paused task can resume")
        requested = event.payload.get("status")
        target = TaskStatus(requested) if requested else task.paused_from_status
        if target not in {
            TaskStatus.READY, TaskStatus.CLAIMED, TaskStatus.RUNNING, TaskStatus.VERIFYING
        }:
            raise InvalidTransition(f"invalid resumed task status: {target.value}")
        task.status = target
        task.paused_from_status = None
        task.updated_at = event.occurred_at
        if event.turn_id:
            self._touch_task(state, task, event.turn_id, event.occurred_at)

    def _on_TaskCandidateSubmitted(self, state, event):
        """Apply the ``TaskCandidateSubmitted`` event to the mutable session aggregate.

        Record the candidate artifact/result digest and move the Task into verification.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: candidate submission violates Task verification state.

        Example:
            Submitting a revised chapter-50 outline candidate records its digest and moves the Task to ``VERIFYING``."""
        allowed = {TaskStatus.RUNNING}
        if event.actor == 'chapter-draft-host' and event.payload.get('review_resubmission') is True:
            allowed.add(TaskStatus.VERIFYING)
        task = self._set_task_status(state, event, allowed, TaskStatus.VERIFYING)
        task.candidate = dict(event.payload.get("candidate", {}))
        task.candidate_digest = str(
            event.payload.get("candidate_digest") or content_digest(task.candidate)
        )
        task.output_artifact_ids = tuple(event.payload.get("output_artifact_ids", ()))
        task.acceptance_report = None
        task.acceptance_report_digest = None

    def _on_TaskRevisionRequested(self, state, event):
        """Apply the ``TaskRevisionRequested`` event to the mutable session aggregate.

        Record rejection feedback for the current candidate and return the Task to revision work while the revision budget remains.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: revision requires a verifying task; revision targets a stale candidate; task revision budget exhausted.

        Example:
            If an outline candidate misses the required chapter-event check, revision feedback is stored and the Task returns to revision work within its revision budget."""
        task = self._task(state, event)
        if task.status != TaskStatus.VERIFYING:
            raise InvalidTransition("revision requires a verifying task")
        if event.payload.get("candidate_digest") != task.candidate_digest:
            raise InvalidTransition("revision targets a stale candidate")
        maximum = int(task.acceptance_spec.get("max_revisions", 2))
        if task.revision_count >= maximum:
            raise InvalidTransition("task revision budget exhausted")
        task.revision_count += 1
        task.revision_feedback = dict(event.payload.get("feedback", {}))
        task.candidate = None
        task.candidate_digest = None
        task.acceptance_report = None
        task.acceptance_report_digest = None
        task.output_artifact_ids = ()
        task.assignee = None
        task.status = TaskStatus.READY
        task.updated_at = event.occurred_at

    def _on_TaskEscalated(self, state, event):
        """Apply the ``TaskEscalated`` event to the mutable session aggregate.

        Mark active Task work escalated with its classification/reason; terminal work cannot be escalated.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: only active work can be escalated.

        Example:
            If an outline Task cannot proceed safely, an escalation records its classification and reason; a completed Task is not changed."""
        task = self._task(state, event)
        if task.status not in {TaskStatus.RUNNING, TaskStatus.VERIFYING}:
            raise InvalidTransition("only active work can be escalated")
        task.paused_from_status = task.status
        task.status = TaskStatus.PAUSED
        task.terminal_reason = str(event.payload.get("classification", "escalated"))
        task.error = {"message": str(event.payload.get("reason", ""))}
        task.updated_at = event.occurred_at

    def _on_AcceptanceRecorded(self, state, event):
        """Apply the ``AcceptanceRecorded`` event to the mutable session aggregate.

        Store an acceptance evidence record bound to the current acceptance specification and candidate digests for a verifying Task.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.
            The handler reads required payload keys: ``acceptance_id``; optional payload keys read: ``acceptance_spec_digest``, ``candidate_digest``, ``checks``, ``decided_at``, ``decision``, ``harness_report``, ``harness_report_digest``, ``reason``, ``reviewer_artifact_ids``.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: acceptance requires a verifying task; acceptance targets a stale specification; acceptance targets a stale candidate; acceptance harness report digest mismatch; acceptance harness report identity mismatch; mandatory harness checks cannot be overridden; acceptance evidence does not match the current candidate/specification.

        Example:
            A successful required-check report is recorded against the exact outline candidate and acceptance-spec digests while the Task is verifying."""
        p = event.payload
        task = self._task(state, event)
        if task.status != TaskStatus.VERIFYING:
            raise InvalidTransition("acceptance requires a verifying task")
        if str(p.get("acceptance_spec_digest", "")) != task.acceptance_spec_digest:
            raise InvalidTransition("acceptance targets a stale specification")
        if str(p.get("candidate_digest", "")) != task.candidate_digest:
            raise InvalidTransition("acceptance targets a stale candidate")
        report = dict(p.get("harness_report", {}))
        report_digest = str(p.get("harness_report_digest", ""))
        if not report_digest or content_digest(report) != report_digest:
            raise InvalidTransition("acceptance harness report digest mismatch")
        if (
            report.get("task_id") != task.task_id
            or report.get("acceptance_spec_digest") != task.acceptance_spec_digest
            or report.get("candidate_digest") != task.candidate_digest
        ):
            raise InvalidTransition("acceptance harness report identity mismatch")
        decision = AcceptanceDecision(
            p.get("decision", AcceptanceDecision.PENDING.value)
        )
        if decision == AcceptanceDecision.ACCEPTED and not report.get("mandatory_passed"):
            raise InvalidTransition("mandatory harness checks cannot be overridden")
        task.acceptance_report = report
        task.acceptance_report_digest = report_digest
        acceptance_id = str(p["acceptance_id"])
        if acceptance_id in state.acceptances:
            raise InvalidTransition(f"acceptance already exists: {acceptance_id}")
        state.acceptances[acceptance_id] = AcceptanceRecord(
            acceptance_id=acceptance_id,
            session_id=event.session_id,
            task_id=task.task_id,
            created_at=event.occurred_at,
            decision=decision,
            acceptance_spec_digest=task.acceptance_spec_digest,
            candidate_digest=task.candidate_digest or "",
            harness_report_digest=report_digest,
            checks=tuple(p.get("checks", ())),
            reviewer_artifact_ids=tuple(p.get("reviewer_artifact_ids", ())),
            decided_at=p.get("decided_at"),
            reason=str(p.get("reason", "")),
        )

    def _on_TaskAccepted(self, state, event):
        """Apply the ``TaskAccepted`` event to the mutable session aggregate.

        Complete a Task only when an exact accepted AcceptanceRecord exists and any required user acceptance approval is present.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: TaskAccepted requires an accepted AcceptanceRecord; TaskAccepted requires exact user approval.

        Example:
            The chapter-50 outline Task becomes completed only after its exact candidate has an accepted record and required user approval."""
        task = self._task(state, event)
        accepted = any(
            record.task_id == task.task_id
            and record.decision == AcceptanceDecision.ACCEPTED
            and record.acceptance_spec_digest == task.acceptance_spec_digest
            and record.candidate_digest == task.candidate_digest
            and record.harness_report_digest == task.acceptance_report_digest
            for record in state.acceptances.values()
        )
        if not accepted:
            raise InvalidTransition("TaskAccepted requires an accepted AcceptanceRecord")
        if task.acceptance_spec.get("user_approval_required"):
            approved = any(
                approval_policy(approval.kind).binds_task_acceptance
                and approval.task_id == task.task_id
                and approval.status == ApprovalStatus.APPROVED
                and approval.identity.subject_digest == task.candidate_digest
                for approval in state.approvals.values()
            )
            if not approved:
                raise InvalidTransition("TaskAccepted requires exact user approval")
        self._set_task_status(state, event, {TaskStatus.VERIFYING}, TaskStatus.COMPLETED)

    def _on_TaskFailed(self, state, event):
        """Apply the ``TaskFailed`` event to the mutable session aggregate.

        Mark a nonterminal Task failed and retain its structured failure details.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: task is already terminal; target Task is already terminal.

        Example:
            A nonterminal outline Task can be failed with its structured error; a terminal Task cannot be failed a second time."""
        task = self._task(state, event)
        if task.status in _TERMINAL_TASKS:
            raise InvalidTransition("task is already terminal")
        task.status = TaskStatus.FAILED
        task.error = dict(event.payload.get("error", {}))
        task.terminal_reason = str(event.payload.get("reason", ""))
        task.updated_at = event.occurred_at

    def _on_TaskCancelled(self, state, event):
        """Apply the ``TaskCancelled`` event to the mutable session aggregate.

        Mark a nonterminal Task cancelled and retain its cancellation reason.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: task is already terminal; target Task is already terminal.

        Example:
            Cancelling nonterminal chapter-50 work records cancellation and prevents later active transitions."""
        task = self._task(state, event)
        if task.status in _TERMINAL_TASKS:
            raise InvalidTransition("task is already terminal")
        task.status = TaskStatus.CANCELLED
        task.terminal_reason = str(event.payload.get("reason", ""))
        task.updated_at = event.occurred_at

    def _on_AgentRunStarted(self, state, event):
        """Apply the ``AgentRunStarted`` event to the mutable session aggregate.

        Add an AgentRunRef for the durable run, correlating it with session, turn, and optional Task.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: Agent run identity is invalid or duplicated.

        Example:
            Starting the outline worker records its run ID and its ``turn-ch50``/Task correlation in the session aggregate."""
        run_id = event.agent_run_id or str(event.payload["agent_run_id"])
        turn = self._turn(state, event)
        if run_id in state.agent_runs:
            raise InvalidTransition(f"agent run already exists: {run_id}")
        task_id = event.task_id or event.payload.get("task_id")
        if task_id:
            task = state.tasks.get(str(task_id))
            if task is None:
                raise InvalidTransition(f"unknown task: {task_id}")
            self._touch_task(state, task, turn.turn_id, event.occurred_at)
        state.agent_runs[run_id] = AgentRunRef(
            agent_run_id=run_id,
            session_id=event.session_id,
            turn_id=turn.turn_id,
            task_id=str(task_id) if task_id else None,
            agent_id=str(event.payload.get("agent_id", "")),
            started_at=event.occurred_at,
        )
        turn.agent_run_ids = _unique(turn.agent_run_ids, run_id)

    def _on_AgentRunFinished(self, state, event):
        """Apply the ``AgentRunFinished`` event to the mutable session aggregate.

        Set the referenced AgentRunRef to its terminal result/status; an already terminal run cannot be finished again.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: agent run is already terminal.

        Example:
            Finishing the outline worker records its terminal status and finish time; duplicate finish events are refused."""
        run_id = event.agent_run_id or str(event.payload["agent_run_id"])
        try:
            run = state.agent_runs[run_id]
        except KeyError as exc:
            raise InvalidTransition(f"unknown agent run: {run_id}") from exc
        if run.status != "running":
            raise InvalidTransition("agent run is already terminal")
        run.status = str(event.payload.get("status", "completed"))
        run.finished_at = event.occurred_at
        run.result_artifact_id = event.payload.get("result_artifact_id")
        run.failure_code = event.payload.get("failure_code")

    def _on_ApprovalRequested(self, state, event):
        """Apply the ``ApprovalRequested`` event to the mutable session aggregate.

        Create a pending ApprovalRecord with its kind, exact identity, risk summary, request actor, and run/tool/Task correlations.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.
            The handler reads required payload keys: ``approval_id``, ``kind``; optional payload keys read: ``agent_run_id``, ``requested_by``, ``risk_summary``, ``task_id``, ``tool_call_id``.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: approval identity or approval kind is invalid.

        Example:
            A chapter-write authorization event records the exact assessed call identity as a pending approval, correlated to its Agent Run and tool call."""
        p = event.payload
        approval_id = str(p["approval_id"])
        if approval_id in state.approvals:
            raise InvalidTransition(f"approval already exists: {approval_id}")
        state.approvals[approval_id] = ApprovalRecord(
            approval_id=approval_id,
            session_id=event.session_id,
            kind=ApprovalKind(str(p["kind"])),
            identity=_identity(p),
            requested_at=event.occurred_at,
            requested_by=str(p.get("requested_by", event.actor)),
            risk_summary=str(p.get("risk_summary", "")),
            parameter_preview=str(p.get("parameter_preview", "")),
            inline_effect_choices=tuple(p.get("inline_effect_choices", ())),
            task_id=event.task_id or p.get("task_id"),
            agent_run_id=event.agent_run_id or p.get("agent_run_id"),
            tool_call_id=event.tool_call_id or p.get("tool_call_id"),
        )

    def _on_ApprovalDecided(self, state, event):
        """Apply the ``ApprovalDecided`` event to the mutable session aggregate.

        Apply the approval decision to a pending approval and, for an affirmative decision, create/update its grant according to the recorded grant metadata.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.
            The handler reads required payload keys: ``approval_id``, ``grant_id``; optional payload keys read: ``approved``, ``decided_by``, ``expires_at``, ``reason``, ``remaining_uses``.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: approval is already decided; approval is unknown or already decided.

        Example:
            Approving the exact chapter-write request changes its pending approval state and records the associated grant; a previously decided approval cannot be decided again."""
        p = event.payload
        approval_id = str(p["approval_id"])
        try:
            approval = state.approvals[approval_id]
        except KeyError as exc:
            raise InvalidTransition(f"unknown approval: {approval_id}") from exc
        if approval.status != ApprovalStatus.PENDING:
            raise InvalidTransition("approval is already decided")
        approved = bool(p.get("approved"))
        approval.status = ApprovalStatus.APPROVED if approved else ApprovalStatus.DENIED
        approval.decided_at = event.occurred_at
        approval.decided_by = str(p.get("decided_by", event.actor))
        approval.decision_reason = str(p.get("reason", ""))
        approval.inline_effect_decision = p.get("inline_effect_decision")
        if approved and (
            approval.kind is not ApprovalKind.UNCERTAIN_EFFECT or p.get('grant_id')
        ):
            grant_id = str(p["grant_id"])
            if grant_id in state.grants:
                raise InvalidTransition(f"grant already exists: {grant_id}")
            state.grants[grant_id] = GrantRecord(
                grant_id=grant_id,
                approval_id=approval_id,
                session_id=event.session_id,
                identity=approval.identity,
                created_at=event.occurred_at,
                expires_at=p.get("expires_at"),
                remaining_uses=p.get("remaining_uses", 1),
            )

    def _on_ApprovalInvalidated(self, state, event):
        """Apply the ``ApprovalInvalidated`` event to the mutable session aggregate.

        Withdraw a pending approval whose identity can no longer be decided; terminal approval records cannot be invalidated again.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.
            The handler reads required payload keys: ``approval_id``; optional payload keys read: ``invalidated_by``, ``reason``.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: only a pending approval can be invalidated.

        Example:
            If a chapter draft's tool identity changes before authorization, invalidating the pending approval removes it from the set of decisions the user can still make."""
        p = event.payload
        approval_id = str(p["approval_id"])
        try:
            approval = state.approvals[approval_id]
        except KeyError as exc:
            raise InvalidTransition(f"unknown approval: {approval_id}") from exc
        if approval.status != ApprovalStatus.PENDING:
            raise InvalidTransition("only a pending approval can be invalidated")
        approval.status = ApprovalStatus.INVALIDATED
        approval.decided_at = event.occurred_at
        approval.decided_by = str(p.get("invalidated_by", event.actor))
        approval.decision_reason = str(p.get("reason", ""))

    def _on_GrantConsumed(self, state, event):
        """Apply the ``GrantConsumed`` event to the mutable session aggregate.

        Consume one use of an active grant and update its remaining-use/status fields; an inactive or exhausted grant is rejected.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: grant is not active; grant has no remaining uses.

        Example:
            The resumed chapter write consumes one use of its active grant; a consumed or zero-use grant cannot be consumed again."""
        grant_id = str(event.payload["grant_id"])
        try:
            grant = state.grants[grant_id]
        except KeyError as exc:
            raise InvalidTransition(f"unknown grant: {grant_id}") from exc
        if grant.status != GrantStatus.ACTIVE:
            raise InvalidTransition("grant is not active")
        if grant.remaining_uses is not None:
            if grant.remaining_uses <= 0:
                raise InvalidTransition("grant has no remaining uses")
            grant.remaining_uses -= 1
            if grant.remaining_uses == 0:
                grant.status = GrantStatus.CONSUMED

    def _on_ArtifactPublished(self, state, event):
        """Apply the ``ArtifactPublished`` event to the mutable session aggregate.

        Add an immutable ArtifactRef for the published output without copying its body into the SessionState.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.
            The handler reads required payload keys: ``artifact_id``, ``digest``, ``kind``, ``storage_ref``; optional payload keys read: ``metadata``, ``mime_type``, ``producer_agent_run_id``, ``producer_task_id``, ``scope``, ``size``, ``summary``, ``supersedes``.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: artifact identity is invalid.

        Example:
            Publishing the outline candidate adds its artifact ID, digest, storage reference, and bounded summary while leaving the full artifact body in artifact storage."""
        p = event.payload
        artifact_id = str(p["artifact_id"])
        if artifact_id in state.artifacts:
            raise InvalidTransition(f"artifact already exists: {artifact_id}")
        state.artifacts[artifact_id] = ArtifactRef(
            artifact_id=artifact_id,
            session_id=event.session_id,
            kind=str(p["kind"]),
            digest=str(p["digest"]),
            storage_ref=str(p["storage_ref"]),
            created_at=event.occurred_at,
            mime_type=str(p.get("mime_type", "application/octet-stream")),
            size=int(p.get("size", 0)),
            producer_task_id=event.task_id or p.get("producer_task_id"),
            producer_agent_run_id=event.agent_run_id or p.get("producer_agent_run_id"),
            scope=tuple(p.get("scope", ())),
            summary=str(p.get("summary", "")),
            metadata=dict(p.get("metadata", {})),
            supersedes=p.get("supersedes"),
        )

    def _on_BackgroundRunCompleted(self, state, event):
        """Apply the ``BackgroundRunCompleted`` event to the mutable session aggregate.

        Accept a background completion already consumed by the durable control plane and correlate its run/result metadata into the session projection.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Example:
            After the durable control plane consumes a chapter worker's background result, this event adds its completion metadata to the session projection."""
        payload = dict(event.payload)
        payload.setdefault('recipient_run_id', event.agent_run_id or '')
        values = {key: value for key, value in payload.items() if key in BackgroundCompletion.__dataclass_fields__}
        completion = BackgroundCompletion(**values)
        state.background_completions[completion.notification_id] = completion

    def _on_EffectDecisionSubmitted(self, state, event):
        """Apply the ``EffectDecisionSubmitted`` event to the mutable session aggregate.

        Record a human assertion or waiver as a submitted effect decision while the session is not archived; adoption is a separate outcome event.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.
            The handler reads required payload keys: ``approval_id``, ``decision``, ``reconciliation_id``.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: session is archived.

        Example:
            A user assertion that a chapter write succeeded is recorded as submitted first; the event alone does not adopt it as verified state."""
        if state.session.status == SessionStatus.ARCHIVED:
            raise InvalidTransition("session is archived")
        p = event.payload
        decision = p["decision"]
        state.effect_decisions[event.event_id] = EffectDecisionRecord(
            submitted_event_id=event.event_id,
            approval_id=str(p["approval_id"]),
            reconciliation_id=str(p["reconciliation_id"]),
            decision_kind=str(decision["kind"]),
            resolution_kind=decision.get("resolution_kind"),
            statement=str(decision.get("statement", "")),
            reason=str(decision.get("reason", "")),
            revision=event.revision,
        )

    def _on_EffectDecisionOutcome(self, state, event):
        """Apply the ``EffectDecisionOutcome`` event to the mutable session aggregate.

        Record the control plane disposition (APPLIED, SUPERSEDED, or CONFLICT) for its submitted decision while the session is open.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: session is archived.

        Example:
            A later outcome event marks that submitted chapter-write assertion APPLIED, SUPERSEDED, or CONFLICT according to the durable control plane."""
        if state.session.status == SessionStatus.ARCHIVED:
            raise InvalidTransition("session is archived")
        submitted = str(event.payload["submitted_event_id"])
        record = state.effect_decisions.get(submitted)
        if record is None:
            raise InvalidTransition(f"no submitted effect decision {submitted!r}")
        record.outcome = str(event.payload["outcome"])

    def _on_RemoteStopConfirmed(self, state, event):
        """Apply the ``RemoteStopConfirmed`` event to the mutable session aggregate.

        Record the machine confirmation that remote work stopped; the confirmation must identify the relevant run/stop evidence and the session must not be archived.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Raises:
            InvalidTransition: session is archived; remote-stop confirmation payload is incomplete.

        Example:
            After the remote chapter worker confirms it has stopped, this event records its run/stop identity as durable session history."""
        if state.session.status == SessionStatus.ARCHIVED:
            raise InvalidTransition("session is archived")
        required = {"reconciliation_id", "run_id", "observed_target_digest", "after_deadline"}
        if set(event.payload) != required:
            raise InvalidTransition("remote-stop confirmation payload is incomplete")

    def _on_ContextCompacted(self, state, event):
        """Apply the ``ContextCompacted`` event to the mutable session aggregate.

        Update the durable anchor summary from a completed context-compression event; it does not rewrite prior messages.

        Args:
            state: Session aggregate being reduced; ``SessionReducer.apply`` passes a deep copy so the caller's prior snapshot is not mutated.
            event: Event of this handler's type, at the next Session revision, with timestamp and any listed payload fields.

        Returns:
            ``None``; mutates ``state`` in place. ``SessionReducer.apply`` returns the resulting aggregate with revision and updated-at timestamp advanced to this event.

        Example:
            After compressing the chapter discussion, the event replaces the stable anchor summary while prior turn messages remain unchanged."""
        state.session.anchor_summary = str(event.payload.get("anchor_summary", ""))
