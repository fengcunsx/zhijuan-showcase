"""Read scoped conversation evidence from the durable session event log.

For example, a writer can find the request, assistant reply, and accepted task
associated with outlining chapter 50 of ``tcjbf``. The reader does not create a
second history database: it derives evidence from persisted session events,
uses the scope effective at event time, and exposes task candidates only after
their acceptance is recorded.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from typing import Any, Iterable, Mapping

from main_agent.events import EventType, SessionEvent
from main_agent.memory_models import MemoryScope
from main_agent.models import AcceptanceDecision, SessionState, TurnStatus
from main_agent.session_store import SessionNotFound, SessionStore


_KINDS = {
    EventType.USER_MESSAGE_RECEIVED: "user_message",
    EventType.MAIN_REPLY_COMMITTED: "assistant_message",
    EventType.TASK_ACCEPTED: "accepted_task",
}


@dataclass(frozen=True)
class HistoryEvidence:
    """Searchable, scope-filterable evidence derived from one semantic Session event.

    ``content`` is the text used by history search. For accepted tasks it is a
    stable JSON serialization of the accepted goal and candidate; unaccepted
    candidates and non-semantic control events do not produce this record.

    Attributes:
        evidence_id: Stable identifier formed from the session ID and event
            revision, such as ``"session:session-novel-17:revision:12"``.
        kind: One of ``"user_message"``, ``"assistant_message"``, or
            ``"accepted_task"``.
        session_id: Session that owns the source event, e.g.
            ``"session-novel-17"``.
        revision: Positive revision of the source event, e.g. ``12``.
        occurred_at: Source event timestamp in the event store's timestamp
            format, e.g. ``"2026-10-08T09:30:00Z"``.
        content: User-visible message text or accepted task goal/candidate JSON,
            e.g. ``"Please outline chapter 50 before drafting."``.
        turn_id: Associated turn ID, or ``None`` for session-level events, e.g.
            ``"turn-50-outline"``.
        task_id: Associated task ID, or ``None`` when the event is not task
            evidence, e.g. ``"task-outline-ch50"``.
        source_event_id: Durable event ID from the session log, e.g.
            ``"evt-000012"``.

    Example:
        A user message asking to outline chapter 50 at revision 12 becomes
        ``HistoryEvidence("session:session-novel-17:revision:12",
        "user_message", "session-novel-17", 12, "2026-10-08T09:30:00Z",
        "Please outline chapter 50 before drafting.", "turn-50-outline")``.
    """
    evidence_id: str
    kind: str
    session_id: str
    revision: int
    occurred_at: str
    content: str
    turn_id: str | None = None
    task_id: str | None = None
    source_event_id: str = ""
    world_id: str | None = None


class SessionHistoryReader:
    """Search and read semantic Session evidence under event-time scope rules.

    The reader derives evidence from the durable event log instead of maintaining
    a second history store. User messages and committed assistant replies are
    directly searchable. A task candidate appears only after that task has an
    accepted decision. Evidence is filtered by the session scope at the event's
    time; accepted task evidence retains the scope captured when the task was
    created, even if the session later switches novels.

    Args:
        store: Session event store that supplies session IDs, replayed state,
            and ordered events. Shape: ``SessionStore``; example: the store
            persisting ``session-novel-17`` and the chapter-50 outline turn.

    Example:
        ``history = SessionHistoryReader(session_store)``
    """

    def __init__(self, store: SessionStore):
        """Bind history queries to the authoritative Session event store.

        Args:
            store: Store used to enumerate sessions and load their current
                aggregate and ordered events. Shape: ``SessionStore``; example:
                the store holding ``session-novel-17``'s chapter-50 outline turn.

        Returns:
            ``None``. The reader keeps the supplied store as its sole history
            source; it does not copy or mutate the event log.

        Example:
            ``history = SessionHistoryReader(session_store)``
        """
        self.store = store

    def completed_turn_evidence(
        self, scope: MemoryScope, snapshot: SessionState,
    ) -> tuple[HistoryEvidence, ...]:
        """Project scoped evidence from responded turns through a pinned revision.

        The supplied state is a snapshot from the same SessionStore. The host
        selects it before background extraction begins. Events added while the
        extractor works cannot enter this evidence window.
        """
        session = snapshot.session
        finished = {turn.turn_id for turn in snapshot.turns.values() if turn.status == TurnStatus.RESPONDED}
        events = (item for item in self.store.events(session.session_id)
                  if item.revision <= session.event_revision)
        return tuple(item for item in self._visible_evidence(scope, events, snapshot)
                     if item.turn_id in finished)

    def search(
        self,
        scope: MemoryScope,
        query: str,
        *,
        kinds: Iterable[str] = (),
        before: str | None = None,
        after: str | None = None,
        limit: int = 8,
        snippet_chars: int = 500,
    ) -> tuple[dict[str, Any], ...]:
        """Find matching messages and accepted tasks visible in a memory scope.

        Search scans each session's semantic events, applies the scope that was
        effective when each event occurred, then applies kind and exclusive
        timestamp filters. Results are newest first and contain bounded snippets
        rather than full message bodies. A task candidate is searchable only
        after its acceptance record is present in the replayed session state.

        Args:
            scope: Requested access boundary. Shape: ``MemoryScope``; example:
                ``MemoryScope("writer-7", "novel-project", "workspace-1",
                novel_id="tcjbf", primary_world_id="W0")``.
            query: Nonblank case-insensitive substring. Shape: ``str``; example:
                ``"chapter 50 outline"`` to find the outline request or an
                accepted task describing it.
            kinds: Optional iterable selecting evidence types from
                ``"user_message"``, ``"assistant_message"``, and
                ``"accepted_task"``. Shape: ``Iterable[str]``; example:
                ``["user_message", "accepted_task"]``.
            before: Exclusive upper timestamp, or ``None`` for no upper bound.
                Shape: ``str | None``; example:
                ``"2026-10-09T00:00:00Z"`` omits events at or after that time.
            after: Exclusive lower timestamp, or ``None`` for no lower bound.
                Shape: ``str | None``; example:
                ``"2026-10-08T00:00:00Z"`` omits events at or before that time.
            limit: Maximum result count from 1 through 50. Shape: ``int``;
                example: ``3`` returns at most the three newest matches.
            snippet_chars: Maximum snippet length from 64 through 4000.
                Shape: ``int``; example: ``240`` keeps each result compact
                before the caller selects one to read in full.

        Returns:
            Tuple of JSON-compatible mappings, newest first. Shape:
            ``tuple[dict[str, Any], ...]``. Each mapping contains
            ``evidence_id``, ``kind``, ``session_id``, ``revision``,
            ``occurred_at``, ``turn_id``, ``task_id``, ``source_event_id``,
            ``snippet``, and ``authority="session_evidence"``; full ``content``
            is omitted. For the query above, a matching request might yield
            ``({"evidence_id": "session:session-novel-17:revision:12",
            "kind": "user_message", "session_id": "session-novel-17",
            "revision": 12, "occurred_at": "2026-10-08T09:30:00Z",
            "turn_id": "turn-50-outline", "task_id": None,
            "source_event_id": "evt-000012", "snippet": "Please outline
            chapter 50 before drafting.", "authority": "session_evidence"},)``.

        Raises:
            ValueError: If query, kind, limit, or snippet bound is invalid.

        Example:
            ``matches = history.search(
                novel_scope,
                "chapter 50 outline",
                kinds=["user_message", "accepted_task"],
                limit=3,
                snippet_chars=240,
            )``
        """
        needle = str(query).strip().casefold()
        if not needle:
            raise ValueError("history search query is required")
        if not 1 <= limit <= 50:
            raise ValueError("limit must be between 1 and 50")
        if not 64 <= snippet_chars <= 4_000:
            raise ValueError("snippet_chars must be between 64 and 4000")
        requested = frozenset(str(item) for item in kinds)
        if requested - frozenset(_KINDS.values()):
            raise ValueError(f"unsupported history kinds: {sorted(requested - frozenset(_KINDS.values()))}")

        matches: list[HistoryEvidence] = []
        for session_id in self.store.session_ids():
            state = self.store.load_state(session_id)
            for evidence in self._visible_evidence(scope, self.store.events(session_id), state):
                if requested and evidence.kind not in requested:
                    continue
                if before is not None and evidence.occurred_at >= before:
                    continue
                if after is not None and evidence.occurred_at <= after:
                    continue
                if needle not in evidence.content.casefold():
                    continue
                matches.append(evidence)
        matches.sort(key=lambda item: (item.occurred_at, item.session_id, item.revision), reverse=True)
        return tuple(_search_json(item, needle, snippet_chars) for item in matches[:limit])

    def read(
        self,
        scope: MemoryScope,
        session_id: str,
        *,
        turn_id: str | None = None,
        revision: int | None = None,
        before: int = 3,
        after: int = 5,
        max_chars: int = 20_000,
    ) -> dict[str, Any]:
        """Read visible evidence for a turn or around one event revision.

        The principal must own the session, and every returned event must match
        the requested project/workspace and any supplied novel/world scope at
        the event's effective time. When selecting by revision, ``before`` and
        ``after`` bound the neighboring semantic evidence items, not raw control
        events. The total content cap can truncate the final item.

        Args:
            scope: Requested access boundary. Shape: ``MemoryScope``; example:
                the writer's scope for novel ``tcjbf`` and world ``W0`` used
                for the chapter-50 outline.
            session_id: Durable session identifier. Shape: ``str``; example:
                ``"session-novel-17"``.
            turn_id: Optional turn selector, or ``None``. Shape:
                ``str | None``; example: ``"turn-50-outline"`` selects visible
                evidence from that outline turn. Supply this or ``revision``;
                when both are supplied, the turn selector takes precedence.
            revision: Optional event revision selector, or ``None``. Shape:
                ``int | None``; example: ``12`` selects the user's chapter-50
                outline request as the center of a bounded window. Supply this
                or ``turn_id``.
            before: Number of preceding visible evidence items from 0 through
                20. Shape: ``int``; example: ``2`` includes up to two earlier
                messages.
            after: Number of following visible evidence items from 0 through
                20. Shape: ``int``; example: ``4`` includes the assistant reply
                and accepted task evidence when present and in scope.
            max_chars: Total returned content cap from 256 through 100000.
                Shape: ``int``; example: ``6000`` bounds a short discussion
                while retaining useful context.

        Returns:
            Dictionary. Shape: ``dict[str, Any]``. It has string
            ``session_id``, nullable ``turn_id`` and
            ``revision``, an ``evidence`` list of serialized evidence records,
            boolean ``truncated``, and ``authority="session_evidence"``. For
            example, a revision-12 read can return ``{"session_id":
            "session-novel-17", "turn_id": None, "revision": 12, "evidence":
            [{"evidence_id": "session:session-novel-17:revision:12", "kind":
            "user_message", "session_id": "session-novel-17", "revision": 12,
            "occurred_at": "2026-10-08T09:30:00Z", "content": "Please outline
            chapter 50 before drafting.", "turn_id": "turn-50-outline",
            "task_id": None, "source_event_id": "evt-000012"}],
            "truncated": False, "authority": "session_evidence"}``.

        Raises:
            ValueError: If neither selector is supplied or bounds are invalid.
            KeyError: If session or requested revision does not exist.
            PermissionError: If session/turn/revision is outside the requested scope.

        Example:
            ``context = history.read(
                novel_scope,
                "session-novel-17",
                revision=12,
                before=2,
                after=4,
                max_chars=6000,
            )``
        """
        if turn_id is None and revision is None:
            raise ValueError("turn_id or revision is required")
        if not 0 <= before <= 20 or not 0 <= after <= 20:
            raise ValueError("before and after must be between 0 and 20")
        if not 256 <= max_chars <= 100_000:
            raise ValueError("max_chars must be between 256 and 100000")
        try:
            state = self.store.load_state(session_id)
        except SessionNotFound:
            raise KeyError(session_id) from None
        events = self.store.events(session_id)
        if not events or str(events[0].payload.get("principal_id", "")) != scope.principal_id:
            raise PermissionError("session is outside the requested memory scope")
        all_visible = [
            item for event in events if (item := self._evidence(event, state)) is not None
        ]
        visible = list(self._visible_evidence(scope, events, state))
        if turn_id is not None:
            selected = [item for item in visible if item.turn_id == turn_id]
            if not selected and any(item.turn_id == turn_id for item in all_visible):
                raise PermissionError("turn is outside the requested memory scope")
        else:
            index = next((i for i, item in enumerate(visible) if item.revision == revision), None)
            if index is None:
                if any(item.revision == revision for item in all_visible):
                    raise PermissionError("revision is outside the requested memory scope")
                raise KeyError(f"revision:{revision}")
            selected = visible[max(0, index - before):index + after + 1]

        output = []
        used = 0
        truncated = False
        for item in selected:
            remaining = max_chars - used
            if remaining <= 0:
                truncated = True
                break
            content = item.content
            if len(content) > remaining:
                content = content[: max(0, remaining - 1)] + "…"
                truncated = True
            payload = asdict(item)
            payload.pop("world_id")
            payload["content"] = content
            output.append(payload)
            used += len(content)
        return {
            "session_id": session_id,
            "turn_id": turn_id,
            "revision": revision,
            "evidence": output,
            "truncated": truncated,
            "authority": "session_evidence",
        }

    def _visible_evidence(self, scope: MemoryScope, events, state):
        """Yield semantic evidence visible under each event's effective scope.

        Session creation establishes the initial scope; later scope-change
        events update it. A task records the scope active at creation, and its
        accepted evidence is checked against that captured scope. This keeps an
        accepted chapter-50 task associated with ``tcjbf``/``W0`` if the
        conversational session later switches to another novel.

        Args:
            scope: Requested access boundary. Shape: ``MemoryScope``; example:
                the writer's scope for project ``novel-project``, workspace
                ``workspace-1``, novel ``tcjbf``, and world ``W0``.
            events: Ordered event sequence. Shape: ``Iterable[SessionEvent]``;
                example: events for ``session-novel-17`` including session
                creation, chapter-50 turn, task acceptance, and later scope
                changes.
            state: Replayed aggregate for the same session. Shape:
                ``SessionState``; example: state whose acceptance map contains
                the accepted decision for ``task-outline-ch50``.

        Yields:
            ``HistoryEvidence`` values in event order. Shape:
            ``Iterator[HistoryEvidence]``; each value represents a
            matching-scope semantic event.
            Unmatched-scope events, control events, and unaccepted candidates
            produce no value.

        Example:
            ``visible = list(history._visible_evidence(novel_scope, events, state))``
            For a chapter-50 outline exchange, ``visible`` contains the user's
            request and committed reply; the accepted task appears only after
            the replayed state records its acceptance.
        """
        current: dict[str, Any] | None = None
        task_scopes: dict[str, dict[str, Any]] = {}
        for event in events:
            if event.event_type == EventType.SESSION_CREATED:
                current = {
                    "principal_id": str(event.payload.get("principal_id", "")),
                    "project_id": str(event.payload.get("project_id", "")),
                    "workspace_id": str(event.payload.get("workspace_id", "")),
                    "novel_id": event.payload.get("novel_id"),
                    "primary_world_id": event.payload.get("primary_world_id"),
                }
            elif event.event_type == EventType.SESSION_SCOPED and current is not None:
                for name in ("project_id", "workspace_id", "novel_id", "primary_world_id"):
                    if name in event.payload:
                        current[name] = event.payload[name]
            if event.event_type == EventType.TASK_CREATED and current is not None and event.task_id:
                task_scopes[event.task_id] = dict(current)
            effective = (
                task_scopes.get(event.task_id, current)
                if event.event_type == EventType.TASK_ACCEPTED else current
            )
            if effective is None or not _event_scope_matches(scope, effective):
                continue
            evidence = self._evidence(event, state)
            if evidence is not None:
                yield replace(evidence, world_id=effective.get("primary_world_id"))

    @staticmethod
    def _evidence(event: SessionEvent, state: SessionState) -> HistoryEvidence | None:
        """Convert a semantic message or accepted task event to evidence.

        Control events such as scope changes do not become searchable evidence.
        User and committed assistant messages use their event payload text.
        Accepted-task evidence serializes the task goal and candidate only after
        the aggregate records an accepted decision; a merely proposed chapter
        outline is therefore not exposed as accepted history.

        Args:
            event: Source session event. Shape: ``SessionEvent``; example:
                revision 12 containing the user's request to outline chapter 50.
            state: Replayed aggregate for that event's session. Shape:
                ``SessionState``; used to match task IDs to acceptance decisions
                and stored candidates.

        Returns:
            ``HistoryEvidence | None``. Returns ``HistoryEvidence`` for a
            nonempty user message, committed assistant
            reply, or accepted task candidate. Returns ``None`` for control
            events, empty content, missing task state, unaccepted tasks, or
            tasks without a candidate. A revision-12 request becomes evidence
            with ID ``"session:session-novel-17:revision:12"`` and kind
            ``"user_message"``.

        Example:
            ``evidence = SessionHistoryReader._evidence(chapter_50_request, state)``
        """
        kind = _KINDS.get(event.event_type)
        if kind is None:
            return None
        if event.event_type in {EventType.USER_MESSAGE_RECEIVED, EventType.MAIN_REPLY_COMMITTED}:
            content = str(event.payload.get("content", ""))
        else:
            task = state.tasks.get(event.task_id or str(event.payload.get("task_id", "")))
            if task is None or task.candidate is None or not any(
                item.task_id == task.task_id and item.decision == AcceptanceDecision.ACCEPTED
                for item in state.acceptances.values()
            ):
                return None
            content = json.dumps(
                {"goal": task.goal, "candidate": task.candidate},
                ensure_ascii=False, sort_keys=True, default=str,
            )
        if not content:
            return None
        return HistoryEvidence(
            evidence_id=f"session:{event.session_id}:revision:{event.revision}",
            kind=kind,
            session_id=event.session_id,
            revision=event.revision,
            occurred_at=event.occurred_at,
            content=content,
            turn_id=event.turn_id,
            task_id=event.task_id,
            source_event_id=event.event_id,
        )


def _event_scope_matches(scope: MemoryScope, current: Mapping[str, Any]) -> bool:
    """Check whether an event's effective scope is inside the requested scope.

    Principal, project, and workspace are always exact-match boundaries.
    Novel and world are additional exact-match boundaries only when the caller
    supplied them. An omitted optional boundary permits evidence across novels
    or worlds within the caller's required project/workspace scope.

    Args:
        scope: Caller access boundary. Shape: ``MemoryScope``; example: the
            ``writer-7`` scope for project ``novel-project``, workspace
            ``workspace-1``, novel ``tcjbf``, and world ``W0``.
        current: Event-time identity and optional novel/world mapping. Shape:
            ``Mapping[str, Any]``; example:
            ``{"principal_id": "writer-7", "project_id": "novel-project",
            "workspace_id": "workspace-1", "novel_id": "tcjbf",
            "primary_world_id": "W0"}``.

        Returns:
            ``bool``. Returns ``True`` when required IDs and every optional ID supplied by the
            caller match the event-time mapping; otherwise ``False``. The
            example writer scope matches the chapter-50 outline event for
            ``tcjbf``/``W0``.

        Example:
            ``visible = _event_scope_matches(novel_scope, chapter_50_scope)``
    """
    if (scope.principal_id, scope.project_id, scope.workspace_id) != (
        current["principal_id"], current["project_id"], current["workspace_id"],
    ):
        return False
    if scope.novel_id is not None and current.get("novel_id") != scope.novel_id:
        return False
    if scope.primary_world_id is not None and current.get("primary_world_id") != scope.primary_world_id:
        return False
    return True


def _search_json(item: HistoryEvidence, needle: str, limit: int) -> dict[str, Any]:
    """Render matching evidence as metadata plus a contextual text snippet.

    The snippet is centered approximately one third of the requested limit
    before the hit; ellipses mark omitted text at either edge. The full content
    is removed from the search result so callers can use ``read`` to retrieve
    it under a scope check and a total character cap.

    Args:
        item: Evidence record whose content matched the search. Shape:
            ``HistoryEvidence``; example: revision 12 of
            ``session-novel-17`` containing the chapter-50 outline request.
        needle: Case-folded substring found in ``item.content``. Shape: ``str``;
            example: ``"chapter 50 outline"``.
        limit: Maximum snippet character count. Shape: ``int``; example:
            ``240`` for a compact search result before a caller reads the full
            turn.

    Returns:
        Dictionary. Shape: ``dict[str, Any]``. It contains evidence metadata, ``snippet``, and
        ``authority="session_evidence"``; full ``content`` is omitted. For the
        revision-12 request, a result includes ``"kind": "user_message"`` and
        ``"snippet": "Please outline chapter 50 before drafting."``.

    Example:
        ``result = _search_json(chapter_50_request, "chapter 50 outline", 240)``
    """
    folded = item.content.casefold()
    position = folded.find(needle)
    start = max(0, position - limit // 3)
    end = min(len(item.content), start + limit)
    snippet = item.content[start:end]
    if start:
        snippet = "…" + snippet
    if end < len(item.content):
        snippet += "…"
    payload = asdict(item)
    payload.pop("world_id")
    payload.pop("content")
    payload["snippet"] = snippet
    payload["authority"] = "session_evidence"
    return payload


__all__ = ["HistoryEvidence", "SessionHistoryReader"]
