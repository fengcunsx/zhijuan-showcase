"""Synchronize append-only tool descriptions and rebuild their compact layout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Protocol, Sequence

from agent.conversation import ConversationRecord
from agent.tools import ToolView
from main_agent.builtin_tools.projection import ProjectionMessage, ToolWorkset


LOADED_WORKSET_STATE_KEY = "loaded_tool_workset"
TOOL_CONTEXT_KINDS = frozenset({"tool_view_advertisement", "loaded_tool_manifest", "tool-view-pointer"})


@dataclass(frozen=True)
class ToolBatchScan:
    """Assistant tool-call batches as seen by one pass over a transcript.

        ``open_call_ids`` are calls without a tool result yet. ``owned_inside_batch``
        is true when a tool-context record sits between an assistant tool-call
        message and the last result of that batch, which violates provider pairing.

    Attributes:
        open_call_ids: IDs of assistant tool calls that do not yet have matching tool results; for example ``frozenset({"call-search-12"})``.
        owned_inside_batch: Whether a host-owned tool-context record interrupts an unfinished call batch.

    Example:
        After a search call receives its tool result and no host record interrupts the pair, scanning returns ``ToolBatchScan(frozenset(), False)``.

    Args:
        open_call_ids: Unmatched provider call IDs; a pending chapter search is ``frozenset({"call-search-12"})``.
        owned_inside_batch: True only when a tool-context record appears before the final result of an assistant tool batch.
    """

    open_call_ids: frozenset[str]
    owned_inside_batch: bool


def scan_tool_batches(records: Sequence[ConversationRecord], owned_kinds: frozenset[str]) -> ToolBatchScan:
    """Scan tool-call pairing without mutating records.

    Args:
        records: Provider-ordered transcript; for a completed chapter search, include an assistant call with ID ``"call-search-12"`` followed by its matching tool result record.
        owned_kinds: Host projection kinds to detect inside open batches; pass ``TOOL_CONTEXT_KINDS``.

    Returns:
        A ``ToolBatchScan`` containing unmatched call IDs and the owned-record interruption flag.

        Still-open call IDs and whether any owned record interrupts a batch.

    Raises:
        ValueError: A tool call or tool result lacks its ID. The runner calls
        this before resuming a suspended tool, so a damaged checkpoint is
        rejected before any approved tool executes.

    Example:
        Scanning an assistant ``search`` call for ``ch.00012`` followed by the matching tool result with ``TOOL_CONTEXT_KINDS`` returns ``ToolBatchScan(frozenset(), False)``.
    """
    pending: set[str] = set()
    owned_inside = False
    for record in records:
        message = record.message
        if pending and record.kind in owned_kinds:
            owned_inside = True
        pending.update(_tool_call_ids(message))
        if message.get("role") == "tool":
            pending.discard(_required_id(message.get("tool_call_id"), "tool messages require tool_call_id"))
    return ToolBatchScan(frozenset(pending), owned_inside)


def _tool_call_ids(message: Mapping[str, Any]) -> list[str]:
    """Extract required IDs from an assistant message's tool-call list.

    Args:
        message: Assistant provider message; for a chapter search, its ``tool_calls`` list contains ``{"id": "call-search-12", "type": "function", "function": {"name": "search", "arguments": "{\"query\": \"ch.00012\"}"}}``.

    Returns:
        Call IDs in provider order; the chapter-search message returns ``["call-search-12"]``.

        Tool-call ID strings in message order; example: ``["call-1"]``.

    Raises:
        ValueError: If any tool call omits a non-empty ID.

    Example:
        ``_tool_call_ids({"tool_calls": [{"id": "call-search-12"}]})`` returns ``["call-search-12"]``.
    """
    return [_required_id(call.get("id"), "assistant tool calls require id")
            for call in message.get("tool_calls") or ()]


def _required_id(value: Any, error: str) -> str:
    """Validate one non-empty string identity field.

    Args:
        value: Candidate identity; for a chapter search this is the provider call ID ``"call-search-12"``.
        error: Message raised for an invalid value, such as ``"assistant tool call requires id"``.

    Returns:
        The same non-empty ID string; ``"call-search-12"`` is returned unchanged.

        The same ID string.

    Raises:
        ValueError: If value is not a non-empty string.

    Example:
        ``_required_id("call-search-12", "assistant tool call requires id")`` returns ``"call-search-12"``.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(error)
    return value


class ToolProjectionPort(Protocol):
    """Model projection operations owned by the builtin platform.

    Example:
        A composition root supplies this port with the current ``tool_view_advertisement`` and loaded manifest records for a MainAgent turn.
    """

    def journal_state(self) -> dict[str, Any]:
        """Export projection history, generation and exact route recency."""
        ...

    def restore_journal_state(self, state: Mapping[str, Any]) -> None:
        """Restore saved projection internals against current authority."""
        ...

    @property
    def messages(self) -> tuple[ProjectionMessage, ...]:
        """Return current appended projection messages in order.

        Returns:
            Ordered projection records, such as the current advertisement followed by loaded capability manifests.

            The rebuilt ordered projection records for the current view and retained Task routes.

        Example:
            When the current view exposes chapter search, ``platform.projection.messages`` includes its advertisement and loaded-route manifest.
        """
        ...
    @property
    def generation(self) -> int:
        """Return current projection generation used to invalidate stale views.

        Returns:
            Count of current projection records already appended into the Agent conversation. It starts at zero and advances after appending or rebuilding.

        Example:
            After refreshing a changed chapter-search definition, ``platform.projection.generation`` identifies the rebuilt projection.
        """
        ...
    def restore_workset(self, capabilities_by_task: Mapping[str, Iterable[str]], *,
                        replace_existing: bool = False) -> tuple[ProjectionMessage, ...]:
        """Restore task-scoped loaded capability IDs from checkpoint state.

        Args:
            capabilities_by_task: Checkpointed task-to-capability assignments, for example ``{"task-research-ch12": ["memory.graph.search"]}``.

        Returns:
            Ordered projection records, such as the current advertisement followed by loaded capability manifests.

            The rebuilt ordered projection records for the current view and retained Task routes.

        Example:
            ``projection.restore_workset({"task-research-ch12": ["memory.graph.search"]})`` restores that task-scoped route if it is still present in the current view.
        """
        ...
    def active_workset(self) -> ToolWorkset:
        """Return active task-to-capability-ID assignments.

        Returns:
            Current task-to-capability assignments, for example ``{"task-research-ch12": ("memory.graph.search",)}``.

            A mapping from each active Task ID to its loaded capability IDs.

        Example:
            After restoring the chapter research Task, ``projection.active_workset()`` returns its currently loaded capability IDs.
        """
        ...
    def compact(self, *, active_task_ids: Iterable[str] = ()) -> tuple[ProjectionMessage, ...]:
        """Rebuild the compact current projection while retaining active task scopes.

        Args:
            active_task_ids: Task IDs whose loaded routes must remain; for example ``("task-research-ch12",)``.

        Returns:
            Ordered projection records, such as the current advertisement followed by loaded capability manifests.

            The rebuilt ordered projection records for the current view and retained Task routes.

        Example:
            ``projection.compact(active_task_ids=("task-research-ch12",))`` rebuilds the view while retaining the research Task route.
        """
        ...


class ToolContextPlatform(Protocol):
    """Authority and projection read/write port supplied by the composition root.

    Example:
        The production adapter implements this port; ``ProgressiveToolContext`` reads its current view and projection before each model iteration.
    """

    @property
    def projection(self) -> ToolProjectionPort:
        """Return the platform-owned progressive projection service.

        Returns:
            The platform-owned projection port used to read messages, restore Task routes, and compact the current context.

            The projection port bound by the host composition.

        Example:
            ``platform.projection.messages`` reads the current tool-context records through the bound projection port.
        """
        ...
    @property
    def current_view(self) -> ToolView:
        """Return the current immutable ToolView.

        Returns:
            The immutable authoritative ToolView for the current model iteration.

            A snapshot containing the exact eligible tool definitions and bindings for this request.

        Example:
            ``platform.current_view`` returns the exact ToolView used to construct the current request schemas.
        """
        ...
    @property
    def model_view_id(self) -> str:
        """Return the short version shown to the model for the current view.

        Returns:
            ``"v1"``, ``"v2"``, and so on for the projection's current
            generation. The full digest stays host-side for runtime identity
            and persistence.

        Example:
            ``platform.model_view_id == "v2"`` after the second view refresh.
        """
        ...
    def refresh(self) -> bool:
        """Refresh authority and report whether the visible projection changed.

        Returns:
            ``True`` when the transcript contains no unmatched assistant tool-call IDs; otherwise ``False``.

        Example:
            Before the chapter agent requests another model response, ``platform.refresh()`` returns ``True`` when the visible tool projection changed.
        """
        ...


class ToolContext(Protocol):
    """MainAgent's only dependency for tool context synchronization.

    Attributes:
        owned_kinds: The exact host-owned kinds: ``frozenset({"tool_view_advertisement", "loaded_tool_manifest", "tool-view-pointer"})``.

    Example:
        ``ProgressiveToolContext`` uses ``TOOL_CONTEXT_KINDS`` to recognize its advertisement and manifest records in a restored transcript.
    """

    owned_kinds: frozenset[str]
    def journal_state(self) -> dict[str, Any]:
        """Export owned projection and synchronization state without mutation."""
        ...

    def restore_journal_state(self, state: Mapping[str, Any]) -> None:
        """Restore projection and synchronization state without rebuilding text."""
        ...

    def has_misplaced_records(self) -> bool:
        """Report whether an owned record interrupts an unfinished Tool batch.

        Returns:
            ``True`` when the transcript contains no unmatched assistant tool-call IDs; otherwise ``False``.

        Example:
            ``tool_context.has_misplaced_records()`` returns ``True`` for a restored transcript with a manifest between an assistant tool call and its result.
        """
        ...
    def sync(self, iteration: int) -> None:
        """Refresh route state and append new context at a safe batch boundary.

        Args:
            iteration: Current Agent loop iteration; synchronization runs before that iteration's model call.

        Returns:
            ``None``. The method updates its internal projection or checkpoint state in place.

        Example:
            ``tool_context.sync(2)`` refreshes the view before the second model request and appends projection records only after prior tool calls have results.
        """
        ...
    def record_workset(self) -> None:
        """Write current workset IDs into Agent-local checkpoint state.

        Returns:
            ``None``. The method updates its internal projection or checkpoint state in place.

        Example:
            After synchronization, ``tool_context.record_workset()`` saves the active capability IDs into Agent checkpoint state.
        """
        ...
    def rebuild(self, records: Sequence[ConversationRecord]) -> list[ConversationRecord]:
        """Return the complete replacement transcript with current owned context.

        Args:
            records: Retained conversation records, including prior chapter prose and any stale owned tool records to replace.

        Returns:
            Replacement transcript preserving ordinary-message order around the newly generated tool-context block.

            Records ordered as memory, current tool context, then ordinary history.

        Example:
            Once a summary succeeds, ``tool_context.rebuild(retained_records)`` rebuilds the projection block without changing ordinary-message order.
        """
        ...


class ToolConversationPort(Protocol):
    """Append/read boundary; the caller owns replacement and summarization.

    Example:
        The composition root binds this port to ``Conversation``; the synchronizer appends pinned tool-context records while the caller owns summary and replacement.
    """

    @property
    def records(self) -> tuple[ConversationRecord, ...]:
        """Return the ordered durable transcript records.

        Returns:
            Ordered conversation records; for example, the chapter question followed by completed assistant and tool messages.

            A stable transcript snapshot in provider order.

        Example:
            ``conversation.records`` reads the chapter request and its completed search result in their original order.
        """
        ...

    def append(
        self, message: Mapping[str, Any], *, pinned: bool = False, kind: str = "message",
    ) -> ConversationRecord:
        """Append one provider message with ownership and pin metadata.

        Args:
            message: Provider-format message, such as ``{"role": "user", "content": "Extract facts from ch.00012."}``.
            pinned: ``bool`` Shape: ``bool``; example: ``pinned=True``.
            kind: Host-side category such as ``"chapter-task"``; tool-context records use their dedicated owned kinds.

        Returns:
            Pinned ``ConversationRecord`` containing the projection message and its host-owned kind.

            Record whose model-visible mapping has role ``"user"`` and the projection content.

        Example:
            ``conversation.append({"role": "user", "content": "Extract facts from ch.00012."}, pinned=True, kind="chapter-task")`` appends the request as retained chapter context.
        """
        ...


class ProgressiveToolContext:
    """Own the synchronized projection cursor, never execution authorization.

        Synchronization runs before model state/hooks. During checkpoint recovery it
        restores route state but defers appending until the pending tool batch closes.
        Rebuild is called only after any fallible summary operation has succeeded.

    Args:
        platform: Host adapter supplying the authoritative ToolView and progressive projection.
        conversation: Append/read port for the durable Agent transcript; this synchronizer does not replace or summarize it.
        state: Mutable Agent state restored in place by AgentRunner, including the Task-scoped loaded-workset checkpoint field.

    Example:
        In a chapter run, the host binds a tool-context platform and the Agent conversation; synchronization stores loaded capability IDs in the Agent state for checkpoint recovery.
    """

    owned_kinds = TOOL_CONTEXT_KINDS

    def __init__(self, platform: ToolContextPlatform, conversation: ToolConversationPort, state: dict[str, Any]):
        """Bind injected authority, transcript and checkpoint-owned Agent state.

        Args:
            platform: Host adapter supplying the authoritative ToolView and progressive projection.
            conversation: Transcript port; this component appends records but leaves replacement and summarization to its caller.
            state: Mutable domain state restored in place by AgentRunner; loaded Task routes are checkpointed here.

        Returns:
            ``None``. The method updates its internal projection or checkpoint state in place.

        Example:
            Bind the host platform, Agent conversation, and the AgentRunner-owned state mapping when composing a MainAgent.
        """
        self._platform = platform
        self._conversation = conversation
        self._state = state
        self._cursor = 0
        self._written_workset: dict[str, list[str]] | None = None

    def journal_state(self) -> dict[str, Any]:
        """Export cursor/workset alongside projection state without mutating either.

        The written-workset value is a snapshot; exporting preserves the live
        object identity used by synchronization's restoration detection.
        """
        return {"projection": self._platform.projection.journal_state(),
                "cursor": self._cursor, "written_workset": self._written_workset,
                "workset_is_current": self._written_workset is self._state.get(LOADED_WORKSET_STATE_KEY)}

    def restore_journal_state(self, state: Mapping[str, Any]) -> None:
        """Restore exact cursor and workset alias after the domain mapping is loaded.

        No sync, compaction or message generation runs here. Legacy checkpoints
        omit this state and continue using the existing workset restoration path.
        """
        self._platform.projection.restore_journal_state(state["projection"])
        self._cursor = int(state["cursor"])
        self._written_workset = (self._state.get(LOADED_WORKSET_STATE_KEY)
            if state.get("workset_is_current") else state.get("written_workset"))

    @property
    def cursor(self) -> int:
        """Number of platform projection records synchronized into Conversation.

        Returns:
            Count of current projection records already appended into the Agent conversation. It starts at zero and advances after appending or rebuilding.

        Example:
            Before the first synchronization, ``tool_context.cursor`` is ``0``; after two projection records are appended, it is ``2``.
        """
        return self._cursor

    def has_misplaced_records(self) -> bool:
        """Return whether a tool-context record interrupts an assistant tool batch.

            Current synchronization only appends at closed batch boundaries, so this
            is true only for transcripts restored from checkpoints written before that
            rule (package A, N4). The caller repairs it with a full rebuild, which
            removes every owned record and re-emits the current block at the head.

        Returns:
            ``True`` when the transcript contains no unmatched assistant tool-call IDs; otherwise ``False``.

        Example:
            ``tool_context.has_misplaced_records()`` returns ``True`` for a restored transcript with a manifest between an assistant tool call and its result.
        """
        return scan_tool_batches(self._conversation.records, self.owned_kinds).owned_inside_batch

    def sync(self, iteration: int) -> None:
        """Refresh authority, restore once, and append only at a closed boundary.

        Args:
            iteration: Runner iteration; ordering rather than the value matters. Shape: ``int``; example: ``iteration=1``.

        Raises:
            ValueError: If recovered workset IDs are unavailable or exceed capacity.
            No model call is made after a failed synchronization.

        Returns:
            ``None``. The method updates its internal projection or checkpoint state in place.

        Example:
            ``tool_context.sync(2)`` refreshes the view before the second model request and appends projection records only after prior tool calls have results.
        """
        del iteration
        self._platform.refresh()
        self._restore_workset()
        if self._tool_batch_closed():
            self._append_pending()
        self.record_workset()

    def record_workset(self) -> None:
        """Publish route IDs for checkpointing and the pointer for model state.

            Updates Agent-local state only; no Session transaction is opened. The
            remembered snapshot object distinguishes our writes from checkpoint
            replacement, preventing refresh-invalidated routes from being reloaded.

        Returns:
            ``None``. The method updates its internal projection or checkpoint state in place.

        Example:
            After synchronization, ``tool_context.record_workset()`` saves the active capability IDs into Agent checkpoint state.
        """
        workset = self._platform.projection.active_workset()
        self._written_workset = {task: list(ids) for task, ids in workset.items()}
        self._state[LOADED_WORKSET_STATE_KEY] = self._written_workset
        self._state["tool_view"] = self._view_pointer(workset)

    def rebuild(self, records: Sequence[ConversationRecord]) -> list[ConversationRecord]:
        """Return memory, current tool block, then retained ordinary records.

            The platform compaction and cursor update are synchronous and happen
            after summarization. No database, model or external effects are involved.

        Args:
            records: Retained transcript after summarization, including any stale owned records that must be replaced.

        Returns:
            Replacement transcript preserving ordinary-message order around the newly generated tool-context block.

            Full replacement layout: project memory, current advertisement and
            active manifests, then ordinary records in their original order.

        Raises:
            ValueError: If checkpoint route restoration fails validation.

        Example:
            Once a summary succeeds, ``tool_context.rebuild(retained_records)`` rebuilds the projection block without changing ordinary-message order.
        """
        self._platform.refresh()
        self._restore_workset()
        messages = self._platform.projection.compact(
            active_task_ids=self._platform.projection.active_workset(),
        )
        layout = self._rebuild_layout(records, messages)
        self._cursor = len(messages)
        self.record_workset()
        return layout

    def _view_pointer(self, workset: ToolWorkset) -> dict[str, Any]:
        """Build the compact state pointer to current view and loaded capabilities.

        Args:
            workset: Active Task-to-capability assignments; for example ``{"task-research-ch12": ("memory.graph.search",)}``.

        Returns:
            State pointer containing the active view ID, projection generation, and the current scope's loaded capability IDs.

            State mapping with view ID, generation, and scoped capability IDs.

        Example:
            For ``{"task-research-ch12": ("memory.graph.search",)}``, the pointer records the current view/generation and that search route.
        """
        scope = self._state.get("active_task_id") or "__turn__"
        return {
            "view_id": self._platform.model_view_id,
            "generation": self._platform.projection.generation,
            "loaded_capabilities": list(workset.get(scope, ())),
        }

    def _rebuild_layout(
        self, records: Sequence[ConversationRecord], messages: Sequence[ProjectionMessage],
    ) -> list[ConversationRecord]:
        """Place project memory first, current tool records next, and ordinary records last.

        Args:
            records: Existing retained transcript, including ordinary chapter messages and possible stale owned records.
            messages: Current advertisement and loaded-route projection messages emitted by the platform.

        Returns:
            Replacement transcript preserving ordinary-message order around the newly generated tool-context block.

            Full replacement transcript preserving ordinary-record order.

        Example:
            Given retained chapter history and the platform's current projection messages, ``_rebuild_layout`` places memory and tool records before ordinary history.
        """
        remaining = [record for record in records if record.kind not in self.owned_kinds]
        memory = [record for record in remaining if record.kind == "project-memory"]
        ordinary = [record for record in remaining if record.kind != "project-memory"]
        return memory + [self._record(message) for message in messages] + ordinary

    def _restore_workset(self) -> None:
        """Restore checkpoint workset only when it is not our current state object.

        Returns:
            ``None``. The method updates its internal projection or checkpoint state in place.

        Example:
            During checkpoint recovery, ``tool_context._restore_workset()`` restores the saved Task capability IDs only when AgentRunner replaced the state mapping.
        """
        workset = self._state.get(LOADED_WORKSET_STATE_KEY)
        # The last snapshot object is ours. A checkpoint replacement gives us a
        # different object, even if the values match. Do not reload our own stale
        # IDs after refresh has invalidated a changed definition or revoked tool.
        if workset is self._written_workset:
            return
        if workset is not None:
            self._platform.projection.restore_workset(workset, replace_existing=True)
            self._cursor = 0

    def _append_pending(self) -> None:
        """Append missing projected messages after pending tool calls have closed.

        Returns:
            ``None``. The method updates its internal projection or checkpoint state in place.

        Example:
            Once a pending ``search`` tool call has its result, ``tool_context._append_pending()`` appends the queued advertisement or manifest records.
        """
        messages = self._platform.projection.messages
        # Recovery carries manifests in Conversation already, while a fresh
        # platform independently reconstructs the same records from durable IDs.
        existing = {(record.kind, record.message.get("content"))
                    for record in self._conversation.records if record.kind in self.owned_kinds}
        for message in messages[self._cursor:]:
            if (message.kind, message.content) not in existing:
                self._conversation.append(message.as_message(), pinned=True, kind=message.kind)
        self._cursor = len(messages)

    def _tool_batch_closed(self) -> bool:
        """Return whether every assistant tool call has a corresponding result.

        Returns:
            ``True`` when the transcript contains no unmatched assistant tool-call IDs; otherwise ``False``.

        Example:
            After the ``call-search-12`` result is recorded, ``tool_context._tool_batch_closed()`` returns ``True``.
        """
        return not scan_tool_batches(self._conversation.records, self.owned_kinds).open_call_ids

    @staticmethod
    def _record(message: ProjectionMessage) -> ConversationRecord:
        """Convert an owned projection message to a pinned conversation record.

        Args:
            message: Host projection record containing the rendered content and its owned record kind.

        Returns:
            Pinned ``ConversationRecord`` containing the projection message and its host-owned kind.

            Record whose model-visible mapping has role ``"user"`` and the projection content.

        Example:
            A platform advertisement becomes a pinned user-role conversation record tagged ``"tool_view_advertisement"``.
        """
        return ConversationRecord(message.as_message(), pinned=True, kind=message.kind)
