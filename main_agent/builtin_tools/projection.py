"""Cache-stable, progressively loaded model projection of an authoritative ToolView."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping

from agent.tools import ToolBinding, ToolDefinition, ToolView


class ToolViewCompatibilityError(ValueError):
    """Refuse journal restoration when the authoritative ToolView changed.

    The journal projection is a cache of model-visible tool advertisements, not
    an authority that can silently be reinterpreted against a different view.
    Callers may catch this typed ``ValueError`` and project a stable
    ``checkpoint_tool_view_changed`` Agent error while preserving the original
    journal state.

    Args:
        saved_view_id: ToolView ID recorded with the journal checkpoint.
        current_view_id: ToolView ID currently bound by the host.
    """

    code = "checkpoint_tool_view_changed"

    def __init__(self, saved_view_id: str | None, current_view_id: str | None) -> None:
        super().__init__("journal projection ToolView changed")
        self.saved_view_id = saved_view_id
        self.current_view_id = current_view_id


ToolWorkset = dict[str, tuple[str, ...]]


def _canonical(value: Any) -> str:
    """Encode input deterministically as compact JSON.

        Args:
            value: JSON-compatible value, such as a nested dictionary/list. Shape: ``Any``; example: ``value={"chapter_id": "ch.00050", "world_id": "W0"}``.

        Returns:
            Compact canonical JSON text with sorted object keys and no
            insignificant whitespace.

            Canonical JSON string.

        Example:
            ``text = _canonical({"b": 2, "a": 1})``
    """
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def definition_digest(definition: ToolDefinition) -> str:
    """Hash the exact provider-visible definition contract.

        Args:
            definition: ``ToolDefinition`` whose complete schema/description fields are hashed. Shape: ``ToolDefinition``; example: ``definition=chapter_search_definition``.

        Returns:
            Lowercase 64-character SHA-256 digest of the complete provider
            schema contract.

            Lowercase 64-character SHA-256 hex digest.

        Example:
            ``digest = definition_digest(binding.definition)``
    """
    payload = {
        "name": definition.name,
        "description": definition.description,
        "input_schema": definition.input_schema,
        "output_schema": definition.output_schema,
        "schema_version": definition.schema_version,
    }
    # Keep the historical digest for definitions without a stricter model
    # contract, while binding a loaded route to both surfaces when one exists.
    if definition.model_input_schema is not None:
        payload["model_input_schema"] = definition.model_input_schema
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ProjectionMessage:
    """One host-generated append record; metadata never becomes model authority.

        Attributes:
            record_id: Host-generated projection record ID, such as ``"projection-17"``.
            kind: Projection record category, such as ``"tool_manifest"``.
            view_id: Immutable ToolView ID, such as ``"tool-view-17"``.
            generation: ``int`` Shape: ``int``; example value shape: ``1``.
            content: User-role projection text, for example a manifest stating that ``notes.search`` is loaded for ``task-outline-50``.
            capability_id: Loaded capability ID such as ``"notes.search"``, or ``None`` for a global record.
            task_id: Owning task ID such as ``"task-outline-50"``, or ``None`` for the global tool manifest.
            definition_digest: Schema digest for a capability record, or ``None`` for global records.
            supersedes: Previous projection record ID replaced by this refresh, or ``None`` on an initial advertisement.

        Example:
            ``item = ProjectionMessage(record_id="projection-17", kind="tool_manifest", view_id="tool-view-17")``

        Args:
            record_id: Host projection record ID, such as
                ``"projection-17"``.
            kind: Projection record category, such as ``"tool_manifest"``.
            view_id: ToolView snapshot ID that produced this record.
            generation: Increasing refresh generation for the same projection.
            content: User-role message content, e.g. a note that
                ``notes.search`` is loaded for ``task-outline-50``.
            capability_id: Loaded capability ID, or ``None`` for records not
                tied to one capability.
            task_id: Owning task ID, or ``None`` for global projection records.
            definition_digest: Digest of the bound Tool definition, or
                ``None`` for record kinds without a Tool definition.
            supersedes: Prior record ID replaced by this refresh, or ``None``
                when this record has no predecessor.
    """

    record_id: str
    kind: str
    view_id: str
    generation: int
    content: str
    capability_id: str | None = None
    task_id: str | None = None
    definition_digest: str | None = None
    supersedes: str | None = None

    def as_message(self) -> dict[str, str]:
        """Expose one host projection record as the user-role message consumed by the model transcript.

                Args:
            None.

        Returns:
                    New ``dict[str, str]`` with exactly ``role="user"`` and ``content=self.content``; record IDs, view IDs, scope, and digest metadata stay host-side.

                Example:
                    For a loaded manifest whose content is ``"<loaded_tool_manifest>
        {"capability_id":"notes.search"}
        </loaded_tool_manifest>"``, the result keeps that string under ``content`` with role ``user``; projection metadata remains host-side.
                """
        return {"role": "user", "content": self.content}


@dataclass(frozen=True)
class LoadedCapability:
    """Exact loaded route with deterministic projection-local LRU recency.

            ``last_used`` is an internal increasing sequence, never a wall-clock time.
            Refresh/compact preserve it; successful search and route authorization touch it.

        Attributes:
            capability_id: Loaded capability ID, such as ``"notes.search"``.
            definition_digest: SHA-256 schema digest for the loaded ``notes.search`` binding.
            task_id: Owning task ID, such as ``"task-outline-50"``.
            view_id: Immutable ToolView ID, such as ``"tool-view-17"``.
            generation: ``int`` Shape: ``int``; example value shape: ``1``.
            last_used: ``int`` Shape: ``int``; example value shape: ``1``.

        Example:
            ``item = LoadedCapability(capability_id="notes.search", definition_digest=definition_digest(notes_search_definition), task_id="task-outline-50")``

        Args:
            capability_id: Exact capability ID loaded into the current view,
                for example ``"notes.search"``.
            definition_digest: Digest tying the loaded route to its precise
                provider-visible Tool schema.
            task_id: ``str``; for example: ``task_id="task-outline-50"``.
            view_id: ``str``; for example: ``view_id="tool-view-17"``.
            generation: ``int``; for example: ``generation=1``.
            last_used: ``int``; for example: ``last_used=1``.
    """

    capability_id: str
    definition_digest: str
    task_id: str
    view_id: str
    generation: int
    last_used: int = 0


class ProgressiveToolProjection:
    """Separate ToolView membership from a task-scoped detailed-schema workset.

            ``refresh`` appends a full brief advertisement only when the authoritative
            ToolView identity changes. ``search`` appends exact route manifests without
            changing that identity. ``compact`` is the intentional cache-breaking point
            that removes superseded advertisements and idle manifests.

        Args:
            native_capabilities: ``Iterable[str]``; Shape: ``Iterable[str]``; example: ``native_capabilities=("fs.read", "task.get")``.
            briefs: ``Mapping[str, str] | None``; Shape: ``Mapping[str, str] | None``; example: ``briefs=None``.
            max_loaded_per_task: ``int``; Shape: ``int``; example: ``max_loaded_per_task=1``.
            max_search_results: ``int``; Shape: ``int``; example: ``max_search_results=1``.

        Example:
            ``projection = ProgressiveToolProjection(native_capabilities=("fs.read", "task.get"), briefs={"novel.notes.read": "Read saved notes for chapter 50."}, max_loaded_per_task=1, max_search_results=1)``
    """

    TURN_SCOPE = "__turn__"

    def __init__(
        self,
        *,
        native_capabilities: Iterable[str],
        briefs: Mapping[str, str] | None = None,
        max_loaded_per_task: int = 16,
        max_search_results: int = 3,
    ) -> None:
        """Configure native membership, brief catalog, and per-scope loading limits.

            Args:
                native_capabilities: Iterable of capability ID strings, e.g. ``{"fs.read", "task.get"}``. Shape: ``Iterable[str]``; example: ``native_capabilities=("fs.read", "task.get")``.
                briefs: Optional mapping of capability IDs to short display text. Shape: ``Mapping[str, str] | None``; example: ``briefs=None``.
                max_loaded_per_task: Positive maximum number of loaded routes per scope. Shape: ``int``; example: ``max_loaded_per_task=1``.
                max_search_results: Positive maximum number of search matches. Shape: ``int``; example: ``max_search_results=1``.

            Returns:
                Returns ``None`` after storing the native/deferred capability configuration and initializing empty route/history state.

                ``None``; initializes an empty view, history, and loaded worksets.

            Example:
                ``projection = ProgressiveToolProjection(native_capabilities={"fs.read"})``
        """
        if min(max_loaded_per_task, max_search_results) <= 0:
            raise ValueError("progressive Tool limits must be positive")
        self.native_capabilities = frozenset(native_capabilities)
        self.briefs = dict(briefs or {})
        self.max_loaded_per_task = max_loaded_per_task
        self.max_search_results = max_search_results
        self._view: ToolView | None = None
        self._generation = 0
        self._messages: list[ProjectionMessage] = []
        self._loaded: dict[tuple[str, str], LoadedCapability] = {}
        self._released_scopes: set[str] = set()
        self._use_sequence = 0

    def journal_state(self) -> dict[str, Any]:
        """Snapshot LRU and full projection history without serializing Tool handlers.

        The digest ``view_id`` identifies the immutable authority; the explicit
        ``model_view_id`` records the exact short wire version that model calls
        and their reconciliation receipts were bound to. New checkpoints always
        carry it; older snapshots that lack the marker are legacy format. Loaded
        route fields keep last_used and insertion order rather than renumbering
        them on export.
        """
        from dataclasses import asdict

        return {"view_id": self._view.id if self._view is not None else None,
                **({"model_view_id": f"v{self._generation}"}
                   if self._view is not None else {}),
                "generation": self._generation, "use_sequence": self._use_sequence,
                "loaded": [asdict(value) for value in self._loaded.values()],
                "released_scopes": sorted(self._released_scopes),
                "messages": [asdict(value) for value in self._messages]}

    def restore_journal_state(self, state: Mapping[str, Any]) -> None:
        """Restore saved values verbatim without regenerating projection text.

        Raises:
            ValueError: Current authority differs from the saved ToolView. No
                fields are changed on this refusal; normal resume checks remain.
        """
        current_view_id = self._view.id if self._view else None
        if state["view_id"] != current_view_id:
            raise ToolViewCompatibilityError(state["view_id"], current_view_id)
        messages = [ProjectionMessage(**dict(item)) for item in state["messages"]]
        loaded = [LoadedCapability(**dict(item)) for item in state["loaded"]]
        self._generation = int(state["generation"])
        self._use_sequence = int(state["use_sequence"])
        self._loaded = {(item.task_id, item.capability_id): item for item in loaded}
        self._released_scopes = set(state["released_scopes"])
        self._messages = messages

    @property
    def view(self) -> ToolView:
        """Return the current authoritative ToolView.

            Args:

            Returns:
                Returns the immutable view passed by the latest successful ``refresh``; before any refresh, raises ``RuntimeError``.

                ``ToolView`` currently projected.

            Example:
                ``view = projection.view``
        """
        if self._view is None:
            raise RuntimeError("Tool projection has not been refreshed")
        return self._view

    @property
    def generation(self) -> int:
        """Return the projection generation counter.

            Args:

            Returns:
                Returns ``0`` initially and increments only when ``refresh`` changes the authoritative ToolView.

                Nonnegative integer incremented when the authoritative view changes.

            Example:
                ``generation = projection.generation``
        """
        return self._generation

    @property
    def model_view_id(self) -> str:
        """Return the short model-facing version of the current view.

        The value advances with every authoritative view change, including a
        return to a previously seen digest (``A -> B -> A`` becomes ``v1``,
        ``v2``, ``v3``). A digest is never exposed as a model-facing version, so
        an earlier projection message cannot authorize a later bound view.

        Returns:
            Current short version such as ``"v1"``.

        Raises:
            RuntimeError: No view has been refreshed yet.

        Example:
            ``platform.projection.model_view_id`` is ``"v3"`` after the view
            changed from A to B and back to A.
        """
        if self._view is None:
            raise RuntimeError("Tool projection has not been refreshed")
        return f"v{self._generation}"

    @property
    def messages(self) -> tuple[ProjectionMessage, ...]:
        """Return the append-only projection records currently retained.

            Args:

            Returns:
                Returns an immutable snapshot of advertisement and manifest records appended to the projection history.

                Tuple of ``ProjectionMessage`` records.

            Example:
                ``records = projection.messages``
        """
        return tuple(self._messages)

    @property
    def loaded(self) -> tuple[LoadedCapability, ...]:
        """Return currently loaded capability routes in deterministic order.

            Args:

            Returns:
                Returns the loaded routes sorted by Task scope and capability ID.

                Tuple of ``LoadedCapability`` values sorted by task and capability ID.

            Example:
                ``routes = projection.loaded``
        """
        return tuple(sorted(self._loaded.values(), key=lambda item: (item.task_id, item.capability_id)))

    def refresh(self, view: ToolView) -> bool:
        """Append a new full advertisement iff capability/schema identity changed.

            Args:
                view: ``ToolView`` Shape: ``ToolView``; example: ``view=platform.runtime.build_view()``.

            Returns:
                Returns ``True`` when a new full advertisement is appended because capability/schema identity changed; otherwise returns ``False``.

                The current view and valid loaded routes are updated before returning the change flag.

            Example:
                ``changed = projection.refresh(view=platform.runtime.build_view())``
        """

        if self._view is not None and self._view.id == view.id:
            self._view = view
            return False
        previous = self._view
        previous_id = (
            f"v{self._generation}" if previous is not None else None
        )
        self._view = view
        self._generation += 1
        bindings = self._bindings_by_capability(view)
        valid_loaded: dict[tuple[str, str], LoadedCapability] = {}
        for key, loaded in self._loaded.items():
            binding = bindings.get(loaded.capability_id)
            if binding is None:
                continue
            digest = definition_digest(binding.definition)
            if digest == loaded.definition_digest and loaded.task_id not in self._released_scopes:
                valid_loaded[key] = replace(
                    loaded,
                    view_id=view.id,
                    generation=self._generation,
                )
        self._loaded = valid_loaded
        advertisement = self._advertisement(previous_id=previous_id)
        self._messages.append(advertisement)
        # A route is view-bound. Preserve still-active detail by re-projecting it
        # after the new advertisement without requiring another model search.
        for loaded in self.loaded:
            self._messages.append(self._manifest_message(loaded))
        return True

    def search(
        self,
        query: str,
        *,
        task_id: str | None = None,
        limit: int = 1,
    ) -> dict[str, Any]:
        """Select deferred contracts, evict scope-local LRU entries, and load matches.

            Args:
                query: Nonempty search text matched only against the current view. Shape: ``str``; example: ``query="brass key chapter text"``.
                task_id: Task workset scope; None selects the current turn. Shape: ``str | None``; example: ``task_id=None``.
                limit: Requested results, bounded by max_search_results. Shape: ``int``; example: ``limit=2``.

            Returns:
                Returns a status mapping (``not_found``, ``failed``, ``loaded``, or ``already_loaded``) with the view ID/generation and matching manifest details; capacity rejection leaves history, recency, and worksets unchanged.

                Search metadata, manifest identities and evicted capability IDs.
                Selection above capacity returns loaded_capacity_exceeded without
                changing projection history, recency or worksets.

            Raises:
                ValueError: If query is empty or not text.

            Example:
                ``result = projection.search(query="brass key chapter text", task_id="task-outline-50", limit=2)``
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("tool search query must not be empty")
        scope = task_id or self.TURN_SCOPE
        selected = self._select_matches(query, limit)
        if not selected:
            return {
                "status": "not_found",
                "view_id": self.model_view_id,
                "generation": self.generation,
                "matches": [],
            }
        if len(selected) > self.max_loaded_per_task:
            return {
                "status": "failed", "error_code": "loaded_capacity_exceeded",
                "view_id": self.model_view_id, "generation": self.generation,
                "matches": [], "evicted_capability_ids": [],
            }
        self._released_scopes.discard(scope)
        evicted = self._evict_for_selection(scope, selected)
        # matches 是search返回的匹配的tool detail，appended是本次新加入的tool detail
        matches, appended = self._load_selection(scope, selected)
        return {
            "status": "loaded" if appended else "already_loaded",
            "view_id": self.model_view_id,
            "generation": self.generation,
            "matches": matches,
            "appended_record_ids": appended,
            "evicted_capability_ids": evicted,
        }

    def _select_matches(self, query: str, limit: int) -> list[ToolBinding]:
        """Rank deferred bindings that match the query.

            Args:
                query: Nonempty search text string. Shape: ``str``; example: ``query="brass key chapter text"``.
                limit: Requested positive result limit. Shape: ``int``; example: ``limit=2``.

            Returns:
                Returns matching deferred ``ToolBinding`` objects ranked by score then capability ID, limited by the configured maximum.

                List of ``ToolBinding`` values, bounded by configured search limit.

            Example:
                ``matches = projection._select_matches("write file", 2)``
        """
        bound = min(max(1, limit), self.max_search_results)
        bindings = self._deferred_bindings()
        ranked = sorted(
            (
                (self._score(query, binding), binding.capability_id, binding)
                for binding in bindings.values()
            ),
            key=lambda item: (-item[0], item[1]),
        )
        return [item[2] for item in ranked if item[0] > 0][:bound]

    def _load_selection(self, scope: str, selected: list[ToolBinding]) -> tuple[list[dict[str, Any]], list[str]]:
        """Mark the selected capabilities loaded for a scope and append manifests only for newly loaded or changed routes.

        Args:
            scope: Task ID or reserved turn-scope key that owns these loaded routes, e.g. ``"task-outline-50"``.
            selected: ToolBindings selected by ``search``; a chapter research task may select the deferred ``notes.search`` binding.

        Returns:
            Pair ``(matches, appended_record_ids)``. ``matches`` contains one manifest payload per selected binding, including view/generation/task/capability IDs, definition digest, purpose, argument schema, invocation route, authorization note, and ``already_loaded``. The ID list contains only records newly appended to projection history; an already-current ``notes.search`` route appears with ``already_loaded=True`` and adds no ID.

        Example:
            ``matches, appended_ids = projection._load_selection("task-outline-50", [notes_search_binding])`` updates that Task's workset; on its first load ``matches[0]["already_loaded"]`` is false and ``appended_ids`` contains the generated manifest record ID.
        """
        matches = []
        appended = []
        for binding in selected:
            digest = definition_digest(binding.definition)
            key = (scope, binding.capability_id)
            already_loaded = (
                key in self._loaded
                and self._loaded[key].definition_digest == digest
                and self._loaded[key].view_id == self.view.id
            )
            loaded = LoadedCapability(
                capability_id=binding.capability_id,
                definition_digest=digest,
                task_id=scope,
                view_id=self.view.id,
                generation=self.generation,
                last_used=self._next_use(),
            )
            self._loaded[key] = loaded
            if not already_loaded:
                message = self._manifest_message(loaded)
                self._messages.append(message)
                appended.append(message.record_id)
            matches.append(self._manifest_payload(binding, loaded, already_loaded=already_loaded))
        return matches, appended

    def _next_use(self) -> int:
        """Allocate the next deterministic LRU use sequence number.

            Args:

            Returns:
                Returns the next positive LRU sequence number; each loaded or reused route touch increments it once.

                Positive integer increasing by one per route touch.

            Example:
                ``sequence = projection._next_use()``
        """
        self._use_sequence += 1
        return self._use_sequence

    def _evict_for_selection(self, scope: str, selected: list[ToolBinding]) -> list[str]:
        """Evict least-recently-used routes from one scope when its selected set exceeds capacity.

        Args:
            scope: Task or turn scope whose loaded routes are being resized, e.g. ``"task-outline-50"``.
            selected: Bindings that must remain loaded for the imminent request; selected IDs are never chosen as eviction candidates.

        Returns:
            Capability IDs removed from that scope in LRU order, with capability ID as the deterministic tie-breaker. Returns ``[]`` when the current routes plus selection fit the per-task limit.

        Example:
            If ``notes.search`` is the least recently used existing route and selecting ``fs.read`` exceeds the scope limit by one, ``projection._evict_for_selection("task-outline-50", [fs_read_binding])`` returns ``["notes.search"]`` and removes only that Task's route.
        """
        selected_ids = {binding.capability_id for binding in selected}
        existing = [item for item in self._loaded.values() if item.task_id == scope]
        missing = sum((scope, capability) not in self._loaded for capability in selected_ids)
        count = max(0, len(existing) + missing - self.max_loaded_per_task)
        candidates = sorted(
            (item for item in existing if item.capability_id not in selected_ids),
            key=lambda item: (item.last_used, item.capability_id),
        )
        evicted = [item.capability_id for item in candidates[:count]]
        for capability_id in evicted:
            del self._loaded[(scope, capability_id)]
        return evicted

    def restore_workset(
        self,
        capabilities_by_task: Mapping[str, Iterable[str]],
        *,
        replace_existing: bool = False,
    ) -> tuple[ProjectionMessage, ...]:
        """Rehydrate route manifests without touching recency of existing routes.

            Args:
                capabilities_by_task: Durable capability IDs per task/turn scope. Shape: ``Mapping[str, Iterable[str]]``; example: ``capabilities_by_task={"task-outline-50": ("notes.search",)}``.
                replace_existing: Replace provisional Task defaults with an authoritative checkpoint workset.

            Returns:
                Returns only manifest records newly appended while restoring all requested Task scopes; all worksets are validated before any route or history mutation.

                Only the newly appended manifest records, in deterministic order.

            Raises:
                ValueError: If any capability is unavailable or the merged workset
                exceeds capacity. All scopes are checked before any mutation.

            Example:
                ``records = projection.restore_workset({"task-outline-50": ("notes.search",)})``
        """

        worksets = self._validate_restore_worksets(capabilities_by_task, replace_existing=replace_existing)
        if replace_existing:
            self._loaded.clear()
            self._messages = [self._advertisement(previous_id=None)]
        before = len(self._messages)
        available = self._deferred_bindings()
        for task_id, capability_ids in worksets.items():
            self._restore_scope(task_id, capability_ids, available)
        return tuple(self._messages[before:])

    def _validate_restore_worksets(
        self, capabilities_by_task: Mapping[str, Iterable[str]],
        *, replace_existing: bool = False,
    ) -> dict[str, tuple[str, ...]]:
        """Validate and normalize every persisted task workset before restoration mutates projection state.

        Args:
            capabilities_by_task: Mapping from Task/turn scope IDs to capability-ID iterables; e.g. ``{"task-outline-50": ["notes.search", "notes.search"]}`` from a checkpoint.

        Returns:
            New dict ordered by sorted scope ID, with each capability sequence converted to a tuple and duplicate IDs removed in first-seen order. The example becomes ``{"task-outline-50": ("notes.search",)}``.

        Raises:
            ValueError: Any capability is not currently available as a deferred route, or the merged current/requested routes exceed ``max_loaded_per_task``. The public restore method validates all scopes before changing loaded state or projection history.

        Example:
            ``projection._validate_restore_worksets({"task-outline-50": ["notes.search", "notes.search"]})`` returns one ``notes.search`` entry; an unavailable ID raises before ``restore_workset`` performs any scope mutation.
        """
        available = self._deferred_bindings()
        worksets = {task: tuple(dict.fromkeys(capabilities_by_task[task]))
                    for task in sorted(capabilities_by_task)}
        for task, capabilities in worksets.items():
            existing = set() if replace_existing else {
                item.capability_id for item in self._loaded.values() if item.task_id == task
            }
            if len(existing | set(capabilities)) > self.max_loaded_per_task:
                raise ValueError("task-scoped loaded capability limit exceeded")
            for capability in capabilities:
                if capability not in available:
                    raise ValueError(f"unavailable capability during workset restore: {capability}")
        return worksets

    def _restore_scope(
        self, task_id: str, capability_ids: tuple[str, ...], available: dict[str, ToolBinding],
    ) -> None:
        """Restore validated manifests for one Task/turn scope without refreshing already-current routes.

        Args:
            task_id: Restored scope identifier, such as ``"task-outline-50"``.
            capability_ids: Deduplicated IDs accepted by ``_validate_restore_worksets``, e.g. ``("notes.search",)``.
            available: Current deferred binding map keyed by capability ID; ``restore_workset`` supplies this map after validating all requested scopes.

        Returns:
            ``None``; removes the scope from the released set and appends a manifest for each missing or changed route. Existing routes with the same view and definition digest are retained without a recency touch.

        Raises:
            KeyError: A capability ID is missing from ``available``; the public restore path prevents this by validating before it calls this helper.

        Example:
            After validation, ``projection._restore_scope("task-outline-50", ("notes.search",), available)`` re-adds a released scope and appends its manifest if no matching current-view manifest exists.
        """
        self._released_scopes.discard(task_id)
        for capability_id in capability_ids:
            binding = available[capability_id]
            digest = definition_digest(binding.definition)
            key = (task_id, capability_id)
            existing = self._loaded.get(key)
            if existing is not None and (
                existing.definition_digest == digest and existing.view_id == self.view.id
            ):
                continue
            loaded = LoadedCapability(
                capability_id=capability_id, definition_digest=digest,
                task_id=task_id, view_id=self.view.id, generation=self.generation,
                last_used=self._next_use(),
            )
            self._loaded[key] = loaded
            self._messages.append(self._manifest_message(loaded))

    def authorize_route(self, *, view_id: str, capability_id: str, task_id: str | None = None) -> ToolBinding:
        """Resolve a fixed gateway route only when its exact task/view manifest is loaded.

            Args:
                view_id: ``str`` Shape: ``str``; example: ``view_id=search_result["view_id"]``.
                capability_id: ``str`` Shape: ``str``; example: ``capability_id="notes.search"``.
                task_id: ``str | None`` Shape: ``str | None``; example: ``task_id=None``.

            Returns:
                Returns the loaded ``ToolBinding`` only when the supplied view ID, capability, scope, definition digest, and authority still match.

                A stale view, unloaded route, released scope, or changed binding is rejected with its corresponding routing error.

            Example:
                ``binding = projection.authorize_route(view_id=search_result["view_id"], capability_id="notes.search", task_id="task-outline-50")``
        """

        scope = task_id or self.TURN_SCOPE
        if view_id != self.model_view_id:
            raise ValueError("stale_tool_view")
        if scope in self._released_scopes:
            raise ValueError("capability_scope_released")
        loaded = self._loaded.get((scope, capability_id))
        if loaded is None or loaded.generation != self.generation:
            raise ValueError("capability_not_loaded")
        binding = self._bindings_by_capability(self.view).get(capability_id)
        if binding is None or definition_digest(binding.definition) != loaded.definition_digest:
            raise ValueError("loaded_definition_stale")
        self._loaded[(scope, capability_id)] = replace(loaded, last_used=self._next_use())
        return binding

    def release_scope(self, task_id: str | None = None) -> None:
        """Mark a completed task/turn idle; physical records remain until compact.

            Args:
                task_id: ``str | None`` Shape: ``str | None``; example: ``task_id=None``.

            Returns:
                Returns ``None`` after marking the Task/turn scope idle; route history remains until ``compact``.

                Route manifests remain in append history until ``compact`` replaces it.

            Example:
                ``projection.release_scope("task-outline-50")``
        """

        self._released_scopes.add(task_id or self.TURN_SCOPE)

    def compact(self, *, active_task_ids: Iterable[str] = ()) -> tuple[ProjectionMessage, ...]:
        """Replace append history with one current advertisement plus active manifests.

            Args:
                active_task_ids: ``Iterable[str]`` Shape: ``Iterable[str]``; example: ``active_task_ids=("task-outline-50",)``.

            Returns:
                Returns the replacement history: one current ToolView advertisement followed by manifests for routes in active, unreleased scopes.

                The returned tuple matches the projection's new ``messages`` snapshot.

            Example:
                ``records = projection.compact(active_task_ids=("task-outline-50",))``
        """

        active = set(active_task_ids)
        active.add(self.TURN_SCOPE)
        active -= self._released_scopes
        self._loaded = {
            key: value for key, value in self._loaded.items() if value.task_id in active
        }
        records = [self._advertisement(previous_id=None)]
        records.extend(self._manifest_message(item) for item in self.loaded)
        self._messages = records
        return tuple(records)

    def active_workset(self) -> ToolWorkset:
        """Return loaded capability IDs per unreleased scope, in ``restore_workset`` form.

                    Args:
            None.

        Returns:
                        Returns a mapping from each unreleased Task/turn scope to its currently loaded capability IDs, suitable for checkpoint restoration.

                        The mapping preserves the exact current workset without changing route recency.

                    Example:
                        ``workset = projection.active_workset()``
                """

        workset: dict[str, list[str]] = {}
        for item in self.loaded:
            if item.task_id not in self._released_scopes:
                workset.setdefault(item.task_id, []).append(item.capability_id)
        return {task_id: tuple(capabilities) for task_id, capabilities in workset.items()}

    def state_pointer(self, *, task_id: str | None = None) -> dict[str, Any]:
        """Build the durable state pointer for one scope's current ToolView and loaded capabilities.

        Args:
            task_id: Scope to summarize; ``None`` selects the reserved turn scope.

        Returns:
            Mapping with ``tool_view_id`` (current view ID), ``tool_view_generation`` (integer generation), and ``loaded_capabilities`` (list of IDs loaded for this unreleased scope). A released scope has an empty capability list.

        Example:
            ``pointer = projection.state_pointer(task_id="task-outline-50")`` can persist the current view identity alongside the Task's checkpoint so restoration knows the visible capability set.
        """
        scope = task_id or self.TURN_SCOPE
        return {
            "tool_view_id": self.model_view_id,
            "tool_view_generation": self.generation,
            "loaded_capabilities": [
                item.capability_id for item in self.loaded if item.task_id == scope
                and scope not in self._released_scopes
            ],
        }

    def native_definitions(self) -> tuple[ToolDefinition, ...]:
        """Return definitions for native capabilities present in the current view.

            Args:

            Returns:
                Returns the native-visible Tool definitions in the current authoritative view, preserving provider order.

                Tuple of ``ToolDefinition`` values ordered by capability ID.

            Example:
                ``definitions = projection.native_definitions()``
        """
        bindings = self._bindings_by_capability(self.view)
        return tuple(
            bindings[capability_id].definition
            for capability_id in sorted(self.native_capabilities)
            if capability_id in bindings
        )

    def _advertisement(self, *, previous_id: str | None) -> ProjectionMessage:
        """Create the host-authored summary of current deferred capabilities.

            Args:
                previous_id: Value with the shape described by its annotation and projection contract. Shape: ``str | None``; example: ``previous_id=None``.

            Returns:
                Returns the projection record containing the current ToolView advertisement and optional prior view identity.

                ``ProjectionMessage`` with a view advertisement and optional superseded view ID.

            Example:
                ``record = projection._advertisement(previous_id=old_id)``
        """
        deferred = self._deferred_bindings()
        payload = {
            "view_id": self.model_view_id,
            "generation": self.generation,
            "supersedes": previous_id,
            "authority": "This is capability discovery only; execution authorization remains with the host.",
            "deferred_capabilities": [
                {
                    "capability_id": capability_id,
                    "brief": self.briefs.get(capability_id) or self._brief(binding.definition.description),
                }
                for capability_id, binding in sorted(deferred.items())
            ],
            "usage": "Call tool.search to load an exact argument contract before tool.invoke.",
        }
        content = (
            '<tool_view_advertisement host_generated="true">\n'
            f"{_canonical(payload)}\n"
            "</tool_view_advertisement>"
        )
        record_id = f"tool-view:{self.generation}:{self.view.id[:16]}"
        return ProjectionMessage(
            record_id=record_id,
            kind="tool_view_advertisement",
            view_id=self.view.id,
            generation=self.generation,
            content=content,
            supersedes=previous_id,
        )

    def _manifest_message(self, loaded: LoadedCapability) -> ProjectionMessage:
        """Create the host-authored exact route manifest for a loaded capability.

            Args:
                loaded: Loaded capability record for its current view/scope. Shape: ``LoadedCapability``; example: ``loaded=projection.loaded[0]``.

            Returns:
                Returns one appended ``ProjectionMessage`` carrying the loaded capability manifest for the current view.

                ``ProjectionMessage`` bound to loaded view, capability, task, and definition digest.

            Example:
                ``record = projection._manifest_message(loaded)``
        """
        binding = self._bindings_by_capability(self.view)[loaded.capability_id]
        payload = self._manifest_payload(binding, loaded, already_loaded=False)
        content = (
            '<loaded_tool_manifest host_generated="true">\n'
            f"{_canonical(payload)}\n"
            "</loaded_tool_manifest>"
        )
        record_id = (
            f"tool-manifest:{loaded.task_id}:{loaded.capability_id}:"
            f"{loaded.generation}:{loaded.definition_digest[:16]}"
        )
        return ProjectionMessage(
            record_id=record_id,
            kind="loaded_tool_manifest",
            view_id=loaded.view_id,
            generation=loaded.generation,
            content=content,
            capability_id=loaded.capability_id,
            task_id=loaded.task_id,
            definition_digest=loaded.definition_digest,
        )

    @staticmethod
    def _manifest_payload(binding: ToolBinding, loaded: LoadedCapability, *, already_loaded: bool) -> dict:
        """Build the JSON-compatible host contract for one loaded route.

        Args:
            binding: Current ToolBinding whose description and input schema define the operation, such as ``notes.search``.
            loaded: LoadedCapability containing the exact current view, Task, generation, and definition digest.
            already_loaded: Whether this same route definition was already in the scope before the search result; false marks a newly appended manifest.

        Returns:
            Mapping with ``view_id``, ``generation``, ``task_id``, ``capability_id``, ``definition_digest``, ``purpose``, ``argument_contract``, ``delivery``, ``delivery_options``, ``invoke_via``, ``already_loaded``, and ``authorization``. ``invoke_via`` names the fixed ``tool.invoke`` gateway and binds the view/capability; the host rechecks authorization at invocation.

        Example:
            ``payload = projection._manifest_payload(notes_search_binding, loaded_search, already_loaded=False)`` includes the exact ``notes.search`` input schema and ``tool.invoke`` route for that loaded Task.
        """
        delivery_options = ["wait"]
        if (
            binding.policy.supports_background
            and "durable" in binding.policy.possible_execution_modes
        ):
            delivery_options.append("background")
        model_view_id = f"v{loaded.generation}"
        return {
            "view_id": model_view_id,
            "generation": loaded.generation,
            "task_id": loaded.task_id,
            "capability_id": binding.capability_id,
            "definition_digest": loaded.definition_digest,
            "purpose": binding.definition.description,
            "argument_contract": binding.definition.provider_input_schema,
            "delivery": {
                "default": "wait",
                "options": delivery_options,
            },
            "delivery_options": delivery_options,
            "invoke_via": {
                "tool": "tool.invoke",
                "arguments": {
                    "extension_view_id": model_view_id,
                    "capability_id": binding.capability_id,
                    "delivery": "<wait|background>"
                    if "background" in delivery_options else "wait",
                    "arguments": "<object matching argument_contract>",
                },
            },
            "already_loaded": already_loaded,
            "authorization": "The host revalidates ToolView, policy, scope, and grants on every invocation.",
        }

    def _deferred_bindings(self) -> dict[str, ToolBinding]:
        """Return current-view bindings that the model discovers through progressive search rather than native advertisement.

                Args:
            None.

        Returns:
                    New ``dict[str, ToolBinding]`` keyed by capability ID, containing every current binding whose capability ID is absent from ``native_capabilities``; native definitions are excluded.

                Example:
                    If ``notes.search`` is deferred and ``fs.read`` is native, ``projection._deferred_bindings()`` contains the ``notes.search`` binding and omits ``fs.read``.
                """
        return {
            capability_id: binding
            for capability_id, binding in self._bindings_by_capability(self.view).items()
            if capability_id not in self.native_capabilities
        }

    @staticmethod
    def _bindings_by_capability(view: ToolView) -> dict[str, ToolBinding]:
        """Index the current ToolView bindings by their stable capability IDs.

        Args:
            view: Authoritative immutable ``ToolView`` whose canonical name map is being indexed.

        Returns:
            New ``dict[str, ToolBinding]`` mapping each binding's ``capability_id`` to that binding; keys are independent of provider-facing aliases.

        Example:
            A view exposing ``notes.search`` and ``fs.read`` produces ``{"notes.search": notes_search_binding, "fs.read": fs_read_binding}``.
        """
        return {binding.capability_id: binding for binding in view.bindings_by_name.values()}

    def _score(self, query: str, binding: ToolBinding) -> int:
        """Score a query against capability ID, tool name, and brief text.

            Args:
                query: Nonempty search text string. Shape: ``str``; example: ``query="brass key chapter text"``.
                binding: Capability binding with definition and policy. Shape: ``ToolBinding``; example: ``binding=deferred_binding``.

            Returns:
                Returns a deterministic relevance score from query tokens matched against capability ID, tool name, description, and configured brief.

                Integer relevance score; exact ID/name matches receive the highest score.

            Example:
                ``score = projection._score("fs.read", binding)``
        """
        needle = query.casefold().strip()
        capability = binding.capability_id.casefold()
        name = binding.definition.name.casefold()
        brief = (self.briefs.get(binding.capability_id) or binding.definition.description).casefold()
        if needle in {capability, name}:
            return 10_000
        score = 0
        if needle in capability or needle in name or needle in brief:
            score += 1_000
        tokens = set(re.findall(r"[\w.-]+", needle))
        haystack = f"{capability} {name} {brief}"
        score += sum(20 for token in tokens if token in haystack)
        return score

    @staticmethod
    def _brief(description: str) -> str:
        """Collapse whitespace and cap a tool description for advertisement.

            Args:
                description: Tool description string to compact. Shape: ``str``; example: ``description="Search novel chapters for mentions of the brass key."``.

            Returns:
            Whitespace-collapsed description; if longer than 180 characters,
            the result is its first 177 characters plus ``"..."``.

                String of at most 180 characters, with an ellipsis when truncated.

            Example:
                ``brief = ProgressiveToolProjection._brief(description)``
        """
        compact = " ".join(description.split())
        return compact if len(compact) <= 180 else compact[:177] + "..."
