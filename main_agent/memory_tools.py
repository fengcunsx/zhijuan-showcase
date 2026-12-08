"""ToolRuntime bindings for project memory, Session evidence, and routing."""
from __future__ import annotations

from typing import Any, Callable, Mapping

from agent.tools import AgentProfile, CapabilityRegistry, ToolBinding, ToolDefinition, ToolPolicy
from main_agent.memory_bridge import MemoryBridge, promotion_digest
from main_agent.memory_models import (
    MemoryScope,
    MemorySourceRef,
    PromotionRequest,
    memory_jsonable,
)


SCOPE_SCHEMA = {
    "type": "object",
    "properties": {
        "principal_id": {"type": "string"},
        "project_id": {"type": "string"},
        "workspace_id": {"type": "string"},
        "novel_id": {"type": "string"},
        "primary_world_id": {"type": "string"},
        "active_world_ids": {"type": "array", "items": {"type": "string"}},
        "task_id": {"type": "string"},
        "as_of_chapter": {"type": "integer"},
        "anchor_rank": {"type": "integer"},
    },
    "required": ["principal_id", "project_id", "workspace_id"],
}

SOURCE_SCHEMA = {
    "type": "object",
    "properties": {
        "source_type": {"type": "string"},
        "source_id": {"type": "string"},
        "revision": {"type": "string"},
        "source_role": {"type": "string"},
        "session_id": {"type": "string"},
        "turn_id": {"type": "string"},
        "task_id": {"type": "string"},
    },
    "required": ["source_type", "source_id", "revision"],
}


def _scope(payload: Mapping[str, Any]) -> MemoryScope:
    """Convert the tool's scope mapping to the validated value used by memory owners.

    The mapping retains the supplied principal, project, workspace, novel/world,
    task, and temporal selectors. ``active_world_ids`` is converted to a tuple
    before ``MemoryScope`` applies its required-ID and world invariants.

    Args:
        payload: Mapping of ``MemoryScope`` constructor fields. For a chapter-50
            outline request, it can identify principal ``u1``, project ``p1``,
            workspace ``w1``, novel ``tcjbf``, and world ``W0``.

    Returns:
        A ``MemoryScope`` with the same scope values and tuple-valued
        ``active_world_ids``; absent active worlds become ``()``.

    Raises:
        TypeError: Required by ``MemoryScope`` if a supplied field has an invalid
            value type.
        ValueError: If required identifiers are blank or world selectors violate
            ``MemoryScope`` invariants.

    Example:
        ``scope = _scope({"principal_id": "u1", "project_id": "p1", "workspace_id": "w1", "novel_id": "tcjbf", "primary_world_id": "W0", "active_world_ids": ["W0"]})`` returns a scope whose ``active_world_ids`` is ``("W0",)``."""
    data = dict(payload)
    data["active_world_ids"] = tuple(data.get("active_world_ids", ()))
    return MemoryScope(**data)


def _source(payload: Mapping[str, Any]) -> MemorySourceRef:
    """Build a typed provenance reference from the source fields supplied by a tool.

    Args:
        payload: Mapping accepted by ``MemorySourceRef``. A user request that
            supplied the chapter-50 outline can be represented by source type
            ``"session_event"``, its event ID and revision, plus role ``"user"``.

    Returns:
        A ``MemorySourceRef`` retaining the source identity, revision, and optional
        session, turn, task, and role metadata.

    Raises:
        TypeError: If constructor fields do not satisfy the dataclass contract.
        ValueError: If required source identifiers are blank or ``source_role`` is
            outside the accepted roles.

    Example:
        ``source = _source({"source_type": "session_event", "source_id": "evt-12", "revision": "12", "source_role": "user", "session_id": "session-novel-17", "turn_id": "turn-50-outline"})`` creates provenance for the author's outline request."""
    return MemorySourceRef(**dict(payload))


class MemoryToolLayer:
    """Expose individually scoped memory and history capabilities through the agent tool registry.

    The layer delegates project-memory operations to ``MemoryBridge`` and optionally
    delegates visible Session evidence queries to a history reader. It deliberately
    registers no aggregate recall operation. Mutating forget and promotion-apply
    calls require the host verifier to approve the exact operation arguments.

    Args:
        bridge: Scope-bound owner for Workspace project-memory reads, forget, and
            promotion routing; for one novel it can be bound to world ``W0``.
        history_reader: Optional reader of scoped Session event evidence. When it
            is ``None``, history search/read capabilities are not registered.
        authorization_verifier: Optional host callback receiving the operation ID
            and full proposed argument mapping. It must return true only when that
            exact request has user authority.
        agent_id: ID stored in the generated ``AgentProfile``; defaults to
            ``"main-agent"``.

    Example:
        ``layer = MemoryToolLayer(bridge, history_reader=history, authorization_verifier=host_verifies)`` registers the project-memory, history, and promotion capabilities for the MainAgent runtime."""

    def __init__(
        self,
        bridge: MemoryBridge,
        *,
        history_reader=None,
        authorization_verifier: Callable[[str, Mapping[str, Any]], bool] | None = None,
        agent_id: str = "main-agent",
    ):
        """Bind the memory owners and build the capability registry and agent profile.

        The registered capability IDs become the profile's default capability set;
        the optional history pair is omitted when no history reader is provided. This
        constructor does not perform a memory read or write.

        Args:
            bridge: ``MemoryBridge`` used by project-memory and promotion handlers.
            history_reader: Optional scoped history reader. ``None`` omits both
                ``session.history.search`` and ``session.history.read``.
            authorization_verifier: Host callback for exact forget/apply authorization,
                or ``None`` to reject those mutating calls.
            agent_id: Profile identity, defaulting to ``"main-agent"``.

        Returns:
            ``None``; initializes ``capabilities`` with the supported bindings and
            ``profile`` with those IDs and permission profile ``"auto"``.

        Example:
            ``layer = MemoryToolLayer(bridge, history_reader=history, authorization_verifier=host_verifies)`` gives the runtime the scoped memory and Session history capabilities."""
        self.bridge = bridge
        self.history_reader = history_reader
        self.authorization_verifier = authorization_verifier
        self.capabilities = CapabilityRegistry()
        self._register_all()
        self.profile = AgentProfile(
            agent_id=agent_id,
            default_capabilities=frozenset(self.capabilities.capability_ids()),
            default_permission_profile="auto",
        )

    @property
    def bindings(self) -> tuple[ToolBinding, ...]:
        """Return all registered memory bindings in stable capability-ID order.

        Returns:
            Immutable tuple of the exact ``ToolBinding`` objects in the capability
            registry. With a history reader, it includes both history bindings; without
            one, those two entries are absent.

        Example:
            After constructing ``layer`` with a ``SessionHistoryReader``,
            ``[binding.capability_id for binding in layer.bindings]`` includes
            ``"session.history.search"`` and ``"session.history.read"``."""
        return tuple(self.capabilities.get(item) for item in self.capabilities.capability_ids())

    def _bind(self, capability_id, name, description, schema, handler, *, effect="read", risk="low", reversibility="not_applicable"):
        """Register one handler with its provider schema and tool-effect policy.

        The policy marks this layer's resource domain as ``cross_session_memory``;
        read effects are ``read_only`` and other effects use ``revision_guarded``
        idempotency. Registration is delegated to ``CapabilityRegistry``.

        Args:
            capability_id: Stable internal ID, such as ``"memory.project.read"``.
            name: Provider-facing callable name, such as ``"memory_project_read"``.
            description: Human-readable purpose exposed with the tool definition.
            schema: JSON Schema mapping describing the handler's object arguments.
            handler: Bound callable that implements the capability.
            effect: Effect label used to set possible effects and idempotency; this
                layer uses ``"read"`` for reads and ``"write"`` for mutation.
            risk: Default risk label, such as ``"low"`` for index reads or ``"high"``
                for forget.
            reversibility: Reversibility classification, such as ``"irreversible"``
                for forget or ``"compensatable"`` for promotion apply.

        Returns:
            ``None``; the registry receives a ``ToolBinding`` containing the definition,
            handler, and ``ToolPolicy``.

        Example:
            During initialization, ``_bind("memory.project.read", "memory_project_read", description, {"type": "object", "properties": {"scope": SCOPE_SCHEMA}, "required": ["scope"]}, self.project_read)`` registers the bounded index read as a read-only capability."""
        self.capabilities.register(ToolBinding(
            capability_id=capability_id,
            definition=ToolDefinition(name=name, description=description, input_schema=schema),
            handler=handler,
            policy=ToolPolicy(
                possible_effects=frozenset({effect}),
                resource_domains=frozenset({"cross_session_memory"}),
                default_risk=risk,
                reversibility=reversibility,
                idempotency="read_only" if effect == "read" else "revision_guarded",
            ),
            provider="main_agent.memory_bridge",
        ))

    def _register_all(self) -> None:
        """Register the concrete project-memory and promotion capabilities, plus optional history tools.

        Project read/topic read are read capabilities; forget is high-risk and
        irreversible; promotion apply is a write with compensatable classification.
        The history pair exists only when ``history_reader`` is configured. Every
        registration is scoped to the ``cross_session_memory`` resource domain by
        ``_bind``.

        Returns:
            ``None``; mutates this instance's capability registry with three project
            memory tools, two promotion tools, and either zero or two history tools.

        Example:
            With a configured history reader, a newly initialized layer has capability
            IDs including ``memory.project.read``, ``session.history.search``, and
            ``memory.promotion.apply``; without it, both ``session.history.*`` IDs are
            absent."""
        self._bind(
            "memory.project.read", "memory_project_read",
            "读取常驻且有界的 Workspace project-memory 索引；详细 topic 按需读取。",
            {"type": "object", "properties": {"scope": SCOPE_SCHEMA}, "required": ["scope"]},
            self.project_read,
        )
        self._bind(
            "memory.project.topic.read", "memory_project_topic_read",
            "按 entry_id 读取 project-memory 的详细 topic 文件。",
            {
                "type": "object", "properties": {
                    "scope": SCOPE_SCHEMA, "entry_id": {"type": "string"},
                    "max_chars": {"type": "integer"},
                }, "required": ["scope", "entry_id"],
            }, self.project_topic_read,
        )
        self._bind(
            "memory.project.forget", "memory_project_forget",
            "按稳定 entry_id 和精确 revision 删除项目记忆及其 topic。",
            {
                "type": "object", "properties": {
                    "scope": SCOPE_SCHEMA, "entry_id": {"type": "string"},
                    "expected_revision": {"type": "string"},
                }, "required": ["scope", "entry_id", "expected_revision"],
            }, self.project_forget, effect="write", risk="high", reversibility="irreversible",
        )
        if self.history_reader is not None:
            self._bind(
                "session.history.search", "session_history_search",
                "直接搜索 scoped SessionStore 的用户可见历史证据，不搜索 trace 或隐藏推理。",
                {
                    "type": "object", "properties": {
                        "scope": SCOPE_SCHEMA, "query": {"type": "string"},
                        "kinds": {"type": "array", "items": {"type": "string"}},
                        "before": {"type": "string"}, "after": {"type": "string"},
                        "limit": {"type": "integer"}, "snippet_chars": {"type": "integer"},
                    }, "required": ["scope", "query"],
                }, self.history_search,
            )
            self._bind(
                "session.history.read", "session_history_read",
                "读取一个 scoped Session turn 或匹配 revision 附近的有界上下文。",
                {
                    "type": "object", "properties": {
                        "scope": SCOPE_SCHEMA, "session_id": {"type": "string"},
                        "turn_id": {"type": "string"}, "revision": {"type": "integer"},
                        "before": {"type": "integer"}, "after": {"type": "integer"},
                        "max_chars": {"type": "integer"},
                    }, "required": ["scope", "session_id"],
                }, self.history_read,
            )

        promotion = {
            "type": "object",
            "properties": {
                "promotion_id": {"type": "string"}, "target_kind": {"type": "string"},
                "scope": SCOPE_SCHEMA, "key": {"type": "string"}, "payload": {"type": "object"},
                "source": SOURCE_SCHEMA, "subject_digest": {"type": "string"},
                "expected_revision": {"type": "string"}, "occurred_at": {"type": "string"},
            },
            "required": ["promotion_id", "target_kind", "scope", "key", "payload", "source", "subject_digest"],
        }
        self._bind(
            "memory.promotion.preview", "memory_promotion_preview",
            "验证 exact digest 并返回 canonical Workspace/MemoryEdit/Chapter 路由。",
            promotion, self.promotion_preview,
        )
        self._bind(
            "memory.promotion.apply", "memory_promotion_apply",
            "应用 host 精确授权的 project-memory 写入，或返回领域 owner 路由。普通对话记录笔记时使用 memory_project_remember。",
            {**promotion, "required": [*promotion["required"], "occurred_at"]},
            self.promotion_apply, effect="write", risk="medium", reversibility="compensatable",
        )

    def _require_authorized(self, operation: str, arguments: Mapping[str, Any]) -> None:
        """Require the host to approve the complete proposed operation before mutation.

        The verifier receives the exact operation ID and argument mapping unchanged;
        model-provided fields alone never establish authority.

        Args:
            operation: Stable operation ID, for example
                ``"memory.project.forget"`` or ``"memory.promotion.apply"``.
            arguments: Complete proposed arguments. Forget includes scope, entry ID,
                and observed revision; apply includes the promotion fields and the host
                timestamp.

        Returns:
            ``None`` only if a configured verifier returns true for that exact pair.

        Raises:
            PermissionError: No verifier is configured or it rejects the operation.

        Example:
            ``layer._require_authorized("memory.project.forget", {"scope": scope_payload, "entry_id": "project-memory-17", "expected_revision": index["revision"]})`` proceeds only when the host callback approves that exact deletion request."""
        if self.authorization_verifier is None or not self.authorization_verifier(operation, arguments):
            raise PermissionError("exact user authority was not verified by the host")

    def project_read(self, scope):
        """Read the bounded Workspace project-memory index for the requested scope.

        Args:
            scope: Mapping accepted by ``MemoryScope``, identifying principal, project,
                and workspace, with optional novel/world/task selectors. For the current
                single-line novel, ``novel_id="tcjbf"`` and world ``W0`` narrow access.

        Returns:
            JSON-shaped form of the bridge index mapping. The Workspace owner supplies
            ``content``, ``revision``, ``entries``, ``max_lines``, ``max_bytes``, and
            ``truncated``; ``revision`` is the exact token needed for a later
            revision-checked promotion or forget.

        Raises:
            PermissionError: The requested scope exceeds the bridge's bound scope.
            ValueError: The scope mapping cannot construct a valid ``MemoryScope``;
                owner limit/storage failures also propagate.

        Example:
            ``index = layer.project_read({"principal_id": "u1", "project_id": "p1", "workspace_id": "w1", "novel_id": "tcjbf", "primary_world_id": "W0", "active_world_ids": ["W0"]})`` returns the bounded index and its revision before the author promotes a chapter decision."""
        return memory_jsonable(self.bridge.read_project_memory(_scope(scope)))

    def project_topic_read(self, scope, entry_id, max_chars=20_000):
        """Read one detailed project-memory topic through the scope-bound bridge.

        Args:
            scope: Mapping accepted by ``MemoryScope`` for the target novel workspace.
            entry_id: Stable entry ID listed by the project-memory index, such as
                ``"project-memory-17"``.
            max_chars: Maximum topic text characters, default ``20000``; the bridge
                applies this bound when asking the Workspace owner for the topic.

        Returns:
            JSON-shaped topic mapping supplied by the memory owner, including the
            selected entry's identity/provenance and content, with its truncation
            indicator when the owner shortens the text.

        Raises:
            PermissionError: The requested scope falls outside the bridge's bound.
            KeyError: The requested entry/topic is absent, as reported by the owner.
            ValueError: The scope or character bound is invalid.

        Example:
            ``topic = layer.project_topic_read(scope_payload, "project-memory-17", max_chars=4000)`` loads only that chapter decision's detailed topic rather than expanding every project-memory topic."""
        return memory_jsonable(self.bridge.read_project_topic(
            _scope(scope), entry_id, max_chars=max_chars,
        ))

    def project_forget(self, scope, entry_id, expected_revision):
        """Delete one project-memory entry only after exact host approval and revision checking.

        The verifier sees the original scope mapping, entry ID, and expected revision.
        After approval the scope is normalized and the bridge asks the Workspace owner
        to remove the entry against that exact revision; a stale index must not silently
        remove a newer state.

        Args:
            scope: Mapping identifying the same project-memory namespace the caller
                inspected.
            entry_id: Stable entry ID from that index.
            expected_revision: Exact index revision observed before requesting forget.

        Returns:
            The bridge/Workspace forget receipt, converted to JSON-shaped data. Its
            concrete fields are owned by the Workspace memory implementation.

        Raises:
            PermissionError: The verifier is absent or rejects this exact forget
                request, or the bridge rejects the requested scope.
            MemoryRevisionConflict: The Workspace memory revision changed after the
                caller inspected it; owner errors otherwise propagate.

        Example:
            ``receipt = layer.project_forget(scope_payload, "project-memory-17", index["revision"])`` removes that entry only if the host authorizes the same scope, ID, and revision."""
        arguments = {"scope": scope, "entry_id": entry_id, "expected_revision": expected_revision}
        self._require_authorized("memory.project.forget", arguments)
        return self.bridge.forget_project_entry(
            _scope(scope), entry_id, expected_revision=expected_revision,
        )

    def history_search(self, scope, query, kinds=None, before=None, after=None, limit=8, snippet_chars=500):
        """Search scoped Session history for visible evidence and return bounded snippets.

        Args:
            scope: Mapping accepted by ``MemoryScope``; principal/project/workspace
                and optional novel/world selectors are applied at each event's time.
            query: Nonblank substring searched case-insensitively in visible evidence.
            kinds: Optional iterable of ``"user_message"``, ``"assistant_message"``,
                and ``"accepted_task"`` selectors; empty or ``None`` selects all kinds.
            before: Exclusive upper timestamp string or ``None``; matching events at or
                after it are excluded.
            after: Exclusive lower timestamp string or ``None``; matching events at or
                before it are excluded.
            limit: Maximum matches, from 1 to 50; defaults to 8.
            snippet_chars: Maximum snippet size, from 64 to 4000; defaults to 500.

        Returns:
            A JSON-shaped list of newest-first evidence mappings. Each has evidence ID,
            kind, session/revision/time/turn/task/source-event metadata, bounded
            ``snippet``, and ``authority="session_evidence"``; full content is omitted.
            Accepted-task evidence is searchable only after its acceptance event.

        Raises:
            AttributeError: ``history_reader`` is ``None`` (the tool is normally not
                registered in that configuration).
            ValueError: Query, kind selector, result limit, or snippet bound is invalid.
            PermissionError: Scope filtering rejects malformed/out-of-scope history;
                reader errors propagate.

        Example:
            ``matches = layer.history_search(scope_payload, "chapter 50 outline", kinds=("user_message", "accepted_task"), limit=3, snippet_chars=240)`` can return the author's outline request as the newest matching scoped evidence, with its body available only through ``history_read``."""
        return memory_jsonable(self.history_reader.search(
            _scope(scope), query, kinds=tuple(kinds or ()), before=before, after=after,
            limit=limit, snippet_chars=snippet_chars,
        ))

    def history_read(self, scope, session_id, turn_id=None, revision=None, before=3, after=5, max_chars=20_000):
        """Read one visible Session turn or a bounded window around a visible evidence revision.

        Args:
            scope: Mapping accepted by ``MemoryScope`` and applied to the evidence at
                the time each event occurred.
            session_id: Durable Session ID containing the target turn or event.
            turn_id: Optional exact turn selector; takes precedence if both selectors
                are supplied. If it is ``None``, provide ``revision``.
            revision: Optional event revision around which to select neighboring
                evidence; if ``turn_id`` is ``None``, this is required.
            before: Number of preceding visible evidence items, from 0 through 20;
                defaults to 3.
            after: Number of following visible evidence items, from 0 through 20;
                defaults to 5.
            max_chars: Total content bound, from 256 through 100000; defaults to 20000.

        Returns:
            JSON-shaped mapping with ``session_id``, nullable ``turn_id`` and
            ``revision``, serialized ``evidence`` list, ``truncated`` flag, and
            ``authority="session_evidence"``. Only in-scope user-visible evidence is
            returned; the total text cap may truncate the final evidence item.

        Raises:
            ValueError: Neither selector is supplied or a context/character bound is
                invalid.
            KeyError: Session or requested revision does not exist.
            PermissionError: The session, turn, or revision is outside the requested
                principal/project/workspace/novel/world scope.

        Example:
            ``context = layer.history_read(scope_payload, "session-novel-17", turn_id="turn-50-outline", before=2, after=4, max_chars=6000)`` returns the visible chapter-50 outline turn and bounded neighboring evidence."""
        return memory_jsonable(self.history_reader.read(
            _scope(scope), session_id, turn_id=turn_id, revision=revision,
            before=before, after=after, max_chars=max_chars,
        ))

    @staticmethod
    def _promotion(arguments, *, authorized=False):
        """Normalize a tool payload into the typed request consumed by the promotion bridge.

        The method copies the mapping, converts ``scope`` and ``source`` to their
        validated value objects, forces ``authorized`` to the trusted keyword value,
        and removes ``occurred_at`` because the bridge receives it separately. The
        payload's own authorization or timestamp fields cannot override those rules.

        Args:
            arguments: Promotion fields accepted by ``PromotionRequest``; includes
                mapping-shaped ``scope`` and ``source`` before normalization.
            authorized: Trusted caller decision, default false. Apply supplies true
                only after ``_require_authorized`` succeeds; preview leaves it false.

        Returns:
            A validated ``PromotionRequest`` with typed scope/source, the supplied
            trusted authorization flag, and no tool-supplied ``occurred_at`` field.

        Raises:
            KeyError: Required ``scope`` or ``source`` is missing.
            TypeError: Payload fields do not match ``PromotionRequest`` constructor.
            ValueError: Scope, source, digest or required request fields violate their
                model invariants.

        Example:
            ``request = MemoryToolLayer._promotion(payload, authorized=False)`` creates the unapproved typed value used by preview; a caller must not use this helper itself as proof of host authority."""
        data = dict(arguments)
        data["scope"] = _scope(data["scope"])
        data["source"] = _source(data["source"])
        data["authorized"] = authorized
        data.pop("occurred_at", None)
        return PromotionRequest(**data)

    def promotion_preview(self, **arguments):
        """Validate a proposed memory promotion and expose the canonical owner decision without writing.

        Args:
            **arguments: Promotion request fields: ID, target kind, scope, key, object
                payload, source mapping, subject digest, and optional expected revision.
                The digest must describe the exact proposed subject.

        Returns:
            JSON-shaped ``PromotionResult`` mapping containing ``promotion_id``,
            ``decision``, ``target_kind``, optional ``target_id`` and ``route``, and a
            payload with decision details. A valid project preference without host
            authorization is reported as ``decision="approval_required"`` and route
            ``"workspace.memory"``; preview never applies it.

        Raises:
            PermissionError: Requested scope is outside the bridge's bound scope.
            TypeError: Request fields cannot construct a ``PromotionRequest``.
            ValueError: Request/digest validation fails in the bridge; ordinary rejected
                promotion decisions are returned as results instead.

        Example:
            ``payload = {"promotion_id": "pref-50", "target_kind": "preference", "scope": scope_payload, "key": "pref-concise", "payload": {"content": "默认使用中文回复"}, "source": source_payload, "subject_digest": promotion_digest({"content": "默认使用中文回复"}), "expected_revision": index["revision"]}; preview = layer.promotion_preview(**payload)`` returns an approval-required workspace-memory route while leaving the index unchanged."""
        return memory_jsonable(self.bridge.preview_promotion(self._promotion(arguments)))

    def promotion_apply(self, occurred_at, **arguments):
        """Apply a promotion only after the host approves its complete request and timestamp.

        The verifier receives the promotion keyword fields plus ``occurred_at``. Only
        then is the request rebuilt with ``authorized=True`` and passed to the bridge;
        the bridge decides whether to update project memory or route the request to its
        canonical domain owner. This method does not itself bypass owner validation or
        revision checks.

        Args:
            occurred_at: Host-supplied event timestamp passed separately to the bridge,
                such as ``"2026-10-08T12:00:00Z"``.
            **arguments: Promotion fields used by preview, including subject digest and
                optional expected project-memory revision.

        Returns:
            JSON-shaped promotion receipt with the bridge decision and canonical route.
            An authorized preference may return ``decision="applied"`` plus the new
            memory revision; a ``story_fact`` request may return
            ``decision="routed"`` with route ``"memory_edit"`` rather than writing the
            graph directly.

        Raises:
            PermissionError: The verifier is absent or rejects the exact arguments
                together with ``occurred_at``, or the bridge rejects the scope.
            MemoryRevisionConflict: Project memory changed after the supplied expected
                revision; owner and request-validation errors otherwise propagate.

        Example:
            ``result = layer.promotion_apply("2026-10-08T12:00:00Z", **preference_payload)`` with a host verifier approving that exact payload returns a receipt whose decision is ``"applied"`` and whose route is ``"workspace.memory"``; a story-fact payload is routed to memory edit instead."""
        verification = {**arguments, "occurred_at": occurred_at}
        self._require_authorized("memory.promotion.apply", verification)
        return memory_jsonable(self.bridge.apply_promotion(
            self._promotion(arguments, authorized=True), occurred_at=occurred_at,
        ))


__all__ = ["MemoryToolLayer", "promotion_digest"]
