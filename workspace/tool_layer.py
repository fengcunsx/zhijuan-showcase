"""Bounded Main-Agent Workspace capabilities without raw path access."""

from dataclasses import asdict, is_dataclass
from typing import Callable

from agent.tools import (
    AgentProfile,
    CapabilityRegistry,
    ToolBinding,
    ToolDefinition,
    ToolPolicy,
)
from workspace.dataclasses import EntityMention, Foreshadow, StorylineBeat
from workspace.extract_store import deserialize_change_record


def _jsonable(value):
    """Convert Workspace store values into JSON-safe values for Tool results.

    Dataclasses become dictionaries, mappings are recursively copied with string keys, tuples/lists become lists, and scalar values pass through unchanged.

    Args:
        value: Nested dataclass/container/scalar from a Workspace read; e.g. ``value="巡夜人"``.

    Returns:
        Recursively converted JSON-safe value. The example becomes a mapping whose ``active_storylines`` value is a list of dictionaries containing the beat fields.

    Example:
        A chapter-context payload containing dataclass-backed storyline beats is passed through ``_jsonable`` before returning from ``get_chapter_context``; the Agent receives ordinary dictionaries/lists that can be serialized into model context."""
    if is_dataclass(value):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _positive_int(value, field):
    """Validate a positive chapter or volume number without accepting booleans.

    Args:
        value: Candidate number; e.g. ``value="巡夜人"``.
        field: Field label used in the validation message; e.g. ``field="chapter"``.

    Returns:
        The same value as a positive ``int``; e.g. ``12`` remains ``12``.

    Raises:
        ValueError: If the value is not a positive integer, including ``True`` despite ``bool`` being an ``int`` subclass.

    Example:
        ``_positive_int(12, "chapter")`` accepts the chapter number used by ``commit_summary``; ``_positive_int(0, "chapter")`` raises before the workspace store is called."""
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _bounded_text(value, field, limit):
    """Validate a text field's type and maximum length before a Workspace write.

    Args:
        value: Candidate content; e.g. ``value="巡夜人"``.
        field: Name used in the error message; e.g. ``field="summary"``.
        limit: Maximum allowed character count; e.g. ``limit=5``.

    Returns:
        The original string unchanged.

    Raises:
        TypeError: If the candidate is not text.
        ValueError: If it exceeds the configured character bound.

    Example:
        A 20,001-character summary passed to ``commit_summary`` is rejected before ``WorkspaceManager.step_commit_summary`` can mutate the summary store."""
    if not isinstance(value, str):
        raise TypeError(f"{field} must be text")
    if len(value) > limit:
        raise ValueError(f"{field} exceeds {limit} characters")
    return value


class WorkspaceToolLayer:
    """Expose bounded Workspace operations through explicit Tool capabilities.

    The layer keeps model callers on domain operations: they can read chapter context, summaries, settings, and other bounded sections, or commit validated summary/extract/storyline/foreshadowing/plan data. It does not expose raw filesystem paths.

    Args:
        manager: Per-novel ``WorkspaceManager`` that owns the stores.
        agent_id: Identity assigned to the generated AgentProfile; e.g. ``agent_id="chapter-writer"``.

    Attributes:
        capabilities: Registry of the layer's workspace read/write bindings.
        profile: AgentProfile enabling the registered capabilities by default.

    Example:
        A chapter-writing composition creates ``WorkspaceToolLayer(manager, agent_id="main")`` and gives its registry/profile to the Agent. The model sees named workspace capabilities such as ``workspace_get_chapter_context`` rather than an unrestricted path API."""

    def __init__(self, manager, *, agent_id="main",
                 finalized: Callable[[], tuple[tuple[int, int, str], ...]] | None = None):
        """Register Workspace capabilities and construct the layer's default AgentProfile.

        Args:
            manager: Per-novel ``WorkspaceManager`` used by each handler.
            agent_id: Agent identity for the profile; e.g. ``agent_id="chapter-writer"``.

        Returns:
            ``None``. The instance exposes the registry as ``capabilities`` and the profile as ``profile``.

        Example:
            ``layer = WorkspaceToolLayer(manager, agent_id="main")`` registers bounded context reads and chapter-state writes; ``layer.profile.default_capabilities`` contains the IDs registered by the layer."""
        self.manager = manager
        self.finalized = finalized
        self.capabilities = CapabilityRegistry()
        self._register_all()
        self.profile = AgentProfile(
            agent_id=agent_id,
            default_capabilities=frozenset(self.capabilities.capability_ids()),
            default_permission_profile="auto",
        )

    def _bind(self, capability_id, name, description, schema, handler, *, write=False):
        """Register one Workspace handler with a workspace-scoped assessment policy.

        Args:
            capability_id: Stable host capability ID; e.g. ``capability_id="workspace.summary.commit"``.
            name: Provider-visible tool name; e.g. ``name="workspace_commit_chapter_summary"``.
            description: Model guidance for the domain operation; e.g. ``description="Commit the validated summary for one chapter."``.
            schema: Root object JSON Schema accepted by the handler; e.g. ``{"type": "object", "properties": {"chapter": {"type": "integer"}}, "required": ["chapter"]}``.
            handler: Callable that validates and delegates to WorkspaceManager; e.g. ``handler=manager.step_commit_summary``.
            write: Whether this binding may mutate workspace state; e.g. ``write=True``.

        Returns:
            ``None``. The binding is added to ``self.capabilities`` with the ``novel_workspace`` resource domain and read/write effect ceiling.

        Example:
            Registering ``workspace.summary.commit`` with ``write=True`` exposes the summary handler as a workspace write capability, so its assessed effect is subject to the configured write permission policy."""
        self.capabilities.register(ToolBinding(
            capability_id=capability_id,
            definition=ToolDefinition(
                name=name,
                description=description,
                input_schema=schema,
            ),
            handler=handler,
            policy=ToolPolicy(
                possible_effects=frozenset({"write"} if write else {"read"}),
                resource_domains=frozenset({"novel_workspace"}),
                default_risk="medium" if write else "low",
                reversibility="compensatable" if write else "not_applicable",
                idempotency="chapter_key" if write else "read_only",
            ),
            provider="workspace",
        ))

    def read_chapter(self, chapter: int, volume: int | None = None) -> dict:
        """Read prose only for an unambiguous FINALIZED journal in the bound novel.

        Raises:
            ValueError: No visible chapter, ambiguous volume or invalid identity.
        """
        chapter = _positive_int(chapter, "chapter")
        if volume is not None:
            volume = _positive_int(volume, "volume")
        matches = [v for v, n, _ in self.finalized() if n == chapter and (volume is None or volume == v)] if self.finalized else []
        if len(matches) != 1:
            raise ValueError("没有唯一的已入库章节，请核对章号、卷号和入库状态。")
        resolved = matches[0]
        text = self.manager.chapters.read(chapter, resolved)
        return {"chapter": chapter, "volume": resolved, "text": text,
                "path": self.manager.vfs.chapter_path(chapter, resolved)}

    def _register_all(self):
        """Register the complete model-facing Workspace operation set.

        Read capabilities expose bounded context and memory sections. Write
        capabilities delegate validated chapter updates to ``WorkspaceManager``
        and are marked with the ``novel_workspace`` resource domain.

        Returns:
            ``None``. The registry contains the context/memory reads plus
            summary, extraction, storyline, foreshadowing, and next-plan writes.

        Example:
            After registration, ``layer.capabilities.get("workspace.context.read")``
            resolves the bounded chapter-context binding and
            ``layer.capabilities.get("workspace.summary.commit")`` resolves the
            summary writer; there is no raw-path capability."""
        if self.finalized is not None:
            number = {"type": "integer", "minimum": 1}
            self._bind("workspace.chapter.read", "workspace_read_chapter",
                       "按章号读取已完成入库的正文。多个卷有相同章号时请指定 volume。",
                       {"type": "object", "required": ["chapter"], "additionalProperties": False,
                        "properties": {"chapter": number, "volume": number}}, self.read_chapter)
        object_schema = {"type": "object"}
        string_array = {"type": "array", "items": {"type": "string"}}

        self._bind(
            "workspace.context.read",
            "workspace_get_chapter_context",
            "读取指定章节的摘要、主线、伏笔、纲要、下一章计划和 Wiki 世界描述。"
            "用 Graph 的 list_worlds 核对已登记的世界和名称。",
            {
                "type": "object",
                "properties": {
                    "chapter": {"type": "integer"},
                    "recent_count": {"type": "integer"},
                },
                "required": ["chapter"],
            },
            self.get_chapter_context,
        )
        memory_read_schema = {
            "type": "object",
            "properties": {
                "chapter": {"type": "integer"},
                "settings_categories": string_array,
                "storyline_ids": string_array,
                "recent_count": {"type": "integer"},
                "max_items": {"type": "integer"},
                "max_chars_per_section": {"type": "integer"},
            },
        }
        for capability_id, name, description, section in (
            ("workspace.settings.read", "workspace_read_settings", "有界读取作者设定；设定不是已揭示 Graph 事实。settings_categories 可使用 characters/<stable-id> 或 character:<id> 读取分目录人物文档。", "settings"),
            ("workspace.outline.read", "workspace_read_outline", "有界读取全书/分卷纲要。", "outline"),
            ("workspace.summary.read", "workspace_read_summaries", "有界读取已提交章节摘要。", "summaries"),
            ("workspace.storyline.read", "workspace_read_storylines", "有界读取故事线当前态与最近节点。", "storylines"),
            ("workspace.foreshadowing.read", "workspace_read_foreshadowing", "有界读取开放伏笔。", "foreshadowing"),
            ("workspace.next_plan.read", "workspace_read_next_plan", "有界读取下一章计划。", "next_plan"),
        ):
            self._bind(
                capability_id, name, description, memory_read_schema,
                lambda _section=section, **kwargs: self.read_memory_section(_section, **kwargs),
            )
        self._bind(
            "workspace.summary.commit",
            "workspace_commit_chapter_summary",
            "提交当前章节摘要及涉及的实体和故事线。",
            {
                "type": "object",
                "properties": {
                    "chapter": {"type": "integer"},
                    "volume": {"type": "integer"},
                    "text": {"type": "string"},
                    "entities": {"type": "array", "items": object_schema},
                    "storylines_touched": string_array,
                    "title": {"type": "string"},
                },
                "required": ["chapter", "volume", "text", "entities"],
            },
            self.commit_summary,
            write=True,
        )
        self._bind(
            "workspace.extract.commit",
            "workspace_commit_extract",
            "提交 MemoryAgent 返回的当前章节 ChangeRecord 投影。",
            {
                "type": "object",
                "properties": {
                    "chapter": {"type": "integer"},
                    "records": {"type": "array", "items": object_schema},
                },
                "required": ["chapter", "records"],
            },
            self.commit_extract_payload,
            write=True,
        )
        self._bind(
            "workspace.storyline.advance",
            "workspace_advance_storylines",
            "推进当前章节涉及的既有故事线。",
            {
                "type": "object",
                "properties": {
                    "chapter": {"type": "integer"},
                    "updates": {"type": "array", "items": object_schema},
                },
                "required": ["chapter", "updates"],
            },
            self.advance_storylines,
            write=True,
        )
        self._bind(
            "workspace.foreshadowing.update",
            "workspace_update_foreshadowing",
            "新增、回收或放弃当前章节的伏笔。",
            {
                "type": "object",
                "properties": {
                    "chapter": {"type": "integer"},
                    "add": {"type": "array", "items": object_schema},
                    "pay": string_array,
                    "abandon": {"type": "array", "items": object_schema},
                },
                "required": ["chapter"],
            },
            self.update_foreshadowing,
            write=True,
        )
        self._bind(
            "workspace.next_plan.write",
            "workspace_write_next_plan",
            "替换有界的下一章计划文本。",
            {
                "type": "object",
                "properties": {"content": {"type": "string"}},
                "required": ["content"],
            },
            self.write_next_plan,
            write=True,
        )

    def get_chapter_context(self, chapter, recent_count=5):
        """Read bounded cross-store context for a chapter and return JSON-safe data.

        Args:
            chapter: One-based chapter whose preceding summaries and current planning state are needed; e.g. ``chapter=12``.
            recent_count: Maximum number of preceding chapter summaries; e.g. ``recent_count=5``.

        Returns:
            JSON-safe mapping produced from ``WorkspaceManager.get_chapter_context``. For chapter 12 it includes at most five earlier summaries plus volume summary, active storylines, open/overdue foreshadowing, current outline, next plan, and worlds.

        Raises:
            ValueError: If ``chapter`` is not a positive integer or ``recent_count`` is outside 1..20.

        Example:
            ``layer.get_chapter_context(12, recent_count=5)`` lets the chapter-12 agent receive the latest five prior summaries and current story state; dataclass-backed storyline and foreshadow records are converted into JSON-safe mappings/lists before return."""
        chapter = _positive_int(chapter, "chapter")
        if not isinstance(recent_count, int) or not 1 <= recent_count <= 20:
            raise ValueError("recent_count must be between 1 and 20")
        return _jsonable(self.manager.get_chapter_context(chapter, recent_count))

    def read_memory_section(self, section, **kwargs):
        """Read one named Workspace section and mark whether it is authorial intent or derived state.

        Args:
            section: Supported memory section key; e.g. ``section="summaries"``.
            **kwargs: Section-specific bounded-read options.

        Returns:
            Mapping with ``section``, ``authority``, ``not_graph_fact``, ``value``, ``missing_optional_sources``, and ``truncated``. A settings read returns ``authority="authorial_intent"`` and ``not_graph_fact=True``; a derived summary uses workspace-derived authority.

        Example:
            ``layer.read_memory_section("settings", settings_categories=["characters"])`` returns the bounded character-settings section tagged as authorial intent, so an Agent does not mistake the author's planned character facts for graph-extracted facts."""
        payload = self.manager.get_memory_section(section, **kwargs)
        return {
            "section": section,
            "authority": "authorial_intent" if section in {
                "settings", "outline", "storylines", "foreshadowing", "next_plan"
            } else "workspace_derived",
            "not_graph_fact": section in {
                "settings", "outline", "storylines", "foreshadowing", "next_plan"
            },
            "value": _jsonable(payload["value"]),
            "missing_optional_sources": payload["missing_optional_sources"],
            "truncated": payload["truncated"],
        }

    def commit_summary(
        self,
        chapter,
        volume,
        text,
        entities,
        storylines_touched=None,
        title="",
    ):
        """Validate and commit the summary and entity/storyline references for one chapter.

        Args:
            chapter: One-based chapter number; e.g. ``chapter=12``.
            volume: One-based containing volume; e.g. ``volume=1``.
            text: Chapter summary body, at most 20,000 characters; e.g. ``text="林越在雨夜找到旧钥匙，决定返回旧城。"``.
            entities: Entity mentions with stable UID and display name; e.g. ``entities=({"name": "林弦", "type": "人物", "aliases": ["CC"]},)``.
            storylines_touched: Optional storyline IDs advanced by this chapter; e.g. ``storylines_touched=["romance_lc_lmt"]``.
            title: Optional summary title, at most 500 characters; e.g. ``title="雨夜旧钥匙"``.

        Returns:
            Result mapping ``{"ok": True, "chapter": chapter}``; the example commit returns ``{"ok": True, "chapter": 12}`` after delegating to ``step_commit_summary``.

        Raises:
            TypeError: If summary/title text is not a string.
            ValueError: If chapter/volume is not positive, text exceeds its bound, or an entity mention lacks required keys.

        Example:
            ``layer.commit_summary(12, 1, "林越在雨夜找到旧钥匙，决定返回旧城。", [{"uid": "entity-linyue", "name": "林越"}], ["romance_lc_lmt"], "雨夜旧钥匙")`` commits chapter 12's bounded summary and stable entity reference, then returns ``{"ok": True, "chapter": 12}``."""
        chapter = _positive_int(chapter, "chapter")
        volume = _positive_int(volume, "volume")
        text = _bounded_text(text, "summary", 20_000)
        title = _bounded_text(title, "title", 500)
        mentions = [EntityMention(uid=item["uid"], name=item["name"]) for item in entities]
        self.manager.step_commit_summary(
            chapter,
            volume,
            text,
            mentions,
            storylines_touched=list(storylines_touched or []),
            title=title,
        )
        return {"ok": True, "chapter": chapter}

    def commit_extract(self, chapter, records):
        """Commit already-decoded ChangeRecord objects for one chapter.

        Args:
            chapter: One-based chapter number; e.g. ``chapter=12``.
            records: Iterable of decoded Workspace ChangeRecord instances; e.g. ``records=[]``.

        Returns:
            Mapping with success flag, chapter, and materialized record count. Committing two records for chapter 12 returns ``{"ok": True, "chapter": 12, "records": 2}``.

        Raises:
            ValueError: If chapter is not positive.
            FileExistsError: If an extraction is already committed for that chapter; extracts are not silently overwritten.

        Example:
            After the extraction workflow has decoded chapter 12's entity/fact changes, ``layer.commit_extract(12, records)`` delegates the immutable record batch to ``WorkspaceManager.step_commit_extract`` and reports the number committed."""
        chapter = _positive_int(chapter, "chapter")
        materialized = list(records)
        self.manager.step_commit_extract(chapter, materialized)
        return {"ok": True, "chapter": chapter, "records": len(materialized)}

    def commit_extract_payload(self, chapter, records):
        """Decode JSON-shaped ChangeRecord records and commit them for one chapter.

        Args:
            chapter: One-based chapter number; e.g. ``chapter=12``.
            records: Sequence of mappings with a registered ``_type`` discriminator and ChangeRecord fields.

        Returns:
            Same mapping as ``commit_extract``; a one-record chapter-12 payload returns ``{"ok": True, "chapter": 12, "records": 1}``.

        Raises:
            ValueError: If the chapter is invalid or a payload has a missing/unknown ``_type`` discriminator.

        Example:
            The MainAgent-facing Workspace Tool accepts the serialized extraction envelope for chapter 12, decodes each record through ``deserialize_change_record``, and commits the immutable batch. This entity payload returns a record count of one."""
        return self.commit_extract(
            chapter,
            [deserialize_change_record(item) for item in records],
        )

    def advance_storylines(self, chapter, updates):
        """Normalize storyline beat payloads and append them to the selected chapter storylines.

        Args:
            chapter: One-based chapter being committed; e.g. ``chapter=12``.
            updates: Sequence of storyline update mappings; e.g. ``updates=[{"storyline_id": "romance_lc_lmt", "new_beats": [{"chapter": 12, "text": "\u6797\u8d8a\u51b3\u5b9a\u8fd4\u56de\u65e7\u57ce\u6838\u5b9e\u94a5\u5319\u6765\u5386"}], "current_state": "\u6797\u8d8a\u5e26\u7740\u94a5\u5319\u8fd4\u56de\u65e7\u57ce"}]``.

        Returns:
            Mapping with ``ok``, ``chapter``, and number of storyline updates; the example returns ``{"ok": True, "chapter": 12, "storylines": 1}``.

        Raises:
            ValueError: If the chapter is not positive.
            TypeError: If an update/beat cannot be converted to the expected mapping/dataclass.

        Example:
            ``layer.advance_storylines(12, [{"storyline_id": "romance_lc_lmt", "new_beats": [{"chapter": 12, "text": "\u6797\u8d8a\u51b3\u5b9a\u8fd4\u56de\u65e7\u57ce\u6838\u5b9e\u94a5\u5319\u6765\u5386"}], "current_state": "\u6797\u8d8a\u5e26\u7740\u94a5\u5319\u8fd4\u56de\u65e7\u57ce"}])`` returns ``{"ok": True, "chapter": 12, "storylines": 1}`` after appending the converted beat."""
        chapter = _positive_int(chapter, "chapter")
        normalized = []
        for update in updates:
            item = dict(update)
            item["new_beats"] = [StorylineBeat(**beat) for beat in item.get("new_beats", [])]
            normalized.append(item)
        self.manager.step_advance_storylines(chapter, normalized)
        return {"ok": True, "chapter": chapter, "storylines": len(normalized)}

    def update_foreshadowing(self, chapter, add=None, pay=None, abandon=None):
        """Add, pay, or abandon foreshadowing entries associated with the current chapter.

        Args:
            chapter: One-based chapter processing the clue changes; e.g. ``chapter=12``.
            add: Optional new foreshadowing field mappings; e.g. ``add=[{"id": "forge_skill", "description": "\u953b\u7089\u4f59\u6e29\u4ecd\u5728", "planted_chapter": 52, "expected_payoff_start": 55, "expected_payoff_end": 60}]``.
            pay: Optional IDs of clues resolved in this chapter; e.g. ``pay=["forge_skill"]``.
            abandon: Optional ID/reason mappings for clues intentionally dropped; e.g. ``abandon=[{"id": "old-bridge", "reason": "\u8be5\u7ebf\u7d22\u5df2\u88ab\u65b0\u7ebf\u7d22\u53d6\u4ee3"}]``.

        Returns:
            Mapping with ``ok``, ``chapter``, and added/paid/abandoned counts. Adding one clue and paying one clue in chapter 55 returns ``{"ok": True, "chapter": 55, "added": 1, "paid": 1, "abandoned": 0}``.

        Raises:
            ValueError: If chapter is not positive or an abandonment reason exceeds 2,000 characters.
            TypeError: If a foreshadowing mapping cannot construct a ``Foreshadow`` record.

        Example:
            ``layer.update_foreshadowing(55, pay=["forge_skill"])`` returns ``{"ok": True, "chapter": 55, "added": 0, "paid": 1, "abandoned": 0}`` after the chapter-52 clue is marked paid."""
        chapter = _positive_int(chapter, "chapter")
        additions = [Foreshadow(**item) for item in (add or [])]
        abandon_pairs = [
            (item["id"], _bounded_text(item.get("reason", ""), "reason", 2_000))
            for item in (abandon or [])
        ]
        self.manager.step_update_foreshadowing(
            chapter,
            add=additions,
            pay=list(pay or []),
            abandon=abandon_pairs,
        )
        return {
            "ok": True,
            "chapter": chapter,
            "added": len(additions),
            "paid": len(pay or []),
            "abandoned": len(abandon_pairs),
        }

    def write_next_plan(self, content):
        """Validate and replace the bounded Markdown plan for the next chapter.

        Args:
            content: Complete next-chapter plan, at most 50,000 characters; e.g. ``content="林越在雨夜找到旧钥匙，决定返回旧城。"``.
            林越沿着旧钥匙上的刻痕追查铁匠铺。"``.

        Returns:
            Mapping ``{"ok": True, "characters": n}``, where ``n`` is the stored text length; the example plan returns its exact character count.

        Raises:
            TypeError: If content is not a string.
            ValueError: If content exceeds the 50,000-character bound.

        Example:
            After chapter 12 reveals the old key, ``write_next_plan`` replaces the optional plan with a chapter-13 investigation direction and returns ``{"ok": True, "characters": len(content)}``."""
        content = _bounded_text(content, "next_plan", 50_000)
        self.manager.outline.write_next_plan(content)
        return {"ok": True, "characters": len(content)}
