"""Graph tool layer — wraps MemoryReader/MemoryWriter as ReactAgent Tools.

Mechanical wrapping of the existing, tested graph API (graphMemory) so the
MemoryAgent can read/write the knowledge graph through the shared ReAct engine.

Design points (doc/memory-agent-design.md §13.2 / §13.5):
- WRITE tools return a COMPACT result to the LLM ({ok, status, data}); the full
  `changes: [ChangeRecord]` is siphoned into a harness-side ledger
  (`chapter_changes`) that feeds the entity-log projection and the coverage gate.
- NOVEL-BOUND, MULTI-WORLD scope: identity search is novel-wide, while properties,
  relations and events are world-scoped.  A single active world is injected; with
  multiple active worlds the model must name ``world_id`` on every stateful call.
- NAME-SPACE for the agent: entity-referencing params take NAMES, not raw uids.
  `resolve_ref` (this-chapter changes ∪ persisted ledger → search) maps name→uid
  at the tool boundary — the agent never copies 32-char hex uids (saves tokens,
  avoids copy errors). A raw uid still passes through (disambiguation escape
  hatch). The SAME resolver backs the coverage gate. Read results already carry
  names (per graph API), so uid→name rendering is deferred.
- valid_from (narrative axis) is auto-injected = current chapter; the agent
  doesn't have to remember to pass it.
"""
import re
import json
from copy import deepcopy
from typing import Callable
from dataclasses import asdict, is_dataclass

from agent.tools import (
    CapabilityRegistry,
    ToolBinding,
    ToolDefinition,
    ToolPolicy,
)
from graphMemory.models.dataclasses import StoryAnchor, StoryPlacement
from graphMemory.scope import NovelWorldScope
from graphMemory.utils.helpers import normalize_chapter
from graphMemory.extraction import ChapterCognition, ChapterEvidence, ChapterChangeLog, assertion_schema, ExtractionConsistencyError, SummaryEvidenceTarget
from agent.extraction_review import MAX_WRITES_PER_ITERATION
from agent.evidence_ports import EvidenceEnricher

ENTITY_TYPES = ["人物", "势力", "物品", "地点", "概念", "事件"]
RELATION_TYPES = [
    "BELONGS_TO", "LEADS", "ALLY_OF", "HOSTILE_TO", "APPRENTICE_OF", "PARENT_OF",
    "SIBLING_OF", "FRIEND_OF", "ENEMY_OF", "LOVES", "SERVES", "KNOWS", "OWNS",
    "CREATED_BY", "LEARNS", "LOCATED_IN", "PARTICIPATED_IN", "RELATED_TO",
]

_UID_RE = re.compile(r"^[0-9a-fA-F]{32}$")

_STORY_ANCHOR_SCHEMA = {
    "type": "object",
    "properties": {
        "uid": {"type": "string", "description": "查图确认的同世界事件 UID 或关系 UID"},
        "endpoint": {"type": "string", "enum": ["start", "end"],
                     "description": "参照该记录的开始或结束 rank，默认 start"},
    },
    "required": ["uid"],
    "additionalProperties": False,
}
_STORY_PLACEMENT_SCHEMA = {
    "type": "object",
    "description": "指定故事时间位置。顺叙时省略整个 placement。",
    "properties": {
        "after": {**_STORY_ANCHOR_SCHEMA, "description": "严格晚于这个端点"},
        "before": {**_STORY_ANCHOR_SCHEMA, "description": "严格早于这个端点"},
        "past": {"type": "boolean", "description": "正文明确在回顾过去时可为 true，支持缺少锚点"},
        "scene_rank": {"type": "integer", "minimum": 0,
                       "description": "past=true 时可传查图确认的当前场景 rank；省略则用章开始时的世界进度"},
    },
    "additionalProperties": False,
}
_CHAPTER_CUTOFF = {"type": "string", "pattern": r"^ch\.[0-9]+$",
                   "description": "证据截止章，只返回截至这一章已经揭示的信息"}
_PROPERTY_START = {
    "story_from": {"type": "integer", "minimum": 0, "description": "明确的属性版本起始 rank"},
    "placement": _STORY_PLACEMENT_SCHEMA,
}
_PROPERTY_END = {
    "version_uid": {"type": "string", "description": "关闭历史版本时，传 property_history 返回的版本 UID"},
    "story_until": {"type": "integer", "minimum": 0, "description": "不包含在区间内的故事终点 rank"},
    "placement": _STORY_PLACEMENT_SCHEMA,
    "valid_until": {"type": "string", "description": "结束的揭示章，默认本章"},
}


def _alias_name(a):
    """
        Return the display surface from either a string alias or an alias mapping.

        Args:
            a (str | Mapping[str, Any]): Alias value. A graph change may store the alias
                as ``"林弦"`` or as ``{"name": "林弦", "source": "chapter 12"}``.

        Returns:
            str: Alias surface text. Both example inputs return ``"林弦"``.

        Example:
            ``surface = _alias_name({"name": "林弦", "source": "chapter 12"})``
            normalizes an alias before it is added to the chapter surface ledger.
    """
    return a["name"] if isinstance(a, dict) else a


def ledger_from_changes(changes):
    """
        Project entity change records to a surface-name/alias-to-UID ledger.

        Args:
            changes (Iterable[Any]): Chapter change records such as an ``EntityCreated``
                for 林弦 and an ``EntityUpdated`` that adds her alias ``"阿弦"``.

        Returns:
            dict[str, str]: Mapping from every seen canonical/alias surface to its UID.
            For those records, the mapping includes
            ``{"林弦": "entity-42", "阿弦": "entity-42"}``; a merge contributes its
            survivor name and survivor UID.

        Example:
            ``ledger = ledger_from_changes(chapter_changes)`` seeds same-chapter name
            resolution before ``GraphToolLayer`` needs another graph search.
    """
    view = {}
    for c in changes:
        t = type(c).__name__
        if t == "EntityCreated":
            if c.name:
                view[c.name] = c.uid
            for a in c.aliases or []:
                view[_alias_name(a)] = c.uid
        elif t == "EntityUpdated":
            if c.name:
                view[c.name] = c.uid
            for a in c.added_aliases or []:
                view[_alias_name(a)] = c.uid
        elif t == "EntityNameChanged":
            view[c.new_name] = c.uid
        elif t == "EntitiesMerged":
            if c.survivor_name:
                view[c.survivor_name] = c.survivor_uid
    return view


class GraphToolLayer:
    """
        Register graph capabilities over scoped graph reader/writer ports.

        The layer owns novel/world validation, translates model-facing entity names to
        UIDs, and collects mutation change records into chapter-local ledgers. The
        MemoryAgent owns extraction policy and coverage decisions; the reader/writer own
        graph persistence.

        Args:
            reader (Any): Graph read port exposing scoped search/list operations for the
                selected novel. Example: the reader bound by application setup to
                ``novel_id="tcjbf"``.
            writer (Any): Matching write port for that same novel scope.
            novel_id (str): Tenant ID, such as ``"tcjbf"``.
            primary_world_id (str): Primary world ID, such as ``"W0"``.
            active_world_ids (Iterable[str] | None): Active world IDs; example
                ``("W0", "W1")`` when a chapter explicitly spans two worlds.

        Example:
            ``layer = GraphToolLayer(reader, writer, novel_id="tcjbf", primary_world_id="W0", active_world_ids=("W0",))``
            creates the capability layer used by ``MemoryAgent`` for chapter 12.
    """

    def __init__(
        self,
        reader,
        writer,
        *,
        novel_id,
        primary_world_id="W0",
        active_world_ids=None,
        default_to_primary: bool = False,
        sentence_evidence: bool = False,
    ):
        """
            Create a graph capability layer for an explicit novel and world scope.

            Args:
                reader (Any): Scoped graph reader exposing ``search`` and graph listing
                    operations for ``novel_id``.
                writer (Any): Scoped graph writer exposing the graph mutations registered
                    by this layer.
                novel_id (str): Tenant ID. Example: ``"tcjbf"``.
                primary_world_id (str): Main public world ID. Example: ``"W0"``.
                active_world_ids (Iterable[str] | None): Active world IDs; example
                    ``("W0", "W1")`` for a two-world chapter. ``None`` defaults to the
                    primary world only.
                default_to_primary: Allow omitted world IDs to select the primary
                    even when the caller can select several worlds.

            Returns:
                None: Stores the ports and ``NovelWorldScope``, initializes empty chapter
                change/property ledgers and name ledger, creates a capability registry, and
                registers graph tool bindings.

            Example:
                ``layer = GraphToolLayer(reader, writer, novel_id="tcjbf", primary_world_id="W0", active_world_ids=("W0",))``
                binds every graph tool to the ``tcjbf``/``W0`` extraction scope.
        """
        self.reader = reader
        self.writer = writer
        self.scope = NovelWorldScope(
            novel_id=novel_id,
            primary_world_id=primary_world_id,
            active_world_ids=tuple(active_world_ids or (primary_world_id,)),
        )
        self.novel_id = self.scope.novel_id
        self.primary_world_id = self.scope.primary_world_id
        self.active_world_ids = self.scope.active_world_ids
        self._default_to_primary = default_to_primary
        self.sentence_evidence = sentence_evidence
        self.read_chapter_body: Callable[[int], str] | None = None
        self.current_chapter = ""           # auto-injected as valid_from
        self._chapter_story_ranks: dict[str, int] = {}
        self.chapter_changes = []           # harness-side ledger for entity-log + gate
        self.chapter_property_outcomes = [] # attempted property writes, including no-ops
        self.evidence_scope = None
        self.change_log = None
        self.consistency_error = None
        self._collect_target = None
        self.evidence_enricher: EvidenceEnricher | None = None
        self._writes_left = None
        self.ledger = {}                    # persistent surface→uid across chapters
        self.inventory_aliases = {}         # host-validated chapter alignment
        self.capabilities = CapabilityRegistry()
        self._register_all()

    def begin_chapter(self, scope: ChapterEvidence | ChapterCognition, attempt_id: str) -> None:
        """Bind current-body evidence and same-transaction mutation ownership.

        The injected writer must expose an ExtractionStore; it may not open a
        second session. No graph mutation occurs while this binding is created.
        """
        self.evidence_scope = scope
        self.inventory_aliases.clear()
        self.change_log = ChapterChangeLog(self.writer.extraction_store(self.novel_id), self.novel_id,
                                          scope.chapter, attempt_id)
        self.consistency_error = None
        self.chapter_changes.clear()
        self.chapter_property_outcomes.clear()
        self._capture_story_frontier(f"ch.{scope.chapter}")

    def _evidenced_handler(self, name, handler):
        """Wrap one write with validation, ownership, preimages and live net projection."""
        def execute(**arguments):
            self._check_write_admission(name, arguments)
            if self.evidence_scope is None or self.change_log is None:
                raise ValueError("尚未开启章节图事务；请由章节宿主开始抽取")
            evidence = arguments.pop("evidence", None)
            status = arguments.pop("status", "narrated")
            speaker, addressee = arguments.pop("speaker", ""), arguments.pop("addressee", "")
            assertion = self.evidence_scope.bind(evidence, status, speaker, addressee)
            closes_event = name == "update_event" and (
                arguments.get("end_story") or arguments.get("story_until") is not None
                or arguments.get("placement") is not None
            )
            if (name in {"end_fact", "end_property_version"} or closes_event) and status != "narrated":
                raise ValueError("结束操作只能依据 narrated；claimed/inferred 请另记断言，不能结束历史状态")
            if status != "narrated" and (arguments.get("invalidate_properties") or arguments.get("valid_until") or
                    any(p.get("resolution_action") != "keep_distinct" for p in arguments.get("set_properties") or [])):
                raise ValueError("claimed/inferred 不能替换/结束历史版本；请用 keep_distinct 另记断言，不改写历史状态")
            try:
                if name == "retract":
                    result = self.change_log.retract(arguments["change_id"])
                    if result["status"] == "retracted":
                        self.change_log.operations[-1]["assertion"] = asdict(assertion)
                else:
                    pending = []
                    self._collect_target = pending
                    try:
                        def action():
                            if name == "add_fact":
                                from graphMemory.extraction import InferredReading
                                arguments["reading"] = InferredReading(arguments.get("description", ""), assertion.status,
                                                                      assertion.speaker, assertion.addressee)
                            return handler(**arguments), pending
                        summary_target = (SummaryEvidenceTarget(self._uid(arguments["target"], arguments.get("world_id")))
                                          if name in {"update_entity", "update_event"} and arguments.get("summary") is not None else None)
                        ledger_tool = "update_fact" if name == "update_fact_metadata" else name
                        result = self.change_log.apply(ledger_tool, assertion, action, summary_target)
                    finally:
                        self._collect_target = None
                self.chapter_changes[:] = self.change_log.net_changes()
                self.chapter_property_outcomes[:] = self.change_log.property_outcomes()
                return result
            except ExtractionConsistencyError as exc:
                self.consistency_error = exc
                raise
            except Exception:
                if self.change_log.store.snapshot() != self.change_log.expected:
                    self.consistency_error = ExtractionConsistencyError("工具失败后存在未记账效果；本章必须回滚")
                    raise self.consistency_error
                raise
        def audited(**arguments):
            original = deepcopy(arguments)
            log = self.change_log
            start = len(log.operations) if log is not None else 0
            try:
                result = execute(**arguments)
            except Exception as exc:
                if log is not None:
                    log.operations.append({"operation": name, "outcome": "rejected",
                                           "arguments": original, "error_type": type(exc).__name__,
                                           "reason": str(exc) if isinstance(exc, ValueError) else "chapter consistency failure"})
                raise
            if log is not None:
                if len(log.operations) == start:
                    log.operations.append({"operation": name, "outcome": "no_effect"})
                log.operations[-1].update({"arguments": original, "result": deepcopy(result)})
            return result
        return audited

    def begin_model_iteration(self) -> None:
        """Reset the code-enforced budget once before an extraction model turn."""
        self._writes_left = MAX_WRITES_PER_ITERATION

    def _check_write_admission(self, name, arguments):
        if self._writes_left is not None:
            if self._writes_left <= 0:
                raise ValueError(f"本轮最多写 {MAX_WRITES_PER_ITERATION} 条，剩余 0；停止本轮写入，下一轮先看引用原句再继续")
            self._writes_left -= 1
        if name == "update_fact" and self.change_log is not None:
            key = "fact:" + arguments["fact_uid"]
            if not any(key in mutation.keys() for mutation in self.change_log.mutations if mutation.active):
                raise ValueError("只能改写本章本次已写的说明；历史错误请走 MemoryEditAgent 纠错流程")

    def verify_net_changes(self, changes=None) -> None:
        """Reject corrupt staged effects before the orchestrator may commit them."""
        if self.consistency_error is not None:
            raise self.consistency_error
        if self.change_log is not None:
            self.change_log.verify(changes)

    # ---- name↔uid resolution (shared by write tools + coverage gate) -----

    def resolve_ref(self, ref, world_id=None, *, chapter=None):
        """
            Resolve a surface name or raw UID without accepting fuzzy candidates automatically.

            Resolution checks raw 32-character UIDs, this chapter's changes plus the
            persistent surface ledger, then high-confidence graph search. An ambiguous
            search returns candidate-selection guidance so the Agent can disambiguate.

            Args:
                ref (str): Entity surface, alias, or raw UID. Example: ``"林弦"`` from the
                    chapter inventory; an already-known UID such as
                    ``"0123456789abcdef0123456789abcdef"`` also passes through.

            Returns:
                tuple[str | None, str | None]: ``(uid, error)``. If 林弦 is in the ledger,
                return ``("entity-42", None)``. If no result is found, return
                ``(None, "图中找不到「林弦」——新实体请先 add_entity；已有实体请换更准确的名字")``.
                An ambiguous search returns ``(None, error_text)`` naming the candidates so
                the model can select an exact identity.

            Example:
                ``uid, error = layer.resolve_ref("林弦")`` uses the same safe resolution
                path for write tools and the chapter coverage gate.
        """
        if not ref or not isinstance(ref, str):
            return None, "空引用"
        world = world_id or self.primary_world_id
        if self.change_log is not None:
            from agent.inventory_identity import SnapshotIdentities
            uid = SnapshotIdentities(self.change_log.expected).resolve(self.inventory_aliases.get(ref, ref))
            if uid is not None:
                return uid, None
            return None, "找不到唯一精确身份；请用已对齐的 uid、规范名或别名；新实体须先 add_entity，不得将语义相似结果当作同一对象"
        if _UID_RE.match(ref):
            return self._redirect_uid("entity", ref, world, chapter=chapter), None
        view = dict(self.ledger)
        view.update(ledger_from_changes(self.chapter_changes))
        if ref in view and len(self.active_world_ids) == 1:
            return self._redirect_uid("entity", view[ref], world, chapter=chapter), None
        res = self.reader.search(
            ref,
            novel_id=self.novel_id,
            world_id=world,
            **({"chapter": chapter} if chapter and hasattr(type(self.reader), "resolve_entity_uid") else {}),
        )
        m = res.get("match")
        if m:
            return m["uid"], None
        cands = res.get("candidates") or []
        if not cands:
            return None, f"图中找不到「{ref}」——新实体请先 add_entity；已有实体请换更准确的名字"
        listing = "; ".join(
            f'{c.get("name")}[uid:{c.get("uid")}] {(c.get("summary") or "")[:24]}'
            for c in cands[:5])
        return None, f"「{ref}」不唯一，请用更准确的名字或直接传候选 uid：{listing}"

    def _redirect_uid(self, family, uid, world_id, **kwargs):
        """Use the reader's scoped redirect port when registered."""
        resolve = getattr(type(self.reader), f"resolve_{family}_uid", None)
        if uid and resolve is not None:
            return resolve(self.reader, uid, novel_id=self.novel_id, world_id=world_id, **kwargs)
        return uid

    def _uid(self, ref, world_id=None, *, chapter=None):
        """
            Resolve a surface reference and raise ``ValueError`` when it cannot be resolved safely.

            Args:
                ref (str): Entity name, alias, or UID. Example: ``"林弦"`` from the current
                    chapter's inventory.

            Returns:
                str: Resolved UID. If the chapter ledger maps 林弦 to ``"entity-42"``,
                ``_uid("林弦")`` returns that value.

            Raises:
                ValueError: If ``resolve_ref`` returns a not-found or ambiguity message.

            Example:
                ``uid = layer._uid("林弦")`` supplies the UID passed to the underlying graph
                writer after the model used a human-readable entity name.
        """
        uid, err = self.resolve_ref(
            ref, self._world(world_id), **({"chapter": chapter} if chapter else {}),
        )
        if err or uid is None:
            raise ValueError(err or "无法确认实体身份；请指定已存在的规范名或 uid")
        return uid

    def _fill_chapters(self, properties, *, world_id=None):
        """
            Copy property entries, default their narrative start, and translate explicit slot decisions.

            Args:
                properties (Iterable[Mapping[str, Any]] | None): Property entries from a
                    model-facing write. Example:
                    ``[{"requested_key": "常驻地", "values": ["旧城"], "resolution_action": "keep_distinct"}]``.
                world_id: World for interpreting relative property timing.

            Returns:
                list[dict[str, Any]]: New property mappings. The example gets
                ``valid_from`` set to the layer's current chapter and ``create_new=True``;
                the original input mappings are not modified.

            Example:
                ``filled = layer._fill_chapters(properties)`` adds chapter 12's automatic
                narrative boundary before the writer persists 林弦's location version.
        """
        out = []
        for p in properties or []:
            p = dict(p)
            if p.get("property_uid"):
                p["property_uid"] = self._redirect_uid("property", p["property_uid"], self._world(world_id))
            if not p.get("valid_from"):
                p["valid_from"] = self.current_chapter
            if p.get("resolution_action") == "keep_distinct":
                p["create_new"] = True
            placement = p.pop("placement", None)
            if placement is not None:
                p.update(self._story_options(
                    self._world(world_id), placement, story_from=p.get("story_from"),
                ))
            out.append(p)
        return out

    # ---- write result handling -------------------------------------------

    def _collect(self, result):
        """
            Move mutation change records and property outcomes into chapter-local ledgers.

            Args:
                result (Any): Writer return value. Example:
                    ``{"ok": True, "changes": [entity_created], "data": {"uid": "entity-42", "property_outcomes": [{"status": "updated", "requested_key": "常驻地", "property_uid": "prop-17"}]}}``.

            Returns:
                Any: For a mapping, returns a shallow copy without ``changes`` while
                preserving other keys. The example returns
                ``{"ok": True, "data": {"uid": "entity-42", "property_outcomes": [{"status": "updated", "requested_key": "常驻地", "property_uid": "prop-17"}]}}``;
                the change record and enriched property outcome are also appended to this
                layer's chapter ledgers. Non-mapping values are returned unchanged.

            Example:
                ``tool_result = layer._collect(writer_result)`` keeps the model-facing tool
                response compact while retaining chapter-12 evidence for the coverage gate.
        """
        if isinstance(result, dict):
            target = self._collect_target if self._collect_target is not None else self.chapter_changes
            target.extend(result.get("changes") or [])
            data = result.get("data") or {}
            for item in data.get("property_outcomes") or []:
                self.chapter_property_outcomes.append({
                    **dict(item),
                    "uid": data.get("uid", ""),
                })
            return {k: v for k, v in result.items() if k != "changes"}
        return result

    def drain_changes(self):
        """
            Consume the current chapter's change buffer and fold its names into the persistent ledger.

            The property-outcome buffer is cleared at the same time. Later chapter calls
            resolve names created or renamed in this chapter without re-reading them first.

            Returns:
                list[Any]: Change records in insertion order, then resets
                ``chapter_changes`` and ``chapter_property_outcomes``. For example, after
                chapter 12 it may return the ``EntityCreated`` for 林弦 and the
                ``EdgeCreated`` linking her to the key-discovery event.

            Example:
                ``changes = layer.drain_changes()`` finalizes chapter evidence; its entity
                names are folded into ``layer.ledger`` for chapter 13.
        """
        changes, self.chapter_changes = self.chapter_changes, []
        self.chapter_property_outcomes = []
        self.ledger.update(ledger_from_changes(changes))
        return changes

    def ensure_world(self, label="", description=""):
        """
            Ensure every active public world exists for this novel and report those created now.

            Public IDs such as ``W0`` are converted by the scope to tenant-safe storage IDs
            before the writer call.

            Args:
                label (str): Display label for a newly created primary world. Example:
                    ``"主世界"``.
                description (str): Description for a newly created primary world. Example:
                    ``"单线小说的默认世界"``.

            Returns:
                list[str]: Public IDs newly created by this call. If the ``tcjbf`` graph is
                missing ``W0``, it returns ``["W0"]``; when every active world already
                exists, it returns ``[]``.

            Example:
                ``created = layer.ensure_world(label="主世界", description="单线小说的默认世界")``
                provisions the chapter-12 scope before extraction tools run.
        """
        existing = {
            world["world_id"]
            for world in self.reader.list_worlds(novel_id=self.novel_id)
        }
        created = []
        for world_id in self.active_world_ids:
            if world_id not in existing:
                self.writer.create_world(
                    world_id,
                    label=label if world_id == self.primary_world_id else "",
                    description=description if world_id == self.primary_world_id else "",
                    novel_id=self.novel_id,
                )
                created.append(world_id)
        return created

    def _world(self, world_id=None):
        """
            Validate the requested world and inject the primary world when that is unambiguous.

            Args:
                world_id (str | None): Model-supplied public world ID. If implicit
                    primary selection is enabled, omission always selects the primary.

            Returns:
                str: Valid active public world ID. With a single active ``W0`` scope,
                ``_world(None)`` returns ``"W0"``; an inactive ID is rejected by the scope.

            Example:
                ``world_id = layer._world("W0")`` validates the scope before a chapter-12
                relation write is sent to the graph writer.
        """
        if world_id is None and self._default_to_primary:
            world_id = self.primary_world_id
        return self.scope.require_active(world_id)

    def _capture_story_frontier(self, chapter_id: str) -> None:
        """Capture the story frontier of each active world before chapter writes.

        Args:
            chapter_id: Chapter to use as the default reveal timestamp.

        Raises:
            ValueError: The reader cannot resolve the novel scope.
        """
        self._chapter_story_ranks = {
            world["world_id"]: world.get("story_counter") or 0
            for world in self.reader.list_worlds(novel_id=self.novel_id)
            if world["world_id"] in self.active_world_ids
        }
        self.current_chapter = chapter_id

    def _story_options(self, world_id, placement, **legacy):
        """Translate model placement into a typed, scoped Writer argument.

        Args:
            world_id: Validated local world ID.
            placement: Optional model placement object.
            **legacy: Existing story parameters passed through when provided.

        Returns:
            Keyword arguments for the Writer call, including the frozen chapter
            frontier when the model requests a past placement without a scene rank.

        Raises:
            ValueError: Placement conflicts with an explicit old-style parameter
                or requires a chapter frontier that has not been captured.
        """
        if placement is None:
            return legacy
        if any(value is not None and value != "" for value in legacy.values()):
            raise ValueError("placement cannot be combined with other story time arguments")
        past = placement.get("past", False)
        upper = placement.get("scene_rank")
        if upper is not None and not past:
            raise ValueError("scene_rank requires past=true")
        if upper is None and past and "before" not in placement:
            upper = self._chapter_story_ranks.get(world_id)
            if upper is None:
                raise ValueError("past placement requires a scene_rank or an active chapter frontier")
        return {
            "placement": StoryPlacement(
                after=StoryAnchor(**placement["after"]) if "after" in placement else None,
                before=StoryAnchor(**placement["before"]) if "before" in placement else None,
                past=past,
                fallback_upper_rank=upper,
            ),
        }

    def _add_fact(self, source, target, relation, role="", description="", valid_from="",
                  world_id=None, anchor_event_uid="", anchor_position="", placement=None,
                  reading=None, atypical_reason=""):
        """Resolve a fact's endpoints and collect the scoped Writer's result."""
        world = self._world(world_id)
        story = self._story_options(
            world, placement, anchor_event_uid=anchor_event_uid, anchor_position=anchor_position,
        )
        return self._collect(self.writer.add_fact(
            self._uid(source, world), self._uid(target, world), relation, role=role, atypical_reason=atypical_reason or "",
            description=description, valid_from=valid_from or self.current_chapter,
            novel_id=self.novel_id, world_id=world, reading=reading, **story,
        ))

    def _end_fact(self, fact_uid, valid_until="", story_until="", reason="",
                  world_id=None, placement=None):
        """Close a scoped fact and retain the Writer's reveal and story bounds."""
        world = self._world(world_id)
        story = self._story_options(world, placement, story_until=story_until)
        return self._collect(self.writer.invalidate_fact(
            self._redirect_uid("fact", fact_uid, world), valid_until=valid_until or self.current_chapter,
            reason=reason, novel_id=self.novel_id, world_id=world, **story,
        ))

    def _update_fact(self, fact_uid: str, role: str | None = None,
                     description: str | None = None, world_id: str | None = None) -> dict:
        """Record newly revealed metadata on a fact within this chapter transaction.

        Returns:
            The Writer outcome, with any emitted change added to the chapter log.

        Raises:
            ValueError: If the world is unavailable, the fact is outside that
                world, or the call does not identify a field to update.
        """
        world = self._world(world_id)
        if role is None and description is None:
            raise ValueError("update_fact requires role or description")
        return self._collect(self.writer.update_fact(
            self._redirect_uid("fact", fact_uid, world),
            role=role, description=description, revealed_at=self.current_chapter,
            novel_id=self.novel_id, world_id=world,
        ))

    def _create_event(self, name, summary="", participants=None, valid_from="", valid_until="",
                      world_id=None, anchor_event_uid="", anchor_position="", placement=None):
        """Resolve participants and submit one scoped event write to the Writer."""
        world = self._world(world_id)
        story = self._story_options(
            world, placement, anchor_event_uid=anchor_event_uid, anchor_position=anchor_position,
        )
        return self._collect(self.writer.create_event(
            name, summary=summary,
            participants=[{
                "uid": self._uid(participant.get("name"), world),
                "role": participant.get("role", ""),
                "description": participant.get("description", ""),
            } for participant in participants or []],
            valid_from=valid_from or self.current_chapter, valid_until=valid_until,
            novel_id=self.novel_id, world_id=world, reveal_chapter=self.current_chapter, **story,
        ))

    def _property_end_request(self, item: dict, world_id: str) -> dict:
        """Translate an explicit property closure to the resolved world and chapter."""
        fields = dict(item)
        if fields.get("property_uid"):
            fields["property_uid"] = self._redirect_uid("property", fields["property_uid"], world_id)
        if fields.get("version_uid"):
            fields["version_uid"] = self._redirect_uid("version", fields["version_uid"], world_id)
        placement = fields.pop("placement", None)
        story_until = fields.pop("story_until", None)
        story = self._story_options(world_id, placement, story_until=story_until)
        fields["valid_until"] = fields.get("valid_until") or self.current_chapter
        fields.update({key: value for key, value in story.items() if value is not None})
        return fields

    def _end_property_version(self, target, property_uid, key, valid_until="",
                              world_id=None, story_until=None, placement=None, version_uid=None):
        """Close a property version at the requested story and reveal times."""
        world = self._world(world_id)
        return self._collect(self.writer.update_entity(
            self._uid(target, world), invalidate_properties=[self._property_end_request({
                "property_uid": property_uid, "key": key,
                "valid_until": valid_until, "story_until": story_until,
                "placement": placement, **({"version_uid": version_uid} if version_uid else {}),
            }, world)], novel_id=self.novel_id, world_id=world,
        ))

    def _update_event(self, target, summary=None, set_properties=None,
                      invalidate_properties=None, valid_until=None, world_id=None,
                      story_until=None, placement=None, end_story=False, name=None):
        """Update an event, optionally recording where it ends on both axes."""
        world = self._world(world_id)
        story = self._story_options(world, placement, story_until=story_until)
        closing = end_story or story_until is not None or placement is not None
        end_options = {"end_story": True, **story} if closing else {}
        return self._collect(self.writer.update_event(
            self._uid(target, world), set_properties=self._fill_chapters(set_properties, world_id=world),
            invalidate_properties=[self._property_end_request(item, world)
                                   for item in invalidate_properties or []],
            summary=summary, name=name,
            valid_until=(valid_until or self.current_chapter) if closing else valid_until,
            novel_id=self.novel_id, world_id=world, reveal_chapter=self.current_chapter,
            **end_options,
        ))

    # ---- registration ----------------------------------------------------

    def _list_worlds(self) -> dict:
        """Return the scoped world's IDs and labels for an Agent tool call.

        Returns:
            The primary public ID and the registered worlds the current tool
            scope may select. Reading this inventory has no graph effect.
        """
        return {
            "primary_world_id": self.primary_world_id,
            "worlds": [
                {"world_id": world["world_id"], "label": world.get("label", "")}
                for world in self.reader.list_worlds(novel_id=self.novel_id)
                if world["world_id"] in self.active_world_ids
            ],
        }

    def _get_edge(self, fact_uid: str, world_id: str | None = None) -> dict | None:
        """Read one edge, including ended edges, inside the selected world.

        Args:
            fact_uid: Relationship UID returned by an earlier graph read.
            world_id: Active local world. Required for a multi-world scope.

        Returns:
            The edge with a local world ID, or ``None`` when outside scope or absent.

        Raises:
            ValueError: The requested world is missing or outside the active scope.
        """
        world = self._world(world_id)
        edge = self.reader.get_edge(self._redirect_uid("fact", fact_uid, world), novel_id=self.novel_id)
        if edge is None or edge["world_id"] not in (world, self.scope.storage_world(world)):
            return None
        return {**edge, "world_id": world}

    def _window(self, entity: str, from_rank: int, to_rank: int,
                world_id: str | None = None, chapter: str | None = None) -> dict:
        """Read one entity's changes in a scoped half-open story-time interval.

        Args:
            entity: Entity name, alias, or UID accepted by ``_uid``.
            from_rank: Inclusive lower story rank. It must be non-negative.
            to_rank: Exclusive upper story rank, greater than ``from_rank``.
            world_id: Active public world ID, required when several worlds are active.
            chapter: Optional inclusive evidence cutoff for the returned changes.

        Returns:
            The reader's entity, window bounds, relationship occurrences, property
            changes, and label changes.

        Raises:
            ValueError: If the rank bounds are invalid or the entity/world cannot be
                resolved safely.
        """
        if type(from_rank) is not int or from_rank < 0:
            raise ValueError("from_rank must be a non-negative integer")
        if type(to_rank) is not int or to_rank <= from_rank:
            raise ValueError("to_rank must be an integer greater than from_rank")
        world = self._world(world_id)
        result = self.reader.window(
            self._uid(entity, world_id, chapter=chapter),
            from_rank=from_rank,
            to_rank=to_rank,
            novel_id=self.novel_id,
            world_id=world,
            **({"chapter": normalize_chapter(chapter)} if chapter is not None else {}),
        )
        return {**result, "world_id": world}

    def _register_all(self):
        """
            Register the graph read/write capabilities and their risk/effect policies.

            Returns:
                None: Adds bindings such as ``memory.graph.search`` / ``search`` with a
                read-only low-risk policy and ``memory.graph.entity.add`` / ``add_entity``
                with a graph-write policy to ``self.capabilities``.

            Example:
                ``layer._register_all()`` runs during construction; the MemoryAgent then
                exposes the registered tools through its AgentProfile.
        """
        r, w = self.reader, self.writer
        novel_id = self.novel_id
        reg = self.capabilities
        read_world_hint = (
            "省略时查主世界，查其他可读世界时填 world_id"
            if self._default_to_primary else "本章多世界时必填"
        )

        def bind(capability_id, name, description, input_schema, handler, *,
                 effects, risk, reversibility):
            """
                Register one graph tool definition, handler, and authorization policy.

                Args:
                    capability_id (str): Stable policy identity. Example:
                        ``"memory.graph.search"``.
                    name (str): Model-visible tool name. Example: ``"search"``.
                    description (str): User/model-facing description, such as searching before
                        creating a chapter entity.
                    input_schema (dict[str, Any]): JSON Schema for root arguments. Example:
                        ``{"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}``.
                    handler (Callable[..., Any]): Operation receiving validated arguments. For
                        search, it delegates to the scoped reader with ``novel_id`` and primary
                        ``world_id`` bound by this layer.
                    effects (Iterable[str]): Declared effects. Example: ``{"read"}`` for search
                        or ``{"write"}`` for entity creation.
                    risk (str): Default risk label; search uses ``"low"``.
                    reversibility (str): Effect reversibility; search uses ``"not_applicable"``.

                Returns:
                    None: Registers a ``ToolBinding`` in the capability registry.

                Example:
                    During ``_register_all``, ``bind("memory.graph.search", "search", "Search entities before chapter writes", {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}, lambda query: r.search(query, novel_id=self.novel_id, world_id=self.primary_world_id), effects={"read"}, risk="low", reversibility="not_applicable")``
                    exposes novel-scoped search to the chapter extraction profile.
            """
            if "write" in effects:
                cognitive = name not in {"update_fact", "update_fact_metadata", "retract"}
                fields = assertion_schema(cognitive=cognitive, ending=name in {"end_fact", "end_property_version"})
                if not self.sentence_evidence:
                    fields.pop("evidence")
                input_schema["properties"].update(fields)
                input_schema.setdefault("required", []).extend(
                    (["evidence"] if self.sentence_evidence else []) + (["status"] if cognitive else []))
                handler = self._evidenced_handler(name, handler)
            elif name not in {"read_originals", "read_chapter_text", "list_worlds"} and (name != "search" or self.sentence_evidence):
                description += " 返回认知状态时，claimed 表示角色说法，inferred 表示推断。按现有章节时间定位并读取正文核对。"
                original_read = handler
                def read_with_originals(_handler=original_read, **arguments):
                    value = _handler(**arguments)
                    if self.evidence_enricher is None:
                        return value
                    return self.evidence_enricher.enrich(
                        value, arguments.get("world_id") or self.primary_world_id, chapter=arguments.get("chapter")
                    )
                handler = read_with_originals
            reg.register(ToolBinding(
                capability_id=capability_id,
                definition=ToolDefinition(
                    name=name,
                    description=description,
                    input_schema=input_schema,
                ),
                handler=handler,
                policy=ToolPolicy(
                    possible_effects=frozenset(effects),
                    resource_domains=frozenset({"graph_memory"}),
                    default_risk=risk,
                    reversibility=reversibility,
                ),
                provider="graph_memory",
            ))

        # ── read (zero-LLM Cypher; entity ref = name or uid) ──
        if self.sentence_evidence:
            def read_originals(chapter, sentences, context=0):
                if self.evidence_enricher is None:
                    raise ValueError("原文读取端口尚未配置；请由宿主绑定小说工作区")
                return self.evidence_enricher.read_originals(chapter, sentences, context)

            bind("memory.graph.originals.read", "read_originals",
                 "按 chapter 和 sentences 编号读完整原句；context=0/1/2 可取前后上下文。先据原句判断，勿从转述补造依据。",
                 {"type": "object", "properties": {"chapter": {"type": "integer", "minimum": 1},
                  "sentences": {"type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 1},
                  "context": {"type": "integer", "minimum": 0, "maximum": 2}}, "required": ["chapter", "sentences"]},
                 read_originals, effects={"read"}, risk="low", reversibility="not_applicable")
        else:
            def read_chapter_text(chapter, start=0, limit=6000):
                if type(chapter) is not int or chapter < 1 or type(start) is not int or start < 0 \
                        or type(limit) is not int or not 1 <= limit <= 12000:
                    raise ValueError("chapter、start 或 limit 超出正文读取范围")
                if self.read_chapter_body is None:
                    raise ValueError("未绑定小说正文读取端口")
                text = self.read_chapter_body(chapter)
                return {"chapter": chapter, "start": start, "end": min(start + limit, len(text)),
                        "total_chars": len(text), "text": text[start:start + limit]}

            bind("memory.graph.originals.read", "read_chapter_text",
                 "读取小说章节正文的字符片段，可按 end 翻页。chapter 来自已有的章节时间信息。",
                 {"type": "object", "properties": {"chapter": {"type": "integer", "minimum": 1},
                  "start": {"type": "integer", "minimum": 0},
                  "limit": {"type": "integer", "minimum": 1, "maximum": 12000}}, "required": ["chapter"]},
                 read_chapter_text, effects={"read"}, risk="low", reversibility="not_applicable")
        bind(
            "memory.graph.search", "search",
            "按名称、别名和语义搜索实体。多个 UID 精确同名时 match 为空，"
            "所有同名 UID 放在 candidates 前面。写入前用上下文确认目标 UID。",
            {"type": "object", "properties": {
                "query": {"type": "string", "description": "搜索文本（角色名、势力名等）"},
                "type": {"type": "string", "enum": ENTITY_TYPES, "description": "可选：限定实体类型"},
                "limit": {"type": "integer", "description": "候选上限，默认 10"},
                "world_id": {"type": "string", "description": "可选：选择世界进行搜索投影，默认主世界"},
            }, "required": ["query"]},
            handler=lambda query, type=None, limit=10, world_id=None: r.search(
                query,
                type=type,
                limit=limit,
                novel_id=novel_id,
                world_id=self._world(world_id) if world_id is not None else self.primary_world_id,
            ),
            effects={"read"}, risk="low", reversibility="not_applicable",
        )
        bind(
            "memory.graph.worlds.list", "list_worlds",
            "列出可读取的世界 ID 和名称。查主世界可省略 world_id。"
            if self._default_to_primary else
            "列出这次任务可选择的世界 ID 和名称。之后在每个状态读写工具上填写对应的 world_id。",
            {"type": "object", "properties": {}, "additionalProperties": False},
            handler=self._list_worlds,
            effects={"read"}, risk="low", reversibility="not_applicable",
        )
        bind(
            "memory.graph.recall", "recall",
            "取实体快照。只传 chapter 查看该章状态，只传 anchor_rank 查看故事时点。"
            "同时传入两者时，以截至该章已揭示的证据重建该故事时点，尚未揭示的结束不影响快照。",
            {"type": "object", "properties": {
                "entity": {"type": "string", "description": "实体名字或 uid"},
                "world_id": {"type": "string", "description": f"状态所属世界。{read_world_hint}"},
                "chapter": {"type": "string", "pattern": r"^ch\.[0-9]+$", "description": "叙述章号，例如 ch.20。与 anchor_rank 合用时是证据截止章"},
                "anchor_rank": {"type": "integer", "minimum": 0, "description": "可选故事时点 rank"},
            }, "required": ["entity"]},
            handler=lambda entity, world_id=None, chapter=None, anchor_rank=None: r.recall(
                self._uid(entity, world_id, chapter=chapter),
                novel_id=novel_id,
                world_id=self._world(world_id),
                chapter=normalize_chapter(chapter) if chapter is not None else None,
                anchor_rank=anchor_rank,
            ),
            effects={"read"}, risk="low", reversibility="not_applicable",
        )
        bind(
            "memory.graph.window", "window",
            "读取一个实体在故事 rank 半开区间内的变化。返回关系增删、属性变更和标签变更。"
            "from_rank 包含，to_rank 不包含。chapter 可限制每次开始或结束的揭示章。"
            "需要回顾实体在一段故事时间内如何变化时使用，单点状态请使用 recall。",
            {"type": "object", "properties": {
                "entity": {"type": "string", "description": "实体名字、别名或 uid"},
                "from_rank": {"type": "integer", "minimum": 0,
                              "description": "故事 rank 下界，包含该值"},
                "to_rank": {"type": "integer", "minimum": 1,
                            "description": "故事 rank 上界，不包含该值"},
                "chapter": _CHAPTER_CUTOFF,
                "world_id": {"type": "string", "description": f"变化所属世界。{read_world_hint}"},
            }, "required": ["entity", "from_rank", "to_rank"]},
            handler=self._window,
            effects={"read"}, risk="low", reversibility="not_applicable",
        )
        bind(
            "memory.graph.edge.get", "get_edge",
            "按事实边 UID 核对端点、关系、章节和故事时间区间，可读取已结束的边。",
            {"type": "object", "properties": {
                "fact_uid": {"type": "string", "description": "事实边 UID"},
                "world_id": {"type": "string", "description": f"事实所属世界。{read_world_hint}"},
            }, "required": ["fact_uid"]},
            handler=self._get_edge,
            effects={"read"}, risk="low", reversibility="not_applicable",
        )
        bind(
            "memory.graph.property.list", "list_properties",
            "查看实体当前的属性槽：property_uid、canonical_key、active_aliases 和当前值。"
            "同名槽并存时返回 ambiguous 和 candidates，请按 property_uid 区分。"
            "**改属性前必须先调它**；若新名称可能等同于已有槽，只能提出候选并由你显式选择复用/改名/保持独立/暂缓。",
            {"type": "object", "properties": {
                "entity": {"type": "string", "description": "实体名字或 uid"},
                "world_id": {"type": "string", "description": f"状态所属世界。{read_world_hint}"},
            }, "required": ["entity"]},
            handler=lambda entity, world_id=None: r.list_properties(
                self._uid(entity, world_id),
                novel_id=novel_id,
                world_id=self._world(world_id),
            ),
            effects={"read"}, risk="low", reversibility="not_applicable",
        )
        bind(
            "memory.graph.property.history", "property_history",
            "看某个属性槽的历史版本（version_uid、值、生效 rank，以及起止各自的揭示章节）。"
            "只在需要判断某属性过去是什么时候用；平时改属性用 list_properties 就够。",
            {"type": "object", "properties": {
                "entity": {"type": "string", "description": "实体名字或 uid"},
                "property_uid": {"type": "string", "description": "优先使用 list_properties 返回的稳定属性 UID"},
                "key": {"type": "string", "description": "规范名或有效别名；省略则返回全部槽历史（较大）"},
                "world_id": {"type": "string", "description": f"状态所属世界。{read_world_hint}"},
            }, "required": ["entity"]},
            handler=lambda entity, property_uid="", key="", world_id=None: r.get_property_history(
                self._uid(entity, world_id),
                novel_id=novel_id,
                world_id=self._world(world_id),
                property_uid=property_uid,
                key=key,
            ),
            effects={"read"}, risk="low", reversibility="not_applicable",
        )
        bind(
            "memory.graph.trace", "trace",
            "取实体的历史时间线（属性开始与结束、边创建与失效）。判断身份沿革时用。",
            {"type": "object", "properties": {
                "entity": {"type": "string", "description": "实体名字或 uid"},
                "property_uid": {"type": "string", "description": "可选：限定稳定属性 UID"},
                "prop_key": {"type": "string", "description": "可选：限定某属性，如「境界」"},
                "world_id": {"type": "string", "description": f"历史所属世界。{read_world_hint}"},
            }, "required": ["entity"]},
            handler=lambda entity, property_uid="", prop_key=None, world_id=None: r.trace(
                self._uid(entity, world_id),
                prop_key=prop_key,
                property_uid=property_uid,
                novel_id=novel_id,
                world_id=self._world(world_id),
            ),
            effects={"read"}, risk="low", reversibility="not_applicable",
        )
        bind(
            "memory.graph.explore", "explore",
            "从某实体做 BFS 图探索。chapter 限定已知信息，anchor_rank 指定故事时点。两个都传时查看截至该章已揭示的历史关系和名称。",
            {"type": "object", "properties": {
                "entity": {"type": "string", "description": "起点实体名字或 uid"},
                "hops": {"type": "integer", "description": "BFS 跳数，默认 2"},
                "filters": {"type": "array", "items": {"type": "string", "enum": RELATION_TYPES},
                            "description": "只遍历这些关系类型"},
                "limit": {"type": "integer", "minimum": 1, "description": "返回的邻居上限，默认 20"},
                "chapter": _CHAPTER_CUTOFF,
                "anchor_rank": {"type": "integer", "minimum": 0, "description": "故事快照 rank"},
                "world_id": {"type": "string", "description": f"关系所属世界。{read_world_hint}"},
            }, "required": ["entity"]},
            handler=lambda entity, hops=2, world_id=None, filters=None, limit=20, chapter=None, anchor_rank=None: r.explore(
                self._uid(entity, world_id, chapter=chapter),
                hops=hops,
                filters=filters,
                limit=limit,
                novel_id=novel_id,
                world_id=self._world(world_id),
                **({"chapter": normalize_chapter(chapter)} if chapter is not None else {}),
                **({"anchor_rank": anchor_rank} if anchor_rank is not None else {}),
            ),
            effects={"read"}, risk="low", reversibility="not_applicable",
        )

        # ── write (deterministic; names resolved to uids; changes siphoned) ──
        bind("memory.graph.retract", "retract", "撤回本章本次 change_id；历史内容走纠错流程，被其他写入引用时先处理引用方。",
             {"type": "object", "properties": {"change_id": {"type": "string"}}, "required": ["change_id"]},
             handler=lambda change_id: None, effects={"write"}, risk="medium", reversibility="compensatable")
        bind("memory.graph.fact.update", "update_fact", "只改说明文字和 evidence；不能改变两端、关系类型、role 或认知字段。认知错误请 retract 后重建。",
             {"type": "object", "additionalProperties": False, "properties": {
                 "fact_uid": {"type": "string"}, "description": {"type": "string"}},
              "required": ["fact_uid", "description"]},
             handler=lambda fact_uid, description: self._collect(w.update_fact_text(fact_uid, description, novel_id=novel_id)),
             effects={"write"}, risk="medium", reversibility="compensatable")
        bind(
            "memory.graph.entity.add", "add_entity",
            "创建新实体。创建前务必先 search 确认不存在。summary 写清身份（供身份账本）。",
            {"type": "object", "properties": {
                "name": {"type": "string", "description": "实体名称（用文本里的主要称呼）"},
                "type": {"type": "string", "enum": ENTITY_TYPES},
                "aliases": {"type": "array", "items": {"type": "string"},
                            "description": "别名/其它称呼（面具女、方老魔…）"},
                "properties": {"type": "array", "items": {"type": "object", "properties": {
                    "key": {"type": "string"}, "values": {"type": "array", "items": {"type": "string"}},
                    "valid_from": {"type": "string"}, **_PROPERTY_START}},
                    "description": "固有属性，如 [{key:境界, values:[练气期]}]（valid_from 可省，默认本章）"},
                "summary": {"type": "string", "description": "一句话身份描述"},
                "world_id": {"type": "string", "description": "初始属性所属世界；本章多世界时必填"},
            }, "required": ["name", "type"]},
            handler=lambda name, type, aliases=None, properties=None, summary="", world_id=None: self._collect(
                w.add_entity(name, type, aliases=aliases,
                             properties=self._fill_chapters(properties, world_id=world_id),
                             summary=summary, novel_id=novel_id,
                             world_id=self._world(world_id), reveal_chapter=self.current_chapter)),
            effects={"write"}, risk="medium", reversibility="compensatable",
        )
        bind(
            "memory.graph.entity.update", "update_entity",
            "更新已有实体。属性写入必须带显式槽决策：reuse_existing/rename_canonical/keep_distinct/defer；"
            "复用或改名时传 list_properties 返回的 property_uid，新建独立槽时用 keep_distinct。"
            "每项属性可用 story_from 或 placement 定位历史版本，顺叙时省略两者。",
            {"type": "object", "properties": {
                "target": {"type": "string", "description": "要更新的实体名字或 uid"},
                "add_aliases": {"type": "array", "items": {"type": "string"},
                                "description": "本章新出现的称呼（新表面形→沉淀为 alias）"},
                "set_properties": {"type": "array", "items": {"type": "object", "properties": {
                    "key": {"type": "string"}, "values": {"type": "array", "items": {"type": "string"}},
                    "property_uid": {"type": "string", "description": "复用/改名时必填的稳定槽 UID"},
                    "resolution_action": {"type": "string", "enum": [
                        "reuse_existing", "rename_canonical", "keep_distinct", "defer"
                    ]},
                    "keep_old_as_alias": {"type": "boolean"},
                    "valid_from": {"type": "string"}, **_PROPERTY_START},
                    "required": ["key", "values", "resolution_action"]}},
                "summary": {"type": "string", "description": "新 summary（含身份揭示叙述）"},
                "world_id": {"type": "string", "description": "属性变化所属世界；本章多世界时必填"},
            }, "required": ["target"]},
            handler=lambda target, add_aliases=None, set_properties=None, summary=None, world_id=None: self._collect(
                w.update_entity(self._uid(target, world_id), add_aliases=add_aliases,
                                set_properties=self._fill_chapters(set_properties, world_id=world_id),
                                summary=summary, novel_id=novel_id,
                                world_id=self._world(world_id), reveal_chapter=self.current_chapter)),
            effects={"write"}, risk="medium", reversibility="compensatable",
        )
        anchor_properties = {
            "placement": _STORY_PLACEMENT_SCHEMA,
            "anchor_event_uid": {"type": "string", "description": "单事件起点简写，与 anchor_position 一起用；使用 placement 时省略"},
            "anchor_position": {"type": "string", "enum": ["before", "after"], "description": "相对上述事件起点的方向"},
        }
        bind(
            "memory.graph.fact.add", "add_fact",
            "在两个已有实体之间建关系边。source/target 用实体名字（harness 自动转 uid）。"
            "relation 必须选一个有确切语义的类型；RELATED_TO 是最后手段，只在其余 17 种"
            "全都不成立时才用，且必须在 description 里写清这条边到底是什么关系。",
            {"type": "object", "properties": {
                "source": {"type": "string", "description": "源实体名字（或 uid）"},
                "target": {"type": "string", "description": "目标实体名字（或 uid）"},
                "relation": {
                    "type": "string", "enum": RELATION_TYPES,
                    "description": "关系类型；方向读作 <source> 关系 <target>。"
                                   "RELATED_TO 无方向语义、无法被校验，仅作兜底。",
                },
                "atypical_reason": {"type": "string", "maxLength": 500, "description": "仅确认非常规类型组合时填写原文依据。普通写入省略，收到提醒后核对再决定。"},
                "role": {"type": "string", "description": "角色，如「大弟子」"},
                "description": {"type": "string"},
                "valid_from": {"type": "string", "description": "可省，默认本章"},
                "world_id": {"type": "string", "description": "关系所属世界；本章多世界时必填"},
                **anchor_properties,
            }, "required": ["source", "target", "relation"]},
            handler=self._add_fact,
            effects={"write"}, risk="medium", reversibility="compensatable",
        )
        bind(
            "memory.graph.fact.metadata.update", "update_fact_metadata",
            "给同一条已有关系补充本章揭示的角色或描述，保留边 UID、端点、类型和生效区间。"
            "省略的字段保留原值，空字符串明确清空；至少提供一个字段。关系结束用 end_fact。",
            {"type": "object", "properties": {
                "fact_uid": {"type": "string", "description": "从 recall 或 get_edge 核对的事实边 UID"},
                "role": {"type": "string", "description": "本章揭示的角色，省略则保留"},
                "description": {"type": "string", "description": "本章已证实的关系描述，省略则保留"},
                "world_id": {"type": "string", "description": "事实所属世界；本章多世界时必填"},
            }, "required": ["fact_uid"], "additionalProperties": False},
            handler=self._update_fact,
            effects={"write"}, risk="medium", reversibility="compensatable",
        )
        bind(
            "memory.graph.fact.end", "end_fact",
            "结束一条当前有效关系，保留历史。fact_uid 来自 recall、trace 或 get_edge。",
            {"type": "object", "properties": {
                "fact_uid": {"type": "string", "description": "要结束的关系 uid"},
                "valid_until": {"type": "string", "description": "揭示时间；默认当前章"},
                "story_until": {"type": "string", "description": "可选的精确故事终点 rank；使用 placement 时省略"},
                "placement": _STORY_PLACEMENT_SCHEMA,
                "reason": {"type": "string", "description": "正文中关系结束的原因"},
                "world_id": {"type": "string", "description": "关系所属世界；本章多世界时必填"},
            }, "required": ["fact_uid"]},
            handler=self._end_fact,
            effects={"write"}, risk="medium", reversibility="compensatable",
        )
        bind(
            "memory.graph.property.end", "end_property_version",
            "结束属性版本并保留历史。默认关闭当前故事版本，顺叙可省略故事终点。指定历史版本时传 version_uid，"
            "并用 story_until 或 placement 指定终点，两者选一。历史终点不能晚于后继版本的起点。"
            "valid_until 记录结束的揭示章，默认本章。",
            {"type": "object", "properties": {
                "target": {"type": "string", "description": "实体名字或 uid"},
                "property_uid": {"type": "string", "description": "list_properties 返回的稳定属性 UID"},
                "key": {"type": "string", "description": "要关闭的属性规范名"},
                **_PROPERTY_END,
                "world_id": {"type": "string", "description": "属性所属世界；多世界时必填"},
            }, "required": ["target", "property_uid", "key"]},
            handler=self._end_property_version,
            effects={"write"}, risk="medium", reversibility="compensatable",
        )
        bind(
            "memory.graph.event.create", "create_event",
            "创建事件并连接从起点开始的参与者，其参与起点继承事件的故事坐标。participants 的 name 用实体名字。",
            {"type": "object", "properties": {
                "name": {"type": "string"},
                "summary": {"type": "string"},
                "participants": {"type": "array", "items": {"type": "object", "properties": {
                    "name": {"type": "string", "description": "参与实体名字（或 uid）"},
                    "role": {"type": "string"}, "description": {"type": "string"}}}},
                "valid_from": {"type": "string", "description": "可省，默认本章"},
                "valid_until": {"type": "string"},
                "world_id": {"type": "string", "description": "事件所属世界；本章多世界时必填"},
                **anchor_properties,
            }, "required": ["name"]},
            handler=self._create_event,
            effects={"write"}, risk="medium", reversibility="compensatable",
        )
        bind(
            "memory.graph.event.update", "update_event",
            "更新已有事件的名称、摘要、属性或结束时间。改名保留 uid；顺叙结束用 end_story=true，"
            "有明确故事终点时用 story_until 或 placement，两者选一。结束的揭示章默认本章。",
            {"type": "object", "properties": {
                "target": {"type": "string", "description": "事件名字或 uid"},
                "name": {"type": "string", "description": "新名称；保留事件 uid 和参与边"},
                "summary": {"type": "string"},
                "set_properties": {"type": "array", "items": {"type": "object", "properties": {
                    "key": {"type": "string"}, "values": {"type": "array", "items": {"type": "string"}},
                    "property_uid": {"type": "string"},
                    "resolution_action": {"type": "string", "enum": [
                        "reuse_existing", "rename_canonical", "keep_distinct", "defer"
                    ]},
                    "keep_old_as_alias": {"type": "boolean"},
                    "valid_from": {"type": "string"}, **_PROPERTY_START},
                    "required": ["key", "values", "resolution_action"]}},
                "invalidate_properties": {"type": "array", "items": {"type": "object", "properties": {
                    "property_uid": {"type": "string"},
                    "key": {"type": "string"}, **_PROPERTY_END},
                    "required": ["property_uid", "key"]}},
                "valid_until": {"type": "string", "description": "叙述轴终点。记录故事结束时默认当前揭示章"},
                "story_until": {"type": "integer", "minimum": 0, "description": "精确的故事结束 rank；使用 placement 时省略"},
                "placement": _STORY_PLACEMENT_SCHEMA,
                "end_story": {"type": "boolean", "description": "顺叙结束事件并分配下一个故事 rank；有精确 rank 或 placement 时可省略"},
                "world_id": {"type": "string", "description": "事件所属世界；多世界时必填"},
            }, "required": ["target"]},
            handler=self._update_event,
            effects={"write"}, risk="medium", reversibility="compensatable",
        )


def changes_to_dicts(changes):
    """
        Convert change dataclasses to plain dictionaries for reports and inspection.

        Args:
            changes (Iterable[Any]): Graph change records or already-plain values. For
                example, ``chapter_12_changes`` contains the ``EntityCreated`` record
                for 林弦 and the relation changes from that extraction.

        Returns:
            list[Any]: A new ordered list where dataclass items are converted with
            ``dataclasses.asdict`` and non-dataclass items are passed through. A record
            converted from the chapter-12 batch is a plain mapping containing all of
            that record's dataclass fields, including its UID, name, world, and chapter.

        Example:
            ``report_changes = changes_to_dicts(chapter_12_changes)`` produces JSON-ready
            change details for a run report without changing the original records.
    """
    return [asdict(c) if is_dataclass(c) and not isinstance(c, type) else c for c in changes]
