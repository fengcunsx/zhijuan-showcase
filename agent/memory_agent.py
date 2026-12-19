"""MemoryAgent — structured chapter extraction over the shared ReAct engine.

An instance of ReactAgent configured for chapter extraction (doc/memory-agent-design.md
§13). Adds three extract-specific pieces on top of the graph tool layer:

- system prompt: the form-C workflow (inventory → search-judge-write → self-check).
- record_inventory tool: seeds the coverage checklist into agent.state["pending"].
- coverage gate (terminate_hook): the layered resolver — for each pending item,
  resolve via (this chapter's changes ∪ persistent ledger) then search()/edges_between
  fallback; unresolved items prompt once, then remain in the chapter audit.

The public boundary is ``invoke(AgentInvocation) -> AgentResult``.  The chapter
text is the invocation's user message and ``metadata.chapter_id`` identifies the
chapter.  Graph changes, coverage diagnostics, cure results, and window state are
returned in ``AgentResult.output``.
"""
import asyncio
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

from agent.agent_types import AgentError, AgentInvocation, AgentResult
from agent.chapter_memory_context import submit_wiki_changes_binding
from agent.chapter_log import changes_by_world, render_chapter_log
from agent.chapter_window import (
    ChapterWindow,
    ChapterWindowItem,
    ChapterWindowPolicy,
    WindowMessage,
)
from agent.llm import PRO
from agent.model import Message, ModelGateway, Usage
from graphMemory import config
from graphMemory.scope import storage_world_id
from graphMemory.extraction import ChapterCognition, ChapterEvidence, assertion_schema
from workspace.sentence_evidence import segment_chapter
from graphMemory.maintenance import CollisionRepairPort
from agent.tools import (
    AgentProfile,
    ToolBinding,
    ToolDefinition,
    ToolPolicy,
)
from agent.react_agent import ReactAgent
from agent.hooks import Directive, HookCtx
from agent.graph_tools import GraphToolLayer, ENTITY_TYPES, RELATION_TYPES
from agent.memory_collision import (
    COLLISION_DEFERRED,
    COLLISION_NONMATCH,
    COLLISION_PENDING,
    COLLISION_RESOLVED,
    CollisionCandidate,
    alias_name,
    candidate_from_state,
    change_kind,
    field_value,
    identity_surfaces,
)
from agent.inventory import InventoryController, InventoryMode
from agent.extraction_audit import assertion_label, extraction_diagnostics, orphan_entities
from agent.evidence_ports import EvidenceEnricher, OriginalEvidence, ReviewReceiptStore
from agent.extraction_review import (WRITING_RULES, CurrentEvidence, ExtractionReviews,
                                    MemoryReviewReceipts, ReviewLifecycle)


# EVAL-002 (2026-08-07): measured on tcjbf30 ch.1-23, 3 repeats per condition.
# raw_text_k=0 matched raw_text_k=5 on every quality dimension well inside the
# 8-16 point run-to-run noise band, while using 27% fewer prompt tokens with
# non-overlapping token ranges. The entity log is the part of the window that
# earns its place; prior raw prose also degraded first-turn inventory planning.
# Set to a positive K to restore prior chapters' full text.
DEFAULT_RAW_TEXT_K = 0
DEFAULT_ENTITY_LOG_K = 15
DEFAULT_PINNED_TOKEN_CAP = 60_000

# Briefly raised to 50 after a traced chapter exhausted 30 on a re-plan loop. That
# bought nothing: with the loop fixed, a pathological chapter still ran the budget
# out, just twice as expensively (one chapter burned 1018s before failing at 50).
# Back to 30 until a trace explains what the loop actually is — raising a budget is
# not a fix for a chapter that does not terminate.
DEFAULT_MAX_ITERATIONS = 30
MEMORY_OUTPUT_LIMIT = 32768

EXTRACT_SYSTEM = """你是专职记忆抽取 agent。任务：把当前章节**已发生/已揭示**的实体与关系，准确写入知识图谱。
只抽取已发生的，不抽伏笔/未来计划。一个人物跨世界仍默认是同一个实体；属性、关系、事件必须归到发生的世界。

# 工作流（严格按此三步）
关系登记后按顺序编号 R1、R2……。若查图发现盘点错误，调用 revise_inventory 修正清单或说明撤回依据。清单修正不会修改图，仍需核实关系已落库。
1. 【盘点】先通读全章，调用一次 record_inventory 登记本章**应建节点的具名实体**（surface=文中称呼, type,
   alignment=new/existing；existing 必须给 existing_ref=uid 或规范名；事件只放 events，不放 entities）、
   关系（subj, rel, obj）、事件，以及**已有实体在本章发生的状态变化**（updates），并标出各项发生的 world_id。
   这是覆盖清单，该建的别漏、该改的也别漏；不该建的别登记（见下"建节点标准"）。
2. 【逐项落库】对清单逐项处理：
   - **先 search** 确认图里有没有——绝不未查就 add_entity（防重复）。判断是否同一实体时**优先比对行为/特征而非名称**。
   - 查无 → add_entity（type 正确，summary 写清身份）。
   - 查到已有实体、本章出现**新称呼/真名揭露** → update_entity(add_aliases=[新称呼])，让以后章节搜得到。
   - 查到已有实体、本章其**状态发生迁移**（职位/境界/所在地/生死…）→
     **先 list_properties** 看它现在有哪些属性 key——**绝不未查就写属性**，
     然后对候选槽作显式决定并 update_entity：
       reuse_existing（复用，传 property_uid）/ rename_canonical（规范名改名，传 property_uid）/
       keep_distinct（确认是独立新属性）/ defer（证据不足，暂缓）。
     **只改 summary 不算**，见下"状态变化怎么记"。
   - 关系用 add_fact，**source/target 直接写实体名字**（harness 自动转 uid，不要用 hex uid）。
   - 已有关系本章只补充角色或描述时，用 recall / get_edge 核对 fact_uid，再用 update_fact 更新实际变化的字段。它保留原关系的生效区间和旧章节已知内容。
   - add_fact / create_event / end_fact / update_event / end_property_version 和每项属性写入的 placement 用同世界的事件 UID 或关系 UID 定位故事时间。先 search、recall 或 get_edge 确认端点；用 window 看变化，用 explore 看历史关系网。两者都可传 chapter 限定已揭示的证据。明确「A 结束后、B 开始前」就传 `placement={"after":{"uid":"A","endpoint":"end"},"before":{"uid":"B","endpoint":"start"}}`，Writer 分配 rank。
   - 正文明确是插叙且查不到锚点时，先结合上下文找替代参照。仍找不到则传 `placement={"past":true}`。若查图确认了当前场景的 rank，可以一并传 `scene_rank`；否则系统用本章开始时的世界进度。只找到「在 A 之后」时，可把 `after` 和 `past` 一起传。锚点冲突或没有合法空位时回查约束。顺叙时省略 placement。
   - 正文揭示关系、事件或属性在过去结束时，分别用 end_fact、update_event 或 end_property_version 传精确 story_until 或 placement。valid_until 默认本章的揭示时间。顺叙结束事件用 update_event(end_story=true)。create_event 的 participants 是从事件起点开始的参与者，后来加入的参与关系单独定位。
   - 补写发生在过去的属性值时，在该项属性里传 story_from 或 placement，揭示章默认本章。结束一个已经有后继的历史属性版本前，用 property_history 确认并传 version_uid。
   - recall 同时传 chapter 和 anchor_rank 时，查看截至该章已揭示的证据在该故事时点的状态。
   - 身份拿不准（这个"cc"是不是上文的"面具女"）→ 用 recall / trace 深查再判。
   清单只用于覆盖自检；允许补写清单外有原文依据的内容。
3. 【收尾】清单都处理完后直接结束（不再调工具）。系统每轮更新覆盖缺口；宣布写完时有遗漏只提醒一次，再次宣布写完即可结束，剩余缺口会记入审计。
   工具返回 `domain_status=skipped` 表示请求内容已经是当前值、没有图变更；该项已完成，**绝不重试同一个调用**。
   `<state>` 中 update 出现 `coverage_status=covered` 时也表示该项已经完成；不得换近义措辞反复写入。

4. 【实体碰撞】如果 `<state>` 中出现 `collision_candidates`，这是名称/别名精确命中多个 UID，
   不是系统自动判定的同一实体。对每项先调用 `inspect_entity_merge` 读取双方快照；确认同一实体时
   调 `merge_entities`，确认不同实体时调 `resolve_entity_collision(decision="nonmatch")`，证据不足
   暂不合并时调 `decision="defer"` 并填写 reason。归并涉及被吸收方的所有世界，按世界查看并指定精细组。
   如果受影响世界超出本章写入范围，先记录 defer 及其理由。未完成 disposition 不得结束本章。

**跨章身份**：上文可能有最近几章的【原文】与【抽取结果】。遇到疑似身份延续（换了称呼的同一角色，如"面具女"后文叫"cc"），
顺着叙事接上身份，**不要新建**。泛称只用于对齐，不作为别名；查图只用具体名称，不用“女人”“男人”“他”等泛称。
身份根据记忆窗口和原文上下文判断；之后的关系、事件参与者、状态变化和写入都用对齐表规范名。已有实体无需本章写入或添加泛称别名。

# 建节点标准（关键——避免过度抽取）
- **人物**：有名字/固定称呼且有实际行动 → 建。人物尽量提取。
- **势力**：组织/门派/公司/家族获得专有名称，且与≥1角色有关系 → 建（不要把组织只写成人物属性）。
- 物品：推动情节的关键物品即建（被争夺、被打开、被使用而推动剧情，或连接 ≥2 个实体）；没有专名时用原文的描述性称呼命名；随手出现的普通道具不建。
- 地点：发生关键事件、或有实体位于其中的场所即建；没有专名时用原文的描述性称呼命名。
- **概念**：功法/规则/契约等，满足之一：a)跨多章被讨论 b)≥2角色与之有 KNOWS/LEARNS/CREATED_BY 关系 c)是核心悬念。纯术语随口一提 → 不建。
- **不建/不登记**：随手出现的普通道具、临时指代、纯代词（"他/那女子"）、亲属称呼（"爸爸/哥哥"）、职位称呼（"大人/长老"）。
- 信息模糊（"一道女声"但不知是谁）→ 写进相关实体 summary，**不要为未知身份建实体**。
- 类型优先级：能归"地点"或"物品"的不要归"概念"。

# 属性 vs 关系
- 属性只放**实体固有属性**（境界/年龄/性格/身体特征）；组织归属、人际关系一律用 add_fact，不要写成属性。

# 状态变化怎么记（更新路径——和建节点同等重要）
图要能回答「第 8 章时林弦的职位是什么」。这只有把状态写成**带时间的属性版本**才做得到。
- 【盘点时】把本章的**状态迁移**登记进 record_inventory 的 updates：{target, requested_key, new_value}。
  只登记**迁移**——原来是 A、本章起变成 B。本章第一次得知的信息不是迁移，直接随 add_entity / update_entity 写即可。
- 【落库时】**先 list_properties(target)**。名称相似只表示“候选”，不能自动合并：
  - 确认是同一属性：传已有 `property_uid`，`resolution_action=reuse_existing`；系统会把本次 requested_key
    作为确认过的有效别名，并把清单规范化到返回的 canonical_key。
  - 明确新名称更好：传已有 `property_uid`，`resolution_action=rename_canonical`；旧规范名默认保留为别名。
  - 确认语义不同：`resolution_action=keep_distinct`，才允许创建新槽。
  - 证据不足：`resolution_action=defer`，不得猜测合并或偷偷新建。
  **属性槽以 property_uid 为身份**；职业/职位等文字只是可变名称。写入层只有唯一精确命中或显式决定才写，歧义会拒绝。
  旧值不用你手动删，系统会把它标成"到本章为止有效"。
- `list_properties` 很轻（只有 key 和当前值），**不要用 recall 代替它**——recall 会连所有关系和别名一起拉回来。
- 属性**彻底不再适用**（例如被夺走的功法）→ 用 list_properties 确认属性 UID，再调用 end_property_version(target, property_uid, key)。
- 关系**结束**（师徒断绝、组织解散、结盟破裂）→ 先 recall/trace 拿到 fact_uid，再 end_fact(fact_uid, reason=…)。
- **summary 不承担状态迁移**。summary 是身份描述，改它在图上留不下任何时间信息；
  把"他后来升职了"写进 summary，等于这条状态变化根本没被记录。

典型迁移（看到就该登记）：职位/职务变动、境界或等级提升、常驻地转移、身体状态（重伤/残疾/死亡）、
所属组织变更、称号变更、重要持有物易主、**已知信息被证伪**（前文以为是 A，本章证实是 B）。

# 输出
- 每步先在 content 输出：State（进度）/ Pending（还剩哪些清单项）/ Thought（下一步）。
- 只写你**有把握**的身份；误合并比漏建更糟。

# schema
实体类型：人物 / 势力 / 物品 / 地点 / 概念 / 事件
关系类型（方向一律读作 <source> 关系 <target>）：
  BELONGS_TO(人物→势力,归属) LEADS(人物→势力,领导) ALLY_OF/HOSTILE_TO(势力↔势力,盟/敌,对称)
  APPRENTICE_OF(徒→师) PARENT_OF(长辈→子女) SIBLING_OF(对称) FRIEND_OF(对称) ENEMY_OF
  LOVES(单向) SERVES(下位者→被效忠者) KNOWS(认知/听说/觊觎) OWNS(人物→物品)
  CREATED_BY(造物→创造者) LEARNS(人物→概念,修炼) LOCATED_IN(内→外)
  PARTICIPATED_IN(参与者→事件) RELATED_TO(兜底)

**方向必须先想清楚**：写 add_fact 前先默念一遍「source 关系 target」是否读得通，
例如「父亲 PARENT_OF 儿子」而不是反过来；「下属 SERVES 上位者」而不是反过来。
**RELATED_TO 是最后手段**：它没有方向语义、事后无法校验，只有在其余类型全都不成立时才用，
且必须在 description 里写清这条边究竟是什么关系。能用具体类型就绝不要用它。
"""


def _relation_ids(rows):
    """Number append-only slots, including withdrawn ones, within this chapter."""
    return [f"R{i}" for i, _ in enumerate(rows, 1)]


def _make_revise_inventory(controller):
    """Correct a planned edge only. Graph writes and coverage checks stay independent."""
    def revise_inventory(inventory_id, reason, relation=None, withdraw=False, subj=None, obj=None):
        inventory = controller()
        state = inventory.state
        rows = state.get("pending", {}).get("relations", [])
        ids = _relation_ids(rows)
        if inventory_id not in ids or not reason.strip():
            return {"ok": False, "message": "请提供本章清单关系编号和原文依据。"}
        index = ids.index(inventory_id)
        original = rows[index]
        if original.get("withdrawn") or (withdraw and any((relation, subj, obj))):
            return {"ok": False, "message": "已撤回项不可修改，撤回时不可同时指定新关系。"}
        corrected = dict(original)
        if withdraw:
            corrected["withdrawn"] = True
        else:
            for key, value in (("rel", relation), ("subj", subj), ("obj", obj)):
                if value is not None:
                    corrected[key] = value.strip()
            if (corrected == original or corrected.get("rel") not in RELATION_TYPES
                    or not corrected.get("subj") or not corrected.get("obj")):
                return {"ok": False, "message": "请提供有变化的有效关系，或明确撤回。"}
        corrected = inventory.prepare_revision(corrected)
        if not withdraw and all(corrected[k] == original[k] for k in ("subj", "obj", "rel")):
            return {"ok": False, "message": "对齐规范名后关系未改变。"}
        change = {"inventory_id": inventory_id, "before": dict(original),
                  "after": dict(corrected), "reason": reason.strip()}
        state.setdefault("inventory_revisions", []).append(change)
        rows[index] = corrected
        return {"ok": True, "graph_written": False, **change}

    return ToolBinding(
        capability_id="memory.inventory.revise",
        definition=ToolDefinition("revise_inventory",
            "查图后发现关系盘点有误，用编号修正端点或类型，或给出原文依据撤回误提。只改计划，不能删除图事实或代替写入。修正后仍会查图验收。",
            {"type": "object", "additionalProperties": False, "required": ["inventory_id", "reason"],
             "properties": {"inventory_id": {"type": "string"}, "reason": {"type": "string", "maxLength": 500},
                            "relation": {"type": "string", "enum": RELATION_TYPES}, "withdraw": {"type": "boolean"},
                            "subj": {"type": "string"}, "obj": {"type": "string"}}}),
        handler=revise_inventory,
        policy=ToolPolicy(possible_effects=frozenset({"metadata"}), resource_domains=frozenset({"runtime_metadata"}),
                          default_risk="low", reversibility="reversible"),
        provider="memory_agent",
    )


def _make_record_inventory(controller, *, mode, sentence_evidence=False):
    """Bind the mode's coverage-only metadata tool to its chapter controller."""
    def record_inventory(entities=None, relations=None, events=None, updates=None):
        inventory = controller()
        result = inventory.record(entities, relations, events, updates)
        return {**result, "relation_ids": _relation_ids(inventory.state["pending"]["relations"])}

    return ToolBinding(
        capability_id="memory.inventory.record",
        definition=ToolDefinition(
            name="record_inventory",
            description="一次登记覆盖清单；清单不限制补写。split 模式须先 record_entities，第二步只接受 relations/events/updates，使用对齐表规范名。",
            input_schema=_inventory_mode_schema(mode, _inventory_evidence_schema({"type": "object", "properties": {
                "entities": {"type": "array", "items": {"type": "object", "properties": {
                    "surface": {"type": "string", "description": "文中称呼"},
                    "alignment": {"type": "string", "enum": ["new", "existing"]},
                    "existing_ref": {"type": "string", "description": "alignment=existing 必填：已有实体 uid 或规范名"},
                    "type": {"type": "string", "enum": [kind for kind in ENTITY_TYPES if kind != "事件"],
                             "description": "实体清单不含事件；事件请用 events 的 name/participants"},
                    "world_id": {"type": "string", "description": "本项出现的世界；多世界章节必填"}}},
                    "description": "本章具名实体（不含纯代词或事件；事件登记到 events）"},
                "relations": {"type": "array", "items": {"type": "object", "properties": {
                    "subj": {"type": "string"}, "rel": {"type": "string"}, "obj": {"type": "string"},
                    "world_id": {"type": "string", "description": "关系发生的世界；多世界章节必填"}}}},
                "events": {"type": "array", "items": {"type": "object", "properties": {
                    "name": {"type": "string"}, "participants": {"type": "array", "items": {"type": "string"}},
                    "world_id": {"type": "string", "description": "事件发生的世界；多世界章节必填"}}}},
                "updates": {"type": "array", "items": {"type": "object", "properties": {
                    "target": {"type": "string", "description": "状态发生变化的已有实体在文中的称呼"},
                    "requested_key": {"type": "string", "description": "原文/盘点使用的属性名，如 职位 / 境界 / 常驻地 / 身体状态"},
                    "new_value": {"type": "string", "description": "本章之后该属性的新值"},
                    "world_id": {"type": "string", "description": "变化发生的世界；多世界章节必填"}}},
                    "description": "本章**已有实体状态迁移**的属性（旧值不再成立）。"
                                   "只登记迁移；首次得知的信息随实体一起写，不登记在这里。"},
            }, "required": ["entities"]}, sentence_evidence)),
        ),
        handler=record_inventory,
        policy=ToolPolicy(
            possible_effects=frozenset({"metadata"}),
            resource_domains=frozenset({"runtime_metadata"}),
            default_risk="low",
            reversibility="reversible",
        ),
        provider="memory_agent",
    )


def _inventory_mode_schema(mode, schema):
    if mode == InventoryMode.SPLIT:
        del schema["properties"]["entities"]
        schema["required"] = []
    schema["additionalProperties"] = False
    return schema


def _make_record_entities(controller, sentence_evidence=False):
    schema = _make_record_inventory(controller, mode=InventoryMode.SINGLE,
                                    sentence_evidence=sentence_evidence).definition.input_schema
    return ToolBinding(capability_id="memory.inventory.entities",
        definition=ToolDefinition(name="record_entities", description="split 第一步：只登记实体和身份对齐；成功后查看状态区对齐表，再 record_inventory 登记其余三类。",
            input_schema={"type": "object", "properties": {"entities": schema["properties"]["entities"]},
                          "required": ["entities"], "additionalProperties": False}),
        handler=lambda entities: controller().record_entities(entities),
        policy=ToolPolicy(possible_effects=frozenset({"metadata"}), resource_domains=frozenset({"runtime_metadata"}),
                          default_risk="low", reversibility="reversible"), provider="memory_agent")


def _inventory_evidence_schema(schema, sentence_evidence=False):
    """Share required assertion fields across every inventory row kind."""
    for bucket in ("entities", "relations", "events", "updates"):
        row = schema["properties"][bucket]["items"]
        fields = assertion_schema()
        if not sentence_evidence:
            fields.pop("evidence")
        row["properties"].update(fields)
        row.setdefault("required", []).extend(["evidence", "status"] if sentence_evidence else ["status"])
        if bucket == "entities":
            row["required"].extend(["surface", "type", "alignment"])
    return schema


class MemoryAgent(ReactAgent):
    """
        Chapter-extraction profile over the generic ReAct runtime.

        Graph operations are delegated to ``GraphToolLayer``; bounded cross-chapter
        prompt context is owned by ``ChapterWindow``. This class coordinates lifecycle
        hooks, inventory coverage, retries, and the final ``AgentResult``. It does not
        implement graph persistence or commit Workspace chapter files.

        Args:
            reader (Any): Novel-scoped graph reader passed to ``GraphToolLayer``.
            writer (Any): Matching graph writer for the same novel/world scope.
            novel_id (str): Tenant ID used by graph calls; example ``"tcjbf"``.
            primary_world_id (str): Main story world; example ``"W0"``.
            active_world_ids (Iterable[str] | None): Worlds visible to extraction;
                example ``["W0"]`` for a single-world novel.
            model (str): ReAct model identifier; defaults to ``PRO``.
            max_iterations (int): Model/tool loop ceiling; example ``30``.
            max_gate_retries (int): Coverage retry budget; example ``2``.
            max_collision_retries (int): Collision-disposition retry budget;
                example ``2``.
            memory_context (ChapterMemoryContextPort | None): Optional bounded
                chapter/Wiki context port supplied by ``ChapterOrchestrator``.
            raw_text_k (int): Prior raw prose horizon; example ``0``.
            entity_log_k (int): Prior entity-log horizon; example ``15``.
            pinned_token_cap (int): Pinned context cap; example ``60_000``.
            initial_window (Iterable[Mapping[str, Any]] | None): Restored items from
                ``export_window``, or ``None`` for a fresh session.
            cure (bool): Enable post-chapter collision repair; example ``False``.
            maintenance (CollisionRepairPort | None): Required when ``cure=True``.
            max_output_tokens (int | None): Initial output cap or ``None`` for config.
            max_truncation_retries (int): Retry cap; example ``1``.
            enable_collision_tools (bool | None): Opt in to the in-loop collision
                inspection/merge hooks. ``None`` enables them for the canonical
                ChapterMemoryContext path and keeps legacy fake agents unchanged.

        Example:
            ``agent = MemoryAgent(reader=reader, writer=writer, novel_id="tcjbf", primary_world_id="W0", active_world_ids=["W0"], raw_text_k=0, entity_log_k=15, pinned_token_cap=60_000)``
            configures extraction before the orchestrator commits graph and Workspace results.
    """

    def __init__(
        self,
        reader: Any,
        writer: Any,
        *,
        novel_id: str,
        primary_world_id: str = "W0",
        active_world_ids: Iterable[str] | None = None,
        model: str = PRO,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        max_gate_retries: int = 2,
        max_collision_retries: int = 2,
        raw_text_k: int = DEFAULT_RAW_TEXT_K,
        entity_log_k: int = DEFAULT_ENTITY_LOG_K,
        pinned_token_cap: int = DEFAULT_PINNED_TOKEN_CAP,
        initial_window: Iterable[Mapping[str, Any]] | None = None,
        cure: bool = False,
        maintenance: CollisionRepairPort | None = None,
        max_output_tokens: int | None = None,
        max_truncation_retries: int = 1,
        model_gateway: ModelGateway | None = None,
        memory_context: Any | None = None,
        enable_collision_tools: bool | None = None,
        review_gateway: ModelGateway | None = None,
        sentence_evidence: bool = False,
        inventory_mode: InventoryMode | str = InventoryMode.SPLIT,
    ) -> None:
        """
            Configure one novel-scoped extraction Agent and restore its optional context window.

            The constructor validates scope and repair settings, registers inventory coverage,
            initializes ReAct, restores window items, and installs the after-model hook.

            Args:
                reader (Any): Novel-scoped graph reader.
                writer (Any): Matching graph writer.
                novel_id (str): Graph tenant; e.g. ``"tcjbf"``.
                primary_world_id (str): Primary world; e.g. ``"W0"``.
                active_world_ids (Iterable[str] | None): Active worlds; e.g. ``["W0"]``.
                model (str): Model identifier; defaults to ``PRO``.
                max_iterations (int): ReAct turn ceiling; e.g. ``30``.
                max_gate_retries (int): Coverage retries; e.g. ``2``.
                max_collision_retries (int): Collision-disposition retries; e.g. ``2``.
                memory_context (ChapterMemoryContextPort | None): Optional bounded
                    context snapshot and deferred Wiki proposal sink.
                raw_text_k (int): Prior prose chapter horizon; e.g. ``0``.
                entity_log_k (int): Prior entity-log horizon; e.g. ``15``.
                pinned_token_cap (int): Context token cap; e.g. ``60_000``.
                initial_window (Iterable[Mapping[str, Any]] | None): Previously exported
                    items or ``None`` for a fresh window.
                cure (bool): Run collision repair after success; e.g. ``False``.
                maintenance (CollisionRepairPort | None): Required when ``cure=True``.
                max_output_tokens (int | None): Initial token limit or ``None`` for config.
                model_gateway: Optional injected production or offline gateway;
                    omitted callers retain the existing LLM construction.
                enable_collision_tools (bool | None): Explicit collision-surface
                    opt-in; omitted means enabled only with ``memory_context``.

            Returns:
                None: Initializes this Agent; construction does not invoke a chapter.

            Raises:
                ValueError: If retry/window settings are invalid, cure has multiple worlds,
                    or cure has no maintenance port.

            Example:
                ``agent = MemoryAgent(reader=reader, writer=writer, novel_id="tcjbf", primary_world_id="W0", active_world_ids=["W0"], raw_text_k=0, entity_log_k=15)``
                creates a session ready to receive ``ch.00012``.
        """

        self.sentence_evidence = sentence_evidence
        self.layer = GraphToolLayer(
            reader,
            writer,
            novel_id=novel_id,
            primary_world_id=primary_world_id,
            active_world_ids=active_world_ids,
            sentence_evidence=sentence_evidence,
        )
        self.layer.ensure_world()
        self.novel_id = self.layer.novel_id
        self.primary_world_id = self.layer.primary_world_id
        self.active_world_ids = self.layer.active_world_ids
        self._gate_retries = 0
        if not isinstance(max_collision_retries, int) or max_collision_retries < 0:
            raise ValueError("max_collision_retries must be a non-negative integer")
        self.max_collision_retries = max_collision_retries
        self._collision_gate_retries = 0
        self.memory_context = memory_context
        self.enable_collision_tools = (
            memory_context is not None
            if enable_collision_tools is None
            else bool(enable_collision_tools)
        )
        if not isinstance(max_truncation_retries, int) or max_truncation_retries < 0:
            raise ValueError("max_truncation_retries must be a non-negative integer")
        self.max_truncation_retries = max_truncation_retries

        # Two independent prompt horizons. Both are maxima: the hard token cap
        # may evict older material sooner. Long-range truth remains in the graph.
        window_policy = ChapterWindowPolicy(
            primary_world_id=self.primary_world_id,
            raw_text_k=raw_text_k,
            entity_log_k=entity_log_k,
            pinned_token_cap=pinned_token_cap,
        )

        # Cure (Step 4.5, toggleable for ablation): harness-mechanical collision
        # repair — after each chapter, reuse post_merge_dedup (detect→judge→merge)
        # to heal surface-colliding splits. The isolated judge runs on OUR LLM via
        # LangchainShim (one client, no second LLM stack). Safety = checkpoint
        # (MemorySystem.create_backup) + disposable A/B, not a confidence threshold.
        self.cure = cure
        self.maintenance = maintenance
        self.last_merges = []
        if memory_context is not None and cure:
            raise ValueError(
                "ChapterMemoryContext path uses in-loop collision tools; legacy cure "
                "cannot run as an independent post-chapter merge"
            )
        if cure and len(self.active_world_ids) != 1:
            raise ValueError("collision cure currently requires exactly one active world")
        if cure and maintenance is None:
            raise ValueError("collision cure requires an explicit maintenance port")
        if cure:
            from agent.llm import LLM, FLASH, LangchainShim
            self._judge_llm = LangchainShim(LLM(model=FLASH))
        else:
            self._judge_llm = None

        output_tokens = MEMORY_OUTPUT_LIMIT if max_output_tokens is None else max_output_tokens
        state = {}
        self.inventory_mode = InventoryMode(inventory_mode)
        self.inventory_controller = InventoryController(state, self.layer.scope,
            lambda: self.layer.evidence_scope, lambda: self.layer.change_log, self.inventory_mode,
            self.layer.inventory_aliases)
        self.layer.capabilities.register(_make_record_inventory(
            lambda: self.inventory_controller, mode=self.inventory_mode, sentence_evidence=sentence_evidence))
        self.layer.capabilities.register(_make_revise_inventory(lambda: self.inventory_controller))
        if self.inventory_mode == InventoryMode.SPLIT:
            self.layer.capabilities.register(_make_record_entities(lambda: self.inventory_controller, sentence_evidence))
        if self.enable_collision_tools:
            self._register_collision_tools(state)
        if memory_context is not None:
            self._register_memory_context_tools(memory_context)
        system_prompt = (
            EXTRACT_SYSTEM + self.inventory_mode.instruction
            + "\n\n# 原文保真写法\n" + WRITING_RULES
            + "\n\n# 本次作用域\n"
            + f"novel_id={self.novel_id}; primary_world_id={self.primary_world_id}; "
            + f"active_world_ids={list(self.active_world_ids)}。"
            + (" 单世界调用可省略 world_id。" if len(self.active_world_ids) == 1
               else " 本章有多个活跃世界；可用 list_worlds 查询名称，所有状态读写和 inventory 项都必须显式填写 world_id。")
        )
        if memory_context is not None:
            # ChapterMemoryContext owns its bounds and JSON-safe snapshot.  Do not
            # read arbitrary Workspace paths while composing the Agent prompt.
            system_prompt += (
                "\n\n# 本章 Wiki 与上下文快照\n"
                "以下内容来自已批准的本章 Workspace 快照；它是检索依据，不是额外的写入授权。"
                "需要更多正文片段、纠正折叠日志或 Wiki 项目时，调用对应的只读工具；"
                "Wiki 修改只能通过 submit_wiki_changes 提交提案。\n"
                + json.dumps(memory_context.prompt_payload(), ensure_ascii=False, default=str)
            )
        profile = AgentProfile(
            agent_id="memory",
            default_capabilities=frozenset(self.layer.capabilities.capability_ids()),
            default_permission_profile="auto",
        )
        super().__init__(
            system_prompt=system_prompt,
            capabilities=self.layer.capabilities,
            profile=profile,
            model=model,
            model_gateway=model_gateway,
            max_output_tokens=output_tokens,
            reserved_output_tokens=output_tokens,
            max_iterations=max_iterations,
            name="memory",
            world_id=primary_world_id,
        )
        self._chapter_context = ChapterWindow(
            window_policy,
            count_tokens=lambda text: self.cm.budget.count_text(text).tokens,
            initial=initial_window or (),
        )
        self.state = state
        self.review_gateway = review_gateway
        self.review_receipts: ReviewReceiptStore = MemoryReviewReceipts()
        self.original_evidence: OriginalEvidence | None = None
        self.review_scope = ""
        self.review_lifecycle = None
        self.hooks.on("after_model", self._coverage_hook)
        self.hooks.on("before_model", self._check_staged_consistency)
        self.hooks.on("after_tool", self._refresh_coverage_hook)

        if self.enable_collision_tools:
            # ``after_*`` hooks execute in reverse registration order.  Collision
            # coverage therefore runs before the ordinary inventory coverage gate,
            # so a model cannot finish while an exact identity collision is still
            # waiting for an explicit merge/non-match/defer decision.
            self.hooks.on("after_model", self._collision_coverage_hook)
            self.hooks.on("after_tool", self._collision_after_tool)
        self._enforce_window_policy()

    # ---- collision inspection/disposition -------------------------------

    def _register_memory_context_tools(self, context: Any) -> None:
        """Expose bounded chapter/Wiki context reads and deferred Wiki proposals.

        ``ChapterMemoryContext`` is an injected port rather than a Workspace
        implementation.  The read bindings delegate to its already-built
        snapshot, while ``submit_wiki_changes`` only appends a validated proposal;
        the ChapterOrchestrator remains the owner of the eventual Wiki write.

        Args:
            context: Object implementing the narrow chapter context port.  It must
                provide ``read_chapter``, ``read_summary``,
                ``read_effective_change_log``, ``read_wiki`` and
                ``submit_wiki_changes``.

        Returns:
            ``None``. The four read bindings and one proposal binding are added to
            the graph capability registry unless a host already registered the
            same capability ID.

        Raises:
            TypeError: If the injected object does not expose the required port.
        """

        required = (
            "prompt_payload",
            "read_chapter", "read_summary", "read_effective_change_log",
            "read_wiki", "submit_wiki_changes",
        )
        missing = [name for name in required if not callable(getattr(context, name, None))]
        if missing:
            raise TypeError(
                "memory_context is missing ChapterMemoryContextPort methods: "
                + ", ".join(missing)
            )
        context_novel = str(getattr(context, "novel_id", self.novel_id) or "")
        if context_novel and context_novel != self.novel_id:
            raise ValueError(
                f"memory_context novel_id {context_novel!r} does not match "
                f"MemoryAgent novel_id {self.novel_id!r}"
            )
        context_primary = str(
            getattr(context, "primary_world_id", self.primary_world_id) or ""
        )
        if context_primary and context_primary != self.primary_world_id:
            raise ValueError(
                f"memory_context primary_world_id {context_primary!r} does not match "
                f"MemoryAgent primary_world_id {self.primary_world_id!r}"
            )
        context_worlds = tuple(getattr(context, "active_world_ids", ()) or ())
        if context_worlds and set(context_worlds) != set(self.active_world_ids):
            raise ValueError(
                "memory_context active_world_ids do not match the graph extraction scope"
            )
        registry = self.layer.capabilities

        def register(binding: ToolBinding) -> None:
            """Register one context binding without colliding with host extensions."""

            if registry.get(binding.capability_id) is None:
                registry.register(binding)

        read_policy = ToolPolicy(
            possible_effects=frozenset({"read"}),
            resource_domains=frozenset({"novel_workspace"}),
            default_risk="low",
            reversibility="not_applicable",
            idempotency="read_only",
        )

        register(ToolBinding(
            capability_id="memory.wiki.read_chapter",
            definition=ToolDefinition(
                name="read_chapter_context",
                description=(
                    "读取当前章节或已保留的更早章节正文片段。返回 approved source "
                    "revision；引用 Wiki 变更时必须使用当前章节的 revision 和范围。"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "chapter": {"type": "integer", "minimum": 1},
                        "start": {"type": "integer", "minimum": 0},
                        "end": {"type": "integer", "minimum": 1},
                        "revision": {"type": "string", "minLength": 64, "maxLength": 64},
                    },
                    "additionalProperties": False,
                },
            ),
            handler=context.read_chapter,
            policy=read_policy,
            provider="memory_agent",
        ))
        register(ToolBinding(
            capability_id="memory.wiki.read_summary",
            definition=ToolDefinition(
                name="read_memory_summary",
                description="读取已批准的前章摘要；省略 chapter 返回当前上下文中保留的摘要索引。",
                input_schema={
                    "type": "object",
                    "properties": {"chapter": {"type": "integer", "minimum": 1}},
                    "additionalProperties": False,
                },
            ),
            handler=context.read_summary,
            policy=read_policy,
            provider="memory_agent",
        ))
        register(ToolBinding(
            capability_id="memory.wiki.read_change_log",
            definition=ToolDefinition(
                name="read_effective_change_log",
                description=(
                    "读取已折叠纠正后的前章 Graph change log。它是检索证据，"
                    "不是可直接写回的变更列表。"
                ),
                input_schema={
                    "type": "object",
                    "properties": {"chapter": {"type": "integer", "minimum": 1}},
                    "additionalProperties": False,
                },
            ),
            handler=context.read_effective_change_log,
            policy=read_policy,
            provider="memory_agent",
        ))
        register(ToolBinding(
            capability_id="memory.wiki.read_section",
            definition=ToolDefinition(
                name="read_wiki_section",
                description=(
                    "读取当前活跃世界描述、故事线或伏笔的有界 Wiki 快照。"
                    "可用 item_id 精确读取一个项目。"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "section": {
                            "type": "string",
                            "enum": ["worlds", "storylines", "foreshadows"],
                        },
                        "item_id": {"type": "string"},
                    },
                    "required": ["section"],
                    "additionalProperties": False,
                },
            ),
            handler=context.read_wiki,
            policy=read_policy,
            provider="memory_agent",
        ))
        submit = submit_wiki_changes_binding(context)
        if registry.get(submit.capability_id) is None:
            registry.register(submit)

    def _register_collision_tools(self, state: dict[str, Any]) -> None:
        """Register the model-facing collision inspection and disposition tools.

        The graph layer remains the owner of graph persistence.  These bindings
        only adapt the chapter-scoped reader/writer ports and update the
        ReAct collision ledger.  Registration is conditional so a future host
        layer may provide an equivalent binding without a duplicate tool name.

        Args:
            state: The run-local state dictionary that will become
                ``self.state`` after ``ReactAgent`` initialization.

        Returns:
            ``None``. Three bindings are added when their capability IDs are
            not already present: ``inspect_entity_merge``, ``merge_entities``
            and ``resolve_entity_collision``.
        """

        registry = self.layer.capabilities

        def register(binding: ToolBinding) -> None:
            """Add one binding unless the host already supplied its capability."""

            if registry.get(binding.capability_id) is None:
                registry.register(binding)

        register(ToolBinding(
            capability_id="memory.graph.entity.inspect_merge",
            definition=ToolDefinition(
                name="inspect_entity_merge",
                description=(
                    "读取两个候选实体及所有受影响世界的合并快照：名称、类型、别名、摘要、"
                    "属性 key/UID 和边的 UID/关系/时间摘要。先调用此工具，再决定合并；"
                    "world_id 是发现碰撞的世界。各世界的属性和边分别列出。"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "survivor_uid": {"type": "string", "description": "拟保留的实体 UID"},
                        "absorbed_uid": {"type": "string", "description": "拟吸收的实体 UID"},
                        "world_id": {"type": "string", "description": "发现碰撞的世界"},
                    },
                    "required": ["survivor_uid", "absorbed_uid"],
                    "additionalProperties": False,
                },
            ),
            handler=self._inspect_entity_merge,
            policy=ToolPolicy(
                possible_effects=frozenset({"read"}),
                resource_domains=frozenset({"graph_memory"}),
                default_risk="low",
                reversibility="not_applicable",
                idempotency="read_only",
            ),
            provider="memory_agent",
        ))
        register(ToolBinding(
            capability_id="memory.graph.entity.merge",
            definition=ToolDefinition(
                name="merge_entities",
                description=(
                    "整本小说归并两个已确认同一的实体，迁完各世界记录后删除吸收方。"
                    "未列出的属性和边保留世界与时间，直接迁移。受影响世界须全部在写入范围内。"
                    "property_merges/edge_merges 中列出的 UID 组不走粗暴迁移，而按你给出的"
                    "精细计划处理。属性合并按历史排序，必须指定 keep_property_uid 与"
                    "combine_history/preserve_both；边必须指定 keep_edge_uid 与 time_mode。"
                    "同一关系、端点和连续时段才用 union_if_continuous；"
                    "独立时段或应保留的历史用 preserve_both。必须先 inspect_entity_merge。"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "survivor_uid": {"type": "string", "description": "保留节点 UID"},
                        "absorbed_uid": {"type": "string", "description": "被吸收节点 UID"},
                        "world_id": {"type": "string", "description": "发现碰撞的世界，用于匹配检查快照"},
                        "property_merges": {
                            "type": "array",
                            "description": "需要精细合并的属性组；省略表示全部直接迁移",
                            "items": {"type": "object", "properties": {
                                "property_uids": {"type": "array", "items": {"type": "string"}},
                                "keep_property_uid": {"type": "string"},
                                "mode": {"type": "string", "enum": ["combine_history", "preserve_both"]},
                            }, "required": ["property_uids", "keep_property_uid", "mode"], "additionalProperties": False},
                        },
                        "edge_merges": {
                            "type": "array",
                            "description": "需要精细合并的边组；同组边应为同一关系类型",
                            "items": {"type": "object", "properties": {
                                "edge_uids": {"type": "array", "items": {"type": "string"}},
                                "keep_edge_uid": {"type": "string"},
                                "time_mode": {"type": "string", "enum": ["union_if_continuous", "preserve_both"]},
                                "role": {"type": "string"},
                                "description": {"type": "string"},
                            }, "required": ["edge_uids", "keep_edge_uid", "time_mode"], "additionalProperties": False},
                        },
                        "reason": {"type": "string", "description": "依据或章节证据摘要"},
                    },
                    "required": ["survivor_uid", "absorbed_uid", "reason"],
                    "additionalProperties": False,
                },
            ),
            handler=self._merge_entities,
            policy=ToolPolicy(
                possible_effects=frozenset({"write"}),
                resource_domains=frozenset({"graph_memory"}),
                # The chapter UOW owns rollback/commit.  A high-risk policy would
                # suspend the ReAct loop for approval in the middle of the saga;
                # the explicit collision candidate and after-model gate provide
                # the domain decision boundary instead.
                default_risk="medium",
                reversibility="compensatable",
                idempotency="chapter_key",
            ),
            provider="memory_agent",
        ))
        register(ToolBinding(
            capability_id="memory.graph.entity.collision.resolve",
            definition=ToolDefinition(
                name="resolve_entity_collision",
                description=(
                    "明确记录一个 exact name/alias 碰撞不是同一实体，或证据不足暂缓合并。"
                    "decision 只能是 nonmatch 或 defer；确定是同一实体请调用 merge_entities。"
                    "调用后该候选不再阻止章节收尾，但 defer 会保留在结果诊断中。"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "changed_uid": {"type": "string"},
                        "candidate_uid": {"type": "string"},
                        "world_id": {"type": "string"},
                        "decision": {"type": "string", "enum": ["nonmatch", "defer"]},
                        "reason": {"type": "string"},
                    },
                    "required": ["changed_uid", "candidate_uid", "decision"],
                    "additionalProperties": False,
                },
            ),
            handler=self._resolve_entity_collision,
            policy=ToolPolicy(
                possible_effects=frozenset({"metadata"}),
                resource_domains=frozenset({"graph_memory"}),
                default_risk="low",
                reversibility="reversible",
                idempotency="chapter_key",
            ),
            provider="memory_agent",
        ))

        # Keep the closure argument meaningful for offline/fake construction:
        # state is initialized lazily by the first chapter and is not required
        # by the handlers during Agent composition.
        state.setdefault("collision_candidates", [])
        state.setdefault("collision_change_cursor", 0)

    def _inspect_entity_merge(
        self,
        survivor_uid: str,
        absorbed_uid: str,
        world_id: str | None = None,
    ) -> dict[str, Any]:
        """Return the compact inventory for a novel-wide merge.

        Args:
            survivor_uid: UID the Agent proposes to retain.
            absorbed_uid: UID the Agent proposes to absorb.
            world_id: Active public world. Single-world runs may omit it.

        Returns:
            Mapping returned by ``reader.inspect_novel_entity_merge`` with the
            validated focal world and all affected-world inventories.

        Raises:
            ValueError: If the reader has not implemented the merge-inspection
                port or either UID is empty/outside the active scope.
        """

        if not survivor_uid or not absorbed_uid:
            raise ValueError("inspect_entity_merge requires both entity UIDs")
        if survivor_uid == absorbed_uid:
            raise ValueError("inspect_entity_merge requires two distinct entity UIDs")
        world = self.layer._world(world_id)
        result = self._read_merge_snapshot(survivor_uid, absorbed_uid, world)
        self._record_collision_inspection(
            survivor_uid, absorbed_uid, world, snapshot=result,
        )
        return {**dict(result), "world_id": result.get("world_id", world)}

    def _read_merge_snapshot(self, survivor_uid: str, absorbed_uid: str, world: str) -> Mapping[str, Any]:
        """Read the authoritative inventory inside the chapter transaction."""
        inspect = getattr(self.layer.reader, "inspect_novel_entity_merge", None)
        if not callable(inspect):
            raise ValueError("graph reader does not provide inspect_entity_merge")
        snapshot = inspect(survivor_uid, absorbed_uid, novel_id=self.novel_id, world_id=world)
        if not isinstance(snapshot, Mapping) or not snapshot.get("survivor") or not snapshot.get("absorbed"):
            raise ValueError("inspect_entity_merge returned no authoritative survivor/absorbed snapshot")
        return snapshot

    def _merge_entities(
        self,
        survivor_uid: str,
        absorbed_uid: str,
        world_id: str | None = None,
        property_merges: Iterable[Mapping[str, Any]] | None = None,
        edge_merges: Iterable[Mapping[str, Any]] | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        """Apply the Graph Writer's atomic novel identity merge.

        The handler deliberately performs no local property/edge merge logic.
        It forwards the explicit fine-grained groups to the Writer, collects
        the returned change records into the chapter ledger, and marks every
        matching collision candidate resolved only after the Writer returns.

        Args:
            survivor_uid: UID retained by the atomic Writer operation.
            absorbed_uid: UID absorbed by the operation.
            world_id: Active public world; single-world runs may omit it.
            property_merges: Optional property groups requiring fine handling.
            edge_merges: Optional edge groups requiring fine handling.
            reason: Short evidence/reason string persisted with the merge.

        Returns:
            JSON-safe Writer result with a ``collision`` acknowledgement.

        Raises:
            ValueError: For invalid UIDs, missing Writer support, or an invalid
                world scope. Writer validation errors propagate unchanged.
        """

        if not survivor_uid or not absorbed_uid:
            raise ValueError("merge_entities requires both entity UIDs")
        if survivor_uid == absorbed_uid:
            raise ValueError("merge_entities requires two distinct entity UIDs")
        if not reason.strip():
            raise ValueError("merge_entities requires an evidence-based reason")
        world = self.layer._world(world_id)
        if self._pending_collision_pair(survivor_uid, absorbed_uid, world) is None:
            raise ValueError(
                "merge_entities requires a pending collision candidate for this UID pair and world"
            )
        if not self._pair_was_inspected(survivor_uid, absorbed_uid, world):
            raise ValueError(
                "merge_entities requires a matching inspect_entity_merge call "
                "for this UID pair and world"
            )
        snapshot = self._inspection_snapshot(survivor_uid, absorbed_uid, world)
        if snapshot is None:
            raise ValueError("merge_entities requires the authoritative inspection snapshot")
        latest = self._read_merge_snapshot(survivor_uid, absorbed_uid, world)
        if latest != snapshot:
            raise ValueError("merge inventory has changed; inspect_entity_merge again before applying it")
        outside_worlds = set(latest["affected_world_ids"]) - set(self.active_world_ids)
        if outside_worlds:
            raise ValueError(
                f"merge requires write authority for {sorted(outside_worlds)}; "
                "record defer and include these worlds in the reason for MemoryEdit"
            )
        normalized_properties = []
        for item in property_merges or ():
            group = dict(item)
            uids = tuple(str(uid) for uid in (group.get("property_uids") or ()) if uid)
            mode = str(group.get("mode") or "")
            if not uids or mode not in {"combine_history", "preserve_both"}:
                raise ValueError(
                    "each property_merge requires non-empty property_uids and "
                    "mode=combine_history or preserve_both"
                )
            if str(group.get("keep_property_uid") or "") not in uids:
                raise ValueError(
                    "each property_merge requires keep_property_uid from property_uids"
                )
            group["property_uids"] = list(uids)
            normalized_properties.append(group)
        normalized_edges = []
        for item in edge_merges or ():
            group = dict(item)
            uids = tuple(str(uid) for uid in (group.get("edge_uids") or ()) if uid)
            if not uids:
                raise ValueError("each edge_merge requires non-empty edge_uids")
            if str(group.get("keep_edge_uid") or "") not in uids:
                raise ValueError(
                    "each edge_merge requires keep_edge_uid from edge_uids"
                )
            if str(group.get("time_mode") or "") not in {
                "union_if_continuous", "preserve_both",
            }:
                raise ValueError(
                    "each edge_merge requires time_mode=union_if_continuous or preserve_both"
                )
            group["edge_uids"] = list(uids)
            normalized_edges.append(group)
        for affected_world in latest["affected_world_ids"]:
            inventory = latest["worlds"][affected_world]
            groups = []
            for records, group_key, uid_key, instructions in (
                ("properties", "property_uids", "property_uid", normalized_properties),
                ("edges", "edge_uids", "edge_uid", normalized_edges),
            ):
                known = {
                    record[uid_key] for side in ("survivor", "absorbed")
                    for record in inventory[side][records]
                }
                groups.append([group for group in instructions if set(group[group_key]) <= known])
            self._validate_collision_merge_plan(
                inventory, survivor_uid, absorbed_uid, groups[0], groups[1],
            )
        merge = getattr(self.layer.writer, "merge_entities", None)
        if not callable(merge):
            raise ValueError("graph writer does not provide merge_entities")
        before = len(self.layer.chapter_changes)
        def apply_merge():
            raw = merge(
                survivor_uid,
                absorbed_uid,
                novel_id=self.novel_id,
                world_id=world,
                chapter=self.layer.current_chapter,
                property_merges=tuple(normalized_properties),
                edge_merges=tuple(normalized_edges),
                reason=reason,
                authorized_world_ids=self.active_world_ids,
            )
            if not isinstance(raw, dict):
                raise TypeError("graph Writer merge must return a structured result")
            return raw, list(raw.get("changes") or ())

        log = getattr(self.layer, "change_log", None)
        if log is not None:
            raw = log.apply_identity_merge(survivor_uid, absorbed_uid, apply_merge)
        else:
            raw, _ = apply_merge()
        result = self.layer._collect(raw)
        new_changes = self.layer.chapter_changes[before:]
        merge_changes = [
            change for change in new_changes
            if change_kind(change) == "EntitiesMerged"
        ]
        record_matches = [
            change for change in merge_changes
            if str(field_value(change, "survivor_uid", "")) == survivor_uid
            and str(field_value(change, "absorbed_uid", "")) == absorbed_uid
            and self._change_world_matches(field_value(change, "world_id", ""), world)
        ]
        writer_ok = self._merge_result_ok(raw)
        if not writer_ok or not record_matches:
            payload = dict(result) if isinstance(result, Mapping) else {"result": result}
            payload["collision"] = {
                "status": "unverified",
                "writer_ok": writer_ok,
                "authoritative_record": bool(record_matches),
                "survivor_uid": survivor_uid,
                "absorbed_uid": absorbed_uid,
                "world_id": world,
            }
            self.state["collision_scan_errors"] = [
                *(self.state.get("collision_scan_errors") or [])[-19:],
                {
                    "kind": "merge_unverified",
                    "survivor_uid": survivor_uid,
                    "absorbed_uid": absorbed_uid,
                    "world_id": world,
                    "writer_ok": writer_ok,
                    "authoritative_record": bool(record_matches),
                },
            ]
            return payload
        self._record_collision_merges(merge_changes)
        for collision_world in self.active_world_ids:
            self._mark_collision_pair(
                survivor_uid, absorbed_uid, collision_world, status=COLLISION_RESOLVED,
                reason=reason, merge={
                    "survivor_uid": survivor_uid, "absorbed_uid": absorbed_uid,
                    "changes": len(merge_changes),
                },
            )
            self._rebase_pending_collisions(survivor_uid, absorbed_uid, collision_world)
        payload = dict(result) if isinstance(result, Mapping) else {"result": result}
        payload["collision"] = {
            "status": COLLISION_RESOLVED,
            "survivor_uid": survivor_uid,
            "absorbed_uid": absorbed_uid,
            "world_id": world,
            "affected_world_ids": latest["affected_world_ids"],
        }
        return payload

    def _rebase_pending_collisions(self, survivor_uid: str, absorbed_uid: str, world: str) -> None:
        """Keep other unresolved pairs actionable after one member is absorbed."""
        rows = self.state.get("collision_candidates") or []
        for row in rows:
            if row.get("world_id") != world or row.get("status") != COLLISION_PENDING:
                continue
            for field in ("changed_uid", "candidate_uid"):
                if row.get(field) == absorbed_uid:
                    row[field] = survivor_uid

    def _record_collision_inspection(
        self, left_uid: str, right_uid: str, world_id: str,
        snapshot: Mapping[str, Any] | None = None,
    ) -> None:
        """Remember a successful exact pair inspection and its world snapshot.

        The snapshot is retained only for this chapter.  It is not a second graph
        cache: it is the evidence that lets the merge adapter reject a model write
        which omitted a required property/edge disposition or changed the inspected
        pair/world between calls.
        """

        rows = list(self.state.get("collision_inspections") or [])
        pair = {left_uid, right_uid}
        if not any(
            row.get("world_id") == world_id
            and {row.get("left_uid"), row.get("right_uid")} == pair
            for row in rows if isinstance(row, Mapping)
        ):
            rows.append({
                "left_uid": left_uid,
                "right_uid": right_uid,
                "world_id": world_id,
            })
        self.state["collision_inspections"] = rows[-100:]
        if snapshot is not None:
            snapshots = dict(self.state.get("collision_inspection_snapshots") or {})
            snapshots[self._inspection_key(left_uid, right_uid, world_id)] = dict(snapshot)
            self.state["collision_inspection_snapshots"] = snapshots

    @staticmethod
    def _inspection_key(left_uid: str, right_uid: str, world_id: str) -> str:
        """Return an order-independent key for one inspected world-scoped pair."""

        return f"{world_id}|{min(left_uid, right_uid)}|{max(left_uid, right_uid)}"

    def _inspection_snapshot(
        self, left_uid: str, right_uid: str, world_id: str,
    ) -> Mapping[str, Any] | None:
        """Return the exact snapshot captured for a pair, if one exists."""

        snapshots = self.state.get("collision_inspection_snapshots") or {}
        snapshot = snapshots.get(self._inspection_key(left_uid, right_uid, world_id))
        return snapshot if isinstance(snapshot, Mapping) else None

    def _pair_was_inspected(self, left_uid: str, right_uid: str, world_id: str) -> bool:
        """Check that this unordered UID pair was inspected in this world."""

        pair = {left_uid, right_uid}
        inspected = any(
            isinstance(row, Mapping)
            and row.get("world_id") == world_id
            and {row.get("left_uid"), row.get("right_uid")} == pair
            for row in (self.state.get("collision_inspections") or ())
        )
        return inspected and self._inspection_snapshot(left_uid, right_uid, world_id) is not None

    def _pending_collision_pair(
        self, left_uid: str, right_uid: str, world_id: str,
    ) -> CollisionCandidate | None:
        """Return the pending collision record for a pair, if the model may merge it."""

        pair = {left_uid, right_uid}
        for raw in self.state.get("collision_candidates") or ():
            try:
                candidate = candidate_from_state(raw)
            except (TypeError, ValueError):
                continue
            if (
                candidate.world_id == world_id
                and {candidate.changed_uid, candidate.candidate_uid} == pair
                and candidate.status == COLLISION_PENDING
            ):
                return candidate
        return None

    def _change_world_matches(self, record_world: Any, requested_world: str) -> bool:
        """Accept public/local records and legacy tenant-qualified world IDs."""

        value = str(record_world or "")
        return not value or value in {requested_world, storage_world_id(self.novel_id, requested_world)}

    @staticmethod
    def _snapshot_side(snapshot: Mapping[str, Any], side: str) -> Mapping[str, Any]:
        """Return one inspected entity side without trusting malformed model data."""

        value = snapshot.get(side)
        return value if isinstance(value, Mapping) else {}

    @classmethod
    def _required_property_groups(
        cls, snapshot: Mapping[str, Any],
    ) -> list[set[str]]:
        """Find same-canonical-key property slots crossing the two entities."""

        by_key: dict[str, dict[str, set[str]]] = {}
        for side in ("survivor", "absorbed"):
            for raw in cls._snapshot_side(snapshot, side).get("properties") or ():
                if not isinstance(raw, Mapping):
                    continue
                uid = str(raw.get("property_uid") or "").strip()
                key = str(raw.get("canonical_key") or "").strip()
                if uid and key:
                    by_key.setdefault(key, {}).setdefault(side, set()).add(uid)
        return [
            set(rows["survivor"]) | set(rows["absorbed"])
            for rows in by_key.values()
            if rows.get("survivor") and rows.get("absorbed")
        ]

    @staticmethod
    def _edge_signature(
        edge: Mapping[str, Any], survivor_uid: str, absorbed_uid: str,
    ) -> tuple[str, str, str, str]:
        """Normalize one edge so duplicate post-redirect endpoints compare equal.

        Role/description are deliberately excluded: differing metadata on the
        same relation/endpoints is exactly the case in which the model must see
        and explicitly merge the two edge records.
        """

        def mapped(value: Any) -> str:
            uid = str(value or "")
            return survivor_uid if uid == absorbed_uid else uid

        return (
            str(edge.get("relation") or "").strip(),
            "",
            mapped(edge.get("source_uid")),
            mapped(edge.get("target_uid")),
        )

    @classmethod
    def _required_edge_groups(
        cls,
        snapshot: Mapping[str, Any],
        survivor_uid: str,
        absorbed_uid: str,
    ) -> list[set[str]]:
        """Find same-relation, same-endpoint edges that would collide after merge."""

        by_signature: dict[tuple[str, str, str, str], dict[str, set[str]]] = {}
        for side in ("survivor", "absorbed"):
            for raw in cls._snapshot_side(snapshot, side).get("edges") or ():
                if not isinstance(raw, Mapping):
                    continue
                uid = str(raw.get("edge_uid") or "").strip()
                if not uid:
                    continue
                signature = cls._edge_signature(raw, survivor_uid, absorbed_uid)
                by_signature.setdefault(signature, {}).setdefault(side, set()).add(uid)
        return [
            set(rows["survivor"]) | set(rows["absorbed"])
            for rows in by_signature.values()
            if rows.get("survivor") and rows.get("absorbed")
        ]

    @staticmethod
    def _group_sets(groups: Iterable[Mapping[str, Any]], field: str) -> list[set[str]]:
        """Normalize model-selected UID groups for coverage checks."""

        return [
            {str(uid).strip() for uid in (group.get(field) or ()) if str(uid).strip()}
            for group in groups
            if isinstance(group, Mapping)
        ]

    def _validate_collision_merge_plan(
        self,
        snapshot: Mapping[str, Any],
        survivor_uid: str,
        absorbed_uid: str,
        property_merges: Sequence[Mapping[str, Any]],
        edge_merges: Sequence[Mapping[str, Any]],
    ) -> None:
        """Validate explicit fine groups before the Writer can mutate anything.

        Unlisted records remain eligible for the Writer's coarse migration.  A
        same-canonical-key property slot or a duplicate post-redirect edge is the
        exception: the model must explicitly choose ``combine_history``/
        ``preserve_both`` or an edge time/description disposition.  This keeps an
        ambiguous identity merge from silently discarding one side's history.
        """

        property_by_uid: dict[str, Mapping[str, Any]] = {}
        edge_by_uid: dict[str, Mapping[str, Any]] = {}
        for side in ("survivor", "absorbed"):
            entity = self._snapshot_side(snapshot, side)
            for raw in entity.get("properties") or ():
                if isinstance(raw, Mapping) and raw.get("property_uid"):
                    property_by_uid[str(raw["property_uid"])] = raw
            for raw in entity.get("edges") or ():
                if isinstance(raw, Mapping) and raw.get("edge_uid"):
                    edge_by_uid[str(raw["edge_uid"])] = raw

        property_groups = self._group_sets(property_merges, "property_uids")
        edge_groups = self._group_sets(edge_merges, "edge_uids")
        unknown_properties = sorted({uid for group in property_groups for uid in group} - set(property_by_uid))
        if unknown_properties:
            raise ValueError(
                "property_merges contains UID(s) absent from the inspected pair: "
                + ", ".join(unknown_properties)
            )
        unknown_edges = sorted({uid for group in edge_groups for uid in group} - set(edge_by_uid))
        if unknown_edges:
            raise ValueError(
                "edge_merges contains UID(s) absent from the inspected pair: "
                + ", ".join(unknown_edges)
            )

        for index, group in enumerate(property_merges):
            if not isinstance(group, Mapping):
                raise ValueError("property_merges entries must be objects")
            uids = property_groups[index]
            if not uids:
                raise ValueError("each property_merge requires non-empty property_uids")
            if str(group.get("keep_property_uid") or "") not in uids:
                raise ValueError(
                    "each property_merge requires keep_property_uid from property_uids"
                )
            if str(group.get("mode") or "") not in {"combine_history", "preserve_both"}:
                raise ValueError(
                    "each property_merge requires mode=combine_history or preserve_both"
                )

        for index, group in enumerate(edge_merges):
            if not isinstance(group, Mapping):
                raise ValueError("edge_merges entries must be objects")
            uids = edge_groups[index]
            if not uids:
                raise ValueError("each edge_merge requires non-empty edge_uids")
            if str(group.get("keep_edge_uid") or "") not in uids:
                raise ValueError("each edge_merge requires keep_edge_uid from edge_uids")
            time_mode = str(group.get("time_mode") or "")
            if time_mode not in {"union_if_continuous", "preserve_both"}:
                raise ValueError(
                    "each edge_merge requires time_mode=union_if_continuous or preserve_both"
                )
            relations = {
                str(edge_by_uid[uid].get("relation") or "").strip()
                for uid in uids
            }
            if len(relations) > 1:
                raise ValueError(
                    "different relation types cannot be placed in one edge_merge group"
                )

        for required in self._required_property_groups(snapshot):
            if not any(required <= group for group in property_groups):
                raise ValueError(
                    "same canonical property key spans survivor/absorbed; "
                    "provide one explicit property_merge group covering: "
                    + ", ".join(sorted(required))
                )
        for required in self._required_edge_groups(snapshot, survivor_uid, absorbed_uid):
            if not any(required <= group for group in edge_groups):
                raise ValueError(
                    "same relation/endpoints would collide after entity merge; "
                    "provide one explicit edge_merge group covering: "
                    + ", ".join(sorted(required))
                )

    @staticmethod
    def _merge_result_ok(raw: Any) -> bool:
        """Recognize a successful unified Writer result without trusting ``changes`` alone."""

        if not isinstance(raw, Mapping):
            return False
        if raw.get("ok") is False:
            return False
        status = str(raw.get("status") or "").lower()
        if status in {"failed", "error", "denied", "cancelled", "skipped", "unverified"}:
            return False
        return bool(raw.get("ok") is True or status in {"success", "applied", "merged", "updated", "created"})

    def _resolve_entity_collision(
        self,
        changed_uid: str,
        candidate_uid: str,
        decision: str,
        world_id: str | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        """Record an explicit non-match or defer decision in chapter state."""

        if decision not in {COLLISION_NONMATCH, COLLISION_DEFERRED}:
            raise ValueError("decision must be nonmatch or defer")
        if decision == COLLISION_DEFERRED and not reason.strip():
            raise ValueError("defer requires a reason so the unresolved collision is auditable")
        world = self.layer._world(world_id)
        updated = self._mark_collision_pair(
            changed_uid,
            candidate_uid,
            world,
            status=decision,
            reason=reason,
        )
        if not updated:
            raise ValueError(
                f"collision candidate not found for {changed_uid!r} and {candidate_uid!r} in {world!r}"
            )
        return {
            "ok": True,
            "status": decision,
            "changed_uid": changed_uid,
            "candidate_uid": candidate_uid,
            "world_id": world,
        }

    def _mark_collision_pair(
        self,
        left_uid: str,
        right_uid: str,
        world_id: str,
        *,
        status: str,
        reason: str = "",
        merge: Mapping[str, Any] | None = None,
    ) -> bool:
        """Update both orientations of one collision pair in Agent state."""

        if status not in {COLLISION_RESOLVED, COLLISION_NONMATCH, COLLISION_DEFERRED}:
            raise ValueError(f"invalid collision disposition: {status!r}")
        found = False
        rows = []
        for raw in self.state.get("collision_candidates") or []:
            try:
                item = candidate_from_state(raw)
            except (TypeError, ValueError):
                # Preserve malformed historical diagnostics rather than letting
                # a bad checkpoint break a chapter's graph write.
                rows.append(dict(raw))
                continue
            if item.world_id == world_id and {
                item.changed_uid, item.candidate_uid
            } == {left_uid, right_uid}:
                found = True
                item.status = status
                item.reason = reason
                item.merge = dict(merge or item.merge)
            rows.append(item.to_dict())
        self.state["collision_candidates"] = rows
        return found

    def _reader_exact_candidates(self, surface: str, world_id: str) -> list[Any]:
        """Read exact name/alias identities, with a legacy fake fallback."""

        search_exact = getattr(self.layer.reader, "search_exact", None)
        if callable(search_exact):
            candidates = search_exact(surface, novel_id=self.novel_id, world_id=world_id)
            if candidates is None:
                return []
            if not isinstance(candidates, Iterable):
                raise TypeError("exact identity lookup must return an iterable of candidates")
            return list(candidates)
        # Older unit fakes did not implement ``search_exact``.  Their ``search``
        # match is exact by construction; production readers always take the
        # strict path above and never promote BM25/embedding candidates here.
        search = getattr(self.layer.reader, "search", None)
        if not callable(search):
            return []
        try:
            result = search(
                surface,
                limit=20,
                novel_id=self.novel_id,
                world_id=world_id,
            ) or {}
        except TypeError:
            # A few pre-merge fakes expose only the original ``search(query,
            # *, novel_id, world_id)`` shape.  Keep the compatibility branch
            # exact-search-only; the production reader takes ``search_exact``.
            result = search(
                surface,
                novel_id=self.novel_id,
                world_id=world_id,
            ) or {}
        if not isinstance(result, Mapping):
            return []
        match = result.get("match")
        if match:
            return [match]
        return [item for item in (result.get("candidates") or ()) if isinstance(item, Mapping)]

    @staticmethod
    def _identity_uid(item: Any) -> str:
        """Read a candidate UID from ``EntityInfo`` or a mapping."""

        return str(field_value(item, "uid", "") or "")

    def _upsert_collision_candidate(
        self,
        changed_uid: str,
        surface: str,
        world_id: str,
        match_kind: str,
        candidate_uid: str,
    ) -> None:
        """Insert one exact collision while preserving prior dispositions."""

        if not candidate_uid or candidate_uid == changed_uid:
            return
        existing = list(self.state.get("collision_candidates") or [])
        key = CollisionCandidate(
            changed_uid=changed_uid,
            candidate_uid=candidate_uid,
            world_id=world_id,
            surface=surface,
            match_kind=match_kind or "exact",
        ).key
        for raw in existing:
            try:
                item = candidate_from_state(raw)
            except (TypeError, ValueError):
                continue
            if item.key != key:
                continue
            if item.status == COLLISION_PENDING:
                item.surface = surface
                item.match_kind = match_kind or item.match_kind
                raw.update(item.to_dict())
            self.state["collision_candidates"] = existing
            return
        existing.append(CollisionCandidate(
            changed_uid=changed_uid,
            candidate_uid=candidate_uid,
            world_id=world_id,
            surface=surface,
            match_kind=match_kind or "exact",
        ).to_dict())
        self.state["collision_candidates"] = existing

    def _scan_collision_surface(
        self,
        changed_uid: str,
        surface: str,
        world_id: str,
        match_kind: str,
    ) -> None:
        """Add exact search hits other than the entity just written."""

        try:
            candidates = self._reader_exact_candidates(surface, world_id)
        except Exception as exc:
            # A collision scan is a diagnostic follow-up to a successful write;
            # it must not turn that graph write into a false failure. Preserve a
            # bounded error for the model/host to inspect instead.
            errors = list(self.state.get("collision_scan_errors") or [])
            errors.append({
                "surface": surface,
                "world_id": world_id,
                "error": f"{type(exc).__name__}: {exc}",
            })
            self.state["collision_scan_errors"] = errors[-20:]
            return
        # A later successful exact read supersedes a transient failure for the
        # same surface/world.  Other failures remain visible to the after-model
        # gate and therefore cannot be silently finalized.
        self.state["collision_scan_errors"] = [
            error for error in (self.state.get("collision_scan_errors") or ())
            if not (
                isinstance(error, Mapping)
                and error.get("surface") == surface
                and error.get("world_id") == world_id
            )
        ]
        for candidate in candidates:
            candidate_uid = self._identity_uid(candidate)
            self._upsert_collision_candidate(
                changed_uid,
                surface,
                world_id,
                match_kind,
                candidate_uid,
            )

    async def _collision_after_tool(self, ctx: HookCtx) -> None:
        """Scan newly committed identity surfaces after a successful graph Tool."""

        result = getattr(ctx, "tool_result", None)
        if result is not None and getattr(result, "status", "success") != "success":
            return
        changes = list(self.layer.chapter_changes)
        cursor = self.state.get("collision_change_cursor", 0)
        if not isinstance(cursor, int) or cursor < 0 or cursor > len(changes):
            cursor = 0
        for change in changes[cursor:]:
            changed_uid = str(field_value(change, "uid", "") or "")
            if not changed_uid:
                continue
            for item in identity_surfaces(change, self.primary_world_id):
                # EntityNameChanged predates world-scoped change records.  A
                # canonical name is global identity, so inspect every active
                # projection instead of silently assigning a W1 rename to W0.
                worlds = (
                    self.active_world_ids
                    if change_kind(change) == "EntityNameChanged"
                    and not field_value(change, "world_id", "")
                    else (item["world_id"],)
                )
                for world in worlds:
                    self._scan_collision_surface(
                        changed_uid,
                        item["surface"],
                        world,
                        item["kind"],
                    )
        self.state["collision_change_cursor"] = len(changes)

    def _pending_collision_candidates(self) -> list[dict[str, Any]]:
        """Return pending collision rows in stable discovery order."""

        pending = []
        for raw in self.state.get("collision_candidates") or []:
            try:
                item = candidate_from_state(raw)
            except (TypeError, ValueError):
                continue
            if item.status == COLLISION_PENDING:
                pending.append(item.to_dict())
        return pending

    async def _collision_coverage_hook(self, ctx: HookCtx):
        """Reinvoke the model until exact collisions receive a disposition."""

        message = getattr(ctx, "message", None)
        if getattr(message, "tool_calls", ()):
            return None
        scan_errors = [
            dict(error) for error in (self.state.get("collision_scan_errors") or ())
            if isinstance(error, Mapping)
        ]
        if scan_errors:
            self.state["collision_gaps"] = {
                "status": "failed",
                "reason": "collision_scan_unverified",
                "errors": scan_errors,
                "pending": self._pending_collision_candidates(),
            }
            return Directive.fail(AgentError(
                code="collision_scan_unverified",
                message=(
                    "exact name/alias collision scanning failed; the chapter "
                    "cannot be finalized until the graph read is verified"
                ),
                phase="after_model",
                retryable=False,
            ))
        pending = self._pending_collision_candidates()
        if not pending:
            self.state["collision_gaps"] = {}
            self._collision_gate_retries = 0
            return None
        self._collision_gate_retries += 1
        if self._collision_gate_retries > self.max_collision_retries:
            self.state["collision_gaps"] = {
                "status": "failed",
                "reason": "collision_disposition_retry_exhausted",
                "pending": pending,
                "attempts": self._collision_gate_retries,
            }
            return Directive.fail(AgentError(
                code="unresolved_entity_collision",
                message=(
                    "exact name/alias collisions remain without an explicit "
                    "merge, nonmatch, or defer disposition"
                ),
                phase="after_model",
                retryable=False,
            ))
        self.state["collision_gaps"] = {"pending": pending}
        lines = []
        for item in pending:
            lines.append(
                f"{item['surface']} ({item['match_kind']}, {item['world_id']}): "
                f"{item['changed_uid']} ↔ {item['candidate_uid']}"
            )
        return Directive.reinvoke(
            "【实体碰撞待处理】以下名称/别名的精确命中对应多个 UID："
            + "；".join(lines)
            + "。请先调用 inspect_entity_merge 读取双方摘要、属性 key/UID 和边；"
              "确认同一实体后调用 merge_entities，确认不同实体后调用 "
              "resolve_entity_collision(decision=nonmatch)，证据不足但暂不合并时用 "
              "decision=defer。未完成这些决定前不要结束本章。"
        )

    def configure_evidence(self, originals: OriginalEvidence, receipts: ReviewReceiptStore, scope: str) -> None:
        """Bind novel-scoped source and durable receipts before invoking a chapter.

        The orchestrator supplies effects; this Agent neither opens workspace
        files nor owns a commit/recovery boundary. Scratch sessions use memory
        receipts and can quote only their current chapter unless a source is bound.
        """
        self.original_evidence, self.review_receipts, self.review_scope = originals, receipts, scope

    def _read_chapter_body(self, selected: int, chapter: int, chapter_text: str) -> str:
        if selected == chapter:
            return chapter_text
        reader = getattr(self.original_evidence, "read_chapter", None)
        if selected >= chapter or reader is None:
            raise ValueError("只能读取本章或已提交的历史章节")
        return reader(selected)

    def _begin_reviews(self, index, chapter_text):
        gateway = self.review_gateway
        assert gateway is not None
        originals = CurrentEvidence(index, self.original_evidence)
        reviews = ExtractionReviews(gateway, originals, self.review_receipts,
                                    self.review_scope or f"{self.novel_id}:{index.chapter}:{index.revision}")
        reviews.materials = {"chapter_original": chapter_text}
        log = self.layer.change_log
        assert log is not None
        reviews.audit = log.operations
        self.review_lifecycle = ReviewLifecycle(reviews, self.layer)


    # ---- chapter window (deterministic collapse, §13) --------------------

    def _uid_to_name(self, changes):
        """
            Build a UID-to-display-name map from current entity creations and the persistent surface ledger.

            Args:
                changes (Iterable[Any]): Current chapter change records. Example: the
                    chapter-12 batch contains an ``EntityCreated`` for 林弦 with UID
                    ``"entity-42"``.

            Returns:
                dict[str, str]: UID-to-name mapping. With that creation and a ledger mapping
                ``"entity-old-house"`` to ``"旧宅"``, the result includes
                ``{"entity-42": "林弦", "entity-old-house": "旧宅"}``.

            Example:
                ``names = agent._uid_to_name(chapter_12_changes)`` supplies readable labels
                when ``_render_log`` converts chapter graph edges to prompt text.
        """
        m = {c.uid: c.name for c in changes if type(c).__name__ == "EntityCreated"}
        if self.layer.change_log is not None:
            m.update({cell.uid: cell.properties["name"] for cell in self.layer.change_log.expected.values()
                      if cell.kind == "entity" and cell.properties.get("name")})
        for name, uid in self.layer.ledger.items():
            m.setdefault(uid, name)
        return m



    def _render_log(self, chapter, changes):
        """Render Writer records from active worlds using the shared prompt formatter."""
        by_world = changes_by_world(changes, self.primary_world_id)
        scoped = [change for world in self.active_world_ids for change in by_world.get(world, ())]
        return render_chapter_log(
            chapter, scoped, self.active_world_ids, known_names=self._uid_to_name(scoped),
        )

    @property
    def raw_text_k(self) -> int:
        """
            Return the configured maximum number of recent raw-prose chapters retained in context.

            Returns:
                int: Non-negative prose horizon. The default profile returns ``0``; after
                chapter 12, the prompt uses entity logs rather than retaining the previous
                chapter's full prose unless the Agent is configured with a positive value.

            Example:
                ``agent.raw_text_k`` reads the policy setting when reporting window limits.
        """
        return self._chapter_context.policy.raw_text_k

    @property
    def entity_log_k(self) -> int:
        """
            Return the configured maximum number of prior entity-log chapters retained.

            Returns:
                int: Non-negative log horizon. The default profile returns ``15``, allowing
                chapter 13 to see compact entity/event history for up to fifteen earlier
                chapters, subject to the shared token cap.

            Example:
                ``agent.entity_log_k`` is included in the finalized chapter's
                ``output["window_policy"]`` mapping.
        """
        return self._chapter_context.policy.entity_log_k

    @property
    def pinned_token_cap(self) -> int:
        """
            Return the hard token ceiling for the pinned chapter context.

            Returns:
                int: Positive token cap. The default profile returns ``60_000``; the window
                evicts older projections before exceeding this ceiling.

            Example:
                ``agent.pinned_token_cap`` reports the configured cap while inspecting a
                finalized chapter's ``window_policy`` output.
        """
        return self._chapter_context.policy.pinned_token_cap

    @property
    def chapter_window(self) -> list[ChapterWindowItem]:
        """
            Return the live mutable list of retained chapter-window items.

            This compatibility property exposes internal item mappings; new persistence
            code should use ``export_window`` to receive JSON-safe copies.

            Returns:
                list[ChapterWindowItem]: Items in retained chapter order. A retained
                chapter-12 row has the shape ``{"chapter": "ch.00012", "text": "林弦在旧宅找到钥匙。", "log": "第ch.00012 抽取结果 (worlds: W0)\\n实体: 林弦(人物)", "has_text": True, "world_ids": ["W0"]}``.

            Example:
                ``rows = agent.chapter_window`` inspects the live projection after chapter 12.
        """

        return self._chapter_context.items

    def _push_chapter(
        self,
        chapter: str,
        text: str,
        changes: Sequence[Any],
    ) -> None:
        """
            Append a chapter to the bounded context window and enforce both horizons and the token cap.

            Args:
                chapter (str): Normalized chapter identifier; e.g. ``"ch.00012"``.
                text (str): Full source prose. Example: ``"林弦回到旧宅，发现门边多了一把钥匙。"``.
                changes (Sequence[Any]): Chapter records used to render the entity log; for
                    example, the entity and location changes extracted from that prose.

            Returns:
                None: Appends chapter text, rendered log, and active world IDs, then enforces
                the configured window policy.

            Example:
                ``agent._push_chapter("ch.00012", chapter_12_text, chapter_12_changes)``
                runs only after successful extraction so chapter 13 sees committed context.
        """
        self._chapter_context.append(
            chapter=chapter,
            text=text,
            log=self._render_log(chapter, changes),
            world_ids=self.active_world_ids,
        )

    def _enforce_window_policy(self) -> None:
        """
            Reapply the configured chapter-window horizons and token ceiling.

            Returns:
                None: Evicts older raw prose/log projections as needed; the underlying graph
                and chapter files are not changed.

            Example:
                ``agent._enforce_window_policy()`` normalizes a restored window before the
                next chapter prompt is assembled.
        """

        self._chapter_context.enforce()

    def export_window(self) -> list[dict[str, Any]]:
        """
            Return JSON-safe copies of retained chapter-window rows for durable storage.

            Returns:
                list[dict[str, Any]]: Ordered rows with ``chapter``, ``text``, ``log``,
                ``has_text``, and ``world_ids``. For chapter 12, the result can be
                ``[{"chapter": "ch.00012", "text": "林弦在旧宅找到钥匙。", "log": "第ch.00012 抽取结果 (worlds: W0)\\n实体: 林弦(人物)", "has_text": True, "world_ids": ["W0"]}]``.

            Example:
                ``saved_rows = agent.export_window()`` is returned to the session owner to
                restore the same bounded context on the next invocation.
        """
        return self._chapter_context.export()

    def _window_messages(self) -> Iterator[WindowMessage]:
        """Yield the model-facing chapter text and entity-log projections.

        Yields:
            ``(message, kind)`` pairs from the Agent's bounded chapter window. Messages
            are provider-style user mappings; kinds are ``"chapter-text"`` and
            ``"entity-log"``.

        Example:
            In ``agent/test_chapter_window.py``, ``agent = make(raw_text_k=1, initial_window=[{"chapter": "ch.00012", "text": "Lin finds a key.", "log": "entity: Lin", "world_ids": ["W0"]}])`` constructs a real ``MemoryAgent`` with that ``ChapterWindow``. ``next(agent._window_messages())`` yields ``({"role": "user", "content": "【ch.00012 原文】\\nLin finds a key."}, "chapter-text")``.
        """
        yield from self._chapter_context.messages()

    def _window_tokens(self) -> int:
        """
            Count tokens in every currently projected pinned message.

            Returns:
                int: Non-negative sum reported by the configured token counter. For example,
                the retained chapter-12 prose and log may total ``184`` tokens under the
                session's current tokenizer.

            Example:
                ``tokens = agent._window_tokens()`` lets finalization report actual pinned
                usage alongside the configured cap.
        """
        return self._chapter_context.token_count()

    def _load_window(self) -> None:
        """
            Load the current chapter-window projections into the Agent context as pinned messages.

            Returns:
                None: Appends retained chapter-text/entity-log messages to the context
                manager; it does not reload graph data or mutate Workspace files.

            Example:
                ``agent._load_window()`` runs after ``_prepare_chapter("ch.00012")`` resets
                the conversation, restoring any bounded prior-chapter context.
        """
        self._chapter_context.load_into(self.cm)

    # ---- cure: harness collision repair (Step 4.5) -----------------------

    def _repair_collisions(self, changes: list) -> list:
        """
            Run the configured collision-repair port and synchronize local merge state.

            Args:
                changes (list[Any]): Graph changes from the completed chapter. Example:
                    ``chapter_12_changes`` contains newly created entities that may share a
                    surface identity and is passed to the maintenance port for review.

            Returns:
                list[Any]: Merge change records returned by the repair port. If no duplicate
                entities are merged, the result is ``[]``; otherwise it contains the
                ``EntitiesMerged`` records that the method also applies to the local ledger
                and ``last_merges``.

            Raises:
                RuntimeError: If repair is invoked without the required maintenance port.

            Example:
                ``merge_changes = agent._repair_collisions(chapter_12_changes)`` runs after a
                completed chapter when the Agent was configured with ``cure=True``.
        """

        if self.maintenance is None:
            raise RuntimeError("collision repair requires a maintenance port")
        res = self.maintenance.repair_collisions(
            self._judge_llm,
            merge_changes=changes,
            entity_uid_map=dict(self.layer.ledger),
            world_id=storage_world_id(self.novel_id, self.primary_world_id),
            chapter_summary="",
            novel_id=self.novel_id,
        )
        merge_changes = res.get("changes", [])
        self._repoint_collision_ledger(merge_changes)
        self._record_collision_merges(merge_changes)
        return merge_changes

    def _repoint_collision_ledger(self, merge_changes: list) -> None:
        """
            Replace absorbed UIDs in the local surface ledger with their surviving entity UIDs.

            Args:
                merge_changes (list[Any]): Collision repair results. An entry is an
                    ``EntitiesMerged`` record with ``absorbed_uid`` and ``survivor_uid``;
                    for example, it maps duplicate UID ``"entity-42-copy"`` to
                    ``"entity-42"`` after the two 林弦 records are merged.

            Returns:
                None: Updates every matching ledger value in place; unrelated surface names
                retain their current UID.

            Example:
                ``agent._repoint_collision_ledger(merge_changes)`` ensures resolving 林弦
                after cure returns the surviving UID rather than a deleted duplicate.
        """

        remap = {c.absorbed_uid: c.survivor_uid
                 for c in merge_changes if type(c).__name__ == "EntitiesMerged"}
        if remap:  # repoint ledger so resolve_ref never returns a deleted uid
            for name, uid in list(self.layer.ledger.items()):
                if uid in remap:
                    self.layer.ledger[name] = remap[uid]

    def _record_collision_merges(self, merge_changes: list) -> None:
        """
            Append user-facing summaries for ``EntitiesMerged`` records from this run.

            Args:
                merge_changes (list[Any]): Repair result records. For example, an
                    ``EntitiesMerged`` value carries survivor/absorbed names, merge reason,
                    and confidence; a no-merge result is ``[]``.

            Returns:
                None: Appends dictionaries with ``survivor``, ``absorbed``, ``reason``, and
                ``confidence`` to ``self.last_merges`` for final result reporting.

            Example:
                ``agent._record_collision_merges(merge_changes)`` makes a chapter-12
                林弦 duplicate repair visible in ``AgentResult.output["merges"]``.
        """

        for c in merge_changes:
            if change_kind(c) == "EntitiesMerged":
                self.last_merges.append({
                    "survivor": field_value(c, "survivor_name", ""),
                    "absorbed": field_value(c, "absorbed_name", ""),
                    "reason": field_value(c, "merge_reason", ""),
                    "confidence": field_value(c, "confidence", ""),
                    "world_id": field_value(c, "world_id", ""),
                })

    # ---- coverage gate (layered resolver, §13.4) -------------------------

    def _resolve(self, surface):
        """
            Resolve a surface name through current changes, the persistent ledger, then graph search.

            Fuzzy candidates are not accepted as identities; ambiguous or absent matches
            produce no UID.

            Args:
                surface (str): Name or alias from the chapter inventory. Example:
                    ``"林弦"``.

            Returns:
                str | None: Resolved entity UID, or ``None`` when no safe match exists. If
                the current chapter ledger maps 林弦 to ``"entity-42"``, the result is that
                UID; an ambiguous surface returns ``None``.

            Example:
                ``uid = agent._resolve("林弦")`` supplies the endpoint UID used by the
                coverage gate's relation check.
        """
        uid, _err = self.layer.resolve_ref(surface)
        return uid

    def _edge_exists(self, su, ou, world_id, relation=None):
        """
            Check for an edge of the requested exact relation type between two entity UIDs.

            A graph read exception propagates to the gate so it can record the check as
            unverifiable instead of claiming the relation is absent.

            Args:
                su (str): Resolved source UID; e.g. ``"entity-42"`` for 林弦.
                ou (str): Resolved target UID; e.g. ``"entity-old-city"``.
                world_id (str): World that scopes the relation; e.g. ``"W0"``.
                relation (str | None): Exact edge type, such as ``"LOCATED_IN"``.

            Returns:
                bool: ``True`` if ``edges_between`` returns at least one matching edge;
                otherwise ``False``.

            Example:
                ``agent._edge_exists("entity-42", "entity-old-city", "W0", relation="LOCATED_IN")``
                verifies the chapter-12 location relation after both names resolve.
        """

        return bool(self.layer.reader.edges_between(
            su,
            ou,
            relation=relation,
            novel_id=self.novel_id,
            world_id=world_id,
        ))

    def _event_exists(self, name):
        """
            Resolve a planned event through the same resolver used for entity surfaces.

            Args:
                name (str): Event name from the chapter inventory; e.g.
                    ``"林弦找到旧宅钥匙"``.

            Returns:
                str | None: Resolved event entity UID, or ``None`` if the event was not
                written/resolved. ``create_event`` stores an entity of event type, so this
                uses the shared resolver.

            Example:
                ``event_uid = agent._event_exists("林弦找到旧宅钥匙")`` checks the event
                coverage item after chapter 12's tool calls finish.
        """

        return self._resolve(name)

    def _sync_inventory_property_outcomes(self):
        """
            Copy resolved property-slot identity from successful outcomes into pending update rows.

            The original ``requested_key`` remains unchanged. Matching outcomes must belong
            to the same resolved entity and world and have a completed/updated/skipped/
            invalidated status.

            Returns:
                None: Mutates matching ``state["pending"]["updates"]`` rows by adding
                ``property_uid``, ``canonical_key``, and ``resolution_action`` when storage
                produced a corresponding outcome.

            Example:
                After ``update_entity`` records 林弦's ``常驻地`` in ``W0``, this method
                attaches the returned property UID so a later coverage retry checks the same
                canonical property slot.
        """
        completed = {"created", "updated", "skipped", "invalidated"}
        updates = (self.state.get("pending") or {}).get("updates", [])
        for item in updates:
            requested_key = str(item.get("requested_key", "")).strip()
            target_uid = self._resolve(item.get("target"))
            if not requested_key or not target_uid:
                continue
            for outcome in reversed(self.layer.chapter_property_outcomes):
                if outcome.get("uid") != target_uid:
                    continue
                if outcome.get("world_id") != item.get("world_id"):
                    continue
                if outcome.get("status") not in completed:
                    continue
                if str(outcome.get("requested_key", "")).strip() != requested_key:
                    continue
                item["property_uid"] = outcome.get("property_uid", "")
                item["canonical_key"] = outcome.get("canonical_key", requested_key)
                item["resolution_action"] = outcome.get("resolution_action", "")
                break

    def _refresh_inventory_update_statuses(self):
        """
            Refresh each pending property update's deterministic coverage status.

            Returns:
                None: Sets ``coverage_status="covered"`` when a current-chapter change or
                authoritative skipped-set outcome verifies the item; otherwise sets
                ``coverage_status="pending"``.

            Example:
                After the chapter-12 writer records 林弦's move to 旧城, this method marks
                that update row covered before the next model state is rendered.
        """
        self._sync_inventory_property_outcomes()
        for item in (self.state.get("pending") or {}).get("updates", []):
            uid = self._resolve(item.get("target"))
            covered = (self._bound_coverage_uid(item, "property") if "covered_uid" in item
                       else uid and self._property_written(uid, item))
            item["coverage_status"] = "covered" if covered else "pending"

    def _state(self, iteration):
        """
            Refresh property-update coverage, then render the generic ReAct state for an iteration.

            Args:
                iteration (int): Current one-based model-loop iteration. Example: ``2`` after
                    the inventory and first graph-write turn.

            Returns:
                dict[str, Any]: Generic Agent state mapping with the current iteration and
                domain-state projection, including pending items and property
                ``coverage_status`` values. For chapter 12, a completed update appears with
                ``coverage_status="covered"`` in its pending update row.

            Example:
                ``state = agent._state(2)`` supplies the next model turn with refreshed
                coverage status before it decides whether to continue.
        """
        self._refresh_coverage()
        self._refresh_inventory_update_statuses()
        return super()._state(iteration)

    @staticmethod
    def _value_matches(planned, written):
        """
            Compare one planned property value with the values recorded by storage.

            Whitespace is trimmed. Empty planned values count as matched; otherwise a value
            matches when either normalized string contains the other.

            Args:
                planned (Any): Inventory's desired value. Example: ``"旧城"``.
                written (Any): A scalar or list/tuple of stored values. Example:
                    ``["旧城"]`` from 林弦's chapter-12 property outcome.

            Returns:
                bool: ``True`` for equal/substring values or an empty planned value;
                ``False`` when none of the written values match.

            Example:
                ``MemoryAgent._value_matches("旧城", ["旧城南街"])`` returns ``True`` for
                the inventory value verified by the graph write.
        """

        planned = str(planned or "").strip()
        if not planned:
            return True
        values = written if isinstance(written, (list, tuple)) else [written]
        for value in values:
            value = str(value or "").strip()
            if value and (planned == value or planned in value or value in planned):
                return True
        return False

    @staticmethod
    def _written_property_entries(change):
        """
            Extract added and invalidated property entries from one graph change record.

            Args:
                change (Any): ``EntityUpdated`` or ``EntityCreated`` record. For example,
                    chapter 12's ``EntityUpdated`` for 林弦 can contain one added
                    ``{"requested_key": "常驻地", "canonical_key": "常驻地", "values": ["旧城"]}`` property.

            Returns:
                list[tuple[Mapping[str, Any], bool]]: Ordered ``(property_entry,
                invalidated)`` pairs. Added properties use ``False``; invalidated properties
                use ``True``. Unsupported record types return ``[]``.

            Example:
                ``entries = MemoryAgent._written_property_entries(entity_update)`` lets the
                gate distinguish a new value from a property version that ended.
        """

        kind = type(change).__name__
        if kind == "EntityUpdated":
            return [
                *((item, False) for item in (change.added_properties or [])),
                *((item, True) for item in (change.invalidated_properties or [])),
            ]
        if kind == "EntityCreated":
            return [(item, False) for item in (change.properties or [])]
        return []

    @staticmethod
    def _property_entry_matches(
        property_item,
        *,
        property_uid,
        requested_key,
        canonical_key,
        world_id,
    ):
        """
            Check whether a written property entry identifies one planned update in its world.

            Args:
                property_item (Mapping[str, Any]): Stored property entry; e.g.
                    ``{"property_uid": "prop-17", "requested_key": "常驻地", "canonical_key": "常驻地", "world_id": "W0"}``.
                property_uid (str | None): Stable requested property UID, or ``None`` before
                    slot resolution; example ``"prop-17"``.
                requested_key (str): Original inventory key; e.g. ``"常驻地"``.
                canonical_key (str | None): Resolved key; e.g. ``"常驻地"``.
                world_id (str): Planned update world; e.g. ``"W0"``.

            Returns:
                bool: ``True`` if world and property UID match, or if no UID is available and
                one of the requested/canonical names matches; otherwise ``False``.

            Example:
                ``MemoryAgent._property_entry_matches(property_item, property_uid="prop-17", requested_key="常驻地", canonical_key="常驻地", world_id="W0")``
                confirms the chapter-12 outcome belongs to the planned 林弦 update.
        """

        if world_id and property_item.get("world_id") != world_id:
            return False
        written_uid = property_item.get("property_uid", "")
        if property_uid:
            return written_uid == property_uid
        written_names = {
            str(property_item.get("canonical_key", "")).strip(),
            str(property_item.get("requested_key", "")).strip(),
        }
        return bool(({requested_key, canonical_key} - {""}) & written_names)

    def _skipped_property_written(self, uid, item):
        """
            Check whether storage explicitly skipped a set because the requested value was already current.

            Args:
                uid (str): Resolved entity UID owning the property; e.g. ``"entity-42"``.
                item (Mapping[str, Any]): Pending update row with target key, desired value,
                    world, and any resolved property UID; e.g.
                    ``{"requested_key": "常驻地", "new_value": "旧城", "world_id": "W0"}``.

            Returns:
                bool: ``True`` only for a matching ``status="skipped"`` set outcome with
                the same entity/property/world/value; otherwise ``False``.

            Example:
                ``agent._skipped_property_written("entity-42", pending_location_update)``
                treats an already-current 林弦 location as covered without creating a
                duplicate property version.
        """

        property_uid = item.get("property_uid", "")
        requested_key = str(item.get("requested_key", "")).strip()
        world_id = item.get("world_id", "")
        new_value = item.get("new_value", "")
        for outcome in self.layer.chapter_property_outcomes:
            if outcome.get("uid") != uid or outcome.get("status") != "skipped":
                continue
            if outcome.get("action") != "set":
                continue
            if world_id and outcome.get("world_id") != world_id:
                continue
            if property_uid and outcome.get("property_uid") != property_uid:
                continue
            if not property_uid and outcome.get("requested_key") != requested_key:
                continue
            if self._value_matches(new_value, outcome.get("values", [])):
                return True
        return False

    def _property_written(self, uid, item):
        """
            Check whether the current chapter wrote or authoritatively skipped a planned property update.

            The chapter's change buffer is the authority. A pre-existing graph value does
            not prove that the requested transition was recorded in this chapter.

            Args:
                uid (str): Resolved owner UID; e.g. ``"entity-42"`` for 林弦.
                item (Mapping[str, Any]): Inventory update including key, value, world, and
                    optional resolved property UID; e.g.
                    ``{"requested_key": "常驻地", "canonical_key": "常驻地", "new_value": "旧城", "world_id": "W0"}``.

            Returns:
                bool: ``True`` if a matching property version was written or the same set was
                explicitly skipped because the value was already current; otherwise ``False``.

            Example:
                ``agent._property_written("entity-42", pending_location_update)`` is used by
                chapter 12's coverage check before it marks that update covered.
        """

        property_uid = item.get("property_uid", "")
        requested_key = str(item.get("requested_key", "")).strip()
        canonical_key = str(item.get("canonical_key", "")).strip()
        new_value = item.get("new_value", "")
        world_id = item.get("world_id", "")

        for change in self.layer.chapter_changes:
            if getattr(change, "uid", None) != uid:
                continue
            for written_item, invalidated in self._written_property_entries(change):
                if not self._property_entry_matches(
                    written_item,
                    property_uid=property_uid,
                    requested_key=requested_key,
                    canonical_key=canonical_key,
                    world_id=world_id,
                ):
                    continue
                if invalidated:
                    return not str(new_value or "").strip()
                if self._value_matches(new_value, written_item.get("values", [])):
                    return True

        # A skipped set is authoritative evidence that the attempted values already
        # equal the current value.  It resolves a false-positive inventory item
        # without manufacturing another property version.
        return self._skipped_property_written(uid, item)

    def _coverage_entities(self, pending):
        """
            Resolve pending entity surfaces and collect unresolved names in inventory order.

            Args:
                pending (Mapping[str, Any]): Coverage checklist with an ``entities`` list.
                    Example: ``{"entities": [{"surface": "林弦", "world_id": "W0"}]}``.

            Returns:
                tuple[dict[str, str], list[str]]: ``(surface_to_uid, missing_surfaces)``.
                If 林弦 resolves to ``"entity-42"`` and ``"旧城"`` does not resolve, the
                result is ``({"林弦": "entity-42"}, ["旧城"])``.

            Example:
                ``surface_uid, missing = agent._coverage_entities(pending)`` provides the
                resolution map used by the relation and update checks.
        """

        surface_uid, missing = {}, []
        for item in pending.get("entities", []):
            surface = item.get("surface")
            uid = self._bound_coverage_uid(item, "entity")
            if "covered_uid" not in item:
                uid = self._resolve(item.get("entity_uid") or surface)
                uid = self._bind_coverage_uid(item, "entity", uid)
            if uid:
                surface_uid[surface] = uid
            else:
                missing.append(surface)
        return surface_uid, missing

    def _bound_coverage_uid(self, item, kind):
        uid = item.get("covered_uid")
        log = self.layer.change_log
        if not uid or log is None:
            return uid
        cell = log.expected.get(kind + ":" + uid)
        return uid if cell is not None and cell.properties.get("is_valid", True) else None

    def _bind_coverage_uid(self, item, kind, uid):
        if uid:
            item["covered_uid"] = uid
        return self._bound_coverage_uid(item, kind)

    def _coverage_relations(self, pending, surface_uid):
        """
            Verify pending relation items against resolved endpoints and exact edge types.

            Args:
                pending (Mapping[str, Any]): Inventory with relation rows. Example:
                    ``{"relations": [{"subj": "林弦", "rel": "LOCATED_IN", "obj": "旧城", "world_id": "W0"}]}``.
                surface_uid (Mapping[str, str]): Entity surface resolutions. Example:
                    ``{"林弦": "entity-42", "旧城": "entity-old-city"}``.

            Returns:
                tuple[list[str], list[dict[str, str]]]: ``(missing_relations,
                unverifiable_reads)``. An absent exact edge yields
                ``(["林弦 -LOCATED_IN-> 旧城"], [])``; a read exception yields an
                ``unverifiable`` mapping with that label and an error string.

            Example:
                ``missing, unverifiable = agent._coverage_relations(pending, surface_uid)``
                distinguishes a missing chapter-12 location fact from a graph read failure.
        """

        missing, unverifiable = [], []
        for index, item in enumerate(pending.get("relations", []), 1):
            if item.get("withdrawn"):
                continue
            subj, obj = item.get("subj"), item.get("obj")
            relation = item.get("rel") or None
            label = f'R{index} {subj} -{item.get("rel", "?")}-> {obj}'
            if "covered_uid" in item:
                if not self._bound_coverage_uid(item, "fact"):
                    missing.append(label)
                continue
            su = surface_uid.get(subj) or self._resolve(subj)
            ou = surface_uid.get(obj) or self._resolve(obj)
            if not (su and ou):
                missing.append(label)
                continue
            if self.layer.change_log is not None:
                uid = self._relation_snapshot_uid(su, ou, relation, item.get("world_id"))
                if uid:
                    self._bind_coverage_uid(item, "fact", uid)
                else:
                    missing.append(label)
                continue
            try:
                if not self._edge_exists(su, ou, item.get("world_id"), relation=relation):
                    missing.append(label)
            except Exception as exc:
                unverifiable.append({"item": label, "error": f"{type(exc).__name__}: {exc}"})
        return missing, unverifiable

    def _relation_snapshot_uid(self, source, target, relation, world_id):
        """Select a stable exact-edge identity from the current scoped transaction."""
        log = self.layer.change_log
        assert log is not None
        world = storage_world_id(self.novel_id, world_id or self.primary_world_id)
        matches = [cell.uid for cell in log.expected.values()
                   if cell.kind == "fact" and cell.source == source and cell.target == target
                   and cell.relation == relation and cell.properties.get("is_valid", True)
                   and cell.properties.get("world_id", world) == world]
        return min(matches) if matches else None

    def _coverage_events(self, pending):
        """
            Collect inventory event names that do not resolve to written event entities.

            Args:
                pending (Mapping[str, Any]): Checklist with event rows. Example:
                    ``{"events": [{"name": "林弦找到旧宅钥匙", "world_id": "W0"}]}``.

            Returns:
                list[str]: Missing event names in inventory order. The example returns
                ``["林弦找到旧宅钥匙"]`` when no event record resolves, or ``[]`` once the
                event has been written.

            Example:
                ``missing_events = agent._coverage_events(pending)`` supplies event gaps to
                the final chapter coverage feedback.
        """

        missing = []
        for item in pending.get("events", []):
            name = item.get("name")
            uid = self._bound_coverage_uid(item, "entity")
            if "covered_uid" not in item:
                uid = self._event_exists(name) if name else None
                log = self.layer.change_log
                if log is not None and uid:
                    cell = log.expected.get("entity:" + uid)
                    uid = uid if cell and cell.properties.get("type") == "事件" else None
                uid = self._bind_coverage_uid(item, "entity", uid)
            if name and not uid:
                missing.append(name)
        return missing

    def _coverage_updates(self, pending, surface_uid):
        """
            Collect property-update labels not verified by this chapter's change buffer.

            Args:
                pending (Mapping[str, Any]): Checklist with update rows. Example:
                    ``{"updates": [{"target": "林弦", "requested_key": "常驻地", "new_value": "旧城", "world_id": "W0"}]}``.
                surface_uid (Mapping[str, str]): Resolved entity surfaces; e.g.
                    ``{"林弦": "entity-42"}``.

            Returns:
                list[str]: Missing ``target.key`` labels in inventory order. If the current
                chapter did not write or skip the update, the example returns
                ``["林弦.常驻地"]``; a verified outcome returns ``[]``.

            Example:
                ``missing_updates = agent._coverage_updates(pending, surface_uid)`` prevents
                a prior graph value from falsely satisfying a new chapter transition.
        """

        missing = []
        for item in pending.get("updates", []):
            target, key = item.get("target"), item.get("requested_key")
            if not (target and key):
                continue
            label = f"{target}.{key}"
            uid = surface_uid.get(target) or self._resolve(target)
            if "covered_uid" in item:
                covered = self._bound_coverage_uid(item, "property")
            else:
                covered = uid and self._property_written(uid, item)
                if covered and item.get("property_uid"):
                    self._bind_coverage_uid(item, "property", item["property_uid"])
            if not covered:
                missing.append(label)
        return missing

    @staticmethod
    def _coverage_gap_map(missing_entities, missing_relations, missing_events,
                          missing_updates, unverifiable):
        """
            Build the stable coverage-gap mapping stored in chapter result diagnostics.

            Args:
                missing_entities (list[str]): Unresolved surfaces; e.g. ``["林弦"]``.
                missing_relations (list[str]): Missing exact edges; e.g.
                    ``["林弦 -LOCATED_IN-> 旧城"]``.
                missing_events (list[str]): Unresolved event names; e.g.
                    ``["林弦找到旧宅钥匙"]``.
                missing_updates (list[str]): Unverified property labels; e.g.
                    ``["林弦.常驻地"]``.
                unverifiable (list[dict[str, str]]): Graph read failures. Example:
                    ``[{"item": "林弦 -LOCATED_IN-> 旧城", "error": "TimeoutError: read timed out"}]``.

            Returns:
                dict[str, Any]: Mapping with keys ``entities``, ``relations``, ``events``,
                ``updates``, and ``unverifiable`` preserving supplied lists.

            Example:
                ``gaps = MemoryAgent._coverage_gap_map(["林弦"], [], ["林弦找到旧宅钥匙"], [], [])``
                is attached to the chapter result when those inventory items remain unresolved.
        """

        return {
            "entities": missing_entities,
            "relations": missing_relations,
            "events": missing_events,
            "updates": missing_updates,
            "unverifiable": unverifiable,
        }

    @staticmethod
    def _coverage_feedback(missing_entities, missing_relations, missing_events,
                           missing_updates):
        """
            Format a deterministic instruction for the extraction model to close coverage gaps.

            Args:
                missing_entities (list[str]): Surfaces not yet resolved; e.g. ``["林弦"]``.
                missing_relations (list[str]): Missing relation labels; e.g.
                    ``["林弦 -LOCATED_IN-> 旧城"]``.
                missing_events (list[str]): Missing events; e.g.
                    ``["林弦找到旧宅钥匙"]``.
                missing_updates (list[str]): Missing state transitions; e.g.
                    ``["林弦.常驻地"]``.

            Returns:
                str: Chinese retry instructions naming the missing buckets and reminding the
                model to use ``add_entity``, ``add_fact``, ``create_event``, or
                ``update_entity`` as appropriate. Empty lists contribute no section.

            Example:
                ``feedback = MemoryAgent._coverage_feedback([], [], ["林弦找到旧宅钥匙"], [])``
                produces retry text that asks the model to create that chapter-12 event.
        """

        parts = []
        if missing_entities:
            parts.append(
                f"未落库实体（新实体用 add_entity；已有实体按对齐身份确认存在，无需加泛称别名）：{missing_entities}"
            )
        if missing_relations:
            parts.append(
                f"未落库关系（先查图。若盘点错误，用 revise_inventory 按 R 编号修正或说明撤回依据；若已写入正确关系，只修正清单，禁止为通过验收补写错误边。否则用 add_fact）：{missing_relations}"
            )
        if missing_events:
            parts.append(f"未落库事件（需 create_event）：{missing_events}")
        if missing_updates:
            parts.append(
                "未记录的状态变化（需 update_entity(target, set_properties=[{key:…, values:[新值]}])，"
                "先 list_properties，再显式选择 reuse_existing/rename_canonical/keep_distinct；"
                f"复用时传 property_uid，只改 summary 不算）：{missing_updates}"
            )
        return "【覆盖自检提醒（仅一次）】" + "；".join(parts) + "。请核对缺口；再次宣布写完即接受，剩余缺口和答复进入审计。"

    def _refresh_coverage(self):
        """Recompute gaps from the open transaction, retaining satisfied UID bindings.

        This read-only check runs after each tool and before each model state is
        rendered. A deleted bound identity becomes a gap; it is never silently
        rebound to a different same-named object. No model call is made here.
        """
        pending = self.state.get("pending") or {}
        self._sync_inventory_property_outcomes()
        surfaces, entities = self._coverage_entities(pending)
        relations, unverifiable = self._coverage_relations(pending, surfaces)
        events = self._coverage_events(pending)
        updates = self._coverage_updates(pending, surfaces)
        gaps = self._coverage_gap_map(entities, relations, events, updates, unverifiable)
        self.state["coverage_gaps"] = gaps if any(gaps.values()) else {}
        return self.state["coverage_gaps"]

    async def _refresh_coverage_hook(self, ctx):
        self._refresh_coverage()

    async def _coverage_gate(self, agent):
        """Remind once on completion; later completion retains residual gaps in audit."""
        gaps = self._refresh_coverage()
        if not any(gaps.get(key) for key in ("entities", "relations", "events", "updates")) or self._gate_retries:
            return None
        self._gate_retries = 1
        return self._coverage_feedback(*(gaps[key] for key in ("entities", "relations", "events", "updates")))

    async def _coverage_hook(self, ctx: HookCtx):
        """
            Request another model turn after a tool-free response when coverage is incomplete.

            Args:
                ctx (HookCtx): Current after-model context. For example, chapter 12's final
                    answer has no tool calls after the model thinks the old-key extraction is
                    complete.

            Returns:
                Directive | None: ``Directive.reinvoke(feedback)`` when required items are
                missing, or ``None`` when tool calls remain or coverage passes. The retry
                text is stored in the directive's ``value``.

            Example:
                ``directive = await agent._coverage_hook(ctx)`` asks the model to add the
                missing chapter-12 key event before the run can complete.
        """
        if ctx.response.finish_reason == "length":
            return Directive.fail(AgentError(code="model_output_truncated", message="MemoryAgent 输出被截断；本章失败，不重试", phase="after_model"))
        if ctx.message.tool_calls:
            return None
        inventory_feedback = self.inventory_controller.completion_reminder()
        coverage_feedback = await self._coverage_gate(self)
        feedback = "\n".join(value for value in (inventory_feedback, coverage_feedback) if value)
        if feedback:
            return Directive.reinvoke(feedback)
        self.inventory_controller.audit_incomplete(ctx.message.content)
        log = self.layer.change_log
        if self._gate_retries and log is not None:
            log.operations.append({"operation": "coverage_reminder_completed",
                                   "remaining_gaps": dict(self.state.get("coverage_gaps") or {}),
                                   "model_answer": ctx.message.content})
        if self.review_lifecycle is not None:
            await self.review_lifecycle.finish()
        return None

    async def _check_staged_consistency(self, ctx):
        """Stop without another model request after a consistency failure."""
        self.layer.begin_model_iteration()
        try:
            self.layer.verify_net_changes()
        except Exception as exc:
            return Directive.fail(exc)
        return None

    def verify_changes(self, changes) -> None:
        """Verify the exact net payload against the still-open chapter transaction.

        Raises:
            ExtractionConsistencyError: Any mutation is unrecorded or differs from
                the final net projection. The orchestrator owns rollback.
        """
        self.layer.verify_net_changes(changes)

    # ---- structured chapter lifecycle ------------------------------------

    @staticmethod
    def _chapter_error(exc, *, phase):
        """
            Convert a chapter lifecycle exception into a stable ``AgentError`` envelope.

            Args:
                exc (Exception): Failure raised during a chapter phase; e.g.
                    ``TimeoutError("graph read timed out")``.
                phase (str): Lifecycle phase that failed; e.g. ``"prepare_chapter"``.

            Returns:
                AgentError: Uses code ``"chapter_lifecycle_failed"``, message
                ``"TimeoutError: graph read timed out"``, phase ``"prepare_chapter"``,
                ``retryable=False``, and cause type ``"TimeoutError"`` for the example.

            Example:
                ``error = MemoryAgent._chapter_error(exc, phase="prepare_chapter")`` puts a
                safe structured failure on the result without retaining the exception object.
        """
        return AgentError(
            code="chapter_lifecycle_failed",
            message=f"{type(exc).__name__}: {exc}",
            phase=phase,
            cause_type=type(exc).__name__,
        )

    def _prepare_chapter(self, chapter_id):
        """
            Reset transient extraction state and load bounded prior context for a chapter.

            Args:
                chapter_id (str): Normalized chapter ID; e.g. ``"ch.00012"``.

            Returns:
                None: Clears pending coverage and retry state, resets the chapter-local
                summary, and reloads pinned window messages.

            Example:
                ``agent._prepare_chapter("ch.00012")`` runs before model input so chapter
                11's pending inventory cannot leak into the new turn.
        """
        self.state.clear()
        self.state["current_chapter"] = chapter_id
        self.inventory_controller.reset()
        self.state["pending"] = {}
        self.state["collision_candidates"] = []
        self.state["collision_inspections"] = []
        self.state["collision_inspection_snapshots"] = {}
        self.state["collision_change_cursor"] = 0
        self.state["collision_gaps"] = {}
        self.state["collision_scan_errors"] = []
        self._gate_retries = 0
        self._collision_gate_retries = 0
        self.last_merges = []

        # Generic ReAct compression summaries are chapter-local. Cross-chapter
        # context comes exclusively from this deterministic bounded window.
        self.cm.reset(clear_summary=True)
        self._load_window()

    def _finalize_chapter(self, result, chapter_id, chapter_text):
        """
            Drain graph changes and attach coverage/window diagnostics to the result.

            Changes are drained on failures as well as successes. Only a completed result is
            added to the bounded window and eligible for optional collision repair.

            Args:
                result (AgentResult): Loop result; e.g.
                    ``AgentResult(status="completed", answer="chapter extracted", iterations=4)``.
                chapter_id (str): Normalized chapter ID; e.g. ``"ch.00012"``.
                chapter_text (str): Full source prose appended to the window on success.

            Returns:
                AgentResult: A replacement result whose output includes chapter ID, graph
                changes, gate retries, coverage gaps, merges, window/policy, and committed
                flag. Successful chapter 12 has ``output["chapter"] == "ch.00012"`` and
                ``output["window_committed"] is True``.

            Example:
                ``final = agent._finalize_chapter(loop_result, "ch.00012", chapter_12_text)``
                builds the result returned by ``invoke`` and shared with the after-chapter hook.
        """
        # Always drain: graph writes may precede a structured failure, and leaving
        # them buffered would contaminate the next chapter's report/ledger.
        if result.status == "completed":
            self.layer.verify_net_changes()
        if result.status == "completed" and self.layer.change_log is not None:
            self.layer.change_log.operations.extend({"operation": "orphan_new_entity", **row}
                                                    for row in orphan_entities(self.layer.change_log))
        operations = list(self.layer.change_log.operations) if self.layer.change_log is not None else []
        changes = self.layer.drain_changes()
        committed = result.status == "completed"
        if committed and self.cure:                    # heal surface-colliding splits
            changes = changes + self._repair_collisions(changes)
        if committed:
            # Push after cure so the durable entity log reflects merged identity.
            self._push_chapter(chapter_id, chapter_text, changes)
        output = dict(result.output)
        output.update({
            "chapter": chapter_id,
            "changes": changes,
            "operation_audit": operations,
            "gate_retries": self._gate_retries,
            "coverage_gaps": dict(self.state.get("coverage_gaps") or {}),
            "inventory_revisions": list(self.state.get("inventory_revisions") or []),
            "collision_candidates": list(self.state.get("collision_candidates") or []),
            "collision_gaps": dict(self.state.get("collision_gaps") or {}),
            "collision_scan_errors": list(self.state.get("collision_scan_errors") or []),
            "merges": list(self.last_merges),
            "wiki_changes": [
                dict(item)
                for item in getattr(self.memory_context, "pending_wiki_changes", ())
            ],
            "window": [
                w["chapter"] + ("" if w["has_text"] else "(log)")
                for w in self.chapter_window
            ],
            "window_policy": {
                "raw_text_k": self.raw_text_k,
                "entity_log_k": self.entity_log_k,
                "pinned_token_cap": self.pinned_token_cap,
                "pinned_tokens": self._window_tokens(),
            },
            "window_committed": committed,
        })
        output["extraction_diagnostics"] = extraction_diagnostics(changes, operations, output["coverage_gaps"]).record()
        if self.review_lifecycle is not None:
            cost = self.review_lifecycle.reviews.cost()
            output.update({"review_model_calls": cost.model_calls, "review_usage": cost.usage.to_dict(),
                           "review_fallback_summary": self.review_lifecycle.reviews.fallback_summary()})
            usage = Usage(**{key: value + cost.usage.to_dict()[key] for key, value in result.usage.to_dict().items()})
            return replace(result, output=output, usage=usage)
        return replace(result, output=output)

    async def invoke(self, invocation: AgentInvocation, verbose=True) -> AgentResult:
        """
            Extract one chapter through the typed Agent and chapter lifecycle boundary.

            The invocation must belong to this session, use mode ``"extract"``, provide a
            chapter ID in metadata, and contain non-empty user text. The lifecycle resets
            chapter state, runs hooks and ReAct, and then attaches changes/window diagnostics.

            Args:
                invocation (AgentInvocation): User message and chapter metadata; e.g.
                    ``AgentInvocation("invoke-tcjbf-ch12", agent.session_id, Message("user", chapter_12_text), mode="extract", metadata={"chapter_id": "ch.00012"})``.
                verbose (bool): Emit runner progress; use ``False`` for quiet batch ingestion.

            Returns:
                AgentResult: Status, answer, usage, iterations, optional error, and output.
                Finalized output contains ``chapter`` (str), ``changes`` (list),
                ``gate_retries`` (int), ``coverage_gaps`` (dict), ``merges`` (list),
                ``window`` (list), ``window_policy`` (dict), and ``window_committed`` (bool).
                On successful chapter 12 extraction, ``output["chapter"] == "ch.00012"``
                and ``output["window_committed"] is True``.

            Raises:
                TypeError: If the input is not an ``AgentInvocation``.
                ValueError: If session, mode, chapter metadata, or chapter text is invalid.

            Example:
                ``invocation = AgentInvocation("invoke-tcjbf-ch12", agent.session_id, Message("user", chapter_12_text), mode="extract", metadata={"chapter_id": "ch.00012"})``;
                then ``result = await agent.invoke(invocation, verbose=False)`` runs extraction
                before the orchestrator commits Workspace projections.
        """

        if not isinstance(invocation, AgentInvocation):
            raise TypeError("MemoryAgent.invoke() requires AgentInvocation")
        if invocation.session_id != self.session_id:
            raise ValueError("AgentInvocation session_id does not match MemoryAgent session")
        if invocation.mode != "extract":
            raise ValueError("MemoryAgent supports only mode='extract'")
        chapter_id = str(invocation.metadata.get("chapter_id", "")).strip()
        if not chapter_id:
            raise ValueError("MemoryAgent invocation metadata requires chapter_id")
        chapter_text = invocation.message.content
        if not chapter_text.strip():
            raise ValueError("MemoryAgent chapter text must not be empty")

        self._prepare_chapter(chapter_id)
        chapter = int(chapter_id.split(".")[-1])
        self.review_lifecycle = None
        if self.sentence_evidence or self.review_gateway is not None:
            index = segment_chapter(chapter, chapter_text)
            originals = CurrentEvidence(index, self.original_evidence)
        else:
            index = originals = None
        if self.sentence_evidence and index is not None:
            scope = ChapterEvidence(chapter, index.revision, index.segmenter_version, len(index.sentences), originals)
        else:
            scope = ChapterCognition(chapter)
        self.layer.begin_chapter(scope, invocation.invocation_id)
        self.layer.evidence_enricher = EvidenceEnricher(self.layer.reader, originals, self.novel_id)
        self.layer.read_chapter_body = lambda selected: self._read_chapter_body(selected, chapter, chapter_text)
        if self.review_gateway is not None and index is not None:
            self._begin_reviews(index, chapter_text)
        chapter_ctx = HookCtx(
            agent=self,
            invocation=invocation,
            state=self.state,
            chapter_id=chapter_id,
            chapter_text=chapter_text,
            phase="before_chapter",
        )
        self.hooks.freeze()
        result = None
        try:
            result = await self._run_chapter(
                invocation,
                chapter_id,
                chapter_text,
                chapter_ctx,
                verbose=verbose,
            )
        except asyncio.CancelledError:
            cancelled = AgentResult(
                status="aborted",
                output={"reason": "cancelled"},
            )
            cancelled = self._finalize_chapter(
                cancelled, chapter_id, chapter_text
            )
            chapter_ctx.update({
                "phase": "after_chapter",
                "result": cancelled,
                "changes": cancelled.output["changes"],
            })
            await self.hooks.fire("after_chapter", chapter_ctx)
            raise
        except Exception as exc:
            result = AgentResult(
                status="failed",
                error=self._chapter_error(exc, phase="chapter"),
            )

        result = await self._finish_chapter(
            result,
            chapter_id,
            chapter_text,
            chapter_ctx,
        )
        self.last_result = result
        return result

    async def _run_chapter(
        self,
        invocation: AgentInvocation,
        chapter_id: str,
        chapter_text: str,
        chapter_ctx: HookCtx,
        *,
        verbose: bool,
    ) -> AgentResult:
        """
            Fire the pre-chapter hook and run the generic ReAct extraction loop.

            Args:
                invocation (AgentInvocation): Validated request for this Agent session.
                chapter_id (str): Normalized chapter ID; e.g. ``"ch.00012"``.
                chapter_text (str): Raw prose; e.g. ``"林弦在旧宅发现一把陌生钥匙。"``.
                chapter_ctx (HookCtx): Lifecycle context created by ``invoke`` for this
                    chapter and mutable state.
                verbose (bool): Whether the runner emits progress output.

            Returns:
                AgentResult: A hook-selected terminal result or the ReAct runner result. A
                pre-hook abort returns status ``"aborted"`` with its reason; the continue path
                returns the loop's completed, failed, suspended, or max-iteration result.

            Example:
                ``loop_result = await agent._run_chapter(invocation, "ch.00012", chapter_12_text, chapter_ctx, verbose=False)``
                runs the model after the before-chapter hook chooses ``continue``.
        """
        directive = await self.hooks.fire("before_chapter", chapter_ctx)
        if directive.kind != "continue":
            if directive.kind == "abort":
                return AgentResult(
                    status="aborted",
                    output={"reason": str(directive.value or "")},
                )
            if directive.kind == "finish":
                return AgentResult(
                    status="completed",
                    answer=str(directive.value or ""),
                )
            value = directive.value
            exc = value if isinstance(value, Exception) else RuntimeError(
                f"invalid before_chapter directive: {directive.kind}"
            )
            return AgentResult(
                status="failed",
                error=self._chapter_error(exc, phase="before_chapter"),
            )

        body = f"【{chapter_id} 本章原文】\n{chapter_text}"
        citation_rule = ""
        if self.sentence_evidence:
            index = segment_chapter(int(chapter_id.split(".")[-1]), chapter_text)
            numbered = "\n".join(f"[s{s.number}] {s.text}" for s in index.sentences)
            body = f"【{chapter_id} 本章原文；revision={index.revision}；rules={index.segmenter_version}】\n{numbered}"
            citation_rule = "所有盘点项与写入 evidence 至少引用一句本章 [sN]。"
        prompt = (
            f"{body}\n\n{citation_rule}"
            "根据正文判断 status：narrated（直接叙述）、claimed（角色说法，须填 speaker）或 inferred（可从正文推出）。claimed/inferred 不能替换或结束历史版本；结束只能 narrated。"
            "update_fact 和 retract 不传 status/speaker/addressee。"
            "summary 只写本章新揭示的身份信息，一两句即可，经历放关系/事件。按原句重写，不在旧转述上添细节。"
            "发现本章错误请用返回的 change_id retract；历史错误走纠错。\n"
            f"【作用域】小说 {self.novel_id}；主世界 {self.primary_world_id}；"
            f"本章活跃世界 {list(self.active_world_ids)}。\n"
            "请按选定的盘点模式登记本章内容，"
            "再逐项 search-判-写。"
        )
        runtime_invocation = replace(
            invocation,
            message=Message("user", prompt),
        )
        return await self.runner.run(
            runtime_invocation,
            verbose=verbose,
        )

    async def _finish_chapter(
        self,
        result: AgentResult,
        chapter_id: str,
        chapter_text: str,
        chapter_ctx: HookCtx,
    ) -> AgentResult:
        """
            Finalize the loop result and invoke the after-chapter hook.

            Args:
                result (AgentResult): Loop result, e.g.
                    ``AgentResult(status="completed", answer="chapter extracted", iterations=4)``.
                chapter_id (str): Normalized chapter ID; e.g. ``"ch.00012"``.
                chapter_text (str): Source prose used for a successful window append.
                chapter_ctx (HookCtx): Mutable context for this chapter lifecycle.

            Returns:
                AgentResult: Final result after change draining and lifecycle metadata. If the
                after-chapter hook raises, the returned status is ``"failed"`` and the error
                phase is ``"after_chapter"``.

            Example:
                ``final = await agent._finish_chapter(loop_result, "ch.00012", chapter_12_text, chapter_ctx)``
                is the value ``invoke`` stores as ``agent.last_result``.
        """
        try:
            result = self._finalize_chapter(result, chapter_id, chapter_text)
        except Exception as exc:
            result = AgentResult(
                status="failed",
                answer=result.answer,
                usage=result.usage,
                iterations=result.iterations,
                error=self._chapter_error(exc, phase="after_chapter"),
                output={**result.output, "chapter": chapter_id, "window_committed": False,
                        "operation_audit": list(self.layer.change_log.operations)
                        if self.layer.change_log is not None else []},
            )

        chapter_ctx.update({
            "phase": "after_chapter",
            "result": result,
            "changes": result.output.get("changes", []),
        })
        try:
            directive = await self.hooks.fire("after_chapter", chapter_ctx)
            if directive.kind != "continue":
                raise RuntimeError("after_chapter hooks must not route execution")
        except Exception as exc:
            result = AgentResult(
                status="failed",
                answer=result.answer,
                usage=result.usage,
                iterations=result.iterations,
                error=self._chapter_error(exc, phase="after_chapter"),
                output=dict(result.output),
            )
        return result
