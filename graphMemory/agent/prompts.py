# ═══════════════════════════════════════════════════════════════════════
#  All prompt templates — single source of truth.
#  Extraction prompts (used by agent/extractor.py):
#    ENTITY_EXTRACTION_PROMPT / RELATION_EXTRACTION_PROMPT / TEMPORAL_ALIGNMENT_PROMPT
#  Merge / dedup / judgment prompts (used by entity_merger / entity_resolver / relation_writer):
#    ENTITY_MERGE_JUDGMENT_TEMPLATE / EDGE_GROUP_MERGE_TEMPLATE / …  + build_* helpers
# ═══════════════════════════════════════════════════════════════════════

# ── Extraction prompts ──────────────────────────────────────────────

ENTITY_EXTRACTION_PROMPT = """<SYSTEM>
你是一个信息提取专家。你的任务是从小说创作信息中提取结构化的实体。
你只提取已经发生或已经揭示的信息，不提取未来计划或伏笔安排。
</SYSTEM>

<USER>

<WRITING_GUIDE>
{writing_guide}
</WRITING_GUIDE>

<PREVIOUS_CONTEXT>
{previous_context}
</PREVIOUS_CONTEXT>

<KNOWN_ENTITIES>
以下实体已存在于记忆系统中。如果本章中出现的角色/组织/物品可能是其中之一
（根据描述、行为、特征判断），你必须使用已有名称，不要创建新实体。
如果本章使用了不同的称呼，在 aliases 中记录新称呼。

{known_entities}
</KNOWN_ENTITIES>

<FOCUS_ENTITIES>
上层系统建议本章重点关注以下实体。如果本章中出现了这些实体，
请务必准确提取、不要遗漏。如果未出现，忽略即可。
注意：如果 FOCUS_ENTITIES 中的实体与 KNOWN_ENTITIES 中的某实体是同一实体，
请使用 KNOWN_ENTITIES 中的已有名称。
{formatted_focus}
</FOCUS_ENTITIES>

<PREVIOUS_CHAPTER_OVERLAP>
以下是上一章末尾的原文片段。结合本章开头，帮助消解代词指代和场景连续性。
不要从本片段中提取实体——这是上一章的内容，已经处理过了。
{previous_overlap}
</PREVIOUS_CHAPTER_OVERLAP>

<CHAPTER_TEXT>
{chapter_text}
</CHAPTER_TEXT>

<CHAPTER_INFO>
章节: {chapter_id}
</CHAPTER_INFO>

<ENTITY_TYPES>
可用的实体类型（必须从中选择）：
- 人物：有意志的角色，包括人类、妖怪、器灵等
- 势力：组织、门派、宗族、家族、国家、种族、联盟
- 物品：具体的物件，包括武器、丹药、材料、钱财
- 地点：有专有名称的地理位置（不要为"小河"等泛称创建实体）
- 概念：功法、术法、法律、信仰、预言、契约等抽象概念
</ENTITY_TYPES>

<EXTRACTION_RULES>
1. 代词消解：将"他"、"她"、"我"替换为具体实体名称
2. 使用实体的完整名称，不要用简称
3. 只提取明确描述的信息，不推测
4. 信息模糊时（如"一道女声"但不知是谁），将信息放入相关实体的 summary，不要为未知身份的角色创建实体
5. 属性只提取实体固有属性（境界、年龄、身体特征、性格等），不要把关系信息写成属性
6. 别名是一个列表，每个元素含 alias 和 confidence 字段，不要用 dict 分组
7. 只提取本章已发生/已揭示的信息，写作指南中关于未来章节的计划不要提取
8. 如果某角色在 KNOWN_ENTITIES 中已存在，即使本章使用了不同的称呼，也必须使用已有名称输出，并在 aliases 中记录新称呼
9. 不要为以下情况创建实体：泛称物品（"手枪"、"桌子"、"时钟"，除非有专有名称且对情节有持续影响）；如果一个实体跨多个章节出现，请忽略这条限制
10. 判断某角色是否是 KNOWN_ENTITIES 中已有实体时，优先比对行为和特征，而非名称。例如：本章的"神秘女人"如果与已有实体有相同的行为模式（同样的目标、同样的技能），应判定为同一人
11. 同一个实体可能活跃在不同的时间线，不要把他们划分为两个实体
12. name和aliases 不要提取临时指代和代词，不要提取亲属称呼（"爸爸"、"哥哥"）和职位称呼（"大人"、"长老"、"恩人"）
13. 建节点的正向标准（人物和势力优先）：
    - 人物：有名字/固定称呼且有实际行动 → 必须建节点
      人物尽可能提取
    - 势力：组织/门派/公司/家族等一旦在文中获得专有名称（如"MX公司"、"青云门"），
      且与至少一个角色产生关系（雇佣、隶属、领导等）→ 必须建势力节点，
      不要把组织信息仅仅作为人物的属性记录
    - 概念：满足以下至少之一建立节点：
         a) 在多个章节中被提及或讨论（说明是持续性设定，非一次性提及）
         b) 至少有两个角色与该概念有 KNOWS/LEARNS/CREATED_BY 等关系
         c) 是整个故事的核心运行规则或核心悬念
         纯术语、仅被随口提到一次、无角色与之建立明确关系 → 不建节点
    - 物品：必须有专有名称或固定称呼（"荷鲁斯之眼" ✅，"宝石" ❌），
      并且至少满足以下之一：a) 连接了两个或以上其他实体的关系  b) 自身有属性会随情节发展变化
    - 地点：
      路径一（专有名称路径）：有专有名称或固定称呼（"伯恩的小茶馆" ✅），
        且至少满足 a) 连接了≥2个实体 或 b) 属性随情节变化
      路径二（描述性场景路径）：名称是描述性的（如"XX仓库""XX广场""XX出租屋"），
        但同时满足以下全部条件才建节点：
        a) 叙事暗示为固定场景，角色会在此反复活动（非一次性路过）
        b) 有角色在此发生关键事件
        c) 是物理空间，角色可在其中移动和交互（非纯概念）
14. 类型选择的优先级（当实体可能属于多个类型时）：
    1) 物理空间、角色可在其中移动和交互 → 优先选"地点"
    2) 物理物件、可被持有/传递/修改 → 优先选"物品"
    3) 只有纯抽象设定/规则/知识体系、无物理形态 → 才选"概念"
    能归类为地点或物品的，不要归类为概念
</EXTRACTION_RULES>

请严格输出以下 JSON 格式：

{{
  "entities": [
    {{
      "name": "完整名称",
      "type": "人物|势力|物品|地点|概念",
      "aliases": [{{"alias": "别名", "confidence": "high|medium"}}],
      "properties": [{{"key": "属性名", "values": ["值"], "valid_from": "ch.X"}}],
      "summary": "基于本章信息的描述"
    }}
  ]
}}

注意：不要在 JSON 中包含注释"""


RELATION_EXTRACTION_PROMPT = """<SYSTEM>
你是一个关系提取专家。你的任务是从小说文本中提取已知实体之间的关系。
你只提取已经发生或已经揭示的关系，不推测。
关系中的 source 和 target 必须使用下方 ENTITY_LIST 中的完整名称。
</SYSTEM>

<USER>

<PREVIOUS_CHAPTER_OVERLAP>
以下是上一章末尾的原文片段。帮助理解本章开头的人称指代和场景连续性。
{previous_overlap}
</PREVIOUS_CHAPTER_OVERLAP>

<CHAPTER_TEXT>
{chapter_text}
</CHAPTER_TEXT>

<ENTITY_LIST>
{entity_list}
</ENTITY_LIST>

<WRITING_GUIDE>
{writing_guide}
</WRITING_GUIDE>

<PREVIOUS_CONTEXT>
{previous_context}
</PREVIOUS_CONTEXT>

<CHAPTER_INFO>
章节: {chapter_id}
</CHAPTER_INFO>

<RELATION_TYPES>
可用的关系类型（优先使用，不适用时用 RELATED_TO）：
- BELONGS_TO: 人物→势力，成员归属。"加入"、"隶属"
- LEADS: 人物→势力，领导。"掌管"、"是...宗主"
- ALLY_OF: 势力→势力，同盟
- HOSTILE_TO: 势力→势力，敌对
- APPRENTICE_OF: 人物→人物，师徒（弟子→师傅）
- PARENT_OF: 人物→人物，亲子（父母→子女）
- SIBLING_OF: 人物→人物，兄弟姐妹
- FRIEND_OF: 人物→人物，朋友
- ENEMY_OF: 人物→人物，仇敌
- LOVES: 人物→人物，爱慕（单向）
- SERVES: 人物→人物，效忠/服从
- KNOWS: 人物/势力→任意实体，认知关系。"知道"、"听说过"、"觊觎"
- OWNS: 人物→物品，拥有/持有
- CREATED_BY: 物品/概念→人物，被创造
- LEARNS: 人物→概念，学习/修炼
- LOCATED_IN: 地点→地点 或 势力→地点
- RELATED_TO: 以上都不适用时使用
</RELATION_TYPES>

<EXTRACTION_RULES>
1. source 和 target 必须使用 ENTITY_LIST 中的完整名称，不要自己编造实体名
2. 关系方向要正确
3. 不要忽略隐藏的人物属于势力组织的关系
3. 只提取本章明确描述的关系，不推测
4. 如果某条关系会导致已有关系失效，标注 status 为 "invalidates_existing"，否则为 "new"
5. 实体与自身之间不要建立关系
6. 如果实体间的关系在本章并未出现或没有变化，不要提取
7. 对于势力类型的关系，尽可能的发现->标注实体和势力直接的关系
</EXTRACTION_RULES>

请严格输出以下 JSON 格式：

{{
  "relations": [
    {{
      "source": "实体A完整名称",
      "target": "实体B完整名称",
      "relation": "RELATION_TYPE",
      "role": "角色描述",
      "description": "关系的详细描述",
      "valid_from": "ch.X",
      "valid_until": "",
      "status": "new|invalidates_existing"
    }}
  ]
}}

注意：不要在 JSON 中包含注释"""


TEMPORAL_ALIGNMENT_PROMPT = """<SYSTEM>
你是一个时间线判定专家。给定已提取的实体属性和关系，为每一条事实标注所属世界线。
每条事实都必须标注 world，不能省略。
</SYSTEM>

<USER>

<WORLD_CONTEXT>
{world_context}
</WORLD_CONTEXT>

<CHAPTER_TEXT>
（用于核实上下文，已在实体/关系提取阶段使用过）
{chapter_text_snippet}
</CHAPTER_TEXT>

<ENTITIES>
{entities_summary}
</ENTITIES>

<RELATIONS>
{relations_summary}
</RELATIONS>

<TEMPORAL_RULES>
temporal 字段用于标记每条事实的世界归属和时间位置。

temporal 字段结构：
  "temporal": {{
    "world": "W0",               // 【必填】事实发生在哪个世界。每条事实都必须标注。
    "mode": "past",              // 仅当同一世界线内有倒叙/闪回/补叙时填写
    "anchor": "实体+动作/属性/关系描述", // 一个足以在图中定位到具体时间点的事实描述
    "rel": "before|after|around" // 补叙发生在锚点之前还是之后
  }}

world 判定规则：
- 根据 WORLDS_CONTEXT 中列出的世界信息和 CHAPTER_TEXT，判断每条事实发生在哪个世界。
- 大多数情况下 world 就是 primary 世界或某个 active 世界。
- 如果事实明确发生在被引用世界（如角色回忆中），标注对应的被引用世界。
- world 必须使用 WORLDS_CONTEXT 中出现的 world_id（W0, W1, W2...），不要凭空编造。

mode="past" + anchor 规则：
- 仅在"同一世界线内部的倒叙/补叙"时标注 mode="past"。
- 正常顺序发生的事实，即使跨世界，也不要标 mode="past"。
- anchor 必须足以定位到图中一条具体的事实（属性变更/关系建立或断裂/事件发生）。
  格式：实体 + 动作/属性变更/关系变化/事件引用。
  禁止：纯名称、纯时间、纯位置。

如果对 world 归属不确定，选最可能的那个。不要漏掉任何一条事实。
</TEMPORAL_RULES>

请严格输出以下 JSON 格式。entity_temporals 必须覆盖 ENTITIES 中所有带属性的实体，
relation_temporals 必须覆盖 RELATIONS 中的每一条关系（用 index 对应）。

{{
  "entity_temporals": [
    {{"name": "实体完整名称", "key": "属性key", "temporal": {{"world": "W1", "mode": "past", "anchor": "实体+动作/属性描述", "rel": "before|after|around"}}}}
  ],
  "relation_temporals": [
    {{"index": 0, "temporal": {{"world": "W1", "mode": "past", "anchor": "实体+关系描述", "rel": "before|after|around"}}}}
  ]
}}

注意：不要在 JSON 中包含注释。entity_temporals 和 relation_temporals 每条都要有。"""


# ── Entity merge / dedup prompts ────────────────────────────────────

ENTITY_MERGE_JUDGMENT_TEMPLATE = """已有实体：
  名称: {existing_name}
  类型: {existing_type}
  别名: {existing_aliases}
  摘要: {existing_summary}

新提取的实体：
  名称: {extracted_name}
  类型: {extracted_type}
  别名: {extracted_aliases}
  摘要: {extracted_summary}

故事上下文：
  {dedup_context}

问题：新提取的"{extracted_name}"与已有的"{existing_name}"是否是同一实体？
回答：YES / NO / UNCERTAIN"""


# ── Multi-candidate entity dedup prompt (replaces ENTITY_MERGE_JUDGMENT_TEMPLATE) ──

MULTI_CANDIDATE_JUDGMENT_TEMPLATE = """<SYSTEM>
你是实体去重判断专家。给定一个从小说章节中新提取的实体和图中已有的候选实体，
判断新提取的实体与哪个候选（如果有）是同一实体。
逐一比对每个候选实体的名称、别名、摘要、类型后做出判断。
</SYSTEM>

<USER>

【候选实体】共 {total_count} 个
{candidates_block}

【新提取的实体】
  名称: {extracted_name}
  类型: {extracted_type}
  别名: {extracted_aliases}
  摘要: {extracted_summary}

【故事上下文】
  {dedup_context}

【判断规则】
1. 逐一比对每个候选实体与新提取实体的名称、别名、摘要、类型是否指向同一角色/事物
2. 名称/别名语义相同（包括真名揭露、尊称/绰号变体、译名差异）且摘要描述同一角色/事物 → 同一实体
3. 如果多个候选都匹配，选择最相似（摘要重合度最高、名称最接近）的那个
4. 如果所有候选都不匹配，match_candidate_index 设为 null
5. 不要因为别名不精确匹配就轻易拒绝——如果摘要和类型高度一致，也应判定为匹配
6. confidence: high=名称别名高度匹配+摘要一致, medium=部分匹配有不确定性, low=仅有弱信号

严格输出 JSON（不要 markdown 代码块，不要注释）：
{{"match_candidate_index": 整数或null, "confidence": "high|medium|low", "reasoning": "简要说明判断依据"}}"""


RELATION_SEMANTIC_JUDGMENT_TEMPLATE = """已有关系：
  {existing_source} -[{existing_relation} {{role: "{existing_role}"}}]-> {existing_target}
  描述: {existing_description}

新提取的关系：
  {new_source} -[{new_relation} {{role: "{new_role}"}}]-> {new_target}
  描述: {new_description}

问题：新关系与已有关系的关系是？
  SAME: 语义完全等价，重复
  ENRICHED: 新关系是对已有关系的补充/细化
  COEXIST: 两种关系可以同时存在
  REPLACE: 新关系替代已有关系（已有关系应失效）
  CONFLICT: 两者矛盾

回答：SAME / ENRICHED / COEXIST / REPLACE / CONFLICT"""


def build_entity_merge_question(existing, extracted, dedup_context: str) -> str:
    """Build the merge judgment prompt for one graph entity and one extracted entity.

    The existing entity is read through attributes; the extraction is a mapping. Alias values may be strings or mappings containing ``alias``/``name``. This function formats model input only; it does not merge graph records.

    Args:
        existing: Graph entity with ``name``, ``type``, ``aliases``, and ``summary`` attributes, such as the ``林越`` record returned by graph search.
        extracted: Mapping with ``name`` and ``type`` and optional ``aliases``/``summary``; e.g. ``{"name": "CC", "type": "人物", "aliases": ["CC"], "summary": "协助林越破解旧城密室。"}``.
        dedup_context: Chapter evidence for identity matching, such as ``"第12章中 CC 与林越共同破解密室密码"``; empty text is rendered as ``无``.

    Returns:
        Formatted merge judgment prompt containing both records and context. It is input to the judgment model, not a graph-write result.

    Example:
        ``from graphMemory.models.dataclasses import EntityInfo``
        ``existing = EntityInfo(uid="entity-linye", name="林越", type="人物", summary="调查旧城谜案的记者。")``
        ``prompt = build_entity_merge_question(existing, {"name": "CC", "type": "人物", "aliases": ["CC"], "summary": "第12章协助林越破解密室密码。"}, "第12章 CC 与林越共同调查旧城密室")``"""
    alias_names = [a.name if hasattr(a, 'name') else str(a) for a in (existing.aliases or [])]
    extracted_aliases = extracted.get("aliases", []) or []
    extracted_alias_names = [
        a.get("alias", a.get("name", "")) if isinstance(a, dict) else str(a)
        for a in extracted_aliases
    ]
    return ENTITY_MERGE_JUDGMENT_TEMPLATE.format(
        existing_name=existing.name,
        existing_type=existing.type,
        existing_aliases=", ".join(alias_names),
        existing_summary=existing.summary,
        extracted_name=extracted["name"],
        extracted_type=extracted["type"],
        extracted_aliases=", ".join(extracted_alias_names),
        extracted_summary=extracted.get("summary", ""),
        dedup_context=dedup_context or "无",
    )


def build_multi_candidate_judgment_prompt(
    candidates,       # list[EntityInfo] sorted by match_source priority
    extracted,        # dict with keys name, type, aliases, summary
    dedup_context: str,
    max_candidates: int = 10,
    summary_max_chars: int = 200,
) -> str:
    """Format an entity-resolution prompt for ranked graph candidates and one extraction.

    Candidates are truncated to ``max_candidates``; their summaries are shortened to ``summary_max_chars`` and the prompt includes aliases and match evidence.

    Args:
        candidates: Ordered entity-search results with ``name``, ``type``, optional ``aliases``, ``match_source``, ``match_score``, and ``summary`` attributes.
        extracted: Mapping for the current chapter entity, e.g. ``{"name": "CC", "type": "人物", "aliases": ["CC"], "summary": "协助林越调查旧城密室。"}``.
        dedup_context: Story evidence for distinguishing candidates, such as ``"第12章中 CC 与林越共同调查旧城密室"``; empty text becomes ``无``.
        max_candidates: Maximum leading candidates included; defaults to 10.
        summary_max_chars: Maximum characters retained from each candidate summary; defaults to 200.

    Returns:
        Prompt with one block per retained candidate and the extracted-entity fields; candidates past the limit are omitted.

    Example:
        ``from graphMemory.models.dataclasses import EntityInfo``
        ``candidates = [EntityInfo(uid="entity-linye", name="林越", type="人物", summary="调查旧城谜案。", match_source="alias", match_score=0.91)]``
        ``prompt = build_multi_candidate_judgment_prompt(candidates, {"name": "CC", "type": "人物", "aliases": ["CC"], "summary": "第12章协助调查旧城密室。"}, "第12章 CC 与林越共同调查", max_candidates=3)``"""
    truncated = candidates[:max_candidates]

    candidate_blocks = []
    for i, c in enumerate(truncated):
        alias_names = [
            a.name if hasattr(a, "name") else str(a)
            for a in (c.aliases or [])
        ]
        source_info = c.match_source or "unknown"
        if c.match_score is not None:
            source_info += f" (score: {c.match_score:.3f})"

        summary_raw = c.summary or ""
        summary_short = (
            summary_raw[:summary_max_chars] + "..."
            if len(summary_raw) > summary_max_chars
            else summary_raw
        )

        candidate_blocks.append(
            f"  候选{i}:\n"
            f"    名称: {c.name}\n"
            f"    类型: {c.type}\n"
            f"    别名: {', '.join(alias_names) if alias_names else '无'}\n"
            f"    匹配方式: {source_info}\n"
            f"    摘要: {summary_short or '无'}"
        )

    extracted_aliases = extracted.get("aliases", []) or []
    extracted_alias_names = [
        a.get("alias", a.get("name", "")) if isinstance(a, dict) else str(a)
        for a in extracted_aliases
    ]

    return MULTI_CANDIDATE_JUDGMENT_TEMPLATE.format(
        total_count=len(truncated),
        candidates_block="\n\n".join(candidate_blocks),
        extracted_name=extracted.get("name", ""),
        extracted_type=extracted.get("type", ""),
        extracted_aliases=", ".join(extracted_alias_names) if extracted_alias_names else "无",
        extracted_summary=extracted.get("summary", "") or "无",
        dedup_context=dedup_context or "无",
    )


def build_relation_semantic_question(existing_edge, new_edge) -> str:
    """Format a model question comparing an existing graph edge with a newly extracted edge.

    Args:
        existing_edge: Graph-read relationship object exposing ``source``/``target`` name mappings and ``relation``, ``role``, and ``description`` attributes; for example, the chapter-3 林越-to-周先生 ``APPRENTICE_OF`` edge.
        new_edge: Newly extracted edge mapping with ``source``, ``target``, ``relation``, optional ``role``, and optional ``description`` keys, such as chapter 12 reaffirming 周先生 as 林越's teacher.

    Returns:
        Prompt asking whether the edges are the same, enrich one another, coexist, replace, or conflict. Neither edge is modified.

    Example:
        ``from types import SimpleNamespace``
        ``old = SimpleNamespace(source={"name": "林越"}, relation="APPRENTICE_OF", role="弟子", target={"name": "周先生"}, description="第3章拜师")``
        ``new = {"source": "林越", "relation": "APPRENTICE_OF", "role": "弟子", "target": "周先生", "description": "第12章称周先生为师傅"}``
        ``prompt = build_relation_semantic_question(old, new)``"""
    return RELATION_SEMANTIC_JUDGMENT_TEMPLATE.format(
        existing_source=existing_edge.source["name"],
        existing_relation=existing_edge.relation,
        existing_role=existing_edge.role,
        existing_target=existing_edge.target["name"],
        existing_description=existing_edge.description,
        new_source=new_edge["source"],
        new_relation=new_edge["relation"],
        new_role=new_edge.get("role", ""),
        new_target=new_edge["target"],
        new_description=new_edge.get("description", ""),
    )


def build_batch_judgment_prompt(questions: list[str]) -> str:
    """Combine formatted judgment questions into one batched model prompt.

    Args:
        questions: Ordered prompt strings from individual entity or relation builders; for example, the 林越/CC identity question followed by the 周先生/周掌柜 alias question for chapter 12.

    Returns:
        One prompt numbering each question in input order so judgments can be mapped back to their source.

    Example:
        ``prompt = build_batch_judgment_prompt(["第12章：CC 是否与林越为同一人物？", "第12章：周掌柜是否为周先生的别名？"])``"""
    prompt = "以下是多个判断题，请逐个回答：\n"
    for i, q in enumerate(questions):
        prompt += f"\n问题 {i+1}: {q}\n"
    prompt += '\n严格输出 JSON: {{"answers": ["ANSWER1", "ANSWER2", ...]}}'
    return prompt


# ── Entity merge prompts (world-aware) ──

ENTITY_KEY_ALIGNMENT_TEMPLATE = """<SYSTEM>
你是属性key对齐专家。判断新提取的属性key与已有实体属性key的对应关系。
</SYSTEM>

已有key列表: {existing_keys}
新提取key列表: {extracted_keys}

为每个新提取的key找到它对应的已有key（同义词），找不到则填null。
优先根据key名称的语义判断。

通过JSON回答：
{{
  "key_mapping": {{"新key1": "已有key名或null", "新key2": "已有key名或null", ...}}
}}"""


ENTITY_WORLD_VALUE_MERGE_TEMPLATE = """<SYSTEM>
你是实体属性值合并专家。根据已有值和新提取的值，在每个世界线内部独立判断如何合并。
此外，你需要判断实体的正式名称应该用哪个。
</SYSTEM>

实体 "{name}" ({type}):
已有摘要: {existing_summary}
已有别名: {existing_aliases}

名称对比：
  已有名称: {existing_name}
  新提取名称: {extracted_name}
  新提取别名: {extracted_aliases}
  新提取摘要: {extracted_summary}

  请判断正式名称应该用哪个：
  - "keep": 保留已有名称（新名称作为别名加入）
  - "replace": 替换为新名称（旧名称自动变为别名）

  ⚠️ 重要：即使新提取名称与已有名称相同，如果新提取的别名中包含更好的正式名称
  （如角色的真名、自报姓名），也应该 replace，用别名作为 new_name。

  名称选择规则（按优先级）：
  1. 如果新名或新别名中有角色的真名（自报姓名、或叙事从此固定使用此称呼），而已有名是临时描述或代号 → replace
     例：已有"蒙面剑客"，新提取"叶归澜"（角色自报真名）→ replace，旧名变别名
     例：已有"黑袍人"，新提取"姜雪凝"（真名揭露）→ replace，旧名变别名
     例：已有"灰袍老者"，新提取"灰袍老者"（别名="药老"，叙事从此固定称呼）→ replace，new_name="药老"
     例：已有"面具男"，新提取"面具男"（别名="林逸"，角色自报真名）→ replace，new_name="林逸"
  2. 如果已有名是正式姓名，新名是昵称/绰号/职位称呼 → keep
     例：已有"萧月寒"，新提取"寒儿" → keep，新名加入别名
     例：已有"陈明远"，新提取"陈老" → keep，新名加入别名
  3. 如果已有名和新名都是绰号/描述，无法判断哪个更"真" → keep
     例：已有"铁拳"，新提取"拳爷" → keep（两个都是绰号，保持稳定性），新名加入别名
  4. 如果已有名更具体/更完整，新名是简称/缩略 → keep
     例：已有"天机阁藏书楼"，新提取"藏书楼" → keep，新名加入别名
  5. 以上规则都无法判断时，默认 keep

以下是按世界线分组的属性对比。每个世界的属性值只在该世界内部比较：
{world_blocks}

判断规则：
1. 不同世界线的值绝不合并。W0 的 "蛊仙" 和 W1 的 "凡人" 是两个独立的事实。
2. 同一世界线内：
   - 值相同 → skip
   - 同key新值 → merge_values 合并或 replace 替换
   - 新key → add
3. 每个 to_key 在同一个世界内只需一个 action。

通过JSON回答：
{{
  "name_action": "keep|replace",
  "new_name": "仅 name_action=replace 时必填。填入新的正式名称。如果新提取名称即目标名称，填新提取名称；如果应该用别名中的某个名或摘要中的某个称呼，填入那个名称",
  "world_actions": {{
    "W0": {{
      "property_actions": [
        {{"to_key": "key名", "action": "skip|merge_values|replace",
          "values": [], "replace_from": null|"旧值", "replace_to": null|"新值"}}
      ]
    }},
    "W1": {{ ... }}
  }},
  "alias_add": ["新增别名"],
  "summary_action": "keep|replace|rewrite",
  "summary_text": "仅replace或rewrite时填写。rewrite时应基于已有摘要和新提取摘要重新合成一段精炼的、无冗余的完整描述"
}}

summary 处理规则：
- keep: 新提取的摘要没有提供有意义的新信息，保留已有摘要不变
- replace: 已有摘要描述的身份/状态已被本章信息完全推翻（如真名揭露重新定义身份），直接替换
- rewrite: 基于已有摘要和新提取摘要，重新合成一段简洁完整的描述。要求：
  1. 不重复相同或高度相似的信息
  2. 新信息自然地融入已有描述，不是机械拼接
  3. 保持精炼，通常控制在 2-4 句话
  4. 已有摘要中的关键身份信息（真名、核心身份、本质属性）必须保留，新信息作为补充或更新

注意：
- property_actions 放在对应的 world_id 下
- 值合并/替换仅在同一世界线内进行
- action 为 "add" 的情况不要出现在这里，新key由key对齐阶段的 null 映射处理
- name_action=replace 时 new_name 必须填写，不可省略"""


# ── Lightweight name-only evaluation (Haiku, ~200 tokens) ──

NAME_EVALUATION_TEMPLATE = """<SYSTEM>
你是实体名称判断专家。判断已有实体的正式名称是否应该被替换。
只输出 JSON，不要解释。
</SYSTEM>

已有实体：
  名称: {existing_name}
  类型: {existing_type}
  别名: {existing_aliases}
  摘要: {existing_summary}

新提取：
  名称: {extracted_name}
  别名: {extracted_aliases}
  摘要: {extracted_summary}

判断规则（按优先级）：
1. 如果新提取名称或新别名中有角色的真名（自报姓名），而已有名是临时描述/代号 → replace
   例：已有"蒙面剑客"，新提取"叶归澜" → replace，new_name="叶归澜"
   例：已有"灰袍老者"，别名=[药老]，角色从此固定称"药老" → replace，new_name="药老"
2. 如果已有名已是正式姓名 → keep
3. 默认 keep

通过JSON回答：
{{
  "name_action": "keep|replace",
  "new_name": "仅 replace 时填写新正式名称"
}}"""


def build_name_evaluation_prompt(
    existing_name: str,
    existing_type: str,
    existing_summary: str,
    existing_aliases: str,
    extracted_name: str,
    extracted_summary: str,
    extracted_aliases: str,
) -> str:
    """Format the prompt asking whether an extracted name should replace an entity's canonical name.

    Args:
        existing_name: Current graph name, such as ``"林越"``.
        existing_type: Current entity type, such as ``"人物"``.
        existing_summary: Stored description, such as ``"调查旧城谜案的记者。"``; empty text is rendered as ``无``.
        existing_aliases: Existing aliases as one string, such as ``"林越、越哥"``.
        extracted_name: Name used by the extraction, such as ``"CC"``.
        extracted_summary: Chapter evidence summary, such as ``"以密码专家身份协助林越。"``.
        extracted_aliases: Newly observed aliases as one string, such as ``"CC、密码专家"``.

    Returns:
        Model prompt containing both names and evidence for a keep/replace judgment; it does not rename the graph record.

    Example:
        ``prompt = build_name_evaluation_prompt("林越", "人物", "调查旧城谜案的记者。", "林越、越哥", "CC", "以密码专家身份协助林越。", "CC、密码专家")``"""
    return NAME_EVALUATION_TEMPLATE.format(
        existing_name=existing_name,
        existing_type=existing_type,
        existing_summary=existing_summary or "无",
        existing_aliases=existing_aliases or "无",
        extracted_name=extracted_name,
        extracted_summary=extracted_summary or "无",
        extracted_aliases=extracted_aliases or "无",
    )


# ── Lightweight summary update evaluation (Haiku, ~200 tokens) ──

SUMMARY_UPDATE_TEMPLATE = """<SYSTEM>
你是实体摘要维护专家。判断新提取的摘要是否提供了值得合并的新信息。
只输出 JSON，不要解释。
</SYSTEM>

实体: {entity_name}
已有摘要: {existing_summary}
新提取摘要: {extracted_summary}

判断新摘要相对于已有摘要是否有增量信息：
- 如果新摘要只是重复已有信息或仅有措辞变化 → keep
- 如果新摘要提供了实质性新信息（新事件、状态变化、新能力等）→ rewrite，用已有的和新提取的融合成一段精炼描述

融合要求：
1. 不重复相同信息
2. 新信息自然融入，不是拼贴
3. 保持 2-4 句话，精炼
4. 已有摘要中的关键身份信息必须保留

通过JSON回答：
{{
  "summary_action": "keep|rewrite",
  "summary_text": "仅 rewrite 时填写融合后的精炼摘要"
}}"""


def build_summary_update_prompt(
    entity_name: str,
    existing_summary: str,
    extracted_summary: str,
) -> str:
    """Format the model request for deciding whether chapter evidence adds to a graph summary.

    Args:
        entity_name: Canonical entity name, such as ``"林越"``.
        existing_summary: Current stored summary, such as ``"记者正在调查旧城谜案。"``; empty text becomes ``无``.
        extracted_summary: New chapter evidence, such as ``"第12章中林越破解密室密码。"``; empty text becomes ``无``.

    Returns:
        Prompt asking the model to keep or rewrite the summary. The helper does not persist the proposed text.

    Example:
        ``prompt = build_summary_update_prompt("林越", "记者正在调查旧城谜案。", "第12章中林越破解密室密码。")``"""
    return SUMMARY_UPDATE_TEMPLATE.format(
        entity_name=entity_name,
        existing_summary=existing_summary or "无",
        extracted_summary=extracted_summary or "无",
    )


def build_key_alignment_prompt(existing_keys: list[str], extracted_keys: list[str]) -> str:
    """Format a prompt for aligning extracted property keys with canonical graph keys.

    Args:
        existing_keys: Stored property-key strings, such as ``["职业", "所在地"]``.
        extracted_keys: Keys extracted from the current chapter, such as ``["工作", "所在地点"]``.

    Returns:
        Prompt containing both lists joined by comma-space and asking the model to identify equivalent keys; no graph property is renamed here.

    Example:
        ``prompt = build_key_alignment_prompt(["职业", "所在地"], ["工作", "所在地点"])``"""
    return ENTITY_KEY_ALIGNMENT_TEMPLATE.format(
        existing_keys=", ".join(existing_keys),
        extracted_keys=", ".join(extracted_keys),
    )


def build_world_value_merge_prompt(
    name: str,
    entity_type: str,
    existing_summary: str,
    existing_aliases: str,
    world_blocks: str,
    extracted_name: str = "",
    extracted_summary: str = "",
    extracted_aliases: str = "",
) -> str:
    """Format a merge prompt for existing entity values grouped by story world and newly extracted values.

    Args:
        name: Current canonical entity name, such as ``"林越"``.
        entity_type: Current entity type, such as ``"人物"``.
        existing_summary: Stored summary, or empty text if none exists.
        existing_aliases: Existing aliases as text, such as ``"林越、越哥"``.
        world_blocks: Current values rendered by world, such as ``"W0：职业=记者"``.
        extracted_name: Name used by the current extraction; defaults to empty text.
        extracted_summary: New chapter summary evidence; defaults to empty text.
        extracted_aliases: New alias evidence; defaults to empty text.

    Returns:
        World-aware prompt comparing stored and extracted values. Empty optional fields are rendered as ``无``; no graph write occurs.

    Example:
        ``prompt = build_world_value_merge_prompt("林越", "人物", "调查旧城谜案。", "林越、越哥", "W0：职业=记者", "林越", "第12章破解密室密码。", "CC")``"""
    return ENTITY_WORLD_VALUE_MERGE_TEMPLATE.format(
        name=name,
        type=entity_type,
        existing_summary=existing_summary,
        existing_aliases=existing_aliases or "无",
        existing_name=name,
        extracted_name=extracted_name or name,
        extracted_summary=extracted_summary or "无",
        extracted_aliases=extracted_aliases or "无",
        world_blocks=world_blocks,
    )


# ── Edge group merge prompt ──

EDGE_GROUP_MERGE_TEMPLATE = """<SYSTEM>
你是关系边合并专家。判断两个实体之间的多条已有边和新提取边应该如何合并，去重冗余。

重要规则：每条边末尾标注了所属世界线（如 [W1]）。不同世界线的边互相独立，绝不互为重复。
W0 的边和 W1 的边即使关系类型和角色相同，也是两条独立的事实，不做 SAME 判断。
</SYSTEM>

本章摘要：
  {chapter_summary}

实体A: {entity_a} ({type_a})
实体B: {entity_b} ({type_b})

已有边（is_valid=true）:
{existing_edges}

新提取边:
{extracted_edges}

判断：
1. 同一世界线内，已有边和新边语义相同/冗余 → 合并为一条
2. 同一世界线内，新边信息已在已有边中 → 丢弃新边
3. 同一世界线内，已有边被新信息替代 → 标记失效
4. 不同世界线的边 → 互相独立，不合并不丢弃
5. 跨世界边语义不同 → 保留各自独立性

合法关系类型: BELONGS_TO, LEADS, ALLY_OF, HOSTILE_TO, APPRENTICE_OF, PARENT_OF, SIBLING_OF, FRIEND_OF, ENEMY_OF, LOVES, SERVES, KNOWS, OWNS, CREATED_BY, LEARNS, LOCATED_IN, RELATED_TO

注意: CREATED_BY方向应该是 物品/概念→人物。如果方向错了，在merge_plan中纠正。

请通过JSON回答：
{{
  "merge_plan": {{
    "keep_new": [
      {{"source": "A|B", "relation": "TYPE", "role": "...", "description": "合并后的描述"}}
    ],
    "invalidate_existing": ["已有边uid1", "已有边uid2"],
    "drop_new": ["新边索引0", "新边索引2"],
    "enrich_existing": [
      {{"uid": "已有边uid", "new_role": "...", "new_description": "..."}}
    ]
  }}
}}

字段说明：
- keep_new: 需要创建的新边（可能是合并多条的结果），source填A或B表示从哪个实体出发
- invalidate_existing: 要失效的已有边uid列表（同世界内被替代的边）
- drop_new: 要丢弃的新边索引（同世界内冗余的边）
- enrich_existing: 要更新role/description的已有边（不改relation_type和方向）
- 不需要操作的边不要出现在任何列表中
- 不同世界线的边不做 SAME 判断，不互相 invalidate/drop"""


def build_edge_group_merge_prompt(
    entity_a: str,
    type_a: str,
    entity_b: str,
    type_b: str,
    existing_edges_str: str,
    extracted_edges_str: str,
    chapter_summary: str = "",
) -> str:
    """Format the prompt for merging relation evidence about one entity pair.

    Args:
        entity_a: First endpoint name, such as ``"林越"``.
        type_a: First endpoint type, such as ``"人物"``.
        entity_b: Second endpoint name, such as ``"周先生"``.
        type_b: Second endpoint type, such as ``"人物"``.
        existing_edges_str: Rendered existing evidence, such as the chapter-3 ``APPRENTICE_OF`` edge.
        extracted_edges_str: Rendered current-chapter evidence, such as chapter 12 reaffirming the apprenticeship.
        chapter_summary: Summary of the processed chapter used to ground the comparison.

    Returns:
        Prompt with endpoint identities and both evidence groups for model judgment; stored edges are unchanged.

    Example:
        ``prompt = build_edge_group_merge_prompt("林越", "人物", "周先生", "人物", "ch.00003 林越拜周先生为师", "ch.00012 林越称周先生为师傅", "林越破解旧城密室密码")``"""
    return EDGE_GROUP_MERGE_TEMPLATE.format(
        chapter_summary=chapter_summary or "无",
        entity_a=entity_a,
        type_a=type_a,
        entity_b=entity_b,
        type_b=type_b,
        existing_edges=existing_edges_str or "无",
        extracted_edges=extracted_edges_str or "无",
    )


# ── Post-merge re-dedup prompts ──

POST_MERGE_JUDGMENT_TEMPLATE = """<SYSTEM>
你是实体去重合并判断专家。一个实体在改名或增加别名后，可能与图中的其他已有实体是同一个。
你需要判断哪些候选实体与变更实体是同一实体，应该被合并。
</SYSTEM>

【变更实体】（刚被改名/增加别名的实体，合并后将保留为 survivor）
uid: {changed_uid}
名称: {changed_name}
类型: {changed_type}
别名: {changed_aliases}
摘要: {changed_summary}
属性 keys: {changed_prop_keys}

{extra_context}

【候选实体】（名称/别名与变更实体冲突的已有实体）
{candidates}

【判断规则】
1. 核对候选实体的名称、别名、摘要、类型与变更实体是否指向同一角色/事物
2. 以下信号表明是同一实体：
   - 名称或别名语义相同（包括真名揭露、尊称/绰号变体、繁简/译名差异）
   - 摘要描述的是同一角色/事物
   - 共享大量相同的外部连接（同一个 FRIEND_OF、BELONGS_TO 目标）
   - 属性 key 重叠度高
3. 以下信号表明不是同一实体：
   - 类型完全不同（如 人物 vs 地点），且明显不是同一事物
   - 摘要描述的是完全不同的人物/事物
   - 名字恰好相同但语义上下文完全不同
4. 如果不确定，设为 confidence=low

通过 JSON 回答：
{{
  "merge_uids": ["uid1", "uid2"],
  "confidence": "high|medium|low",
  "reasoning": "简短说明判断依据"
}}"""


def build_post_merge_judgment_prompt(
    changed_uid: str,
    changed_name: str,
    changed_type: str,
    changed_aliases: list[str],
    changed_summary: str,
    changed_prop_keys: list[str],
    candidates: list[dict],
    chapter_summary: str = "",
    shared_edges_text: str = "",
) -> str:
    """Format a post-merge review request for a changed entity and its candidates.

    Args:
        changed_uid: UID of the entity changed by the merge.
        changed_name: Post-merge canonical name, such as ``"林越"``.
        changed_type: Post-merge entity type, such as ``"人物"``.
        changed_aliases: Aliases retained, such as ``["越哥", "CC"]``.
        changed_summary: Summary stored on the changed record.
        changed_prop_keys: Retained property keys, such as ``["职业", "所在地"]``.
        candidates: Candidate mappings considered for the merge with identity, type, aliases, summary, and property-key evidence.
        chapter_summary: Chapter evidence used for the merge decision.
        shared_edges_text: Rendered relations shared with candidates, used to detect identity collisions.

    Returns:
        Prompt asking the post-merge judge to check identity and evidence preservation; it does not reverse or persist the merge.

    Example:
        ``prompt = build_post_merge_judgment_prompt("entity-linye", "林越", "人物", ["越哥", "CC"], "记者调查旧城谜案。", ["职业"], [{"uid": "entity-cc", "name": "CC", "type": "人物", "aliases": ["密码专家"], "summary": "第12章以代号 CC 协助林越。", "prop_keys": ["职业"]}], "第12章揭示 CC 是林越使用的代号", "共同连接：二人均关联旧城密室")``"""
    extra_parts = []
    if chapter_summary:
        extra_parts.append(f"【本章摘要】\n{chapter_summary}")
    if shared_edges_text:
        extra_parts.append(shared_edges_text)
    extra_context = "\n\n".join(extra_parts) if extra_parts else ""

    candidate_lines = []
    for i, c in enumerate(candidates):
        candidate_lines.append(
            f"候选{i+1}: uid={c['uid']}, name={c['name']}, type={c['type']}\n"
            f"  别名: {', '.join(c.get('aliases', [])[:10]) or '无'}\n"
            f"  摘要: {c.get('summary', '无')[:200]}\n"
            f"  属性 keys: {', '.join(c.get('prop_keys', [])[:10]) or '无'}"
        )

    return POST_MERGE_JUDGMENT_TEMPLATE.format(
        changed_uid=changed_uid,
        changed_name=changed_name,
        changed_type=changed_type,
        changed_aliases=", ".join(changed_aliases[:10]) if changed_aliases else "无",
        changed_summary=changed_summary or "无",
        changed_prop_keys=", ".join(changed_prop_keys[:15]) if changed_prop_keys else "无",
        extra_context=extra_context,
        candidates="\n\n".join(candidate_lines),
    )


EDGE_MERGE_GROUP_TEMPLATE = """<SYSTEM>
你是关系边合并专家。对一组指向同一外部实体的同类型边，判断它们是同一关系（应合并为一条）
还是独立关系（各自保留）。
</SYSTEM>

【合并目标 survivor】
名称: {survivor_name}, type: {survivor_type}, uid: {survivor_uid}
摘要: {survivor_summary}

【被吸收实体】
{absorbed_entities}

【外部实体】
名称: {external_name}, type: {external_type}, uid: {external_uid}

【待合并边 — 同一世界 {world_id}，同一类型 {relation_type}】
{edges}

【判断规则】
1. 两条边描述同一关系的信号（应 merge）：
   - role 和 description 语义高度重叠
   - 描述的是同一段关系的不同侧面/阶段（如"战友情"+"救命恩人" → 合并为一个更完整的描述）
   - 其中一条是另一条的泛化（如"朋友"+"一起战斗过" → 合并）
2. 两条边是独立关系的信号（应 keep）：
   - 描述的是不同维度的关系（如"师徒"+"敌人" → 虽然同类型但语义矛盾）
   - 其中一条边已失效（story_until 不为空）且失效时间早于另一条 → 可能是关系断裂后重建
3. story_from 处理：merge 时取最早的值（min）；keep 时各自保留

通过 JSON 回答：
{{
  "groups": [
    {{
      "action": "merge",
      "edge_indices": [0, 1],
      "role": "合并后的 role",
      "description": "融合后的 description",
      "story_from": 0,
      "story_until": "",
      "reasoning": "为什么合并"
    }},
    {{
      "action": "keep",
      "edge_indices": [2],
      "reasoning": "为什么保留独立"
    }}
  ]
}}

注意：
- 每个 edge 的 index 在所有 groups 中出现恰好一次（全部覆盖）
- merge 组可以包含 2+ 条边，keep 组通常只有 1 条
- 如果只有 1 条边 → 直接 keep，不需要 LLM 判断（此处不会出现这种情况）
- story_until 空字符串表示仍然有效"""


def build_edge_merge_group_prompt(
    survivor_name: str,
    survivor_type: str,
    survivor_uid: str,
    survivor_summary: str,
    absorbed_entities: list[dict],
    external_name: str,
    external_type: str,
    external_uid: str,
    edges: list[dict],
    world_id: str,
    relation_type: str,
) -> str:
    """Format a prompt for merging relation edges from absorbed entities onto a surviving entity.

    Args:
        survivor_name: Name of the surviving endpoint, such as ``"林越"``.
        survivor_type: Type of the surviving endpoint, such as ``"人物"``.
        survivor_uid: Graph UID of the survivor.
        survivor_summary: Current summary of the survivor.
        absorbed_entities: Absorbed entity mappings with name, UID, type, and optional summary.
        external_name: Name of the other endpoint, such as ``"周先生"``.
        external_type: Type of the other endpoint, such as ``"人物"``.
        external_uid: Graph UID of the other endpoint.
        edges: Edge mappings with descriptions and temporal evidence.
        world_id: Story-world scope, such as ``"W0"``.
        relation_type: Relation shared by the edge group, such as ``"APPRENTICE_OF"``.

    Returns:
        Prompt for combining equivalent edge records while preserving distinct temporal facts; it does not persist a relation.

    Example:
        ``prompt = build_edge_merge_group_prompt("林越", "人物", "entity-linye", "调查旧城谜案。", [{"name": "CC", "uid": "entity-cc", "type": "人物", "summary": "林越调查时使用的代号。"}], "周先生", "人物", "entity-zhou", [{"source_name": "林越", "target_name": "周先生", "relation": "APPRENTICE_OF", "role": "弟子", "description": "第3章拜师", "story_from": 3000000, "story_until": "", "is_valid": True}], "W0", "APPRENTICE_OF")``"""
    absorbed_lines = []
    for a in absorbed_entities:
        absorbed_lines.append(
            f"  - name={a['name']}, uid={a['uid']}, type={a.get('type','')}, "
            f"summary={a.get('summary','')[:100]}"
        )

    edge_lines = []
    for i, e in enumerate(edges):
        line = (
            f"边{i} (index={i}): {e.get('source_name','')} --[{e['relation']}]--> {e.get('target_name','')}\n"
            f"  role: {e.get('role','') or '无'}\n"
            f"  description: {e.get('description','') or '无'}\n"
            f"  story_from: {e.get('story_from',0)}, story_until: {e.get('story_until','') or '有效'}\n"
            f"  is_valid: {e.get('is_valid',True)}"
        )
        edge_lines.append(line)

    return EDGE_MERGE_GROUP_TEMPLATE.format(
        survivor_name=survivor_name,
        survivor_type=survivor_type,
        survivor_uid=survivor_uid,
        survivor_summary=survivor_summary or "无",
        absorbed_entities="\n".join(absorbed_lines) if absorbed_lines else "无",
        external_name=external_name,
        external_type=external_type,
        external_uid=external_uid,
        world_id=world_id,
        relation_type=relation_type,
        edges="\n\n".join(edge_lines),
    )


POST_MERGE_SUMMARY_TEMPLATE = """<SYSTEM>
你是实体摘要合并专家。将同一实体的多条描述融合为一条连贯的摘要。
</SYSTEM>

【实体信息】
名称: {name}
类型: {type}

【已有摘要（survivor）】
{survivor_summary}

【被吸收实体的摘要】
{absorbed_summaries}

【涉及的世界线】
{world_context}

{chapter_context}

要求：
1. 合并相同信息（去重），保留各自独有的信息
2. 生成一段 100-200 字的连贯摘要
3. 保持第三人称叙述，语气与输入一致

通过 JSON 回答：
{{
  "summary": "合并后的摘要文本"
}}"""


def build_post_merge_summary_prompt(
    name: str,
    entity_type: str,
    survivor_summary: str,
    absorbed_summaries: list[str],
    world_context: str = "",
    chapter_summary: str = "",
) -> str:
    """Format a prompt proposing an evidence-preserving entity summary after a merge.

    Args:
        name: Canonical name after merge, such as ``"林越"``.
        entity_type: Entity type, such as ``"人物"``.
        survivor_summary: Summary currently retained on the surviving entity.
        absorbed_summaries: Summaries from absorbed records, such as the ``CC`` record's role in chapter 12.
        world_context: World-scoped context that prevents facts from separate timelines being combined.
        chapter_summary: Chapter summary providing evidence for the merge.

    Returns:
        Prompt asking the model for a concise supported summary. It does not save the model response.

    Example:
        ``prompt = build_post_merge_summary_prompt("林越", "人物", "记者调查旧城谜案。", ["CC 是林越调查时使用的代号。"], "W0：现实主线", "第12章林越破解密室密码。")``"""
    absorbed_text = "\n".join(
        f"- {s}" for s in absorbed_summaries if s
    ) or "无"

    chapter_text = f"【本章摘要】\n{chapter_summary}" if chapter_summary else ""

    return POST_MERGE_SUMMARY_TEMPLATE.format(
        name=name,
        type=entity_type,
        survivor_summary=survivor_summary or "无",
        absorbed_summaries=absorbed_text,
        world_context=world_context or "无",
        chapter_context=chapter_text,
    )
