"""Alias-aware, participant-separated re-scoring of retained extraction runs.

EVAL-002 rationale.  The production comparator (`evaluation/gold.py`) charges every
`EdgeCreated` against `gold.new_relations`.  `create_event` necessarily emits one
`PARTICIPATED_IN` edge per participant, and gold keeps participants *inside* the
event record rather than in `new_relations` — so correct participant edges are
counted as relation extras.  In the retained gold-guided run that was 56 of 69
"extra" relations, which makes raw relation precision unusable as a quality signal.

This module is a measurement instrument, not a replacement comparator.  It re-scores
retained runs offline so a scoring change can be judged before it is folded into the
production gate.  Three differences from the production comparator:

1. participant edges are scored as event participants, never as ordinary relations;
2. both sides are canonicalized through gold's alias declarations, so a naming
   difference is not reported as a missing entity;
3. symmetric relations match in either direction, and a direction-insensitive
   variant is reported alongside so the cost of direction errors is visible.

Nothing here mutates gold, the graph, or any retained run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from evaluation.gold import (
    EVENT_TYPE,
    PARTICIPANT_RELATION,
    GoldCorpus,
    build_gold_alias_map,
    match_relations,
)


# The R6 diagnostic showed exact event names are unusable as a recall measure: the
# same event appears as 设计组晨会 / 设计组方案评审会 / 设计组方案会议.  Exact naming is
# retained as a normalization diagnostic; semantic alignment is what makes the event
# dimension comparable across conditions at all.
_EVENT_ALIGN_TOOL = {
    "type": "function",
    "function": {
        "name": "report_event_alignment",
        "description": "把 gold 事件与 agent 事件按语义配对。只配同一件事，宁缺毋滥。",
        "parameters": {
            "type": "object",
            "properties": {
                "pairs": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "gold": {"type": "string", "description": "gold 事件名，必须原样照抄"},
                            "agent": {"type": "string", "description": "agent 事件名，必须原样照抄"},
                            "reason": {"type": "string", "description": "同一件事的依据，一句话"},
                        },
                        "required": ["gold", "agent"],
                    },
                }
            },
            "required": ["pairs"],
        },
    },
}


_ENTITY_ALIGN_TOOL = {
    "type": "function",
    "function": {
        "name": "report_entity_alignment",
        "description": "把 gold 实体与 agent 实体按所指事物配对。只配同一个事物，宁缺毋滥。",
        "parameters": {
            "type": "object",
            "properties": {
                "pairs": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "gold": {"type": "string", "description": "gold 实体名，必须原样照抄"},
                            "agent": {"type": "string", "description": "agent 实体名，必须原样照抄"},
                            "reason": {"type": "string", "description": "同一事物的依据，一句话"},
                        },
                        "required": ["gold", "agent"],
                    },
                }
            },
            "required": ["pairs"],
        },
    },
}


# ---------------------------------------------------------------- gold identity


# ------------------------------------------------------------- retained records


def load_extract_changes(workspace_root) -> dict[int, list[dict[str, Any]]]:
    """Read retained Workspace chapter extracts as plain dictionaries.

    Args:
        workspace_root: Workspace root directory containing an extracts subdirectory; e.g. ``workspace_root=Path("novels/tcjbf")``.

    Returns:

        Mapping from integer chapter number to lists of extract record dictionaries.

    Example:
        chapters = load_extract_changes(Path("runs/demo-workspace"))"""

    root = Path(workspace_root).resolve() / "extracts"
    chapters: dict[int, list[dict[str, Any]]] = {}
    for path in sorted(root.glob("*.json")):
        try:
            number = int(path.stem)
        except ValueError:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        chapters[number] = list(payload) if isinstance(payload, list) else []
    return chapters


def _record_type(record) -> str:
    """Return an extract record's type discriminator as a string.

    Args:
        record: Extracted novel-memory record mapping; for example, ``{"_type": "EntityCreated", "uid": "u1", "name": "林弦", "type": "人物"}``.

    Returns:

        Type name string, or empty string when absent.

    Example:
        ``_record_type({"_type": "EntityCreated", "uid": "u1", "name": "林弦"})``
        returns ``"EntityCreated"``; a record without ``_type`` returns ``""``."""
    return str(record.get("_type", ""))


@dataclass
class AgentIdentity:
    """UID/name/alias/type ledger collected from chapter extract records.

    Example:
        identity = AgentIdentity(names={"u1": "CC"}, surfaces={"u1": {"CC"}}, types={"u1": "人物"})

    Attributes:
        names: ``dict[str, str]``
        surfaces: ``dict[str, set[str]]``
        types: ``dict[str, str]``

    Args:
        names: ``dict[str, str]``
        surfaces: ``dict[str, set[str]]``
        types: ``dict[str, str]``"""

    names: dict[str, str]
    surfaces: dict[str, set[str]]
    types: dict[str, str]

    def canonical(self, uid: str, alias_map: dict[str, str]) -> str:
        """Map a UID to a gold canonical name through any bound surface alias.

    Args:
        uid: Runtime entity UID; e.g. ``uid="uid-linye-01"``.
        alias_map: Mapping from gold surface spellings to canonical names; for
            example, ``{"林玄": "林弦"}`` when the gold ledger uses 林弦 as
            the canonical entity and 林玄 as an observed spelling.

        Returns:

            Canonical gold name when a surface is declared; otherwise primary agent
            name or UID fallback.

        Example:
            With ``identity = AgentIdentity(names={"uid-linye-01": "林弦"}, surfaces={"uid-linye-01": {"林弦", "林玄"}}, types={"uid-linye-01": "人物"})``,
            ``identity.canonical("uid-linye-01", {"林玄": "林弦"})``
            returns ``"林弦"`` even when the primary surface is listed first."""
        for surface in (self.names.get(uid, ""), *sorted(self.surfaces.get(uid, ()))):
            if surface and surface in alias_map:
                return alias_map[surface]
        return self.names.get(uid, uid)


def build_agent_identity(chapters: dict[int, list[dict[str, Any]]]) -> AgentIdentity:
    """Build a UID/name/alias/type ledger from retained chapter extracts.

    Args:
        chapters: Mapping from chapter numbers to extract record lists; for example,
            ``{12: [{"_type": "EntityCreated", "uid": "uid-linye-01", "name": "林弦", "type": "人物", "aliases": ["林玄"]}]}``.

    Returns:

        AgentIdentity with primary names, observed surfaces, and entity types.

    Example:
        identity = build_agent_identity(load_extract_changes(workspace))"""
    names: dict[str, str] = {}
    surfaces: dict[str, set[str]] = {}
    types: dict[str, str] = {}
    for number in sorted(chapters):
        for record in chapters[number]:
            uid = str(record.get("uid", ""))
            if not uid:
                continue
            kind = _record_type(record)
            if kind == "EntityCreated":
                names[uid] = str(record.get("name", ""))
                types[uid] = str(record.get("type", ""))
                surfaces.setdefault(uid, set()).add(names[uid])
                for alias in record.get("aliases") or ():
                    surfaces[uid].add(_alias_name(alias))
            elif kind == "EntityUpdated":
                names.setdefault(uid, str(record.get("name", "")))
                surfaces.setdefault(uid, set()).add(str(record.get("name", "")))
                for alias in record.get("added_aliases") or ():
                    surfaces[uid].add(_alias_name(alias))
    surfaces = {uid: {item for item in values if item} for uid, values in surfaces.items()}
    return AgentIdentity(names=names, surfaces=surfaces, types=types)


def _alias_name(alias) -> str:
    """Extract a surface name from a string or alias mapping.

    Args:
        alias: Alias string or mapping with a ``name`` key from an extract; for example, ``{"name": "CC"}``.

    Returns:

        Alias surface as a string.

    Example:
        ``_alias_name({"name": "CC", "valid_from": "ch.00012"})``
        returns ``"CC"``; a string alias ``"密码专家"`` returns that same
        surface string."""
    return str(alias.get("name", "")) if isinstance(alias, dict) else str(alias)


_WRAPPERS = ("「」", "『』", "《》", "\"\"", "''", '""', "''", "()", "（）", "[]", "【】")


def _resolve_name(value, allowed: dict[str, str]) -> str:
    """Match a model-returned name against the listed names, tolerating wrappers.

    Models copy surrounding decoration into the value they return.  Stripping a
    matched pair of wrappers recovers the intended name without ever accepting a
    name that was not actually offered.

    Args:
        value: Name returned by the alignment model; surrounding quotation/bracket wrappers are stripped only when the resulting name is in ``allowed``.
        allowed: Mapping from each accepted surface form to its canonical gold name; e.g. ``{"林越": "林越", "林掌柜": "林越"}``. The helper never accepts a surface absent from this map.

    Returns:

        ``str`` value

    Example:
        ``canonical = _resolve_name("「林掌柜」", {"林越": "林越", "林掌柜": "林越"})`` returns the offered surface ``"林掌柜"`` after removing the wrapper."""

    candidate = str(value or "").strip()
    if candidate in allowed:
        return candidate
    for _ in range(3):
        if len(candidate) < 2:
            break
        pair = candidate[0] + candidate[-1]
        if pair not in _WRAPPERS:
            break
        candidate = candidate[1:-1].strip()
        if candidate in allowed:
            return candidate
    return ""


# ------------------------------------------------------------------- scoring


def _metrics(gold: set, actual: set, *, matched: set | None = None,
             consumed: set | None = None) -> dict[str, Any]:
    """`matched` is expressed in gold's orientation; `consumed` names the actual
    entries those matches used up, so a symmetric match is not also an extra.

    Args:
        gold: Expected hashable metric keys; for relation scoring, ``{("林弦", "FRIEND_OF", "珂珂")}``.
        actual: Observed hashable keys from the agent extract; for example, ``{("林弦", "FRIEND_OF", "珂珂")}``.
        matched: Gold-oriented keys credited as matches; for example, ``{("林弦", "FRIEND_OF", "珂珂")}``.
        consumed: Actual-oriented keys used by those matches so reversed/symmetric duplicates are not extras; for example, ``{("珂珂", "FRIEND_OF", "林弦")}``.

    Returns:

        Mapping of counts, coverage/precision, and sorted missing/extra lists.

    Example:
        metrics = _metrics({("A", "R", "B")}, {("B", "R", "A")}, matched={("A", "R", "B")}, consumed={("B", "R", "A")})"""

    matched = set(gold & actual if matched is None else matched)
    consumed = set(matched if consumed is None else consumed)
    return {
        "gold": len(gold),
        "actual": len(actual),
        "matched": len(matched),
        "coverage": round(len(matched) / max(len(gold), 1), 6),
        "precision": round(len(matched) / max(len(actual), 1), 6),
        "missing": sorted(_key(item) for item in gold - matched),
        "extra": sorted(_key(item) for item in actual - consumed),
    }


def _key(value):
    """Convert tuple metric keys to lists for sorting and JSON output.

    Args:
        value: Hashable metric key; e.g. ``value="巡夜人"``.

    Returns:

        List for tuple inputs; otherwise the original value.

    Example:
        ``_key(("林弦", "KNOWS", "大脸猫"))`` returns
        ``["林弦", "KNOWS", "大脸猫"]`` for JSON-ready relation metrics;
        ``_key("林弦")`` leaves the string unchanged."""
    return list(value) if isinstance(value, tuple) else value


class _CachedAligner:
    """Cached semantic alignment of two name→description maps.

    The cache is keyed by the exact inputs, so re-scoring a retained run is free and
    reproducible; a changed corpus or a changed run produces a new key rather than a
    stale hit.  ``gateway=None`` means "cache only": unseen inputs stay unaligned
    instead of silently reaching for the network.

    Subclasses supply the tool schema and the prompt; everything about caching,
    failure handling, and verbatim-name tolerance is shared, because each of those
    was a source of a confidently wrong number before it was fixed.

    Example:
        aligner = EventAligner(gateway, cache_path=Path("event-cache.json"))

    Attributes:
        TOOL: ``dict[str, Any]``

    Args:
        gateway: Optional synchronous model gateway for cache misses; ``None`` keeps the aligner cache-only and prevents network requests.
        model: Model ID supplied to the gateway for uncached alignment requests; omitted uses ``FLASH``.
        cache_path: Optional JSON file loaded at construction and rewritten after valid model verdicts; e.g. ``Path("evaluation/cache/tcjbf-events.json")``."""

    TOOL: dict[str, Any] = {}
    TOOL_NAME = ""

    def __init__(self, gateway=None, *, model=None, cache_path=None):
        """Initialize cache-backed alignment and optional model access.

        Args:
            gateway: Optional synchronous model gateway used for uncached event/entity judgments; ``None`` enables cache-only behavior.
            model: Model ID sent through the gateway; for example, ``"deepseek-v4-flash"``.
            cache_path: Optional JSON file loaded at construction and updated after valid verdicts; for example, ``Path("evaluation/cache/tcjbf-events.json")``.

        Returns:

            None; initializes cache, request/failure/rejection counters.

        Example:
            aligner = EventAligner(gateway, cache_path=Path("event-cache.json"))"""
        from agent.llm import FLASH

        self.gateway = gateway
        self.model = model or FLASH
        self.cache_path = Path(cache_path).resolve() if cache_path else None
        self.cache: dict[str, Any] = {}
        self.calls = 0
        self.failures: list[dict[str, Any]] = []
        self.rejected: list[dict[str, str]] = []
        if self.cache_path and self.cache_path.is_file():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    @staticmethod
    def _key(scope, gold_items, agent_items) -> str:
        """Build a cache key from scope and complete name-to-evidence mappings.

        Args:
            scope: Dataset or chapter scope included in the cache digest; for example, ``"tcjbf-chapter-12"``.
            gold_items: Gold event/entity names mapped to evidence text; for example, ``{"old-key": "Found in the locked house in chapter 12."}``.
            agent_items: Extracted names mapped to evidence text; for example, ``{"key": "Lin Yue finds a key in the house."}``.

        Returns:

            First 32 lowercase hexadecimal characters of the SHA-256 input digest.

    Example:
            For the chapter-1 event fixture,
            ``EventAligner._key("ch.1", {"林弦截胡大脸猫——结盟成功": "林弦说服大脸猫结盟"}, {"梦境截胡大脸猫并结盟": "林弦说服大脸猫结盟"})``
            returns the deterministic digest
            ``"952c97a26e4fa12ac702bb924f568dd9"`` used to cache that exact
            evidence pair."""
        # The whole mapping, not just its names: the summaries are the evidence the
        # model judges on, so keying by name alone made the cache blind to them. A
        # corrected gold summary, or a prompt reworked to supply values, kept
        # returning the verdict formed without that evidence — which is how a
        # correct 职位/职业 pairing kept reading as "no match".
        payload = json.dumps(
            {"scope": scope, "gold": dict(gold_items), "agent": dict(agent_items)},
            ensure_ascii=False, sort_keys=True,
        )
        import hashlib

        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    def align(self, scope, gold_items: dict[str, str], agent_items: dict[str, str]):
        """Align names between two description maps with cache and strict name checks.

        Args:
            scope: Dataset or chapter scope used in the request/cache key; for example, ``"tcjbf-chapter-12"``.
            gold_items: Gold event names and summaries; for example, ``{"old-key-discovery": "Lin Yue finds the old key in the locked house."}``.
            agent_items: Extracted event names and summaries; for example, ``{"key-found": "Lin Yue discovers a key inside the locked house."}``.

        Returns:

            ``dict[str, str]`` from accepted gold event names to unique agent
            event names. Returns ``{}`` for empty input, a cache-only miss, no
            configured gateway, or a response with no accepted pair. A
            successful response is cached; a failed gateway call is recorded
            in ``failures`` and is not cached as a negative match.

        Example:
            In the chapter-1 fixture, gold event
            ``林弦截胡大脸猫——结盟成功`` and extracted event
            ``梦境截胡大脸猫并结盟`` both describe 林弦 persuading 大脸猫 to
            ally. With the fixture gateway returning that pair,
            ``aligner.align("ch.1", {"林弦截胡大脸猫——结盟成功": "林弦说服大脸猫结盟"}, {"梦境截胡大脸猫并结盟": "林弦说服大脸猫结盟"})``
            returns ``{"林弦截胡大脸猫——结盟成功": "梦境截胡大脸猫并结盟"}``."""
        if not gold_items or not agent_items:
            return {}
        key = self._key(scope, gold_items, agent_items)
        if key in self.cache:
            return dict(self.cache[key])
        if self.gateway is None:
            return {}
        pairs, ok = self._request(scope, gold_items, agent_items)
        # Only a genuine model verdict is cacheable. Caching a failed call would
        # freeze an infrastructure error into a confident "these events do not
        # match", which is exactly how a silent zero survives review.
        if ok:
            self.cache[key] = pairs
            self.flush()
        else:
            self.failures.append({"scope": str(scope), "gold": sorted(gold_items),
                                  "agent": sorted(agent_items)})
        return dict(pairs)

    @staticmethod
    def _block(title, items):
        """Render a prompt section with bare names and bounded descriptions.

        Args:
            title: Section heading string; e.g. ``title="雨夜旧钥匙"``.
            items: Name-to-description mapping; e.g. ``items=[]``.

        Returns:

            '.join``

            Multiline Markdown string with at most 300 summary characters per row.

        Example:
            block = EventAligner._block("gold", {"Event": "Description"})"""
        # Names are rendered bare. Decorating them (e.g. 「name」) invites the model to
        # copy the decoration into the name it returns, which then fails verbatim
        # matching and looks like "nothing matched".
        lines = [f"## {title}"]
        for name, summary in items.items():
            lines.append(f"- name={name}\n  summary={(summary or '')[:300]}")
        return "\n".join(lines)

    def _prompt(self, scope, gold_items, agent_items) -> str:
        """Subclass prompt hook for semantic name alignment.

        Args:
            scope: Chapter/corpus scope included in the judge prompt; for example, ``"tcjbf-chapter-12"``.
            gold_items: Gold names mapped to their summaries or descriptions; for example, ``{"old-key-discovery": "Lin Yue finds the old key in the locked house."}``.
            agent_items: Extracted names mapped to evidence text; for example, ``{"key-found": "Lin Yue discovers a key inside the locked house."}``.

        Returns:

            Domain-specific instruction prompt.

        Raises:
            NotImplementedError: Subclasses must define a domain-specific prompt.

        Example:
            prompt = aligner._prompt("run-1", gold_items, agent_items)"""
        raise NotImplementedError

    def _request(self, scope, gold_items, agent_items) -> tuple[dict[str, str], bool]:
        """Call the model and validate returned names against both input maps.

        Args:
            scope: Chapter/corpus scope used to identify this judge request; for example, ``"tcjbf-chapter-12"``.
            gold_items: Gold names mapped to their summaries or descriptions; for example, ``{"old-key-discovery": "Lin Yue finds the old key in the locked house."}``.
            agent_items: Extracted names mapped to evidence text; for example, ``{"key-found": "Lin Yue discovers a key inside the locked house."}``.

        Returns:

            Pair (gold_to_agent_pairs, valid_tool_call); each agent name appears at
            most once, and rejected unlisted names are recorded.

        Example:
            pairs, valid = aligner._request("run-1", gold_items, agent_items)"""
        from agent.model import ModelRequest

        prompt = self._prompt(scope, gold_items, agent_items)
        response = self.gateway.complete_sync(ModelRequest.from_dicts(
            [{"role": "user", "content": prompt}],
            model=self.model,
            tools=(self.TOOL,),
            max_output_tokens=4096,
            options={"temperature": 0.0},
        ))
        self.calls += 1
        call = next(
            (item for item in response.message.tool_calls if item.name == self.TOOL_NAME),
            None,
        )
        if call is None:
            return {}, False
        arguments = call.arguments
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return {}, False
        pairs, used_agents = {}, set()
        for item in (arguments or {}).get("pairs", ()):
            gold_name = _resolve_name(item.get("gold", ""), gold_items)
            agent_name = _resolve_name(item.get("agent", ""), agent_items)
            if not gold_name or not agent_name:
                # A name that does not resolve to an actual listed event is recorded,
                # never inferred: inventing a match would credit work neither side did.
                self.rejected.append({
                    "scope": str(scope),
                    "gold": str(item.get("gold", "")),
                    "agent": str(item.get("agent", "")),
                })
                continue
            if gold_name not in pairs and agent_name not in used_agents:
                pairs[gold_name] = agent_name
                used_agents.add(agent_name)
        return pairs, True

    def flush(self):
        """Persist the current JSON alignment cache when a path is configured.

        Returns:

            None; no-op when cache_path is unset.

        Example:
            aligner.flush()"""
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self.cache, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )


class EventAligner(_CachedAligner):
    """Match event identities using event name and summary semantics.

    The aligner makes one call per chapter and pairs gold and agent entries that
    describe the same event.

    Example:
        aligner = EventAligner(gateway)"""

    TOOL = _EVENT_ALIGN_TOOL
    TOOL_NAME = "report_event_alignment"

    def _prompt(self, scope, gold_items, agent_items) -> str:
        """Build event-specific semantic identity instructions for the model.

        Args:
            scope: Chapter/corpus scope included in the judge prompt; for example, ``"tcjbf-chapter-12"``.
            gold_items: Gold names mapped to their summaries or descriptions; for example, ``{"old-key-discovery": "Lin Yue finds the old key in the locked house."}``.
            agent_items: Extracted names mapped to evidence text; for example, ``{"key-found": "Lin Yue discovers a key inside the locked house."}``.

        Returns:

            Chinese prompt requiring a report_event_alignment tool call.

        Example:
            prompt = aligner._prompt("ch.1", gold_events, agent_events)"""
        return (
            f"下面是同一章（{scope}）的两份事件清单：gold（金标准）与 agent（被评测系统）。\n"
            "同一件事在两边可能名字不同、粒度不同。请把**指同一件事**的配成一对。\n\n"
            "# 规则\n"
            "- gold/agent 字段必须原样照抄清单里 name= 后面的字符串，不要加引号或书名号，不要改写。\n"
            "- 一个 gold 事件最多配一个 agent 事件，反之亦然。\n"
            "- 只有确实是同一件事才配；情节相邻但不是同一件事的不要配。\n"
            "- 若 agent 把 gold 的一件事拆成多件，选覆盖最核心动作的那一个。\n"
            "- 配不上就不配，宁缺毋滥。\n\n"
            + self._block("gold 事件", gold_items) + "\n\n"
            + self._block("agent 事件", agent_items) + "\n\n"
            "调用 report_event_alignment 返回配对。"
        )


class EntityAligner(_CachedAligner):
    """Match entity identities using names and descriptions, regardless of type.

    The aligner pairs entities that refer to the same real-world entity, even
    when one side uses a possessive or descriptive form. Type disagreement is
    scored separately from identity alignment.

    Example:
        aligner = EntityAligner(gateway)"""

    TOOL = _ENTITY_ALIGN_TOOL
    TOOL_NAME = "report_entity_alignment"

    def _prompt(self, scope, gold_items, agent_items) -> str:
        """Build entity-specific semantic identity instructions for the model.

        Args:
            scope: Chapter/corpus scope included in the judge prompt; for example, ``"tcjbf-chapter-12"``.
            gold_items: Gold names mapped to their summaries or descriptions; for example, ``{"old-key-discovery": "Lin Yue finds the old key in the locked house."}``.
            agent_items: Extracted names mapped to evidence text; for example, ``{"key-found": "Lin Yue discovers a key inside the locked house."}``.

        Returns:

            Chinese prompt requiring a report_entity_alignment tool call.

        Example:
            prompt = aligner._prompt("run-1", gold_entities, agent_entities)"""
        return (
            f"下面是同一部小说（{scope}）的两份实体清单：gold（金标准）与 agent（被评测系统）。\n"
            "同一个事物在两边可能名字不同、词序不同、粒度不同、类型判定不同。\n"
            "请把**指同一个事物**的配成一对。\n\n"
            "# 规则\n"
            "- gold/agent 字段必须原样照抄清单里 name= 后面的字符串，不要加引号或书名号，不要改写。\n"
            "- 一个 gold 实体最多配一个 agent 实体，反之亦然。\n"
            "- **类型不同不影响配对**：gold 记成「概念」而 agent 记成「物品」，只要指同一事物就配。\n"
            "- 同一事物的不同措辞要配（如 保险柜【林弦】 与 林弦的保险柜、00:42循环 与 循环梦境）。\n"
            "- 整体与部件不配（如「莱茵猫」这个 IP 与「莱茵猫钥匙扣」这件商品不是同一事物）。\n"
            "- 不同的人不配，即使称呼相近。\n"
            "- 配不上就不配，宁缺毋滥。\n\n"
            + self._block("gold 实体", gold_items) + "\n\n"
            + self._block("agent 实体", agent_items) + "\n\n"
            "调用 report_entity_alignment 返回配对。"
        )


def score_chapter(gold_chapter, records, identity, alias_map, aligner=None) -> dict[str, Any]:
    """Score one chapter's entities, events, participants, and relations.

    Args:
        gold_chapter: Gold chapter delta containing expected entities, relations, events, and participants; for example, ``corpus.chapter(12)``.
        records: Ordered extracted change-record mappings for that chapter; include ``_type``, ``uid`` and entity/event fields.
        identity: UID/name ledger built from retained chapter records by ``build_agent_identity(records_by_chapter)``.
        alias_map: Gold aliases canonicalized with ``build_gold_alias_map(corpus)``.
        aligner: Optional ``EventAligner`` used for semantic event matching; pass ``None`` for exact-name-only scoring.

    Returns:

        Dimension metrics/counts for entities, events, ordinary/direction-neutral
        relations, participants, and semantic event pairs.

    Example:
        score = score_chapter(corpus.chapter(1), records, identity, aliases, aligner)"""
    canonical = lambda uid: identity.canonical(uid, alias_map)  # noqa: E731
    normalize = lambda name: alias_map.get(name, name)  # noqa: E731

    gold_entities = {
        (normalize(str(item.get("name", ""))), str(item.get("type", "")))
        for item in gold_chapter.new_entities
        if str(item.get("type", "")) != EVENT_TYPE
    }
    gold_event_summaries = {
        str(item.get("name", "")): str(item.get("summary", "") or "")
        for item in gold_chapter.new_events
        if item.get("name")
    }
    gold_events = set(gold_event_summaries)
    # gold normally keeps participants inside `new_events`, but at least one chapter
    # also lists them as PARTICIPATED_IN rows in `new_relations`.  Routing both to the
    # participant metric keeps the two sides symmetric: agent participant edges are
    # excluded from ordinary relations, so gold's must be too, or they would be
    # permanently unmatchable.
    gold_relations, gold_relation_participants = set(), set()
    for item in gold_chapter.new_relations:
        source = normalize(str(item.get("source", "")))
        target = normalize(str(item.get("target", "")))
        relation = str(item.get("type", ""))
        if relation == PARTICIPANT_RELATION:
            gold_relation_participants.add((str(item.get("target", "")), source))
        else:
            gold_relations.add((source, relation, target))
    gold_participants = {
        (str(event.get("name", "")), normalize(str(person.get("name", ""))))
        for event in gold_chapter.new_events
        for person in event.get("participants") or ()
        if person.get("name")
    } | gold_relation_participants

    agent_entities = set()
    agent_event_summaries: dict[str, str] = {}
    ordinary, participant_edges = set(), set()
    for record in records:
        kind = _record_type(record)
        if kind == "EntityCreated":
            uid = str(record.get("uid", ""))
            entity_type = str(record.get("type", ""))
            if entity_type == EVENT_TYPE:
                agent_event_summaries[str(record.get("name", ""))] = str(record.get("summary", "") or "")
            else:
                agent_entities.add((canonical(uid), entity_type))
        elif kind == "EdgeCreated":
            source = canonical(str(record.get("source_uid", "")))
            target = canonical(str(record.get("target_uid", "")))
            relation = str(record.get("relation", ""))
            if relation == PARTICIPANT_RELATION:
                participant_edges.add((target, source))  # (event, participant)
            else:
                ordinary.add((source, relation, target))

    agent_events = set(agent_event_summaries)
    exact_events = gold_events & agent_events
    # gold name -> agent name, identity for exact hits plus any semantic alignment.
    event_pairs = {name: name for name in exact_events}
    semantic_pairs = {}
    if aligner is not None:
        semantic_pairs = aligner.align(
            gold_chapter.chapter,
            {name: summary for name, summary in gold_event_summaries.items()
             if name not in exact_events},
            {name: summary for name, summary in agent_event_summaries.items()
             if name not in exact_events},
        )
        for gold_name, agent_name in semantic_pairs.items():
            event_pairs.setdefault(gold_name, agent_name)

    # Participants are only scorable where the event itself was matched; participant
    # edges on unmatched events are reported, never silently charged as ordinary
    # relation extras.
    agent_to_gold_event = {agent: gold for gold, agent in event_pairs.items()}
    scorable_gold_participants = {
        item for item in gold_participants if item[0] in event_pairs
    }
    scorable_agent_participants = {
        (agent_to_gold_event[event], person)
        for event, person in participant_edges
        if event in agent_to_gold_event
    }

    relation_matched, relation_consumed = match_relations(gold_relations, ordinary)
    any_matched, any_consumed = match_relations(gold_relations, ordinary, any_direction=True)
    return {
        "chapter": gold_chapter.chapter,
        "entity": _metrics(gold_entities, agent_entities),
        "event": _metrics(gold_events, agent_events),
        "relation_ordinary": _metrics(
            gold_relations, ordinary, matched=relation_matched, consumed=relation_consumed,
        ),
        "relation_any_direction": _metrics(
            gold_relations, ordinary, matched=any_matched, consumed=any_consumed,
        ),
        "event_semantic": _metrics(gold_events, agent_events, matched=set(event_pairs),
                                   consumed=set(event_pairs.values())),
        "event_participant": _metrics(scorable_gold_participants, scorable_agent_participants),
        "participant_edges_total": len(participant_edges),
        "participant_edges_on_unmatched_events": len(participant_edges) - len(scorable_agent_participants),
        "semantic_event_pairs": [[gold, agent] for gold, agent in sorted(semantic_pairs.items())],
    }


def _aggregate(chapter_scores: Iterable[dict[str, Any]], dimensions) -> dict[str, Any]:
    """Sum chapter-level metric counts into aggregate dimensions.

    Args:
        chapter_scores: Iterable of mappings produced by score_chapter; e.g. ``chapter_scores="林越"``.
        dimensions: Metric section names to total across chapter results; the standard scoring call passes ``DIMENSIONS``.

    Returns:

        Mapping from dimensions to summed counts and aggregate coverage/precision,
        plus participant edge totals.

    Example:
        totals = _aggregate(scores, DIMENSIONS)"""
    chapter_scores = list(chapter_scores)
    aggregate = {}
    for dimension in dimensions:
        gold = actual = matched = 0
        for score in chapter_scores:
            metric = score.get(dimension) or {}
            gold += int(metric.get("gold", 0))
            actual += int(metric.get("actual", 0))
            matched += int(metric.get("matched", 0))
        aggregate[dimension] = {
            "gold": gold,
            "actual": actual,
            "matched": matched,
            "coverage": round(matched / max(gold, 1), 6),
            "precision": round(matched / max(actual, 1), 6),
        }
    aggregate["participant_edges_total"] = sum(
        int(score.get("participant_edges_total", 0)) for score in chapter_scores
    )
    aggregate["participant_edges_on_unmatched_events"] = sum(
        int(score.get("participant_edges_on_unmatched_events", 0)) for score in chapter_scores
    )
    return aggregate


DIMENSIONS = (
    "entity", "event", "event_semantic", "relation_ordinary", "relation_any_direction",
    "event_participant",
)


def score_entities_cumulative(corpus: GoldCorpus, chapters, identity, alias_map,
                              *, scope="run", entity_aligner=None) -> dict[str, Any]:
    """Run-level entity scoring that tolerates late creation and renaming.

    Per-chapter entity matching charges an incremental extractor twice for building an
    entity one chapter later than gold does: once as a miss, once as an extra.  Measured
    on three runs, per-chapter coverage read 0.520/0.600/0.640 while the cumulative
    figure was a stable 0.680 — so most of that spread was timing, not extraction.

    Three views are returned, each strictly weaker than the next:
    * `exact`      — name and type both match, anywhere in the run;
    * `any_type`   — name matches, type may disagree;
    * `semantic`   — plus model-judged same-referent pairs (needs `entity_aligner`).

    Args:
        corpus: ``GoldCorpus``
        chapters: Chapter-number-to-change-record mapping retained from one extraction run; e.g. ``{12: [{"_type": "EntityCreated", "uid": "uid-linye-01", "name": "林越", "type": "人物"}]}`` for the chapter-12 entity delta.
        identity: ``AgentIdentity`` built from those changes, containing UID-to-name/type and UID-to-surface mappings.
        alias_map: Gold surface-name-to-canonical-identity map produced by ``build_gold_alias_map(corpus)``; it lets late aliases match the same gold entity.
        scope: Scoring boundary; ``"run"`` scores cumulative entities across all selected chapters, while chapter scope is used for per-chapter comparison.
        entity_aligner: Optional cached semantic aligner for names that are not covered by exact names or gold aliases; omit it to report only deterministic matches.

    Returns:

        ``dict[str, Any]`` value

    Example:
        ``chapters = {12: [{"_type": "EntityCreated", "uid": "uid-linye-01", "name": "林越", "type": "人物"}]}; identity = build_agent_identity(chapters); scores = score_entities_cumulative(corpus, chapters, identity, build_gold_alias_map(corpus))`` scores late creation across the retained run without charging chapter timing twice."""

    gold_types: dict[str, str] = {}
    gold_summaries: dict[str, str] = {}
    for number in sorted(chapters):
        if number not in corpus.chapters:
            continue
        for item in corpus.chapter(number).new_entities:
            name = alias_map.get(str(item.get("name", "")), str(item.get("name", "")))
            entity_type = str(item.get("type", ""))
            if not name or entity_type == EVENT_TYPE:
                continue
            gold_types.setdefault(name, entity_type)
            gold_summaries.setdefault(name, str(item.get("summary", "") or ""))

    agent_types: dict[str, str] = {}
    agent_summaries: dict[str, str] = {}
    for number in sorted(chapters):
        for record in chapters[number]:
            if _record_type(record) != "EntityCreated":
                continue
            entity_type = str(record.get("type", ""))
            if entity_type == EVENT_TYPE:
                continue
            name = identity.canonical(str(record.get("uid", "")), alias_map)
            if not name:
                continue
            agent_types.setdefault(name, entity_type)
            agent_summaries.setdefault(name, str(record.get("summary", "") or ""))

    gold_pairs = {(name, entity_type) for name, entity_type in gold_types.items()}
    agent_pairs = {(name, entity_type) for name, entity_type in agent_types.items()}
    exact = gold_pairs & agent_pairs

    by_name = {name for name in gold_types if name in agent_types}
    type_mismatch = sorted(
        [name, gold_types[name], agent_types[name]]
        for name in by_name if gold_types[name] != agent_types[name]
    )

    matched_names = set(by_name)
    semantic_pairs: dict[str, str] = {}
    if entity_aligner is not None:
        semantic_pairs = entity_aligner.align(
            scope,
            {n: s for n, s in gold_summaries.items() if n not in matched_names},
            {n: s for n, s in agent_summaries.items() if n not in matched_names
             and n not in set(gold_types)},
        ) or {}
        matched_names |= set(semantic_pairs)

    return {
        "exact": _metrics(gold_pairs, agent_pairs, matched=exact),
        "any_type": _metrics(set(gold_types), set(agent_types), matched=by_name),
        "semantic": _metrics(set(gold_types), set(agent_types), matched=matched_names,
                             consumed=set(matched_names) | set(semantic_pairs.values())),
        "type_mismatch": type_mismatch,
        "semantic_pairs": [[gold, agent] for gold, agent in sorted(semantic_pairs.items())],
    }


def score_relations_cumulative(corpus: GoldCorpus, chapters, identity, alias_map,
                               *, agent_to_gold=None) -> dict[str, Any]:
    """Score retained relation extracts across the corpus as one cumulative run.

    The endpoint names in created edges are first resolved through the UID/name ledger, then optionally mapped through entity semantic alignment. Exact-direction and direction-insensitive metrics are reported separately.

    Args:
        corpus: Loaded ``GoldCorpus`` containing the chapter relation expectations.
        chapters: Mapping from one-based chapter numbers to retained extraction change records. Chapter 12 can contain an ``EdgeCreated`` mapping with ``source_uid``, ``target_uid``, and ``relation`` fields.
        identity: ``AgentIdentity`` built from the same retained extract mapping; it resolves those UIDs to agent names.
        alias_map: Surface-form-to-canonical-name mapping returned by ``build_gold_alias_map(corpus)``.
        agent_to_gold: Optional mapping from extracted endpoint names to gold names; for example,
            ``{"许云教授": "许云"}`` when entity alignment pairs the extracted
            name ``许云教授`` with the gold spelling ``许云``.

    Returns:
        Mapping with exactly the ``alias_only``, ``semantic``, and ``semantic_any_direction`` metric sections. Each section contains the relation counts and precision/recall/F1 values from ``_metrics``; the last section permits reversed triples while still consuming a matched edge only once.

    Example:
        ``chapters = {12: [{"_type": "EdgeCreated", "source_uid": "uid-linye-01", "target_uid": "uid-cc-02", "relation": "TRUSTS"}]}``
        ``identity = AgentIdentity(names={"uid-linye-01": "Lin Yue", "uid-cc-02": "CC"}, surfaces={}, types={})``
        ``scores = score_relations_cumulative(corpus, chapters, identity, build_gold_alias_map(corpus))``
        ``set(scores) == {"alias_only", "semantic", "semantic_any_direction"}`` is true even when the current chapter's relation has zero matches."""

    agent_to_gold = dict(agent_to_gold or {})
    gold = set()
    for number in sorted(chapters):
        if number not in corpus.chapters:
            continue
        for item in corpus.chapter(number).new_relations:
            relation = str(item.get("type", ""))
            if relation == PARTICIPANT_RELATION:
                continue
            source = alias_map.get(str(item.get("source", "")), str(item.get("source", "")))
            target = alias_map.get(str(item.get("target", "")), str(item.get("target", "")))
            gold.add((source, relation, target))

    alias_only, semantic = set(), set()
    for number in sorted(chapters):
        for record in chapters[number]:
            if _record_type(record) != "EdgeCreated":
                continue
            relation = str(record.get("relation", ""))
            if relation == PARTICIPANT_RELATION:
                continue
            source = identity.canonical(str(record.get("source_uid", "")), alias_map)
            target = identity.canonical(str(record.get("target_uid", "")), alias_map)
            alias_only.add((source, relation, target))
            semantic.add((agent_to_gold.get(source, source), relation,
                          agent_to_gold.get(target, target)))

    exact_matched, exact_consumed = match_relations(gold, semantic)
    any_matched, any_consumed = match_relations(gold, semantic, any_direction=True)
    return {
        "alias_only": _metrics(gold, alias_only),
        "semantic": _metrics(gold, semantic, matched=exact_matched, consumed=exact_consumed),
        "semantic_any_direction": _metrics(
            gold, semantic, matched=any_matched, consumed=any_consumed,
        ),
    }


def score_run(corpus: GoldCorpus, chapters: dict[int, list[dict[str, Any]]],
              *, label="", aligner=None, entity_aligner=None) -> dict[str, Any]:
    """Score all retained chapter extracts and cumulative entity/relation identity.

    Args:
        corpus: Loaded gold chapter expectations; for example, ``GoldCorpus.load(gold_dir, corpus_id="tcjbf")``.
        chapters: Mapping from chapter numbers to ordered retained extract records; chapter 12 can contain ``{"_type": "EdgeCreated", "source_uid": "uid-linye-01", "target_uid": "uid-cc-02", "relation": "TRUSTS"}``.
        label: Stable run/corpus label used in the result and semantic-alignment scope; for example, ``"tcjbf-repeat-1"``.
        aligner: Optional event semantic aligner; use an ``EventAligner`` backed by the evaluation gateway, or ``None`` for exact matching.
        entity_aligner: Optional entity semantic aligner whose accepted pairs are reused for relation endpoints; use ``None`` when no model alignment is configured.

    Returns:

        Mapping with label, scored chapter count, aggregate dimensions, cumulative
        entity/relation scores, and per-chapter results.

    Example:
        report = score_run(corpus, changes, label="repeat-1", aligner=event_aligner)"""
    alias_map = build_gold_alias_map(corpus)
    identity = build_agent_identity(chapters)
    scores = []
    for number in sorted(chapters):
        if number not in corpus.chapters:
            continue
        scores.append(score_chapter(
            corpus.chapter(number), chapters[number], identity, alias_map, aligner=aligner,
        ))
    entity_cumulative = score_entities_cumulative(
        corpus, chapters, identity, alias_map,
        scope=label or "run", entity_aligner=entity_aligner,
    )
    # Relations reuse the entity alignment: an endpoint the agent named differently
    # would otherwise make the relation unmatchable however correct the fact is.
    agent_to_gold = {agent: gold for gold, agent in entity_cumulative["semantic_pairs"]}
    return {
        "label": label,
        "scored_chapters": len(scores),
        "aggregate": _aggregate(scores, DIMENSIONS),
        "entity_cumulative": entity_cumulative,
        "relation_cumulative": score_relations_cumulative(
            corpus, chapters, identity, alias_map, agent_to_gold=agent_to_gold,
        ),
        "chapters": scores,
    }


def score_workspace(corpus: GoldCorpus, workspace_root, *, label="", aligner=None,
                    entity_aligner=None) -> dict[str, Any]:
    """Load retained workspace extracts and score them against a gold corpus.

    Args:
        corpus: Loaded gold chapter expectations; for example, ``GoldCorpus.load(gold_dir, corpus_id="tcjbf")``.
        workspace_root: Novel workspace root containing immutable ``extracts/`` records; for example, ``Path("novels/tcjbf")``.
        label: Stable run label used in the returned report; for example, ``"tcjbf-repeat-1"``.
        aligner: Optional event semantic aligner; use an ``EventAligner`` backed by the evaluation gateway, or ``None`` for exact matching.
        entity_aligner: Optional entity semantic aligner reused for relation endpoints, or ``None``.

    Returns:

        Same scoring report mapping as score_run, with label defaulting to the path.

    Example:
        report = score_workspace(corpus, "runs/demo-workspace", label="demo")"""
    return score_run(
        corpus, load_extract_changes(workspace_root),
        label=label or str(workspace_root), aligner=aligner, entity_aligner=entity_aligner,
    )
