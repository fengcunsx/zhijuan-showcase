"""Point-in-time readback assertions — does the graph answer "what was X at ch.N?".

Creation is measured as a per-chapter *delta*: what did this chapter add.  That is the
wrong shape for updates.  An update is a state transition over story time, and the
reason the dual-time-axis machinery exists is to answer a question no delta can:

    recall(林弦, chapter=ch.7).职位   → 设计师
    recall(林弦, chapter=ch.9).职位   → 莱茵猫IP开发运营小组组长

Gold already contains exactly the material to derive those expectations.  Every
`entity_updates[].property_changes[]` row with a non-empty `old_value` is a real
transition, and the chapter it is recorded under says when it happened, so one gold
row yields two assertions: the old value must still be readable one chapter before,
and the new value must be readable at the transition chapter.

What this measures is the *machine*, end to end — property versioning, `story_until`
closure, and the reveal-time gate — rather than whether the agent emitted a
particular record shape.  That is why the same executor serves the edit path: after a
correction is applied, these assertions must pass and earlier points must not have
moved.

## Which time axis

Assertions read the **narrative axis** (`chapter=`, no `anchor_rank`).
`MemoryReader.recall` filters property versions by `reveal_at <= chapter` and then
takes the highest `story_from`, which is exactly "as known by chapter N" for a
linear ingest.  The story axis would need a chapter→rank watermark, and no such
mapping exists in the schema (`get_current_story_rank` only reports a world's current
counter), so flashback-ordered readback is out of scope here.

## Outcomes are not binary

`not_recorded` is kept strictly separate from `wrong_value`.  If the agent never wrote
the property, there is *no behaviour to test* and the temporal machinery has not been
exercised — reporting that as a failure would manufacture a confident wrong number,
the exact trap this project has hit repeatedly (see `doc/r6-measurability-and-context-
ablation.md`).  Only `wrong_value` is evidence against the machine.

Nothing here mutates gold, the graph, or any retained run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Any

from evaluation.participant_scoring import _CachedAligner


# Outcome buckets.  Only WRONG_VALUE indicts the temporal machinery.
PASS = "pass"
WRONG_VALUE = "wrong_value"
NOT_RECORDED = "not_recorded"
ENTITY_MISSING = "entity_missing"
UNVERIFIABLE = "unverifiable"

VERDICTS = (PASS, WRONG_VALUE, NOT_RECORDED, ENTITY_MISSING, UNVERIFIABLE)


@dataclass(frozen=True)
class Assertion:
    """One expectation that reading an entity property at a chapter yields a value.

    Example:
        assertion = Assertion("林弦", "职位", "ch.7", "设计师", "before", "ch.8")

    Attributes:
        entity: ``str``
        key: ``str``
        chapter: ``str``
        expected: ``str``
        kind: ``str``
        source_chapter: ``str``

    Args:
        entity: ``str``
        key: ``str``
        chapter: ``str``
        expected: ``str``
        kind: ``str``
        source_chapter: ``str``"""

    entity: str
    key: str
    chapter: str
    expected: str
    kind: str                 # "before" (old value still holds) | "after" (new value)
    source_chapter: str       # the gold chapter the transition was recorded under

    @property
    def label(self) -> str:
        """Return the compact human-readable assertion coordinate.

        Returns:

            String in entity.key@chapter(kind) form.

        Example:
            label = assertion.label"""
        return f"{self.entity}.{self.key}@{self.chapter}({self.kind})"

    def to_dict(self) -> dict[str, Any]:
        """Serialize assertion fields and include their display label.

        Returns:

            Mapping with entity/key/chapter/expected/kind/source_chapter and label.

        Example:
            payload = assertion.to_dict()"""
        return {**asdict(self), "label": self.label}


def _chapter_id(number: int) -> str:
    """Format an integer chapter as the graph narrative-time identifier.

    Args:
        number: Positive chapter number; e.g. ``number=15``.

    Returns:

        String in ch.<number> form; e.g. "ch.7".

    Example:
        chapter = _chapter_id(7)"""
    return f"ch.{number}"


def derive_assertions(corpus, chapters: int = 0) -> tuple[Assertion, ...]:
    """Derive point-in-time expectations from gold's old_value/new_value pairs.

    Only rows with a non-empty `old_value` are transitions.  A row whose old value is
    blank is a first assignment — new information, not a state change — and asserting
    a "before" value for it would test something gold never claimed.

    A transition recorded at chapter 1 yields no "before" assertion: there is no
    earlier chapter to read.

    Args:
        corpus: Gold corpus with chapter-keyed entity property updates; for example, ``GoldCorpus.load(gold_dir, corpus_id="tcjbf")``.
        chapters: Optional maximum chapter number to include; ``0`` includes every gold chapter.

    Returns:

        Tuple of Assertion values, with before assertions for transitions after
        chapter 1 and after assertions for non-empty new values.

    Example:
        assertions = derive_assertions(corpus, chapters=9)"""

    numbers = sorted(corpus.chapters)
    if chapters:
        numbers = [number for number in numbers if number <= chapters]

    assertions: list[Assertion] = []
    for number in numbers:
        gold = corpus.chapter(number)
        for item in gold.entity_updates:
            entity = str(item.get("name", "")).strip()
            if not entity:
                continue
            for change in item.get("property_changes") or ():
                key = str(change.get("key", "")).strip()
                old_value = str(change.get("old_value", "") or "").strip()
                new_value = str(change.get("new_value", "") or "").strip()
                if not key or not old_value:
                    continue
                if number > 1:
                    assertions.append(Assertion(
                        entity=entity, key=key, chapter=_chapter_id(number - 1),
                        expected=old_value, kind="before",
                        source_chapter=_chapter_id(number),
                    ))
                if new_value:
                    assertions.append(Assertion(
                        entity=entity, key=key, chapter=_chapter_id(number),
                        expected=new_value, kind="after",
                        source_chapter=_chapter_id(number),
                    ))
    return tuple(assertions)


_KEY_ALIGN_TOOL = {
    "type": "function",
    "function": {
        "name": "report_property_key_alignment",
        "description": "把 gold 的属性名与图中实际的属性名按所指属性配对。宁缺毋滥。",
        "parameters": {
            "type": "object",
            "properties": {
                "pairs": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "gold": {"type": "string", "description": "gold 属性名，原样照抄"},
                            "agent": {"type": "string", "description": "图中属性名，原样照抄"},
                            "reason": {"type": "string", "description": "一句话依据"},
                        },
                        "required": ["gold", "agent"],
                    },
                }
            },
            "required": ["pairs"],
        },
    },
}


class PropertyKeyAligner(_CachedAligner):
    """Pair a gold property name with the key the agent actually used.

    Property keys are free-form Chinese chosen independently by gold's author and by
    the agent, so 「职位」 and 「职位/身份」 denote the same property while 「职位」 and
    「性格」 do not.  Without this, a correct value stored under a differently-worded
    key reads as `not_recorded`, which understates the machine rather than testing it.

    Example:
        ``item = PropertyKeyAligner()``"""

    TOOL = _KEY_ALIGN_TOOL
    TOOL_NAME = "report_property_key_alignment"

    def _prompt(self, scope, gold_items, agent_items) -> str:
        """Build the alignment prompt for one entity's complete property key sets.

        Args:
            scope: Entity scope label used to ground the value comparison; for example, ``"Lin Yue / uid-linye-01"``.
            gold_items: Gold property names mapped to chapter evidence; for example, ``{"\u5883\u754c": "At chapter 12 end: \u70bc\u6c14\u4e09\u5c42"}``.
            agent_items: Graph property names mapped to current value descriptions; for example, ``{"\u5883\u754c": "\u70bc\u6c14\u4e8c\u5c42"}``.

        Returns:

            Chinese instruction string requiring an explicit pairs tool response.

        Example:
            prompt = aligner._prompt("林弦", {"职位": "设计师"}, {"职业": "程序员"})"""
        return (
            f"下面是同一个实体（{scope}）的两组属性：gold（金标准）与 agent（图中实际写入）。\n"
            "属性名是两边各自起的，同一个属性可能措辞不同。请把**描述实体同一个方面**的配成一对。\n\n"
            "# 规则\n"
            "- gold/agent 字段必须原样照抄清单里 name= 后面的字符串，不要加引号，不要改写。\n"
            "- 一个 gold 属性最多配一个 agent 属性，反之亦然。\n"
            "- 判断依据是**这个属性描述实体的哪一方面**：职业 与 职位 都在讲「他做什么工作」，配；\n"
            "  常驻地 与 所在地 都在讲「他人在哪」，配。\n"
            "- **绝对不要因为两个属性此刻的值碰巧相同就配对。** 值只是帮你认出这是哪一方面的线索，\n"
            "  不是配对依据。同一方面的属性在不同时间点值本来就会不同。\n"
            "- 描述不同方面的不配：职位 与 性格、女儿死亡详情 与 女儿姓名、职业 与 身份（身份讲的是\n"
            "  「他是谁」，职业讲的是「他做什么工作」）。\n"
            "- 配不上就不配，宁缺毋滥。\n\n"
            + self._block("gold 属性", gold_items) + "\n\n"
            + self._block("agent 属性", agent_items) + "\n\n"
            "调用 report_property_key_alignment 返回配对。"
        )


_VALUE_JUDGE_TOOL = {
    "type": "function",
    "function": {
        "name": "report_value_match",
        "description": "判断图中读到的属性值是否表达了期望值的核心事实。",
        "parameters": {
            "type": "object",
            "properties": {
                "match": {"type": "boolean", "description": "是否表达了同一核心事实"},
                "reason": {"type": "string", "description": "一句话依据"},
            },
            "required": ["match"],
        },
    },
}


class PropertyValueJudge:
    """Decide whether a read value expresses the expected fact.

    Gold values are prose of very different lengths (「设计师」 versus a paragraph about
    how a character's daughter died), so string equality would report a machine failure
    for a correct answer.  A failed model call returns ``None`` rather than ``False``:
    an infrastructure error must not become the verdict "the graph holds the wrong
    value", which is how a silent zero survives review.

    Args:
        gateway: Optional synchronous model gateway used only when a value verdict misses cache; ``None`` means cache-only evaluation.
        model: Model ID sent with uncached property-value judgments; omitted uses the configured default.
        cache_path: Optional JSON cache file loaded at construction and updated after valid verdicts; e.g. ``Path("evaluation/cache/tcjbf-values.json")``.

    Example:
        ``item = PropertyValueJudge(gateway=gateway, model=model, cache_path=cache_path)``"""

    def __init__(self, gateway=None, *, model=None, cache_path=None):
        """Configure the optional judge gateway and load an existing JSON cache.

        Args:
            gateway: Optional synchronous provider-neutral model gateway used for uncached verdicts; pass ``None`` for cache-only checks.
            model: Provider model identifier for value judgments; for example, ``"deepseek-v4-flash"``.
            cache_path: Optional persisted verdict-cache JSON path; for example, ``Path("evaluation/cache/tcjbf-values.json")``.

        Returns:

            None; initializes counters, failures, and cache.

        Example:
            judge = PropertyValueJudge(gateway, cache_path=Path("judge-cache.json"))"""
        from pathlib import Path

        from agent.llm import FLASH

        self.gateway = gateway
        self.model = model or FLASH
        self.cache_path = Path(cache_path).resolve() if cache_path else None
        self.cache: dict[str, Any] = {}
        self.calls = 0
        self.failures: list[dict[str, str]] = []
        if self.cache_path and self.cache_path.is_file():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    @staticmethod
    def _key(entity, key, expected, actual) -> str:
        """Build a stable cache key for one entity/property value comparison.

        Args:
            entity: Entity surface name string; e.g. ``entity="林越"``.
            key: Property key being compared; for example, ``"\u5883\u754c"``.
            expected: Gold value at the assertion chapter; for example, ``"\u70bc\u6c14\u4e09\u5c42"``.
            actual: Current graph-read value; for example, ``"\u70bc\u6c14\u4e8c\u5c42"``.

        Returns:

            First 32 lowercase hexadecimal characters of the SHA-256 cache digest.

        Example:
            cache_key = PropertyValueJudge._key("林弦", "职位", "设计师", "设计师")"""
        import hashlib

        payload = json.dumps(
            {"entity": entity, "key": key, "expected": expected, "actual": actual},
            ensure_ascii=False, sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    def judge(self, entity: str, key: str, expected: str, actual: str) -> bool | None:
        """Judge semantic equivalence, returning None when no verdict is supportable.

        Args:
            entity: Entity surface name; e.g. ``entity="林越"``.
            key: Property name; e.g. ``key="林越"``.
            expected: Gold value text; e.g. ``expected="林越"``.
            actual: Value read from the graph; e.g. ``actual="林越"``.

        Returns:

            True for a match, False for a supported mismatch, or None for empty inputs,
            unavailable gateway, or failed/malformed model response.

        Example:
            verdict = judge.judge("林弦", "职位", "设计师", "一名设计师")"""

        expected, actual = expected.strip(), actual.strip()
        if not expected or not actual:
            return None
        if expected == actual:
            return True
        cache_key = self._key(entity, key, expected, actual)
        if cache_key in self.cache:
            return self.cache[cache_key]
        if self.gateway is None:
            return None
        verdict = self._request(entity, key, expected, actual)
        if verdict is None:
            self.failures.append({"entity": entity, "key": key, "expected": expected[:200]})
            return None
        self.cache[cache_key] = verdict
        self.flush()
        return verdict

    def _request(self, entity, key, expected, actual) -> bool | None:
        """Ask the model for a structured semantic match verdict.

        Args:
            entity: Entity surface name; e.g. ``entity="林越"``.
            key: Property key being judged; for example, ``"\u5883\u754c"``.
            expected: Gold value text, truncated to 800 characters in the prompt; for example, ``"\u70bc\u6c14\u4e09\u5c42"``.
            actual: Graph value text, truncated to 800 characters in the prompt; for example, ``"\u70bc\u6c14\u4e8c\u5c42"``.

        Returns:

            Boolean from report_value_match, or None for absent/malformed tool output.

        Example:
            verdict = judge._request("林弦", "职位", "设计师", "一名设计师")"""
        from agent.model import ModelRequest

        prompt = (
            f"实体「{entity}」的属性「{key}」。\n"
            f"期望值（来自金标准）：{expected[:800]}\n"
            f"实际值（图中读到）：{actual[:800]}\n\n"
            "这两者是否表达了**同一个核心事实**？措辞、详略、句式不同不影响判断；"
            "只要实际值说的是期望值那件事就算匹配。若实际值说的是另一件事、"
            "或明显是该属性的**另一个时间点的状态**，则不匹配。\n"
            "调用 report_value_match 返回判断。"
        )
        response = self.gateway.complete_sync(ModelRequest.from_dicts(
            [{"role": "user", "content": prompt}],
            model=self.model,
            tools=(_VALUE_JUDGE_TOOL,),
            max_output_tokens=1024,
            options={"temperature": 0.0},
        ))
        self.calls += 1
        call = next(
            (item for item in response.message.tool_calls if item.name == "report_value_match"),
            None,
        )
        if call is None:
            return None
        arguments = call.arguments
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return None
        if not isinstance(arguments, dict) or "match" not in arguments:
            return None
        return bool(arguments["match"])

    def flush(self):
        """Persist cached verdicts to the configured JSON path, if any.

        Returns:

            None; does nothing when cache_path is unset.

        Example:
            judge.flush()"""
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self.cache, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )


def _resolve_graph_key(properties: dict, gold_key: str, *, entity, expected_values=(),
                       aligner=None):
    """Decide which graph key denotes `gold_key`.  Returns (graph_key, how).

    Resolved **once per (entity, gold key) against the entity's whole key set**, then
    reused at every chapter.  Deciding per chapter let the same gold property pair
    with a different graph key at different points — which is both incoherent (a slot
    does not change identity with the reading chapter) and the source of a false
    `wrong_value`: at ch.7 「职位」 found no 职位/职业 yet and paired with 「身份」.

    Fixing the pairing is also what stops the instrument grading itself.  If the
    agent split one slot across two open keys, a per-chapter pairing would pick
    whichever key happened to hold the expected value and pass at both points,
    hiding exactly the defect this test exists to find.  With one key fixed, a split
    necessarily shows up as `wrong_value` or `not_recorded`.

    Args:
        properties: Entity property mapping returned by ``MemoryReader.recall``; keys are canonical graph property names and values are the values visible in the selected snapshot.
        gold_key: Canonical property name from the gold chapter delta, such as ``"mood"``.
        entity: Entity name or UID included in the alignment prompt; e.g. ``"林越 / uid-linye-01"``.
        expected_values: Non-empty gold values used to keep the key match grounded; e.g. ``("警觉",)`` for the chapter-12 mood transition.
        aligner: Optional cached PropertyKeyAligner; ``None`` allows only exact key matches.

    Returns:

        ``tuple`` value

    Example:
        ``key, how = _resolve_graph_key({"mood": "警觉"}, "mood", entity="林越 / uid-linye-01", expected_values=("警觉",), aligner=None)`` resolves the exact key once for every chapter snapshot."""

    if not properties:
        return None, "no_properties"
    stripped = gold_key.strip()
    for candidate in properties:
        if str(candidate).strip() == stripped:
            return candidate, "exact"
    for candidate in properties:
        text = str(candidate).strip()
        if text and (text in stripped or stripped in text):
            return candidate, "containment"
    if aligner is None:
        # Nobody looked.  Only a lexical match was attempted, so a semantic counterpart
        # may well exist; claiming "not recorded" here would invent a verdict.
        return None, "no_aligner"
    # Values go in as evidence of *which aspect* a key describes; the prompt forbids
    # pairing on a value coincidence, and a global pairing removes the opportunity.
    pairs = aligner.align(
        f"{entity}",
        {stripped: "该属性历次取值：" + " / ".join(str(v) for v in expected_values if v)},
        {
            str(candidate): "当前值：" + _render_values(value)
            for candidate, value in properties.items()
        },
    )
    matched = pairs.get(stripped)
    if matched and matched in properties:
        return matched, "aligned"
    # The aligner saw every key with its value and committed to no pair.  That is a
    # judgement, not ignorance, so it counts as "this slot is absent from the graph".
    return None, "declined"


_MISSING = object()


def _snapshot_properties(snapshot):
    """Return the property map from a `recall` snapshot, or `_MISSING`.

    `recall` nests properties under `entity`, and reading the wrong level yields an
    empty dict that looks exactly like "the agent never wrote this" — a silent
    `not_recorded` for every assertion.  The sentinel keeps a shape mismatch loud:
    an absent container is `unverifiable`, only an absent *key* is `not_recorded`.

    Args:
        snapshot: Mapping returned by ``MemoryReader.recall``; the property mapping is nested under ``snapshot["entity"]["properties"]``.

    Returns:

        The nested property mapping, or the private ``_MISSING`` sentinel when the snapshot has no ``entity.properties`` container.

    Example:
        ``properties = _snapshot_properties({"entity": {"properties": {"mood": "警觉"}}})`` returns ``{"mood": "警觉"}``; a missing nested container returns ``_MISSING`` rather than an empty mapping."""

    if not isinstance(snapshot, dict):
        return _MISSING
    entity = snapshot.get("entity")
    if isinstance(entity, dict) and isinstance(entity.get("properties"), dict):
        return entity["properties"]
    if isinstance(snapshot.get("properties"), dict):
        return snapshot["properties"]     # recall_during returns them at top level
    return _MISSING


def _render_values(entry) -> str:
    """Render a graph property entry's values as one joined string.

    Args:
        entry: Gold expected-value string, value list, or mapping with a ``values`` sequence; for example, ``{"values": ["\u70bc\u6c14\u4e09\u5c42"]}``.

    Returns:

        Original string value or values joined with the Chinese list separator.

    Example:
        text = _render_values({"values": ["设计师", "经理"]})"""
    if isinstance(entry, dict):
        values = entry.get("values") or ()
    else:
        values = entry or ()
    if isinstance(values, str):
        return values
    return "、".join(str(value) for value in values)


def run_assertions(reader, assertions, *, novel_id, world_id="W0",
                   key_aligner=None, value_judge=None) -> dict[str, Any]:
    """Execute point-in-time assertions against a graph and report per-verdict detail.

    `reader` is a `MemoryReader`.  Entity resolution goes through `search`, so gold's
    naming is matched the same way the agent's own tools match it.

    Args:
        reader: Graph reader exposing scoped entity lookup, property history, search, and recall; production runs pass the GraphMemory reader for the target novel.
        assertions: Assertion values from ``derive_assertions``; for example, the before/after checks for 林越 mood created from chapter 12’s ``old_value`` and ``new_value``.
        novel_id: Required tenant identifier that scopes novel data; e.g. ``novel_id="tcjbf"``.
        world_id: Local story-world identifier for the chapter; e.g. ``world_id="W0"``.
        key_aligner: Optional PropertyKeyAligner that resolves each gold key once against the entity’s complete graph key set.
        value_judge: Optional PropertyValueJudge for semantic comparison of prose values; failed model requests are reported as unverifiable, not as wrong graph facts.

    Returns:

        Report mapping with per-assertion verdicts (including ``correct``, ``wrong_value``, ``not_recorded`` or ``unverifiable``) and aggregate counts for the supplied novel/world scope.

    Example:
        ``assertions = derive_assertions(corpus, chapters=12); report = run_assertions(reader, assertions, novel_id="tcjbf", world_id="W0", key_aligner=key_aligner, value_judge=value_judge)`` checks each chapter-12 property before and after its declared transition against scoped graph reads."""

    results: list[dict[str, Any]] = []
    resolved: dict[str, str | None] = {}
    resolve_errors: dict[str, str] = {}
    key_plan: dict[tuple[str, str], tuple[str | None, str]] = {}

    # ── pass 1: resolve each entity and fix one graph key per gold property ──
    expected_by_slot: dict[tuple[str, str], list[str]] = {}
    for assertion in assertions:
        expected_by_slot.setdefault(
            (assertion.entity, assertion.key), []
        ).append(assertion.expected)

    for entity, gold_key in expected_by_slot:
        if entity not in resolved:
            try:
                found = reader.search(entity, novel_id=novel_id, world_id=world_id)
                match = (found or {}).get("match")
                resolved[entity] = match["uid"] if match else None
            except Exception as exc:      # a read failure is not a wrong value
                resolved[entity] = None
                resolve_errors[entity] = f"{type(exc).__name__}: {exc}"
        uid = resolved.get(entity)
        if not uid:
            key_plan[(entity, gold_key)] = (None, "entity_unresolved")
            continue
        try:
            # Unfiltered: the pairing is a property of the slot, not of a chapter.
            full = _snapshot_properties(
                reader.recall(uid, novel_id=novel_id, world_id=world_id)
            )
        except Exception as exc:
            key_plan[(entity, gold_key)] = (None, f"read_failed:{type(exc).__name__}: {exc}")
            continue
        if full is _MISSING:
            key_plan[(entity, gold_key)] = (None, "read_failed:no property map")
            continue
        key_plan[(entity, gold_key)] = _resolve_graph_key(
            full, gold_key, entity=entity,
            expected_values=expected_by_slot[(entity, gold_key)],
            aligner=key_aligner,
        )

    # ── pass 2: read each point through the already-fixed key ──
    for assertion in assertions:
        record: dict[str, Any] = {**assertion.to_dict(), "actual": "", "graph_key": ""}
        uid = resolved.get(assertion.entity)
        if not uid:
            error = resolve_errors.get(assertion.entity)
            record["verdict"] = UNVERIFIABLE if error else ENTITY_MISSING
            if error:
                record["error"] = error
            results.append(record)
            continue

        graph_key, how = key_plan.get((assertion.entity, assertion.key), (None, "undecided"))
        record["key_resolution"] = how
        if graph_key is None and how.startswith("read_failed"):
            record["verdict"] = UNVERIFIABLE
            record["error"] = how
            results.append(record)
            continue

        try:
            snapshot = reader.recall(
                uid, novel_id=novel_id, world_id=world_id, chapter=assertion.chapter,
            )
        except Exception as exc:
            record["verdict"] = UNVERIFIABLE
            record["error"] = f"{type(exc).__name__}: {exc}"
            results.append(record)
            continue

        properties = _snapshot_properties(snapshot)
        if properties is _MISSING:
            record["verdict"] = UNVERIFIABLE
            record["error"] = "recall snapshot carried no property map"
            results.append(record)
            continue

        if graph_key is None:
            # An absence only counts once something actually looked: no properties at
            # all, or an aligner that saw them with their values and committed to no
            # pair.  With no aligner available only a lexical match was tried, and
            # scoring that as `not_recorded` is how a correct 职业/职位 pairing got
            # read as never-written.
            record["available_keys"] = sorted(str(item) for item in properties)[:12]
            record["verdict"] = (
                UNVERIFIABLE if how == "no_aligner" else NOT_RECORDED
            )
            results.append(record)
            continue

        if graph_key not in properties:
            # The slot exists, but this version is not revealed by this chapter.
            record["verdict"] = NOT_RECORDED
            record["graph_key"] = str(graph_key)
            record["available_keys"] = sorted(str(item) for item in properties)[:12]
            results.append(record)
            continue

        entry = properties[graph_key]
        actual = _render_values(entry)
        record["graph_key"] = str(graph_key)
        record["actual"] = actual
        # Without a judge, only exact equality can be asserted.  Two differing strings
        # are `unverifiable`, not `wrong_value`: gold values are prose, so textual
        # inequality on its own is no evidence the graph holds the wrong state.
        verdict = (
            value_judge.judge(assertion.entity, assertion.key, assertion.expected, actual)
            if value_judge is not None
            else (True if actual.strip() == assertion.expected.strip() else None)
        )
        if verdict is None:
            record["verdict"] = UNVERIFIABLE
        else:
            record["verdict"] = PASS if verdict else WRONG_VALUE
        results.append(record)

    counts = {verdict: 0 for verdict in VERDICTS}
    for item in results:
        counts[item["verdict"]] = counts.get(item["verdict"], 0) + 1

    testable = counts[PASS] + counts[WRONG_VALUE]
    return {
        "schema_version": 1,
        "novel_id": novel_id,
        "world_id": world_id,
        "assertions": len(results),
        "counts": counts,
        # Only assertions that actually reached a stored value can score the machine.
        # Dividing by the full assertion count would let "never written" masquerade
        # as "read back wrong" and silently deflate the number.
        "testable": testable,
        "accuracy": round(counts[PASS] / testable, 6) if testable else None,
        "results": results,
    }
