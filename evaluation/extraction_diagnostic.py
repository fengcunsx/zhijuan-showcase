"""Focused experiments that isolate extraction planning, context, and writing.

This module is deliberately outside the production Agent contract.  It observes
the existing MemoryAgent through hooks and uses tenant-scoped, uniquely named
live runs so diagnosis cannot silently change extraction behavior.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

from agent.llm import FLASH, LLM
from agent.memory_agent import EXTRACT_SYSTEM, MemoryAgent
from agent.model import Message, ModelRequest
from agent.smoke_memory import DeterministicSmokeEmbedder
from evaluation import (
    AgentCompletionEvaluator,
    ChapterInvariantEvaluator,
    EvaluationRegistry,
    EvaluationRunner,
    ModelOutputEvaluator,
    TenantGraphHealthEvaluator,
    ToolOutcomeEvaluator,
)
from evaluation.corpus_runner import CorpusAuditRunner, cleanup_novel, write_audit_report
from evaluation.gold import GoldCorpus
from graphMemory import config
from graphMemory.memory_system import MemorySystem
from orchestration import ChapterOrchestrator
from workspace import WorkspaceManager


DEFAULT_TARGETS = (2, 10, 15, 19, 23)

_INVENTORY_PARAMETERS = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "surface": {"type": "string", "description": "文中称呼"},
                    "type": {
                        "type": "string",
                        "enum": ["人物", "势力", "物品", "地点", "概念", "事件"],
                    },
                    "world_id": {"type": "string"},
                },
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subj": {"type": "string"},
                    "rel": {"type": "string"},
                    "obj": {"type": "string"},
                    "world_id": {"type": "string"},
                },
            },
        },
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "participants": {"type": "array", "items": {"type": "string"}},
                    "world_id": {"type": "string"},
                },
            },
        },
    },
    "required": ["entities"],
}

INVENTORY_TOOL = {
    "type": "function",
    "function": {
        "name": "record_inventory",
        "description": "turn-1 盘点：登记本章所有具名实体/关系/事件作为覆盖清单。只调一次。",
        "parameters": _INVENTORY_PARAMETERS,
    },
}


def _json_copy(value):
    """Round-trip a value through JSON to produce a detached serializable copy.

    Args:
        value: Structure accepted by ``json.dumps``; values unsupported by JSON are
            converted to strings with ``default=str``.

    Returns:
        A newly decoded JSON-compatible structure with the same values and shape as
        the serialized input. Mutable containers in the result are detached copies.

    Example:
        ``source = {"tool_calls": [{"name": "search", "arguments":
        {"query": "林弦"}}], "scores": [1, 0.5]}``; assigning
        ``copied = _json_copy(source)`` gives
        ``copied == {"tool_calls": [{"name": "search", "arguments":
        {"query": "林弦"}}], "scores": [1, 0.5]}`` and ``copied is not source``.
    """
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _arguments(value) -> dict[str, Any]:
    """Decode tool arguments into a dictionary.

    Args:
        value: JSON text, a mapping or pair iterable accepted by ``dict``, or a
            falsey value treated as empty.

    Returns:
        The parsed JSON object for a string containing an object, or a shallow dict
        made from a non-string input. Malformed JSON, JSON scalars/lists, and falsey
        non-string inputs return ``{}``.

    Raises:
        TypeError: A truthy non-string input cannot be converted with ``dict``.
        ValueError: A truthy iterable has entries that ``dict`` cannot interpret as
            key/value pairs.

    Example:
        ``_arguments('{"name":"林弦"}')`` returns ``{"name": "林弦"}``;
        ``_arguments(1)`` raises ``TypeError`` because the truthy integer is not a
        mapping or pair iterable.
    """
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return dict(value or {})


def _metric(expected, actual) -> dict[str, Any]:
    """Compute exact set coverage and precision for one diagnostic dimension.

    Args:
        expected: Iterable of gold values; for a chapter-1 subset, ``{"林弦", "大脸猫"}``.
        actual: Iterable of observed values; for the same probe, ``{"林弦", "大脸猫", "女人"}``.

    Returns:
        Mapping with ``gold``, ``actual``, and ``matched`` counts; ``coverage`` and
        ``precision`` fractions rounded to six places; and sorted ``missing`` and
        ``extra`` values.

    Example:
        ``_metric({"林弦", "大脸猫"}, {"林弦", "大脸猫", "女人"})`` returns
        ``{"gold": 2, "actual": 3, "matched": 2, "coverage": 1.0,
        "precision": 0.666667, "missing": [], "extra": ["女人"]}``.
    """
    expected, actual = set(expected), set(actual)
    matched = expected & actual
    return {
        "gold": len(expected),
        "actual": len(actual),
        "matched": len(matched),
        "coverage": round(len(matched) / max(len(expected), 1), 6),
        "precision": round(len(matched) / max(len(actual), 1), 6),
        "missing": sorted(expected - matched),
        "extra": sorted(actual - matched),
    }


def score_inventory(gold, inventory) -> dict[str, Any]:
    """Score exact entity, relation, and event overlap against one gold chapter delta.

    Args:
        gold: ``GoldChapter`` whose new entities, relations, and events define the expected delta; for example, ``corpus.chapter(12)``.
        inventory: Probe or gold-guided mapping with ``entities``, ``relations``, and ``events`` lists; for chapter 12 use ``build_gold_inventory(corpus, 12)``.

    Returns:
        Mapping with ``entity``, ``relation``, and ``event`` metric mappings. Each
        dimension reports counts, coverage, precision, missing values, and extras.

    Example:
        With chapter 12's gold inventory (entities ``许云``, ``赵总``, ``林弦``;
        event ``赵英珺与许云交锋``), ``score_inventory(corpus.chapter(12),
        build_gold_inventory(corpus, 12))`` reports entity ``gold=0, actual=3,
        matched=0, coverage=0.0, precision=0.0, missing=[], extra=["林弦", "许云",
        "赵总"]`` because the three entity records are updates, not new entities;
        the event metric is ``gold=1, actual=1, matched=1, coverage=1.0,
        precision=1.0, missing=[], extra=[]``.
    """

    gold_relations = {
        (
            str(item.get("source", "")),
            str(item.get("type", "")),
            str(item.get("target", "")),
        )
        for item in gold.new_relations
    }
    actual_relations = {
        (
            str(item.get("subj", "")),
            str(item.get("rel", "")),
            str(item.get("obj", "")),
        )
        for item in inventory.get("relations", ())
    }
    return {
        "entity": _metric(
            (str(item.get("name", "")) for item in gold.new_entities),
            (str(item.get("surface", "")) for item in inventory.get("entities", ())),
        ),
        "relation": _metric(gold_relations, actual_relations),
        "event": _metric(
            (str(item.get("name", "")) for item in gold.new_events),
            (str(item.get("name", "")) for item in inventory.get("events", ())),
        ),
    }


def build_gold_inventory(corpus: GoldCorpus, chapter: int) -> dict[str, Any]:
    """Project one gold chapter delta into MemoryAgent's inventory input shape.

    Args:
        corpus: Loaded gold corpus whose chapter YAML contains expected entities, relations, and events; for example, ``GoldCorpus.load(gold_dir, corpus_id="tcjbf")``.
        chapter: One-based chapter number to project; e.g. ``chapter=12``.

    Returns:

        Mapping with entities, relations, events, and updates lists; entries use
        W0 world scope and current inventory field names.

    Example:
        inventory = build_gold_inventory(corpus, chapter=1)"""

    gold = corpus.chapter(chapter)
    known_types: dict[str, str] = {}
    for number in sorted(corpus.chapters):
        if number > chapter:
            break
        for item in corpus.chapter(number).new_entities:
            name = str(item.get("name", ""))
            entity_type = str(item.get("type", ""))
            if name:
                known_types[name] = entity_type
            for alias in item.get("aliases") or ():
                known_types[str(alias)] = entity_type

    entities = []
    seen = set()
    for item in (*gold.new_entities, *gold.entity_updates):
        surface = str(item.get("name", ""))
        if not surface or surface in seen:
            continue
        seen.add(surface)
        entities.append({
            "surface": surface,
            "type": str(item.get("type", "")) or known_types.get(surface, "人物"),
            "world_id": "W0",
        })
    return {
        "entities": entities,
        "relations": [
            {
                "subj": str(item.get("source", "")),
                "rel": str(item.get("type", "")),
                "obj": str(item.get("target", "")),
                "world_id": "W0",
            }
            for item in gold.new_relations
        ],
        "events": [
            {
                "name": str(item.get("name", "")),
                "participants": [
                    str(participant.get("name", ""))
                    for participant in item.get("participants") or ()
                    if participant.get("name")
                ],
                "world_id": "W0",
            }
            for item in gold.new_events
        ],
        # Gold records state change as old_value → new_value per property.  Rows whose
        # old_value is empty are first assignments, not migrations, and belong to the
        # entity itself; only real migrations become inventory update items.
        "updates": [
            {
                "target": str(item.get("name", "")),
                "key": str(change.get("key", "")),
                "new_value": str(change.get("new_value", "")),
                "world_id": "W0",
            }
            for item in gold.entity_updates
            for change in item.get("property_changes") or ()
            if str(item.get("name", ""))
            and str(change.get("key", ""))
            and str(change.get("old_value", "")).strip()
        ],
    }


class InventoryProbe:
    """Run only turn one of the workflow with only record_inventory exposed.

    Example:
        probe = InventoryProbe(DEFAULT_MANIFEST, model=FLASH, temperature=0.0, max_concurrent=3)

    Args:
        manifest: Gold corpus/run manifest or path that identifies the chapter inputs and target novel; the probe uses it to compare the inventory call with the requested chapter delta.
        model: Model identifier passed to the MemoryAgent factory; for the smoke diagnostic use ``FLASH``.
        temperature: Sampling temperature pinned by ``ModelOptionsGateway`` for every diagnostic model request; use ``0.0`` for a reproducible comparison.
        max_concurrent: Maximum number of corpus chapters the diagnostic runner evaluates concurrently."""

    def __init__(self, manifest, *, model=FLASH, temperature=0.0, max_concurrent=3):
        """Bind corpus metadata and configure a bounded model gateway.

        Args:
            manifest: Validated corpus manifest with source-text and gold directories; for example, ``CorpusManifest.load(DEFAULT_MANIFEST)``.
            model: Model identifier used for every inventory request; the diagnostic default is ``FLASH``.
            temperature: Sampling temperature passed to inventory requests; ``0.0`` is the baseline.
            max_concurrent: Upper bound on simultaneous model requests; the default ``3`` limits concurrent chapter probes.

        Returns:

            None; loads the GoldCorpus and initializes the model gateway.

        Example:
            probe = InventoryProbe(manifest, temperature=0.0, max_concurrent=2)"""
        self.manifest = manifest
        self.model = model
        self.temperature = temperature
        self.gateway = LLM(model=model, max_concurrent=max_concurrent)
        self.gold = GoldCorpus.load(
            manifest.gold_dir,
            corpus_id=manifest.corpus_id,
            version=manifest.version,
        )

    async def run(self, *, targets=DEFAULT_TARGETS, repeats=3, profiles=("current_only", "raw5")):
        """Run the requested chapter/profile/repeat combinations and aggregate scores.

        Args:
            targets: One-based corpus chapters to probe; for example, ``(12, 13)``.
            repeats: Positive number of requests per chapter/profile; ``2`` runs each probe twice for variance comparison.
            profiles: Context-window profiles to compare; for example, ``("current_only", "raw5")`` contrasts current-state-only context with the five-chapter raw-text window.

        Returns:

            Mapping with model settings, profile list, per-run results, and aggregate metrics.

        Example:
            report = await probe.run(targets=(1, 2), repeats=2, profiles=("raw5",))"""
        jobs = [
            self._one(chapter, repeat, profile)
            for profile in profiles
            for chapter in targets
            for repeat in range(1, repeats + 1)
        ]
        results = await asyncio.gather(*jobs)
        return {
            "model": self.model,
            "temperature": self.temperature,
            "repeats": repeats,
            "profiles": list(profiles),
            "results": results,
            "aggregate": aggregate_probe(results),
        }

    async def _one(self, chapter: int, repeat: int, profile: str):
        """Run and score one model inventory call for a chapter/profile/repeat.

        Args:
            chapter: One-based chapter whose extraction inventory is requested; for example, ``12``.
            repeat: One-based repetition number for this chapter/profile measurement; for example, ``1``.
            profile: Context-window profile selected for this request; for example, ``"current_only"``.

        Returns:

            Per-call mapping with status, finish reason, elapsed seconds, usage,
            inventory, exact score, and bounded assistant content.

        Raises:
            ValueError: If profile is unsupported.

        Example:
            result = await probe._one(1, 1, "current_only")"""
        text = self.manifest.text_path(chapter).read_text(encoding="utf-8")
        messages = [Message("system", EXTRACT_SYSTEM + "\n\n本次诊断作用域：novel_id=probe; world_id=W0。")]
        if profile == "raw5":
            for previous in range(max(1, chapter - 5), chapter):
                previous_text = self.manifest.text_path(previous).read_text(encoding="utf-8")
                messages.append(Message("user", f"【ch.{previous} 原文】\n{previous_text}"))
        elif profile != "current_only":
            raise ValueError(f"unsupported inventory profile: {profile}")
        messages.append(Message(
            "user",
            f"【ch.{chapter} 原文】\n{text}\n\n"
            "【作用域】小说 probe；主世界 W0；本章活跃世界 ['W0']。\n"
            "请抽取本章的实体与关系写入知识图谱：先 record_inventory 盘点，再逐项 search-判-写。",
        ))
        started = time.perf_counter()
        response = await self.gateway.complete(ModelRequest(
            messages=tuple(messages),
            model=self.model,
            tools=(INVENTORY_TOOL,),
            max_output_tokens=config.LLM_MAX_TOKENS_FLASH,
            run_id=f"probe-ch{chapter}-{profile}-r{repeat}",
            iteration=1,
            options={"temperature": self.temperature},
        ))
        call = next(
            (item for item in response.message.tool_calls if item.name == "record_inventory"),
            None,
        )
        inventory = _arguments(call.arguments) if call is not None else {}
        usage = response.usage.to_dict() if response.usage else {}
        return {
            "chapter": chapter,
            "repeat": repeat,
            "profile": profile,
            "status": "ok" if call is not None else "missing_inventory_tool_call",
            "finish_reason": response.finish_reason,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "usage": usage,
            "inventory": inventory,
            "score": score_inventory(self.gold.chapter(chapter), inventory),
            "assistant_content": response.message.content[:2_000],
        }


def aggregate_probe(results: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-call inventory scores and usage separately by profile.

    Args:
        results: Iterable of result mappings returned by ``InventoryProbe._one``; each
            mapping supplies at least ``profile``, ``status``, ``score``, and optionally
            token ``usage``.

    Returns:
        Mapping keyed by profile. Each value contains run and successful-call counts,
        aggregated quality counts/fractions by dimension, and summed token usage.

    Example:
        ``aggregate_probe([{"profile": "current_only", "status": "ok",
        "score": {"entity": {"gold": 2, "actual": 3, "matched": 2},
        "relation": {"gold": 0, "actual": 0, "matched": 0},
        "event": {"gold": 0, "actual": 0, "matched": 0}},
        "usage": {"prompt_tokens": 18, "completion_tokens": 7}}])`` returns
        ``{"current_only": {"runs": 1, "successful_inventory_calls": 1,
        "quality": {"entity": {"gold": 2, "actual": 3, "matched": 2,
        "coverage": 1.0, "precision": 0.666667}, "relation": {"gold": 0,
        "actual": 0, "matched": 0, "coverage": 0.0, "precision": 0.0},
        "event": {"gold": 0, "actual": 0, "matched": 0, "coverage": 0.0,
        "precision": 0.0}}, "usage": {"prompt": 18, "completion": 7,
        "cache_hit": 0, "cache_miss": 0}}``.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        grouped.setdefault(result["profile"], []).append(result)
    aggregate = {}
    for profile, items in grouped.items():
        dimensions = {}
        for dimension in ("entity", "relation", "event"):
            gold = actual = matched = 0
            for item in items:
                metric = item.get("score", {}).get(dimension, {})
                gold += int(metric.get("gold", 0))
                actual += int(metric.get("actual", 0))
                matched += int(metric.get("matched", 0))
            dimensions[dimension] = {
                "gold": gold,
                "actual": actual,
                "matched": matched,
                "coverage": round(matched / max(gold, 1), 6),
                "precision": round(matched / max(actual, 1), 6),
            }
        aggregate[profile] = {
            "runs": len(items),
            "successful_inventory_calls": sum(item["status"] == "ok" for item in items),
            "quality": dimensions,
            "usage": {
                key: sum(int(item.get("usage", {}).get(source, 0) or 0) for item in items)
                for key, source in (
                    ("prompt", "prompt_tokens"),
                    ("completion", "completion_tokens"),
                    ("cache_hit", "cache_hit_tokens"),
                    ("cache_miss", "cache_miss_tokens"),
                )
            },
        }
    return aggregate


class ModelOptionsGateway:
    """Diagnostic wrapper that pins sampling without changing AgentRunner.

    Example:
        gateway = ModelOptionsGateway(base_gateway, temperature=0.0)

    Args:
        gateway: Existing model gateway that performs the underlying diagnostic request.
        options: Sampling options forwarded to the gateway on each request; e.g. ``{"temperature": 0.0}`` pins deterministic inventory comparisons."""

    def __init__(self, gateway, **options):
        """Bind a gateway and request options to merge into every call.

        Args:
            gateway: Base model gateway exposing ``model`` and async ``complete(request)``; the diagnostic wraps it with ``ModelOptionsGateway(base_gateway, temperature=0.0)``.
            **options: Provider-neutral sampling or request options.

        Returns:

            None; retains the base gateway and option mapping.

        Example:
            gateway = ModelOptionsGateway(base_gateway, temperature=0.0)
            ``gateway.options == {"temperature": 0.0}`` is true after construction."""
        self.gateway = gateway
        self.model = gateway.model
        self.options = dict(options)

    async def complete(self, request):
        """Forward a request after overlaying diagnostic options.

        Args:
            request: Provider-neutral ``ModelRequest`` containing the chapter-12 inventory prompt and tool schema; it is created by the probe before calling this adapter.

        Returns:

            ModelResponse returned by the wrapped gateway.

        Example:
            response = await gateway.complete(request)"""
        return await self.gateway.complete(replace(
            request,
            options={**dict(request.options), **self.options},
        ))


class ExtractionTraceCollector:
    """Capture bounded inventory and executed Tool-call records for target chapters.

    Example:
        collector = ExtractionTraceCollector(DEFAULT_TARGETS)

    Args:
        targets: Chapter numbers whose inventory and executed tool calls should be captured; e.g. ``(2, 10, 15, 19, 23)`` from ``DEFAULT_TARGETS``."""
    def __init__(self, targets):
        """Initialize target chapter IDs and an empty trace dictionary.

        Args:
            targets: Iterable of one-based target chapters; for example, ``(12, 13)``.

        Returns:

            None; records are available as a chapter-ID keyed dictionary.

        Example:
            collector = ExtractionTraceCollector(DEFAULT_TARGETS)"""
        self.targets = {f"ch.{number}" for number in targets}
        self.records: dict[str, dict[str, Any]] = {}

    def install(self, agent):
        """Register an after_agent hook that captures target chapter execution traces.

        Args:
            agent: MemoryAgent whose hook registry should collect extraction traces; the diagnostic factory installs the hook on each chapter-probe agent.

        Returns:

            None; installs a hook that updates records in place.

        Example:
            collector.install(agent)"""
        async def capture(ctx):
            """Capture one target chapter's inventory and executed tool call list.

            Args:
                ctx: ``after_agent`` HookCtx for a diagnostic invocation; it carries the chapter metadata and completed AgentResult before trace collection.

            Returns:

                None; stores a JSON-safe record under its chapter ID.

            Example:
                await capture(hook_context)"""
            chapter = str(ctx.state.get("current_chapter", ""))
            if chapter not in self.targets:
                return None
            result = ctx.get("result")
            tool_calls = []
            for call in dict(getattr(result, "output", {}) or {}).get("tool_calls", ()):
                current = dict(call)
                current["arguments"] = _arguments(current.get("arguments"))
                tool_calls.append(_json_copy(current))
            self.records[chapter] = {
                "inventory": _json_copy(ctx.state.get("pending") or {}),
                "agent_status": str(getattr(result, "status", "")),
                "iterations": int(getattr(result, "iterations", 0) or 0),
                "tool_calls": tool_calls,
            }
            return None

        agent.hooks.on("after_agent", capture)


def _gold_instruction(inventory: dict[str, Any]) -> str:
    """Render the diagnostic gold inventory instruction block.

    Args:
        inventory: JSON-ready inventory mapping for one chapter, with ``entities``,
            ``relations``, ``events``, and ``updates`` lists. For chapter 12 it is the
            mapping returned by ``build_gold_inventory(corpus, 12)``.

    Returns:
        Chinese instruction text followed by the inventory serialized as sorted,
        Unicode-preserving JSON.

    Example:
        For chapter 12, ``inventory`` is a mapping such as
        ``{"entities": [{"surface": "许云", "type": "人物", "world_id": "W0"},
        {"surface": "赵总", "type": "人物", "world_id": "W0"},
        {"surface": "林弦", "type": "人物", "world_id": "W0"}],
        "relations": [], "events": [{"name": "赵英珺与许云交锋",
        "participants": ["赵总", "许云", "林弦"], "world_id": "W0"}],
        "updates": []}``; ``_gold_instruction(inventory)`` appends that mapping as
        JSON after the gold-inventory instructions.
    """
    return (
        "【诊断实验：gold inventory】\n"
        "为隔离计划阶段与写入阶段，第一次调用 record_inventory 时必须原样使用下面的清单；"
        "不要自行增加、删除或改名。随后仍按正常流程 search-判-写，并仅写原文能够支持的属性。\n"
        + json.dumps(inventory, ensure_ascii=False, sort_keys=True)
    )


def make_memory_agent_factory(
    *, variant: str, corpus: GoldCorpus, collector: ExtractionTraceCollector,
    temperature: float,
):
    """Build a variant-configured MemoryAgent factory with trace collection.

    Args:
        variant: One of baseline, current_only, or gold_guided; e.g. ``variant="林越"``.
        corpus: Loaded gold chapter expectations used to build the ``gold_guided`` instruction; for example, ``GoldCorpus.load(gold_dir, corpus_id="tcjbf")``.
        collector: Extraction trace collector attached to each diagnostic MemoryAgent; the probe creates one ``ExtractionTraceCollector()`` per built agent.
        temperature: Model sampling temperature; e.g. ``temperature=0.75``.

    Returns:

        Factory accepting graph reader/writer and keyword-only tenant/world/window
        parameters, returning a configured MemoryAgent.

    Raises:
        ValueError: If variant is unsupported.

    Example:
        factory = make_memory_agent_factory(variant="baseline", corpus=corpus, collector=trace, temperature=0.0)"""
    if variant not in {"baseline", "current_only", "gold_guided"}:
        raise ValueError(f"unsupported diagnostic variant: {variant}")

    def factory(reader, writer, *, novel_id, primary_world_id, active_world_ids, initial_window):
        """Create a MemoryAgent for one orchestrated chapter run.

        Args:
            reader: Agent graph read port used for search-before-create and entity verification.
            writer: Agent graph write port used to persist accepted extraction changes.
            novel_id: Tenant identifier; e.g. ``novel_id="tcjbf"``.
            primary_world_id: Primary world ID; e.g. ``primary_world_id="W0"``.
            active_world_ids: Active world ID sequence; e.g. ``active_world_ids=("W0",)``.
            initial_window: Chapter context supplied to MemoryAgent; for the probe it includes the target chapter text and its prior-context profile.

        Returns:

            Configured MemoryAgent with variant limits and trace hook.

        Example:
            agent = factory(reader, writer, novel_id="n1", primary_world_id="W0", active_world_ids=("W0",), initial_window=[])"""
        raw_k, log_k = (0, 0) if variant == "current_only" else (5, 15)
        agent = MemoryAgent(
            reader,
            writer,
            novel_id=novel_id,
            primary_world_id=primary_world_id,
            active_world_ids=active_world_ids,
            initial_window=initial_window,
            raw_text_k=raw_k,
            entity_log_k=log_k,
            model=FLASH,
            cure=False,
        )
        agent.model_gateway = ModelOptionsGateway(agent.model_gateway, temperature=temperature)
        if variant == "gold_guided":
            async def inject_gold(ctx):
                """Append the chapter's gold inventory instruction before the run.

                Args:
                    ctx: ``before_agent`` HookCtx whose invocation metadata identifies the target chapter and ``gold_guided`` profile before the gold instruction is added.

                Returns:

                    None; appends a user message containing the gold inventory.

                Example:
                    await inject_gold(hook_context)"""
                chapter_id = str(ctx.invocation.metadata.get("chapter_id", ""))
                chapter = int(chapter_id.split(".")[-1])
                ctx.agent.cm.add_user(_gold_instruction(build_gold_inventory(corpus, chapter)))
                return None

            agent.hooks.on("before_agent", inject_gold)
        collector.install(agent)
        return agent

    return factory


def _evaluation_runner(memory):
    """Build the standard model/tool/completion/invariant/tenant evaluation runner.

    Args:
        memory: GraphMemory service exposing the read-only inspector port; the diagnostic composition uses ``MemorySystem(embedder=DeterministicSmokeEmbedder())``.

    Returns:

        EvaluationRunner with five evaluators registered.

    Example:
        runner = _evaluation_runner(memory)"""
    return EvaluationRunner(EvaluationRegistry([
        ModelOutputEvaluator(),
        ToolOutcomeEvaluator(),
        AgentCompletionEvaluator(),
        ChapterInvariantEvaluator(),
        TenantGraphHealthEvaluator(memory.inspector),
    ]))


def _uid_names(memory, novel_id):
    """Read the tenant's entity UID-to-name mapping for diagnostic projection.

    Args:
        memory: GraphMemory service whose inspector opens a novel-scoped session.
        novel_id: Disposable diagnostic tenant ID generated as
            ``diag-{corpus_id}-{variant}-{suffix}``, where ``suffix`` is the first
            12 hexadecimal characters of ``uuid.uuid4().hex``.

    Returns:
        Mapping from each nonempty entity UID to its nonempty display name in that
        tenant.

    Example:
        ``suffix = uuid.uuid4().hex[:12]`` and
        ``novel_id = f"diag-tcjbf-current_only-{suffix}"`` follow
        ``run_orchestrator_variant``'s tenant naming rule. If the scoped inspector
        returns the fixture row ``{"uid": "u_a", "name": "林弦"}``,
        ``_uid_names(memory, novel_id)`` returns ``{"u_a": "林弦"}``.
    """
    with memory.inspector.session(novel_id) as session:
        rows = session.run(
            "MATCH (e:Entity {novel_id: $novel_id}) RETURN e.uid AS uid, e.name AS name",
            novel_id=novel_id,
        ).data()
    return {str(row["uid"]): str(row["name"]) for row in rows if row.get("uid") and row.get("name")}


def actual_delta(changes, uid_names) -> dict[str, Any]:
    """Project graph changes into created entities, edges, and property updates.

    Args:
        changes: Iterable of ``EntityCreated``, ``EntityUpdated``, or ``EdgeCreated`` records.
        uid_names: Mapping from graph UIDs to display names for resolving edge endpoints.

    Returns:
        Mapping with ``entities_created``, ``entities_updated``, ``events_created``,
        ``relations_created``, ``property_versions``, ``properties_ended``, and
        ``summary_only_updates`` lists.

    Example:
        For the chapter-1 fixture names, pass ``changes=[EntityCreated(uid="u-linx",
        name="林弦", type="人物"), EdgeCreated(uid="e-1", source_uid="u-linx",
        target_uid="u-robbery", relation="PARTICIPATED_IN"), EntityUpdated(uid="u-linx",
        name="林弦", summary_changed=True)]`` and
        ``uid_names={"u-linx": "林弦", "u-robbery": "银行劫案"}``. The result contains
        ``entities_created=[{"name": "林弦", "type": "人物"}]``,
        ``relations_created=[{"subj": "林弦", "rel": "PARTICIPATED_IN",
        "obj": "银行劫案"}]``, ``entities_updated=["林弦"]``, and
        ``summary_only_updates=["林弦"]``; the event and property lists are empty.
    """
    entities, events, relations, updates = [], [], [], []
    # Recording only the updated entity's name hid the whole update path: a chapter
    # that rewrote a summary and one that versioned a property looked identical.
    # These two lists are the signal for whether state change is being recorded
    # structurally at all (doc/issue/0808-update-path.md).
    property_versions, properties_ended, summary_only = [], [], []
    for change in changes:
        name = type(change).__name__
        if name == "EntityCreated":
            target = events if str(change.type) == "事件" else entities
            target.append({"name": str(change.name), "type": str(change.type)})
            for prop in change.properties or ():
                property_versions.append({
                    "name": str(change.name),
                    "property_uid": str(prop.get("property_uid", "")),
                    "canonical_key": str(prop.get("canonical_key", "")),
                    "requested_key": str(prop.get("requested_key", "")),
                    "world_id": str(prop.get("world_id", "")),
                    "values": [str(value) for value in (prop.get("values") or ())],
                    "on_create": True,
                })
        elif name == "EntityUpdated":
            updates.append(str(change.name))
            for prop in change.added_properties or ():
                property_versions.append({
                    "name": str(change.name),
                    "property_uid": str(prop.get("property_uid", "")),
                    "canonical_key": str(prop.get("canonical_key", "")),
                    "requested_key": str(prop.get("requested_key", "")),
                    "world_id": str(prop.get("world_id", "")),
                    "values": [str(value) for value in (prop.get("values") or ())],
                    "on_create": False,
                })
            for prop in change.invalidated_properties or ():
                properties_ended.append({
                    "name": str(change.name),
                    "property_uid": str(prop.get("property_uid", "")),
                    "canonical_key": str(prop.get("canonical_key", "")),
                    "requested_key": str(prop.get("requested_key", "")),
                    "world_id": str(prop.get("world_id", "")),
                })
            if change.summary_changed and not (
                change.added_properties
                or change.invalidated_properties
                or change.added_aliases
            ):
                summary_only.append(str(change.name))
        elif name == "EdgeCreated":
            relations.append({
                "subj": uid_names.get(str(change.source_uid), str(change.source_uid)),
                "rel": str(change.relation),
                "obj": uid_names.get(str(change.target_uid), str(change.target_uid)),
            })
    return {
        "entities_created": entities,
        "entities_updated": updates,
        "events_created": events,
        "relations_created": relations,
        "property_versions": property_versions,
        "properties_ended": properties_ended,
        "summary_only_updates": summary_only,
    }


def plan_commit_gap(inventory, actual) -> dict[str, Any]:
    """Find inventory items with no corresponding committed graph effect.

    Args:
        inventory: Planned chapter extraction mapping with ``entities``, ``relations``, ``events``, and ``updates`` sequences; for example, ``{"entities": [{"name": "\u6797\u5f26", "type": "\u4eba\u7269"}], "relations": [], "events": [], "updates": []}``.
        actual: ``actual_delta`` result with the materialized graph entity/relation/event changes and UID-name resolution; compare its entity names with the same chapter inventory.

    Returns:

        Mapping with five sorted gap lists: ``planned_event_without_exact_create``
        and ``created_event_not_planned`` contain event names;
        ``planned_relation_without_exact_edge`` and
        ``created_relation_not_planned`` contain ``[subject, relation, object]``
        triples; ``planned_update_without_property_version`` contains
        ``"entity.requested_key"`` strings. A property update is matched by
        target entity, optional property UID/world, key or canonical key, and
        the planned new value when present.

    Example:
        Bind the extraction plan and committed graph delta explicitly::

            inventory = {
                "events": [{"name": "一次会面"}],
                "relations": [{"subj": "林弦", "rel": "KNOWS", "obj": "赵英珺"}],
                "updates": [{"target": "林弦", "requested_key": "职位", "new_value": "组长", "world_id": "W0"}],
            }
            actual = {
                "events_created": [{"name": "章末会面"}],
                "relations_created": [{"subj": "林弦", "rel": "RELATED_TO", "obj": "赵英珺"}],
                "property_versions": [{"name": "林弦", "requested_key": "职位", "canonical_key": "职位", "property_uid": "prop-linxian-role", "world_id": "W0", "values": ["设计师"]}],
            }
            gaps = plan_commit_gap(inventory, actual)
            assert gaps["planned_event_without_exact_create"] == ["一次会面"]
            assert gaps["created_event_not_planned"] == ["章末会面"]
            assert gaps["planned_relation_without_exact_edge"] == [["林弦", "KNOWS", "赵英珺"]]
            assert gaps["created_relation_not_planned"] == [["林弦", "RELATED_TO", "赵英珺"]]
            assert gaps["planned_update_without_property_version"] == ["林弦.职位"]
    """
    planned_events = {str(item.get("name", "")) for item in inventory.get("events", ())}
    created_events = {str(item.get("name", "")) for item in actual.get("events_created", ())}
    planned_relations = {
        (str(item.get("subj", "")), str(item.get("rel", "")), str(item.get("obj", "")))
        for item in inventory.get("relations", ())
    }
    created_relations = {
        (str(item.get("subj", "")), str(item.get("rel", "")), str(item.get("obj", "")))
        for item in actual.get("relations_created", ())
    }
    # Planned state changes are matched by stable slot UID + world + value.  The
    # inventory retains requested_key only as extraction evidence.
    written_by_entity: dict[str, list[dict[str, Any]]] = {}
    for item in actual.get("property_versions", ()):
        written_by_entity.setdefault(str(item.get("name", "")), []).append({
            "property_uid": str(item.get("property_uid", "")),
            "canonical_key": str(item.get("canonical_key", "")),
            "requested_key": str(item.get("requested_key", "")),
            "world_id": str(item.get("world_id", "")),
            "values": [str(value) for value in (item.get("values") or ())],
            "ended": False,
        })
    for item in actual.get("properties_ended", ()):
        written_by_entity.setdefault(str(item.get("name", "")), []).append({
            "property_uid": str(item.get("property_uid", "")),
            "canonical_key": str(item.get("canonical_key", "")),
            "requested_key": str(item.get("requested_key", "")),
            "world_id": str(item.get("world_id", "")),
            "values": [],
            "ended": True,
        })
    planned_updates_missed = []
    for item in inventory.get("updates", ()):
        target = str(item.get("target", ""))
        key = str(item.get("requested_key", ""))
        if not (target and key):
            continue
        planned_value = str(item.get("new_value", "") or "").strip()
        planned_uid = str(item.get("property_uid", ""))
        planned_world = str(item.get("world_id", ""))
        planned_canonical = str(item.get("canonical_key", ""))
        matched = False
        for written in written_by_entity.get(target, ()):
            if planned_world and written["world_id"] != planned_world:
                continue
            if planned_uid:
                if written["property_uid"] != planned_uid:
                    continue
            elif key not in {written["requested_key"], written["canonical_key"]} and (
                not planned_canonical or planned_canonical != written["canonical_key"]
            ):
                continue
            if not planned_value:
                matched = True
                break
            if written["ended"]:
                continue
            if any(
                planned_value == value or planned_value in value or value in planned_value
                for value in written["values"]
                if value
            ):
                matched = True
                break
        if not matched:
            planned_updates_missed.append(f"{target}.{key}")

    return {
        "planned_event_without_exact_create": sorted(planned_events - created_events),
        "created_event_not_planned": sorted(created_events - planned_events),
        "planned_relation_without_exact_edge": [list(item) for item in sorted(planned_relations - created_relations)],
        "created_relation_not_planned": [list(item) for item in sorted(created_relations - planned_relations)],
        "planned_update_without_property_version": sorted(planned_updates_missed),
    }


async def run_orchestrator_variant(
    manifest, *, variant: str, targets=DEFAULT_TARGETS, temperature=0.0,
    output_path: Path, retain_data=True, memory=None,
):
    """Run selected corpus chapters under one diagnostic context variant.

    Args:
        manifest: Validated corpus manifest loaded from the diagnostic fixture, for example ``CorpusManifest.load(DEFAULT_MANIFEST)``.
        variant: Agent context variant label; e.g. ``variant="林越"``.
        targets: One-based chapter numbers to run, such as ``(12, 13)`` for a two-chapter comparison.
        temperature: Sampling temperature passed to the extraction model; ``0.0`` is the deterministic baseline.
        output_path: Destination JSON report path; e.g. ``output_path=Path("novels/tcjbf")``.
        retain_data: ``True`` keeps the disposable graph tenant for inspection; ``False`` removes that tenant after the variant run.
        memory: Optional shared GraphMemory service; when omitted, this function creates and closes its own service.

    Returns:

        Corpus audit payload with diagnostic per-chapter traces, scores, and gap mappings.

    Example:
        payload = await run_orchestrator_variant(manifest, variant="baseline", output_path=Path("report.json"))"""
    suffix = uuid.uuid4().hex[:12]
    novel_id = f"diag-{manifest.corpus_id}-{variant}-{suffix}"
    root = Path(__file__).resolve().parents[1]
    workspace_root = (root / ".tmp" / f"{novel_id}-workspace").resolve()
    workspace_root.mkdir(parents=True, exist_ok=False)
    owns_memory = memory is None
    memory = memory or MemorySystem(embedder=DeterministicSmokeEmbedder())
    corpus = GoldCorpus.load(manifest.gold_dir, corpus_id=manifest.corpus_id, version=manifest.version)
    collector = ExtractionTraceCollector(targets)
    try:
        workspace = WorkspaceManager(workspace_root)
        workspace.init_workspace(f"{manifest.title} [{variant} diagnostic]")
        orchestrator = ChapterOrchestrator(
            workspace,
            memory,
            memory_agent_factory=make_memory_agent_factory(
                variant=variant,
                corpus=corpus,
                collector=collector,
                temperature=temperature,
            ),
            evaluation_runner=_evaluation_runner(memory),
        )
        payload = await CorpusAuditRunner(
            manifest=manifest,
            orchestrator=orchestrator,
            workspace=workspace,
            memory=memory,
            novel_id=novel_id,
        ).run(
            chapters=max(targets),
            progress_callback=lambda progress: write_audit_report(progress, output_path),
        )
        uid_names = _uid_names(memory, novel_id)
        traces = {}
        for chapter in targets:
            chapter_id = f"ch.{chapter}"
            trace = collector.records.get(chapter_id, {})
            changes = workspace.extracts.read(chapter) if chapter in workspace.extracts.list_extracts() else []
            actual = actual_delta(changes, uid_names)
            inventory = trace.get("inventory", {})
            traces[chapter_id] = {
                **trace,
                "actual": actual,
                "inventory_score": score_inventory(corpus.chapter(chapter), inventory),
                "plan_commit_gap": plan_commit_gap(inventory, actual),
            }
        payload["diagnostic"] = {
            "variant": variant,
            "temperature": temperature,
            "target_chapters": list(targets),
            "traces": traces,
            "data_retained": retain_data,
            "workspace": str(workspace_root),
        }
        write_audit_report(payload, output_path)
        return payload
    finally:
        if not retain_data:
            cleanup_novel(memory, novel_id)
        if owns_memory:
            memory.close()


def summarize_variants(variants: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Summarize completion, quality, usage, and plan/commit gaps by variant.

    Args:
        variants: Mapping from variant labels to full corpus audit payload mappings.
        Each payload may contain ``decision``, ``novel_id``, ``aggregate``, and
        ``diagnostic`` data with a workspace and per-chapter traces.

    Returns:
        Variant-keyed mappings containing decision, completed chapter count, quality,
        usage, target plan/commit gap counts, tenant ID, and Workspace path.

    Example:
        ``summarize_variants({"gold_guided": {"decision": "complete",
        "novel_id": "probe", "aggregate": {"completed_chapters": 1,
        "quality": {"entity": {"coverage": 1.0}}, "usage": {"prompt": 12}},
        "diagnostic": {"workspace": "tmp/probe", "traces": {"ch.12":
        {"plan_commit_gap": {"entity": ["许云", "赵总"]}}}}}})`` returns
        ``{"gold_guided": {"decision": "complete", "completed_chapters": 1,
        "quality": {"entity": {"coverage": 1.0}}, "usage": {"prompt": 12},
        "target_plan_commit_gaps": {"entity": 2}, "novel_id": "probe",
        "workspace": "tmp/probe"}}``.
    """
    result = {}
    for name, payload in variants.items():
        gaps = Counter()
        traces = payload.get("diagnostic", {}).get("traces", {})
        for trace in traces.values():
            gap = trace.get("plan_commit_gap", {})
            for key, values in gap.items():
                gaps[key] += len(values)
        result[name] = {
            "decision": payload.get("decision"),
            "completed_chapters": payload.get("aggregate", {}).get("completed_chapters", 0),
            "quality": payload.get("aggregate", {}).get("quality", {}),
            "usage": payload.get("aggregate", {}).get("usage", {}),
            "target_plan_commit_gaps": dict(gaps),
            "novel_id": payload.get("novel_id"),
            "workspace": payload.get("diagnostic", {}).get("workspace"),
        }
    return result
