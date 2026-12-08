"""Repeated-run variance band and the missing context-ablation cell.

EVAL-002 rationale, two questions in one experiment:

1. **Is anything measurable?**  Identical temperature-zero prompts produced materially
   different inventories, and a fresh baseline recovered chapters the earlier audit had
   missed with no code change.  Until the run-to-run spread of a *fixed* configuration
   is known, no single-run A/B can attribute a difference to a code change.  Every
   condition here is therefore repeated.

2. **Which half of the window is doing the work?**  The earlier `current_only` variant
   removed raw chapter text *and* entity logs together (`raw_text_k=0, entity_log_k=0`),
   so the two effects are confounded.  The inventory probe separately showed that prior
   raw text degrades first-turn discovery.  The natural hypothesis — entity logs carry
   the identity value, raw text carries the interference — predicts that
   `raw_text_k=0, entity_log_k=15` keeps baseline quality at lower cost.  That cell was
   never run.  It is a pure configuration change; if it holds, most of the benefit
   arrives without building staged retrieval at all.

Each repeat gets its own novel tenant and Workspace, so repeats never share state.
"""

from __future__ import annotations

import asyncio
import statistics
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from agent.llm import FLASH
from agent.memory_agent import MemoryAgent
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
from evaluation.extraction_diagnostic import ModelOptionsGateway
from evaluation.gold import GoldCorpus
from evaluation.participant_scoring import DIMENSIONS, score_workspace
from graphMemory.memory_system import MemorySystem
from orchestration import ChapterOrchestrator
from workspace import WorkspaceManager


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Condition:
    """One memory-window configuration compared across repeated runs.

    Example:
        ``condition = Condition("raw0_log15", raw_text_k=0, entity_log_k=15)``.

    Attributes:
        label: ``str``
        raw_text_k: ``int``
        entity_log_k: ``int``
        note: ``str``

    Args:
        label: ``str``
        raw_text_k: ``int``
        entity_log_k: ``int``
        note: ``str``"""

    label: str
    raw_text_k: int
    entity_log_k: int
    note: str = ""

    def to_dict(self):
        """Return the condition as a JSON-ready mapping.

        Returns:

            Mapping with ``label``, ``raw_text_k``, ``entity_log_k``, and ``note``;
            e.g. ``{"label": "raw0_log15", "raw_text_k": 0, "entity_log_k": 15, "note": ""}``.

        Example:
            ``payload = condition.to_dict()``."""
        return {
            "label": self.label,
            "raw_text_k": self.raw_text_k,
            "entity_log_k": self.entity_log_k,
            "note": self.note,
        }


DEFAULT_CONDITIONS = (
    Condition("raw5_log15", 5, 15, "window used before 2026-08-07"),
    Condition("raw0_log15", 0, 15, "current production default (EVAL-002)"),
)


def _memory_agent_factory(condition: Condition, temperature: float):
    """Create the MemoryAgent factory configured for one memory-window condition.

        Args:
            condition: Raw-text/entity-log limits applied to each agent; ``DEFAULT_CONDITIONS[0]`` selects the five-chapter raw-text and 15-entity-log profile.
            temperature: Sampling temperature applied through ``ModelOptionsGateway``; ``0.0`` is the deterministic baseline.

        Returns:
            Callable that accepts the orchestrator's novel-scoped graph read/write ports and chapter context, then returns a ``MemoryAgent`` with this condition's limits and temperature.

        Example:
            ``factory = _memory_agent_factory(DEFAULT_CONDITIONS[0], temperature=0.0)`` prepares the factory used by ``run_repeat`` for one repeat of the ``raw5_log15`` condition."""
    def factory(reader, writer, *, novel_id, primary_world_id, active_world_ids, initial_window):
        """Instantiate a MemoryAgent with the selected condition's context-window limits.

                Args:
                    reader: Graph read port already scoped by ``ChapterOrchestrator`` to this novel's world.
                    writer: Graph write port from the same chapter-scoped GraphMemory unit of work.
                    novel_id: Temporary repeat tenant, such as ``"var-tcjbf-raw5_log15-r1"``.
                    primary_world_id: Primary world ID, normally ``"W0"`` for this single-line novel.
                    active_world_ids: Active world IDs supplied by the orchestrator, normally ``("W0",)``.
                    initial_window: Chapter context already selected by the orchestrator; for example, chapter-12 text plus its configured raw-history/entity-log window.

                Returns:
                    ``MemoryAgent`` using this condition's raw-text and entity-log bounds and a gateway with the requested sampling temperature.

                Example:
                    The chapter orchestrator's factory call for tenant ``var-tcjbf-raw5_log15-r1`` supplies its scoped ``reader``/``writer``, ``primary_world_id="W0"``, ``active_world_ids=("W0",)``, and chapter-12 ``initial_window``; the returned agent uses limits ``raw_text_k=5`` and ``entity_log_k=15``."""
        agent = MemoryAgent(
            reader,
            writer,
            novel_id=novel_id,
            primary_world_id=primary_world_id,
            active_world_ids=active_world_ids,
            initial_window=initial_window,
            raw_text_k=condition.raw_text_k,
            entity_log_k=condition.entity_log_k,
            model=FLASH,
            cure=False,
        )
        agent.model_gateway = ModelOptionsGateway(agent.model_gateway, temperature=temperature)
        return agent

    return factory


def _evaluation_runner(memory):
    """Build the standard evaluation runner wired to this memory inspector.

    Args:
        memory: Graph memory exposing an ``inspector`` port.

    Returns:

        ``EvaluationRunner`` with model, tool, completion, invariant, and graph-health
        evaluators registered.

    Example:
        ``runner = _evaluation_runner(memory)``."""
    return EvaluationRunner(EvaluationRegistry([
        ModelOutputEvaluator(),
        ToolOutcomeEvaluator(),
        AgentCompletionEvaluator(),
        ChapterInvariantEvaluator(),
        TenantGraphHealthEvaluator(memory.inspector),
    ]))


async def run_repeat(manifest, condition: Condition, repeat: int, *, chapters: int,
                     temperature: float, memory, output_dir: Path, corpus: GoldCorpus,
                     retain_data=True, semaphore=None, aligner=None,
                     entity_aligner=None) -> dict[str, Any]:
    """Run and score one isolated corpus repeat for a memory-window condition.

        Args:
            manifest: Validated corpus metadata and chapter paths; for example, ``CorpusManifest.load(DEFAULT_MANIFEST)``.
            condition: Memory-window configuration applied to this repeat; ``DEFAULT_CONDITIONS[1]`` selects ``raw0_log15``.
            repeat: One-based repeat index; for example, ``1``.
            chapters: Number of initial chapters to execute; for example, ``2`` for a short variance probe.
            temperature: Sampling temperature passed to each chapter agent; ``0.0`` is the baseline.
            memory: Shared GraphMemory service; each repeat gets its own generated novel tenant. The matrix runner passes ``MemorySystem(embedder=DeterministicSmokeEmbedder())``.
            output_dir: Directory for this repeat's JSON report; for example, ``Path("evaluation/reports/variance/tcjbf")``.
            corpus: Loaded ``GoldCorpus`` used to rescore the retained Workspace extracts.
            retain_data: Whether to keep the temporary graph tenant; ``False`` removes that tenant after the audit. The generated Workspace report directory is retained either way.
            semaphore: Optional shared ``asyncio.Semaphore`` limiting sibling repeats; for serial execution, pass ``asyncio.Semaphore(1)``.
            aligner: Optional event semantic aligner passed to both the corpus audit and participant-aware rescoring; ``None`` uses exact matching.
            entity_aligner: Optional entity semantic aligner used by cumulative rescoring; ``None`` disables semantic entity alignment.

        Returns:
            Repeat report mapping. Successful reports include ``status``, ``condition``, ``repeat``, ``workspace``, ``wall_seconds``, ``aggregate``, ``participant_scoring``, ``entity_cumulative``, ``relation_cumulative``, and ``event_alignment``. A failed audit is reported with ``status="failed"`` and an error string, then receives the same repeat/workspace metadata.

        Example:
            ``result = await run_repeat(manifest, DEFAULT_CONDITIONS[1], 1, chapters=2, temperature=0.0, memory=memory, output_dir=Path("evaluation/reports/variance/tcjbf"), corpus=gold, retain_data=False)`` runs two chapters under ``raw0_log15`` and returns the audit plus aligned rescoring for that repeat."""
    suffix = uuid.uuid4().hex[:12]
    novel_id = f"var-{manifest.corpus_id}-{condition.label}-r{repeat}-{suffix}"
    workspace_root = (ROOT / ".tmp" / f"{novel_id}-workspace").resolve()
    output_path = output_dir / f"{manifest.corpus_id}-{condition.label}-r{repeat}.json"
    guard = semaphore or asyncio.Semaphore(1_000)
    async with guard:
        workspace_root.mkdir(parents=True, exist_ok=False)
        started = time.perf_counter()
        workspace = WorkspaceManager(workspace_root)
        workspace.init_workspace(f"{manifest.title} [{condition.label} r{repeat}]")
        orchestrator = ChapterOrchestrator(
            workspace,
            memory,
            memory_agent_factory=_memory_agent_factory(condition, temperature),
            evaluation_runner=_evaluation_runner(memory),
        )
        try:
            payload = await CorpusAuditRunner(
                manifest=manifest,
                orchestrator=orchestrator,
                workspace=workspace,
                memory=memory,
                novel_id=novel_id,
                # Same trap as `score_workspace`: without the aligner the production
                # comparator's `event_semantic` silently equals exact-name matching.
                aligner=aligner,
            ).run(
                chapters=chapters,
                progress_callback=lambda progress: write_audit_report(progress, output_path),
            )
        except Exception as exc:  # a failed repeat must not lose the other repeats
            payload = {
                "status": "failed",
                "novel_id": novel_id,
                "error": f"{type(exc).__name__}: {str(exc)[:2000]}",
            }
        finally:
            if not retain_data:
                cleanup_novel(memory, novel_id)

        payload["condition"] = condition.to_dict()
        payload["repeat"] = repeat
        payload["workspace"] = str(workspace_root)
        payload["wall_seconds"] = round(time.perf_counter() - started, 3)
        # Alias-aware, participant-separated re-score of the very same extracts.
        # The aligner must be passed through: without it `event_semantic` silently
        # degrades to exact-name matching, which reads ~0.04 instead of ~0.75 and
        # looks like catastrophic event loss rather than a missing argument.
        scored = await asyncio.to_thread(
            score_workspace, corpus, workspace_root,
            label=f"{condition.label}-r{repeat}", aligner=aligner,
            entity_aligner=entity_aligner,
        )
        payload["participant_scoring"] = scored["aggregate"]
        # Per-chapter entity matching charges a late-but-correct creation twice, and
        # exact naming misses renames the way it did for events. The cumulative,
        # semantically aligned figure is the one to read.
        payload["entity_cumulative"] = scored["entity_cumulative"]
        payload["relation_cumulative"] = scored["relation_cumulative"]
        payload["event_alignment"] = {
            "enabled": aligner is not None,
            "failed_calls": len(getattr(aligner, "failures", ())) if aligner else 0,
        }
        write_audit_report(payload, output_path)
        return payload


def _spread(values: Sequence[float]) -> dict[str, Any]:
    """Summarize numeric observations with mean, range, and sample deviation.

    Args:
        values: Sequence of numeric values; e.g. ``[0.7, 0.8, 0.9]``.

    Returns:

        ``{"n": 0}`` for empty input, otherwise rounded ``n``, ``mean``, ``min``,
        ``max``, ``spread``, ``stdev``, and ``values`` fields.

    Example:
        ``stats = _spread([0.7, 0.8, 0.9])``."""
    values = [float(value) for value in values]
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
        "spread": round(max(values) - min(values), 6),
        "stdev": round(statistics.stdev(values), 6) if len(values) > 1 else 0.0,
        "values": [round(value, 6) for value in values],
    }


def summarize_condition(payloads: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate successful and failed repeat reports for one memory-window condition.

        Args:
            payloads: Sequence of per-repeat mappings returned by ``run_repeat``; each completed mapping carries production metrics, participant-aware scores, update-shape counts, usage, and elapsed time.

        Returns:
            Summary with repeat completion/failure counts, spread statistics for chapter completion, production and participant scores, cumulative entity/relation scores, update behavior, usage, and wall time, plus the novel IDs and Workspace paths.

        Example:
            After two ``run_repeat`` calls for ``raw0_log15``, ``summary = summarize_condition([first_result, second_result])`` aggregates their entity/event/relation coverage and completion spread without discarding either failed-repeat entry."""
    ok = [item for item in payloads if item.get("status") == "completed"]
    summary: dict[str, Any] = {
        "repeats": len(payloads),
        "completed_repeats": len(ok),
        "failed": [
            {"repeat": item.get("repeat"), "error": item.get("error"), "status": item.get("status")}
            for item in payloads if item.get("status") != "completed"
        ],
    }
    summary["completed_chapters"] = _spread(
        [item.get("aggregate", {}).get("completed_chapters", 0) for item in ok]
    )
    production = {}
    for dimension in ("entity", "event", "relation"):
        production[dimension] = {
            metric: _spread([
                item.get("aggregate", {}).get("quality", {}).get(dimension, {}).get(metric, 0)
                for item in ok
            ])
            for metric in ("coverage", "precision")
        }
    summary["production_comparator"] = production
    participant = {}
    for dimension in DIMENSIONS:
        participant[dimension] = {
            metric: _spread([
                item.get("participant_scoring", {}).get(dimension, {}).get(metric, 0)
                for item in ok
            ])
            for metric in ("coverage", "precision")
        }
    summary["participant_aware"] = participant
    # The headline entity number. Per-chapter matching understates it by ~27 points:
    # late-but-correct creation costs ~8, naming/type variants the rest.
    summary["entity_cumulative"] = {
        view: {
            metric: _spread([
                item.get("entity_cumulative", {}).get(view, {}).get(metric, 0)
                for item in ok
            ])
            for metric in ("coverage", "precision")
        }
        for view in ("exact", "any_type", "semantic")
    }
    summary["relation_cumulative"] = {
        view: {
            metric: _spread([
                item.get("relation_cumulative", {}).get(view, {}).get(metric, 0)
                for item in ok
            ])
            for metric in ("coverage", "precision")
        }
        for view in ("alias_only", "semantic", "semantic_any_direction")
    }
    # UPDATE-001's actual signal.  Coverage cannot carry it: the corpus holds 7 true
    # state transitions, so one row moves ~14 points inside an 8-16 point noise band.
    # These are behaviour counts, which do separate across repeats.
    summary["update_shape"] = {
        key: _spread([
            item.get("aggregate", {}).get("update_shape", {}).get(key, 0) for item in ok
        ])
        for key in (
            "properties_on_create", "property_versions", "properties_ended",
            "aliases_added", "summary_only",
        )
    }
    summary["residual_update_gaps"] = _spread(
        [item.get("aggregate", {}).get("residual_update_gaps", 0) for item in ok]
    )
    summary["usage"] = {
        key: _spread([item.get("aggregate", {}).get("usage", {}).get(key, 0) for item in ok])
        for key in ("prompt", "completion", "calls")
    }
    summary["wall_seconds"] = _spread([item.get("wall_seconds", 0) for item in ok])
    summary["novel_ids"] = [item.get("novel_id") for item in payloads]
    summary["workspaces"] = [item.get("workspace") for item in payloads]
    return summary


async def run_matrix(manifest, *, conditions=DEFAULT_CONDITIONS, repeats=3, chapters=23,
                     temperature=0.0, concurrency=3, output_dir=None, retain_data=True,
                     progress_path=None, aligner=None, entity_aligner=None,
                     run_tag="") -> dict[str, Any]:
    """Run every memory-window condition for the requested repeats and aggregate the reports.

        Args:
            manifest: Validated corpus manifest with text/gold directories; for example, ``CorpusManifest.load(DEFAULT_MANIFEST)``.
            conditions: Window configurations to compare; by default, ``DEFAULT_CONDITIONS`` contains ``raw5_log15`` and ``raw0_log15``.
            repeats: Number of repeats per condition; default ``3``.
            chapters: Number of leading corpus chapters per repeat; default ``23``.
            temperature: Model sampling temperature; default ``0.0``.
            concurrency: Maximum simultaneous repeats; clamped to at least ``1``. The default is ``3``.
            output_dir: Optional root for repeat reports; default is ``evaluation/reports/variance``.
            retain_data: ``True`` retains temporary graph tenants and workspaces for inspection; ``False`` cleans graph tenants after each repeat.
            progress_path: Optional JSON path rewritten with the running and completed matrix report.
            aligner: Optional event semantic aligner forwarded to every repeat's audit and rescore.
            entity_aligner: Optional entity semantic aligner used for cumulative rescoring.
            run_tag: Optional subdirectory under ``output_dir`` that isolates one matrix invocation; for example, ``"tcjbf-two-chapter-check"``.

        Returns:
            Completed report mapping with schema/task/status, corpus and run configuration, per-condition summaries under ``by_condition``, and ``elapsed_seconds``. Individual repeat failures are retained in their condition summary; successful siblings are still aggregated.

        Raises:
            Exception: Setup failures before repeat tasks are gathered, such as invalid corpus metadata or output-directory creation. Exceptions from individual repeat tasks are captured and represented as crashed repeat reports.

        Example:
            ``report = await run_matrix(CorpusManifest.load(DEFAULT_MANIFEST), conditions=DEFAULT_CONDITIONS, repeats=2, chapters=3, concurrency=1, run_tag="tcjbf-two-chapter-check")`` runs each condition twice, serially, and writes separate repeat reports under that run-tag directory.

            Concurrency defaults to three; historical stalls under a different tenant-label setup were investigated in ADR-0011. The current implementation always closes the shared ``MemorySystem`` after gathering the repeat tasks."""

    # Per-repeat reports live under a run-scoped directory. Sharing one directory let a
    # later throwaway smoke overwrite a retained run's per-chapter detail.
    base = Path(output_dir or (ROOT / "evaluation" / "reports" / "variance")).resolve()
    output_dir = (base / run_tag).resolve() if run_tag else base
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus = GoldCorpus.load(
        manifest.gold_dir, corpus_id=manifest.corpus_id, version=manifest.version,
    )
    memory = MemorySystem(embedder=DeterministicSmokeEmbedder())
    semaphore = asyncio.Semaphore(max(1, int(concurrency)))
    started = time.perf_counter()
    report: dict[str, Any] = {
        "schema_version": 1,
        "task": "EVAL-002",
        "status": "running",
        "corpus": manifest.to_dict(),
        "chapters": chapters,
        "repeats": repeats,
        "temperature": temperature,
        "concurrency": concurrency,
        "conditions": [condition.to_dict() for condition in conditions],
        "data_retention": "retained" if retain_data else "cleanup",
        "report_dir": str(output_dir),
    }
    if progress_path:
        write_audit_report(report, progress_path)
    try:
        jobs, index = [], []
        # Repeat-major ordering: with bounded concurrency every wave mixes conditions,
        # so provider-side time-of-day variation cannot be mistaken for a condition effect.
        for repeat in range(1, repeats + 1):
            for condition in conditions:
                index.append(condition.label)
                jobs.append(run_repeat(
                    manifest, condition, repeat,
                    chapters=chapters, temperature=temperature, memory=memory,
                    output_dir=output_dir, corpus=corpus, retain_data=retain_data,
                    semaphore=semaphore, aligner=aligner,
                    entity_aligner=entity_aligner,
                ))
        results = await asyncio.gather(*jobs, return_exceptions=True)
    finally:
        memory.close()

    grouped: dict[str, list[dict[str, Any]]] = {}
    for label, result in zip(index, results):
        if isinstance(result, BaseException):
            result = {"status": "crashed", "error": f"{type(result).__name__}: {str(result)[:2000]}"}
        grouped.setdefault(label, []).append(result)

    report["by_condition"] = {
        label: summarize_condition(payloads) for label, payloads in grouped.items()
    }
    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    report["status"] = "completed"
    if progress_path:
        write_audit_report(report, progress_path)
    return report
