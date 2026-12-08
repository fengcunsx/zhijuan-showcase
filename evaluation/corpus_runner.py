"""Canonical ChapterOrchestrator runner for versioned chapter/gold corpora."""

from __future__ import annotations

import json
import time
from pathlib import Path

from evaluation.gold import ChapterGoldComparator, GoldCorpus
from evaluation.memory_evidence import evidence_artifacts
from orchestration import ChapterDerivation, ChapterRequest


class CorpusAuditRunner:
    """
    Execute the first chapters of a pinned corpus through ChapterOrchestrator and score completed extraction deltas.

    The runner owns neither the orchestrator nor its Workspace/GraphMemory lifecycle. It sequentially reads the manifest text and gold record, submits exact approved text with a reviewed summary, and stops after the first non-completed report. A progress callback receives a snapshot after each attempted chapter.

    Args:
        manifest: Validated CorpusManifest defining chapter text/gold paths and world scope.
        orchestrator: Async chapter-commit service with ``execute(ChapterRequest, verbose=False)``.
        workspace: Per-novel Workspace whose extract store supplies committed typed changes for scoring.
        memory: GraphMemory service with a novel-scoped inspector port used to hydrate UID/name bindings.
        novel_id: Disposable evaluation tenant for chapter orchestration and inspection.
        aligner: Optional event-name aligner passed to ChapterGoldComparator; without it, event semantic scores use exact names only.

    Returns:
        CorpusAuditRunner with loaded GoldCorpus and alias-aware ChapterGoldComparator ready for ``run``.

    Example:
        For the repository's ``tcjbf30`` fixture, after CLI setup has created the workspace and memory service, ``CorpusAuditRunner(manifest=manifest, orchestrator=orchestrator, workspace=workspace, memory=memory, novel_id="eval-tcjbf30-run1")`` is scoped to that isolated audit tenant.
    """

    def __init__(self, *, manifest, orchestrator, workspace, memory, novel_id, aligner=None):
        """
        Bind the validated corpus, chapter service, Workspace, graph inspector, and alias-aware comparator.

        Args:
            manifest: Validated CorpusManifest; its gold directory and ID/version select the records to score.
            orchestrator: ChapterOrchestrator used to commit each exact fixture text.
            workspace: The same novel Workspace owned by the orchestrator; ``extracts.read(chapter)`` supplies graph change records after a successful commit.
            memory: GraphMemory system exposing ``inspector.session(novel_id)`` for graph UID/name refresh.
            novel_id: Evaluation-only novel tenant passed into chapter requests and scoped inspection.
            aligner: Optional semantic event aligner implementing ``align(chapter, gold_events, agent_events)``.

        Returns:
            None; loads GoldCorpus and stores a comparator seeded with all declared aliases.

        Example:
            With the loaded ``tcjbf30`` manifest and its isolated workspace/orchestrator/memory from ``evaluation.cli.audit``, constructing the runner loads gold before the first chapter is submitted.
        """
        self.manifest = manifest
        self.orchestrator = orchestrator
        self.workspace = workspace
        self.memory = memory
        self.novel_id = novel_id
        self.gold = GoldCorpus.load(
            manifest.gold_dir,
            corpus_id=manifest.corpus_id,
            version=manifest.version,
        )
        # Bind gold's alias declarations so a correctly-resolved but differently-named
        # entity is not scored as a miss. Without an aligner the event dimension is
        # exact-name only, which understates event coverage roughly 23x (EVAL-002).
        self.comparator = ChapterGoldComparator.for_corpus(self.gold, aligner=aligner)

    async def run(self, *, chapters: int, progress_callback=None) -> dict:
        """
        Run chapters 1 through the requested limit sequentially and stop at the first unsuccessful chapter report.

        Args:
            chapters: Positive count no greater than ``manifest.chapter_count``; chapter numbering begins at 1.
            progress_callback: Optional synchronous callable invoked after each attempted chapter with the current JSON-compatible report snapshot.

        Returns:
            Last progress/final payload with schema version, status, corpus metadata, evaluation tenant, requested count, elapsed time, aggregate decision/metrics, and ordered chapter reports. A non-completed report sets status to failed and prevents later chapters from running.

        Raises:
            ValueError: ``chapters`` is outside 1..manifest.chapter_count.
            Exception: File reading, orchestration, extraction loading, callback, or scoring errors propagate; they are not converted into chapter reports.

        Example:
            On ``tcjbf30``, ``payload = await runner.run(chapters=2)`` submits fixture texts 1 and 2 as approved W0 requests, scores each completed chapter against its corresponding ``ch1.yaml``/``ch2.yaml``, and returns status completed only if both reports complete.
        """
        if not 1 <= chapters <= self.manifest.chapter_count:
            raise ValueError("chapters must be within the manifest chapter range")
        started = time.perf_counter()
        chapter_reports = []
        for chapter in range(1, chapters + 1):
            text = self.manifest.text_path(chapter).read_text(encoding="utf-8")
            title = _title(text, chapter)
            before = time.perf_counter()
            report = await self.orchestrator.execute(
                ChapterRequest(
                    novel_id=self.novel_id,
                    chapter=chapter,
                    volume=self.manifest.volume,
                    text=text,
                    title=title,
                    primary_world_id=self.manifest.primary_world_id,
                    active_world_ids=self.manifest.active_world_ids,
                    approved=True,
                    derivation=ChapterDerivation(summary=text.strip()[:800]),
                ),
                verbose=False,
            )
            elapsed = round(time.perf_counter() - before, 3)
            quality = None
            changes = []
            if report.status == "completed":
                self._refresh_uid_ledger()
                changes = self.workspace.extracts.read(chapter)
                quality = self.comparator.compare(self.gold.chapter(chapter), changes)
            chapter_reports.append({
                "chapter": chapter,
                "status": report.status,
                "phase": report.phase,
                "elapsed_seconds": elapsed,
                "usage": dict(report.usage),
                "graph_changes": dict(report.graph_changes),
                "update_shape": dict(report.update_shape),
                # Kept per chapter so a failed corpus run is diagnosable from its own
                # report. Every loop found so far cost a fresh paid run to observe,
                # because the call sequence existed only in memory.
                "tool_calls": [dict(call) for call in report.tool_calls],
                "model_turns": [dict(turn) for turn in report.model_turns],
                "verification": dict(report.verification),
                "extraction_diagnostics": dict(report.extraction_diagnostics),
                "operation_audit": list(report.operation_audit),
                "memory_evidence": evidence_artifacts(changes, report.operation_audit,
                    report.extraction_diagnostics.get("remaining_coverage_gaps", {}), source_path=str(self.manifest.text_path(chapter))),
                "evaluation": dict(report.evaluation),
                "quality": quality,
                "error": report.error,
            })
            status = (
                "failed" if report.status != "completed"
                else "completed" if chapter == chapters
                else "running"
            )
            payload = self._payload(
                chapter_reports,
                requested=chapters,
                started=started,
                status=status,
            )
            if progress_callback is not None:
                progress_callback(payload)
            if report.status != "completed":
                break

        return payload

    def _payload(self, chapter_reports, *, requested, started, status):
        """
        Build the externally reported snapshot from chapter results accumulated so far.

        Args:
            chapter_reports: Ordered rows already produced by ``run``; each row records the chapter result, bounded diagnostics, verification/evaluation data, and optional quality metrics.
            requested: Total chapter count requested by the caller, even if the run stopped early.
            started: ``time.perf_counter`` value captured before the first chapter, used only for elapsed duration.
            status: Current run state: running before the requested last chapter, completed after all requested chapters complete, or failed after the first non-completed report.

        Returns:
            JSON-compatible mapping with schema_version, status, corpus metadata, novel ID, requested count, elapsed seconds, aggregate decision/data, and chapter rows.

        Example:
            After chapter 1 of a two-chapter ``tcjbf30`` run, ``_payload(rows, requested=2, started=started, status="running")`` reports one completed row while preserving ``requested_chapters == 2``.
        """
        aggregate = aggregate_audit(chapter_reports, requested=requested)
        return {
            "schema_version": 1,
            "status": status,
            "corpus": self.manifest.to_dict(),
            "novel_id": self.novel_id,
            "requested_chapters": requested,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "decision": aggregate["decision"],
            "aggregate": aggregate,
            "chapters": chapter_reports,
        }

    def _refresh_uid_ledger(self):
        """
        Refresh the comparator's UID/name cache from entities belonging to this evaluation tenant.

        Args:
            None; the configured ``novel_id`` determines the tenant filter.

        Returns:
            None. Nonblank UID/name rows are merged into ``comparator.uid_to_name`` for relation endpoint resolution during scoring.

        Example:
            Before chapter-12 relation comparison, the runner opens a read-only inspector session for its ``eval-tcjbf30`` tenant and records each returned entity UID/name pair.
        """
        with self.memory.inspector.session(self.novel_id) as session:
            rows = session.run(
                "MATCH (e:Entity {novel_id: $novel_id}) RETURN e.uid AS uid, e.name AS name",
                novel_id=self.novel_id,
            ).data()
        self.comparator.uid_to_name.update({
            str(row["uid"]): str(row["name"])
            for row in rows
            if row.get("uid") and row.get("name")
        })


def aggregate_audit(chapters, *, requested: int):
    """
    Aggregate per-chapter coverage, usage, update shape, residual update gaps, and required evaluation failures.

    Args:
        chapters: Ordered report rows from ``CorpusAuditRunner.run``. A row may contain quality dimension counts, token usage, update_shape counts, verification coverage gaps, evaluation phase reports, and a completed/failed status.
        requested: Number of chapters requested, used to decide whether the run completed its requested work.

    Returns:
        Mapping with pass/fail decision, completed/requested counts, required evaluation failures, six dimension totals and micro coverage/precision, usage totals, update-shape totals, and residual update-gap count. Decision passes only when all requested chapters completed and no evaluation phase has decision fail; quality precision/coverage and residual gaps do not directly fail this decision.

    Example:
        When both requested ``tcjbf30`` chapters complete and neither has a failing evaluation report, ``aggregate_audit(chapter_rows, requested=2)["decision"]`` is ``"pass"`` even if a quality dimension has missing gold items.
    """
    completed = sum(item["status"] == "completed" for item in chapters)
    dimensions = {}
    for dimension in (
        "entity", "event", "event_semantic", "event_participant",
        "relation", "relation_any_direction",
    ):
        gold = actual = matched = 0
        for chapter in chapters:
            quality = chapter.get("quality") or {}
            metric = quality.get(dimension) or {}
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
    usage = {
        key: sum(int(chapter.get("usage", {}).get(key, 0) or 0) for chapter in chapters)
        for key in ("prompt", "completion", "calls", "cache_hit", "cache_miss")
    }
    # The update path's signal: was state change written as versioned properties or
    # as prose?  Coverage scores cannot show this — the corpus holds only 7 true
    # transitions, far under the 8-16 point run-to-run band (ADR-0012).
    update_shape = {
        key: sum(
            int(chapter.get("update_shape", {}).get(key, 0) or 0) for chapter in chapters
        )
        for key in (
            "properties_on_create", "property_versions", "properties_ended",
            "aliases_added", "summary_only",
        )
    }
    residual_update_gaps = sum(
        len((chapter.get("verification", {}).get("coverage_gaps", {}) or {}).get("updates") or ())
        for chapter in chapters
    )
    evaluation_failures = []
    for chapter in chapters:
        for phase, report in chapter.get("evaluation", {}).items():
            reports = report if isinstance(report, list) else [report]
            for item in reports:
                if isinstance(item, dict) and item.get("decision") == "fail":
                    evaluation_failures.append({
                        "chapter": chapter["chapter"],
                        "phase": phase,
                    })
    decision = "pass" if completed == requested and not evaluation_failures else "fail"
    return {
        "decision": decision,
        "completed_chapters": completed,
        "requested_chapters": requested,
        "evaluation_failures": evaluation_failures,
        "quality": dimensions,
        "usage": usage,
        "update_shape": update_shape,
        "residual_update_gaps": residual_update_gaps,
        "memory_evidence": {
            key: sum(int(chapter.get("extraction_diagnostics", {}).get(key, 0)) for chapter in chapters)
            for key in ("inferred_count", "review_inferred_count", "unverified_count", "unverified_name_count", "incomplete_citation_count")
        },
        "orphan_new_entities": [row for chapter in chapters
                                for row in chapter.get("extraction_diagnostics", {}).get("orphan_new_entities", ())],
        "remaining_coverage_gaps": [{"chapter": chapter["chapter"], "gaps": chapter.get("extraction_diagnostics", {}).get("remaining_coverage_gaps", {})}
                                    for chapter in chapters if chapter.get("extraction_diagnostics", {}).get("remaining_coverage_gaps")],
    }


def write_audit_report(payload, output_path):
    """Write a JSON-compatible mapping as sorted UTF-8 JSON via a sibling temp file.

    Args:
        payload: JSON-serializable mapping to serialize; this helper does not validate
            that the mapping is a complete ``CorpusAuditRunner`` report.
        output_path: Destination path. Parent directories are created when absent.

    Returns:
        Resolved destination ``Path`` after the temporary file replaces it.

    Raises:
        OSError: Parent creation, temporary write, or replacement fails.
        TypeError: A payload value cannot be encoded as JSON.
        ValueError: JSON encoding detects a circular reference. Serialization errors
            propagate before the temporary file is written; a failed write or replace
            may leave the temporary sibling because there is no cleanup handler.

    Example:
        ``write_audit_report({"status": "completed", "corpus_id": "tcjbf30"}, Path("evaluation/reports/snapshot.json"))`` writes this minimal serialization-only snapshot; it is not a full audit report.
    """
    path = Path(output_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def cleanup_novel(memory, novel_id: str) -> int:
    """
    Delete graph records only for an explicitly named disposable evaluation tenant.

    Args:
        memory: GraphMemory system exposing the administrative ``delete_novel`` operation.
        novel_id: Exact isolated evaluation tenant to remove; it is also passed as the confirmation value.

    Returns:
        Number of graph nodes reported deleted by ``memory.admin.delete_novel``.

    Example:
        After a temporary ``eval-tcjbf30-run1`` corpus audit finishes, ``cleanup_novel(memory, "eval-tcjbf30-run1")`` deletes only that tenant and confirms the same ID to the administrative API.
    """

    return memory.admin.delete_novel(novel_id, confirm_novel_id=novel_id)


def _title(text: str, chapter: int) -> str:
    """Choose the first nonblank chapter line as a bounded title, or synthesize a chapter-number title when text has no nonblank line.

    Args:
        text: Chapter text as read from the manifest's UTF-8 ``<chapter>.txt`` file.
        chapter: One-based chapter number used only for the fallback label.

    Returns:
        First nonblank stripped line, truncated to 200 characters; for blank input, ``第<chapter>章``.

    Example:
        ``_title("Opening line.\\nThe next line.", 4)`` returns ``"Opening line."``; ``_title("\\n", 4)`` returns ``"\\u7b2c4\\u7ae0"``.
"""
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return first[:200] or f"第{chapter}章"
