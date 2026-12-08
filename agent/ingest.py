"""Ingest driver + observability for the MemoryAgent A/B.

- ingest(): the batch for-loop (no chapter-end pacing gate — that's the Main
  Agent's creative-batch concern; ingest just processes sequentially), with
  per-chapter try/except (one bad chapter doesn't kill the run) and per-chapter
  metrics (counts / gate retries / tokens / time / window).
- detect_collisions(): the split metric — surfaces (name/alias) mapping to ≥2
  distinct entities. Deterministic Cypher, zero LLM. Shared with the Step 4.5
  cure (detect once, cure adds judge+execute on top). Honest boundary: hidden
  splits that never share a surface aren't caught (→ gold/LLM review).
- snapshot_graph(): final entities + edges, shaped like the gold YAML so the ⑥
  comparator is a plain diff.

The run result is dumped to JSON for review / window-policy comparison.
"""
import os
import sys
import json
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.memory_agent import MemoryAgent
from agent.memory_agent import (
    DEFAULT_ENTITY_LOG_K,
    DEFAULT_PINNED_TOKEN_CAP,
    DEFAULT_RAW_TEXT_K,
)
from agent.llm import FLASH


# ---- observability (read-only, no LLM) -----------------------------------

def detect_collisions(inspector, novel_id):
    """Find entity names or aliases that resolve to multiple identities in one novel.

    This deterministic read uses the public tenant inspector and does not call
    an LLM. It reports shared surfaces only; two distinct entities with no
    common name or alias are outside this metric.

    Args:
        inspector: Public GraphMemory inspector whose ``session(novel_id)``
            reads the same tenant as the MemoryAgent run, such as
            ``memory.inspector`` for ``tcjbf``.
        novel_id: Novel tenant to scan, for example ``"tcjbf"``.

    Returns:
        List of collision mappings, each with ``surface``, ``names``, and
        ``uids``. A shared alias may produce
        ``[{"surface": "林玄", "names": ["林玄", "林弦"], "uids": ["entity-1", "entity-2"]}]``.

    Example:
        ``collisions = detect_collisions(memory.inspector, "tcjbf")`` checks
        whether chapter-12 extraction introduced duplicate identities for a
        shared character surface."""
    q = """
    MATCH (e:Entity {novel_id: $novel_id})
    OPTIONAL MATCH (e)-[:HAS_ALIAS]->(a:Alias)
    WITH e, [e.name] + collect(a.name) AS surfaces
    UNWIND surfaces AS surface
    WITH surface, collect(DISTINCT e.uid) AS uids, collect(DISTINCT e.name) AS names
    WHERE surface IS NOT NULL AND size(uids) >= 2
    RETURN surface, names, uids
    """
    with inspector.session(novel_id) as session:
        return [
            {"surface": row["surface"], "names": row["names"], "uids": row["uids"]}
            for row in session.run(q).data()
        ]


def snapshot_graph(reader, inspector, *, novel_id, world_id="W0"):
    """Build a stable name-based snapshot of entities and outgoing edges in one world.

    Entity UIDs are used only to fetch records; the returned shape is suitable
    for comparison with gold YAML, where relationships refer to names.

    Args:
        reader: GraphMemory reader used to recall each scoped entity, such as
            ``memory.session().reader`` while the ingest session is open.
        inspector: Public tenant inspector used to enumerate UIDs in the same
            novel, such as ``memory.inspector``.
        novel_id: Novel whose records are included, for example ``"tcjbf"``.
        world_id: World passed to every recall, such as ``"W0"`` for the
            primary single-line story.

    Returns:
        Mapping with ``entities`` and ``edges`` lists. An entity has
        ``name``, ``type``, ``aliases``, ``properties``, and ``summary``; an
        edge has ``source``, ``relation``, ``target``, and ``role``. For
        example, ``{"entities": [{"name": "林弦", "type": "人物", "aliases": [], "properties": {"境界": ["金丹期"]}, "summary": "隐居青丘山"}], "edges": []}``.

    Example:
        ``snapshot = snapshot_graph(reader, memory.inspector, novel_id="tcjbf", world_id="W0")``
        produces the final name-level graph view for ingest comparison."""

    with inspector.session(novel_id) as session:
        uids = [r["uid"] for r in session.run(
            "MATCH (e:Entity {novel_id: $novel_id}) RETURN e.uid AS uid",
        ).data()]

    entities, edges, seen = [], [], set()
    for uid in uids:
        snap = reader.recall(uid, novel_id=novel_id, world_id=world_id)
        e = snap["entity"]
        entities.append({
            "name": e.get("name"), "type": e.get("type"),
            "aliases": [a["name"] if isinstance(a, dict) else a for a in (e.get("aliases") or [])],
            "properties": {k: v.get("values") for k, v in (e.get("properties") or {}).items()},
            "summary": e.get("summary", ""),
        })
        for rel in (snap.get("relations", {}) or {}).get("outgoing", []):
            key = (e.get("name"), rel.get("relation"), rel.get("target"))
            if key not in seen:
                seen.add(key)
                edges.append({"source": e.get("name"), "relation": rel.get("relation"),
                              "target": rel.get("target"), "role": rel.get("role", "")})
    entities.sort(key=lambda x: (x["type"] or "", x["name"] or ""))
    return {"entities": entities, "edges": edges}


def _validate_ingest_inputs(
    chapters,
    *,
    novel_id,
    raw_text_k,
    entity_log_k,
    pinned_token_cap,
):
    """Validate ingest bounds and materialize chapter pairs in their supplied order.

    The function does not inspect chapter contents or touch the graph. It rejects
    empty novel IDs, negative history windows, nonpositive pinned-token caps, and
    entries that are not two-item ``(chapter_id, text)`` pairs.

    Args:
        chapters: Iterable of chapter ID/text pairs, such as
            ``[("ch.00012", "林弦在青丘山养伤。"), ("ch.00013", "珂珂带来消息。") ]``.
        novel_id: Nonempty tenant identity, such as ``"tcjbf"``.
        raw_text_k: Nonnegative count of recent raw chapters, such as ``5``.
        entity_log_k: Nonnegative count of recent entity-log chapters, such as
            ``15``.
        pinned_token_cap: Positive pinned-context budget, such as ``60000``.

    Returns:
        Tuple of the input pairs, preserving iteration order. The example list
        becomes ``(("ch.00012", "林弦在青丘山养伤。"), ("ch.00013", "珂珂带来消息。"))``.

    Raises:
        TypeError: If ``chapters`` is ``None`` or a bound is not an integer.
        ValueError: If scope/bounds are invalid or an item does not have two
            entries.

    Example:
        ``pairs = _validate_ingest_inputs([("ch.00012", "林弦在青丘山养伤。"), ("ch.00013", "珂珂带来消息。")], novel_id="tcjbf", raw_text_k=5, entity_log_k=15, pinned_token_cap=60000)``
        preflights the chapter window before any graph deletion or Agent call."""
    if chapters is None:
        raise TypeError("chapters must be an iterable of (chapter_id, text) pairs")
    if not isinstance(novel_id, str) or not novel_id.strip():
        raise ValueError("novel_id must be non-empty text")
    for name, value in (
        ("raw_text_k", raw_text_k),
        ("entity_log_k", entity_log_k),
    ):
        if not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if not isinstance(pinned_token_cap, int):
        raise TypeError("pinned_token_cap must be an integer")
    if pinned_token_cap <= 0:
        raise ValueError("pinned_token_cap must be a positive integer")

    normalized = tuple(chapters)
    for index, chapter in enumerate(normalized):
        try:
            pair_size = len(chapter)
        except TypeError as exc:
            raise ValueError(
                f"chapter {index} must be a (chapter_id, text) pair"
            ) from exc
        if pair_size != 2:
            raise ValueError(
                f"chapter {index} must be a (chapter_id, text) pair"
            )
    return normalized


def _normalize_chapter_output(output):
    """Copy one Agent output and add the fields required by ingest reporting.

    Existing fields are preserved; missing ``changes``, ``gate_retries``, and
    ``window`` receive defaults. The input mapping itself is not modified.

    Args:
        output: Agent output mapping for a chapter, for example
            ``{"changes": [EntityCreated(...)], "tool_calls": [{"name": "search_entity"}]}``.

    Returns:
        Shallow ``dict`` copy with the report defaults present. For the example
        input, the result also contains ``"gate_retries": None`` and
        ``"window": []``.

    Example:
        ``normalized = _normalize_chapter_output({"changes": [entity_created], "tool_calls": [{"name": "search_entity"}]})``
        prepares a completed chapter result for metric projection."""
    normalized = dict(output)
    normalized.setdefault("changes", [])
    normalized.setdefault("gate_retries", None)
    normalized.setdefault("window", [])
    return normalized


async def _run_ingest_chapter(memory_agent, chapter_id, chapter_text, *, verbose):
    """Run one extraction invocation and isolate its result or failure in chapter metrics.

    Exceptions are converted into a failed chapter record instead of aborting
    the sequential batch. The helper measures elapsed time and preserves change
    counts, merges, usage, context window, tool calls, and model turns.

    Args:
        memory_agent: Session-scoped ``MemoryAgent`` constructed for the novel.
        chapter_id: Stable chapter label attached to invocation metadata, such
            as ``"ch.00012"``.
        chapter_text: Source prose for that chapter, for example
            ``"林弦在青丘山养伤，珂珂前来探望。"``.
        verbose: Whether invocation progress should be printed, such as
            ``False`` for a batch ingest report.

    Returns:
        Four-tuple ``(metrics, counts, merges, elapsed_seconds)``. For a
        completed chapter, ``metrics`` includes ``agent_status="completed"``,
        ``changes={"EntityCreated": 1}``, ``usage={"prompt": 7, "completion": 3}``,
        and ``error=None``; ``counts`` and ``merges`` are separately returned.

    Example:
        ``metrics, counts, merges, elapsed = await _run_ingest_chapter(memory_agent, "ch.00012", "林弦在青丘山养伤，珂珂前来探望。", verbose=False)``
        returns one chapter's report fields while allowing the next chapter to run."""
    started = time.perf_counter()
    error = None
    agent_status = "failed"
    iterations = None
    try:
        invocation = memory_agent.create_invocation(
            chapter_text,
            mode="extract",
            metadata={"chapter_id": chapter_id},
        )
        agent_result = await memory_agent.invoke(invocation, verbose=verbose)
        agent_status = agent_result.status
        iterations = agent_result.iterations
        result = _normalize_chapter_output(agent_result.output)
        if agent_result.status != "completed":
            detail = (
                agent_result.error.message
                if agent_result.error is not None
                else result.get("reason", agent_result.status)
            )
            error = f"{agent_result.status}: {detail}"
    except Exception as exc:
        traceback.print_exc()
        error = f"{type(exc).__name__}: {exc}"
        result = {"changes": [], "gate_retries": -1, "window": []}

    elapsed = time.perf_counter() - started
    changes = result["changes"]
    counts = {}
    for change in changes:
        counts[type(change).__name__] = counts.get(type(change).__name__, 0) + 1
    merges = result.get("merges", [])
    # These are the dispatch records produced by AgentRunner after each call
    # returns. Keeping them in the ingest artifact lets a review distinguish
    # model planning from actual Tool execution without reconstructing behavior
    # from the final graph.
    tool_calls = [dict(call) for call in result.get("tool_calls", ())]
    model_turns = [dict(turn) for turn in result.get("model_turns", ())]
    metrics = {
        "chapter": chapter_id,
        "elapsed_s": round(elapsed, 1),
        "agent_status": agent_status,
        "iterations": iterations,
        "gate_retries": result.get("gate_retries"),
        "changes": counts,
        "merges": merges,
        "usage": dict(memory_agent.last_run_usage),
        "window": result.get("window"),
        "tool_calls": tool_calls,
        "model_turns": model_turns,
        "error": error,
    }
    return metrics, counts, merges, elapsed


def _build_ingest_result(
    *,
    raw_text_k,
    entity_log_k,
    pinned_token_cap,
    cure,
    chapter_count,
    model,
    run_log,
    collisions,
    snapshot,
):
    """Assemble the stable JSON-serializable report for a completed ingest batch.

    Totals are derived from the final snapshot, collision list, and per-chapter
    records; callers provide the already-computed values.

    Args:
        raw_text_k: Raw-text history bound, such as ``5``.
        entity_log_k: Entity-log history bound, such as ``15``.
        pinned_token_cap: Pinned context token cap, such as ``60000``.
        cure: Whether post-ingest collision repair was enabled, e.g. ``True``.
        chapter_count: Number of materialized chapter pairs, such as ``2``.
        model: Agent model ID, such as ``FLASH``.
        run_log: Per-chapter metrics list, for example one record for
            ``"ch.00012"`` with status, usage, changes, and error fields.
        collisions: Final duplicate-surface records, such as an empty list when
            every entity surface maps to one UID.
        snapshot: final name-based graph view, with entity rows such as ``{"name": "林弦", "type": "人物", "aliases": ["阿弦"], "properties": {}, "summary": "追查青丘山旧案"}`` and relation rows such as ``{"source": "林弦", "relation": "追查", "target": "旧案"}``.
            returned by ``snapshot_graph``.

    Returns:
        Mapping with ``config``, ``totals``, ``run_log``, ``collisions``, and
        ``snapshot``. For an empty graph and one successful chapter,
        ``totals`` contains entity/edge counts, zero errors, and token totals
        summed from ``run_log``.

    Example:
        ``report = _build_ingest_result(raw_text_k=5, entity_log_k=15, pinned_token_cap=60000, cure=False, chapter_count=1, model="deepseek-chat", run_log=[{"chapter": "ch.00012", "usage": {"prompt": 120, "completion": 24}, "merges": [], "error": None}], collisions=[], snapshot={"entities": [], "edges": []})``
        forms the top-level payload written for a one-chapter ingest."""
    return {
        "config": {
            "raw_text_k": raw_text_k,
            "entity_log_k": entity_log_k,
            "pinned_token_cap": pinned_token_cap,
            "cure": cure,
            "chapters": chapter_count,
            "model": model,
        },
        "totals": {
            "entities": len(snapshot["entities"]),
            "edges": len(snapshot["edges"]),
            "collisions": len(collisions),
            "merges": sum(len(item.get("merges", [])) for item in run_log),
            "total_tokens": sum(
                item["usage"]["prompt"] + item["usage"]["completion"]
                for item in run_log
            ),
            "errors": sum(1 for item in run_log if item["error"]),
        },
        "run_log": run_log,
        "collisions": collisions,
        "snapshot": snapshot,
    }


def _write_ingest_report(result, out_path):
    """Write the ingest result as UTF-8 JSON when an output path is supplied.

    Parent directories are created first. Passing ``None`` skips file output;
    the result is otherwise unchanged and no value is returned.

    Args:
        result: JSON-serializable report mapping from ``_build_ingest_result``,
            including its config, totals, run log, collisions, and graph snapshot.
        out_path: Destination such as ``"runs/tcjbf/chapter-12.json"``; pass
            ``None`` to keep the report in memory only.

    Returns:
        ``None``; when a path is supplied, the file contains UTF-8 JSON with
        non-ASCII story text preserved.

    Example:
        ``_write_ingest_report(report, "runs/tcjbf/chapter-12.json")`` stores
        the chapter batch snapshot for later gold comparison."""
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as report_file:
            json.dump(result, report_file, ensure_ascii=False, indent=1)
        print(f"[ingest] report -> {out_path}")


# ---- ingest driver -------------------------------------------------------

async def ingest(
    memory,
    chapters,
    *,
    novel_id,
    raw_text_k=DEFAULT_RAW_TEXT_K,
    entity_log_k=DEFAULT_ENTITY_LOG_K,
    pinned_token_cap=DEFAULT_PINNED_TOKEN_CAP,
    cure=False,
    wipe=True,
    out_path=None,
    verbose=False,
    model=FLASH,
):
    """Run the bounded MemoryAgent extraction batch and return its graph/metrics report.

    Input validation happens before the optional tenant wipe. Chapters run in
    order inside one MemorySystem session; each chapter failure is recorded and
    does not stop the batch. Final collision observations and a name-based graph
    snapshot are collected after the session, then the report is optionally
    written to JSON.

    Args:
        memory: Graph-backed ``MemorySystem`` providing ``session()``,
            ``inspector``, and optionally ``admin.delete_novel`` for wipe mode.
        chapters: Ordered chapter pairs, such as
            ``[("ch.00012", "林弦在青丘山养伤。"), ("ch.00013", "珂珂带来消息。") ]``.
        novel_id: Graph tenant for all Agent reads/writes, such as ``"tcjbf"``.
        raw_text_k: Recent raw-text window size, for example ``5``.
        entity_log_k: Recent entity-log window size, for example ``15``.
        pinned_token_cap: Pinned context budget, for example ``60000`` tokens.
        cure: Whether collision repair runs after extraction, for example
            ``False`` for a measurement-only batch.
        wipe: Whether to delete this novel's graph before processing. Use
            ``False`` to preserve existing knowledge.
        out_path: Optional report path, such as ``"runs/tcjbf/ingest.json"``;
            ``None`` keeps the result in memory.
        verbose: Whether to print Agent progress for each chapter.
        model: Model identifier passed to ``MemoryAgent``, such as ``FLASH``.

    Returns:
        JSON-serializable mapping containing config, aggregate totals,
        per-chapter metrics, collision records, and the final graph snapshot.
        For one successful chapter with no graph entities, its shape includes
        ``{"totals": {"entities": 0, "edges": 0, "collisions": 0, "errors": 0}, "run_log": [{"chapter": "ch.00012", "agent_status": "completed", "error": None}], "collisions": [], "snapshot": {"entities": [], "edges": []}}``.

    Example:
        ``report = await ingest(memory, [("ch.00012", "林弦在青丘山养伤。")], novel_id="tcjbf", wipe=False, out_path="runs/tcjbf/chapter-12.json")``
        processes the chapter without deleting prior tenant data, then saves the
        final metrics and graph snapshot."""
    normalized_chapters = _validate_ingest_inputs(
        chapters,
        novel_id=novel_id,
        raw_text_k=raw_text_k,
        entity_log_k=entity_log_k,
        pinned_token_cap=pinned_token_cap,
    )
    if wipe:
        removed = memory.admin.delete_novel(
            novel_id,
            confirm_novel_id=novel_id,
        )
        print(f"[ingest] tenant graph wiped ({removed} nodes)")

    run_log = []
    with memory.session() as m:
        ma = MemoryAgent(
            m.reader,
            m.writer,
            novel_id=novel_id,
            primary_world_id="W0",
            raw_text_k=raw_text_k,
            entity_log_k=entity_log_k,
            pinned_token_cap=pinned_token_cap,
            cure=cure,
            maintenance=m.maintenance,
            model=model,
        )
        for chapter_id, chapter_text in normalized_chapters:
            metrics, counts, merges, elapsed = await _run_ingest_chapter(
                ma,
                chapter_id,
                chapter_text,
                verbose=verbose,
            )
            run_log.append(metrics)
            print(
                f"[{chapter_id}] {counts} | gate_retries={metrics.get('gate_retries')} "
                f"| merges={len(merges)} | {elapsed:.0f}s "
                f"| usage={ma.last_run_usage} | window={metrics.get('window')}"
                + (f" | ERR {metrics['error']}" if metrics["error"] else "")
            )

        collisions = detect_collisions(memory.inspector, novel_id)
        snapshot = snapshot_graph(
            m.reader, memory.inspector, novel_id=novel_id
        )

    result = _build_ingest_result(
        raw_text_k=raw_text_k,
        entity_log_k=entity_log_k,
        pinned_token_cap=pinned_token_cap,
        cure=cure,
        chapter_count=len(normalized_chapters),
        model=model,
        run_log=run_log,
        collisions=collisions,
        snapshot=snapshot,
    )
    _write_ingest_report(result, out_path)
    print(
        "[ingest] DONE "
        f"raw_text_k={raw_text_k} entity_log_k={entity_log_k}: {result['totals']}"
    )
    return result
