"""Reproduce the property-key split and record what the agent actually read.

`林弦.职业` is written at ch.2 and `林弦.职位` at ch.8 in both retained runs, leaving
two open keys for one property and splitting the version chain.  The window carried
`职业` at the time ch.8 was processed, so "the value was not in context" does not
explain it.  The open question is narrower:

    before writing a property, does the agent read the entity's existing keys at all?

This runs the production path (ChapterOrchestrator + MemoryAgent, production window
and iteration budget) over the first N chapters and keeps every tool call with its
arguments, so the answer is observed rather than inferred.  It is a diagnostic, not a
gate: nothing here scores quality.

    python -m evaluation.repro_key_split --chapters 8 --entity 林弦
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

from agent.llm import FLASH
from agent.smoke_memory import DeterministicSmokeEmbedder
from agent.memory_agent import DEFAULT_MAX_ITERATIONS, MemoryAgent
from evaluation.corpus_runner import CorpusAuditRunner, cleanup_novel, write_audit_report
from evaluation.extraction_diagnostic import (
    ExtractionTraceCollector,
    ModelOptionsGateway,
)
from evaluation.manifest import CorpusManifest
from graphMemory.memory_system import MemorySystem
from graphMemory.scope import storage_world_id
from graphMemory.tools.read_tools import get_property_history
from orchestration.orchestrator import ChapterOrchestrator
from workspace import WorkspaceManager


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "fixtures" / "tcjbf30.yaml"

# `list_properties` is the read that is supposed to precede a property write;
# it is tracked separately so "read something" is not mistaken for "read the keys".
PROPERTY_READS = frozenset({"list_properties", "property_history"})
READ_TOOLS = frozenset({"search", "recall", "trace", "explore"}) | PROPERTY_READS
WRITE_TOOLS = frozenset({
    "add_entity", "update_entity", "end_property_version",
    "add_fact", "end_fact", "create_event", "update_event",
})


def parse_args(argv=None):
    """Parse CLI options for the property-key split diagnostic.

    Args:
        argv: Optional sequence of command-line strings; ``None`` reads process argv.


    Example: ``["--chapters", "8", "--entity", "林弦"]``.

    Returns:

        ``argparse.Namespace`` with manifest, chapter/entity, sampling, iteration,
        retention, and output options.

    Example:
        ``args = parse_args(["--chapters", "2"])``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--chapters", type=int, default=8)
    parser.add_argument("--entity", default="林弦", help="entity whose reads are audited")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS,
        help="defaults to the production budget",
    )
    parser.add_argument("--keep", action="store_true", help="retain the graph tenant")
    parser.add_argument("--output", default="")
    return parser.parse_args(argv)


def _factory(collector, *, temperature, max_iterations):
    """Create an orchestrator agent factory instrumented by the trace collector.

    Args:
        collector: ``ExtractionTraceCollector`` receiving tool/model observations.
        temperature: Model sampling temperature; e.g. ``0.0``.
        max_iterations: Agent iteration cap; e.g. ``24``.

    Returns:

        Factory callable accepting reader/writer ports and keyword-only tenant,
        world, and initial-window fields and returning ``MemoryAgent``.

    Example:
        ``factory = _factory(trace, temperature=0.0, max_iterations=24)``."""
    def build(reader, writer, *, novel_id, primary_world_id, active_world_ids,
              initial_window):
        """Construct one traced MemoryAgent for the orchestrator's chapter context.

        Args:
            reader: Agent read-tool port; e.g. ``reader=reader``.
            writer: Agent write-tool port; e.g. ``writer=writer``.
            novel_id: Tenant identifier string; e.g. ``novel_id="tcjbf"``.
            primary_world_id: Primary world identifier string; e.g. ``primary_world_id="W0"``.
            active_world_ids: Iterable of active world identifiers; e.g. ``("W0",)``.
            initial_window: Initial chapter-context value accepted by MemoryAgent; e.g. ``initial_window=initial_window``.

        Returns:

            Configured ``MemoryAgent`` with model gateway wrapped and trace hooks installed.

        Example:
            ``agent = factory(reader, writer, novel_id="n1", primary_world_id="W0", active_world_ids=("W0",), initial_window=window)``."""
        agent = MemoryAgent(
            reader, writer,
            novel_id=novel_id,
            primary_world_id=primary_world_id,
            active_world_ids=active_world_ids,
            initial_window=initial_window,
            model=FLASH,
            max_iterations=max_iterations,
            cure=False,
        )
        agent.model_gateway = ModelOptionsGateway(
            agent.model_gateway, temperature=temperature,
        )
        collector.install(agent)
        return agent

    return build


def _mentions(arguments, entity: str) -> bool:
    """Test whether serialized tool arguments contain the target entity string.

    Args:
        arguments: JSON-serializable tool argument value, often a nested mapping; e.g. ``arguments=arguments``.
        entity: Entity name or identifier to find; e.g. ``"林弦"``.

    Returns:

        ``True`` when the entity appears in its Unicode-preserving JSON encoding.

    Example:
        ``matched = _mentions({"name": "林弦"}, "林弦")``."""
    return entity in json.dumps(arguments, ensure_ascii=False)


def audit(records, entity: str) -> dict:
    """Measure per-chapter entity reads and property reads before writes.

    Args:
        records: Chapter-keyed extraction trace mappings, each with a ``tool_calls``
        sequence and optional iteration/status/inventory fields; e.g.
        ``{"ch.00001": {"tool_calls": [{"name": "search", "arguments": {}}]}}``.
        entity: Entity string matched in serialized tool arguments; e.g. ``"林弦"``.

    Returns:

        Mapping with ``entity`` and ordered ``chapters`` rows. Each row includes
        pre-write reads, first write, property-write details, and inventory updates.

    Example:
        ``result = audit(trace.records, "林弦")``."""

    rows = []
    for chapter in sorted(records, key=lambda item: int(str(item).split(".")[-1])):
        record = records[chapter]
        reads_before_write, first_write, saw_read = [], None, []
        for call in record.get("tool_calls", ()):
            name = str(call.get("name", ""))
            arguments = call.get("arguments")
            if not _mentions(arguments, entity):
                continue
            if name in READ_TOOLS:
                saw_read.append(name)
                if first_write is None:
                    reads_before_write.append(name)
            elif name in WRITE_TOOLS:
                if first_write is None:
                    first_write = {"name": name, "arguments": arguments}
        property_writes = [
            call for call in record.get("tool_calls", ())
            if str(call.get("name", "")) in {"update_entity", "add_entity", "end_property_version"}
            and _mentions(call.get("arguments"), entity)
            and ("set_properties" in json.dumps(call.get("arguments"), ensure_ascii=False)
                 or "properties" in json.dumps(call.get("arguments"), ensure_ascii=False))
        ]
        prop_read_before_prop_write = []
        for i, call in enumerate(record.get("tool_calls", ())):
            name = str(call.get("name", ""))
            blob = json.dumps(call.get("arguments"), ensure_ascii=False)
            if name not in {"update_entity", "add_entity", "end_property_version"}:
                continue
            if entity not in blob or "propert" not in blob:
                continue
            prior = [
                str(c.get("name")) for c in record["tool_calls"][:i]
                if str(c.get("name")) in PROPERTY_READS
                and entity in json.dumps(c.get("arguments"), ensure_ascii=False)
            ]
            prop_read_before_prop_write.append({"write_index": i, "prior_property_reads": prior})
        rows.append({
            "chapter": chapter,
            "property_read_before_property_write": prop_read_before_prop_write,
            "iterations": record.get("iterations"),
            "agent_status": record.get("agent_status"),
            "tool_calls_total": len(record.get("tool_calls", ())),
            "reads_touching_entity": saw_read,
            "reads_before_first_write": reads_before_write,
            "first_write": first_write,
            "property_write_count": len(property_writes),
            "property_writes": property_writes,
            "inventory_updates": (record.get("inventory") or {}).get("updates", []),
        })
    return {"entity": entity, "chapters": rows}


def loop_report(records) -> list[dict]:
    """Per chapter: what a long or failed run actually spent its iterations on.

    Args:
        records: Chapter-keyed extraction trace mappings with ``tool_calls`` lists.

    Returns:

        Per-chapter rows containing status, iteration/call counts, repeated calls,
        and failure counts/messages.

    Example:
        ``rows = loop_report(trace.records)``.

        Raising the iteration budget was tried first and bought nothing, so the question
        is not "how many turns" but "which call keeps coming back". Repeats are counted by
        (name, arguments) because the loop already seen re-issued a byte-identical plan."""

    from collections import Counter

    rows = []
    for chapter in sorted(records, key=lambda item: int(str(item).split(".")[-1])):
        record = records[chapter]
        calls = record.get("tool_calls", ())
        signatures = Counter()
        for call in calls:
            signatures[(
                str(call.get("name", "")),
                json.dumps(call.get("arguments"), ensure_ascii=False, sort_keys=True),
            )] += 1
        repeated = sorted(
            (
                {"name": name, "count": count, "arguments": json.loads(arguments)}
                for (name, arguments), count in signatures.items() if count > 1
            ),
            key=lambda item: -item["count"],
        )
        failures = Counter()
        messages = {}
        for call in calls:
            if str(call.get("status", "")) == "success":
                continue
            name = str(call.get("name", ""))
            failures[name] += 1
            messages.setdefault(name, str(call.get("message", ""))[:200])
        rows.append({
            "chapter": chapter,
            "status": record.get("agent_status"),
            "iterations": record.get("iterations"),
            "tool_calls": len(calls),
            "by_tool": dict(Counter(str(c.get("name", "")) for c in calls)),
            "repeated_identical_calls": repeated[:6],
            "failed_calls": dict(failures),
            "first_failure_message": messages,
        })
    return rows


async def run(args) -> int:
    """Execute the diagnostic, optionally retain its tenant, and write the report.

    Args:
        args: Parsed CLI namespace with ``manifest``, ``chapters``, ``entity``,
        ``temperature``, ``max_iterations``, ``keep``, and ``output`` attributes.

    Returns:

        Process status code ``0`` after the report is written and summary printed.

    Example:
        ``status = await run(parse_args(["--chapters", "2"]))``."""
    manifest = CorpusManifest.load(args.manifest)
    novel_id = f"repro-keysplit-{uuid.uuid4().hex[:10]}"
    workspace_root = (ROOT / ".tmp" / f"{novel_id}-workspace").resolve()
    workspace_root.mkdir(parents=True, exist_ok=False)

    collector = ExtractionTraceCollector(range(1, args.chapters + 1))
    workspace = WorkspaceManager(workspace_root)
    workspace.init_workspace(f"{manifest.title} [repro key split]")
    memory = MemorySystem(embedder=DeterministicSmokeEmbedder())
    started = time.perf_counter()
    print(f"[repro] novel_id={novel_id} chapters=1-{args.chapters} "
          f"max_iterations={args.max_iterations}", flush=True)

    try:
        orchestrator = ChapterOrchestrator(
            workspace, memory,
            memory_agent_factory=_factory(
                collector, temperature=args.temperature,
                max_iterations=args.max_iterations,
            ),
        )
        payload = await CorpusAuditRunner(
            manifest=manifest, orchestrator=orchestrator, workspace=workspace,
            memory=memory, novel_id=novel_id, aligner=None,
        ).run(chapters=args.chapters)

        history = {}
        with memory.session() as session:
            found = session.reader.search(
                args.entity, novel_id=novel_id, world_id="W0",
            )
            match = (found or {}).get("match")
            if match:
                raw = get_property_history(
                    session.reader._session, entity_uid=match["uid"],
                    novel_id=novel_id,
                    world_id=storage_world_id(novel_id, "W0"),
                )
                history = [
                    {
                        "property_uid": slot["property_uid"],
                        "canonical_key": slot["canonical_key"],
                        "active_aliases": slot.get("active_aliases", []),
                        "deprecated_aliases": slot.get("deprecated_aliases", []),
                        "world_id": slot["world_id"],
                        "versions": [
                        {"reveal_at": item["reveal_at"], "story_from": item["story_from"],
                         "story_until": item["story_until"], "values": item["values"]}
                            for item in slot["versions"]
                        ],
                    }
                    for slot in raw.get("properties", [])
                ]
    finally:
        if not args.keep:
            cleanup_novel(memory, novel_id)
        memory.close()

    report = {
        "schema_version": 2,
        "task": "UPDATE-001",
        "question": "does the agent read an entity's existing property keys before writing one?",
        "novel_id": novel_id,
        "chapters": args.chapters,
        "max_iterations": args.max_iterations,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "corpus_status": payload.get("status"),
        "audit": audit(collector.records, args.entity),
        "loops": loop_report(collector.records),
        "property_history": history,
        "traces": collector.records,
    }
    output = (
        Path(args.output).resolve() if args.output
        else ROOT / "evaluation" / "reports" / "repro-key-split.json"
    )
    write_audit_report(report, output)

    print(
        f"\n[repro] {args.entity} property slots: "
        f"{[(slot['canonical_key'], slot['property_uid']) for slot in history]}",
        flush=True,
    )
    for row in report["audit"]["chapters"]:
        print(
            f"[repro] {row['chapter']:<6} iters={row['iterations']:<3} "
            f"calls={row['tool_calls_total']:<3} "
            f"reads_on_{args.entity}={row['reads_touching_entity'] or '[]'} "
            f"before_first_write={row['reads_before_first_write'] or '[]'} "
            f"prop_writes={row['property_write_count']}",
            flush=True,
        )
    print("", flush=True)
    for row in report["loops"]:
        flag = "  <<<" if row["status"] != "completed" or (row["iterations"] or 0) >= 20 else ""
        print(
            f"[loop] {row['chapter']:<6} {str(row['status']):<10} iters={row['iterations']:<3} "
            f"calls={row['tool_calls']:<3} failed={row['failed_calls'] or '{}'} "
            f"repeats={[(r['name'], r['count']) for r in row['repeated_identical_calls']]}{flag}",
            flush=True,
        )
    print(f"[repro] report={output}", flush=True)
    return 0


def main(argv=None):
    """Run the async diagnostic CLI and exit with its returned status.

    Args:
        argv: Optional CLI argument sequence passed to ``parse_args``.

    Returns:

        Does not return normally; raises ``SystemExit`` with ``run``'s status.

    Example:
        ``main(["--chapters", "2"])``."""
    raise SystemExit(asyncio.run(run(parse_args(argv))))


if __name__ == "__main__":
    main()
