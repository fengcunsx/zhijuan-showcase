"""CLI for point-in-time readback assertions against a retained run's graph.

    python -m evaluation.point_in_time_cli --novel-id var-tcjbf30-raw0_log15-r1-<suffix>

Reads only.  It never writes to the graph, so it is safe to point at a retained
evaluation tenant or, with care, at a production novel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.gold import GoldCorpus
from evaluation.manifest import CorpusManifest
from evaluation.point_in_time import (
    PropertyKeyAligner,
    PropertyValueJudge,
    derive_assertions,
    run_assertions,
)
from graphMemory.memory_system import MemorySystem


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "fixtures" / "tcjbf30.yaml"


def parse_args(argv=None):
    """Parse tenant, world, chapter, judge, and report options for readback.

    Args:
        argv: Optional CLI strings without the executable name; ``None`` reads
            process arguments. ``--novel-id`` is repeatable and required.

    Returns:
        Parsed namespace containing manifest path, novel ID list, world ID,
        chapter count, ``no_judge`` flag, and optional output path.

    Example:
        ``parse_args(["--novel-id", "var-tcjbf30-raw0_log15-r2-3b6e38f83dd2", "--chapters", "15", "--no-judge"])`` selects the retained tcjbf run, W0 by default, and exact-value-only judging."""
    parser = argparse.ArgumentParser(
        description="Read entity state at past chapters and check it against gold",
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument(
        "--novel-id", action="append", required=True,
        help="graph tenant to read; repeat to check several runs of the same corpus",
    )
    parser.add_argument("--world-id", default="W0")
    parser.add_argument("--chapters", type=int, default=23)
    parser.add_argument(
        "--no-judge", action="store_true",
        help="skip semantic judging; only exact value equality can then pass, and "
             "every prose mismatch is reported as unverifiable rather than wrong",
    )
    parser.add_argument("--output", default="")
    return parser.parse_args(argv)


def run(args) -> int:
    """Derive gold assertions, read each tenant, and persist the readback report.

    Args:
        args: Namespace returned by ``parse_args``. The selected corpus manifest
            determines gold assertions; ``novel_id`` values scope graph reads.

    Returns:
        Exit status ``0`` after assertions and report persistence complete.
        Graph/LLM/filesystem errors propagate; this function does not convert
        assertion mismatches into a nonzero status. The graph is read-only, but
        a JSON report is written to ``--output`` or the default reports path.

    Example:
        Reading retained run ``var-tcjbf30-raw0_log15-r2-3b6e38f83dd2`` for 15 chapters with ``--no-judge`` reports exact matches and unverifiable prose differences without constructing the semantic judge."""
    manifest = CorpusManifest.load(args.manifest)
    corpus = GoldCorpus.load(
        manifest.gold_dir, corpus_id=manifest.corpus_id, version=manifest.version,
    )
    assertions = derive_assertions(corpus, chapters=args.chapters)
    print(
        f"[readback] {len(assertions)} assertions derived from gold "
        f"({manifest.corpus_id} {manifest.version}, ch1-{args.chapters})",
        flush=True,
    )

    key_aligner = value_judge = None
    if not args.no_judge:
        from agent.llm import FLASH, LLM

        reports = ROOT / "evaluation" / "reports"
        gateway = LLM(model=FLASH)
        key_aligner = PropertyKeyAligner(
            gateway, cache_path=reports / "property_key_alignment_cache.json",
        )
        value_judge = PropertyValueJudge(
            gateway, cache_path=reports / "property_value_judge_cache.json",
        )

    memory = MemorySystem()
    runs = []
    try:
        with memory.session() as session:
            for novel_id in args.novel_id:
                report = run_assertions(
                    session.reader, assertions,
                    novel_id=novel_id, world_id=args.world_id,
                    key_aligner=key_aligner, value_judge=value_judge,
                )
                runs.append(report)
                counts = report["counts"]
                print(
                    f"[readback] {novel_id}: pass={counts['pass']} "
                    f"wrong={counts['wrong_value']} not_recorded={counts['not_recorded']} "
                    f"missing_entity={counts['entity_missing']} "
                    f"unverifiable={counts['unverifiable']} "
                    f"accuracy={report['accuracy']} (of {report['testable']} testable)",
                    flush=True,
                )
                for item in report["results"]:
                    if item["verdict"] == "wrong_value":
                        print(
                            f"    WRONG {item['label']}: expected={item['expected'][:60]!r} "
                            f"actual={item['actual'][:60]!r}",
                            flush=True,
                        )
    finally:
        memory.close()

    payload = {
        "schema_version": 1,
        "task": "UPDATE-001",
        "corpus": manifest.to_dict(),
        "chapters": args.chapters,
        "assertions": [item.to_dict() for item in assertions],
        "runs": runs,
        "judge": "semantic" if value_judge is not None else "exact_only",
    }
    output = (
        Path(args.output).resolve()
        if args.output
        else ROOT / "evaluation" / "reports" / f"{manifest.corpus_id}-readback.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"[readback] report={output}", flush=True)
    return 0


def main(argv=None):
    """Run the point-in-time readback CLI and exit with its status.

    Args:
        argv: Optional command-line strings without the executable name; None
            uses process arguments.

    Returns:
        Does not return normally; raises ``SystemExit(0)`` after a completed
        readback, while parsing/provider/graph/report failures propagate first.

    Example:
        ``main(["--novel-id", "var-tcjbf30-raw0_log15-r2-3b6e38f83dd2", "--chapters", "15", "--no-judge"])`` reads the retained run and writes its readback JSON report."""
    raise SystemExit(run(parse_args(argv)))


if __name__ == "__main__":
    main()
