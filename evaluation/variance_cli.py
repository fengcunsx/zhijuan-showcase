"""CLI for the EVAL-002 variance band and context-ablation matrix."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from evaluation.corpus_runner import write_audit_report
from evaluation.manifest import CorpusManifest
from evaluation.variance_experiment import Condition, run_matrix
from graphMemory import config


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "fixtures" / "tcjbf30.yaml"

KNOWN_CONDITIONS = {
    # Labels name the window explicitly. "baseline" is kept only as an alias for the
    # pre-2026-08-07 window so older reports stay readable; the production default is
    # now raw0_log15, so an unqualified "baseline" would mean the opposite of usual.
    "raw5_log15": Condition("raw5_log15", 5, 15, "window used before 2026-08-07"),
    "baseline": Condition("raw5_log15", 5, 15, "window used before 2026-08-07"),
    "raw0_log15": Condition("raw0_log15", 0, 15, "current production default (EVAL-002)"),
    "raw5_log0": Condition("raw5_log0", 5, 0, "prior raw prose without entity logs"),
    "current_only": Condition("current_only", 0, 0, "no cross-chapter context at all"),
}


def _conditions(value):
    """Resolve the requested variance condition labels to run configurations.

    Args:
        value: Comma-separated keys from ``KNOWN_CONDITIONS``; for example,
        ``"raw5_log15,raw0_log15"`` compares the historical and current
        chapter-context windows.

    Returns:
        Tuple of ``Condition`` objects in the requested order. The example input
        returns the raw-five/entity-log-fifteen and raw-zero/entity-log-fifteen
        configurations.

    Raises:
        argparse.ArgumentTypeError: If the input is empty or names an unknown
        condition.

    Example:
        ``conditions = _conditions("raw0_log15")`` selects the production
        default context window for one matrix run."""
    labels = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [label for label in labels if label not in KNOWN_CONDITIONS]
    if not labels or unknown:
        raise argparse.ArgumentTypeError(
            f"unsupported conditions: {unknown}; choose from {sorted(KNOWN_CONDITIONS)}"
        )
    return tuple(KNOWN_CONDITIONS[label] for label in labels)


def parse_args(argv=None):
    """Parse options for the repeated-run context-ablation CLI.

    Args:
        argv: Optional CLI argument list; ``None`` reads ``sys.argv``. For
        example, ``["--conditions", "raw0_log15", "--repeats", "2"]``.

    Returns:
        ``argparse.Namespace`` with manifest path, condition tuple, repeats,
        chapter count, temperature, concurrency, output path, alignment flag,
        and cleanup flag. The example requests two current-window runs.

    Example:
        ``args = parse_args(["--conditions", "raw0_log15", "--repeats", "2"])``
        keeps the default manifest and selects two repeats."""
    parser = argparse.ArgumentParser(
        description="Measure run-to-run variance and the raw-text/entity-log ablation",
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--conditions", type=_conditions,
                        default=_conditions("raw5_log15,raw0_log15"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--chapters", type=int, default=23)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--concurrency", type=int, default=3,
        help="tenants to run in parallel; drop to 1 and reopen ADR-0011 if a run stalls",
    )
    parser.add_argument("--skip-event-alignment", action="store_true",
                        help="score events by exact name only; no model calls")
    parser.add_argument("--output", default="")
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="delete only the newly-created variance tenants after completion",
    )
    return parser.parse_args(argv)


async def run(args):
    """Execute the configured variance matrix and persist its audit report.

    Args:
        args: Parsed namespace from ``parse_args``. For a short run use
        ``parse_args(["--conditions", "raw0_log15", "--repeats", "2", "--chapters", "3"])``.

    Returns:
        Integer process status ``0`` after writing the audit report and printing
        condition summaries. With cleanup enabled, only newly-created variance
        tenants are requested for removal.

    Raises:
        RuntimeError: If ``DEEPSEEK_API_KEY`` is not configured.
        ValueError: If the repeat count is not positive.

    Example:
        ``status = await run(parse_args(["--conditions", "raw0_log15", "--repeats", "2", "--chapters", "3", "--skip-event-alignment"]))``
        runs a small matrix without model-based event alignment."""
    if not config.DEEPSEEK_API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY is not configured")
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")
    manifest = CorpusManifest.load(args.manifest)
    output = (
        Path(args.output).resolve()
        if args.output
        else (ROOT / "evaluation" / "reports" / f"{manifest.corpus_id}-variance-matrix.json")
    )
    aligner = entity_aligner = None
    if not args.skip_event_alignment:
        from agent.llm import FLASH, LLM
        from evaluation.participant_scoring import EntityAligner, EventAligner

        reports = ROOT / "evaluation" / "reports"
        gateway = LLM(model=FLASH)
        aligner = EventAligner(gateway, cache_path=reports / "event_alignment_cache.json")
        entity_aligner = EntityAligner(
            gateway, cache_path=reports / "entity_alignment_cache.json",
        )
    print(
        f"[variance] conditions={[c.label for c in args.conditions]} "
        f"repeats={args.repeats} chapters={args.chapters} concurrency={args.concurrency} "
        f"event_alignment={'on' if aligner else 'off'}",
        flush=True,
    )
    report = await run_matrix(
        manifest,
        conditions=args.conditions,
        repeats=args.repeats,
        chapters=args.chapters,
        temperature=args.temperature,
        concurrency=args.concurrency,
        retain_data=not args.cleanup,
        progress_path=output,
        aligner=aligner,
        entity_aligner=entity_aligner,
        run_tag=output.stem,
    )
    write_audit_report(report, output)
    for label, summary in report.get("by_condition", {}).items():
        quality = summary.get("participant_aware", {})
        cumulative = summary.get("entity_cumulative", {})
        shape = summary.get("update_shape", {})
        print(
            f"[variance] {label}: completed={summary['completed_repeats']}/{summary['repeats']} "
            f"entity_cov(cumulative+semantic)="
            f"{cumulative.get('semantic', {}).get('coverage', {}).get('values')} "
            f"event_cov={quality.get('event_semantic', {}).get('coverage', {}).get('values')} "
            f"rel_cov={quality.get('relation_ordinary', {}).get('coverage', {}).get('values')}",
            flush=True,
        )
        # UPDATE-001 reads these, not the coverage numbers above.
        print(
            f"[variance] {label}: prop_versions={shape.get('property_versions', {}).get('values')} "
            f"props_ended={shape.get('properties_ended', {}).get('values')} "
            f"summary_only={shape.get('summary_only', {}).get('values')} "
            f"residual_update_gaps={summary.get('residual_update_gaps', {}).get('values')}",
            flush=True,
        )
    print(f"[variance] completed report={output}", flush=True)
    return 0


def main(argv=None):
    """Run the variance CLI and exit with the matrix runner's status.

    Args:
        argv: Optional CLI argument list. For example, pass ``["--conditions", "raw0_log15", "--repeats", "2"]`` to compare two repeats under the current production window. ``None`` reads the process arguments.

    Raises:
        SystemExit: Always raises with the asynchronous matrix runner's status after the report is persisted; this CLI wrapper has no normal return.

    Example:
        ``python -m evaluation.variance_cli --conditions raw0_log15 --repeats 2`` runs two repetitions and exits with the matrix status.
    """
    raise SystemExit(asyncio.run(run(parse_args(argv))))


if __name__ == "__main__":
    main()
