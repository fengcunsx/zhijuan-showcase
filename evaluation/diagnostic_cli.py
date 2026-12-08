"""CLI for the five-chapter extraction-cause diagnostic."""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

from evaluation.corpus_runner import write_audit_report
from evaluation.extraction_diagnostic import (
    DEFAULT_TARGETS,
    InventoryProbe,
    run_orchestrator_variant,
    summarize_variants,
)
from evaluation.manifest import CorpusManifest
from graphMemory import config
from graphMemory.memory_system import MemorySystem
from agent.smoke_memory import DeterministicSmokeEmbedder


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "fixtures" / "tcjbf30.yaml"


def _chapters(value):
    """Parse a comma-separated list of positive chapter numbers.

    Args:
        value: CLI string such as ``"2,5,8"``.

    Returns:

        Tuple of positive integers preserving input order; e.g. ``(2, 5, 8)``.

    Raises:
        argparse.ArgumentTypeError: If the input is empty or contains a non-positive number.

    Example:
        ``targets = _chapters("2,5")``."""
    chapters = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not chapters or any(item <= 0 for item in chapters):
        raise argparse.ArgumentTypeError("targets must be comma-separated positive chapter numbers")
    return chapters


def _variants(value):
    """Parse a comma-separated list of supported diagnostic variants.

    Args:
        value: CLI string containing variant labels such as ``"baseline,gold_guided"``.

    Returns:

        Tuple of labels from the supported set ``baseline``, ``current_only``, and
        ``gold_guided``.

    Raises:
        argparse.ArgumentTypeError: If no labels or an unsupported label is supplied.

    Example:
        ``variants = _variants("baseline,gold_guided")``."""
    allowed = {"baseline", "current_only", "gold_guided"}
    variants = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = set(variants) - allowed
    if not variants or unknown:
        raise argparse.ArgumentTypeError(f"unsupported variants: {sorted(unknown)}")
    return variants


def parse_args(argv=None):
    """Parse extraction diagnostic options.

    Args:
        argv: Optional CLI argument strings; ``None`` reads process arguments.

    Returns:

        Namespace containing manifest, target chapters, repeat count, variants,
        temperature, output, and skip/cleanup flags.

    Example:
        ``args = parse_args(["--targets", "2,5", "--repeats", "2"])``."""
    parser = argparse.ArgumentParser(description="Diagnose MemoryAgent extraction causes")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--targets", type=_chapters, default=DEFAULT_TARGETS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--variants", type=_variants, default=("baseline", "current_only", "gold_guided"))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output", default="")
    parser.add_argument("--skip-inventory-probe", action="store_true")
    parser.add_argument("--skip-orchestrator", action="store_true")
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="delete only the newly-created diagnostic Neo4j tenants after completion",
    )
    return parser.parse_args(argv)


async def diagnose(args):
    """Run the inventory probe and/or orchestrator variant comparison.

    Args:
        args: Parsed CLI namespace with the fields returned by ``parse_args``.

    Returns:

        Exit status ``0`` after writing the diagnostic report.

    Raises:
        RuntimeError: If the configured API key is unavailable.
        ValueError: If the repeat count is not positive.

    Example:
        ``code = await diagnose(parse_args(["--skip-orchestrator"]))``."""
    if not config.DEEPSEEK_API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY is not configured")
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")
    manifest = CorpusManifest.load(args.manifest)
    output = (
        Path(args.output).resolve()
        if args.output
        else (ROOT / "evaluation" / "reports" / f"{manifest.corpus_id}-extraction-diagnostic.json")
    )
    started = time.perf_counter()
    report = {
        "schema_version": 1,
        "status": "running",
        "corpus": manifest.to_dict(),
        "targets": list(args.targets),
        "data_retention": "cleanup" if args.cleanup else "retained",
    }
    write_audit_report(report, output)

    if not args.skip_inventory_probe:
        print("[diagnostic] inventory probe started", flush=True)
        report["inventory_probe"] = await InventoryProbe(
            manifest,
            temperature=args.temperature,
        ).run(targets=args.targets, repeats=args.repeats)
        write_audit_report(report, output)
        print("[diagnostic] inventory probe completed", flush=True)

    variants = {}
    if not args.skip_orchestrator:
        print(f"[diagnostic] orchestrator variants started: {list(args.variants)}", flush=True)
        shared_memory = MemorySystem(embedder=DeterministicSmokeEmbedder())
        try:
            tasks = []
            for variant in args.variants:
                variant_output = output.with_name(f"{output.stem}-{variant}{output.suffix}")
                tasks.append(run_orchestrator_variant(
                    manifest,
                    variant=variant,
                    targets=args.targets,
                    temperature=args.temperature,
                    output_path=variant_output,
                    retain_data=not args.cleanup,
                    memory=shared_memory,
                ))
            payloads = await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            shared_memory.close()
        for variant, payload in zip(args.variants, payloads):
            if isinstance(payload, Exception):
                variants[variant] = {
                    "status": "failed",
                    "error": f"{type(payload).__name__}: {str(payload)[:2000]}",
                }
            else:
                variants[variant] = payload
        report["variants"] = variants
        successful = {key: value for key, value in variants.items() if "aggregate" in value}
        report["variant_summary"] = summarize_variants(successful)

    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    report["status"] = "completed"
    write_audit_report(report, output)
    print(f"[diagnostic] completed report={output}", flush=True)
    return 0


def main(argv=None):
    """Run the diagnostic CLI and exit with its status code.

    Args:
        argv: Optional command-line argument strings; ``None`` uses ``sys.argv``. The CLI accepts ``--targets``, ``--repeats``, and the two skip flags.

    Returns:

        Does not return normally; raises ``SystemExit`` with the diagnostic status.

    Example:
        ``main(["--targets", "2,5", "--repeats", "2", "--skip-inventory-probe", "--skip-orchestrator"])`` parses two target chapters, writes the completed report without starting either model-backed run, and exits with status 0."""
    raise SystemExit(asyncio.run(diagnose(parse_args(argv))))


if __name__ == "__main__":
    main()
