"""Validation and reporting entry point for the Memory Edit gold corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.edit_gold import EditGoldManifest
from evaluation.edit_runner import aggregate_edit_reports, validate_gold_case


DEFAULT_MANIFEST = Path(__file__).resolve().parent / "fixtures" / "edit" / "tcjbf-edit-v1.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for validating and inspecting edit gold.

    Args:
        None; options are parsed by the caller.

    Returns:
        ``ArgumentParser`` with ``--manifest`` defaulting to the checked-in tcjbf manifest, repeatable ``--case``, optional ``--output``, and ``--deterministic`` gold self-check mode.

    Example:
        ``build_parser().parse_args(["--case", "property-split-employment-slot-ch8", "--deterministic"])`` selects the chapter-8 林弦 case and enables its no-database/no-model self-check."""
    parser = argparse.ArgumentParser(description="Validate or inspect Memory Edit gold")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--case", action="append", dest="case_ids")
    parser.add_argument("--output", help="optional JSON validation report")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="run gold plan/state self-checks without a database or model",
    )
    return parser


def main(argv=None) -> int:
    """Validate selected cases and emit a JSON report, optionally running deterministic gold self-checks.

    Args:
        argv: Optional CLI argument list excluding executable name; ``None`` makes argparse use process arguments.

    Returns:
        Exit code 0 when manifest/case validation succeeds and, if requested, deterministic checks pass; 1 when deterministic reports fail. Without deterministic mode, a validated manifest returns 0.

    Raises:
        ValueError: A requested case ID is absent from the manifest; no report is emitted for that invalid selection.

    Example:
        ``main(["--case", "property-split-employment-slot-ch8", "--deterministic"])`` validates the chapter-8 case contract and returns 0 when its gold plan/state self-check passes."""
    args = build_parser().parse_args(argv)
    manifest = EditGoldManifest.load(args.manifest)
    selected = set(args.case_ids or manifest.case_ids)
    unknown = sorted(selected - set(manifest.case_ids))
    if unknown:
        raise ValueError(f"unknown edit cases: {unknown}")
    cases = [case for case in manifest.cases() if case.case_id in selected]
    payload = {
        "status": "validated",
        "manifest": manifest.to_dict(),
        "cases": [
            {
                "case_id": case.case_id,
                "title": case.title,
                "through_chapter": case.through_chapter,
                "corruption_kind": case.corruption["kind"],
                "correction_type": case.request["correction_type"],
                "case_digest": case.case_digest,
                "authority": [dict(item) for item in case.authority],
                "expected_state_checks": sorted(case.expected["state"]),
            }
            for case in cases
        ],
    }
    if args.deterministic:
        payload["deterministic"] = aggregate_edit_reports(
            validate_gold_case(case) for case in cases
        )
        if payload["deterministic"]["decision"] != "pass":
            payload["status"] = "failed"
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        path = Path(args.output).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(path)
    print(encoded)
    return 0 if payload["status"] == "validated" else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
