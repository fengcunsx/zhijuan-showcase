"""Stable JSON and concise Markdown projections for evaluation reports."""

from __future__ import annotations

import json
from pathlib import Path


class EvaluationReporter:
    """Write an evaluation report as stable JSON and readable Markdown files.

    The JSON form is sorted and preserves Unicode. The Markdown form highlights
    the overall decision and lists evaluator findings in a table.

    Example:
        ``paths = EvaluationReporter.write(report, Path("evaluation/reports"), stem="pre_commit-run-1")``
        returns paths to ``pre_commit-run-1.json`` and
        ``pre_commit-run-1.md``."""

    @staticmethod
    def write(report, output_dir, *, stem: str | None = None):
        """Serialize one report to JSON and Markdown under the output directory.

        Args:
            report: Evaluation report object exposing ``phase.value``, ``run_id``,
            and ``to_dict()``. For example, a pre-commit report for
            ``run-1`` whose payload contains a passing finding.
            output_dir: Destination directory, such as; e.g. ``output_dir=Path("evaluation/reports/tcjbf")``.
            ``Path("evaluation/reports")``.
            stem: Optional safe filename stem. For example,; e.g. ``stem="林越"``.
            ``"pre_commit-run-1"``; when omitted, phase and run ID form it.

        Returns:
            Mapping ``{"json": absolute_path, "markdown": absolute_path}``,
            such as paths ending in ``pre_commit-run-1.json`` and
            ``pre_commit-run-1.md``.

        Raises:
            ValueError: If the selected stem contains characters outside
            alphanumeric, hyphen, underscore, and period.
            OSError: If either file cannot be written or its temporary sibling
            cannot replace the destination.

        Example:
            ``paths = EvaluationReporter.write(report, Path("evaluation/reports"), stem="pre_commit-run-1")``
            returns both durable report paths for that run."""
        root = Path(output_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        safe_stem = stem or f"{report.phase.value}-{report.run_id}"
        if not safe_stem or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for char in safe_stem):
            raise ValueError("report stem contains unsafe characters")
        payload = report.to_dict()
        json_path = root / f"{safe_stem}.json"
        md_path = root / f"{safe_stem}.md"
        _atomic_text(json_path, json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        _atomic_text(md_path, _markdown(payload))
        return {"json": str(json_path), "markdown": str(md_path)}


def _atomic_text(path: Path, content: str) -> None:
    """Write report text to a sibling temporary file, then replace the destination.

    Args:
        path: Final report path, such as; e.g. ``path=Path("novels/tcjbf")``.
        ``Path("evaluation/reports/pre_commit-run-1.md")``.
        content: Complete UTF-8 Markdown or JSON text, such as; e.g. ``content="林越在雨夜找到旧钥匙，决定返回旧城。"``.
        ``"# Evaluation — pre_commit
        "``.

    Returns:
        ``None`` after the temporary file replaces the final path. If writing
        fails first, the existing destination is not replaced.

    Raises:
        OSError: If writing the temporary file or replacing the destination fails.

    Example:
        ``_atomic_text(Path("evaluation/reports/pre_commit-run-1.md"), "# Evaluation
        ")``
        publishes the completed Markdown projection."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _markdown(payload) -> str:
    """Render the report payload as a Markdown heading and findings table.

    Args:
        payload: Mapping with ``phase``, ``run_id``, ``decision``, and finding
        records containing evaluator ID, dimension, status, required flag,
        and message. For example, a passing ``pre_commit`` report for
        ``run-1`` with one ``coverage`` finding.

    Returns:
        Markdown string with report heading, run and decision lines, and a
        table. A finding with message ``"All checks passed"`` appears as a row
        under the Evaluator/Dimension/Status/Required/Message headings.

    Example:
        ``text = _markdown(report.to_dict())`` produces the Markdown file written
        by ``EvaluationReporter.write``."""
    lines = [
        f"# Evaluation — {payload['phase']}",
        "",
        f"- Run: `{payload['run_id']}`",
        f"- Decision: **{payload['decision'].upper()}**",
        "",
        "| Evaluator | Dimension | Status | Required | Message |",
        "|---|---|---|---:|---|",
    ]
    for finding in payload["findings"]:
        message = str(finding.get("message", "")).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {finding['evaluator_id']} | {finding['dimension']} | "
            f"{finding['status']} | {finding['required']} | {message} |"
        )
    lines.append("")
    return "\n".join(lines)
