"""Normalize untrusted review responses without treating malformed data as approval."""

from collections import Counter
from dataclasses import asdict, dataclass
import json


@dataclass(frozen=True)
class ReviewResponseIssue:
    """A wire-format finding; extra field values never enter host decisions."""

    code: str
    short_id: str = ""
    position: int | None = None
    fields: tuple[str, ...] = ()

    def record(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class NormalizedReviewResponse:
    """Valid unique verdicts and diagnostics for everything ignored or missing."""

    verdicts: list[dict]
    issues: list[ReviewResponseIssue]


@dataclass(frozen=True)
class ReviewFallbackSummary:
    """Count negative defaults per check, plus distinct phase/item identities.

    Rechecks and receipt reuse count as checks, not new provider calls. One default
    may have multiple causes, so reason counts need not sum to the total.
    """

    total: int
    unique_items: int
    by_phase: dict[str, int]
    by_reason: dict[str, int]

    def record(self) -> dict:
        return asdict(self)


def normalize_review_response(content: str, phase: str, expected: list[str], *,
                              truncated: bool = False, tool_calls: bool = False) -> NormalizedReviewResponse:
    """Return only usable verdicts; malformed batches become entirely missing.

    No provider field is applied as a text revision. Even a parseable truncated
    prefix contributes no verdicts. Host phase/identity errors remain exceptions.

    Args:
        content: Untrusted assistant JSON text, never an instruction to execute.
        phase: Claims or text, already validated by the owning review controller.
        expected: Unique short IDs of this one physical call.
        truncated: Whether the provider reported length exhaustion.
        tool_calls: Whether the response attempted tool use; no tools are invoked.

    Returns:
        A valid subset in input order and auditable wire-format findings.

    Raises:
        ValueError: The host supplies an unknown phase or duplicate input IDs.
    """
    if phase not in {"text"} or len(set(expected)) != len(expected):
        raise ValueError("invalid host review phase or IDs")
    if truncated or tool_calls:
        code = "truncated" if truncated else "unexpected_tool_calls"
        return _missing_batch(expected, code)
    try:
        value = json.loads(content)
    except (ValueError, TypeError, RecursionError):
        return _missing_batch(expected, "invalid_json")
    if not isinstance(value, dict) or not isinstance(value.get("verdicts"), list):
        return _missing_batch(expected, "missing_verdicts_list")
    issues = _extra_fields(value, {"verdicts"})
    return _normalize_rows(value["verdicts"], phase, expected, issues)


def _missing_batch(expected, code):
    return NormalizedReviewResponse([], [ReviewResponseIssue(code),
        *(ReviewResponseIssue("missing_verdict", key) for key in expected)])


def _extra_fields(value, allowed, short_id="", position=None):
    fields = tuple(sorted(set(value) - allowed))
    return [ReviewResponseIssue("ignored_extra_fields", short_id, position, fields)] if fields else []


def _normalize_rows(rows, phase, expected, issues):
    valid, tainted = {}, set()
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            issues.append(ReviewResponseIssue("invalid_row", position=position))
            continue
        key = row.get("id")
        issues.extend(_extra_fields(row, {"id", "verdict", "reason"},
                                    key if isinstance(key, str) and key in expected else "", position))
        if not isinstance(key, str) or key not in expected:
            issues.append(ReviewResponseIssue("unknown_id", position=position))
            continue
        verdict, reason = _verdict_value(row.get("verdict"), phase), row.get("reason")
        problems = ([] if verdict is not None else ["invalid_verdict"])
        if not isinstance(reason, str) or not reason.strip():
            problems.append("empty_reason")
        if problems:
            issues.extend(ReviewResponseIssue(code, key, position) for code in problems)
            tainted.add(key)
            continue
        normalized = {"id": key, "verdict": verdict, "reason": reason}
        if key in valid:
            conflict = valid[key]["verdict"] != verdict
            issues.append(ReviewResponseIssue("conflicting_duplicate" if conflict else "consistent_duplicate", key, position))
            if conflict:
                tainted.add(key)
        else:
            valid[key] = normalized
    accepted = [valid[key] for key in expected if key in valid and key not in tainted]
    answered = {row["id"] for row in accepted}
    issues.extend(ReviewResponseIssue("missing_verdict", key) for key in expected if key not in answered)
    return NormalizedReviewResponse(accepted, issues)


def _verdict_value(value, phase):
    if not isinstance(value, str):
        return None
    if value in {"unsupported", "overstated"}:
        value = "overstated"
    allowed = {"supported", "inferred", "needs_citation", "overstated"}
    return value if value in allowed else None


def summarize_review_fallbacks(audit: list[dict]) -> ReviewFallbackSummary:
    """Project only host negative-default events; ordinary negative judgments are excluded."""
    phases, causes, unique = Counter(), Counter(), set()
    for event in audit:
        if event.get("operation") not in {"text_review_missing"}:
            continue
        phase = event["operation"].split("_", 1)[0]
        for row in event["verdicts"]:
            phases[phase] += 1
            unique.add((phase, row["id"]))
            causes.update(event["fallback_causes"][row["id"]])
    return ReviewFallbackSummary(sum(phases.values()), len(unique), dict(phases), dict(causes))
