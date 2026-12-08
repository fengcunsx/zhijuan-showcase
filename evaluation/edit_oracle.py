"""Deterministic plan and post-apply oracles for Memory Edit gold cases."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from typing import Any, Mapping

from evaluation.edit_gold import EditGoldCase


def _plain(value: Any) -> Any:
    """Recursively copy dataclasses and containers into plain Python values.

    Args:
        value: Dataclass, mapping, list, tuple, or scalar. Mapping keys become strings; nested dataclasses are converted by ``asdict``.

    Returns:
        Plain Python structure; tuples and lists both become lists, scalar values pass through.

    Example:
        Converting a stored chapter-8 ``EntityUpdated`` dataclass yields ordinary nested dict/list values before plan/state comparison."""
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Mapping):
        return {str(key): _plain(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(child) for child in value]
    return value


def _replace_uids(value: Any, uid_to_symbol: Mapping[str, str]) -> Any:
    """Recursively replace exact known runtime UID strings with gold symbol markers.

    Args:
        value: Nested mapping/list/tuple/scalar to normalize.
        uid_to_symbol: Reverse map from resolved graph UID to the case's symbol name.

    Returns:
        New nested mappings/lists; a matching string becomes ``{"$symbol": symbol}``, unknown strings/scalars remain unchanged, tuples become lists.

    Example:
        In the chapter-8 case, a property UID becomes ``{"$symbol": "property.lin_xian.employment"}`` for UID-independent comparison."""
    if isinstance(value, Mapping):
        return {
            str(key): _replace_uids(child, uid_to_symbol)
            for key, child in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_replace_uids(child, uid_to_symbol) for child in value]
    if isinstance(value, str) and value in uid_to_symbol:
        return {"$symbol": uid_to_symbol[value]}
    return value


def _contains(actual: Any, expected: Any) -> bool:
    """Compare a partial expected structure against actual values recursively.

    Args:
        actual: Observed value from a normalized operation or state check.
        expected: Scalar requiring equality, mapping requiring expected key/value subsets, or list requiring each expected item to match some actual item.

    Returns:
        Boolean. Mapping extras are allowed. A non-empty expected list is a subset test; an empty expected list only matches an empty actual list.

    Example:
        Expected ``["设计师"]`` matches an actual list containing the value, while expected ``[]`` does not match a non-empty actual list."""

    if isinstance(expected, Mapping):
        return isinstance(actual, Mapping) and all(
            key in actual and _contains(actual[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return isinstance(actual, list) and (
            not actual if not expected else all(
            any(_contains(candidate, item) for candidate in actual)
            for item in expected
            )
        )
    return actual == expected


def normalize_operation(operation: Any, resolved_symbols: Mapping[str, str]) -> dict:
    """Normalize one correction operation and reverse-bind its runtime target/argument UIDs.

    Args:
        operation: Operation mapping/dataclass with fields such as op, target UID, chapter coordinates, arguments, before/after, and optional replacement records.
        resolved_symbols: Case symbol-to-runtime-UID map, inverted only for non-empty UIDs.

    Returns:
        Mapping of op, symbolic target, origin/effective/reveal chapters, normalized arguments, before, and after. Target is inferred from operation-specific argument keys if absent. For ``entity.update``, object-form ``add_aliases`` entries normalize to names.

    Example:
        A chapter-3 ``entity.update`` for 赵英珺 returns its symbolic target and UID arguments bound to gold names."""
    payload = _plain(operation)
    uid_to_symbol = {uid: symbol for symbol, uid in resolved_symbols.items() if uid}
    target_uid = str(payload.get("target_uid", ""))
    op = str(payload.get("op", ""))
    arguments = payload.get("arguments", {})
    if not target_uid and isinstance(arguments, Mapping):
        if op.startswith("property."):
            target_uid = str(arguments.get("property_uid", ""))
        elif op == "fact.add":
            target_uid = str(arguments.get("source_uid", ""))
        elif op.startswith("fact."):
            target_uid = str(arguments.get("fact_uid", ""))
        elif op.startswith("alias."):
            target_uid = str(arguments.get("entity_uid", ""))
        else:
            target_uid = str(arguments.get("uid", ""))
    normalized_arguments = _replace_uids(
        payload.get("arguments", {}), uid_to_symbol
    )
    if op == "entity.update" and isinstance(normalized_arguments, Mapping):
        aliases = normalized_arguments.get("add_aliases")
        if isinstance(aliases, list):
            normalized_arguments = dict(normalized_arguments)
            normalized_arguments["add_aliases"] = [
                item.get("name")
                if isinstance(item, Mapping) and item.get("name")
                else item
                for item in aliases
            ]
    normalized = {
        "op": op,
        "target": uid_to_symbol.get(target_uid, target_uid),
        "origin_chapter": payload.get("origin_chapter"),
        "effective_chapter": payload.get("effective_chapter"),
        "reveal_chapter": payload.get("reveal_chapter"),
        "arguments": normalized_arguments,
        "before": _replace_uids(payload.get("before", {}), uid_to_symbol),
        "after": _replace_uids(payload.get("after", {}), uid_to_symbol),
    }
    return normalized


def _normalize_semantic_operations(
    raw_operations: list[Any],
    resolved_symbols: Mapping[str, str],
    *,
    include_implicit_projection: bool,
) -> list[dict[str, Any]]:
    """Normalize patch operations and derive projection effects from embedded replacement changes when requested.

    Args:
        raw_operations: Ordered list of patch operation mappings/dataclasses.
        resolved_symbols: Gold symbol-to-runtime-UID map used to normalize operations.
        include_implicit_projection: Derive projection replacements when embedded replacement records or selected event/time/reveal edits target raw changes; explicit replacement coordinates suppress duplicates.

    Returns:
        Ordered normalized operations, followed by coordinate-sorted derived ``projection.replace`` records with empty target/arguments/before/after and a derived marker.

    Example:
        A chapter-28 ``event.update`` with target change IDs implies the matching projection replacement when that gold case permits projection semantics."""

    payloads = [_plain(operation) for operation in raw_operations]
    operations = [
        normalize_operation(payload, resolved_symbols) for payload in payloads
    ]
    explicit_coordinates = {
        (
            operation["origin_chapter"],
            operation["effective_chapter"],
            operation["reveal_chapter"],
        )
        for operation in operations
        if operation["op"] == "projection.replace"
    }
    implicit_coordinates = {
        (
            operation["origin_chapter"],
            operation["effective_chapter"],
            operation["reveal_chapter"],
        )
        for payload, operation in zip(payloads, operations)
        if not operation["op"].startswith("projection.")
        and (
            payload.get("replacement_records")
            or (
                operation["op"] in {
                    "event.update", "edge.set_time", "property.set_reveal",
                }
                and payload.get("target_change_ids")
            )
        )
    }
    coordinates_to_add = (
        implicit_coordinates - explicit_coordinates
        if include_implicit_projection else set()
    )
    for origin_chapter, effective_chapter, reveal_chapter in sorted(
        coordinates_to_add,
        key=lambda item: tuple(-1 if value is None else value for value in item),
    ):
        operations.append({
            "op": "projection.replace",
            "target": "",
            "origin_chapter": origin_chapter,
            "effective_chapter": effective_chapter,
            "reveal_chapter": reveal_chapter,
            "arguments": {},
            "before": {},
            "after": {},
            "derived_from_op": "embedded_replacement_records",
        })
    return operations


def _operation_matches(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    """Check whether a normalized operation satisfies one gold operation expectation.

    Args:
        actual: Normalized operation mapping.
        expected: Gold mapping with allowed operations and optional target/coordinates/partial argument, before, and after assertions.

    Returns:
        True only when op is allowed, every specified coordinate/target equals, and every specified nested subset matches.

    Example:
        The chapter-19 parent-edge expectation only matches when the normalized operation has the authorized relation and bound 许云/女儿 endpoints."""
    if actual.get("op") not in expected.get("allowed_ops", ()):
        return False
    for key in ("target", "origin_chapter", "effective_chapter", "reveal_chapter"):
        if key in expected and actual.get(key) != expected.get(key):
            return False
    for source, expectation in (
        ("arguments", expected.get("arguments_contains")),
        ("before", expected.get("before_contains")),
        ("after", expected.get("after_contains")),
    ):
        if expectation is not None and not _contains(actual.get(source, {}), expectation):
            return False
    return True


class EditPlanComparator:
    """Compare semantic gold operation expectations without runtime UIDs in the fixture.

    Args:
        None; comparison is a static method.

    Returns:
        Stateless namespace for building operation-level comparison reports.

    Example:
        It checks the chapter-8 split-slot case's property deletion and surviving-slot update against the live patch."""

    @staticmethod
    def compare(
        case: EditGoldCase,
        patch: Any,
        resolved_symbols: Mapping[str, str],
    ) -> dict[str, Any]:
        """Compare normalized patch operations with expected operations and extra-operation policy.

        Args:
            case: Validated gold case declaring expected operations and extra policy.
            patch: Mapping/dataclass with an ``operations`` sequence.
            resolved_symbols: Gold symbol-to-fixture UID map for normalizing actual operation targets.

        Returns:
            Mapping with decision, matches, missing/unexpected/permitted extras, normalized operations, precision, and coverage. Matching is one-to-one; extras pass only if globally enabled or listed in ``allowed_extra_ops``.

        Example:
            The split-slot case requires deletion of ``职位`` plus update of the existing ``职业`` slot; a missing delete fails and appears in ``missing``."""
        patch_payload = _plain(patch)
        expected = list(case.expected["plan"]["operations"])
        operations = _normalize_semantic_operations(
            list(patch_payload.get("operations", ())),
            resolved_symbols,
            include_implicit_projection=any(
                "projection.replace" in expectation.get("allowed_ops", ())
                for expectation in expected
            ),
        )
        unmatched = set(range(len(operations)))
        matches = []
        missing = []
        for expected_index, expectation in enumerate(expected):
            actual_index = next((
                index for index in sorted(unmatched)
                if _operation_matches(operations[index], expectation)
            ), None)
            if actual_index is None:
                missing.append({"index": expected_index, "expected": dict(expectation)})
                continue
            unmatched.remove(actual_index)
            matches.append({
                "expected_index": expected_index,
                "actual_index": actual_index,
            })
        allow_extra = bool(case.expected["plan"].get("allow_extra_operations", False))
        allowed_extra_ops = set(case.expected["plan"].get("allowed_extra_ops", ()))
        permitted_extra = [
            operations[index] for index in sorted(unmatched)
            if allow_extra or operations[index].get("op") in allowed_extra_ops
        ]
        unexpected = [
            operations[index] for index in sorted(unmatched)
            if not allow_extra and operations[index].get("op") not in allowed_extra_ops
        ]
        ok = not missing and not unexpected
        return {
            "ok": ok,
            "decision": "pass" if ok else "fail",
            "matched": matches,
            "missing": missing,
            "unexpected": unexpected,
            "permitted_extra": permitted_extra,
            "normalized_operations": operations,
            "operation_precision": (
                len(matches) / len(operations) if operations else 0.0
            ),
            "operation_coverage": len(matches) / len(expected),
        }


class EditStateOracle:
    """Compare executor observations with each case's enumerated post-repair expectations.

    Args:
        None; evaluation is a static method.

    Returns:
        Stateless namespace for creating named state checks and failures.

    Example:
        It verifies the split-slot case retains chapter-7 ``设计师`` and the existing property UID while removing the erroneous slot."""

    @staticmethod
    def evaluate(case: EditGoldCase, observations: Mapping[str, Any]) -> dict[str, Any]:
        """Check every expected state field and any forbidden-value absence assertion.

        Args:
            case: Validated case whose ``expected.state`` enumerates checks.
            observations: Actual graph/workspace mapping returned by the adapter/live runner.

        Returns:
            Mapping with overall decision, one named expected/actual check per field, and failed field names. Ordinary fields use recursive subset matching; ``forbidden_values`` must be present and disjoint from the expected forbidden set.

        Example:
            Chapter-8 observations pass when 林弦's old/new point-in-time values use one stable property UID and the split slot is absent."""
        expected = _plain(case.expected["state"])
        actual = _plain(observations)
        failures = []
        checks = []
        for key, expected_value in expected.items():
            present = key in actual
            actual_value = actual.get(key)
            if key == "forbidden_values":
                forbidden = set(expected_value or ())
                observed = set(actual_value or ()) if present else set()
                ok = present and not (forbidden & observed)
            else:
                ok = present and _contains(actual_value, expected_value)
            checks.append({
                "name": key,
                "ok": ok,
                "expected": expected_value,
                "actual": actual_value,
            })
            if not ok:
                failures.append(key)
        return {
            "ok": not failures,
            "decision": "pass" if not failures else "fail",
            "checks": checks,
            "failures": failures,
        }


def _bounded(value: Any, *, max_chars: int) -> tuple[Any, bool]:
    """Return a plain trace value within the JSON cap or a truncated JSON preview.

    Args:
        value: Trace value first converted recursively to plain Python data.
        max_chars: Maximum encoded JSON character count.

    Returns:
        Pair of plain value/preview and a boolean truncation flag. Oversize data becomes ``{"truncated_json": prefix}``; encoding uses sorted Unicode JSON with ``default=str``.

    Example:
        Oversize planner model turns are reduced to a 50,000-character prefix and set the projected trace truncation flag."""
    value = _plain(value)
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    if len(encoded) <= max_chars:
        return value, False
    return {"truncated_json": encoded[:max_chars]}, True


def project_agent_trace(result: Any) -> dict[str, Any]:
    """Project a bounded trace that separates model proposals from dispatched tools.

    Args:
        result: AgentResult-like object exposing status, answer, usage, error, and output; absent output fields default to empty/zero.

    Returns:
        Mapping with run/invocation IDs, status, iteration/model-call counts, usage, answer capped at 6,000 characters, model turns and actual tool calls each capped at 50,000 JSON characters, truncation flags, and optional error code/message/phase. Tool records are not inferred from graph state.

    Example:
        A real chapter-28 MemoryEditAgent report preserves model-proposed operations separately from AgentRunner-dispatched Tool calls and their runtime/domain statuses."""

    output = dict(getattr(result, "output", {}) or {})
    model_turns, model_cut = _bounded(output.get("model_turns", ()), max_chars=50000)
    tool_calls, tool_cut = _bounded(output.get("tool_calls", ()), max_chars=50000)
    answer = str(getattr(result, "answer", "") or "")
    error = getattr(result, "error", None)
    usage = getattr(result, "usage", None)
    return {
        "run_id": str(output.get("run_id", "")),
        "invocation_id": str(output.get("invocation_id", "")),
        "status": str(getattr(result, "status", "")),
        "iterations": int(getattr(result, "iterations", 0) or 0),
        "model_calls": int(output.get("model_calls", 0) or 0),
        "usage": usage.to_dict() if hasattr(usage, "to_dict") else _plain(usage or {}),
        "answer": answer[:6000],
        "answer_truncated": len(answer) > 6000,
        "model_turns": model_turns,
        "tool_calls": tool_calls,
        "trace_truncated": model_cut or tool_cut,
        "error": (
            {
                "code": str(getattr(error, "code", "")),
                "message": str(getattr(error, "message", ""))[:1000],
                "phase": str(getattr(error, "phase", "")),
            }
            if error is not None else None
        ),
    }
