"""Planner/executor report assembly for Memory Edit evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from agent.agent_types import AgentResult
from agent.model import Usage
from evaluation.edit_gold import EditGoldCase
from evaluation.edit_oracle import EditPlanComparator, EditStateOracle, project_agent_trace


@dataclass(frozen=True)
class EditCaseReport:
    """Structured result for one edit-case repeat, keeping plan, state, trace, and execution evidence separate.

    Attributes:
        case_id: Gold case identifier.
        repeat: One-based repeat number.
        decision: ``pass`` only when every required dimension passes.
        plan: Plan-comparison result.
        state: State-oracle result.
        trace: Projected agent status/turn/tool evidence.
        execution: Actual/expected workflow status and phase comparison.

    Args:
        case_id: Gold case ID such as ``property-split-employment-slot-ch8``.
        repeat: Positive repeat number.
        decision: Aggregate decision string.
        plan: Normalized gold-plan comparison mapping.
        state: State-oracle mapping.
        trace: Projected planner trace mapping.
        execution: Workflow result mapping.

    Returns:
        Immutable report whose ``to_dict`` copies each top-level mapping.

    Example:
        A passing chapter-8 report keeps plan/state pass, completed agent trace, and completed workflow in separate sections."""
    case_id: str
    repeat: int
    decision: str
    plan: Mapping[str, Any]
    state: Mapping[str, Any]
    trace: Mapping[str, Any]
    execution: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready copy of the report dimensions.

        Args:
            None; reads the frozen report fields.

        Returns:
            Mapping with case ID, repeat, decision, and copied plan/state/trace/execution mappings; nested values are shallow-copied only.

        Example:
            The split-slot report serializes with its case ID and independent ``plan`` and ``state`` sections."""
        return {
            "case_id": self.case_id,
            "repeat": self.repeat,
            "decision": self.decision,
            "plan": dict(self.plan),
            "state": dict(self.state),
            "trace": dict(self.trace),
            "execution": dict(self.execution),
        }


class EditEvaluationRunner:
    """Expose static evaluation of one Memory Edit result against its gold case.

    Args:
        None; evaluation is a static method.

    Returns:
        Stateless runner namespace for creating ``EditCaseReport`` values.

    Example:
        The chapter-8 case runner compares the deterministic gold patch, actual observations, and agent trace without collapsing their evidence."""

    @staticmethod
    def evaluate(
        case: EditGoldCase,
        *,
        repeat: int,
        agent_result: Any,
        patch: Any,
        resolved_symbols: Mapping[str, str],
        observations: Mapping[str, Any],
        execution: Mapping[str, Any] | None = None,
    ) -> EditCaseReport:
        """Compare one run's agent trace, proposed patch, observed state, and workflow result.

        Args:
            case: Validated gold case declaring expected plan/state/status/optional phase.
            repeat: Positive one-based repeat index.
            agent_result: Agent result accepted by ``project_agent_trace``.
            patch: Proposed MemoryPatch or normalized plan compared against expected operations.
            resolved_symbols: Gold symbol-to-fixture UID map used to bind expected targets.
            observations: Actual state mapping passed to ``EditStateOracle``.
            execution: Optional workflow status/phase and graph/recovery metadata; omitted fields default to expected values in deterministic self-checks.

        Returns:
            ``EditCaseReport``. Decision passes only if agent status is completed and plan, state, and workflow checks all pass; each dimension remains separate.

        Raises:
            ValueError: Repeat number is not positive.

        Example:
            For the chapter-8 case, a completed result, gold patch, matching property history, and ``execution={"status": "completed"}`` yield a passing report."""
        if repeat <= 0:
            raise ValueError("repeat must be positive")
        trace = project_agent_trace(agent_result)
        plan = EditPlanComparator.compare(case, patch, resolved_symbols)
        state = EditStateOracle.evaluate(case, observations)
        execution = dict(execution or {})
        expected_status = str(case.expected.get("workflow_status", "completed"))
        actual_status = str(execution.get("status", expected_status))
        expected_phase = str(case.expected.get("workflow_phase", ""))
        actual_phase = str(execution.get("phase", ""))
        execution_ok = (
            actual_status == expected_status
            and (not expected_phase or actual_phase == expected_phase)
        )
        completed = trace["status"] == "completed"
        decision = "pass" if completed and plan["ok"] and state["ok"] and execution_ok else "fail"
        execution.setdefault("status", actual_status)
        execution["expected_status"] = expected_status
        if expected_phase:
            execution["expected_phase"] = expected_phase
        execution["ok"] = execution_ok
        return EditCaseReport(
            case_id=case.case_id,
            repeat=repeat,
            decision=decision,
            plan=plan,
            state=state,
            trace=trace,
            execution=execution,
        )


def aggregate_edit_reports(reports) -> dict[str, Any]:
    """Aggregate repeated reports into an overall decision and per-case pass rates.

    Args:
        reports: Iterable of ``EditCaseReport`` values, usually one per run/repeat.

    Returns:
        Mapping with requested/passed/failed totals, case-keyed repeat counts/rates/decisions, and serialized reports. Empty input deliberately returns fail with zero counts.

    Example:
        Three split-slot repeats with pass/pass/fail produce overall fail and that case's ``pass_rate=2/3``."""
    reports = list(reports)
    by_case: dict[str, list[EditCaseReport]] = {}
    for report in reports:
        by_case.setdefault(report.case_id, []).append(report)
    cases = {}
    for case_id, items in sorted(by_case.items()):
        passed = sum(item.decision == "pass" for item in items)
        cases[case_id] = {
            "repeats": len(items),
            "passed": passed,
            "failed": len(items) - passed,
            "pass_rate": passed / len(items),
            "decisions": [item.decision for item in items],
        }
    passed = sum(report.decision == "pass" for report in reports)
    return {
        "decision": "pass" if reports and passed == len(reports) else "fail",
        "requested": len(reports),
        "passed": passed,
        "failed": len(reports) - passed,
        "cases": cases,
        "reports": [report.to_dict() for report in reports],
    }


def _bind_symbols(value: Any, resolved_symbols: Mapping[str, str]) -> Any:
    """Recursively replace exact ``{"$symbol": name}`` markers with fixture UIDs.

    Args:
        value: Nested mapping/list/scalar; only a mapping whose sole key is ``$symbol`` is a marker.
        resolved_symbols: Mapping from declared case symbol names to runtime UID strings.

    Returns:
        New mappings/lists with marker objects replaced; scalar values pass through unchanged.

    Raises:
        KeyError: A marker names a symbol missing from ``resolved_symbols``.

    Example:
        The split-slot operation's ``{"property_uid": {"$symbol": "property.lin_xian.employment"}}`` binds to that fixture's resolved property UID."""
    if isinstance(value, Mapping):
        if set(value) == {"$symbol"}:
            return resolved_symbols[str(value["$symbol"])]
        return {
            str(key): _bind_symbols(child, resolved_symbols)
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_bind_symbols(child, resolved_symbols) for child in value]
    return value


def materialize_gold_plan(
    case: EditGoldCase,
    resolved_symbols: Mapping[str, str],
) -> dict[str, Any]:
    """Bind expected gold operations into a normalized plan for deterministic self-validation.

    Args:
        case: Validated gold case with expected operations.
        resolved_symbols: Runtime UID for each declared gold symbol.

    Returns:
        Mapping with an ``operations`` list. Each item has generated ``gold-N`` ID, first allowed operation, origin/effective/reveal chapters, bound arguments/before/after, and target UID when declared. It is oracle input, not a production patch; dynamic ranks, raw change IDs, evidence bundles, and replacement records are absent.

    Example:
        Materializing the split-slot case yields expected ``property.delete`` and ``entity.update`` operations bound to the case's two property UIDs."""

    operations = []
    for index, expected in enumerate(case.expected["plan"]["operations"]):
        operation = {
            "operation_id": f"gold-{index + 1}",
            "op": expected["allowed_ops"][0],
            "origin_chapter": expected["origin_chapter"],
            "effective_chapter": expected["effective_chapter"],
            "reveal_chapter": expected.get("reveal_chapter"),
            "arguments": _bind_symbols(
                expected.get("arguments_contains", {}), resolved_symbols
            ),
            "before": _bind_symbols(
                expected.get("before_contains", {}), resolved_symbols
            ),
            "after": _bind_symbols(
                expected.get("after_contains", {}), resolved_symbols
            ),
        }
        if expected.get("target") is not None:
            operation["target_uid"] = resolved_symbols[expected["target"]]
        operations.append(operation)
    return {"operations": operations}


def expected_observations(case: EditGoldCase) -> dict[str, Any]:
    """Copy expected state for deterministic oracle self-validation, disabling forbidden-value probes.

    Args:
        case: Validated edit case whose ``expected.state`` contains known-good observations.

    Returns:
        Shallow state mapping copy; when present, ``forbidden_values`` becomes an empty list so the expected state does not fail its own absence check.

    Example:
        The split-slot case retains expected chapter-7/8 point-in-time values while clearing its forbidden-values probe for self-check."""
    observations = dict(case.expected["state"])
    if "forbidden_values" in observations:
        observations["forbidden_values"] = []
    return observations


def validate_gold_case(case: EditGoldCase) -> EditCaseReport:
    """Self-check one gold case before database or paid-model calls.

    Args:
        case: Validated case checked against a synthetic completed result, materialized expected plan, and expected observations.

    Returns:
        Repeat-1 ``EditCaseReport`` from deterministic plan/state/trace/workflow checks; fixture UIDs use ``fixture-uid-N`` and no graph is contacted.

    Example:
        ``validate_gold_case(case)`` for ``property-split-employment-slot-ch8`` confirms the checked-in expected contract is internally consistent before a live run."""

    resolved = {
        symbol: f"fixture-uid-{index + 1}"
        for index, symbol in enumerate(case.symbols)
    }
    result = AgentResult(
        status="completed",
        answer="deterministic gold self-check",
        usage=Usage(),
        iterations=0,
        output={
            "run_id": f"gold-self-check-{case.case_id}",
            "invocation_id": f"gold-{case.case_id}",
            "model_calls": 0,
            "model_turns": [],
            "tool_calls": [],
        },
    )
    return EditEvaluationRunner.evaluate(
        case,
        repeat=1,
        agent_result=result,
        patch=materialize_gold_plan(case, resolved),
        resolved_symbols=resolved,
        observations=expected_observations(case),
        execution={
            "status": case.expected.get("workflow_status", "completed"),
            "phase": case.expected.get("workflow_phase", ""),
        },
    )
