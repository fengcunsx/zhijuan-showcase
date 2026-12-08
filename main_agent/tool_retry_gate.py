"""Check earlier tool effects against a newly authorized write."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any, Protocol

from agent.tool_effects import ToolEffectKind, VerificationState
from agent.tools import PreparedToolCall, ToolResult
from durable_control.model.enums import ReconciliationState, ReconciliationTargetKind, RunKind
from durable_control.model.reconciliation import Reconciliation
from durable_control.model.run import Run
from main_agent.continuation_models import ExecutionRecord, ExecutionState
from main_agent.persistence.primitives import RevisionConflict
from main_agent.tool_effect_results import restore_verified_result


class RetryEffectJournal(Protocol):
    """Read earlier inline effects and close them only after trusted verification."""

    def unfinished_in_session(self, session_id: str) -> tuple[ExecutionRecord, ...]: ...

    def reconcile(self, execution_id: str, *, effect_confirmed: bool | None,
                  outcome: Mapping[str, Any] | None = None,
                  expected_version: int | None = None) -> ExecutionRecord: ...


class DurableRetryEffects(Protocol):
    """Read the fixed Run input associated with a durable effect obligation."""

    def reconciliations_of_session(self, session_id: str) -> tuple[Reconciliation, ...]: ...

    def find(self, run_id: str) -> Run | None: ...


class ToolRetryGate:
    """Allow independent work while an earlier write's effect is unresolved."""

    def __init__(self, inline: RetryEffectJournal, durable: DurableRetryEffects | None = None):
        self._inline = inline
        self._durable = durable

    def check(self, prepared: PreparedToolCall, *, session_id: str,
              durable_run_id: str | None = None) -> ToolResult | None:
        """Return an earlier verified result or a denial before the new handler runs.

        Args:
            prepared: An authorized, normalized call with an assessed target.
            session_id: Owning host Session, including for delegated Agents.
            durable_run_id: Current child Run, to exclude its own obligation.

        Returns:
            ``None`` when prior effects allow execution. A denial includes the
            original effect identity so the Agent can locate the affected call.
        """
        if prepared.assessment.effects <= {"read", "instruction"}:
            return None
        for record in self._inline.unfinished_in_session(session_id):
            if (record.run_id, record.tool_call_id) == (prepared.context.run_id, prepared.context.tool_call_id):
                continue
            contract = record.outcome.get("effect_contract", {})
            receipt = contract.get("prepared_tool", {})
            if not _same_target(prepared, receipt):
                continue
            cleared, result = self._verify_earlier(prepared, record, contract, receipt)
            if result is not None:
                return result
            if not cleared:
                return _blocked(prepared, record.execution_id, record.run_id, record.tool_call_id)
        if self._durable is None:
            return None
        for occurrence in self._durable.reconciliations_of_session(session_id):
            if (occurrence.state != ReconciliationState.OPEN or occurrence.run_id == durable_run_id
                    or occurrence.target_kind != ReconciliationTargetKind.TOOL_EFFECT):
                continue
            run = self._durable.find(occurrence.run_id)
            if run is None or run.kind != RunKind.TOOL:
                continue
            receipt = json.loads(run.input_json).get("prepared_tool", {})
            if _same_target(prepared, receipt):
                return _blocked(prepared, occurrence.reconciliation_id, occurrence.run_id,
                                receipt.get("context", {}).get("tool_call_id"))
        return None

    def _verify_earlier(self, prepared: PreparedToolCall, record: ExecutionRecord,
                        contract: Mapping[str, Any], receipt: Mapping[str, Any]) -> tuple[bool, ToolResult | None]:
        verifier = prepared.binding.effect_verifier
        if (record.state != ExecutionState.UNCERTAIN or verifier is None
                or contract.get("version") != 1 or contract.get("kind") != ToolEffectKind.QUERYABLE
                or receipt.get("capability_id") != prepared.binding.capability_id):
            return False, None
        try:
            finding = verifier.verify(contract["verify"])
        except Exception:
            return False, None
        if finding.state == VerificationState.UNKNOWN:
            return False, None
        done = finding.state == VerificationState.DONE
        if not done and finding.state != VerificationState.NOT_DONE:
            return False, None
        try:
            result = restore_verified_result(finding.result, prepared.assessment) if done else ToolResult(
                status="failed", error_code="previous_effect_not_applied", message="已核实原调用没有生效。",
                assessment=prepared.assessment,
            )
            self._inline.reconcile(record.execution_id, effect_confirmed=done, expected_version=record.version,
                                   outcome={"verification": finding.state.value, "tool_result": result.to_durable_dict()})
        except (KeyError, ValueError, RevisionConflict):
            return False, None
        return True, result if done and receipt.get("arguments_digest") == prepared.arguments_digest else None


def _same_target(prepared: PreparedToolCall, receipt: Mapping[str, Any]) -> bool:
    previous = receipt.get("assessment", {}).get("resolved_resources", ())
    if previous and prepared.assessment.resolved_resources:
        return bool(_resources(previous) & _resources(prepared.assessment.resolved_resources))
    # Without a resource identity, scope the unresolved operation to this capability.
    return receipt.get("capability_id") == prepared.binding.capability_id


def _resources(values: Iterable[Any]) -> set[str]:
    return {value.removesuffix("#write").removesuffix("#read") for value in values if isinstance(value, str)}


def _blocked(prepared: PreparedToolCall, effect_id: str, run_id: str, call_id: str | None) -> ToolResult:
    return ToolResult(
        status="denied", error_code="tool_retry_blocked", assessment=prepared.assessment,
        message="这次写入的目标还有一项中断的操作待核验。请先核实原操作，或报告仍需人工核对。",
        data={"effect_id": effect_id, "run_id": run_id, "tool_call_id": call_id},
    )
