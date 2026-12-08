"""Accept an author's explicit finding for an Inline effect already reported to an Agent."""

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Protocol

from agent.tools import ToolResult
from durable_control.caller.decisions import DecidableObligation, ObligationBinding
from durable_control.model.enums import ReconciliationReason, ReconciliationResolutionKind
from durable_control.model.evidence import canonical_json, digest_of
from durable_control.model.human_decision import DecisionDelivery, DecisionKind, DecisionOutcome, DecisionResult, HumanAnswer
from main_agent.continuation_models import ExecutionRecord, ExecutionState
from main_agent.durable_v2.effect_decisions import EffectDecisionRefused
from main_agent.persistence.primitives import RevisionConflict
from main_agent.run_human_view import HumanEffectView, project_reconciliation


class InlineEffectRecords(Protocol):
    """Own the Inline effect state and its version-checked reconciliation transition."""

    def get(self, execution_id: str) -> ExecutionRecord: ...
    def unfinished_in_session(self, session_id: str) -> tuple[ExecutionRecord, ...]: ...
    def reconcile(self, execution_id: str, *, effect_confirmed: bool | None,
                  outcome: Mapping | None = None,
                  expected_version: int | None = None) -> ExecutionRecord: ...


def open_inline_effects(journal: InlineEffectRecords, session_id: str) -> tuple[ExecutionRecord, ...]:
    """List effects handed to the Agent, excluding old checkpoint-owned decisions."""
    return tuple(record for record in journal.unfinished_in_session(session_id)
                 if record.state == ExecutionState.UNCERTAIN and record.outcome.get("agent_review") is True)


def describe_inline_effect(record: ExecutionRecord) -> HumanEffectView:
    """Describe a persisted Inline call using the same safe projection as a child Tool."""
    receipt = record.outcome.get("effect_contract", {}).get("prepared_tool", {})
    occurrence = SimpleNamespace(reconciliation_id=record.execution_id, run_id=record.run_id,
                                 state="OPEN", reason="INLINE_AGENT_REVIEW")
    run = SimpleNamespace(kind="TOOL", input_json={"prepared_tool": receipt})
    return project_reconciliation(occurrence, run=run, inline_target={"tool_call_id": record.tool_call_id})


def inline_obligation(record: ExecutionRecord) -> DecidableObligation:
    """Expose the optional host decision using the Inline execution's immutable identity."""
    view = describe_inline_effect(record)
    target = canonical_json(dict(view.target))
    return DecidableObligation(
        ObligationBinding(record.execution_id, f"reconcile:{record.execution_id}", record.session_id,
                          record.run_id, target, digest_of(target), ReconciliationReason.UNSAFE_EFFECT_UNKNOWN,
                          False, True),
        False, view.goal,
    )


def answer_inline_effect(journal: InlineEffectRecords, record: ExecutionRecord, *,
                         session_id: str, principal_id: str, expected_principal: str,
                         answer: HumanAnswer) -> DecisionResult:
    """Persist an authorized assertion on the exact effect without replaying the Tool.

    Args:
        journal: Host effect store that owns the CAS transition.
        record: Fixed identity of the effect selected by the author.
        session_id: Current host Session, checked against the record owner.
        principal_id: Authenticated authority that supplied the decision.
        expected_principal: Principal persisted on the session.
        answer: User finding with a factual outcome.

    Returns:
        Applied or replayed decision. A partial observation leaves the effect open.

    Raises:
        EffectDecisionRefused: The caller, answer, or previously recorded state
            does not permit this decision.
    """
    if (record.session_id != session_id or principal_id != expected_principal
            or record.outcome.get("agent_review") is not True or answer.kind != DecisionKind.RESOLVE):
        raise EffectDecisionRefused("这条记录不接受当前会话提交的核验结果。")
    finding = answer.payload() | {"principal_id": principal_id, "provenance": "human_assertion"}
    if record.outcome.get("human_finding") == finding:
        return DecisionResult(record.execution_id, DecisionOutcome.APPLIED, DecisionDelivery.REPLAYED)
    if record.state != ExecutionState.UNCERTAIN:
        raise EffectDecisionRefused("这条记录已有核验结果，请刷新后查看。")
    states = {
        ReconciliationResolutionKind.EFFECT_OCCURRED: True,
        ReconciliationResolutionKind.EFFECT_NOT_OCCURRED: False,
        ReconciliationResolutionKind.EFFECT_COMPENSATED: False,
        ReconciliationResolutionKind.EFFECT_PARTIAL: None,
    }
    resolution = answer.resolution_kind
    if resolution is None or resolution not in states:
        raise EffectDecisionRefused("请选择与工具写入相关的核验结果。")
    confirmed = states[resolution]
    outcome = {"human_finding": finding}
    if confirmed is not None:
        outcome["tool_result"] = ToolResult(
            status="success" if confirmed else "failed",
            message="已记录作者核验结论，原工具输出不可用。",
            data={"effect_confirmed": confirmed, "original_result_available": False},
        ).to_durable_dict()
    try:
        journal.reconcile(record.execution_id, effect_confirmed=confirmed, outcome=outcome,
                          expected_version=record.version)
    except RevisionConflict as error:
        if journal.get(record.execution_id).outcome.get("human_finding") == finding:
            return DecisionResult(record.execution_id, DecisionOutcome.APPLIED, DecisionDelivery.REPLAYED)
        raise EffectDecisionRefused("这条记录在核验期间已更新，请刷新后查看。") from error
    return DecisionResult(record.execution_id, DecisionOutcome.APPLIED, DecisionDelivery.FIRST)
