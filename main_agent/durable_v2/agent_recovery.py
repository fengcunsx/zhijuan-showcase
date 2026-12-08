"""Keep failed verification visible through the existing Worker failure seal."""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from functools import wraps
from typing import Protocol, runtime_checkable
from agent.agent_types import AgentResult, AgentError
from main_agent.continuation_models import ExecutionRecord
from main_agent.handler_cores.agent_attempt import agent_result_payload

from durable_control.adapters.contract import Failed, OutcomeBody, UncertainEffect
from durable_control.model.enums import ExecutionReason, RetrySafety
from durable_control.model.evidence import canonical_json


@runtime_checkable
class RunToolEffectReader(Protocol):
    """Read unresolved inline effects owned by one Agent Run."""

    def unfinished_run_tool_effects(self, session_id: str, run_id: str) -> tuple[ExecutionRecord, ...]: ...


@dataclass(frozen=True, slots=True)
class MainAgentRecoveryFailure:
    """MainAgent failure plus an effect obligation retained during recovery.

    ``AgentResult`` carries the typed business cause that the turn and UI can
    explain.  Recovery additionally keeps the existing durable uncertain-effect
    obligation because a crashed source attempt may have performed a write
    before its journal/checkpoint became unreadable.  This wrapper is consumed
    only by ``MainAgentAdapter``; the shared recovery guard and other adapter
    kinds keep their existing fallback behavior.

    Args:
        result: Structured MainAgent failure, including a stable error code.
        uncertain_effect: Durable obligation requiring verification before a
            future retry.
    """

    result: AgentResult
    uncertain_effect: UncertainEffect


def checkpoint_tool_view_failure(
    context, *, cause_type: str, runner: object, journal_enabled: bool,
) -> AgentResult | MainAgentRecoveryFailure:
    """Project an incompatible MainAgent checkpoint without hiding its cause.

    Ordinary continuation stops before dispatch. During a recovery retry, the
    trusted Tool journal determines whether any prior inline effect is open.
    Missing or unreadable recovery evidence retains the conservative fallback.

    Args:
        context: Claimed durable execution context carrying run and source
            attempt identity.
        cause_type: Exception class name recorded in the safe AgentError.
        runner: Coordinator, optionally exposing the exact Run's effects.
        journal_enabled: Whether this Worker uses durable incremental journaling.

    Returns:
        An ``AgentResult`` for ordinary continuation, or a
        ``MainAgentRecoveryFailure`` carrying the same result and a durable
        uncertain-effect obligation during recovery.
    """

    result = AgentResult(
        "failed",
        error=AgentError(
            "checkpoint_tool_view_changed",
            "工具定义在本轮暂停期间发生了变化，原执行无法恢复。",
            phase="recovery",
            cause_type=cause_type,
        ),
    )
    if context.execution_reason is not ExecutionReason.RECOVERY_RETRY:
        return result
    effects = _read_run_tool_effects(context, runner, journal_enabled)
    if effects is not None:
        effects = tuple(effect for effect in effects if effect.outcome.get("agent_review") is not True)
    if effects == ():
        return result
    target = {"run_id": context.run_id}
    effect_intent_id = f"{context.run_id}:recovery-verification"
    if effects:
        effect = effects[0]
        target["tool_call_id"] = effect.tool_call_id
        contract = effect.outcome.get("effect_contract")
        receipt = contract.get("prepared_tool") if isinstance(contract, Mapping) else None
        capability = receipt.get("capability_id") if isinstance(receipt, Mapping) else None
        if isinstance(capability, str):
            target["tool"] = capability
        effect_intent_id = effect.execution_id
    evidence = canonical_json({
        "reason": "checkpoint_tool_view_changed",
        "source_attempt_id": context.source_attempt_id,
    })
    return MainAgentRecoveryFailure(
        result,
        UncertainEffect(effect_intent_id, canonical_json(target), evidence),
    )


def _read_run_tool_effects(context, runner: object, journal_enabled: bool) -> tuple[ExecutionRecord, ...] | None:
    """Read the trusted journal or report that an authoritative read was unavailable."""
    if not journal_enabled or not isinstance(runner, RunToolEffectReader):
        return None
    try:
        return runner.unfinished_run_tool_effects(context.session_id, context.run_id)
    except Exception:
        return None


def recovery_failure(context) -> Failed:
    """Describe an unverifiable Run without exposing exception or tool arguments.

    The Worker owns the transaction that seals this failure and opens its EFFECT
    obligation. Constructing this report neither writes nor retries any effect.
    """
    target = canonical_json({"run_id": context.run_id})
    evidence = canonical_json({"reason": "agent_recovery_verification_failed",
                               "source_attempt_id": context.source_attempt_id})
    result = AgentResult("failed", error=AgentError("agent_recovery_verification_failed",
        "Run recovery could not verify prior tool effects. Review its open effect obligation before retrying.",
        phase="recovery"))
    return Failed(OutcomeBody(canonical_json(agent_result_payload(result))),
        UncertainEffect(f"{context.run_id}:recovery-verification", target, evidence))


def guard_recovery(method):
    """Report unverifiable journal recovery through the Worker's effect seal.

    Exceptions while reconstructing or verifying a recovery basis carry an
    uncertain effect. A recognized Agent outcome preserves its own verdict.
    Cancellation propagates to the Worker, which owns its stop protocol.
    """
    @wraps(method)
    async def guarded(self, prepared, ports):
        context = prepared.context
        recovering = (context.execution_reason is ExecutionReason.RECOVERY_RETRY
                      and context.contract.retry_safety is RetrySafety.VERIFY_FIRST)
        try:
            if prepared.verification_blocked:
                raise ValueError("recovery preparation failed")
            native = await method(self, prepared, ports)
        except asyncio.CancelledError:
            raise
        except Exception:
            if recovering:
                return recovery_failure(context)
            raise
        result = getattr(native, "result", native)
        if recovering and (not isinstance(result, AgentResult)
                           or (result.status == "failed" and result.error is None)):
            return recovery_failure(context)
        return native
    return guarded


def guard_recovery_prepare(method):
    """Defer an unverifiable recovery basis to a reportable post-gate failure.

    A prepare refusal alone cannot carry an uncertain effect through the Worker
    API. Recovery keeps the immutable context and fails before any dispatch in
    execute, so the existing failure seal can record the obligation atomically.
    """
    @wraps(method)
    def guarded(self, context):
        try:
            return method(self, context)
        except Exception:
            if (context.execution_reason is not ExecutionReason.RECOVERY_RETRY
                    or context.contract.retry_safety is not RetrySafety.VERIFY_FIRST):
                raise
            from .agent import PreparedAgent
            return PreparedAgent(context, False, verification_blocked=True)
    return guarded
