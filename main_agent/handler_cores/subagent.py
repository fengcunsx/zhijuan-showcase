"""Runtime-agnostic projection of a SubAgent attempt's result.

Used by the v2 SubAgent Adapter (goal section 4.7). It decides what an Agent result *is* — a structured completion,
an allowed suspension, or a failure with its error body — without deciding how
the runtime stores it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from agent.agent_types import AgentResult
from agent.progress_guard import PROGRESS_STOP_OUTPUT
from agent.run_state import RunCheckpoint
from agent.suspension_policies import suspension_policy
from main_agent.handler_cores.agent_attempt import suspended_checkpoint


@dataclass(frozen=True, slots=True)
class SubAgentCompleted:
    """Carry the structured result body of a completed SubAgent.

    Attributes:
        payload: Durable result mapping containing ``structured_result`` from the
            submitted value, ``agent_status="completed"``, and normalized token
            usage counters.

    Example:
        A chapter-12 read SubAgent that submits ``{"findings": []}`` with summary ``"No new character clue in the passage"`` is projected as a ``SubAgentCompleted`` whose payload preserves that structured submission and its usage."""

    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class SubAgentSuspended:
    """Carry an allowed suspended result together with the exact checkpoint needed to resume it.

    Attributes:
        result: Suspended ``AgentResult`` with the checkpoint serialization in its
            output.
        checkpoint: Decoded ``RunCheckpoint`` matching that result; it identifies
            the same run, version, and suspension.

    Example:
        An execute-mode SubAgent paused for approval of its chapter write is projected as ``SubAgentSuspended`` with the original suspended result and the decoded checkpoint; the adapter persists both for continuation."""

    result: AgentResult
    checkpoint: RunCheckpoint


@dataclass(frozen=True, slots=True)
class SubAgentFailed:
    """Carry a failed SubAgent outcome or the protocol failure for a missing structured completion.

    Attributes:
        error: Durable error mapping. Agent errors include code, message, phase,
            retryable, and cause type; missing structured output uses code
            ``"structured_result_missing"`` and a diagnostic message.
        retryable: Whether the underlying Agent error marks the failure retryable.

    Example:
        If an Agent reports error code ``"model_unavailable"`` with retryable true, the projection preserves that error mapping and sets ``retryable=True``."""

    error: dict[str, Any]
    retryable: bool


SubAgentProjection = SubAgentCompleted | SubAgentSuspended | SubAgentFailed


def project_subagent_result(
    result: AgentResult, structured: Any, *, execute_mode: bool
) -> SubAgentProjection:
    """Project an AgentResult into the durable SubAgent completed, suspended, or failed variant.

    Args:
        result: Agent attempt result. A suspended result carries its serialized
            checkpoint; a completed result carries the answer/usage and any
            structured submission captured by the collector.
        structured: Parsed structured submission, or ``None`` when the collector
            received no valid submission. Completed results are successful only
            when this is present.
        execute_mode: Whether the TaskBrief is ``EXECUTE``. Non-execute modes are
            failed if they attempt a suspension whose policy forbids it.

    Returns:
        ``SubAgentSuspended`` for an allowed suspension,
        ``SubAgentCompleted`` for a completed result with structured output, and
        ``SubAgentFailed`` for disallowed non-execute suspension, Agent failure,
        or completion without structured output. Completion payload contains
        ``structured_result``, ``agent_status``, and normalized ``usage``.
        A ``no_progress`` failure includes the guard evidence when available.

    Raises:
        KeyError, TypeError, or ValueError: Suspended checkpoint data is missing
            or invalid while it is decoded; suspension policy lookup failures
            propagate.

    Example:
        For an execute-mode chapter-12 SubAgent suspended on an approval-allowed checkpoint, ``project_subagent_result(result, structured=None, execute_mode=True)`` returns ``SubAgentSuspended`` with that same checkpoint."""
    if result.status == "suspended":
        checkpoint = suspended_checkpoint(result)
        policy = suspension_policy(checkpoint.suspension.kind)
        if not execute_mode and not policy.allows_non_execute_subagent:
            return SubAgentFailed(
                {
                    "code": "non_execute_suspension",
                    "message": "read/plan SubAgents cannot suspend",
                },
                retryable=False,
            )
        return SubAgentSuspended(result=result, checkpoint=checkpoint)
    if result.status == "completed" and structured is not None:
        return SubAgentCompleted(
            {
                "structured_result": structured.to_dict(),
                "agent_status": result.status,
                "usage": result.usage.to_dict(),
            }
        )
    error: dict[str, Any] = (
        {
            "code": result.error.code,
            "message": result.error.message,
            "phase": result.error.phase,
            "retryable": result.error.retryable,
            "cause_type": result.error.cause_type,
        }
        if result.error is not None
        else {
            "code": "structured_result_missing",
            "message": "SubAgent ended without a structured result",
        }
    )
    if error["code"] == "no_progress":
        evidence = result.output.get(PROGRESS_STOP_OUTPUT)
        if isinstance(evidence, Mapping):
            error[PROGRESS_STOP_OUTPUT] = dict(evidence)
    return SubAgentFailed(error, retryable=bool(error.get("retryable", False)))
