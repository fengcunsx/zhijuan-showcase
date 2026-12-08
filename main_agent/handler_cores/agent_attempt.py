"""Runtime-agnostic core of one Agent attempt: start fresh or resume exactly.

Used by the v2 MainAgent and SubAgent Adapters (goal section 4.7). An attempt either starts a fresh invocation or resumes the
*same* logical Agent run from an accepted checkpoint with the decision that
settled its wait — never "start again from a blank context" (core model 17.5).
The result payload codec lives here too, so every Adapter writes and reads a
result identically.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, cast

from agent.agent_types import AgentError, AgentResult, AgentStatus
from agent.model import Usage
from agent.run_state import RunCheckpoint, SuspensionDecision


class AgentRunner(Protocol):
    """Protocol for coordinator operations required by an Agent attempt.

    An implementation starts a fresh provider-neutral invocation or resumes the same logical run from a checkpoint-bound ``SuspensionDecision``. A durable coordinator can suppress local suspension persistence so its adapter publishes the checkpoint atomically.

    Example:
        ``RunCoordinator`` satisfies this protocol when ``run_agent_attempt`` delegates a chapter-12 extraction start or approval continuation to it."""

    async def recover(self, agent: Any, run_id: str, *, verbose: bool, persist_suspension: bool) -> AgentResult:
        """Verify and continue the latest accepted journal state without a decision."""
        ...

    async def start(
        self, agent: Any, invocation: Any, *, verbose: bool, persist_suspension: bool
    ) -> AgentResult:
        """Start one fresh invocation through the owning Agent coordinator.

        Args:
            agent: Reconstructed Agent instance that owns this invocation and run.
            invocation: Provider-neutral request carrying prompt, mode, and chapter metadata, such as extraction of ``ch.00012``.
            verbose: Whether to emit progress output for this attempt.
            persist_suspension: Whether this coordinator persists a suspended checkpoint/result itself. Durable callers pass false and publish it with their transaction.

        Returns:
            ``AgentResult`` from the run; an approval pause has status ``"suspended"`` and serialized checkpoint in ``output["checkpoint"]``.

        Example:
            ``result = await coordinator.start(agent, chapter_12_invocation, verbose=False, persist_suspension=False)`` runs extraction without publishing a checkpoint outside the durable adapter's transaction."""
        ...

    async def resume(
        self,
        agent: Any,
        run_id: str,
        decision: SuspensionDecision,
        *,
        verbose: bool,
        persist_suspension: bool,
    ) -> AgentResult:
        """Resume the identified logical run using the decision that settled its suspension.

        Args:
            agent: Agent reconstructed for the checkpoint's ``agent_id``.
            run_id: Stable logical run ID, such as ``"run-tcjbf-ch12"``.
            decision: Version-bound decision for that checkpoint, such as approval of the pending chapter ``fs.write`` call.
            verbose: Whether to emit progress output during continuation.
            persist_suspension: Whether this coordinator publishes a next suspension itself; durable callers pass false and own that transaction.

        Returns:
            ``AgentResult`` from continuation of the same run. It can complete or suspend again with a new checkpoint; it is not a fresh invocation.

        Example:
            ``result = await coordinator.resume(agent, "run-tcjbf-ch12", approval_decision, verbose=False, persist_suspension=False)`` applies the decision to the saved chapter run and leaves checkpoint publication to the durable adapter."""
        ...


async def run_agent_attempt(
    runner: AgentRunner,
    agent: Any,
    *,
    run_id: str,
    invocation: Any | None,
    decision: SuspensionDecision | None,
) -> AgentResult:
    """Choose the fresh-start or resume path for exactly one Agent attempt.

    Exactly one of ``invocation`` and ``decision`` must be present. This helper
    always asks the runner to stay quiet and not persist suspension locally; the
    durable caller owns publication of any resulting checkpoint.

    Args:
        runner: Coordinator implementing the ``AgentRunner`` protocol.
        agent: Agent reconstructed for this logical run.
        run_id: Stable run ID supplied for either path.
        invocation: Fresh request, or ``None`` when resuming.
        decision: Settled suspension decision, or ``None`` when starting fresh.

    Returns:
        The selected runner method's ``AgentResult``; fresh requests delegate to
        ``start`` and settled decisions delegate to ``resume``.

    Raises:
        ValueError: Both or neither ``invocation`` and ``decision`` are supplied.

    Example:
        ``result = await run_agent_attempt(coordinator, agent, run_id="run-tcjbf-ch12", invocation=chapter_12_invocation, decision=None)`` starts chapter 12; after approval, pass ``invocation=None`` and the bound decision to continue the same run."""
    if (invocation is None) == (decision is None):
        raise ValueError("an attempt either starts an invocation or resumes a decision")
    if decision is not None:
        return await runner.resume(
            agent, run_id, decision, verbose=False, persist_suspension=False
        )
    return await runner.start(agent, invocation, verbose=False, persist_suspension=False)


def suspended_checkpoint(result: AgentResult) -> RunCheckpoint:
    """Decode the checkpoint carried by a suspended Agent result.

    Args:
        result: ``AgentResult`` with status ``"suspended"`` and a serialized
            ``checkpoint`` field in its output.

    Returns:
        The corresponding ``RunCheckpoint`` with run/checkpoint identity and
        suspension details required to persist a durable continuation.

    Raises:
        KeyError: Result output has no ``checkpoint`` field.
        TypeError or ValueError: The checkpoint mapping cannot be decoded.

    Example:
        ``checkpoint = suspended_checkpoint(result)`` extracts the chapter-12 candidate-approval snapshot before the adapter saves it."""
    return RunCheckpoint.from_dict(result.output["checkpoint"])


def agent_result_payload(result: AgentResult) -> dict[str, Any]:
    """Project an AgentResult into the JSON-shaped result payload shared by durable adapters.

    Args:
        result: Completed, suspended, failed, or otherwise terminal ``AgentResult``.

    Returns:
        Mapping with ``status``, ``answer``, ``usage`` (four token counters),
        ``iterations``, nullable ``error``, and copied ``output``. A present error
        mapping has ``code``, ``message``, ``phase``, ``retryable``, and
        ``cause_type``; no error is stored as ``None``.

    Example:
        Serializing a suspended chapter-12 result preserves ``status="suspended"`` and its checkpoint under ``output["checkpoint"]``; usage is serialized as ``{"prompt_tokens": 1200, "completion_tokens": 180, "cache_hit_tokens": 0, "cache_miss_tokens": 0}``."""
    return {
        "status": result.status,
        "answer": result.answer,
        "usage": result.usage.to_dict(),
        "iterations": result.iterations,
        "error": None if result.error is None else {
            "code": result.error.code, "message": result.error.message,
            "phase": result.error.phase, "retryable": result.error.retryable,
            "cause_type": result.error.cause_type,
        },
        "output": dict(result.output),
    }


def agent_result_from_payload(value: Any) -> AgentResult:
    """Reconstruct a provider-neutral AgentResult from its stored mapping.

    Args:
        value: Mapping previously persisted by ``agent_result_payload``. Missing
            answer/output default to empty values, missing usage counters to zero,
            and missing iterations to zero.

    Returns:
        ``AgentResult`` with restored status, answer, ``Usage``, iteration count,
        optional ``AgentError``, and output mapping.

    Raises:
        RuntimeError: The payload is not a mapping. Missing or malformed required
            status/usage/error fields otherwise propagate constructor errors.

    Example:
        ``result = agent_result_from_payload(saved_payload)`` reconstructs a suspended chapter attempt with the checkpoint still available in ``result.output["checkpoint"]``."""
    if not isinstance(value, Mapping):
        raise RuntimeError("durable MainAgent result is malformed")
    raw_error = value.get("error")
    return AgentResult(
        status=cast(AgentStatus, str(value["status"])),
        answer=str(value.get("answer") or ""),
        usage=Usage(**dict(value.get("usage") or {})),
        iterations=int(value.get("iterations") or 0),
        error=(AgentError(**dict(raw_error)) if raw_error else None),
        output=dict(value.get("output") or {}),
    )
