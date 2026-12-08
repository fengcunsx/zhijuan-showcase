"""Runtime-agnostic translation between Agent suspensions and settled answers.

Used by the v2 Agent Adapters (goal section 4.7):

* :func:`tool_child_input` — the immutable input of the Tool child Run a
  ``CHILD_RUN`` suspension creates;
* :func:`tool_decision` / :func:`external_decision` — the version-bound
  decision that resumes the *same* Agent run from its checkpoint once the
  answer is settled (core model 17.5: never a fresh start).

How the settled answer was found (a v2 round result) is the caller's concern; these functions only receive its payload.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from agent.run_state import RunCheckpoint, SuspensionDecision, SuspensionDecisionKind


def tool_child_input(checkpoint: RunCheckpoint) -> dict[str, Any]:
    """Project the prepared Tool receipt and parent checkpoint identity into a child Run's immutable input.

    Args:
        checkpoint: Suspended Agent ``RunCheckpoint`` whose suspension payload contains the accepted ``prepared_tool`` receipt.

    Returns:
        Mapping with copied ``prepared_tool`` receipt, ``parent_checkpoint_id``,
        ``parent_checkpoint_version``, and suspension ``subject_digest``. The Tool
        child therefore executes the receipt the parent was waiting on, bound to
        that checkpoint identity.

    Raises:
        RuntimeError: The suspension does not carry a mapping-shaped prepared receipt.

    Example:
        For a suspended chapter-12 ``fs.write`` call, ``tool_child_input(checkpoint)`` returns the approved receipt and its parent checkpoint ID/version as the Tool child input."""
    receipt = checkpoint.suspension.payload.get("prepared_tool")
    if not isinstance(receipt, Mapping):
        raise RuntimeError("durable Tool suspension lacks a prepared receipt")
    return {
        "prepared_tool": dict(receipt),
        "parent_checkpoint_id": checkpoint.checkpoint_id,
        "parent_checkpoint_version": checkpoint.version,
        "subject_digest": checkpoint.suspension.subject_digest,
    }


def tool_decision(checkpoint: RunCheckpoint, raw: Any) -> SuspensionDecision:
    """Bind a settled Tool child's stored result to the exact suspended Agent checkpoint.

    Args:
        checkpoint: Agent ``RunCheckpoint`` waiting for this Tool result.
        raw: Mapping stored as the Tool child's result, such as a successful tool
            result with status ``"success"`` and artifact ID ``"outline-ch00050"``.

    Returns:
        ``SuspensionDecision`` of kind ``"respond"`` with the checkpoint's
        suspension ID, expected checkpoint ID, and version. A copied Tool result
        mapping is stored under ``payload["tool_result"]`` for the runner.

    Raises:
        RuntimeError: The Tool child result payload is not a mapping.

    Example:
        ``decision = tool_decision(checkpoint, {"status": "success", "artifact_id": "outline-ch00050"})`` creates the checkpoint-version-bound response used to continue the chapter run."""
    if not isinstance(raw, Mapping):
        raise RuntimeError("durable Tool result payload is malformed")
    return SuspensionDecision(
        suspension_id=checkpoint.suspension.suspension_id,
        kind="respond",
        expected_checkpoint_id=checkpoint.checkpoint_id,
        expected_checkpoint_version=checkpoint.version,
        payload={"tool_result": dict(raw)},
    )


def external_decision(checkpoint: RunCheckpoint, raw: Any) -> SuspensionDecision:
    """Bind a settled human or external answer to the suspended Agent checkpoint.

    Args:
        checkpoint: Agent ``RunCheckpoint`` awaiting a user/external response.
        raw: Mapping with decision token and optional answer payload. For a request
            for missing chapter context, it can be ``{"decision": "respond",
            "payload": {"answer": "林越在旧宅门外找到钥匙。"}}``.

    Returns:
        ``SuspensionDecision`` carrying the supplied decision token, checkpoint's
        suspension ID and expected checkpoint version, and a copied mapping from
        ``raw["payload"]`` (empty mapping when absent).

    Raises:
        RuntimeError: The stored answer is not a mapping. The decision token is
            cast to the declared literal type; the runner later checks it against
            the suspension's allowed decisions.

    Example:
        ``decision = external_decision(checkpoint, {"decision": "respond", "payload": {"answer": "林越在旧宅门外找到钥匙。"}})`` binds that answer to the same suspended chapter run."""
    if not isinstance(raw, Mapping):
        raise RuntimeError("durable Agent decision payload is malformed")
    return SuspensionDecision(
        suspension_id=checkpoint.suspension.suspension_id,
        kind=cast(SuspensionDecisionKind, str(raw.get("decision") or "")),
        expected_checkpoint_id=checkpoint.checkpoint_id,
        expected_checkpoint_version=checkpoint.version,
        payload=dict(raw.get("payload") or {}),
    )
