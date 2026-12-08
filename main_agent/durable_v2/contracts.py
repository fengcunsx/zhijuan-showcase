"""Identities, trusted safety contracts and authorization references of the v2 Adapters.

Every value here is what the trusted registry vouches for (core model 17.2/17.3).
Nothing a caller, a payload or a model says can widen it (AD05).

Contracts, and why:

========== ============ ============= ============ ============== ============
Adapter    retry safety effect kind   cancellation reconciliation checkpoint
========== ============ ============= ============ ============== ============
MAIN_AGENT VERIFY_FIRST UNCONFIRMABLE LOCAL_FORCE  NONE           EXACT_RESUME
SUBAGENT   VERIFY_FIRST UNCONFIRMABLE LOCAL_FORCE  NONE           EXACT_RESUME
TOOL       FORBID       UNCONFIRMABLE LOCAL_FORCE  NONE           NONE
SERVICE    SAFE_REPLAY  QUERYABLE     LOCAL_FORCE  SUPPORTED      NONE
========== ============ ============= ============ ============== ============

* Agent v2 delegates lost-execution verification to journal recovery. Existing
  v1 Runs retain FORBID and their exact binding/digest; they are never upgraded.
* A Tool's effect is whatever the Tool does; without per-Tool contracts the
  honest bound is "cannot confirm". Its uncertainty goes to reconciliation.
* A canonical Service deduplicates on its idempotency key, so replay is safe
  and the effect can be looked up by that key.

Authorization references bind a Run to what its creator already authorized
(core model 17.4); ``prepare`` recomputes and compares them before the Handler
may run (AD07).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from dataclasses import replace

from durable_control.model.enums import (
    CancellationCapability,
    CheckpointCapability,
    EffectKind,
    ReconciliationCapability,
    RetrySafety,
    RunKind,
)
from durable_control.model.evidence import canonical_json, digest_of
from durable_control.model.safety import SafetyContract

VERSION = "2"
LEGACY_AGENT_VERSION = "1"
TOOL_VERSION = "1"
SERVICE_VERSION = "1"

MAIN_AGENT_ID = "main_agent"
SUBAGENT_ID = "subagent"
TOOL_ID = "tool"
SERVICE_ID = "canonical_service"

LEGACY_AGENT_CONTRACT = SafetyContract(
    retry_safety=RetrySafety.FORBID,
    effect_kind=EffectKind.UNCONFIRMABLE,
    cancellation=CancellationCapability.LOCAL_FORCE,
    reconciliation=ReconciliationCapability.NONE,
    checkpoint=CheckpointCapability.EXACT_RESUME,
)

AGENT_CONTRACT = replace(LEGACY_AGENT_CONTRACT, retry_safety=RetrySafety.VERIFY_FIRST)


def adapter_version_for(kind: RunKind) -> str:
    """Choose the creation version without upgrading other Adapter contracts.

    Existing Runs always resolve their stored exact binding; this function is
    only for new submissions. MainAgent/SubAgent advance to v2; others stay v1.
    """
    if kind in {RunKind.MAIN_AGENT, RunKind.SUBAGENT}:
        return VERSION
    return TOOL_VERSION if kind is RunKind.TOOL else SERVICE_VERSION

TOOL_CONTRACT = SafetyContract(
    retry_safety=RetrySafety.FORBID,
    effect_kind=EffectKind.UNCONFIRMABLE,
    cancellation=CancellationCapability.LOCAL_FORCE,
    reconciliation=ReconciliationCapability.NONE,
    checkpoint=CheckpointCapability.NONE,
)

SERVICE_CONTRACT = SafetyContract(
    retry_safety=RetrySafety.SAFE_REPLAY,
    effect_kind=EffectKind.QUERYABLE,
    cancellation=CancellationCapability.LOCAL_FORCE,
    reconciliation=ReconciliationCapability.SUPPORTED,
    checkpoint=CheckpointCapability.NONE,
)


def tool_authorization_ref(receipt: Mapping[str, Any]) -> str:
    """Return the authorization reference of a prepared Tool receipt.

    Args:
        receipt: Accepted receipt payload created while preparing a Tool child
            Run; for a chapter write this includes the ``tool_id``, normalized
            arguments, and approval identity bound by the parent Agent.

    Returns:
        String in the form ``"tool-receipt:<digest>"``. The digest binds the
        complete canonical receipt, so changing the Tool, chapter path,
        arguments, or approval changes the reference.

    Example:
        Preparing a ``write_chapter`` receipt for ``ch.00012`` yields the
        reference that the child Run's Adapter recomputes before invoking it.
    """
    return "tool-receipt:" + digest_of(canonical_json(dict(receipt)))


def service_authorization_ref(request_digest: str) -> str:
    """Return the authorization reference of an accepted service request.

    Args:
        request_digest: Digest of the canonical request accepted for the
            service Task, such as the payload that exports chapter 12.

    Returns:
        String ``"service-request:<digest>"`` binding the accepted request to
        the service Run's authorization.

    Example:
        An accepted chapter-export request digest is prefixed with
        ``"service-request:"`` before the service Adapter's T2 check.
    """
    return "service-request:" + request_digest


def agent_authorization_ref(session_id: str, turn_id: str | None) -> str:
    """Return the authorization reference of an Agent Run.

    Args:
        session_id: Session that owns the MainAgent Run, e.g.
            ``"session-novel-17"``.
        turn_id: User turn that started this Run, or ``None`` for a non-turn
            Agent Run; e.g. ``"turn-outline-50"``.

    Returns:
        String ``"agent-turn:<session>:<turn>"``; when ``turn_id`` is absent,
        the final component is ``"-"``.

    Example:
        ``agent_authorization_ref("session-novel-17", "turn-outline-50")``
        returns ``"agent-turn:session-novel-17:turn-outline-50"``.
    """
    return f"agent-turn:{session_id}:{turn_id or '-'}"


def subagent_authorization_ref(task_brief: Mapping[str, Any]) -> str:
    """Return the authorization reference of a delegated SubAgent Run.

    Args:
        task_brief: Exact TaskBrief mapping fixed when the parent delegates the
            task, including its task ID, definition ID, and authorized inputs.

    Returns:
        String ``"subagent-brief:<digest>"``. An Adapter compares it at T2 so a
        child Run cannot execute under a changed or wider TaskBrief.

    Example:
        Reconstructing the delegated chapter-research TaskBrief produces the
        same reference only while all authorized brief fields are unchanged.
    """
    return "subagent-brief:" + digest_of(canonical_json(dict(task_brief)))
