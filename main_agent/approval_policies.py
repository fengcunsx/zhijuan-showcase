"""Authoritative behavior metadata for durable approval kinds."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Mapping

from main_agent.models import ApprovalKind


class ApprovalIdentityRoute(str, Enum):
    """Choose the authority used to revalidate a durable approval before applying its decision.

    ``TASK_ACCEPTANCE`` binds to the candidate Task, ``AGENT_CHECKPOINT`` binds to the suspended Agent checkpoint, and ``EXTERNAL`` denotes a decision whose identity is owned outside those records.

    Example:
        For a pending chapter-save Tool call, ``ApprovalIdentityRoute.AGENT_CHECKPOINT.value == "agent_checkpoint"`` selects the saved Agent checkpoint as the identity to revalidate."""

    TASK_ACCEPTANCE = "task_acceptance"
    AGENT_CHECKPOINT = "agent_checkpoint"
    EXTERNAL = "external"


class ApprovalContinuationRoute(str, Enum):
    """Name the runtime owner that receives a decision after it is durably recorded.

    ``TASK_ACCEPTANCE`` resumes the MainAgent acceptance path, ``AGENT_TOOL`` resumes the Agent run suspended for a tool-related decision, and ``EXTERNAL`` leaves continuation to an external owner.

    Example:
        For a MainAgent Tool approval, ``ApprovalContinuationRoute.AGENT_TOOL.value == "agent_tool"`` selects the suspended Agent run as the continuation owner."""

    TASK_ACCEPTANCE = "task_acceptance"
    AGENT_TOOL = "agent_tool"
    EXTERNAL = "external"


@dataclass(frozen=True)
class ApprovalPolicy:
    """Immutable behavior metadata for one supported durable approval kind.

    The registry ties identity revalidation, continuation ownership, Agent decision tokens, and suspension kind together. ``consumes_grant_on_resume`` and ``binds_task_acceptance`` are explicit opt-in flags; both default to ``False``.

    Example:
        ``approval_policy(ApprovalKind.TOOL_PERMISSION).decision_for(True)`` returns the configured positive Agent decision token ``"approve"`` for an accepted chapter-draft write."""

    kind: ApprovalKind
    identity_route: ApprovalIdentityRoute
    continuation_route: ApprovalContinuationRoute
    positive_decision: str
    negative_decision: str
    suspension_kind: str
    consumes_grant_on_resume: bool = False
    binds_task_acceptance: bool = False
    issues_grant: bool = True

    def decision_for(self, approved: bool) -> str:
        """Select the continuation decision token corresponding to a binary human response.

        Args:
            approved: ``True`` selects ``positive_decision``; ``False`` selects ``negative_decision``.

        Returns:
            The configured token passed to the owning Agent, such as ``"confirm_effect"`` for an affirmative ``UNCERTAIN_EFFECT`` decision or ``"cancel"`` for its denial.

        Example:
            ``approval_policy(ApprovalKind.UNCERTAIN_EFFECT).decision_for(True)`` returns ``"confirm_effect"``; passing ``False`` returns ``"cancel"``."""

        return self.positive_decision if approved else self.negative_decision


_TASK = ApprovalIdentityRoute.TASK_ACCEPTANCE
_CHECKPOINT = ApprovalIdentityRoute.AGENT_CHECKPOINT
_EXTERNAL_IDENTITY = ApprovalIdentityRoute.EXTERNAL
_TASK_CONTINUATION = ApprovalContinuationRoute.TASK_ACCEPTANCE
_TOOL_CONTINUATION = ApprovalContinuationRoute.AGENT_TOOL
_EXTERNAL_CONTINUATION = ApprovalContinuationRoute.EXTERNAL

_POLICIES = (
    ApprovalPolicy(
        ApprovalKind.ACCEPTANCE,
        _TASK,
        _TASK_CONTINUATION,
        "approve",
        "reject",
        "candidate_acceptance",
        binds_task_acceptance=True,
    ),
    ApprovalPolicy(
        ApprovalKind.TOOL_PERMISSION,
        _CHECKPOINT,
        _TOOL_CONTINUATION,
        "approve",
        "reject",
        "user_input",
        consumes_grant_on_resume=True,
    ),
    ApprovalPolicy(
        ApprovalKind.UNCERTAIN_EFFECT,
        _CHECKPOINT,
        _TOOL_CONTINUATION,
        "confirm_effect",
        "cancel",
        "uncertain_effect",
        issues_grant=False,
    ),
    ApprovalPolicy(
        ApprovalKind.EXTERNAL,
        _EXTERNAL_IDENTITY,
        _EXTERNAL_CONTINUATION,
        "approve",
        "reject",
        "user_input",
    ),
)

APPROVAL_POLICIES: Mapping[ApprovalKind, ApprovalPolicy] = MappingProxyType(
    {policy.kind: policy for policy in _POLICIES}
)


def approval_policy(kind: ApprovalKind | str) -> ApprovalPolicy:
    """Return the immutable policy registered for an approval kind.

    Args:
        kind: ``ApprovalKind`` enum member or its serialized value, such as ``ApprovalKind.TOOL_PERMISSION`` or ``"tool_permission"``.

    Returns:
        The corresponding ``ApprovalPolicy`` from the read-only ``APPROVAL_POLICIES`` mapping. For ``"tool_permission"``, its identity route is ``AGENT_CHECKPOINT``, continuation route is ``AGENT_TOOL``, affirmative/negative tokens are ``"approve"``/``"reject"``, suspension kind is ``"user_input"``, and resumed grants are consumed.

    Raises:
        ValueError: The value cannot be converted to a supported ``ApprovalKind`` or is absent from the exhaustive registry; the error includes the unsupported value.

    Example:
        ``approval_policy("uncertain_effect").decision_for(True)`` returns ``"confirm_effect"`` for the uncertainty review path."""

    try:
        normalized = ApprovalKind(kind)
        return APPROVAL_POLICIES[normalized]
    except (KeyError, ValueError) as exc:
        raise ValueError(f"unsupported approval kind: {kind}") from exc


__all__ = [
    "APPROVAL_POLICIES",
    "ApprovalContinuationRoute",
    "ApprovalIdentityRoute",
    "ApprovalPolicy",
    "approval_policy",
]
