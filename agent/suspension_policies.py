"""Authoritative behavior metadata for runtime suspension kinds."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Mapping

from agent.run_state import SuspensionDecisionKind, SuspensionKind


class SuspensionResumeRoute(str, Enum):
    """Name the AgentRunner path that resumes a suspended run.

    ``PERMISSION`` re-enters permission handling, ``TOOL_EXECUTION`` resumes a child/tool wait, and ``EXTERNAL`` routes through external-response handling.

    Example:
        The registered ``tool_permission`` suspension uses ``SuspensionResumeRoute.PERMISSION`` so approval is routed back through Tool permission handling."""

    PERMISSION = "permission"
    TOOL_EXECUTION = "tool_execution"
    EXTERNAL = "external"


class SuspensionWaitRoute(str, Enum):
    """Name the durable Wait family used while an Agent Run is parked.

    ``HUMAN`` waits for a host decision, ``EXTERNAL`` waits for an external response, and ``CHILD_RUN`` waits for a child Tool/subagent run.

    Example:
        A ``tool_execution`` suspension uses ``SuspensionWaitRoute.CHILD_RUN`` while its child operation runs."""

    HUMAN = "human"
    EXTERNAL = "external"
    CHILD_RUN = "child_run"


@dataclass(frozen=True)
class SuspensionPolicy:
    """Describe the cross-runtime contract registered for one suspension kind.

    Args:
        kind: Serialized suspension kind, such as ``"tool_permission"``.
        resume_route: AgentRunner continuation path; the permission example uses ``SuspensionResumeRoute.PERMISSION``.
        wait_route: Durable Wait family; the permission example uses ``SuspensionWaitRoute.HUMAN``.
        allowed_decisions: Exact host decision vocabulary. For tool permission this is ``("approve", "reject", "edit", "cancel")``.
        positive_decision: Decision selected for an affirmative host approval, normally ``"approve"``.
        negative_decision: Decision selected for a negative host approval, normally ``"reject"``.
        journals_tool_effect: Whether checkpoint persistence prepares and decision persistence authorizes the associated Tool effect.
        reconciles_uncertain_effect: Whether resume reconciles a possibly completed external effect before continuing.
        publishes_approval: Whether the host projection publishes an approval request for this suspension.
        allows_non_execute_subagent: Whether a one-shot non-execute subagent may surface this suspension.

    Attributes:
        The fields retain the exact route, allowed-decision tuple, and behavior flags passed at construction; the registered ``tool_permission`` policy has human wait, permission resume, tool-effect journaling, and approval publication enabled.

    Example:
        ``policy = SUSPENSION_POLICIES["tool_permission"]`` yields the immutable policy whose allowed decisions are ``("approve", "reject", "edit", "cancel")`` and whose ``journals_tool_effect`` is ``True``."""

    kind: SuspensionKind
    resume_route: SuspensionResumeRoute
    wait_route: SuspensionWaitRoute
    allowed_decisions: tuple[SuspensionDecisionKind, ...]
    positive_decision: SuspensionDecisionKind
    negative_decision: SuspensionDecisionKind
    journals_tool_effect: bool = False
    reconciles_uncertain_effect: bool = False
    publishes_approval: bool = False
    allows_non_execute_subagent: bool = False

    def decision_for_approval(self, approved: bool) -> SuspensionDecisionKind:
        """Choose the policy's configured positive or negative decision for a binary host response.

        Args:
            approved: ``True`` for an affirmative response, ``False`` for a denial.

        Returns:
            ``positive_decision`` when approved and ``negative_decision`` otherwise. For the ``tool_execution`` policy, those values are ``"respond"`` and ``"cancel"`` respectively.

        Example:
            ``suspension_policy("tool_execution").decision_for_approval(True)`` returns ``"respond"``; passing ``False`` returns ``"cancel"``."""

        return self.positive_decision if approved else self.negative_decision


def _policy(
    kind: SuspensionKind,
    resume_route: SuspensionResumeRoute,
    wait_route: SuspensionWaitRoute,
    allowed_decisions: tuple[SuspensionDecisionKind, ...],
    *,
    positive_decision: SuspensionDecisionKind = "approve",
    negative_decision: SuspensionDecisionKind = "reject",
    journals_tool_effect: bool = False,
    reconciles_uncertain_effect: bool = False,
    publishes_approval: bool = False,
    allows_non_execute_subagent: bool = False,
) -> SuspensionPolicy:
    """Build one immutable registry entry from explicit suspension behavior metadata.

    Args:
        kind: Serialized suspension kind, e.g. ``"tool_execution"``.
        resume_route: AgentRunner route selected for that kind.
        wait_route: Durable Wait family selected for that kind.
        allowed_decisions: Tuple of accepted host responses, e.g. ``("respond", "cancel")`` for tool execution.
        positive_decision: Response mapped from affirmative approval; defaults to ``"approve"``.
        negative_decision: Response mapped from negative approval; defaults to ``"reject"``.
        journals_tool_effect: Whether this kind owns a journaled Tool effect.
        reconciles_uncertain_effect: Whether resumption reconciles uncertain effect completion.
        publishes_approval: Whether host projection publishes approval state.
        allows_non_execute_subagent: Whether a one-shot subagent may expose this suspension.

    Returns:
        Frozen ``SuspensionPolicy`` carrying these exact values; the tool-execution registration has child-run wait, ``("respond", "cancel")``, and permits non-execute subagents.

    Example:
        The registry builds tool execution with ``_policy("tool_execution", SuspensionResumeRoute.TOOL_EXECUTION, SuspensionWaitRoute.CHILD_RUN, ("respond", "cancel"), positive_decision="respond", negative_decision="cancel", allows_non_execute_subagent=True)``; the result's ``wait_route`` is ``CHILD_RUN``."""

    return SuspensionPolicy(
        kind=kind,
        resume_route=resume_route,
        wait_route=wait_route,
        allowed_decisions=allowed_decisions,
        positive_decision=positive_decision,
        negative_decision=negative_decision,
        journals_tool_effect=journals_tool_effect,
        reconciles_uncertain_effect=reconciles_uncertain_effect,
        publishes_approval=publishes_approval,
        allows_non_execute_subagent=allows_non_execute_subagent,
    )


_PERMISSION = SuspensionResumeRoute.PERMISSION
_TOOL = SuspensionResumeRoute.TOOL_EXECUTION
_EXTERNAL = SuspensionResumeRoute.EXTERNAL
_HUMAN_WAIT = SuspensionWaitRoute.HUMAN
_EXTERNAL_WAIT = SuspensionWaitRoute.EXTERNAL
_CHILD_WAIT = SuspensionWaitRoute.CHILD_RUN
_POLICIES = (
    _policy('children_active', _EXTERNAL, _EXTERNAL_WAIT, ('respond', 'cancel'),
        positive_decision='respond', negative_decision='cancel', allows_non_execute_subagent=True),
    _policy('agent_decision', _EXTERNAL, _EXTERNAL_WAIT,
        ('approve', 'reject', 'edit', 'respond', 'cancel', 'retry', 'confirm_effect', 'revise', 'close'),
        positive_decision='respond', negative_decision='cancel', allows_non_execute_subagent=True),
    _policy('user_question', _EXTERNAL, _HUMAN_WAIT, ('respond',),
        positive_decision='respond'),
    _policy(
        "tool_permission",
        _PERMISSION,
        _HUMAN_WAIT,
        ("approve", "reject", "edit", "cancel"),
        journals_tool_effect=True,
        publishes_approval=True,
    ),
    _policy(
        "tool_execution",
        _TOOL,
        _CHILD_WAIT,
        ("respond", "cancel"),
        positive_decision="respond",
        negative_decision="cancel",
        allows_non_execute_subagent=True,
    ),
    _policy(
        "candidate_acceptance",
        _EXTERNAL,
        _HUMAN_WAIT,
        ("approve", "reject", "cancel", "respond"),
    ),
    _policy(
        "user_input",
        _EXTERNAL,
        _HUMAN_WAIT,
        ("approve", "reject", "cancel"),
    ),
    _policy(
        "external_wait",
        _EXTERNAL,
        _EXTERNAL_WAIT,
        ("respond", "cancel", "retry"),
        positive_decision="respond",
        negative_decision="cancel",
    ),
    _policy(
        "uncertain_effect",
        _EXTERNAL,
        _HUMAN_WAIT,
        ("confirm_effect", "confirm_no_effect", "effect_unknown"),
        positive_decision="confirm_effect",
        negative_decision="effect_unknown",
        reconciles_uncertain_effect=True,
        publishes_approval=True,
    ),
)

SUSPENSION_POLICIES: Mapping[SuspensionKind, SuspensionPolicy] = MappingProxyType(
    {policy.kind: policy for policy in _POLICIES}
)


def suspension_policy(kind: SuspensionKind) -> SuspensionPolicy:
    """Return the registered behavior contract for a supported serialized suspension kind.

    Args:
        kind: One of the registered kinds: ``"tool_permission"``, ``"tool_execution"``, ``"candidate_acceptance"``, ``"user_input"``, ``"external_wait"``, or ``"uncertain_effect"``.

    Returns:
        The immutable ``SuspensionPolicy`` from ``SUSPENSION_POLICIES``. For ``"tool_permission"`` the policy allows approve/reject/edit/cancel, uses human wait and permission resume, and journals the Tool effect.

    Raises:
        ValueError: ``kind`` is not registered.

    Example:
        ``suspension_policy("tool_permission").allowed_decisions`` is ``("approve", "reject", "edit", "cancel")``; ``suspension_policy("unsupported")`` raises ``ValueError``."""

    try:
        return SUSPENSION_POLICIES[kind]
    except KeyError as exc:
        raise ValueError(f"unsupported suspension kind: {kind}") from exc


__all__ = [
    "SUSPENSION_POLICIES",
    "SuspensionPolicy",
    "SuspensionResumeRoute",
    "SuspensionWaitRoute",
    "suspension_policy",
]
