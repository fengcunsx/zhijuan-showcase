"""Compile delegated capability and resource authority without widening it."""

from __future__ import annotations

from dataclasses import replace

from agent.tools import (
    ActionAssessment,
    ActionDenied,
    AgentProfile,
    CapabilityRegistry,
    ToolBinding,
)

from .errors import SubAgentError
from .models import SubAgentDefinition, SubAgentMode, TaskBrief


_WRITE_EFFECTS = frozenset({"write", "execute"})
_CONTROL_CAPABILITIES = frozenset({
    "agent.spawn", "agent.send", "agent.wait", "agent.stop", "agent.result",
})
_PERMISSION_RESTRICTION = {
    "bypass_permissions": 0,
    "auto": 1,
    "ask": 2,
    "manual": 3,
}


def _matches(resource: str, patterns: tuple[str, ...]) -> bool:
    """Match exact resource references or an explicit trailing-star prefix.

    Args:
        resource: Resolved identifier from the tool policy, for example
            ``workspace:chapters/ch.00050.md``.
        patterns: Exact identifiers or prefixes ending in ``*``. A tuple such as
            ``("workspace:chapters/*",)`` scopes access to chapter files.

    Returns:
        ``True`` when the resource equals an exact pattern or starts with the text
        before a trailing ``*``; otherwise ``False``.

    Example:
        ``_matches("workspace:chapters/ch.00050.md", ("workspace:chapters/*",))``
        returns ``True``; the same resource does not match ``("workspace:outlines/*",)``.
    """

    return any(
        resource == pattern or (pattern.endswith("*") and resource.startswith(pattern[:-1]))
        for pattern in patterns
    )


def _scoped_binding(binding: ToolBinding, brief: TaskBrief) -> ToolBinding:
    """Return a copy of a registered binding whose analyzer also enforces TaskBrief resource allowlists.

    Args:
        binding: Existing ToolBinding and policy selected for delegation.
        brief: TaskBrief supplying allowed read and write resource patterns.

    Returns:
        Copy of the ToolBinding with a copied policy/analyzer. The original assessment is preserved unless one resolved resource falls outside the read or write list, in which case ActionDenied is raised.

    Example:
        Wrapping a chapter-file reader with a brief allowing ``("workspace:chapters/ch.00050.md",)`` preserves its read assessment for that chapter and denies ``workspace:chapters/ch.00049.md``."""
    original = binding.policy

    def assess(arguments, context) -> ActionAssessment:
        """Apply the original policy, then reject any resolved resource outside the delegated TaskBrief scope.

        Args:
            arguments: Normalized input mapping passed to the bound Tool handler.
            context: ToolCallContext supplying caller/session authorization facts to the original analyzer.

        Returns:
            Original ActionAssessment with its effects, risk, reversibility, execution mode, and resources unchanged when every resource is within scope.

        Raises:
            ActionDenied: At least one resolved resource (or domain fallback when none are declared) is outside the brief's read/write allowlist.

        Example:
            A ``workspace.chapter.read`` call resolving ``workspace:chapters/ch.00050.md`` passes when the TaskBrief permits that path; resolving chapter 49 raises ``resource_outside_task_scope`` before handler execution."""
        assessment = original.assess(arguments, context)
        resources = assessment.resolved_resources or tuple(
            f"domain:{domain}" for domain in sorted(assessment.resource_domains)
        )
        allowed = brief.write_resources if assessment.effects & _WRITE_EFFECTS else brief.read_resources
        outside = [resource for resource in resources if not _matches(resource, allowed)]
        if outside:
            raise ActionDenied(
                "resource_outside_task_scope",
                f"tool resolved resources outside TaskBrief scope: {outside}",
            )
        return assessment

    return replace(binding, policy=replace(original, analyzer=assess))


def compile_delegated_runtime(
    registry: CapabilityRegistry,
    parent_profile: AgentProfile,
    definition: SubAgentDefinition,
    brief: TaskBrief,
) -> tuple[CapabilityRegistry, AgentProfile]:
    """Compile the intersection of parent, definition, session, and task authority.

    Args:
        registry: Registered tool bindings from which the child may receive
            capabilities, such as the workspace chapter reader and writer.
        parent_profile: Parent agent's capability ceiling, hard denials, and default
            permission mode.
        definition: Versioned subagent mode and capability policy; READ and PLAN
            definitions cannot receive tools with write or execute effects.
        brief: Host task's required capabilities, optional capability ceilings, and
            read/write resource allowlists for this child.

    Returns:
        ``(child_registry, child_profile)``. The registry contains only selected
        registered bindings wrapped with TaskBrief resource checks; the profile names
        the task-specific child and uses the more restrictive parent/definition
        permission mode.

    Raises:
        SubAgentError: If mode/nesting is invalid, required capabilities are unavailable,
        a read/plan mode receives a write capability, or bindings are unregistered.

    Example:
        If the parent and definition both grant ``workspace.chapter.read`` and the
        brief allows ``workspace:chapters/ch.00050.md``, that binding appears in
        ``child_registry`` and rejects chapter 49 before its handler runs.
    """

    if brief.mode != definition.mode:
        raise SubAgentError("mode_mismatch", "TaskBrief mode does not match SubAgent definition")
    if brief.nesting_depth:
        raise SubAgentError("nesting_not_supported", "v1 SubAgents cannot spawn SubAgents")

    parent_ceiling = parent_profile.default_capabilities | parent_profile.extensible_capabilities
    definition_ceiling = definition.default_capabilities | definition.extensible_capabilities
    session_ceiling = brief.session_capabilities if brief.session_capabilities is not None else parent_ceiling
    task_ceiling = brief.capability_ceiling if brief.capability_ceiling is not None else definition_ceiling
    requested = definition.default_capabilities | brief.required_capabilities
    selected = requested & parent_ceiling & session_ceiling & definition_ceiling & task_ceiling
    denied = (
        parent_profile.hard_denied_capabilities
        | definition.hard_denied_capabilities
        | _CONTROL_CAPABILITIES
    )
    selected -= denied
    missing = brief.required_capabilities - selected
    if missing:
        raise SubAgentError(
            "required_capability_unavailable",
            f"TaskBrief requires unavailable capabilities: {sorted(missing)}",
        )

    child_registry = CapabilityRegistry()
    for capability_id in registry.capability_ids():
        if capability_id not in selected:
            continue
        binding = registry.get(capability_id)
        if binding is None:
            continue
        if definition.mode in {SubAgentMode.READ, SubAgentMode.PLAN} and (
            binding.policy.possible_effects & _WRITE_EFFECTS
        ):
            raise SubAgentError(
                "write_capability_forbidden",
                f"{definition.mode.value} SubAgent cannot receive {capability_id}",
            )
        child_registry.register(_scoped_binding(binding, brief))

    unknown = selected - frozenset(child_registry.capability_ids())
    if unknown:
        raise SubAgentError(
            "capability_unavailable",
            f"selected capabilities are not registered: {sorted(unknown)}",
        )
    permission_mode = max(
        (parent_profile.default_permission_profile, definition.permission_mode),
        key=_PERMISSION_RESTRICTION.__getitem__,
    )
    profile = AgentProfile(
        agent_id=f"subagent:{definition.id}:{brief.task_id}",
        default_capabilities=frozenset(child_registry.capability_ids()),
        hard_denied_capabilities=frozenset(denied - selected),
        default_permission_profile=permission_mode,
    )
    return child_registry, profile
