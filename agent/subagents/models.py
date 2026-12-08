"""Immutable contracts for isolated, task-scoped SubAgents."""

from __future__ import annotations

from .output_policy import OutputRetryPolicy
from .review import ReviewAuthority

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping


def _canonical(value: Any) -> str:
    """Encode a value as deterministic compact JSON for identity payloads.

    Args:
        value: Identity payload such as ``{"task_id": "task-chapter-review-12", "mode": "read"}``.

    Returns:
        Lowercase 64-character SHA-256 hex digest of the canonical JSON bytes.

        Unicode-preserving JSON string with sorted keys and compact separators.

    Example:
        ``_canonical({"task_id": "task-chapter-review-12", "mode": "read"})`` returns the same keys in sorted compact JSON form.
    """
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _digest(value: Any) -> str:
    """Compute the SHA-256 digest of a canonicalized value.

    Args:
        value: Structured identity payload; for a read-only review it includes the stable Task ID, resource scope, capabilities, and acceptance contract.

    Returns:
        Lowercase 64-character SHA-256 hex digest of the canonical JSON bytes.

        Lowercase 64-character hexadecimal digest.

    Example:
        ``_digest({"task_id": "task-chapter-review-12", "mode": "read"})`` returns a deterministic 64-character lowercase digest.
    """
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


class SubAgentMode(str, Enum):
    """Execution authority mode for one delegated agent.

    Example:
        mode = SubAgentMode.PLAN
    """
    READ = "read"
    PLAN = "plan"
    EXECUTE = "execute"


RESULT_KIND_BY_MODE = {
    SubAgentMode.READ: "findings",
    SubAgentMode.PLAN: "plan",
    SubAgentMode.EXECUTE: "candidate",
}


@dataclass(frozen=True)
class SubAgentDefinition:
    """Versioned role, prompt, capability ceiling, and runtime policy for a SubAgent.

    Example:
        A read-only review role can be registered as
        ``SubAgentDefinition("chapter-review", "1.0.0", SubAgentMode.READ, "reviewer", "Check chapter consistency", "Inspect the supplied chapter and cite each finding.", default_capabilities=frozenset({"memory.graph.search"}), permission_mode="read")``.

    Attributes:
        id: Stable role identifier, such as ``"chapter-review"``.
        version: Immutable definition version, such as ``"1.0.0"``.
        mode: Authority mode, such as ``SubAgentMode.READ`` for a no-write review.
        role: Short role name supplied in the delegated Task context, such as ``"reviewer"``.
        description: Host-facing description of the role, such as ``"Check chapter consistency"``.
        system_prompt: Instructions for this role, including its evidence and output requirements.
        model: Model ID or ``"default"`` for the host-selected default.
        default_capabilities: Capabilities always available to this role, for example ``frozenset({"memory.graph.search"})``.
        extensible_capabilities: Additional capabilities the host may grant to a Task for this role.
        hard_denied_capabilities: Capabilities this role cannot receive, even if a Task requests them.
        permission_mode: Tool permission policy, such as ``"read"`` for the review role.
        context_policy: Mapping controlling which host context is included in the SubAgent prompt.
        isolation: Context-isolation policy; the default is ``"isolated_context"``.
        max_turns: Positive upper bound on the SubAgent's model turns; default ``12``.
        resumable: Whether the execution-mode role can resume from a checkpoint; non-execute roles cannot set this.
        allowed_child_modes: Child delegation modes; v1 rejects any non-empty tuple.
        schema_version: Definition payload schema version; current v1 accepts ``1``.
        digest: Deterministic digest computed from all identity and scope fields; it is not a caller-supplied value.

    Args:
        id: Stable role identifier, such as ``"chapter-review"``.
        version: Definition version, such as ``"1.0.0"``.
        mode: Authority mode; use ``SubAgentMode.READ`` for a no-write consistency review.
        role: Role name used in prompts, such as ``"reviewer"``.
        description: Human-readable role purpose.
        system_prompt: Role-specific instructions, including requirements to cite chapter evidence.
        model: Model ID, or ``"default"`` to inherit the host model.
        default_capabilities: Capability IDs always available to this role.
        extensible_capabilities: Capability IDs that the host may grant within the definition's ceiling.
        hard_denied_capabilities: Capability IDs that are never granted to this role.
        permission_mode: Permission policy used when constructing the role's ToolRuntime.
        context_policy: Host context-selection rules for the delegated Task.
        isolation: Context isolation mode; the supported default is ``"isolated_context"``.
        max_turns: Positive maximum number of model turns.
        resumable: Set only for an execute-mode role that can resume durable work.
        allowed_child_modes: Must be empty in v1 because nested SubAgents are unsupported.
        schema_version: Must be ``1`` for this definition schema.
        digest: Computed identity digest; callers cannot supply or override it.
    """
    id: str
    version: str
    mode: SubAgentMode
    role: str
    description: str
    system_prompt: str
    model: str = "default"
    default_capabilities: frozenset[str] = frozenset()
    extensible_capabilities: frozenset[str] = frozenset()
    hard_denied_capabilities: frozenset[str] = frozenset()
    permission_mode: str = "auto"
    context_policy: Mapping[str, Any] = field(default_factory=dict)
    isolation: str = "isolated_context"
    max_turns: int = 12
    resumable: bool = False
    allowed_child_modes: tuple[SubAgentMode, ...] = ()
    schema_version: int = 1
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        """Normalize enums/sets, validate v1 restrictions, freeze policy, and digest identity.

        Returns:
            ``None`` after enum and set normalization, context-policy freezing, and
            identity digest calculation have completed.

            None; normalized values and immutable context policy are stored on the object.

        Raises:
            ValueError: If identity/prompt fields are empty, limits invalid, non-execute
            mode is resumable, or child delegation is requested.

        Example:
            SubAgentDefinition("planner", "1.0.0", SubAgentMode.PLAN, "planner", "Plan", "Prompt")
        """
        object.__setattr__(self, "mode", SubAgentMode(self.mode))
        object.__setattr__(self, "default_capabilities", frozenset(self.default_capabilities))
        object.__setattr__(self, "extensible_capabilities", frozenset(self.extensible_capabilities))
        object.__setattr__(self, "hard_denied_capabilities", frozenset(self.hard_denied_capabilities))
        object.__setattr__(self, "allowed_child_modes", tuple(SubAgentMode(v) for v in self.allowed_child_modes))
        if not all((self.id, self.version, self.role, self.description, self.system_prompt, self.model)):
            raise ValueError("SubAgent definition identity and prompt fields are required")
        if self.max_turns <= 0 or self.schema_version != 1:
            raise ValueError("invalid SubAgent definition limits or schema version")
        if self.mode != SubAgentMode.EXECUTE and self.resumable:
            raise ValueError("only execute definitions may be resumable")
        if self.allowed_child_modes:
            raise ValueError("v1 SubAgents cannot delegate child agents")
        object.__setattr__(self, "context_policy", MappingProxyType(dict(self.context_policy)))
        object.__setattr__(self, "digest", _digest(self.identity_payload()))

    def identity_payload(self) -> dict[str, Any]:
        """Return the canonical, JSON-ready identity fields used for the digest.

        Returns:
            Mapping with role/prompt/model, sorted capability lists, permission/context
            policy, isolation, turn limits, and mode flags.

        Example:
            payload = definition.identity_payload()
        """
        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "version": self.version,
            "mode": self.mode.value,
            "role": self.role,
            "description": self.description,
            "system_prompt": self.system_prompt,
            "model": self.model,
            "default_capabilities": sorted(self.default_capabilities),
            "extensible_capabilities": sorted(self.extensible_capabilities),
            "hard_denied_capabilities": sorted(self.hard_denied_capabilities),
            "permission_mode": self.permission_mode,
            "context_policy": dict(self.context_policy),
            "isolation": self.isolation,
            "max_turns": self.max_turns,
            "resumable": self.resumable,
            "allowed_child_modes": [item.value for item in self.allowed_child_modes],
        }


@dataclass(frozen=True)
class TaskBrief:
    """Host-generated bounded task, resource scope, inputs, and acceptance contract.

    Example:
        ``TaskBrief("task-chapter-review-12", "session-novel-17", "Check ch.00012 for entity-name consistency.", SubAgentMode.READ, read_resources=("chapters/ch.00012.md",), input_revisions={"chapters/ch.00012.md": "rev-12"})`` binds the review to one chapter revision.

    Attributes:
        task_id: Stable delegated Task identity, such as ``"task-chapter-review-12"``.
        session_id: Owning MainAgent Session, such as ``"session-novel-17"``.
        goal: Bounded work requested of the SubAgent, such as ``"Check ch.00012 for entity-name consistency."``.
        mode: Authority mode, such as ``SubAgentMode.READ`` for a no-write review.
        input_artifacts: Host-provided artifact descriptors; a chapter review may receive ``({"path": "chapters/ch.00012.md", "revision": "rev-12"},)``.
        required_capabilities: Capabilities the Task needs, such as ``frozenset({"memory.graph.search"})``.
        capability_ceiling: ``frozenset[str] | None`` Shape: ``frozenset[str] | None``; example value shape: ``None``.
        session_capabilities: ``frozenset[str] | None`` Shape: ``frozenset[str] | None``; example value shape: ``None``.
        read_resources: Resources this Task may inspect, such as ``("chapters/ch.00012.md",)``.
        write_resources: Resources this Task may modify; a read-only review uses the empty tuple.
        input_revisions: Revisions bound to the input snapshot, such as ``{"chapters/ch.00012.md": "rev-12"}``.
        acceptance_spec: Host-owned checks for the result, such as requiring cited chapter evidence for every reported name conflict.
        timeout_seconds: ``float`` Shape: ``float``; example value shape: ``0.5``.
        max_iterations: ``int`` Shape: ``int``; example value shape: ``1``.
        nesting_depth: ``int`` Shape: ``int``; example value shape: ``1``.
        parent_agent_run_id: ``str | None`` Shape: ``str | None``; example value shape: ``None``.
        revision_feedback: Prior acceptance feedback supplied when the Task is retried; empty on the initial attempt.
        review_authority: Optional host review authority. None preserves legacy
            terminal submission and identity shape; explicit user/main_agent is immutable.
        digest: Deterministic digest computed from all identity and scope fields; it is not a caller-supplied value.

    Args:
        task_id: Stable delegated Task identity, such as ``"task-chapter-review-12"``.
        session_id: Owning MainAgent Session, such as ``"session-novel-17"``.
        goal: Bounded work request, such as ``"Check ch.00012 for entity-name consistency."``.
        mode: Authority mode; use ``SubAgentMode.READ`` for a no-write consistency review.
        input_artifacts: Tuple of host-owned artifact descriptors, such as ``({"path": "chapters/ch.00012.md", "revision": "rev-12"},)``.
        required_capabilities: Capabilities needed by the Task, such as ``frozenset({"memory.graph.search"})``.
        capability_ceiling: ``frozenset[str] | None``; for example: ``capability_ceiling=None``.
        session_capabilities: ``frozenset[str] | None``; for example: ``session_capabilities=None``.
        read_resources: Resource IDs the Task may inspect, such as ``("chapters/ch.00012.md",)``.
        write_resources: Resource IDs the Task may change; leave empty for a read-only review.
        input_revisions: Revisions bound to the supplied artifact snapshot, such as ``{"chapters/ch.00012.md": "rev-12"}``.
        acceptance_spec: Host-owned acceptance rules, such as requiring each reported conflict to cite a sentence from the chapter.
        timeout_seconds: ``float``; for example: ``timeout_seconds=0.5``.
        max_iterations: ``int``; for example: ``max_iterations=1``.
        nesting_depth: ``int``; for example: ``nesting_depth=1``.
        parent_agent_run_id: ``str | None``; for example: ``parent_agent_run_id=None``.
        revision_feedback: Prior verifier feedback for a revision attempt; empty for the first attempt.
        digest: Computed identity digest; callers cannot supply or override it.
    """
    task_id: str
    session_id: str
    goal: str
    mode: SubAgentMode
    input_artifacts: tuple[Mapping[str, Any], ...] = ()
    required_capabilities: frozenset[str] = frozenset()
    capability_ceiling: frozenset[str] | None = None
    session_capabilities: frozenset[str] | None = None
    read_resources: tuple[str, ...] = ()
    write_resources: tuple[str, ...] = ()
    input_revisions: Mapping[str, str] = field(default_factory=dict)
    acceptance_spec: Mapping[str, Any] = field(default_factory=dict)
    timeout_seconds: float = 300.0
    max_iterations: int = 12
    nesting_depth: int = 0
    parent_agent_run_id: str | None = None
    revision_feedback: Mapping[str, Any] = field(default_factory=dict)
    output_retry_policy: OutputRetryPolicy | None = None
    review_authority: ReviewAuthority | None = None
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        """Normalize collections, enforce v1 isolation limits, freeze mappings, and digest.

        Returns:
            ``None`` after capability and scope collections are normalized,
            mappings frozen, v1 isolation constraints checked, and digest calculated.

            None; collection fields are immutable snapshots.

        Raises:
            ValueError: If task/session/goal is absent, limits invalid, or nesting is
            requested in the current v1 contract.

        Example:
            TaskBrief("t1", "s1", "Inspect API", SubAgentMode.READ)
        """
        if isinstance(self.output_retry_policy, Mapping):
            object.__setattr__(self, "output_retry_policy", OutputRetryPolicy(**self.output_retry_policy))
        if self.review_authority is not None:
            object.__setattr__(self, 'review_authority', ReviewAuthority(self.review_authority))
        object.__setattr__(self, "mode", SubAgentMode(self.mode))
        object.__setattr__(self, "required_capabilities", frozenset(self.required_capabilities))
        if self.capability_ceiling is not None:
            object.__setattr__(self, "capability_ceiling", frozenset(self.capability_ceiling))
        if self.session_capabilities is not None:
            object.__setattr__(self, "session_capabilities", frozenset(self.session_capabilities))
        object.__setattr__(self, "read_resources", tuple(self.read_resources))
        object.__setattr__(self, "write_resources", tuple(self.write_resources))
        if not self.task_id or not self.session_id or not self.goal.strip():
            raise ValueError("TaskBrief task_id, session_id and goal are required")
        if self.timeout_seconds <= 0 or self.max_iterations <= 0 or self.nesting_depth < 0:
            raise ValueError("invalid TaskBrief limits")
        if self.nesting_depth:
            raise ValueError("v1 SubAgent nesting is not supported")
        object.__setattr__(self, "input_artifacts", tuple(MappingProxyType(dict(v)) for v in self.input_artifacts))
        object.__setattr__(self, "input_revisions", MappingProxyType(dict(self.input_revisions)))
        object.__setattr__(self, "acceptance_spec", MappingProxyType(dict(self.acceptance_spec)))
        object.__setattr__(self, "revision_feedback", MappingProxyType(dict(self.revision_feedback)))
        object.__setattr__(self, "digest", _digest(self.identity_payload()))

    def identity_payload(self) -> dict[str, Any]:
        """Return all task/scope fields included in the stable TaskBrief digest.

        Args:
            None; identity is derived solely from this immutable input.

        Returns:
            JSON-ready mapping with inputs, capability ceilings, resource lists,
            acceptance data, limits, parent identity, and revision feedback.
            Optional recovery/review declarations appear only when supplied;
            absent declarations preserve the legacy identity shape.

        Raises:
            None; validated fields are exported without external lookups.

        Transactions:
            Pure computation, with no model, tool or storage effects.

        Example:
            payload = brief.identity_payload()
        """
        return {
            "task_id": self.task_id,
            "session_id": self.session_id,
            "goal": self.goal,
            "mode": self.mode.value,
            "input_artifacts": [dict(v) for v in self.input_artifacts],
            "required_capabilities": sorted(self.required_capabilities),
            "capability_ceiling": None if self.capability_ceiling is None else sorted(self.capability_ceiling),
            "session_capabilities": None if self.session_capabilities is None else sorted(self.session_capabilities),
            "read_resources": list(self.read_resources),
            "write_resources": list(self.write_resources),
            "input_revisions": dict(self.input_revisions),
            "acceptance_spec": dict(self.acceptance_spec),
            "timeout_seconds": self.timeout_seconds,
            "max_iterations": self.max_iterations,
            "nesting_depth": self.nesting_depth,
            "parent_agent_run_id": self.parent_agent_run_id,
            "revision_feedback": dict(self.revision_feedback),
            **({"output_retry_policy": self.output_retry_policy.to_dict()} if self.output_retry_policy is not None else {}),
            **({'review_authority': self.review_authority.value} if self.review_authority is not None else {}),
        }

    def prompt_payload(self) -> str:
        """Serialize the TaskBrief in the host-marked prompt envelope.

        Returns:
            Lowercase 64-character SHA-256 hex digest of the canonical JSON bytes.

            String containing compact canonical JSON and the task brief digest.

        Example:
            prompt_block = brief.prompt_payload()
        """
        payload = self.identity_payload()
        payload["task_brief_digest"] = self.digest
        return (
            '<task_brief host_generated="true">\n'
            + _canonical(payload)
            + "\n</task_brief>"
        )

    @classmethod
    def from_identity_payload(cls, value: Mapping[str, Any]) -> "TaskBrief":
        """Reconstruct a TaskBrief from its identity mapping.

        Args:
            value: Complete identity payload returned by ``identity_payload``; it includes required constructor fields and the saved chapter/resource scope.

        Returns:
            A validated ``TaskBrief`` with its canonical identity digest recomputed.

            Validated TaskBrief with a recomputed digest.

        Example:
            brief = TaskBrief.from_identity_payload(payload)
        """
        return cls(**dict(value))


@dataclass(frozen=True)
class StructuredSubAgentResult:
    """Mode-specific submitted result plus evidence and self-assessment metadata.

    Example:
        A read-only chapter review submits ``StructuredSubAgentResult("findings", "Found one name mismatch in ch.00012.", {"findings": [{"claim": "林晚 is called 林婉 in the final paragraph", "evidence": "林婉推开了门。"}]})`` for external acceptance.

    Attributes:
        kind: Result category selected for the Agent mode, for example ``"findings"`` for read mode.
        summary: Human-readable outcome, such as ``"Found one name mismatch in ch.00012."``.
        payload: Mode-specific findings, plan, or candidate data; findings should carry their cited prose evidence.
        artifact_ids: IDs of artifacts produced by the SubAgent; empty when the review produces no saved artifact.
        claimed_checks: Acceptance checks the SubAgent says it completed, each with its evidence.
        self_assessment: Agent-reported coverage or confidence metadata, kept separate from external acceptance.
        remaining_risks: Unresolved review concerns, such as ``("The final paragraph may contain another spelling variant.",)``.

    Args:
        kind: Result category required by the delegated mode, such as ``"findings"`` for READ.
        summary: Non-empty outcome summary, such as ``"Found one name mismatch in ch.00012."``.
        payload: Mode-specific result data, such as a findings list with the mismatched name and cited sentence.
        artifact_ids: Produced artifact IDs, or an empty tuple when none were saved.
        claimed_checks: Checks the Agent claims to have completed, with evidence for each claim.
        self_assessment: Agent-reported coverage metadata, not the host acceptance decision.
        remaining_risks: Explicit unresolved concerns; each item should name a concrete uncertainty.
    """
    kind: str
    summary: str
    payload: Mapping[str, Any]
    artifact_ids: tuple[str, ...] = ()
    claimed_checks: tuple[Mapping[str, Any], ...] = ()
    self_assessment: Mapping[str, Any] = field(default_factory=dict)
    remaining_risks: tuple[str, ...] = ()
    host_checks: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate result kind/summary and freeze nested top-level mappings.

        Returns:
            ``None`` after the payload, self-assessment, and claimed-check mappings
            are copied into read-only views and sequence fields are stored as tuples.

            None; mapping fields become read-only and sequence fields become tuples.

        Raises:
            ValueError: If kind is unsupported or summary is blank.

        Example:
            StructuredSubAgentResult("plan", "Proposed plan", {"steps": []})
        """
        if self.kind not in {"findings", "plan", "candidate", "memory_edit"} or not self.summary.strip():
            raise ValueError("invalid structured SubAgent result")
        object.__setattr__(self, "host_checks", MappingProxyType(dict(self.host_checks)))
        object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))
        object.__setattr__(self, "claimed_checks", tuple(MappingProxyType(dict(v)) for v in self.claimed_checks))
        object.__setattr__(self, "self_assessment", MappingProxyType(dict(self.self_assessment)))
        object.__setattr__(self, "remaining_risks", tuple(self.remaining_risks))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready result mapping with pending external acceptance status.

        Returns:
            JSON-ready mapping with kind, summary, payload, artifact IDs, claimed checks, self-assessment, risks, and the pending external-acceptance marker.

            Mapping with kind, summary, payload, artifact IDs, claimed checks,
            self-assessment, risks, and acceptance_status.

        Example:
            payload = result.to_dict()
        """
        return {
            "kind": self.kind,
            "summary": self.summary,
            "payload": dict(self.payload),
            **({"host_checks": dict(self.host_checks)} if self.host_checks else {}),
            "artifact_ids": list(self.artifact_ids),
            "claimed_checks": [dict(item) for item in self.claimed_checks],
            "self_assessment": dict(self.self_assessment),
            "remaining_risks": list(self.remaining_risks),
            "acceptance_status": "not_required" if self.kind == "memory_edit" else "pending_external_acceptance",
        }
