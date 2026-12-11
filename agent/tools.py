"""Tool Runtime 的契约、capability catalog、视图、权限判断和 dispatch。

模型可见 schema、宿主 handler、静态执行上界和单次调用评估被刻意分离。
AgentProfile 拥有明确的默认能力；动态 Skill 只能从 extensible 集合申请增量。
"""
from __future__ import annotations

from agent.human_review import HumanReviewRequest
from agent.user_question import UserQuestion
from agent.mailbox import ToolQuestion
from dataclasses import asdict
from agent.tool_effects import ToolEffectKind, ToolEffectVerifier, ToolEffectPort, ProcessHandleState

import asyncio
import hashlib
import inspect
import json
import re
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Awaitable, Callable, Literal, Mapping, Protocol, Sequence


from agent.execution.errors import (
    ActionDenied, ErrorKind, ExecutionPolicyError, InvalidArguments, ToolCallRejected,
    tool_failure_disposition,
)
from agent.tool_arguments import normalize_arguments, validate_schema_definition

EFFECTS = frozenset({
    "metadata", "instruction", "read", "write", "execute", "network",
})
SENSITIVITIES = frozenset({"normal", "sensitive", "secret"})
REVERSIBILITIES = frozenset({
    "not_applicable", "reversible", "compensatable", "irreversible", "unknown",
})
RISK_LEVELS = frozenset({"low", "medium", "high", "critical"})
PERMISSION_MODES = frozenset({"auto", "ask", "manual", "bypass_permissions"})
TOOL_EXECUTION_MODES = frozenset({"inline", "durable"})
TOOL_DELIVERIES = frozenset({"wait", "background"})

_TOOL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_AUTO_GUARD_FLAGS = frozenset({
    "destructive",
    "secret_data_egress",
    "privilege_escalation",
    "protected_path",
    "production_target",
    "shared_infrastructure",
    "unresolved_target",
    "untrusted_code",
})


def _validate_schema_value(value: Any, schema: Mapping[str, Any], path: str) -> None:
    """Validate one value recursively against the Runtime's schema subset.

    Supported keywords are ``type``, ``enum``, object ``properties`` and
    ``required``, ``additionalProperties``, and array ``items``. This is the
    deterministic subset used by Tool contracts, not a general JSON Schema
    implementation. ``path`` tracks the current JSON location for useful
    argument errors.

    Args:
        value: Value being checked. Shape: any JSON-compatible value; e.g.
            ``{"path": "drafts/ch.00012.md", "offset": -1}``.
        schema: Schema node at this level. Shape: ``Mapping[str, Any]``; e.g.
            ``{"type": "object", "required": ["offset"]}``.
        path: JSON path used in a validation error. Shape: ``str``; e.g.
            ``"$.offset"`` for the offset field of a Tool call.

    Returns:
        ``None`` when the value satisfies this schema node.

    Raises:
        InvalidArguments: If the value violates a declared type, enum, required
            field, or additional-properties constraint. The error carries the
            most specific path available.
        ValueError: If the schema structure itself is malformed.

    Example:
        Checking ``{"path": "drafts/ch.00012.md", "offset": -1}`` against an
        object schema whose ``offset`` property is an integer passes the object
        shape check, then rejects the boolean/string/type mismatch at
        ``$.offset``. An integer ``-1`` passes this structural check; a
        filesystem semantic validator is responsible for rejecting a negative
        offset.
    """

    if "enum" in schema and value not in schema["enum"]:
        raise InvalidArguments(path, f"must be one of {schema['enum']!r}")
    expected = schema.get("type")
    valid = {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "null": value is None,
        None: True,
    }
    if not valid[expected]:
        raise InvalidArguments(path, f"does not match schema type {expected!r}")
    if expected == "object" and isinstance(value, dict):
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(properties, Mapping) or not isinstance(required, list):
            raise ValueError(f"{path} has an invalid object schema")
        missing = [name for name in required if name not in value]
        if missing:
            raise InvalidArguments(f"{path}.{missing[0]}", "required field is missing")
        if schema.get("additionalProperties") is False:
            extras = set(value) - set(properties)
            if extras:
                raise InvalidArguments(f"{path}.{sorted(extras)[0]}", "unexpected field")
        for name, child in value.items():
            child_schema = properties.get(name)
            if child_schema is not None:
                if not isinstance(child_schema, Mapping):
                    raise ValueError(f"{path}.{name} has an invalid schema")
                _validate_schema_value(child, child_schema, f"{path}.{name}")
    elif expected == "array" and isinstance(value, list) and "items" in schema:
        item_schema = schema["items"]
        if not isinstance(item_schema, Mapping):
            raise ValueError(f"{path} has an invalid item schema")
        for index, item in enumerate(value):
            _validate_schema_value(item, item_schema, f"{path}[{index}]")


def validate_json_schema(value: Any, schema: Mapping[str, Any]) -> None:
    """Validate a Tool value against the supported JSON Schema subset.

    This function validates the schema definition before checking the value,
    and never coerces or mutates the input. Safe coercion belongs to
    ``normalize_arguments`` and semantic rules belong to the ToolPolicy
    validator.

    Raises:
        ValueError: The schema definition itself is malformed.
        InvalidArguments: The value violates the schema, with its JSON path.

    Args:
        value: JSON-compatible value to validate; shape follows the schema.
            For the chapter filesystem read Tool, an example is
            ``{"path": "drafts/ch.00012.md", "offset": 0}``.
        schema: Supported JSON Schema mapping. Shape: ``Mapping[str, Any]``;
            e.g. an object schema requiring string ``path`` and integer
            ``offset`` properties.

    Returns:
        ``None`` when the definition and value are valid.

    Example:
        The chapter read arguments above pass an object schema requiring
        ``path`` and ``offset``. If ``offset`` is the string ``"0"``, this
        function raises ``InvalidArguments``; callers that allow safe coercion
        normalize first and then call this validator.
    """

    validate_schema_definition(schema)
    _validate_schema_value(value, schema, "$")


@dataclass(frozen=True)
class ToolDefinition:
    """Describe the provider-facing schema for one callable Tool.

    A definition describes only the model call protocol. Its handler and host
    authorization policy live on ``ToolBinding`` and are not serialized to the
    provider.

    Attributes:
        name: Provider-facing function name; shape ``str``. In the serialization
            test it is ``"lookup"``.
        description: Guidance shown to the model for choosing/calling the
            function; shape ``str``. The test uses ``"lookup a value"``.
        input_schema: Object-shaped JSON Schema for arguments; shape ``dict``.
            The test schema requires an integer ``value`` field.
        output_schema: Optional schema for validating handler output; shape
            ``dict | None``. ``None`` means this definition does not declare an
            output schema.
        schema_version: Version of the Tool schema contract; shape ``str``.
            The current default is ``"1"``.
        model_input_schema: Optional stricter provider-facing argument
            contract. When supplied, the model advertisement and model-request
            validation use this schema while the runtime keeps validating the
            broader compatibility ``input_schema``; shape ``dict | None``.

    Example:
        The model-facing serialization test defines a simple lookup Tool and
        verifies the provider receives its argument schema under the function::

            definition = ToolDefinition(
                name="lookup",
                description="lookup a value",
                input_schema={
                    "type": "object",
                    "properties": {"value": {"type": "integer"}},
                    "required": ["value"],
                },
            )
            provider_tool = definition.to_openai_schema()
            # provider_tool["function"]["parameters"]["required"] == ["value"]

    Args:
        name: Valid provider function name, such as ``"lookup"`` for the test's
            value lookup Tool.
        description: Model-facing explanation, such as ``"lookup a value"``.
        input_schema: JSON Schema object describing model arguments; for the
            test, require an integer field named ``value``.
        output_schema: Optional JSON Schema for handler output; pass ``None``
            when the output is not validated by a declared schema.
        schema_version: Version label for schema evolution; omit it to use the
            current default ``"1"``.
        model_input_schema: Optional strict model-call contract for Tools whose
            runtime compatibility schema must accept older persisted callers;
            pass ``None`` when both surfaces are identical.
    """

    name: str
    description: str
    input_schema: dict
    output_schema: dict | None = None
    schema_version: str = "1"
    model_input_schema: dict | None = None

    def __post_init__(self):
        """Reject invalid function names and non-object input schemas.

        Raises:
            ValueError: If the name is not provider-compatible or the lookup
                schema's root is not ``{"type": "object"}``. For example,
                using ``{"type": "string"}`` as the root is rejected before
                registration.

        Returns:
            ``None`` for a valid declaration; the method validates the stored name and schema in place and returns no normalized tool.

        Example:
            ``definition = ToolDefinition(name="lookup", description="lookup a value", input_schema={"type": "object"})``
            ``definition.name == "lookup"``; using ``{"type": "string"}`` as the root raises ``ValueError``.
        """

        if not _TOOL_NAME_RE.fullmatch(self.name):
            raise ValueError(f"invalid tool name: {self.name!r}")
        if self.input_schema.get("type") != "object":
            raise ValueError(f"tool {self.name!r} input_schema must have type='object'")
        if (
            self.model_input_schema is not None
            and self.model_input_schema.get("type") != "object"
        ):
            raise ValueError(
                f"tool {self.name!r} model_input_schema must have type='object'"
            )

    @property
    def provider_input_schema(self) -> dict:
        """Return the argument contract advertised to the model.

        Returns:
            The stricter ``model_input_schema`` when one is declared, otherwise
            the runtime ``input_schema``. For the author edit Tool this is the
            patch-only contract; for an ordinary Tool it is the same schema
            used by runtime validation.
        """
        return self.model_input_schema or self.input_schema

    def to_openai_schema(self) -> dict:
        """Convert this definition into a provider function-tool schema.

        Host policy, capability identity, and handler are intentionally omitted;
        the provider sees only the name, description, and argument parameters.

        Returns:
            ``{"type": "function", "function": {"name": str,
            "description": str, "parameters": dict}}``. For the lookup test,
            ``function.name`` is ``"lookup"`` and ``function.parameters`` is
            the object schema requiring integer ``value``.

        Example:
            ``provider_tool = definition.to_openai_schema()``
            ``provider_tool["function"]["name"] == "lookup"``
            ``provider_tool["function"]["parameters"]["required"] == ["value"]``
        """

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.provider_input_schema,
            },
        }


@dataclass(frozen=True)
class ActionAssessment:
    """Describe the concrete effects and risks of one normalized Tool call.

    ``ToolPolicy`` supplies the static ceiling; its analyzer resolves the
    current arguments and caller context into this assessment. The runtime uses
    it as authorization input and persists it with durable prepared calls.

    Attributes:
        effects: Closed-set effects caused by the call; shape
            ``frozenset[str]``. Writing a draft uses ``frozenset({"write"})``.
        resource_domains: Resource categories touched; shape
            ``frozenset[str]``. The built-in filesystem policy uses
            ``frozenset({"local_filesystem"})``.
        resolved_resources: Canonical resources resolved from arguments and
            workspace scope; shape ``tuple[str, ...]``. A draft write identifies
            a resource such as ``filesystem:/srv/novels/novel7/drafts/ch.00012.md#write``.
        sensitivity: Data sensitivity classification; shape ``str``. An
            ordinary draft path uses the normal classification.
        reversibility: Whether the assessed change can be undone; shape ``str``.
            A filesystem write is classified as ``"reversible"``.
        risk_flags: Additional conditions found while resolving the target;
            shape ``frozenset[str]``. A protected path may add
            ``"protected_path"``; an ordinary draft path has no such flag.
        risk_level: Runtime risk classification; shape ``str``. A filesystem
            write is ``"medium"`` under the built-in policy.
        requested_permissions: Exact permission strings implied by resolved
            resources; shape ``tuple[str, ...]``. A draft write requests a value
            of the form ``filesystem.write:<canonical-resource>``.
        summary: Human-readable account of the assessed operation; shape
            ``str``. One draft target is summarized as
            ``"write 1 scoped filesystem target(s)"``.
        assessment_fingerprint: Digest tying the assessment to capability and
            arguments; shape ``str``. Recomputed when durable receipt policy is
            revalidated.
        execution_mode: Selected Tool execution mode; shape ``str``. The default
            filesystem policy leaves it ``"inline"`` unless an analyzer selects
            another supported mode.

    Example:
        Assessing a write to chapter 12's draft produces a medium-risk,
        reversible filesystem operation with a canonical workspace resource::

            policy = platform._filesystem_policy(write=True)
            assessment = policy.assess(
                {"path": "drafts/ch.00012.md"}, tool_call_context
            )
            # assessment.effects == frozenset({"write"})
            # assessment.resource_domains == frozenset({"local_filesystem"})
            # assessment.risk_level == "medium"
            # assessment.resolved_resources[0].endswith("#write")

    Args:
        effects: Effect names from the runtime's closed effect set; for a draft
            edit, use ``frozenset({"write"})``.
        resource_domains: Resource domains resolved by the policy; the built-in
            draft policy uses ``frozenset({"local_filesystem"})``.
        resolved_resources: Canonical paths/targets found for this call; a
            draft edit resolves ``drafts/ch.00012.md`` to its workspace-scoped
            ``#write`` resource key.
        sensitivity: Supported sensitivity label; ordinary draft content uses
            ``"normal"``.
        reversibility: Supported reversibility label; a draft edit uses
            ``"reversible"``.
        risk_flags: Additional flags discovered by the analyzer; a protected
            directory such as ``.env`` may add ``"protected_path"``.
        risk_level: Supported risk label; the built-in draft write policy uses
            ``"medium"``.
        requested_permissions: Exact permission request strings for each
            resolved target, such as ``filesystem.write:<resource>``.
        summary: Human-readable description of the assessed operation; for one
            draft path the policy reports ``"write 1 scoped filesystem target(s)"``.
        assessment_fingerprint: Fingerprint computed by the analyzer from the
            capability ID and call arguments; do not invent one independently.
        execution_mode: Supported mode selected by policy; use the policy's
            assessment value, which defaults to ``"inline"``.
    """

    effects: frozenset[str]
    resource_domains: frozenset[str] = frozenset()
    resolved_resources: tuple[str, ...] = ()
    sensitivity: str = "normal"
    reversibility: str = "unknown"
    risk_flags: frozenset[str] = frozenset()
    risk_level: str = "medium"
    requested_permissions: tuple[str, ...] = ()
    summary: str = ""
    assessment_fingerprint: str = ""
    execution_mode: str = "inline"

    def __post_init__(self):
        """Reject effects and classifications outside the runtime vocabularies.

        Raises:
            ValueError: If an effect, sensitivity, reversibility, risk level,
                or execution mode is not in the corresponding runtime set. For
                example, ``risk_level="urgent"`` is rejected rather than
                silently treated as a known risk category.

        Returns:
            ``None`` when all effects and classifications are in the runtime vocabularies; otherwise construction raises ``ValueError``.

        Example:
            ``assessment = ActionAssessment(effects=frozenset({"write"}), risk_level="medium")``
            ``assessment.risk_level == "medium"``; ``risk_level="urgent"`` raises ``ValueError``.
        """

        unknown = self.effects - EFFECTS
        if unknown:
            raise ValueError(f"unknown tool effects: {sorted(unknown)}")
        if self.sensitivity not in SENSITIVITIES:
            raise ValueError(f"unknown sensitivity: {self.sensitivity!r}")
        if self.reversibility not in REVERSIBILITIES:
            raise ValueError(f"unknown reversibility: {self.reversibility!r}")
        if self.risk_level not in RISK_LEVELS:
            raise ValueError(f"unknown risk level: {self.risk_level!r}")
        if self.execution_mode not in TOOL_EXECUTION_MODES:
            raise ValueError(f"unknown tool execution mode: {self.execution_mode!r}")


ActionAnalyzer = Callable[[dict, "ToolCallContext"], ActionAssessment]


class ToolArgumentValidator(Protocol):
    """Validate normalized arguments without effects or permission decisions.

    Example:
        ``item = ToolArgumentValidator()``
    """

    def __call__(self, arguments: dict, context: "ToolCallContext") -> None:
        """Reject invalid or out-of-scope arguments before assessment.

        Implementations are pure preflight checks: they inspect normalized arguments
        and host context but do not perform the Tool effect or make permission
        decisions. ``ToolRuntime.prepare`` runs validation before assessment and grant
        lookup.

        Args:
            arguments: Normalized root object; a filesystem read can receive ``{"path": "drafts/ch.00012.md", "offset": -1}``.
            context: Host-created run, session, ToolView, capability, and scope identity used to validate the chapter path.

        Returns:
            ``None`` when arguments are structurally valid and in scope.

        Raises:
            InvalidArguments: A value violates the Tool contract; a negative offset can raise ``InvalidArguments("$.offset", "must be non-negative")``.
            ActionDenied: The requested resource is outside the host's allowed scope.

        Example:
            For ``{"path": "drafts/ch.00012.md", "offset": -1}``, a filesystem validator raises ``InvalidArguments("$.offset", "must be non-negative")`` before an approval or durable Tool Run is created. Offset ``0`` returns ``None`` and permits policy assessment.
        """
        ...


def assessment_to_dict(assessment: ActionAssessment) -> dict[str, Any]:
    """Serialize all assessment fields for a durable host receipt.

    Set-valued fields are sorted into lists for deterministic JSON encoding;
    tuple-valued fields become lists. This representation is host metadata and
    is not part of the model-facing ``ToolResult.to_dict()``.

    Args:
        assessment: Policy result for one resolved Tool request; shape
            ``ActionAssessment``. For example, the filesystem assessment for a
            chapter draft write has the ``write`` effect, one resolved ``#write``
            resource, and medium risk.

    Returns:
        ``dict[str, Any]`` with all eleven assessment fields. The chapter draft
        example encodes ``effects`` as ``["write"]``,
        ``resource_domains`` as ``["local_filesystem"]``, and the single
        resolved resource as a one-item list; the fingerprint and execution
        mode are preserved as strings.

    Example:
        ``stored = assessment_to_dict(assessment)``
        ``stored["risk_level"] == "medium"``
        ``stored["resolved_resources"][0].endswith("#write")``
    """

    return {
        "effects": sorted(assessment.effects),
        "resource_domains": sorted(assessment.resource_domains),
        "resolved_resources": list(assessment.resolved_resources),
        "sensitivity": assessment.sensitivity,
        "reversibility": assessment.reversibility,
        "risk_flags": sorted(assessment.risk_flags),
        "risk_level": assessment.risk_level,
        "requested_permissions": list(assessment.requested_permissions),
        "summary": assessment.summary,
        "assessment_fingerprint": assessment.assessment_fingerprint,
        "execution_mode": assessment.execution_mode,
    }


def assessment_from_dict(value: Mapping[str, Any]) -> ActionAssessment:
    """Restore a persisted assessment without re-running a policy analyzer.

    Args:
        value: Persisted assessment mapping, usually nested in a prepared Tool
            receipt; shape ``Mapping[str, Any]``. For the draft-write example,
            ``effects`` and ``resource_domains`` are lists and
            ``resolved_resources`` contains the workspace-scoped ``#write`` key.

    Returns:
        Reconstructed ``ActionAssessment`` with list fields restored as
        ``frozenset`` or ``tuple``. The chapter draft receipt again has
        ``effects == frozenset({"write"})`` and ``risk_level == "medium"``.

    Raises:
        ValueError: If the persisted mapping contains an effect or classification
            outside the runtime's supported assessment values.

    Example:
        ``restored = assessment_from_dict(stored)``
        ``restored.resolved_resources[0].endswith("#write")``
    """

    return ActionAssessment(
        effects=frozenset(value.get("effects") or ()),
        resource_domains=frozenset(value.get("resource_domains") or ()),
        resolved_resources=tuple(value.get("resolved_resources") or ()),
        sensitivity=str(value.get("sensitivity") or "normal"),
        reversibility=str(value.get("reversibility") or "unknown"),
        risk_flags=frozenset(value.get("risk_flags") or ()),
        risk_level=str(value.get("risk_level") or "medium"),
        requested_permissions=tuple(value.get("requested_permissions") or ()),
        summary=str(value.get("summary") or ""),
        assessment_fingerprint=str(value.get("assessment_fingerprint") or ""),
        execution_mode=str(value.get("execution_mode") or "inline"),
    )


@dataclass(frozen=True)
class ToolPolicy:
    """Declare a capability's effects and the policy used to assess each call.

    ``possible_effects`` and ``resource_domains`` describe the binding's static
    scope. An optional analyzer resolves a particular normalized request into
    an ``ActionAssessment``. An optional validator rejects malformed or
    semantically invalid normalized arguments before assessment; permission
    grants cannot override its ``InvalidArguments`` or ``ActionDenied``. A
    ``progress_role="poll"`` only classifies successful polling as hint-only
    evidence: it grants no authority, changes no execution mode, and never
    exempts errors.

    Attributes:
        possible_effects: Closed-set effects a Tool may perform; shape
            ``frozenset[str]``. The scoped filesystem write policy declares
            ``frozenset({"write"})``.
        resource_domains: Domains this capability can touch; shape
            ``frozenset[str]``. Filesystem bindings use
            ``frozenset({"local_filesystem"})``.
        default_risk: Fallback risk label when no analyzer supplies one; shape
            ``str``. Filesystem writes default to ``"medium"``.
        reversibility: Fallback reversibility label; shape ``str``. Draft file
            writes are ``"reversible"``.
        analyzer: Optional callback resolving arguments/context to an
            ``ActionAssessment``; shape ``ActionAnalyzer | None``. The filesystem
            policy's analyzer resolves each path to a workspace-scoped resource.
        sandbox_profile: Optional runtime isolation profile; shape
            ``str | None``. Filesystem bindings use ``"workspace-filesystem"``.
        timeout_ms: Optional per-capability execution limit in milliseconds;
            shape ``int | None``. ``None`` leaves the limit to the backend.
        idempotency: Retry behavior label for this capability; shape ``str``.
            Filesystem writes use ``"conditional"`` because a repeated write
            depends on current file state.
        possible_execution_modes: Modes a call may select; shape
            ``frozenset[str]``. Ordinary filesystem tools default to
            ``frozenset({"inline"})``; Web evidence tools declare ``durable``.
        supports_background: Whether a durable call may be delivered as an
            independently completing background Tool Run; shape ``bool``.
            This is an opt-in ceiling, not a request to execute in the
            background. The caller must still select ``delivery="background"``.
        default_execution_mode: Mode used when an assessment does not override
            it; shape ``str``. A filesystem write defaults to ``"inline"``.
        validator: Optional side-effect-free normalized-argument check; shape
            ``ToolArgumentValidator | None``. The ``fs.read`` validator rejects
            invalid offset/limit ranges before authorization.
        progress_role: Whether this capability is a normal operation or poll;
            shape ``Literal["normal", "poll"]``. A SubAgent wait binding uses
            ``"poll"`` so successful poll evidence is treated accordingly.

    Example:
        The built-in filesystem write policy resolves a chapter draft path and
        labels the resulting operation as a reversible, medium-risk write::

            policy = platform._filesystem_policy(write=True)
            assessment = policy.assess(
                {"path": "drafts/ch.00012.md"}, tool_call_context
            )
            # assessment.effects == frozenset({"write"})
            # assessment.risk_level == "medium"
            # assessment.resolved_resources[0].endswith("#write")

    Args:
        possible_effects: Effects permitted by this capability's binding; for a
            filesystem write use ``frozenset({"write"})``.
        resource_domains: Static resource categories; for the workspace file
            tools use ``frozenset({"local_filesystem"})``.
        default_risk: Fallback risk when an analyzer does not set a call-specific
            level; the write policy uses ``"medium"``.
        reversibility: Fallback reversibility; the filesystem write policy uses
            ``"reversible"``.
        analyzer: Optional callback that resolves this call's target and facts;
            for filesystem writes, use the callback returned by
            ``platform._filesystem_policy(write=True)``.
        sandbox_profile: Backend profile applied to this capability; filesystem
            bindings use ``"workspace-filesystem"``.
        timeout_ms: Optional execution timeout for this binding; pass ``None``
            when the backend controls time limits.
        idempotency: Whether retry is unconditional, conditional, or unknown;
            filesystem writes use ``"conditional"``.
        possible_execution_modes: Supported modes; ordinary workspace tools use
            ``frozenset({"inline"})`` and durable Web calls use
            ``frozenset({"durable"})``.
        supports_background: Whether the binding opts into background delivery;
            pass ``True`` only for a policy that declares durable execution.
        default_execution_mode: Mode selected absent an analyzer override; use
            ``"inline"`` for filesystem writes.
        validator: Optional check over normalized arguments; the read policy
            uses one to reject invalid byte ranges before assessment.
        progress_role: ``"normal"`` for an operation or ``"poll"`` for a wait
            tool that only reports progress evidence.
    """

    possible_effects: frozenset[str]
    resource_domains: frozenset[str] = frozenset()
    default_risk: str = "medium"
    reversibility: str = "unknown"
    analyzer: ActionAnalyzer | None = None
    sandbox_profile: str | None = None
    timeout_ms: int | None = None
    idempotency: str = "unknown"
    possible_execution_modes: frozenset[str] = frozenset({"inline"})
    default_execution_mode: str = "inline"
    validator: ToolArgumentValidator | None = None
    progress_role: Literal["normal", "poll"] = "normal"
    supports_background: bool = False

    def __post_init__(self):
        """Reject effect, risk, or execution-mode declarations the runtime cannot interpret.

        Raises:
            ValueError: If the policy declares an unknown role/effect/risk,
                unsupported mode, no possible modes, or a default mode outside
                its declared set. For example, a durable Web policy must include
                ``"durable"`` in ``possible_execution_modes`` before selecting
                it as the default.

        Returns:
            ``None`` for a consistent policy; the method validates the declared sets in place and does not select a replacement mode.

        Example:
            ``policy = ToolPolicy(possible_effects=frozenset({"write"}), possible_execution_modes=frozenset({"inline"}), default_execution_mode="inline")``
            ``policy.default_execution_mode == "inline"``; setting the default to undeclared ``"durable"`` raises ``ValueError``.
        """

        if self.progress_role not in {"normal", "poll"}:
            raise ValueError(f"unknown progress role: {self.progress_role!r}")
        unknown = self.possible_effects - EFFECTS
        if unknown:
            raise ValueError(f"unknown tool effects: {sorted(unknown)}")
        if self.default_risk not in RISK_LEVELS:
            raise ValueError(f"unknown risk level: {self.default_risk!r}")
        if self.reversibility not in REVERSIBILITIES:
            raise ValueError(f"unknown reversibility: {self.reversibility!r}")
        unknown_modes = self.possible_execution_modes - TOOL_EXECUTION_MODES
        if unknown_modes:
            raise ValueError(f"unknown tool execution modes: {sorted(unknown_modes)}")
        if not self.possible_execution_modes:
            raise ValueError("possible_execution_modes must not be empty")
        if self.default_execution_mode not in self.possible_execution_modes:
            raise ValueError(
                "default_execution_mode must be declared in possible_execution_modes"
            )
        if self.supports_background and "durable" not in self.possible_execution_modes:
            raise ValueError(
                "supports_background requires durable execution mode"
            )

    def assess(self, arguments: dict, context: "ToolCallContext") -> ActionAssessment:
        """Resolve one normalized call into the assessment used for authorization.

        An analyzer receives the request and call identity when configured.
        Without one, the method builds a conservative assessment from the
        static policy and fingerprints the capability plus canonicalized
        arguments.

        Args:
            arguments: Schema-normalized request mapping; shape ``dict``. For
                the workspace write policy, pass
                ``{"path": "drafts/ch.00012.md"}``.
            context: Current Tool-call identity including capability ID; shape
                ``ToolCallContext``. The fingerprint binds this context to the
                normalized path arguments.

        Returns:
            ``ActionAssessment`` for this call. With the filesystem write
            analyzer, the chapter path becomes one canonical ``#write``
            resource, with ``effects={"write"}``, ``risk_level="medium"``, and
            a fingerprint derived from the capability and arguments.

        Example:
            ``assessment = policy.assess({"path": "drafts/ch.00012.md"}, tool_call_context)``
            ``assessment.resolved_resources[0].endswith("#write")``
        """

        if self.analyzer is not None:
            return self.analyzer(arguments, context)
        payload = json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
        fingerprint = hashlib.sha256(
            f"{context.capability_id}\0{payload}".encode("utf-8")
        ).hexdigest()
        return ActionAssessment(
            effects=self.possible_effects,
            resource_domains=self.resource_domains,
            reversibility=self.reversibility,
            risk_level=self.default_risk,
            summary=f"{context.capability_id} with declared policy",
            assessment_fingerprint=fingerprint,
            execution_mode=self.default_execution_mode,
        )


@dataclass(frozen=True)
class ToolBinding:
    """Bind one stable capability identity to its model schema and host handler.

    The registry resolves these bindings by capability/tool identity. An
    ``authorization_capability_id`` lets dynamic entrypoints share an
    ``AgentProfile`` grant; ``owner_skill_id`` and ``owner_skill_digest`` bind
    Skill-owned calls to the exact active package identity.

    Attributes:
        capability_id: Stable host authorization identity; shape ``str``. The
            built-in draft writer uses ``"fs.write"``.
        definition: Provider-visible tool name and input/output schemas; shape
            ``ToolDefinition``. The write binding describes a ``path`` and
            ``content`` argument.
        handler: Host implementation invoked only after ToolRuntime checks;
            shape callable. For ``fs.write``, this is the scoped filesystem
            backend's write operation.
        policy: Static effects and per-call assessment rules; shape
            ``ToolPolicy``. The draft writer declares local filesystem write
            effects and its path-aware analyzer.
        provider: Owner label for the registration; shape ``str``. Built-in
            platform bindings use ``"novelagi.builtin"``.
        aliases: Alternate model-visible names resolving to this same binding;
            shape ``tuple[str, ...]``. Empty when no compatibility alias exists.
        authorization_capability_id: Optional shared profile-grant identity;
            shape ``str | None``. When absent, authorization uses
            ``capability_id`` itself.
        owner_skill_id: Optional owning ActiveSkill ID; shape ``str | None``.
            Skill handlers set it when their capability is package-owned.
        owner_skill_digest: Optional exact owning package digest; shape
            ``str | None``. It must be supplied together with ``owner_skill_id``.

    Example:
        The built-in platform binds its model-facing ``fs.write`` schema to the
        scoped filesystem handler and write policy::

            binding = platform._bind(
                "fs.write",
                definition,
                platform.filesystem.write,
                platform._filesystem_policy(write=True),
            )
            # binding.authorization_capability == "fs.write"
            # binding.provider == "novelagi.builtin"

    Args:
        capability_id: Stable ID used by profile authorization, such as
            ``"fs.write"`` for the chapter-draft writer.
        definition: Provider-facing ``ToolDefinition`` for that operation,
            including the required ``path`` and ``content`` fields.
        handler: Callable that performs the scoped write after authorization;
            for this binding, ``platform.filesystem.write``.
        policy: ``ToolPolicy`` describing the filesystem write scope and risk;
            for this binding, ``platform._filesystem_policy(write=True)``.
        provider: Registration owner string; the built-in platform supplies
            ``"novelagi.builtin"``.
        aliases: Optional alternate names that resolve to the same capability;
            pass an empty tuple when none are registered.
        authorization_capability_id: Optional shared authorization capability;
            omit it to use ``capability_id`` as the grant key.
        owner_skill_id: Optional ActiveSkill owner ID; provide it only for
            package-owned Skill bindings.
        owner_skill_digest: Digest of the owning Skill package; provide it with
            ``owner_skill_id`` so stale package calls can be rejected.
    """

    capability_id: str
    definition: ToolDefinition
    handler: Callable
    policy: ToolPolicy
    provider: str = "novelagi"
    aliases: tuple[str, ...] = ()
    authorization_capability_id: str | None = None
    owner_skill_id: str | None = None
    owner_skill_digest: str | None = None

    effect_kind: ToolEffectKind | None = None
    effect_verifier: ToolEffectVerifier | None = None
    recovery_resource: ProcessHandleState | None = None
    handler_arguments: Callable | None = None

    def __post_init__(self):
        """Reject incomplete capability and Skill ownership identity.

        Raises:
            ValueError: If the capability ID is empty/contains whitespace or
                only one Skill owner field is supplied. For example, a binding
                with ``owner_skill_id="novel-planner"`` but no digest is rejected.
            TypeError: If the handler is not callable.

        Returns:
            ``None``; ``None`` for a valid binding; the handler and capability/Skill identity remain on the binding unchanged.

        Example:
            ``binding = ToolBinding(capability_id="test.read", definition=ToolDefinition(name="read_value", description="Read a value", input_schema={"type": "object"}), handler=lambda arguments: arguments["value"], policy=ToolPolicy(possible_effects=frozenset()))``
            ``binding.capability_id == "test.read"``; supplying a Skill owner ID without its digest raises ``ValueError``."""

        if self.effect_kind is None:
            read_only = self.policy.possible_effects <= {"read", "compute", "network_read"}
            object.__setattr__(self, "effect_kind", ToolEffectKind.NONE if read_only else ToolEffectKind.UNCONFIRMABLE)
        else:
            object.__setattr__(self, "effect_kind", ToolEffectKind(self.effect_kind))
        if self.effect_kind is ToolEffectKind.QUERYABLE and self.effect_verifier is None:
            raise ValueError("QUERYABLE tools require a trusted verification port")
        if not self.capability_id or any(ch.isspace() for ch in self.capability_id):
            raise ValueError(f"invalid capability id: {self.capability_id!r}")
        if not callable(self.handler):
            raise TypeError(f"handler for {self.capability_id!r} must be callable")
        if bool(self.owner_skill_id) != bool(self.owner_skill_digest):
            raise ValueError(
                "owner_skill_id and owner_skill_digest must be declared together"
            )

    @property
    def authorization_capability(self) -> str:
        """Return the profile-grant key for this binding.

        Returns:
            ``str`` authorization identity. The built-in ``fs.write`` binding
            returns ``"fs.write"``; multiple Skill script entrypoints may
            instead return their shared parent capability ID.

        Example:
            ``grant_key = binding.authorization_capability``
            ``grant_key == "fs.write"``
        """

        return self.authorization_capability_id or self.capability_id


@dataclass(frozen=True)
class AgentProfile:
    """Declare one Agent's default, requestable, and permanently denied capabilities.

    ``ToolRuntime`` uses this host-owned profile when building the visible Tool
    view and authorizing calls. A Skill manifest cannot mutate it; dynamic
    capability requests are limited to the intersection with
    ``extensible_capabilities``. A hard-denied capability cannot be enabled by
    a permission grant.

    Attributes:
        agent_id: Stable identity of this Agent; shape ``str``. The ReAct demo
            labels its Agent ``"demo"``.
        default_capabilities: Capabilities enabled for every run; shape
            ``frozenset[str]``. The demo derives this set from the registered
            lookup Tool IDs.
        extensible_capabilities: Capabilities this Agent may request at runtime;
            shape ``frozenset[str]``. Empty means a Skill cannot add a new ID.
        hard_denied_capabilities: Capabilities that remain unavailable even if
            a grant is present; shape ``frozenset[str]``.
        default_permission_profile: Default authorization mode; shape ``str``.
            Supported values include ``"auto"``, ``"ask"``, and ``"manual"``.

    Example:
        The ReAct demo enables exactly the Tools it registered and leaves
        dynamic requests and hard denies empty::

            profile = AgentProfile(
                agent_id="demo",
                default_capabilities=frozenset(capabilities.capability_ids()),
            )
            # profile.extensible_capabilities == frozenset()
            # profile.default_permission_profile == "auto"

    Args:
        agent_id: Stable Agent ID, such as ``"demo"`` for the standalone
            chapter-question demo.
        default_capabilities: IDs the profile enables by default; in the demo,
            pass ``frozenset(capabilities.capability_ids())``.
        extensible_capabilities: IDs the host explicitly permits this Agent to
            request later; pass an empty set when its Tool registry is fixed.
        hard_denied_capabilities: IDs that policy must reject regardless of
            grants; omit it when the host has no additional hard denials.
        default_permission_profile: Runtime permission mode, such as ``"auto"``
            for the demo's default Tool execution.
    """

    agent_id: str
    default_capabilities: frozenset[str]
    extensible_capabilities: frozenset[str] = frozenset()
    hard_denied_capabilities: frozenset[str] = frozenset()
    default_permission_profile: str = "auto"

    def __post_init__(self):
        """Reject unsupported permission modes and contradictory capability sets.

        Raises:
            ValueError: If the permission mode is unknown or any capability is
                both a default and a hard deny. For example, putting
                ``"fs.write"`` in both sets is rejected during profile creation.

        Returns:
            ``None``; ``None`` for a profile with supported permissions and non-overlapping default/hard-denied capability sets.

        Example:
            ``profile = AgentProfile(agent_id="chapter-writer", default_capabilities=frozenset({"fs.read"}), hard_denied_capabilities=frozenset({"fs.write"}))``
            ``profile.default_capabilities == frozenset({"fs.read"})``; putting ``"fs.write"`` in both sets raises ``ValueError``."""

        if self.default_permission_profile not in PERMISSION_MODES:
            raise ValueError(
                f"unknown permission mode: {self.default_permission_profile!r}"
            )
        overlap = self.default_capabilities & self.hard_denied_capabilities
        if overlap:
            raise ValueError(
                f"default capabilities are hard-denied: {sorted(overlap)}"
            )


@dataclass(frozen=True)
class ToolView:
    """Freeze the Tool definitions and bindings exposed for one model iteration.

    The view ID covers capability identity, authorization identity, Skill
    package digest, and schemas. A model call must return against that same
    view; the runtime rejects a call from an older view after the available
    Tool set changes.

    Attributes:
        id: Identity of this exact projection; shape ``str``. It is echoed in
            the corresponding Tool-call context.
        definitions: Provider-visible schemas for this iteration; shape
            ``tuple[ToolDefinition, ...]``. In a filesystem task this contains
            only the capabilities currently loaded into the view.
        bindings_by_name: Canonical model tool name to host binding map; shape
            ``Mapping[str, ToolBinding]``. It does not accept aliases for direct
            dispatch.

    Example:
        A model request serializes the current view, then dispatch resolves the
        returned canonical name against the same snapshot::

            provider_tools = view.openai_tools()
            fs_read_binding = view.binding("fs.read")
            # fs_read_binding is the host binding paired with the visible schema.

    Args:
        id: Opaque view identity generated from this projection's current
            Tool/capability schemas; retain it with the provider request.
        definitions: The immutable definitions this inference may call; e.g.
            the projected schemas for currently loaded filesystem Tools.
        bindings_by_name: Binding map keyed by provider-visible canonical names,
            such as ``"fs.read"``; aliases are resolved elsewhere and are not
            valid direct model call names.
    """

    id: str
    definitions: tuple[ToolDefinition, ...]
    bindings_by_name: Mapping[str, ToolBinding]

    def openai_tools(self) -> list[dict] | None:
        """Serialize the definitions in this view for a provider request.

        Returns:
            ``list[dict]`` of function-tool schemas, or ``None`` when the view
            has no callable definitions. For a view containing ``fs.read``, the
            list includes a function schema whose name is ``"fs.read"`` and
            whose parameters describe the bounded path read.

        Example:
            ``provider_tools = view.openai_tools()``
            ``fs_schema = next(item for item in provider_tools if item["function"]["name"] == "fs.read")``
            ``fs_schema["function"]["parameters"]["required"] == ["path"]``
        """

        return [definition.to_openai_schema() for definition in self.definitions] or None

    def binding(self, name: str) -> ToolBinding | None:
        """Find the binding for a canonical name shown to the model.

        Aliases cannot be dispatched directly: the model must call the name in
        the provider schema, and host alias resolution happens before this view.

        Args:
            name: Provider-visible canonical Tool name; shape ``str``. For a
                visible filesystem schema, query ``"fs.read"``.

        Returns:
            Matching ``ToolBinding`` or ``None`` when the current view does not
            expose that name. For example, an unloaded ``fs.write`` capability
            returns ``None`` even if another view can expose it.

        Example:
            ``binding = view.binding("fs.read")``
            ``binding.capability_id == "fs.read"``
        """

        return self.bindings_by_name.get(name)


@dataclass(frozen=True)
class ToolCallContext:
    """Carry host-created identity for one Tool invocation.

    The host creates this context from the active Run, model Tool call, Agent,
    Session, and ToolView. Skill identity is copied from the selected binding,
    never trusted from model arguments; graph calls can also carry the active
    novel world's ``world_id``.

    Attributes:
        run_id: Current Agent Run identity; shape ``str``.
        tool_call_id: Provider-issued Tool-call identity; shape ``str``.
        agent_id: Invoking Agent identity; shape ``str``.
        session_id: Owning conversation Session identity; shape ``str``.
        iteration: Model-loop iteration that issued the call; shape ``int``.
        capability_id: Host capability selected by the runtime; shape ``str``.
        tool_view_id: View snapshot used in the provider request; shape ``str``.
        active_skill_id: Selected Skill identity, or ``None`` for a non-Skill
            binding; shape ``str | None``.
        active_skill_digest: Exact selected Skill package digest, or ``None``;
            shape ``str | None``.
        world_id: Active graph world for novel-scoped operations, or ``None``
            for tools that do not address graph memory; shape ``str | None``.

    Example:
        The workspace Tool-layer test builds the view and context from the active
        runtime binding, then dispatches through that same view::

            runtime = ToolRuntime(layer.capabilities, layer.profile)
            view = runtime.build_view()
            binding = layer.capabilities.get("workspace.context.read")
            context = ToolCallContext(
                run_id="run-1",
                tool_call_id="call-1",
                agent_id="main",
                session_id="session-1",
                iteration=1,
                capability_id=binding.capability_id,
                tool_view_id=view.id,
            )
            result = asyncio.run(runtime.dispatch(
                view,
                "workspace_get_chapter_context",
                {"chapter": 1, "recent_count": 5},
                context,
            ))
            assert result.status == "success"
            assert result.effects_applied == ("read",)

    Args:
        run_id: Run that owns this dispatch; the workspace fixture binds ``"run-1"``.
        tool_call_id: Provider call ID from the assistant Tool request; the fixture uses ``"call-1"``.
        agent_id: Invoking Agent ID; the workspace fixture uses ``"main"``.
        session_id: Active Session ID associated with that Run; the fixture uses ``"session-1"``.
        iteration: Positive model-loop iteration number; the runtime fixture
            starts at ``1``.
        capability_id: Resolved host capability; the example binds ``"workspace.context.read"``.
        tool_view_id: ID from the ``ToolView`` serialized for this model turn.
        active_skill_id: Selected binding's ActiveSkill ID; omit for non-Skill
            capabilities such as ``fs.read``.
        active_skill_digest: Matching package digest from that same binding;
            omit it together with ``active_skill_id`` for non-Skill Tools.
        world_id: Novel graph world for graph-memory calls; use ``"W0"`` for a
            single-line novel, and leave it unset for filesystem Tools.
    """


    run_id: str
    tool_call_id: str
    agent_id: str
    session_id: str
    iteration: int
    capability_id: str
    tool_view_id: str
    active_skill_id: str | None = None
    active_skill_digest: str | None = None
    world_id: str | None = None


@dataclass(frozen=True)
class PermissionDecision:
    """Represent the permission engine's allow, approval-pause, or deny result.

    Attributes:
        kind: Closed decision value ``"allow"``, ``"pause"``, or ``"deny"``;
            shape ``str``. ``"pause"`` means this call must wait for approval.
        reason: Explanation supplied by the permission engine; shape ``str``.
            For example, it can identify why a chapter-draft write requires a
            user decision.

    Example:
        When the active profile requires a human decision for a write, the
        engine returns a pause decision and its explanation::

            decision = PermissionDecision(
                kind="pause",
                reason="filesystem write requires approval",
            )

    Args:
        kind: Permission outcome from the three supported values; use
            ``"pause"`` when the runtime should suspend for approval.
        reason: Human-readable explanation associated with the result; for the
            draft-write pause, explain the approval requirement.
    """

    kind: str  # allow | pause | deny
    reason: str = ""

    def __post_init__(self):
        """Reject permission outcomes outside the runtime's closed protocol.

        Raises:
            ValueError: If ``kind`` is not ``"allow"``, ``"pause"``, or
                ``"deny"``. For example, ``kind="approval_required"`` is not a
                supported substitute for the ``"pause"`` outcome.

        Returns:
            ``None``; ``None`` when ``kind`` is one of ``allow``, ``pause``, or ``deny``; the supplied decision fields remain unchanged.

        Example:
            ``decision = PermissionDecision(kind="pause", reason="chapter draft write needs approval")``
            ``decision.kind == "pause"``; ``kind="approval_required"`` raises ``ValueError``."""

        if self.kind not in {"allow", "pause", "deny"}:
            raise ValueError(f"unknown permission decision: {self.kind!r}")


@dataclass(frozen=True)
class PendingApproval:
    """Exact session-scoped approval candidate for a paused Tool call.

    Identity covers the ToolView, capability, assessment, normalized
    arguments, and optional Skill package. ``arguments_json`` is available to
    the trusted host for review/checkpointing; audit events do not retain the
    argument body.

    Attributes:
        id: Stable exact approval ID; shape ``str``. For a chapter draft
            write it is the ID returned in the paused ToolResult.
        session_id: Owning conversation/session; shape ``str``. For example,
            ``"session-novel7"``.
        tool_view_id: Immutable visible Tool schema snapshot; shape ``str``.
        capability_id: Stable capability identity; shape ``str``; e.g.
            ``"fs.write"``.
        assessment_fingerprint: Digest identifying the assessed effect/resource
            set; shape ``str``.
        arguments_digest: Digest of canonical normalized arguments; shape
            ``str``.
        arguments_json: Canonical normalized call arguments; shape ``str``;
            e.g. serialized path/content for ``drafts/ch.00012.md``.
        assessment: Effects, risk, mode, and resolved resources; shape
            ``ActionAssessment``; e.g. a write assessment for chapter 12.
        owner_skill_id: Optional Skill owner; shape ``str | None``. ``None``
            for a built-in filesystem Tool.
        owner_skill_digest: Optional immutable Skill package digest; shape
            ``str | None``. ``None`` for a built-in Tool.
        delivery: Requested result delivery; shape ``str``. ``"wait"`` is the
            legacy/default durable handoff; ``"background"`` is an explicitly
            authorized independent Tool Run.

    Example:
        A manual-mode ``fs.write`` pause for ``drafts/ch.00012.md`` stores the
        exact session, current ToolView, ``fs.write`` capability, normalized
        path/content digest, and resolved-resource assessment in this record.

    Args:
        id: Exact pending ID from the paused write result; shape ``str``.
        session_id: Session that requested the write; shape ``str``.
        tool_view_id: Current ToolView snapshot ID; shape ``str``.
        capability_id: Capability being approved; shape ``str``.
        assessment_fingerprint: Stable policy assessment digest; shape ``str``.
        arguments_digest: Digest of normalized call arguments; shape ``str``.
        arguments_json: Canonical JSON for the pending call; shape ``str``.
        assessment: Assessment displayed to the approver; shape
            ``ActionAssessment``.
        owner_skill_id: Skill owner or ``None`` for a built-in Tool; shape
            ``str | None``.
        owner_skill_digest: Skill package digest or ``None``; shape
            ``str | None``.
        delivery: Requested delivery mode; shape ``str``; defaults to
            ``"wait"`` so old checkpoints retain their meaning.
    """

    id: str
    session_id: str
    tool_view_id: str
    capability_id: str
    assessment_fingerprint: str
    arguments_digest: str
    arguments_json: str
    assessment: ActionAssessment
    owner_skill_id: str | None = None
    owner_skill_digest: str | None = None
    delivery: str = "wait"

    def __post_init__(self) -> None:
        """Reject a pending approval with an unknown delivery mode.

        Raises:
            ValueError: If ``delivery`` is not ``"wait"`` or ``"background"``.
        """
        if not isinstance(self.delivery, str) or self.delivery not in TOOL_DELIVERIES:
            raise ValueError(f"unsupported Tool delivery: {self.delivery!r}")


@dataclass(frozen=True)
class ActionGrant:
    """Exact session authorization issued by the trusted host.

    A ``once`` grant is consumed before handler invocation, preventing an
    implicit retry after failure. A ``session`` grant remains limited to the
    same view, capability, assessment, arguments, and optional Skill package;
    it is not capability-wide permission.

    Attributes:
        approval_id: The exact approved pending-call identity; shape ``str``.
        session_id: Session allowed to retry; shape ``str``.
        tool_view_id: Tool schema snapshot allowed for the retry; shape ``str``.
        capability_id: Capability allowed by this grant; shape ``str``; e.g.
            ``"fs.write"``.
        assessment_fingerprint: Approved effects/resource/mode digest; shape
            ``str``.
        arguments_digest: Approved normalized argument digest; shape ``str``.
        duration: Grant lifetime; shape ``str``; ``"once"`` is consumed before
            invoking the handler, and ``"session"`` can match repeated exact
            calls in the session.
        owner_skill_id: Skill owner or ``None`` for a built-in Tool; shape
            ``str | None``.
        owner_skill_digest: Exact Skill package digest or ``None``; shape
            ``str | None``.
        delivery: Exact requested delivery; shape ``str``. A background grant
            cannot be replayed as the legacy waiting handoff.

    Example:
        Approving a paused chapter-12 draft write creates a grant bound to that
        session, current view, ``fs.write`` capability, write assessment, and
        normalized path/content. It cannot authorize a write to chapter 13.

    Args:
        approval_id: Exact paused-request ID approved by the host; shape ``str``.
        session_id: Session in which the Tool call was paused; shape ``str``.
        tool_view_id: Immutable ToolView ID from the paused call; shape ``str``.
        capability_id: Approved capability ID; shape ``str``.
        assessment_fingerprint: Digest of the approved policy assessment; shape
            ``str``.
        arguments_digest: Digest of canonical normalized arguments; shape ``str``.
        duration: ``"once"`` or ``"session"``; shape ``str``.
        owner_skill_id: Skill owner ID or ``None``; shape ``str | None``.
        owner_skill_digest: Skill package digest or ``None``; shape
            ``str | None``.
        delivery: Requested delivery mode; shape ``str``; defaults to
            ``"wait"`` for grants created before background delivery existed.
    """

    approval_id: str
    session_id: str
    tool_view_id: str
    capability_id: str
    assessment_fingerprint: str
    arguments_digest: str
    duration: str = "once"
    owner_skill_id: str | None = None
    owner_skill_digest: str | None = None
    delivery: str = "wait"

    def __post_init__(self):
        """Reject grant lifetimes outside the host authorization protocol.

        Returns:
            ``None`` when ``duration`` is ``"once"`` or ``"session"``.

        Raises:
            ValueError: If a caller tries to construct a grant with any other
                lifetime, such as ``"always"``.

        Example:
            A host approval using ``duration="once"`` constructs successfully;
            ``duration="always"`` raises ``ValueError`` rather than silently
            widening the grant's lifetime.
        """

        if self.duration not in {"once", "session"}:
            raise ValueError(f"unsupported grant duration: {self.duration!r}")
        if not isinstance(self.delivery, str) or self.delivery not in TOOL_DELIVERIES:
            raise ValueError(f"unsupported Tool delivery: {self.delivery!r}")


@dataclass
class ToolResult:
    """Carry a tool outcome across dispatch, model, and durable host boundaries.

    ``assessment`` is host-only and is omitted from ``to_dict()`` and model
    content; ``to_durable_dict()`` includes it when present so a resumed Tool
    Run can restore the decision. Domain ``status`` and ``message`` fields in
    mapping-shaped ``data`` are promoted to top-level fields for consumers.

    Attributes:
        status: One of ``"success"``, ``"paused"``, ``"denied"``, ``"failed"``,
            or ``"cancelled"``. For a graph operation that made no change, the
            dispatch status may be ``"success"`` while ``data["status"]`` is
            ``"skipped"``.
        data: Optional handler result; often a mapping containing operation
            status and explanation, such as ``{"ok": True, "status": "skipped",
            "message": "No graph change; do not retry."}``.
        message: Optional dispatch-level explanation; shape ``str``. It is
            separate from a domain message nested in ``data``.
        error_code: Optional stable failure code; shape ``str | None``. For
            example, a malformed model Tool payload can carry
            ``"bad_arguments_json"``.
        assessment: Optional host authorization/risk record; shape
            ``ActionAssessment | None``. It is kept for durable host recovery and
            never exposed by the model-facing serializers.
        effects_applied: Tuple of effects confirmed by dispatch; shape
            ``tuple[str, ...]``. Empty when a handler made no external changes.
        artifacts: Tuple of result artifacts available to the host; shape
            ``tuple[Any, ...]``. Each artifact is preserved as an item in the
            public and durable result mappings.
        retryable: Whether the host may retry this failure; shape ``bool``.
            Only true is serialized, because false is the default.
        error_kind: Optional repair guidance from the closed set
            ``"fix_arguments"``, ``"change_strategy"``, or ``"retry_later"``.
            For example, invalid Tool arguments use ``"fix_arguments"``.

    Example:
        A graph handler can report a successful no-op without asking the model
        to retry it::

            result = ToolResult(status="success", data={
                "ok": True,
                "status": "skipped",
                "message": "No graph change; do not retry.",
            })
            payload = result.to_dict()
            # payload["status"] == "success"
            # payload["domain_status"] == "skipped"

    Args:
        status: Dispatch outcome from the five supported values; for the
            no-op example use ``"success"`` while the nested domain status is
            ``"skipped"``.
        data: Optional handler payload; for the no-op example use the mapping
            with ``ok``, ``status``, and ``message`` shown above.
        message: Optional dispatch-level text; leave empty when the explanation
            is already part of the handler's domain payload.
        error_code: Optional machine-readable failure code; for malformed JSON
            Tool arguments, use ``"bad_arguments_json"``.
        assessment: Optional host authorization assessment; use the
            ``ActionAssessment`` from the prepared Tool call when preserving a
            decision for durable recovery, otherwise leave it ``None``.
        effects_applied: Tuple of effects reported by the handler; use an empty
            tuple for a skipped graph write that changed nothing.
        artifacts: Tuple of artifacts emitted by the handler; use the actual
            artifact objects returned by that operation, or an empty tuple.
        retryable: Set ``True`` only when the host can safely retry the failure.
        error_kind: Optional repair instruction; use ``"fix_arguments"`` when a
            caller can correct malformed Tool arguments.
    """

    status: str  # success | paused | denied | failed | cancelled
    data: Any = None
    message: str = ""
    error_code: str | None = None
    assessment: ActionAssessment | None = None
    effects_applied: tuple[str, ...] = ()
    artifacts: tuple[Any, ...] = ()
    retryable: bool = False
    error_kind: ErrorKind | None = None
    reconciliations: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self):
        """Reject status or repair guidance outside the Tool result protocol.

        Raises:
            ValueError: If a dispatch status or non-null ``error_kind`` is not
                one of the values documented on ``ToolResult``. For example,
                constructing ``ToolResult(status="success", error_kind="retry")``
                is rejected because ``"retry"`` is not a repair instruction.

        Returns:
            ``None``; ``None`` for a supported Tool status and repair hint; it validates the result object without rewriting its fields.

        Example:
            ``result = ToolResult(status="success")``
            ``result.status == "success"``; pairing it with unsupported ``error_kind="retry"`` raises ``ValueError``."""

        if self.error_kind not in {None, "fix_arguments", "change_strategy", "retry_later"}:
            raise ValueError(f"unknown tool error kind: {self.error_kind!r}")
        if self.status not in {"success", "paused", "denied", "failed", "cancelled"}:
            raise ValueError(f"unknown tool result status: {self.status!r}")

    def to_dict(self) -> dict:
        """Build the public mapping for hooks and model-facing serialization.

        Empty optional fields are omitted. If ``data`` is a mapping, its
        truthy ``status`` and ``message`` become ``domain_status`` and
        ``domain_message`` while the original ``data`` remains intact.

        Returns:
            ``dict`` containing ``status`` plus populated optional fields. The
            graph no-op example returns the original ``data`` mapping with
            top-level ``domain_status="skipped"`` and
            ``domain_message="No graph change; do not retry."``. Arbitrary
            handler data is preserved as-is; JSON conversion happens in
            ``to_model_content()``.

        Example:
            ``payload = result.to_dict()``
            ``payload["domain_status"] == "skipped"``
        """

        value: dict[str, Any] = {"status": self.status}
        if self.data is not None:
            value["data"] = self.data
        if isinstance(self.data, Mapping):
            domain_status = self.data.get("status")
            if domain_status:
                value["domain_status"] = str(domain_status)
            domain_message = self.data.get("message")
            if domain_message:
                value["domain_message"] = str(domain_message)
        if self.message:
            value["message"] = self.message
        if self.error_code:
            value["error_code"] = self.error_code
        if self.error_kind is not None:
            value["error_kind"] = self.error_kind
        if self.effects_applied:
            value["effects_applied"] = list(self.effects_applied)
        if self.artifacts:
            value["artifacts"] = list(self.artifacts)
        if self.retryable:
            value["retryable"] = True
        if self.reconciliations:
            value["reconciliations"] = [dict(item) for item in self.reconciliations]
        return value

    def to_model_content(self) -> str:
        """Serialize the public result mapping as a Tool message body.

        The JSON string uses ``ensure_ascii=False`` so Chinese domain messages
        remain readable. Host-only ``assessment`` is absent because this method
        serializes ``to_dict()``. Keys are sorted recursively so persisting a
        result through canonical JSON cannot change the next model prompt.
        Previously accepted conversation message strings are never rewritten.

        Returns:
            JSON ``str`` encoding the same fields as ``to_dict()``. For the
            graph no-op example, parsing the string yields
            ``{"status": "success", "data": {"ok": true, "status": "skipped", "message": "No graph change; do not retry."}, "domain_status": "skipped", "domain_message": "No graph change; do not retry."}``.

        Example:
            ``content = result.to_model_content()``
            ``json.loads(content)["domain_status"] == "skipped"``
        """

        return json.dumps(self.to_dict(), ensure_ascii=False, default=str, sort_keys=True)

    @classmethod
    def successful(cls, data: Any, assessment: ActionAssessment) -> "ToolResult":
        """Build the same success envelope for handler and verified effects.

        Verification supplies reconstructed handler data and the original
        authorized assessment; it must retain the effects seen by hooks and
        the model without dispatching the handler again.
        """
        return cls(status="success", data=data, assessment=assessment,
                   effects_applied=tuple(sorted(assessment.effects)))

    def to_durable_dict(self) -> dict[str, Any]:
        """Build the host payload persisted with a durable Tool Run.

        This extends the public mapping with the serialized ``assessment`` when
        one was attached during authorization, allowing a resumed parent Run to
        recover the same host-side decision without exposing it to the model.

        Returns:
            ``dict[str, Any]`` with the public result fields and, when present,
            the serialized ``ActionAssessment`` mapping. A durable result tagged
            ``error_kind="fix_arguments"`` retains that tag for recovery.

        Example:
            ``stored = failed_result.to_durable_dict()``
            ``stored["error_kind"] == "fix_arguments"``
        """

        value = self.to_dict()
        if self.assessment is not None:
            value["assessment"] = assessment_to_dict(self.assessment)
        return value

    @classmethod
    def from_durable_dict(cls, value: Mapping[str, Any]) -> "ToolResult":
        """Restore a Tool child result; legacy payloads omit error_kind.

        Args:
            value: Persisted Tool result mapping; shape ``Mapping[str, Any]``.
                For a failed call, this is the mapping returned by
                ``to_durable_dict()``; older records may omit ``error_kind``.

        Returns:
            Restored ``ToolResult`` with assessment and tuple fields rebuilt.
            A stored ``error_kind="fix_arguments"`` remains set; when restoring
            a legacy payload with that key removed, ``error_kind`` is ``None``.

        Raises:
            ValueError: Status or error_kind is outside the closed protocol.

        Example:
            ``stored = ToolResult(status="failed", error_code="bad_arguments_json", error_kind="fix_arguments").to_durable_dict()``
            ``restored = ToolResult.from_durable_dict(stored)``
            ``restored.error_kind == "fix_arguments"``
        """

        raw_assessment = value.get("assessment")
        return cls(
            status=str(value["status"]),
            data=value.get("data"),
            message=str(value.get("message") or ""),
            error_code=(
                str(value["error_code"])
                if value.get("error_code") is not None
                else None
            ),
            assessment=(
                assessment_from_dict(raw_assessment)
                if isinstance(raw_assessment, Mapping)
                else None
            ),
            effects_applied=tuple(value.get("effects_applied") or ()),
            artifacts=tuple(value.get("artifacts") or ()),
            retryable=bool(value.get("retryable", False)),
            error_kind=value.get("error_kind"),
            reconciliations=tuple(value.get("reconciliations") or ()),
        )


@dataclass(frozen=True)
class PreparedToolCall:
    """Hold a normalized, authorized Tool call for inline or durable execution.

    The arguments are frozen on construction because the approval ID and
    ``arguments_digest`` identify the exact call that was assessed. Durable
    serialization stores stable Tool identity and request data, not the Python
    handler; a worker resolves the handler from its current registry.

    Attributes:
        binding: Current registry binding selected for the Tool name; shape
            ``ToolBinding``. In the normalized-digest test, it is the registered
            ``"test"`` Tool and capability.
        arguments: Schema-normalized immutable mapping; shape
            ``Mapping[str, Any]``. For an integer ``value`` field, input
            ``{"value": "100"}`` is normalized to ``{"value": 100}``.
        context: Caller identity used for authorization; shape
            ``ToolCallContext``. It includes the Run, session, tool call, and
            current ToolView identity.
        assessment: Policy decision for this exact binding and normalized
            arguments; shape ``ActionAssessment``. It is persisted with the
            receipt to support revalidation.
        arguments_digest: Stable digest of normalized arguments; shape ``str``.
            A receipt for ``{"value": 100}`` must not be rewritten as
            ``{"value": "100"}`` and accepted as the same request.
        approval_id: Identity derived from the binding, context, assessment,
            and argument digest; shape ``str``. Restored receipts are checked
            against the current identity.
        authorization_reason: Host explanation of why this operation was
            authorized; shape ``str``. It accompanies the prepared call into
            durable execution.
        delivery: Result-delivery choice bound to this authorization; shape
            ``str``. ``"wait"`` preserves the existing parent-suspending
            durable handoff; ``"background"`` is only produced for a policy
            that opts into independently completing Tool Runs.

    Example:
        A caller submits a numeric string to a Tool whose schema requires an
        integer. Preparation stores the normalized value, and a durable receipt
        commits to that normalized form::

            prepared = await runtime.prepare(view, "test", {"value": "100"}, context)
            # prepared.arguments == {"value": 100}
            receipt = prepared.to_durable_dict()
            # receipt["arguments"] == {"value": 100}

    Args:
        binding: The current registered Tool/capability binding selected during
            preparation; for the test flow, the binding registered as ``"test"``.
        arguments: Normalized immutable request mapping; for the integer schema
            case, ``{"value": 100}``, not the original string value.
        context: The current caller/ToolView identity supplied to
            ``runtime.prepare`` for this Tool call.
        assessment: The policy assessment returned for this binding, context,
            and normalized request.
        arguments_digest: Digest computed from the normalized mapping, such as
            the digest of ``{"value": 100}`` in the receipt test.
        approval_id: Authorization identity computed for that same normalized
            mapping and assessment.
        authorization_reason: The host's reason for accepting this exact
            prepared request.
        delivery: Optional delivery selection; omit it for the legacy waiting
            semantics, which default to ``"wait"``.
    """

    binding: ToolBinding
    arguments: Mapping[str, Any]
    context: ToolCallContext
    assessment: ActionAssessment
    arguments_digest: str
    approval_id: str
    authorization_reason: str
    delivery: str = "wait"

    def __post_init__(self) -> None:
        """Copy normalized arguments into an immutable mapping.

        This prevents caller mutation from changing the request after its approval
        ID and digest were calculated.

        Returns:
            ``None`` after replacing ``arguments`` with an immutable copy of the
            normalized values.

        Example:
            If preparation normalizes ``{"value": "100"}`` to integer 100, a
            later caller mutation to ``"101"`` leaves the prepared argument at 100.
        """
        object.__setattr__(self, "arguments", MappingProxyType(dict(self.arguments)))
        if not isinstance(self.delivery, str) or self.delivery not in TOOL_DELIVERIES:
            raise ValueError(f"unsupported Tool delivery: {self.delivery!r}")

    @property
    def execution_mode(self) -> str:
        """Return the execution mode chosen by the prepared call's assessment.

        Returns:
            Mode string declared by ``assessment.execution_mode``; it tells the
            runner whether to execute this prepared Tool inline or create a
            durable child Run. For this receipt it is exactly the mode attached
            by the policy assessment and restored with that assessment.

        Example:
            ``mode = prepared.execution_mode``
            ``mode == prepared.assessment.execution_mode``
        """
        return self.assessment.execution_mode

    def to_durable_dict(self) -> dict[str, Any]:
        """Serialize the prepared request for durable child execution.

        The receipt carries the normalized arguments, their digest, approval
        identity, policy assessment, and caller context. It deliberately omits
        the handler object so a restarted worker resolves code from its current
        Tool registry and revalidates the receipt.

        Returns:
            ``dict[str, Any]`` with ``schema_version``, Tool/capability identity,
            ``arguments``, ``arguments_digest``, ``approval_id``, assessment,
            and a context mapping. For the integer-field test, the arguments
            field is ``{"value": 100}``.

        Example:
            ``receipt = prepared.to_durable_dict()``
            ``receipt["arguments"] == {"value": 100}``
            ``"handler" not in receipt``
        """

        receipt = {
            "schema_version": 1,
            "tool_name": self.binding.definition.name,
            "capability_id": self.binding.capability_id,
            "authorization_capability_id": self.binding.authorization_capability,
            "owner_skill_id": self.binding.owner_skill_id,
            "owner_skill_digest": self.binding.owner_skill_digest,
            "arguments": dict(self.arguments),
            "arguments_digest": self.arguments_digest,
            "approval_id": self.approval_id,
            "authorization_reason": self.authorization_reason,
            "idempotency": self.binding.policy.idempotency,
            "assessment": assessment_to_dict(self.assessment),
            "context": {
                "run_id": self.context.run_id,
                "tool_call_id": self.context.tool_call_id,
                "agent_id": self.context.agent_id,
                "session_id": self.context.session_id,
                "iteration": self.context.iteration,
                "capability_id": self.context.capability_id,
                "tool_view_id": self.context.tool_view_id,
                "active_skill_id": self.context.active_skill_id,
                "active_skill_digest": self.context.active_skill_digest,
                "world_id": self.context.world_id,
            },
        }
        # Keep legacy wait receipts byte-for-byte compatible. A background
        # receipt carries the explicit choice so recovery cannot silently turn
        # it into the parent-blocking wait path.
        if self.delivery != "wait":
            receipt["delivery"] = self.delivery
        return receipt


@dataclass(frozen=True)
class ToolReceiptCandidate:
    """Resolved receipt data awaiting current policy and identity checks.

    This is an internal intermediate value, not authorization. It pairs the
    current Tool binding with persisted arguments/context/assessment so restore
    can rerun policy and verify digests before creating a PreparedToolCall.

    Attributes:
        binding: Current resolved Tool binding; shape ``ToolBinding``; e.g. the
            ``marker_write`` handler visible in the recovered chapter Agent.
        arguments: Arguments copied from the persisted receipt; shape
            ``dict[str, Any]``; e.g. ``{"chapter": "ch.00012",
            "marker": "reveal"}``.
        context: Reconstructed host call identity; shape ``ToolCallContext``;
            e.g. the original chapter run, session, and ToolView IDs.
        assessment: Saved identity assessment; shape ``ActionAssessment``;
            e.g. the marker write's resolved chapter resource.
        delivery: Persisted delivery choice; shape ``str``. Missing legacy
            receipt fields resolve to ``"wait"``.

    Example:
        Receipt restoration resolves the persisted ``marker_write`` name to the
        current binding, then places its chapter-12 arguments, original host
        context, and saved assessment here. The next phase reruns current
        validators and compares stable identity before execution is possible.

    Args:
        binding: Current Tool implementation and policy binding; shape
            ``ToolBinding``.
        arguments: Persisted argument mapping; shape ``dict[str, Any]``.
        context: Original host-created invocation identity; shape
            ``ToolCallContext``.
        assessment: Persisted assessment used as stable identity evidence;
            shape ``ActionAssessment``.
        delivery: Persisted delivery choice; defaults to ``"wait"``.
    """

    binding: ToolBinding
    arguments: dict
    context: ToolCallContext
    assessment: ActionAssessment
    delivery: str = "wait"


class CapabilityRegistry:
    """Own the ordered host catalog of stable Tool bindings.

    Session-scoped Skill bindings are passed to ``build_view`` as additional
    bindings instead of being registered here, so one Session cannot pollute
    the process-wide catalog used by another Agent or Session. Canonical tool
    names and aliases are indexed together and cannot collide with capability
    IDs or with one another.

    Example:
        The profile-scoped view test registers three host capabilities: read is
        default, write is requestable, and hidden is hard-denied::

            registry = CapabilityRegistry()
            read = registry.register(_binding("test.read", "read_value"))
            write = registry.register(_binding("test.write", "write_value"))
            hidden = registry.register(_binding("test.hidden", "hidden_value"))
            # registry.capability_ids() == ("test.read", "test.write", "test.hidden")
    """

    def __init__(self):
        """Initialize empty capability and reference indexes.

        The host registers its stable Tool catalog during composition; dynamic
        Session bindings remain arguments to ``build_view``.

        Returns:
            ``None``; Initializes empty capability and reference indexes; no host binding is registered yet.

        Example:
            ``registry = CapabilityRegistry()``
            ``registry.capability_ids() == ()`` and ``registry._references == {}`` until composition registers the host catalog."""

        self._bindings: dict[str, ToolBinding] = {}
        self._references: dict[str, str] = {}

    def register(self, binding: ToolBinding) -> ToolBinding:
        """Register one host binding after checking all identity namespaces.

        No index is changed until the capability ID, canonical tool name, and
        aliases have all passed collision checks.

        Args:
            binding: Host ``ToolBinding`` to add; shape ``ToolBinding``. For
                example, register ``test.read`` with canonical model name
                ``read_value`` before building the profile-scoped view.

        Returns:
            The same registered ``ToolBinding`` object. The profile-scoped view
            test uses its returned ``capability_id`` as a profile entry.

        Raises:
            ValueError: If its capability ID, tool name, or alias duplicates or
                collides with an existing reference.

        Example:
            ``read = registry.register(_binding("test.read", "read_value"))``
            ``read.capability_id == "test.read"``
        """

        cid = binding.capability_id
        if cid in self._bindings:
            raise ValueError(f"duplicate capability: {cid}")
        references = (binding.definition.name, *binding.aliases)
        if len(set(references)) != len(references):
            raise ValueError(
                f"duplicate references within capability {cid!r}: {references!r}"
            )
        reference_owner = self._references.get(cid)
        if reference_owner is not None and reference_owner != cid:
            raise ValueError(
                f"capability id {cid!r} collides with a tool reference owned by "
                f"{reference_owner!r}"
            )
        for reference in references:
            capability_owner = (
                reference if reference in self._bindings else None
            )
            if capability_owner is not None and capability_owner != cid:
                raise ValueError(
                    f"tool reference {reference!r} collides with capability id "
                    f"{capability_owner!r}"
                )
            owner = self._references.get(reference)
            if owner is not None:
                raise ValueError(
                    f"duplicate tool reference {reference!r}: {owner} vs {cid}"
                )
        self._bindings[cid] = binding
        for reference in references:
            self._references[reference] = cid
        return binding

    def capability_ids(self) -> tuple[str, ...]:
        """Return host capability IDs in catalog registration order.

        Returns:
            ``tuple[str, ...]``. After registering the profile-view fixture's
            read, write, and hidden bindings, this is
            ``("test.read", "test.write", "test.hidden")``.

        Example:
            ``ids = registry.capability_ids()``
            ``ids == ("test.read", "test.write", "test.hidden")``
        """

        return tuple(self._bindings)

    def resolve_capability(self, reference: str) -> str | None:
        """Resolve a capability ID, canonical Tool name, or alias to its ID.

        Args:
            reference: Host capability ID or registered model name/alias; shape
                ``str``. In the test catalog, ``"read_value"`` refers to
                ``"test.read"``.

        Returns:
            Owning capability ID, or ``None`` when no registered capability
            reference matches. ``"read_value"`` resolves to ``"test.read"``.

        Example:
            ``capability_id = registry.resolve_capability("read_value")``
            ``capability_id == "test.read"``
        """

        if reference in self._bindings:
            return reference
        return self._references.get(reference)

    def get(self, capability_id: str) -> ToolBinding | None:
        """Look up a host binding by exact capability ID.

        Args:
            capability_id: Stable host capability ID; shape ``str``. For the
                test catalog, query ``"test.read"`` rather than its model name
                ``"read_value"``.

        Returns:
            Matching ``ToolBinding`` or ``None`` if that capability is not
            registered.

        Example:
            ``read = registry.get("test.read")``
            ``read.definition.name == "read_value"``
        """

        return self._bindings.get(capability_id)

    def _select_view_capabilities(
        self,
        profile: AgentProfile,
        requested_capabilities: frozenset[str],
        additional: tuple[ToolBinding, ...],
    ) -> frozenset[str]:
        """Select capabilities available to one Agent ToolView.

        Args:
            profile: Host-owned defaults, extension allowlist, and hard denies;
                shape ``AgentProfile``. In the registry test, ``test.read`` is
                default, ``test.write`` and ``test.hidden`` are extensible, and
                ``test.hidden`` is hard-denied.
            requested_capabilities: Runtime-requested IDs; shape
                ``frozenset[str]``. The fixture requests both extensible IDs.
            additional: Session-scoped bindings whose authorization IDs can
                satisfy profile defaults; shape ``tuple[ToolBinding, ...]``.
                The host registry fixture passes an empty tuple.

        Returns:
            Selected ``frozenset[str]`` after applying defaults, intersecting
            requests with the extension allowlist, and removing hard denies.
            In the fixture, the result contains ``test.read`` and ``test.write``
            but not ``test.hidden``.

        Raises:
            ValueError: If a profile default capability is neither registered in
            the host catalog nor available as an additional binding's
            authorization capability.

        Example:
            With the fixture profile and request set, the selected view IDs are
            ``frozenset({"test.read", "test.write"})``.
        """

        available_authorizations = {
            binding.authorization_capability
            for binding in additional
        }
        unknown_defaults = profile.default_capabilities - (
            frozenset(self._bindings) | available_authorizations
        )
        if unknown_defaults:
            raise ValueError(
                f"Agent {profile.agent_id!r} has unknown default capabilities: "
                f"{sorted(unknown_defaults)}"
            )
        requested = requested_capabilities & profile.extensible_capabilities
        return (
            profile.default_capabilities | requested
        ) - profile.hard_denied_capabilities

    def _select_registered_bindings(
        self,
        selected: frozenset[str],
    ) -> list[ToolBinding]:
        """Select authorized host bindings in their catalog insertion order.

        Args:
            selected: Capability IDs selected for this Agent view; shape
                ``frozenset[str]``. The fixture selects ``test.read`` and
                ``test.write`` while excluding ``test.hidden``.

        Returns:
            ``list[ToolBinding]`` in registration order. The fixture returns the
            ``read_value`` binding followed by ``write_value``.

        Example:
            ``selected = registry._select_registered_bindings({"test.read", "test.write"})``
            ``[item.definition.name for item in selected] == ["read_value", "write_value"]``
        """

        return [
            binding
            for capability_id, binding in self._bindings.items()
            if capability_id in selected
        ]

    def _validate_dynamic_bindings(
        self,
        additional: tuple[ToolBinding, ...],
    ) -> None:
        """Check Session-scoped Skill bindings against catalog identity namespaces.

        Args:
            additional: Candidate Session-scoped bindings in caller order.

        Returns:
            ``None`` when each dynamic capability ID, canonical name, and alias is
            unique against host and other dynamic bindings.

        Raises:
            ValueError: If a dynamic ID, name, or alias collides with another
                registered binding.

        Example:
            Before publishing a loaded Skill binding, registry validation accepts
            a unique ``skill.plan`` identity; an alias matching a host Tool name is
            rejected before building a ToolView.
        """

        seen_capabilities = set(self._bindings)
        seen_names = dict(self._references)
        for binding in additional:
            if binding.capability_id in seen_capabilities:
                raise ValueError(
                    f"dynamic capability collision: {binding.capability_id}"
                )
            reference_owner = seen_names.get(binding.capability_id)
            if reference_owner is not None:
                raise ValueError(
                    f"dynamic capability id {binding.capability_id!r} collides "
                    f"with a tool reference owned by {reference_owner!r}"
                )
            references = (binding.definition.name, *binding.aliases)
            if len(set(references)) != len(references):
                raise ValueError(
                    f"duplicate dynamic references for {binding.capability_id!r}"
                )
            for reference in references:
                owner = seen_names.get(reference)
                if owner is not None:
                    raise ValueError(
                        f"dynamic tool reference {reference!r} collides with {owner!r}"
                    )
                if reference in seen_capabilities:
                    raise ValueError(
                        f"dynamic tool reference {reference!r} collides with a capability"
                    )
            seen_capabilities.add(binding.capability_id)
            for reference in references:
                seen_names[reference] = binding.capability_id

    @staticmethod
    def _authorize_dynamic_bindings(
        bindings: list[ToolBinding],
        additional: tuple[ToolBinding, ...],
        selected: frozenset[str],
        hard_denied: frozenset[str],
    ) -> list[ToolBinding]:
        """Append Session bindings only when their shared grant is selected.

        Args:
            bindings: Selected host bindings to extend; shape
                ``list[ToolBinding]``. The fixture starts with read/write host
                bindings in catalog order.
            additional: Collision-checked Session bindings; shape
                ``tuple[ToolBinding, ...]``. A Skill entrypoint can share a
                parent authorization capability.
            selected: Capability IDs enabled for this view; shape
                ``frozenset[str]``. Only matching authorization IDs may append.
            hard_denied: IDs that must stay hidden; shape ``frozenset[str]``.
                A hard-denied ID is excluded even if requested.

        Returns:
            The same ``list[ToolBinding]`` with authorized Session bindings
            appended in input order; a requested binding whose authorization
            identity is hard-denied is omitted.

        Example:
            A Skill's ``skill.script.run`` binding is appended only when its
            shared authorization capability is selected and not hard-denied.
        """

        for binding in additional:
            if (
                binding.authorization_capability in selected
                and binding.authorization_capability not in hard_denied
            ):
                bindings.append(binding)
        return bindings

    @staticmethod
    def _tool_view_id(bindings: Sequence[ToolBinding]) -> str:
        """Derive a stable ToolView ID from exact binding and schema identity.

        Args:
            bindings: Ordered bindings projected into this iteration's view;
                shape ``Sequence[ToolBinding]``. For the registry fixture this
                is the read and write bindings in registration order.

        Returns:
            Lowercase 64-character SHA-256 ``str`` over capability IDs,
            authorization IDs, owning Skill digests, and provider schemas.
            Rebuilding the same fixture view yields the same ID; changing its
            definitions or Skill package digest changes the identity.

        Example:
            ``view_id = registry._tool_view_id((read_binding, write_binding))``
            ``len(view_id) == 64``
        """

        digest_input = json.dumps(
            # owner digest 进入 view ID，使 Skill 升级必然产生新 ToolView。
            [
                (
                    binding.capability_id,
                    binding.authorization_capability,
                    binding.owner_skill_digest,
                    binding.definition.to_openai_schema(),
                )
                for binding in bindings
            ],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(digest_input.encode("utf-8")).hexdigest()

    @staticmethod
    def _project_tool_view(
        view_id: str,
        bindings: Sequence[ToolBinding],
    ) -> ToolView:
        """Project ordered bindings into an immutable model-facing ToolView.

        Args:
            view_id: Digest computed for these exact bindings; shape ``str``.
                It is carried back in ``ToolCallContext`` for model requests.
            bindings: Ordered authorized bindings; shape ``Sequence[ToolBinding]``.
                The profile fixture passes read then write, while the hard-denied
                binding is absent.

        Returns:
            ``ToolView`` with tuple schemas and an immutable canonical-name map.
            For the fixture, visible names are ``read_value`` and ``write_value``;
            neither ``hidden_value`` nor aliases are exposed.

        Example:
            ``view = registry._project_tool_view(view_id, (read_binding, write_binding))``
            ``view.binding("hidden_value") is None``
        """

        by_name = MappingProxyType({
            binding.definition.name: binding for binding in bindings
        })
        return ToolView(
            id=view_id,
            definitions=tuple(binding.definition for binding in bindings),
            bindings_by_name=by_name,
        )

    def build_view(
        self,
        profile: AgentProfile,
        requested_capabilities: frozenset[str] = frozenset(),
        additional_bindings: Sequence[ToolBinding] = (),
    ) -> ToolView:
        """Build an immutable Tool view from profile, requests, and Session bindings.

        Session bindings must be selected through their authorization
        capability; collisions are checked before projection. Aliases resolve
        to host capability IDs but are not exposed as provider Tool names.

        Args:
            profile: Host Agent profile; shape ``AgentProfile``. In the scoped
                view test it defaults to ``test.read``, permits requests for
                ``test.write`` and ``test.hidden``, and hard-denies the latter.
            requested_capabilities: Runtime-requested capability IDs; shape
                ``frozenset[str]``. The test requests both extensible IDs.
            additional_bindings: Session-scoped dynamic bindings; shape
                ``Sequence[ToolBinding]``. Pass these for active Skill
                entrypoints; they are not added to the process catalog.

        Returns:
            Immutable ``ToolView`` containing only selected canonical Tools.
            The test view contains ``read_value`` and ``write_value`` while
            omitting hard-denied ``hidden_value``.

        Raises:
            ValueError: If profile defaults are unknown or dynamic bindings have
                capability/reference collisions.

        Example:
            ``view = registry.build_view(profile, frozenset({"test.write", "test.hidden"}))``
            ``[item.name for item in view.definitions] == ["read_value", "write_value"]``
        """

        additional = tuple(additional_bindings)
        selected = self._select_view_capabilities(
            profile,
            requested_capabilities,
            additional,
        )
        bindings = self._select_registered_bindings(selected)
        self._validate_dynamic_bindings(additional)
        bindings = self._authorize_dynamic_bindings(
            bindings,
            additional,
            selected,
            profile.hard_denied_capabilities,
        )
        view_id = self._tool_view_id(bindings)
        return self._project_tool_view(view_id, bindings)


class PermissionEngine:
    """Apply deterministic permission modes after call identity/policy checks.

    The engine returns a ``pause`` decision for the caller's HITL layer to
    present. It does not perform approval transport, and bypassing this engine
    does not bypass ToolView, hard-deny, ActiveSkill identity, or policy checks.

    Args:
        mode: One of ``"auto"``, ``"ask"``, ``"manual"``, or
            ``"bypass_permissions"``; shape ``str``. MainAgent normally uses
            ``"auto"``.

    Example:
        ``engine = PermissionEngine("ask")``
        ``decision = engine.decide(binding, normal_read_assessment, context)``
        ``decision.kind == "allow"``
    """

    def __init__(self, mode: str = "auto"):
        """Select the deterministic permission mode for subsequent calls.

        Args:
            mode: Supported mode name; shape ``str``. Use ``"auto"`` for the
                normal policy: reversible, low/medium risk work is allowed,
                while irreversible/high-risk work pauses for review.

        Raises:
            ValueError: If ``mode`` is outside the four supported values.

        Returns:
            ``None``; Stores the validated mode used by later permission decisions.

        Example:
            ``engine = PermissionEngine("auto")``
            ``engine.mode == "auto"``
        """

        if mode not in PERMISSION_MODES:
            raise ValueError(f"unknown permission mode: {mode!r}")
        self.mode = mode

    def decide(
        self,
        binding: ToolBinding,
        assessment: ActionAssessment,
        context: ToolCallContext,
    ) -> PermissionDecision:
        """Decide whether the assessed call is allowed, paused, or denied by mode.

        ToolRuntime performs identity, hard-deny, and policy validation before
        calling this method; this decision does not replace those checks.

        Args:
            binding: Resolved host binding for the call; shape ``ToolBinding``.
                It is reserved for future scoped-grant decisions by this engine.
            assessment: Per-call policy result; shape ``ActionAssessment``.
                For a normal read it has effects contained in
                ``{"metadata", "read"}`` and ``sensitivity="normal"``.
            context: Host-created invocation identity; shape ``ToolCallContext``.
                It is reserved for future scoped-grant decisions.

        Returns:
            ``PermissionDecision``. In ``ask`` mode a normal filesystem read is
            ``allow``; a write pauses. In ``auto`` mode, irreversible or
            high/critical-risk operations pause while other assessments allow.

        Example:
            ``decision = ask_engine.decide(fs_read_binding, normal_read_assessment, context)``
            ``decision.kind == "allow"``
            ``write_decision = ask_engine.decide(fs_write_binding, write_assessment, context)``
            ``write_decision.kind == "pause"``
        """

        del binding, context  # reserved for scoped grants and policy layers
        if self.mode == "bypass_permissions":
            return PermissionDecision("allow", "bypass_permissions")

        if self.mode == "manual":
            if assessment.effects <= {"metadata"}:
                return PermissionDecision("allow", "runtime metadata")
            return PermissionDecision("pause", "manual mode requires approval")

        if self.mode == "ask":
            safe_read = (
                assessment.effects <= {"metadata", "read"}
                and assessment.sensitivity == "normal"
            )
            if safe_read:
                return PermissionDecision("allow", "ask mode allows normal reads")
            return PermissionDecision("pause", "ask mode requires approval")

        guarded = (
            assessment.reversibility == "irreversible"
            or assessment.risk_level in {"high", "critical"}
            or bool(assessment.risk_flags & _AUTO_GUARD_FLAGS)
        )
        if guarded:
            return PermissionDecision(
                "pause", "auto mode requires review for irreversible/high-risk action"
            )
        return PermissionDecision("allow", "auto mode")


class ToolRuntime:
    """Build Agent Tool views and enforce the unified execution policy pipeline.

    The runtime owns per-Agent/Session capability requests, dynamic bindings,
    pending approvals, grants, and bounded audit events. ``CapabilityRegistry``
    remains the host-wide catalog; Session Skill bindings are overlaid only
    while building a view.

    Args:
        registry: Process-wide host Tool catalog; shape ``CapabilityRegistry``.
            The profile-scoped runtime fixture registers ``test.base``,
            ``test.task``, and ``test.skill`` here.
        profile: Host authorization boundary for this Agent; shape
            ``AgentProfile``. The fixture enables base by default and makes task
            and skill extensible.
        permission_engine: Optional permission decision engine; shape
            ``PermissionEngine | None``. ``None`` constructs one from the
            profile's default permission mode.
        max_audit_events: Positive maximum retained audit events; shape ``int``.
            The default is 1,000 events.

    Example:
        A runtime keeps Task and Skill requests separate so removing one source
        does not revoke the other's request::

            runtime = ToolRuntime(registry, profile)
            runtime.set_requested_capabilities({"test.task"}, source="task")
            runtime.set_requested_capabilities({"test.skill"}, source="skills")
            # runtime.requested_capabilities == {"test.task", "test.skill"}
    """

    def __init__(
        self,
        registry: CapabilityRegistry,
        profile: AgentProfile,
        permission_engine: PermissionEngine | None = None,
        max_audit_events: int = 1_000,
    ):
        """Bind the host catalog/profile and initialize isolated runtime state.

        Args:
            registry: Host catalog used to resolve capability IDs; shape
                ``CapabilityRegistry``. It is shared as immutable composition
                data, while runtime request/approval state is local to this
                instance.
            profile: This Agent's default/extensible/hard-deny policy; shape
                ``AgentProfile``.
            permission_engine: Optional policy mode engine; shape
                ``PermissionEngine | None``. When omitted, the runtime uses the
                profile's ``default_permission_profile``.
            max_audit_events: Positive upper bound for retained audit entries;
                shape ``int``. For example, ``100`` keeps the runtime's audit
                list bounded at one hundred events.

        Raises:
            ValueError: If ``max_audit_events`` is not positive.

        Returns:
            ``None``; Binds the supplied registry/profile and initializes this runtime instance’s request, approval, grant, and audit state.

        Example:
            ``runtime = ToolRuntime(registry, profile, max_audit_events=100)``
            ``runtime.registry is registry`` and ``runtime.profile is profile``
        """

        if max_audit_events <= 0:
            raise ValueError("max_audit_events must be positive")
        self.registry = registry
        self.effect_port: ToolEffectPort | None = None
        self.profile = profile
        self.permission_engine = permission_engine or PermissionEngine(
            profile.default_permission_profile
        )
        self._requested_capabilities_by_source: dict[str, frozenset[str]] = {}
        self._dynamic_bindings_by_source: dict[str, tuple[ToolBinding, ...]] = {}
        self._pending_approvals: dict[str, PendingApproval] = {}
        self._grants: dict[str, ActionGrant] = {}
        self._audit_events: list[dict[str, Any]] = []
        self.max_audit_events = max_audit_events

    def recovery_resources(self) -> tuple[ProcessHandleState, ...]:
        """Return distinct registered process-state ports for this runtime only."""
        values = {}
        for name in self.registry.capability_ids():
            binding = self.registry.get(name)
            resource = binding.recovery_resource if binding is not None else None
            if resource is not None:
                values[id(resource)] = resource
        return tuple(values.values())

    @property
    def requested_capabilities(self) -> frozenset[str]:
        """Return the union of current capability requests from all owners.

        Returns:
            ``frozenset[str]`` union across source-specific request sets. In the
            runtime test, Task requests ``test.task`` and Skills request
            ``test.skill``, so both IDs are present.

        Example:
            ``runtime.requested_capabilities == frozenset({"test.task", "test.skill"})``
        """

        requested: set[str] = set()
        for capabilities in self._requested_capabilities_by_source.values():
            requested.update(capabilities)
        return frozenset(requested)

    def requested_capabilities_for_source(
        self,
        source: str,
    ) -> frozenset[str]:
        """Read the request set owned by one lifecycle source.

        Args:
            source: Non-empty lifecycle owner key; shape ``str``. In the
                runtime test, ``"task"`` and ``"skills"`` hold separate sets.

        Returns:
            That source's ``frozenset[str]``, or an empty frozenset if it has
            made no request. The fixture's ``"task"`` source returns
            ``frozenset({"test.task"})``.

        Example:
            ``runtime.requested_capabilities_for_source("task") == frozenset({"test.task"})``
        """

        return self._requested_capabilities_by_source.get(source, frozenset())

    def set_requested_capabilities(
        self,
        capabilities: set[str] | frozenset[str],
        *,
        source: str = "runtime",
    ):
        """Replace one source's capability request set.

        Source ownership lets a caller clear or compensate only its own update
        without erasing another lifecycle owner's request.

        Args:
            capabilities: Replacement capability IDs; shape
                ``set[str] | frozenset[str]``. The fixture Task source sets
                ``{"test.task"}``.
            source: Non-empty request owner; shape ``str``. Use ``"task"`` for
                the Task controller or ``"skills"`` for Skill lifecycle.

        Raises:
            ValueError: If ``source`` is empty.

        Returns:
            ``None``; replaces the selected source entry with ``frozenset(capabilities)``. Other lifecycle owners’ entries remain unchanged.

        Example:
            ``runtime.set_requested_capabilities({"test.task"}, source="task")``
            ``runtime.requested_capabilities_for_source("task") == frozenset({"test.task"})``
        """

        if not source:
            raise ValueError("requested capability source must not be empty")
        self._requested_capabilities_by_source[source] = frozenset(capabilities)

    def clear_requested_capabilities(self, *, source: str = "runtime"):
        """Remove one lifecycle source's request set.

        Args:
            source: Owner whose request should be removed; shape ``str``. For
                example, clearing ``"skills"`` leaves the Task source intact.

        Returns:
            ``None``; removes the selected source entry if present and leaves all other source entries unchanged.

        Example:
            ``runtime.clear_requested_capabilities(source="skills")``
            ``runtime.requested_capabilities == frozenset({"test.task"})``
        """

        self._requested_capabilities_by_source.pop(source, None)

    def dynamic_bindings_for_source(self, source: str) -> tuple[ToolBinding, ...]:
        """Read the dynamic bindings currently owned by one Session source.

        Args:
            source: Lifecycle owner key; shape ``str``. For example,
                ``"skills"`` identifies bindings loaded by the Skill lifecycle.

        Returns:
            ``tuple[ToolBinding, ...]`` in the source's registration order, or
            ``()`` when no dynamic bindings are owned by that source.

        Example:
            ``skill_bindings = runtime.dynamic_bindings_for_source("skills")``
        """

        return self._dynamic_bindings_by_source.get(source, ())

    def set_dynamic_bindings(
        self,
        bindings: Sequence[ToolBinding],
        *,
        source: str,
    ) -> None:
        """Atomically replace one source's Session bindings after view preflight.

        Args:
            bindings: Candidate Skill or Session Tool bindings for the source.
            source: Non-empty owner key later used to replace or clear the bindings.

        Returns:
            ``None`` after the validated bindings replace the source's previous set.

        Raises:
            ValueError: If the source is empty, a candidate collides with another
                binding, or the profile cannot expose its defaults.

        Example:
            After loading ``novel-planner``, setting source ``"skills"`` to its
            resolved entrypoints makes that tuple available to the next ToolView.
        """

        if not source:
            raise ValueError("dynamic binding source must not be empty")
        proposed = dict(self._dynamic_bindings_by_source)
        proposed[source] = tuple(bindings)
        all_bindings = tuple(
            binding
            for source_name in sorted(proposed)
            for binding in proposed[source_name]
        )
        self.registry.build_view(
            self.profile,
            self.requested_capabilities,
            all_bindings,
        )
        self._dynamic_bindings_by_source = proposed

    def clear_dynamic_bindings(self, *, source: str) -> None:
        """Remove only the dynamic bindings owned by one source.

        Args:
            source: Owner key of the bindings to remove; other sources remain
                registered.

        Returns:
            ``None`` after removing the source entry. Clearing an unknown source
            is a no-op.

        Example:
            Unloading ``novel-planner`` with source ``"skills"`` removes its
            bindings while leaving other sources available to the next ToolView.
        """

        self._dynamic_bindings_by_source.pop(source, None)

    @property
    def dynamic_bindings(self) -> tuple[ToolBinding, ...]:
        """Return all Session bindings ordered by source and then source order.

        Returns:
            ``tuple[ToolBinding, ...]`` flattened in sorted owner-key order.
            This deterministic order feeds stable ToolView construction.

        Example:
            ``bindings = runtime.dynamic_bindings``
            ``bindings == runtime.dynamic_bindings_for_source("skills")``
        """

        return tuple(
            binding
            for source in sorted(self._dynamic_bindings_by_source)
            for binding in self._dynamic_bindings_by_source[source]
        )

    def build_view(
        self,
        *,
        additional_requested: frozenset[str] = frozenset(),
        additional_bindings: Sequence[ToolBinding] = (),
    ) -> ToolView:
        """Build the current profile-scoped view plus optional preflight additions.

        Additional values support checking a proposed Skill load for prompt
        budget and collisions before mutating the runtime's source-owned state.

        Args:
            additional_requested: Extra capability IDs to include in this
                preflight; shape ``frozenset[str]``. These are still intersected
                with the profile's extensible capabilities.
            additional_bindings: Proposed Session bindings to validate with
                current bindings; shape ``Sequence[ToolBinding]``. For example,
                pass a candidate Skill's entrypoint bindings before publishing
                them with ``set_dynamic_bindings``.

        Returns:
            Immutable ``ToolView`` containing the host defaults, currently
            requested extensible tools, current dynamic bindings, and any
            preflight additions that pass validation.

        Example:
            ``view = runtime.build_view()``
            ``view.binding("fs.read") is not None``
        """

        return self.registry.build_view(
            self.profile,
            self.requested_capabilities | additional_requested,
            (*self.dynamic_bindings, *additional_bindings),
        )

    def pending_approval(self, approval_id: str) -> PendingApproval | None:
        """Look up one pending approval by its exact runtime-generated ID.

        Args:
            approval_id: Approval ID returned in a paused Tool result; shape
                ``str``. Do not derive it from the Tool name or arguments.

        Returns:
            Matching ``PendingApproval``, or ``None`` after it was rejected,
            restored into another runtime, or was never created.

        Example:
            ``pending = runtime.pending_approval(paused.data["approval_id"])``
        """

        return self._pending_approvals.get(approval_id)

    def pending_approval_snapshot(self, approval_id: str) -> dict[str, Any] | None:
        """Export the host identity needed to checkpoint a pending approval.

        This trusted host API includes canonical arguments so a newly composed
        runtime can re-run current policy, ToolView, Skill ownership, and argument
        checks before accepting the saved approval identity.

        Args:
            approval_id: Exact ID returned in the paused Tool result; shape
                ``str``. For a manual-mode call, use
                ``paused.data["approval_id"]``.

        Returns:
            Snapshot mapping with approval/session/view/capability identity,
            assessment and argument digests, canonical ``arguments_json``, Skill
            owner fields, and serialized assessment; ``None`` if no such
            approval is pending. The mapping allows a fresh runtime to detect a
            changed Tool schema or normalized request.

        Example:
            ``snapshot = runtime.pending_approval_snapshot(paused.data["approval_id"])``
            ``snapshot["arguments_digest"] == paused.data["arguments_digest"]``
        """

        pending = self.pending_approval(approval_id)
        if pending is None:
            return None
        assessment = pending.assessment
        return {
            "approval_id": pending.id,
            "session_id": pending.session_id,
            "tool_view_id": pending.tool_view_id,
            "capability_id": pending.capability_id,
            "assessment_fingerprint": pending.assessment_fingerprint,
            "arguments_digest": pending.arguments_digest,
            "arguments_json": pending.arguments_json,
            "owner_skill_id": pending.owner_skill_id,
            "owner_skill_digest": pending.owner_skill_digest,
            "assessment": assessment_to_dict(assessment),
            **({"delivery": pending.delivery} if pending.delivery != "wait" else {}),
        }

    def reject(self, approval_id: str) -> PendingApproval:
        """Close a pending permission request without creating execution authority.

        Args:
            approval_id: Exact pending approval ID; shape ``str``. Use the ID
                carried by the paused Tool result.

        Returns:
            The removed ``PendingApproval`` record. Its associated grant is also
            removed, so a rejected write cannot be executed using that approval.

        Raises:
            ValueError: If this runtime has no pending request with that ID.

        Example:
            ``rejected = runtime.reject(paused.data["approval_id"])``
            ``runtime.pending_approval(rejected.id) is None``
        """

        pending = self._pending_approvals.pop(approval_id, None)
        self._grants.pop(approval_id, None)
        if pending is None:
            raise ValueError(f"unknown pending approval: {approval_id}")
        return pending

    async def restore_pending_approval(
        self,
        view: ToolView,
        name: str,
        arguments: str | dict,
        context: ToolCallContext,
        expected: Mapping[str, Any],
        *,
        dispatch: Callable[[], Awaitable[PreparedToolCall | ToolResult]] | None = None,
        delivery: str = "wait",
    ) -> PendingApproval:
        """Rebuild a checkpointed approval through current validation and policy.

        A checkpoint never restores authority by assigning private runtime
        dictionaries. The current definition, policy analyzer, ToolView, Skill
        package, and canonical arguments must independently reproduce the same
        approval identity. A temporary engine pauses preparation before handler
        execution; it is restored even when dispatch fails. Supply ``dispatch``
        when the model-facing call is a gateway (such as ``tool.invoke``) that
        must be replayed through the Agent's original dispatch path.

        Args:
            view: Current ``ToolView``; shape ``ToolView``. It must represent
                the same visible schema as the checkpointed request.
            name: Canonical model-visible Tool name; shape ``str``. For the
                normalized-digest test this is ``"test"``.
            arguments: Original Tool arguments as JSON text or mapping; shape
                ``str | dict``. The legacy test replays ``{"value": "100"}``
                against a schema that normalizes the value to integer ``100``.
            context: Reconstructed host ``ToolCallContext``; shape
                ``ToolCallContext``. Its Run, Session, capability, and view IDs
                must match the pending approval.
            expected: Saved approval snapshot mapping; shape
                ``Mapping[str, Any]``. For example, use the value returned by
                ``pending_approval_snapshot`` before checkpointing.
            dispatch: Optional zero-argument async replay callback; shape
                ``Callable[[], Awaitable[PreparedToolCall | ToolResult]] | None``.
                Use it for gateway calls; omit it to dispatch the canonical Tool
                name directly through this runtime.

        Returns:
            Recreated ``PendingApproval`` after the current call's approval ID,
            view, normalized arguments, assessment, and Skill identity match the
            saved snapshot.

        Raises:
            ValueError: If preparation does not pause, the checkpointed identity
                is malformed, or any current identity field differs. The B04
                legacy case rejects a rewritten normalized argument and leaves
                ``runtime._grants`` empty.

        Example:
            ``restored = await runtime.restore_pending_approval(view, "test", {"value": "100"}, context, snapshot)``
            A legacy snapshot with a mismatching assessment fingerprint raises
            ``ValueError`` instead of authorizing the replay.
        """

        class _PauseEveryAction:
            """Force restoration to prepare an approval without running a handler.

            Example:
                ``temporary_engine = _PauseEveryAction()``
                ``temporary_engine.decide(binding, assessment, context).kind == "pause"``
            """

            @staticmethod
            def decide(_binding, _assessment, _context):
                """Return a pause so the restored call stops before execution.

                Args:
                    _binding: Selected host binding; shape ``ToolBinding``. The
                        temporary restoration engine does not vary by binding.
                    _assessment: Current policy assessment; shape
                        ``ActionAssessment``. It is already checked by the
                        normal preparation path.
                    _context: Reconstructed call identity; shape
                        ``ToolCallContext``. It is likewise checked by normal
                        dispatch before an approval is captured.

                Returns:
                    ``PermissionDecision(kind="pause", reason="restoring durable approval")``.

                Example:
                    ``decision = temporary_engine.decide(binding, assessment, context)``
                    ``decision.kind == "pause"``
                """
                return PermissionDecision("pause", "restoring durable approval")

        original_engine = self.permission_engine
        self.permission_engine = _PauseEveryAction()
        try:
            if dispatch is None:
                result = await self.dispatch(
                    view, name, arguments, context, delivery=delivery
                )
            else:
                result = await dispatch()
        finally:
            self.permission_engine = original_engine
        if (
            not isinstance(result, ToolResult)
            or result.status != "paused"
            or not isinstance(result.data, Mapping)
        ):
            raise ValueError("checkpointed Tool call could not be reconstructed")
        approval_id = str(result.data.get("approval_id") or "")
        actual = self.pending_approval_snapshot(approval_id)
        identity_fields = (
            "approval_id",
            "session_id",
            "tool_view_id",
            "capability_id",
            "assessment_fingerprint",
            "arguments_digest",
            "arguments_json",
            "owner_skill_id",
            "owner_skill_digest",
            "delivery",
        )
        mismatch = actual is None or any(
            actual.get(field) != expected.get(field) for field in identity_fields
        )
        if mismatch:
            if actual is not None:
                self.reject(approval_id)
            raise ValueError("checkpointed Tool approval identity no longer matches")
        pending = self.pending_approval(approval_id)
        assert pending is not None
        return pending

    @property
    def audit_events(self) -> tuple[Mapping[str, Any], ...]:
        """Return a read-only snapshot of recent policy and execution events.

        Returns:
            A tuple of immutable mapping views, oldest retained event first.
            Entries contain identity and assessment metadata, not argument or
            result bodies. With a one-event limit after a denied ``fs.read`` of
            ``private/chapter.md``, the tuple contains that event's capability,
            run ID, denial status, and assessed resource.

        Example:
            After a ``tool.read`` dispatch is denied, inspect
            ``runtime.audit_events[-1]["status"]``; it is ``"denied"`` and
            ``runtime.audit_events[-1]["capability_id"]`` identifies the read
            capability. Attempting to assign through that event mapping raises
            ``TypeError``.
        """

        return tuple(MappingProxyType(dict(event)) for event in self._audit_events)

    def _audit(
        self,
        *,
        status: str,
        binding: ToolBinding,
        context: ToolCallContext,
        assessment: ActionAssessment,
        reason: str = "",
    ) -> None:
        """Append one bounded audit event without retaining call contents.

        The audit is runtime-local and drops the oldest events past
        ``max_audit_events``. It records identity, assessment, status, and a
        reason, but deliberately omits arguments, handler results, and secret
        bodies.

        Args:
            status: Lifecycle result such as ``"denied"`` or ``"success"``.
                Shape: ``str``; e.g. ``"denied"`` for an out-of-scope read.
            binding: Resolved capability and policy owner. Shape:
                ``ToolBinding``; e.g. the ``fs.read`` binding exposed in the
                current ToolView.
            context: Host-created identity for this invocation. Shape:
                ``ToolCallContext``; e.g. the read's run, session, and view IDs.
            assessment: Policy result for effects/resources/risk. Shape:
                ``ActionAssessment``; e.g. a read assessment resolving
                ``private/chapter.md``.
            reason: Human-readable policy or failure reason. Shape: ``str``;
                e.g. ``"path_outside_scope"``.

        Returns:
            ``None``. The event is appended and the list is trimmed if the
            configured limit is exceeded.

        Example:
            When ``fs.read`` is denied for ``private/chapter.md``, the caller
            appends ``status="denied"`` with the resolved resource and reason.
            A subsequent ``runtime.audit_events`` read exposes the denial
            metadata without storing the requested file contents.
        """

        self._audit_events.append({
            "status": status,
            "reason": reason,
            "run_id": context.run_id,
            "tool_call_id": context.tool_call_id,
            "agent_id": context.agent_id,
            "session_id": context.session_id,
            "iteration": context.iteration,
            "tool_view_id": context.tool_view_id,
            "capability_id": binding.capability_id,
            "owner_skill_id": binding.owner_skill_id,
            "owner_skill_digest": binding.owner_skill_digest,
            "assessment_fingerprint": assessment.assessment_fingerprint,
            "effects": tuple(sorted(assessment.effects)),
            "risk_level": assessment.risk_level,
            "risk_flags": tuple(sorted(assessment.risk_flags)),
            "resolved_resources": assessment.resolved_resources,
        })
        if len(self._audit_events) > self.max_audit_events:
            del self._audit_events[:-self.max_audit_events]

    def approve(self, approval_id: str, *, duration: str = "once") -> ActionGrant:
        """Turn a pending request into an exact host grant without exposing approval as a model Tool.

        The grant binds the session, ToolView, capability, assessment fingerprint,
        normalized-argument digest, and Skill identity. A different chapter path, changed
        arguments, or changed view does not consume it.

        Args:
            approval_id: Exact ID from a paused ToolResult, e.g. ``paused.data["approval_id"]`` for a manual-mode write to ``drafts/ch.00012.md``.
            duration: Grant lifetime accepted by ``ActionGrant``; use ``"once"`` to permit only the matching retry.

        Returns:
            The stored ``ActionGrant`` bound to the paused request's exact call identity.

        Raises:
            ValueError: ``approval_id`` is not pending in this runtime.

        Example:
            After ``fs.write`` pauses for ``{"path": "drafts/ch.00012.md", "content": "林晚推开旧宅的门。"}``, the host calls ``runtime.approve(paused.data["approval_id"], duration="once")``. An identical retry in that view is authorized; changing the path or content yields a different digest and remains unapproved.
        """

        pending = self._pending_approvals.get(approval_id)
        if pending is None:
            raise ValueError(f"unknown pending approval: {approval_id}")
        grant = ActionGrant(
            approval_id=pending.id,
            session_id=pending.session_id,
            tool_view_id=pending.tool_view_id,
            capability_id=pending.capability_id,
            assessment_fingerprint=pending.assessment_fingerprint,
            arguments_digest=pending.arguments_digest,
            duration=duration,
            owner_skill_id=pending.owner_skill_id,
            owner_skill_digest=pending.owner_skill_digest,
            delivery=pending.delivery,
        )
        self._grants[approval_id] = grant
        return grant

    def revoke_skill_authority(
        self,
        skill_id: str,
        package_digest: str | None = None,
    ) -> None:
        """Revoke pending approvals and grants owned by a Skill package.

        Skill unload and catalog refresh use this to prevent old code from
        retaining authority after its entrypoint is removed or its package is
        replaced. Omitting ``package_digest`` revokes all versions of that
        Skill ID; supplying it limits revocation to one exact package digest.

        Args:
            skill_id: Stable Skill owner ID. Shape: ``str``; e.g.
                ``"novel.outline"``.
            package_digest: Optional immutable package digest. Shape:
                ``str | None``; pass the unloaded package's digest to preserve
                authority belonging to a newer package with the same ID.

        Returns:
            ``None``. Matching pending approvals and grants are removed from
            this runtime; unrelated owners remain.

        Example:
            If Skill ``novel.outline`` is unloaded at digest ``sha256:old``,
            ``runtime.revoke_skill_authority("novel.outline", "sha256:old")``
            removes its paused requests and grants while leaving a grant from
            the newly loaded ``sha256:new`` package untouched.
        """

        def matches(value) -> bool:
            """Check whether an approval or grant belongs to the target package.

            Args:
                value: Pending approval or action grant being filtered. Shape:
                    ``PendingApproval | ActionGrant``; e.g. the record whose
                    ``owner_skill_id`` is ``"novel.outline"``.

            Returns:
                ``True`` when the owner ID matches and, if supplied, the
                package digest matches; otherwise ``False``.

            Example:
                During unload of ``novel.outline@sha256:old``, an approval for
                that digest matches, while ``novel.outline@sha256:new`` does not.
            """

            return (
                value.owner_skill_id == skill_id
                and (
                    package_digest is None
                    or value.owner_skill_digest == package_digest
                )
            )

        self._pending_approvals = {
            key: value
            for key, value in self._pending_approvals.items()
            if not matches(value)
        }
        self._grants = {
            key: value
            for key, value in self._grants.items()
            if not matches(value)
        }

    @staticmethod
    def _arguments_digest(arguments: dict) -> str:
        """Hash canonical normalized arguments for exact approval and receipt identity.

        Keys are sorted and JSON separators compacted, so insertion order does not
        affect the digest. Values are not coerced here: callers must supply the exact
        normalized object assessed by policy.

        Args:
            arguments: Normalized Tool argument object; for example ``{"path": "drafts/ch.00012.md", "content": "林晚推开旧宅的门。"}``.

        Returns:
            Lowercase 64-character SHA-256 hex digest included in approval and durable receipt identities.

        Example:
            The mappings ``{"path": "drafts/ch.00012.md", "content": "林晚推开旧宅的门。"}`` and the same keys in reverse order yield the same digest; changing the content to ``"门后传来脚步声。"`` yields a different digest.
        """

        payload = json.dumps(
            arguments,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _approval_id(
        binding: ToolBinding,
        context: ToolCallContext,
        assessment: ActionAssessment,
        arguments_digest: str,
        *,
        delivery: str = "wait",
    ) -> str:
        """Derive an approval ID bound to the complete assessed call identity.

        This deterministic ID prevents a grant for one Run/ToolCall, session,
        ToolView, capability, Skill package, assessment, or normalized argument
        object from authorizing another call.  The Run and ToolCall identity is
        deliberately part of the digest: two otherwise identical writes from
        different logical executions are separate approval decisions and must
        not collide in the global effect journal.

        Args:
            binding: Selected capability and optional Skill owner. Shape:
                ``ToolBinding``; e.g. the chapter ``fs.write`` binding.
            context: Host call identity. Shape: ``ToolCallContext``; e.g. the
                Run, ToolCall, iteration, session and ToolView used for a
                chapter-12 draft write.  A checkpoint retry preserves these
                fields, while a new logical call receives a fresh identity.
            assessment: Current policy result. Shape: ``ActionAssessment``;
                e.g. a write assessment resolving ``drafts/ch.00012.md``.
            arguments_digest: Digest of the normalized arguments. Shape:
                ``str``; e.g. the SHA-256 returned by ``_arguments_digest``.

        Returns:
            A deterministic 64-character lowercase SHA-256 hex ID. It is an
            opaque host identity, not a user-facing approval token.

        Example:
            Recomputing the ID for the paused chapter-12 write with the same
            Run, ToolCall, view, assessment and normalized path/content yields
            the pending ID; a new Run or ToolCall yields another ID even when
            the file arguments are identical.
        """

        if not isinstance(delivery, str) or delivery not in TOOL_DELIVERIES:
            raise ValueError(f"unsupported Tool delivery: {delivery!r}")
        fields = [
            # Domain-separate the new identity shape from approvals created by
            # the old session/view/arguments-only scheme.  This is intentionally
            # not backward-compatible: an old approval must never authorize a
            # fresh logical execution after the identity contract changes.
            "tool-approval-v2",
            context.run_id,
            context.tool_call_id,
            str(context.iteration),
            context.session_id,
            context.tool_view_id,
            binding.capability_id,
            binding.owner_skill_id or "",
            binding.owner_skill_digest or "",
            assessment.assessment_fingerprint,
            arguments_digest,
        ]
        # Preserve the historical wait identity exactly. Background is a
        # distinct authorization/recovery choice and gets a domain-separated
        # field only when explicitly selected.
        if delivery != "wait":
            fields.append(delivery)
        return hashlib.sha256("\0".join(fields).encode("utf-8")).hexdigest()

    async def prepare(
        self,
        view: ToolView,
        name: str,
        arguments: str | dict,
        context: ToolCallContext,
        *,
        delivery: str = "wait",
    ) -> PreparedToolCall | ToolResult:
        """Validate and authorize without effects or creating a durable Tool Run.

            Normalization and semantic/resource rejection precede grant lookup. A
            denied action cannot be approved, even in bypass mode. This runtime owns
            only in-memory approval/grant mutation, never a storage transaction.
            Structured backend failures retain their code/message and use the shared
            failure classification; unrelated analyzer faults stay policy_assessment_error.

        Args:
            view: Immutable ToolView that defines currently visible names and
                policies. Shape: ``ToolView``; e.g. the view exposing ``fs.read``.
            name: Canonical model-facing name in that view. Shape: ``str``;
                e.g. ``"fs.read"``.
            arguments: JSON object text or mapping; caller-owned mappings are
                not mutated. Shape: ``str | dict[str, Any]``; e.g.
                ``{"path": "drafts/ch.00012.md", "offset": 0}``.
            context: Host-created invocation identity, not model-controlled
                data. Shape: ``ToolCallContext``; e.g. the current session,
                run, and ToolView IDs for this read.
            delivery: Outer result delivery choice; shape ``str``. Omit it or
                pass ``"wait"`` for the legacy parent-waiting behavior; pass
                ``"background"`` only when the binding policy opts in.

        Returns:
            ``PreparedToolCall`` containing canonical arguments and the
            authorization identity, or a ``ToolResult`` describing a denial,
            invalid call, or approval pause. A valid call has no handler effect
            here; the caller chooses inline execution or durable scheduling.

        Example:
            Preparing ``fs.read`` with ``{"path": "drafts/ch.00012.md",
            "offset": 0}`` returns prepared work when policy allows it. In
            manual permission mode, preparing a chapter ``fs.write`` returns a
            paused ``ToolResult`` and does not write the file; the host must
            approve the exact request before a retry can be prepared.
        """
        if not isinstance(delivery, str) or delivery not in TOOL_DELIVERIES:
            return ToolResult(
                status="failed",
                error_code="invalid_delivery",
                message=f"unsupported Tool delivery: {delivery!r}",
            )
        binding = self._validate_identity(view, name, context)
        if isinstance(binding, ToolResult):
            return binding
        if self.effect_port is not None:
            recovered = await self.effect_port.recover_call(self, view, name, arguments, context)
            if recovered is not None:
                if (
                    isinstance(recovered, PreparedToolCall)
                    and recovered.delivery != delivery
                ):
                    return ToolResult(
                        status="failed",
                        error_code="delivery_mismatch",
                        message="recovered Tool delivery does not match the requested delivery",
                        assessment=recovered.assessment,
                    )
                return recovered
        parsed = self._parse_arguments(name, arguments)
        if isinstance(parsed, ToolResult):
            return parsed
        try:
            normalized = self._normalize_call(binding, parsed, context)
            self._validate_call(binding, normalized, context)
            assessment = self._assess(binding, normalized, context)
            bound = self._bind_delivery(binding, assessment, delivery)
            if isinstance(bound, ToolResult):
                return bound
            assessment = bound
        except ToolCallRejected as exc:
            return self._rejected_call(exc)
        except ExecutionPolicyError as exc:
            return self._execution_rejection(exc)
        except Exception as exc:
            return ToolResult(status="failed", error_code="policy_assessment_error",
                              message=f"{type(exc).__name__}: {exc}")
        return self._authorize_call(
            binding, normalized, context, assessment, delivery=delivery
        )

    def _normalize_call(self, binding: ToolBinding, arguments: dict,
                        context: ToolCallContext) -> dict:
        """Apply safe schema coercions and audit the paths that changed.

        Args:
            binding: Selected capability definition and policy. Shape:
                ``ToolBinding``; e.g. the numeric lookup Tool whose schema
                declares an integer ``limit``.
            arguments: Parsed root argument object. Shape: ``dict[str, Any]``;
                e.g. ``{"limit": "3"}`` before safe schema coercion.
            context: Host identity used to associate normalization audit data
                with the invocation. Shape: ``ToolCallContext``; e.g. the
                current lookup run and Tool call ID.

        Returns:
            A fresh normalized argument dictionary. For the example integer
            field, returns ``{"limit": 3}``; the caller's input mapping remains
            unchanged and an audit event records the changed path.

        Example:
            For a schema declaring ``limit`` as an integer, input
            ``{"limit": "3"}`` becomes ``{"limit": 3}``. The runtime records
            the normalized path as metadata before semantic validation runs.
        """
        normalized = normalize_arguments(arguments, binding.definition.input_schema)
        if normalized.paths:
            self._audit_events.append({
                "status": "arguments_normalized", "run_id": context.run_id,
                "tool_call_id": context.tool_call_id, "capability_id": binding.capability_id,
                "normalized_paths": list(normalized.paths),
            })
            self._audit_events[:] = self._audit_events[-self.max_audit_events:]
        return normalized.arguments

    @staticmethod
    def _validate_call(binding: ToolBinding, arguments: dict, context: ToolCallContext) -> None:
        """Validate normalized input against schema and optional policy validator.

        Args:
            binding: Selected Tool definition/policy. Shape: ``ToolBinding``;
                e.g. ``fs.read`` with its path/offset schema.
            arguments: Normalized root argument mapping. Shape:
                ``dict[str, Any]``; e.g. ``{"path": "drafts/ch.00012.md",
                "offset": 0}``.
            context: Host call identity and policy context. Shape:
                ``ToolCallContext``; e.g. the current session's read request.

        Returns:
            ``None`` when JSON Schema and the optional semantic validator both
            accept the normalized arguments; chapter-read ``offset=0`` is a
            valid example.

        Raises:
            InvalidArguments: If JSON schema validation fails.
            ToolCallRejected: If the policy validator rejects the call.

        Example:
            A chapter read with ``offset=0`` passes when the schema accepts the
            integer and the validator accepts the path. An ``offset=-1`` is
            rejected as ``InvalidArguments`` before permission assessment or
            handler dispatch.
        """
        validate_json_schema(arguments, binding.definition.input_schema)
        if binding.policy.validator is not None:
            binding.policy.validator(arguments, context)

    @staticmethod
    def _rejected_call(exc: ToolCallRejected) -> ToolResult:
        """Convert a structured pre-execution rejection to a ToolResult.

        Args:
            exc: Structured semantic or scope rejection. Shape:
                ``ToolCallRejected``; e.g. ``InvalidArguments`` for
                ``offset=-1`` or ``ActionDenied`` for a denied path.

        Returns:
            ``ToolResult`` with ``status="denied"`` for ``ActionDenied`` or
            ``status="failed"`` for other rejections. The original stable code,
            message, and repair kind are preserved.

        Example:
            An invalid chapter-read offset becomes
            ``ToolResult(status="failed", error_code="invalid_arguments",
            error_kind="fix_arguments")``; a scope rejection remains denied.
        """
        return ToolResult(status="denied" if isinstance(exc, ActionDenied) else "failed",
                          error_code=exc.code, message=exc.message, error_kind=exc.kind)

    @staticmethod
    def _execution_rejection(exc: ExecutionPolicyError) -> ToolResult:
        """Map a backend policy exception to its declared model-facing disposition.

        Args:
            exc: Backend/policy failure with stable code and disposition. Shape:
                ``ExecutionPolicyError``; e.g. a filesystem backend reporting
                ``path_outside_scope``.

        Returns:
            ``ToolResult`` carrying the original backend code/message and the
            shared classifier's ``failed`` or ``denied`` status and repair kind.

        Example:
            A filesystem ``path_outside_scope`` exception becomes a denied
            result retaining that code, so callers can distinguish scope
            enforcement from a generic handler error.
        """
        disposition = tool_failure_disposition(exc.code, exc.kind)
        return ToolResult(status=disposition.status, error_code=exc.code,
                          message=exc.message, error_kind=disposition.kind)

    def _authorize_call(self, binding: ToolBinding, parsed: dict,
                        context: ToolCallContext, assessment: ActionAssessment,
                        *, delivery: str = "wait"
                        ) -> PreparedToolCall | ToolResult:
        """Apply permission and exact-grant policy to an assessed call.

        A manual-mode call without a matching grant is recorded as a pending approval;
        a denied call does not become prepared work. A matching exact grant allows the
        runtime to return a PreparedToolCall for execution.

        Args:
            binding: Selected capability binding, such as manual-mode ``fs.write``.
            parsed: Normalized object; for a draft write, ``{"path": "drafts/ch.00012.md", "content": "林晚推开旧宅的门。"}``.
            context: Host identity for the current run, session, and ToolView that received this call.
            assessment: Validated effects, concrete resolved resources, and risk for the normalized arguments; here it resolves the chapter-12 draft write.

        Returns:
            ``PreparedToolCall`` when permission allows this exact request, otherwise a ``ToolResult`` such as paused ``approval_required`` or denied.

        Example:
            The first manual write to ``drafts/ch.00012.md`` returns paused status and stores its digest. After the host approves that ID, the unchanged retry returns ``PreparedToolCall``; changing the path or content no longer matches.
        """
        arguments_digest = self._arguments_digest(parsed)
        approval_id = self._approval_id(
            binding, context, assessment, arguments_digest, delivery=delivery
        )
        grant = self._grants.get(approval_id)
        grant_matches = self._grant_matches(
            grant, binding, context, assessment, arguments_digest,
            delivery=delivery,
        )
        decision = (
            PermissionDecision("allow", "exact host grant")
            if grant_matches
            else self.permission_engine.decide(binding, assessment, context)
        )
        if decision.kind == "pause":
            return self._pause(
                binding,
                parsed,
                context,
                assessment,
                arguments_digest,
                approval_id,
                decision.reason,
                delivery,
            )
        if decision.kind == "deny":
            self._audit(
                status="denied",
                binding=binding,
                context=context,
                assessment=assessment,
                reason=decision.reason,
            )
            return ToolResult(
                status="denied",
                error_code="permission_denied",
                error_kind="change_strategy",
                message=decision.reason,
                assessment=assessment,
            )

        # Authorization is consumed before returning durable work.  The prepared
        # receipt is the authority a replacement Tool worker validates and uses.
        if grant_matches and grant is not None and grant.duration == "once":
            self._grants.pop(approval_id, None)
        self._pending_approvals.pop(approval_id, None)
        return PreparedToolCall(
            binding=binding,
            arguments=parsed,
            context=context,
            assessment=assessment,
            arguments_digest=arguments_digest,
            approval_id=approval_id,
            authorization_reason=decision.reason,
            delivery=delivery,
        )

    async def dispatch_for_runner(
        self,
        view: ToolView,
        name: str,
        arguments: str | dict,
        context: ToolCallContext,
        *,
        delivery: str = "wait",
    ) -> PreparedToolCall | ToolResult:
        """Dispatch a model call and preserve durable work for its Agent host.

        Preparation always runs first. Rejections and approval pauses are
        returned directly; durable-mode calls are audited as scheduled and
        returned for the runner to checkpoint; only inline-mode calls execute
        here.

        Args:
            view: Current immutable visible Tool catalog. Shape: ``ToolView``;
                e.g. the view exposing ``fs.read`` for the active agent.
            name: Model-requested canonical Tool name. Shape: ``str``; e.g.
                ``"fs.read"``.
            arguments: JSON object text or mapping. Shape:
                ``str | dict[str, Any]``; e.g.
                ``{"path": "drafts/ch.00012.md", "offset": 0}``.
            context: Host-generated invocation identity. Shape:
                ``ToolCallContext``; e.g. the current run/session/view IDs.
            delivery: Optional result delivery selection; shape ``str``;
                defaults to ``"wait"`` and is checked against the binding's
                background policy before authorization.

        Returns:
            ``ToolResult`` for a completed inline call or rejected/paused call;
            ``PreparedToolCall`` for an authorized durable call that its caller
            must schedule. An inline call returns its handler data and assessed
            effects in the ToolResult.

        Example:
            A ReactAgent request to read ``drafts/ch.00012.md`` in inline mode
            returns the handler's read result. If the same visible Tool is
            configured for durable execution, this method returns a prepared
            receipt and leaves execution to the runner's durable host.
        """

        prepared = await self.prepare(
            view, name, arguments, context, delivery=delivery
        )
        if isinstance(prepared, ToolResult) or prepared.execution_mode == "durable":
            if isinstance(prepared, PreparedToolCall):
                self._audit(
                    status="scheduled",
                    binding=prepared.binding,
                    context=prepared.context,
                    assessment=prepared.assessment,
                    reason=prepared.authorization_reason,
                )
            return prepared
        return await self.execute_prepared(prepared)

    async def dispatch(
        self,
        view: ToolView,
        name: str,
        arguments: str | dict,
        context: ToolCallContext,
        *,
        delivery: str = "wait",
    ) -> ToolResult:
        """Dispatch for a caller that only accepts inline Tool results.

        This compatibility surface delegates to ``dispatch_for_runner``. If
        authorization succeeds but the binding requires durable execution, it
        returns a typed failure rather than executing inline and bypassing the
        durable host.

        Args:
            view: Current immutable ToolView. Shape: ``ToolView``; e.g. a view
                exposing the chapter ``fs.read`` Tool.
            name: Canonical Tool name. Shape: ``str``; e.g. ``"fs.read"``.
            arguments: JSON text or argument mapping. Shape:
                ``str | dict[str, Any]``; e.g.
                ``{"path": "drafts/ch.00012.md", "offset": 0}``.
            context: Host-created call identity. Shape: ``ToolCallContext``;
                e.g. the active run and session IDs.
            delivery: Optional result delivery selection; shape ``str``;
                defaults to ``"wait"`` for compatibility with legacy callers.

        Returns:
            The inline result or rejection. If the authorized binding is
            durable, returns ``ToolResult(status="failed",
            error_code="durable_execution_required")`` with the assessment.

        Example:
            A legacy inline caller dispatching a durable ``fs.write`` for
            ``drafts/ch.00012.md`` receives ``durable_execution_required`` and
            does not create the file; the Agent runner must schedule the
            prepared receipt through its durable host.
        """

        outcome = await self.dispatch_for_runner(
            view, name, arguments, context, delivery=delivery
        )
        if isinstance(outcome, ToolResult):
            return outcome
        return ToolResult(
            status="failed",
            error_code="durable_execution_required",
            message="this Tool call must be executed by a durable Agent host",
            assessment=outcome.assessment,
        )

    async def execute_prepared(self, prepared: PreparedToolCall, *, offload_sync: bool = False,
                               handler_errors: Literal["capture", "raise"] = "capture") -> ToolResult:
        """Commit a required start marker before an authorized inline effect.

        Verification exceptions are outside handler capture: a failed verifier
        must reach the durable recovery guard rather than becoming a retryable
        ordinary tool error. Standalone runtimes have no effect port.
        """
        port: ToolEffectPort | None = getattr(self, "effect_port", None)
        if port is not None:
            recovered = await port.before(prepared)
            if recovered is not None:
                return recovered
        result = await self._execute_prepared_impl(prepared, offload_sync=offload_sync, handler_errors=handler_errors)
        if port is not None:
            await port.after(prepared, result)
        return result

    async def _execute_prepared_impl(
        self,
        prepared: PreparedToolCall,
        *,
        offload_sync: bool = False,
        handler_errors: Literal["capture", "raise"] = "capture",
    ) -> ToolResult:
        """Invoke an authorized handler once and validate its returned value.

        This method does not repeat authorization. It consumes a
        ``PreparedToolCall`` created by ``prepare`` or revalidated from a
        durable receipt. In ``"raise"`` mode a handler/output exception is
        audited and re-raised so a durable Worker can seal an uncertain effect;
        ``"capture"`` mode converts it to a ToolResult.

        Args:
            prepared: Authorized call bound to its ToolView and normalized
                arguments. Shape: ``PreparedToolCall``; e.g. a restored
                chapter-12 ``fs.write`` receipt.
            offload_sync: Whether to run a synchronous handler in a worker
                thread. Shape: ``bool``; use ``True`` when a durable Worker
                must keep its asyncio heartbeat responsive during filesystem
                or other blocking work.
            handler_errors: Error handling mode. Shape:
                ``Literal["capture", "raise"]``; use ``"raise"`` in the
                durable Tool Adapter so a partial write followed by an
                exception remains an uncertain Worker outcome.

        Returns:
            ``ToolResult`` containing handler data and the assessed effects on
            success. In ``"capture"`` mode handler and output-schema failures
            are represented as failed/denied results.

        Raises:
            Exception: In ``"raise"`` mode, the original handler or output
                schema exception, after a failure audit event is appended.

        Example:
            The durable ``marker_write`` Tool Adapter restores a prepared
            receipt and calls with ``handler_errors="raise"``. If the marker
            handler writes the file and then raises, the same exception
            propagates to the Worker, allowing the host to seal the uncertain
            outcome instead of reporting a false ordinary failure.
        """

        binding = prepared.binding
        try:
            arguments = dict(prepared.arguments)
            if binding.handler_arguments is not None:
                arguments = dict(binding.handler_arguments(arguments, prepared.context))
            if offload_sync and not inspect.iscoroutinefunction(binding.handler):
                value = await asyncio.to_thread(binding.handler, **arguments)
            else:
                value = binding.handler(**arguments)
            if inspect.isawaitable(value):
                value = await value
            if isinstance(value, HumanReviewRequest):
                return ToolResult(status="paused", data={"human_review": asdict(value)}, assessment=prepared.assessment)
            if isinstance(value, ToolQuestion):
                return ToolResult(status='paused', data={'agent_question': asdict(value)}, assessment=prepared.assessment)
            if isinstance(value, UserQuestion):
                return ToolResult(status="paused", data={"user_question": asdict(value)}, assessment=prepared.assessment)
            self._validate_output(binding, value)
            self._audit(
                status="success",
                binding=binding,
                context=prepared.context,
                assessment=prepared.assessment,
                reason=prepared.authorization_reason,
            )
            return ToolResult.successful(value, prepared.assessment)
        except Exception as exc:
            result = self._handler_failure(exc, prepared.assessment)
            self._audit(
                status=result.status,
                binding=binding,
                context=prepared.context,
                assessment=prepared.assessment,
                reason=f"{type(exc).__name__}: {exc}",
            )
            if handler_errors == "raise":
                raise
            return result

    def _handler_failure(self, exc: Exception, assessment: ActionAssessment) -> ToolResult:
        """Convert a captured handler/output failure while retaining the assessed effect context.

        Structured policy exceptions retain their stable error code and repair guidance.
        Unexpected exceptions become ``tool_handler_error`` unless they expose a more
        specific code/message. The original assessment is attached in either case.

        Args:
            exc: Exception raised by the handler or output validator; for a scope denial, ``ActionDenied("path_outside_scope", "draft path is outside the workspace root")``.
            assessment: Assessment for the prepared call; for example, the filesystem write assessment resolving ``drafts/ch.00012.md``.

        Returns:
            ``ToolResult`` with ``denied`` or ``failed`` status, safe error fields, and the original ``ActionAssessment``.

        Example:
            Converting the ``ActionDenied`` above produces a denied result with ``error_code="path_outside_scope"`` and keeps the chapter draft assessment; a ``RuntimeError("disk unavailable")`` becomes ``tool_handler_error``.
        """
        if isinstance(exc, ExecutionPolicyError):
            result = self._execution_rejection(exc)
            result.assessment = assessment
            return result
        if isinstance(exc, ToolCallRejected):
            result = self._rejected_call(exc)
            result.assessment = assessment
            return result
        return ToolResult(
            status="failed",
            error_code=getattr(exc, "code", None) or "tool_handler_error",
            message=getattr(exc, "message", None) or f"{type(exc).__name__}: {exc}",
            assessment=assessment,
            error_kind=getattr(exc, "kind", None),
            retryable=bool(getattr(exc, "retryable", False)),
        )

    @staticmethod
    def _validate_output(binding: ToolBinding, value: Any) -> None:
        """Enforce a Tool's declared output contract after handler execution.

        Definitions without an output schema accept any handler value. A
        declared schema is checked structurally; invalid handler output is a
        programming/contract error, not a model argument repair opportunity.

        Args:
            binding: Tool definition and optional output schema. Shape:
                ``ToolBinding``; e.g. a lookup Tool declaring an object with an
                integer ``count`` field.
            value: Value returned by the handler. Shape: any JSON-compatible
                value expected by the schema; e.g. ``{"count": 2}``.

        Returns:
            ``None`` when no output schema is declared or the value conforms.

        Raises:
            ValueError: If output violates the declared contract.

        Example:
            A lookup handler returning ``{"count": 2}`` passes its declared
            output schema. Returning ``{"count": "two"}`` raises ``ValueError``;
            ``execute_prepared`` then records a failed handler/output event.
        """
        if binding.definition.output_schema is None:
            return
        try:
            validate_json_schema(value, binding.definition.output_schema)
        except InvalidArguments as exc:
            # Output is a handler contract, never a model argument repair.
            raise ValueError(f"invalid tool output: {exc}") from exc

    def restore_effect_call(self, view: ToolView, name: str, arguments: Any, context: ToolCallContext,
                            payload: Mapping[str, Any]) -> PreparedToolCall:
        """Resolve prior authority for observation, without re-running effect preconditions.

        A completed write may make its original overwrite=False precondition
        false. This read-only identity resolution permits verification first;
        callers must use restore_prepared before any NOT_DONE handler execution.
        """
        candidate = self._resolve_receipt(view, payload)
        prepared = self._validate_receipt_identity(candidate, candidate.arguments, payload)
        parsed = self._parse_arguments(name, arguments)
        if isinstance(parsed, ToolResult):
            raise ValueError("recovery call arguments are invalid")
        normalized = self._normalize_call(prepared.binding, parsed, context)
        if prepared.context != context or dict(prepared.arguments) != normalized:
            raise ValueError("recovery call differs from its persisted authority")
        return prepared

    def restore_prepared(
        self,
        view: ToolView,
        payload: Mapping[str, Any],
    ) -> PreparedToolCall:
        """Revalidate a durable receipt without creating new authority.

        The receipt is untrusted persisted data. Current ToolView visibility,
        binding/Skill identity, schemas, semantic validators, backend scope, and
        stable approval identity are checked again. The stored assessment is
        identity evidence, not a fresh grant; no handler or external transaction
        is started here.

        Args:
            view: Current authoritative ToolView. Shape: ``ToolView``; e.g. the
                view rebuilt by the chapter Agent after recovery.
            payload: Serialized prepared-call receipt. Shape:
                ``Mapping[str, Any]``; e.g. the mapping returned by
                ``PreparedToolCall.to_durable_dict()`` for ``marker_write``.

        Returns:
            A ``PreparedToolCall`` bound to the current handler only if current
            validation and all persisted identity fields agree.

        Raises:
            ToolCallRejected: Current arguments or eligibility reject the call.
            ExecutionPolicyError: A current backend rejects non-scope inputs.
            Scope failures are raised as ActionDenied with their original code.
            ValueError: A malformed/stale receipt or schema fails closed.
            Exception: A current analyzer fails; no execution is attempted.

        Args:
        Example:
            After recovery, a chapter-12 ``marker_write`` receipt with the same
            ToolView, normalized marker arguments, and package identity restores
            to prepared work. If an old receipt rewrites ``{"value": 100}`` as
            ``{"value": "100"}``, the normalized digest no longer matches and
            restoration raises ``ValueError`` before the marker handler runs.
        """
        candidate = self._resolve_receipt(view, payload)
        normalized = self._revalidate_receipt_policy(candidate)
        return self._validate_receipt_identity(candidate, normalized, payload)

    def _revalidate_receipt_policy(self, candidate: "ToolReceiptCandidate") -> dict:
        """Re-run current validation and backend eligibility for a receipt.

        Args:
            candidate: Receipt already resolved against the current view, with
                binding, arguments, context, and saved assessment. Shape:
                ``ToolReceiptCandidate``; e.g. a recovered ``fs.read`` receipt
                for ``drafts/ch.00012.md``.

        Returns:
            Freshly normalized argument dictionary produced by the current
            schema. It is later compared with the receipt's stable digest.

        Raises:
            ActionDenied: If current backend scope now denies the operation.
            ExecutionPolicyError: For other structured backend failures.
            Exception: If current policy analysis fails.

        Example:
            A recovered ``fs.read`` receipt is normalized and checked against
            the current path scope before any handler call. If scope now rejects
            ``private/chapter.md``, restoration raises ``ActionDenied`` with the
            backend's original code.
        """
        try:
            normalized = self._normalize_call(candidate.binding, candidate.arguments, candidate.context)
            self._validate_call(candidate.binding, normalized, candidate.context)
            assessment = self._assess(
                candidate.binding, normalized, candidate.context
            )
            bound = self._bind_delivery(
                candidate.binding, assessment, candidate.delivery
            )
            if isinstance(bound, ToolResult):
                raise ValueError(bound.error_code or bound.message)
        except ExecutionPolicyError as exc:
            if tool_failure_disposition(exc.code, exc.kind).status == "denied":
                raise ActionDenied(exc.code, exc.message) from exc
            raise
        return normalized

    def _resolve_receipt(self, view: ToolView, payload: Mapping[str, Any]) -> "ToolReceiptCandidate":
        """Parse and resolve persisted receipt fields against the current view.

        Args:
            view: Current authoritative ToolView. Shape: ``ToolView``; e.g. the
                chapter Agent's rebuilt view exposing ``marker_write``.
            payload: JSON-safe durable receipt mapping. Shape:
                ``Mapping[str, Any]``; e.g. the value returned by
                ``PreparedToolCall.to_durable_dict()``.

        Returns:
            ``ToolReceiptCandidate`` containing the resolved current binding,
            receipt arguments, reconstructed host context, and saved assessment.

        Raises:
            ValueError: If receipt shape/version or current tool identity is invalid.

        Example:
            A chapter ``marker_write`` receipt resolves only when its schema
            version is supported, its context/assessment/arguments are mappings,
            and the named Tool is visible in the current view. A removed Tool
            or malformed receipt raises ``ValueError``.
        """
        if int(payload.get("schema_version", 0)) != 1:
            raise ValueError("unsupported prepared Tool schema version")
        name = str(payload.get("tool_name") or "")
        raw_context = payload.get("context")
        raw_assessment = payload.get("assessment")
        arguments = payload.get("arguments")
        delivery = payload.get("delivery", "wait")
        if not isinstance(raw_context, Mapping) or not isinstance(raw_assessment, Mapping):
            raise ValueError("prepared Tool identity is malformed")
        if not isinstance(arguments, Mapping):
            raise ValueError("prepared Tool arguments are malformed")
        if not isinstance(delivery, str) or delivery not in TOOL_DELIVERIES:
            raise ValueError(f"unsupported Tool delivery: {delivery!r}")
        context = ToolCallContext(**dict(raw_context))
        binding_or_error = self._validate_identity(view, name, context)
        if isinstance(binding_or_error, ToolResult):
            raise ValueError(binding_or_error.error_code or binding_or_error.message)
        binding = binding_or_error
        assessment = assessment_from_dict(raw_assessment)
        self._validate_assessment(binding, assessment)
        return ToolReceiptCandidate(
            binding, dict(arguments), context, assessment, str(delivery)
        )

    def _validate_receipt_identity(self, candidate: "ToolReceiptCandidate", normalized: dict,
                                   payload: Mapping[str, Any]) -> PreparedToolCall:
        """Compare stable receipt identity and rebuild prepared work without regranting.

        Args:
            candidate: Current binding and saved assessment resolved from the
                receipt. Shape: ``ToolReceiptCandidate``; e.g. the current
                ``marker_write`` binding and chapter marker assessment.
            normalized: Arguments accepted by current schema and policy. Shape:
                ``dict[str, Any]``; e.g. ``{"chapter": "ch.00012",
                "marker": "reveal"}``.
            payload: Persisted identity fields to compare. Shape:
                ``Mapping[str, Any]``; e.g. the original durable receipt.

        Returns:
            ``PreparedToolCall`` bound to the current handler, normalized
            arguments, saved assessment, and the receipt's exact approval ID.

        Raises:
            ValueError: If capability, owner, digest, or approval identity changed.

        Example:
            If the recovered ``marker_write`` arguments still identify
            ``ch.00012`` and their digest matches, restoration returns prepared
            work. Changing the chapter or marker changes the digest and fails
            closed with ``ValueError``.
        """
        binding, context, assessment = (
            candidate.binding, candidate.context, candidate.assessment
        )
        arguments_digest = self._arguments_digest(normalized)
        expected_approval = self._approval_id(
            binding, context, assessment, arguments_digest,
            delivery=candidate.delivery,
        )
        stable_pairs = {
            "capability_id": binding.capability_id,
            "authorization_capability_id": binding.authorization_capability,
            "owner_skill_id": binding.owner_skill_id,
            "owner_skill_digest": binding.owner_skill_digest,
            "arguments_digest": arguments_digest,
            "approval_id": expected_approval,
            "idempotency": binding.policy.idempotency,
        }
        if payload.get("delivery", "wait") != candidate.delivery:
            raise ValueError("prepared Tool delivery no longer matches its binding")
        if any(payload.get(key) != value for key, value in stable_pairs.items()):
            raise ValueError("prepared Tool identity no longer matches its binding")
        return PreparedToolCall(
            binding=binding,
            arguments=normalized,
            context=context,
            assessment=assessment,
            arguments_digest=arguments_digest,
            approval_id=expected_approval,
            authorization_reason=str(payload.get("authorization_reason") or ""),
            delivery=candidate.delivery,
        )

    def _validate_identity(
        self, view: ToolView, name: str, context: ToolCallContext
    ) -> ToolBinding | ToolResult:
        """Check tool visibility, exact view/capability, and active Skill identity.

        Args:
            view: Current immutable view used for dispatch. Shape: ``ToolView``;
                e.g. a view exposing ``fs.read`` but not ``test.hidden``.
            name: Canonical model-visible Tool name. Shape: ``str``; e.g.
                ``"fs.read"``.
            context: Host call identity including view, capability, and Skill
                owner. Shape: ``ToolCallContext``; e.g. the context created for
                this session's current view.

        Returns:
            The matching ``ToolBinding`` or a model-safe ``ToolResult`` when the
            name is hidden, the view/capability is stale, or delegated authority
            is invalid.

        Example:
            A request for hidden ``test.hidden`` returns ``unknown_tool``. A
            request for visible ``fs.read`` paired with an obsolete ToolView ID
            returns ``stale_tool_view`` before argument parsing or policy work.
        """
        binding = view.binding(name)
        if binding is None:
            return ToolResult(
                status="failed", error_code="unknown_tool",
                message=f"unknown or unavailable tool: {name}",
            )
        if context.tool_view_id != view.id:
            return ToolResult(
                status="failed", error_code="tool_view_mismatch",
                message="tool call does not belong to this ToolView snapshot",
            )
        if context.capability_id != binding.capability_id:
            return ToolResult(
                status="failed", error_code="capability_mismatch",
                message="tool call capability does not match its binding",
            )
        if binding.authorization_capability in self.profile.hard_denied_capabilities:
            return ToolResult(
                status="denied", error_code="permission_denied", error_kind="change_strategy",
                message="capability is hard-denied by the Agent profile",
            )
        if binding.owner_skill_id is not None and (
            context.active_skill_id != binding.owner_skill_id
            or context.active_skill_digest != binding.owner_skill_digest
        ):
            return ToolResult(
                status="failed", error_code="active_skill_mismatch",
                message="tool call does not match its ActiveSkill identity",
            )
        return binding

    @staticmethod
    def _parse_arguments(name: str, arguments: str | dict) -> dict | ToolResult:
        """Decode arguments into a detached root JSON object.

        The parser accepts JSON text or a Python dictionary. It rejects arrays,
        scalars, malformed JSON, and unsupported Python values as a ToolResult
        so the model-facing dispatcher can report bad input without invoking a
        validator or handler.

        Args:
            name: Tool name included in an input error. Shape: ``str``; e.g.
                ``"fs.read"``.
            arguments: JSON object text or mapping. Shape:
                ``str | dict[str, Any]``; e.g.
                ``'{"path":"drafts/ch.00012.md","offset":0}'``.

        Returns:
            A new plain ``dict[str, Any]`` when the input decodes to an object;
            otherwise a failed ``ToolResult`` with ``bad_arguments_json`` or
            ``bad_arguments_type``.

        Example:
            Passing ``'{"path":"drafts/ch.00012.md","offset":0}'`` for
            ``fs.read`` returns ``{"path": "drafts/ch.00012.md", "offset": 0}``.
            Passing ``'["drafts/ch.00012.md"]'`` returns
            ``bad_arguments_type`` because the root is an array, not an object.
        """
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments) if arguments else {}
            except json.JSONDecodeError as exc:
                return ToolResult(
                    status="failed", error_code="bad_arguments_json",
                    message=f"bad arguments json for {name}: {exc}",
                )
        elif isinstance(arguments, dict):
            parsed = dict(arguments)
        else:
            return ToolResult(
                status="failed", error_code="bad_arguments_type",
                message=f"arguments for {name} must be JSON text or an object",
            )
        if not isinstance(parsed, dict):
            return ToolResult(
                status="failed", error_code="bad_arguments_type",
                message=f"arguments for {name} must decode to a JSON object",
            )
        return parsed

    @staticmethod
    def _bind_delivery(
        binding: ToolBinding,
        assessment: ActionAssessment,
        delivery: str,
    ) -> ActionAssessment | ToolResult:
        """Bind the requested result delivery to a valid policy assessment.

        ``wait`` is the pre-background behavior and therefore leaves the
        existing assessment fingerprint untouched. ``background`` is allowed
        only by an opted-in durable policy and receives a distinct
        domain-separated fingerprint so a wait approval cannot authorize it.

        Args:
            binding: Capability whose static policy is the delivery ceiling.
            assessment: Current validated per-call assessment.
            delivery: Requested outer delivery value, ``"wait"`` or
                ``"background"``.

        Returns:
            The unchanged wait assessment or a background-bound assessment;
            returns a failed ``ToolResult`` when the policy rejects background.
        """
        if delivery == "wait":
            return assessment
        if not isinstance(delivery, str) or delivery not in TOOL_DELIVERIES:
            return ToolResult(
                status="failed",
                error_code="invalid_delivery",
                message=f"unsupported Tool delivery: {delivery!r}",
                assessment=assessment,
            )
        if not binding.policy.supports_background:
            return ToolResult(
                status="failed",
                error_code="background_delivery_not_supported",
                message="this Tool does not support background delivery",
                assessment=assessment,
            )
        if assessment.execution_mode != "durable":
            return ToolResult(
                status="failed",
                error_code="background_delivery_requires_durable",
                message="background delivery requires a durable Tool assessment",
                assessment=assessment,
            )
        fingerprint = hashlib.sha256(
            f"{assessment.assessment_fingerprint}\0background".encode("utf-8")
        ).hexdigest()
        return replace(assessment, assessment_fingerprint=fingerprint)

    def _assess(
        self, binding: ToolBinding, arguments: dict, context: ToolCallContext
    ) -> ActionAssessment:
        """Run the binding's analyzer and bind its selected execution mode into the assessment identity.

        The analyzer resolves effects, resource domains, risk, and concrete targets.
        The runtime checks them against the ToolPolicy ceiling, then hashes the raw
        assessment fingerprint together with the execution mode so an approval or
        receipt cannot silently switch between inline and durable routing.

        Args:
            binding: Tool capability and its declared policy; e.g. the filesystem write binding.
            arguments: Normalized root object; for a chapter edit, ``{"path": "drafts/ch.00012.md", "content": "林晚推开旧宅的门。"}``.
            context: Host call/session/ToolView identity supplied to the analyzer.

        Returns:
            Validated ``ActionAssessment`` with a fingerprint bound to the selected execution mode; the example resolves a write effect and the chapter-12 draft resource.

        Raises:
            TypeError: The analyzer returns anything other than ``ActionAssessment``.
            ValueError: The assessment exceeds declared effects, resource domains, or execution modes.

        Example:
            If the policy permits both inline and durable execution, assessing the same chapter draft arguments with mode ``"durable"`` yields an assessment fingerprint different from the otherwise identical ``"inline"`` assessment.
        """
        assessment = binding.policy.assess(arguments, context)
        if not isinstance(assessment, ActionAssessment):
            raise TypeError("analyzer must return ActionAssessment")
        self._validate_assessment(binding, assessment)
        raw_fingerprint = assessment.assessment_fingerprint or hashlib.sha256(
            (binding.capability_id + "\0" + self._arguments_digest(arguments)).encode(
                "utf-8"
            )
        ).hexdigest()
        # Execution routing participates in approval and replay identity.
        fingerprint = hashlib.sha256(
            f"{raw_fingerprint}\0{assessment.execution_mode}".encode("utf-8")
        ).hexdigest()
        return replace(assessment, assessment_fingerprint=fingerprint)

    @staticmethod
    def _validate_assessment(
        binding: ToolBinding, assessment: ActionAssessment
    ) -> None:
        """Reject analyzer output that exceeds declared policy capabilities.

        Args:
            binding: Binding whose policy declares maximum effects, domains,
                and execution modes. Shape: ``ToolBinding``; e.g. a filesystem
                Tool declaring only ``{"read", "write"}`` effects.
            assessment: Analyzer result to validate. Shape:
                ``ActionAssessment``; e.g. a proposed ``delete`` effect from
                the filesystem analyzer.

        Returns:
            ``None`` when all assessed effects, resource domains, and execution
            modes are within the ToolPolicy's declared maximums; a declared
            chapter ``write`` effect passes this check.

        Raises:
            ValueError: If effects, resource domains, or execution mode exceed policy.

        Example:
            A ``write`` assessment for a chapter draft passes when ``write`` is
            declared. If an analyzer reports ``delete`` but the binding only
            declares read/write, validation raises ``ValueError`` before
            authorization.
        """
        undeclared_effects = assessment.effects - binding.policy.possible_effects
        if undeclared_effects:
            raise ValueError(
                f"assessment exceeds declared effects: {sorted(undeclared_effects)}"
            )
        undeclared_domains = assessment.resource_domains - binding.policy.resource_domains
        if undeclared_domains:
            raise ValueError(
                "assessment exceeds declared resource domains: "
                f"{sorted(undeclared_domains)}"
            )
        if assessment.execution_mode not in binding.policy.possible_execution_modes:
            raise ValueError(
                "assessment exceeds declared execution modes: "
                f"{assessment.execution_mode!r}"
            )

    @staticmethod
    def _grant_matches(
        grant: ActionGrant | None,
        binding: ToolBinding,
        context: ToolCallContext,
        assessment: ActionAssessment,
        arguments_digest: str,
        *,
        delivery: str = "wait",
    ) -> bool:
        """Check an exact grant against session, view, capability, assessment, and args.

        Args:
            grant: Stored host grant, if one exists for the derived ID. Shape:
                ``ActionGrant | None``; e.g. the one-time grant returned by
                approving a chapter write.
            binding: Current selected capability binding. Shape:
                ``ToolBinding``; e.g. the current ``fs.write`` binding.
            context: Current host call identity. Shape: ``ToolCallContext``;
                e.g. the session and ToolView for this retry.
            assessment: Newly computed policy assessment. Shape:
                ``ActionAssessment``; e.g. the write assessment for the target
                chapter path.
            arguments_digest: Stable digest of normalized arguments. Shape:
                ``str``; e.g. the digest of the path and content being written.

        Returns:
            ``True`` only when every session, view, capability, assessment,
            argument, and Skill-owner field matches; otherwise ``False``.

        Example:
            A one-time grant for writing ``drafts/ch.00012.md`` matches a retry
            of that exact request in the same session/view. Retrying with
            ``drafts/ch.00013.md`` returns ``False`` even if the same capability
            is used.
        """
        return bool(
            grant is not None
            and grant.session_id == context.session_id
            and grant.tool_view_id == context.tool_view_id
            and grant.capability_id == binding.capability_id
            and grant.assessment_fingerprint == assessment.assessment_fingerprint
            and grant.arguments_digest == arguments_digest
            and grant.owner_skill_id == binding.owner_skill_id
            and grant.owner_skill_digest == binding.owner_skill_digest
            and grant.delivery == delivery
        )

    def _pause(
        self,
        binding: ToolBinding,
        arguments: dict,
        context: ToolCallContext,
        assessment: ActionAssessment,
        arguments_digest: str,
        approval_id: str,
        reason: str,
        delivery: str = "wait",
    ) -> ToolResult:
        """Store the exact pending identity and return approval details to the host.

        The pending record captures canonical normalized arguments and assessed
        resources so a host can show what will happen and later approve only
        that call. It does not execute the handler or grant authority.

        Args:
            binding: Selected capability binding. Shape: ``ToolBinding``;
                e.g. the manual-mode ``fs.write`` binding.
            arguments: Normalized root argument object. Shape:
                ``dict[str, Any]``; e.g.
                ``{"path": "drafts/ch.00012.md", "content": "new scene"}``.
            context: Host call/session/view identity. Shape:
                ``ToolCallContext``; e.g. the chapter session and active view.
            assessment: Policy assessment displayed to the trusted approver.
                Shape: ``ActionAssessment``; e.g. write effect plus resolved
                ``drafts/ch.00012.md`` resource.
            arguments_digest: Digest of normalized arguments. Shape: ``str``;
                e.g. the canonical digest for that path/content pair.
            approval_id: Stable exact-request identifier. Shape: ``str``;
                e.g. the ID later returned to ``approve``.
            reason: Permission engine explanation. Shape: ``str``; e.g.
                ``"manual approval required"``.

        Returns:
            A paused ``ToolResult`` with ``error_code="approval_required"``;
            its data contains the approval ID, summary, risk, effects,
            resolved resources, and execution mode.

        Example:
            A manual-mode chapter write returns
            ``status="paused"`` and identifies ``drafts/ch.00012.md`` in
            ``data["resolved_resources"]``. The host can present that target,
            approve the returned ID, and allow only an identical retry.
        """
        pending = PendingApproval(
            id=approval_id,
            session_id=context.session_id,
            tool_view_id=context.tool_view_id,
            capability_id=binding.capability_id,
            assessment_fingerprint=assessment.assessment_fingerprint,
            arguments_digest=arguments_digest,
            arguments_json=json.dumps(
                arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ),
            assessment=assessment,
            owner_skill_id=binding.owner_skill_id,
            owner_skill_digest=binding.owner_skill_digest,
            delivery=delivery,
        )
        self._pending_approvals[approval_id] = pending
        self._audit(
            status="paused", binding=binding, context=context,
            assessment=assessment, reason=reason,
        )
        data = {
            "approval_id": approval_id,
            "summary": assessment.summary,
            "risk_level": assessment.risk_level,
            "effects": sorted(assessment.effects),
            "resolved_resources": list(assessment.resolved_resources),
            "execution_mode": assessment.execution_mode,
        }
        if delivery != "wait":
            data["delivery"] = delivery
        return ToolResult(
            status="paused",
            data=data,
            error_code="approval_required",
            message=reason,
            assessment=assessment,
            retryable=True,
        )
