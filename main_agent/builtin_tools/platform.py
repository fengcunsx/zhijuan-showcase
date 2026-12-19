"""MainAgent builtin catalog, policy metadata, and progressive gateway dispatch."""

from __future__ import annotations

from agent.human_review import HumanReviewRequest

from agent.mailbox_tools import mailbox_bindings
from agent.user_question import MAX_OPTION_LENGTH, MAX_OPTIONS, MAX_QUESTION_LENGTH, USER_QUESTION_TOOL, UserQuestion

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable

from agent.execution import FilesystemBackend, ProcessBackend, PythonBackend, WebBackend
from agent.execution.errors import tool_failure_disposition
from agent.tool_arguments import normalize_arguments
from agent.tool_effects import ToolEffectKind
from agent.tools import (
    ActionAssessment,
    InvalidArguments,
    AgentProfile,
    CapabilityRegistry,
    PermissionEngine,
    PreparedToolCall,
    ToolBinding,
    ToolCallContext,
    ToolDefinition,
    ToolPolicy,
    ToolResult,
    ToolRuntime,
    validate_json_schema,
)
from main_agent.builtin_tools.agent_control import SubAgentControlBackend
from main_agent.builtin_tools.sandbox_policy import assess_invocation, isolation_description
from main_agent.builtin_tools.control import ArtifactBackend, SessionControlBackend
from main_agent.builtin_tools.invoke_envelope import (
    DuplicateJsonKeyError,
    InvokeEnvelopeError,
    normalize_invoke_envelope,
    reject_duplicate_json_keys,
)
from main_agent.builtin_tools.projection import ProgressiveToolProjection
from main_agent.builtin_tools.recovery import (
    BackendEffectVerifier, SessionOperationVerifier, task_call_arguments,
)
from main_agent.session_mutation_receipts import mutation_receipt_arguments


def _validate_read_range(arguments: dict, context: ToolCallContext) -> None:
    """Reject invalid byte slices before path assessment, effects or authorization.

            Missing values retain FilesystemBackend defaults; nothing is injected.

        Raises:
            InvalidArguments: Offset is negative or an explicit limit is nonpositive.

        Args:
            arguments: ``dict`` Shape: ``dict``; example: ``arguments={"path": "chapters/ch.00012.md", "offset": 0, "limit": 200}``.
            context: ``ToolCallContext`` Shape: ``ToolCallContext``; example: ``context=None``.

        Returns:
            Returns ``None`` when the requested byte range is valid.

            It does not mutate the backend or perform a read; the backend validates the path and range later.

        Example:
            ``result = _validate_read_range(arguments={"path": "chapters/ch.00012.md", "offset": 0, "limit": 200}, context=None)``
    """
    del context
    if arguments.get("offset", 0) < 0:
        raise InvalidArguments("$.offset", "offset must be non-negative")
    if "limit" in arguments and arguments["limit"] <= 0:
        raise InvalidArguments("$.limit", "limit must be positive")


def _object(properties: dict[str, Any], required: Iterable[str] = ()) -> dict[str, Any]:
    """Build the strict object-schema envelope used by MainAgent native tool definitions.

    Every generated object rejects unspecified fields through
    ``additionalProperties=False``; validation of individual property values is
    defined by the supplied property schemas.

    Args:
        properties: Mapping of JSON Schema property names to their schemas, such as
            ``{"path": STRING, "limit": {"type": "integer"}}`` for a read tool.
        required: Iterable of field names that the provider must supply. The
            iterable is materialized into the returned schema's list.

    Returns:
        JSON Schema mapping with ``type="object"``, the same ``properties``, a
        list-valued ``required``, and ``additionalProperties=False``.

    Example:
        ``_object({"path": STRING, "limit": {"type": "integer"}}, ("path",))`` returns ``{"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"], "additionalProperties": False}``, so ``limit`` is optional while an extra key is disallowed."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


STRING = {"type": "string"}
BOOLEAN = {"type": "boolean"}
INTEGER = {"type": "integer"}
STRING_ARRAY = {"type": "array", "items": STRING}


TOOL_SEARCH_DEFINITION = ToolDefinition(
    name="tool.search",
    description="Find a currently available deferred capability and load its exact invocation contract.",
    input_schema=_object(
        {"query": STRING, "limit": INTEGER},
        ("query",),
    ),
)

TOOL_INVOKE_DEFINITION = ToolDefinition(
    name="tool.invoke",
    description="Invoke one previously loaded deferred capability through the host authorization gateway.",
    input_schema=_object(
        {
            "extension_view_id": STRING,
            "capability_id": STRING,
            "delivery": {"type": "string", "enum": ["wait", "background"]},
            "arguments": {"type": "object"},
        },
        ("extension_view_id", "capability_id", "arguments"),
    ),
)

# Model-visible tools whose argument identity cannot be guessed from a
# last-value-wins duplicate key. The native author pair edits author-owned
# documents, so repeated target fields must fail instead of silently choosing.
_STRICT_DUPLICATE_KEY_TOOLS = frozenset({
    TOOL_INVOKE_DEFINITION.name,
    "workspace_author_read",
    "workspace_author_edit",
})


def _argument_feedback(reason: str, name: str) -> str:
    """Bound trusted diagnostics and append a value-free invocation example.

    Args:
        reason: Host-generated explanation; callers must not pass raw payloads.
        name: Tool name used only to select the gateway-specific format hint.

    Returns:
        At most 512 characters, with no supplied argument values interpolated.
    """
    hint = ' Provide a JSON object, not a string or array.'
    if name == TOOL_INVOKE_DEFINITION.name:
        hint = (' tool.invoke root shape: {"extension_view_id": "...", '
                '"capability_id": "fs.write", "arguments": {...}}. '
                'Do not wrap these root fields in another arguments object. '
                'Optional root field "delivery" accepts "wait" or "background".')
    return (reason + hint)[:512]


def _invoke_schema_feedback(error: InvalidArguments) -> str:
    """Describe an envelope violation without echoing values or unknown keys.

    Known schema paths and constraints are safe to display. An extra key can
    itself contain user content, so report the allowed keys instead of its name.
    This formats an existing rejection and never repairs or revalidates input.

    Args:
        error: Rejection raised by validation of the tool.invoke envelope.

    Returns:
        Bounded repair instructions derived only from the trusted schema.
    """
    properties = TOOL_INVOKE_DEFINITION.input_schema["properties"]
    field = error.path.removeprefix("$.")
    if field == "delivery":
        reason = '$.delivery: expected "wait" or "background".'
    elif field in properties:
        if error.message.endswith("required field is missing"):
            reason = f"{error.path}: required field is missing."
        else:
            reason = f"{error.path}: expected type {properties[field]['type']}."
    else:
        reason = ('Unexpected root field; only extension_view_id, capability_id, '
                  'delivery, and arguments are allowed.')
    return _argument_feedback(reason, TOOL_INVOKE_DEFINITION.name)


# Host-known legacy fields: full-body edit callers may still reach the runtime,
# but a new model request must use the advertised patch-only contract.
_LEGACY_AUTHOR_EDIT_FIELDS = frozenset({"expected_revision", "old_text", "new_text"})


def _model_schema_rejection(
    definition: ToolDefinition, arguments: dict,
) -> ToolResult | None:
    """Validate a model request against a stricter advertised contract.

    Args:
        definition: Binding definition, whose optional ``model_input_schema``
            is the model-facing contract. Example: ``workspace.author.edit``
            requires ``kind, item_id, user_quote, edit_ref, patch``.
        arguments: Decoded model arguments, e.g. ``{"kind": "character",
            "item_id": "lin-cheng", "user_quote": "…", "edit_ref": "v1.…",
            "patch": "*** Begin Patch\\n..."}``.

    Returns:
        ``None`` when no stricter contract exists or the value conforms;
        otherwise a failed ``ToolResult`` with ``invalid_arguments`` and a
        field-specific repair message. Missing fields, known legacy fields,
        and other out-of-contract fields are reported separately without
        echoing supplied values.
    """
    schema = definition.model_input_schema
    if schema is None:
        return None
    try:
        # Match the Runtime's safe normalizer before validating, so an
        # otherwise valid value such as kind="Character" reaches assessment
        # instead of failing this precheck. The Runtime still normalizes and
        # audits the original model arguments on the dispatch path.
        normalized = normalize_arguments(dict(arguments), schema).arguments
        validate_json_schema(normalized, schema)
    except InvalidArguments as error:
        return ToolResult(
            status="failed",
            error_code="invalid_arguments",
            error_kind=error.kind,
            message=_model_schema_feedback(definition, arguments, error),
        )


def _model_schema_feedback(
    definition: ToolDefinition, arguments: dict, error: InvalidArguments,
) -> str:
    """Build actionable, value-free feedback for one model-contract violation.

    Args:
        definition: Definition carrying the stricter model schema.
        arguments: Supplied model argument mapping.
        error: First structural rejection from schema validation.

    Returns:
        At most 512 characters naming the advertised fields and distinguishing
        missing required fields from host-known legacy fields. Arbitrary
        unknown keys are not named because their names may contain user text.
    """
    schema = definition.model_input_schema or {}
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    legacy = sorted(set(arguments) & _LEGACY_AUTHOR_EDIT_FIELDS)
    missing = [field for field in required if field not in arguments]
    parts: list[str] = []
    if missing:
        parts.append("missing required field(s) " + ", ".join(missing))
    if legacy:
        parts.append(
            "legacy field(s) " + ", ".join(legacy)
            + " are not accepted in a model request; send edit_ref and patch"
        )
    unknown = [
        key for key in arguments
        if key not in properties and key not in _LEGACY_AUTHOR_EDIT_FIELDS
    ]
    if unknown:
        parts.append("remove fields outside the advertised contract")
    if not parts:
        parts.append(f"{error.path}: {error.message}")
    contract = ", ".join(properties) or "the advertised contract"
    return (
        f"'{definition.name}' accepts only {contract}. " + "; ".join(parts) + "."
    )[:512]


CORE_NATIVE_CAPABILITIES = frozenset({
    "memory.edit.start",
    "workspace.author.read",
    "workspace.author.edit",
    "chapter.draft.start",
    USER_QUESTION_TOOL,
    "session.status",
    "task.create", "task.get", "task.list", "task.update", "task.cancel",
    "task.verify", "task.request_approval", "task.decide",
    "approval.list",
    "agent.spawn", "agent.mailbox.send", "agent.reply", "agent.wait", "agent.stop", "agent.result",
    "run.result",
    "artifact.read", "artifact.list",
    "fs.read", "fs.list", "fs.glob", "fs.grep", "fs.metadata",
})


DEFAULT_BRIEFS = {
    "fs.write": "Create or replace a UTF-8 file inside an authorized workspace write root.",
    "fs.edit": "Apply one exact text replacement to an authorized workspace file.",
    "fs.apply_patch": "Atomically preflight a bounded set of exact file replacements.",
    "shell.execute": "Run an allowlisted argv command in the workspace with bounded time and output.",
    "python.execute": "Run bounded temporary Python calculation code with imports and I/O disabled.",
    "process.wait": "Wait briefly for a background process handle.",
    "process.monitor": "Inspect a background process handle without blocking.",
    "process.stop": "Terminate a background process handle.",
    "web.search": "Search through the configured Web provider within host policy.",
    "web.fetch": "Fetch an allowlisted URL as bounded untrusted evidence.",
    "web.open": "Open/fetch an allowlisted URL as bounded untrusted evidence.",
    "artifact.publish": "Publish a bounded content-addressed artifact and optional Session reference.",
}


def _fingerprint(capability_id: str, arguments: dict) -> str:
    """Hash a capability ID and canonicalized arguments into a stable call identity.

    Arguments are serialized as compact UTF-8 JSON with sorted keys and
    ``ensure_ascii=False``; the capability ID and JSON are separated by a NUL
    byte before SHA-256. Equivalent mappings with different insertion order
    therefore have the same digest, while a different capability ID changes it.

    Args:
        capability_id: Stable capability name, such as ``"fs.read"``.
        arguments: JSON-shaped parsed argument mapping, for example the request to
            read 200 bytes starting at offset 0 from chapter 12.

    Returns:
        Lowercase 64-character SHA-256 hexadecimal string suitable for matching
        retries of the same capability call.

    Example:
        ``_fingerprint("fs.read", {"path": "chapters/ch.00012.md", "offset": 0, "limit": 200})`` returns ``"0749a68f57b33d548525005fca1af51124b5b729f72d60b9a2c866d4e03cdbf7"``; permuting those mapping keys preserves the digest."""
    payload = json.dumps(arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(f"{capability_id}\0{payload}".encode("utf-8")).hexdigest()


def _simple_analyzer(
    effects: frozenset[str],
    domains: frozenset[str] = frozenset(),
    *,
    risk_level: str = "low",
    reversibility: str = "not_applicable",
    execution_mode: str = "inline",
    summary: str,
) -> Callable:
    """Create a fixed assessment callback for the declared policy facts.

        Args:
            effects: Frozen set of effect strings, e.g. ``frozenset({"read"})``. Shape: ``frozenset[str]``; example: ``effects=frozenset({"read"})``.
            domains: Frozen set of resource-domain strings, e.g. ``frozenset({"filesystem"})``. Shape: ``frozenset[str]``; example: ``domains=frozenset({"filesystem"})``.
            risk_level: Risk label string such as ``"low"`` or ``"high"``. Shape: ``str``; example: ``risk_level="low"``.
            reversibility: Reversibility label string. Shape: ``str``; example: ``reversibility="not_applicable"``.
            execution_mode: Execution mode string such as ``"inline"`` or ``"durable"``. Shape: ``str``; example: ``execution_mode="inline"``.
            summary: Short human-readable action summary string. Shape: ``str``; example: ``summary="read chapter text"``.

        Returns:
            Returns a callable with signature ``(arguments, context) -> ActionAssessment``.

            Callable accepting ``(arguments: dict, context: ToolCallContext)`` and returning ``ActionAssessment``.

        Example:
            ``analyzer = _simple_analyzer(frozenset({"read"}), summary="read a file")``
    """
    def assess(arguments: dict, context: ToolCallContext) -> ActionAssessment:
        """Assess one candidate action against this binding policy.

            Args:
                arguments: Object-shaped tool arguments, e.g. ``{"path": "notes/a.txt"}``. Shape: ``dict``; example: ``arguments={"path": "chapters/ch.00012.md"}``.
                context: ``ToolCallContext`` with current capability and call identity. Shape: ``ToolCallContext``; example: ``context=chapter_call_context``.

            Returns:
                Returns ``ActionAssessment`` with the policy effects, resolved filesystem resources, risk, reversibility, summary, fingerprint, and execution mode.

                ``ActionAssessment`` with effects, resource domains, risk, summary, fingerprint, and execution mode.

            Example:
                ``assessment = assess(arguments, context)``
        """
        return ActionAssessment(
            effects=effects,
            resource_domains=domains,
            resolved_resources=(),
            risk_level=risk_level,
            reversibility=reversibility,
            summary=summary,
            assessment_fingerprint=_fingerprint(context.capability_id, arguments),
            execution_mode=execution_mode,
        )
    return assess


def _definition(name: str, description: str, schema: dict) -> ToolDefinition:
    """Construct a provider-facing tool definition.

        Args:
            name: Provider-facing tool name string. Shape: ``str``; example: ``name="fs.read"``.
            description: Human-readable tool description string. Shape: ``str``; example: ``description="Read a bounded UTF-8 chapter slice."``.
            schema: JSON Schema mapping for an object-shaped input. Shape: ``dict``; example: ``schema={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}``.

        Returns:
            Returns ``ToolDefinition`` with ``name="fs.read"`` and the supplied input schema.

            ``ToolDefinition`` with the supplied name, description, and input schema.

        Example:
            ``definition = _definition("fs.read", "Read a file", schema)``
    """
    return ToolDefinition(name=name, description=description, input_schema=schema)


@dataclass(frozen=True)
class BuiltinDefaultMatrixEntry:
    """Describe default visibility, allowance, effects, and risk for one builtin capability.

        Attributes:
            capability_id: Stable capability identifier, such as ``"fs.read"`` or ``"fs.write"``.
            native_visible: Whether the capability is included directly in the provider's initial tool list; deferred tools have this false.
            default_allowance: Default policy category, such as ``"allow"`` for read access or ``"conditional"`` for a filesystem write.
            possible_effects: Declared effect labels, e.g. ``("read",)`` for ``fs.read`` or ``("write",)`` for ``fs.write``.
            default_risk: Default risk classification, e.g. ``"low"`` for reads and ``"high"`` for writes.

        Example:
            ``BuiltinDefaultMatrixEntry("fs.read", True, "allow", ("read",), "low")`` marks a bounded chapter read as native, allowed, read-only, and low risk.

        Args:
            capability_id: Stable builtin capability, here ``"fs.read"``.
            native_visible: ``True`` because the provider can call this tool without first searching deferred capabilities.
            default_allowance: ``"allow"`` for its read-only operation.
            possible_effects: ``("read",)``; this capability cannot declare a write effect.
            default_risk: ``"low"`` for a bounded read operation.
    """
    capability_id: str
    native_visible: bool
    default_allowance: str
    possible_effects: tuple[str, ...]
    default_risk: str


DEFAULT_ALLOWANCE = {
    "shell.execute": "conditional",
    "fs.write": "conditional",
    "fs.edit": "conditional",
    "fs.apply_patch": "conditional",
    "web.search": "conditional",
    "web.fetch": "conditional",
    "web.open": "conditional",
    "agent.spawn": "conditional",
    "agent.mailbox.send": "conditional",
    "agent.stop": "conditional",
    "process.stop": "approval",
}


class BuiltinToolPlatform:
    """Compose builtins without weakening ToolRuntime's per-call authorization.

            The model receives native definitions plus two fixed gateway schemas. Deferred
            logical tools never become provider-native functions: ``tool.search`` appends
            a task-scoped route contract and ``tool.invoke`` re-enters ToolRuntime with the
            current authoritative ToolView and the target binding.

        Args:
            filesystem: ``FilesystemBackend``; Shape: ``FilesystemBackend``; example: ``filesystem=filesystem_backend``.
            process: ``ProcessBackend``; Shape: ``ProcessBackend``; example: ``process=process_backend``.
            python: ``PythonBackend``; Shape: ``PythonBackend``; example: ``python=python_backend``.
            web: ``WebBackend``; Shape: ``WebBackend``; example: ``web=web_backend``.
            artifacts: ``ArtifactBackend``; Shape: ``ArtifactBackend``; example: ``artifacts=artifact_backend``.
            session_control: ``SessionControlBackend``; Shape: ``SessionControlBackend``; example: ``session_control=session_backend``.
            subagent_control: ``SubAgentControlBackend``; Shape: ``SubAgentControlBackend``; example: ``subagent_control=subagent_backend``.
            permission_mode: ``str``; Shape: ``str``; example: ``permission_mode="auto"``.
            enable_background_tools: Whether pilot durable Tools and the unified
                background result route are enabled; shape ``bool``; defaults
                to ``True`` for the current behavior.
            extra_bindings: ``Iterable[ToolBinding]``; Shape: ``Iterable[ToolBinding]``; example: ``extra_bindings=()``.
            extra_default_capabilities: ``Iterable[str]``; Shape: ``Iterable[str]``; example: ``extra_default_capabilities=("novel.notes.read",)``.
            extra_extensible_capabilities: ``Iterable[str]``; Shape: ``Iterable[str]``; example: ``extra_extensible_capabilities=("novel.notes.read",)``.
            hard_denied_capabilities: ``Iterable[str]``; Shape: ``Iterable[str]``; example: ``hard_denied_capabilities=("process.shell",)``.
            briefs: ``dict[str, str] | None``; Shape: ``dict[str, str] | None``; example: ``briefs=None``.
            max_loaded_per_task: ``int``; Shape: ``int``; example: ``max_loaded_per_task=8``.
            tool_projection_threshold_tokens: ``int``; Shape: ``int``; example: ``tool_projection_threshold_tokens=32000``.
            tool_projection_margin_tokens: ``int | None``; Shape: ``int | None``; example: ``tool_projection_margin_tokens=None``.

        Example:
            ``item = BuiltinToolPlatform(filesystem=filesystem_backend, process=process_backend, python=python_backend, web=web_backend, artifacts=artifact_backend, session_control=session_backend, subagent_control=subagent_backend, permission_mode="auto", extra_bindings=(), extra_default_capabilities=("novel.notes.read",), extra_extensible_capabilities=("novel.notes.read",), hard_denied_capabilities=("process.shell",), briefs={"novel.notes.read": "Read saved notes for the current chapter."}, max_loaded_per_task=8, tool_projection_threshold_tokens=32000, tool_projection_margin_tokens=1)``
    """

    def __init__(
        self,
        *,
        filesystem: FilesystemBackend,
        process: ProcessBackend,
        python: PythonBackend,
        web: WebBackend,
        artifacts: ArtifactBackend,
        session_control: SessionControlBackend,
        subagent_control: SubAgentControlBackend,
        permission_mode: str = "auto",
        enable_background_tools: bool = True,
        extra_bindings: Iterable[ToolBinding] = (),
        binding_guard=None,
        extra_default_capabilities: Iterable[str] = (),
        extra_extensible_capabilities: Iterable[str] = (),
        hard_denied_capabilities: Iterable[str] = (),
        briefs: dict[str, str] | None = None,
        max_loaded_per_task: int = 16,
        tool_projection_threshold_tokens: int = 32_000,
        tool_projection_margin_tokens: int | None = None,
    ) -> None:
        """Compose backends, capability bindings, runtime policy, and progressive tool projection.

            Args:
                filesystem: Configured filesystem backend port. Shape: ``FilesystemBackend``; example: ``filesystem=filesystem_backend``.
                process: Configured process backend port. Shape: ``ProcessBackend``; example: ``process=process_backend``.
                python: Configured bounded Python backend port. Shape: ``PythonBackend``; example: ``python=python_backend``.
                web: Configured Web backend port. Shape: ``WebBackend``; example: ``web=web_backend``.
                artifacts: Configured artifact backend port. Shape: ``ArtifactBackend``; example: ``artifacts=artifact_backend``.
                session_control: Session control backend. Shape: ``SessionControlBackend``; example: ``session_control=session_backend``.
                subagent_control: SubAgent control backend. Shape: ``SubAgentControlBackend``; example: ``subagent_control=subagent_backend``.
                permission_mode: Permission profile string; defaults to ``"auto"``. Shape: ``str``; example: ``permission_mode="auto"``.
                enable_background_tools: Enable the pilot background delivery
                    contract; shape ``bool``; defaults to ``True``.
                extra_bindings: Iterable of additional ``ToolBinding`` objects. Shape: ``Iterable[ToolBinding]``; example: ``extra_bindings=()``.
                extra_default_capabilities: Iterable of capability ID strings allowed by default. Shape: ``Iterable[str]``; example: ``extra_default_capabilities=("novel.notes.read",)``.
                extra_extensible_capabilities: Iterable of capability IDs eligible for extension. Shape: ``Iterable[str]``; example: ``extra_extensible_capabilities=("novel.notes.read",)``.
                hard_denied_capabilities: Iterable of capability IDs that remain denied. Shape: ``Iterable[str]``; example: ``hard_denied_capabilities=("process.shell",)``.
                briefs: Optional mapping from capability ID strings to short descriptions. Shape: ``dict[str, str] | None``; example: ``briefs=None``.
                max_loaded_per_task: Maximum deferred tool views loaded for a task. Shape: ``int``; example: ``max_loaded_per_task=8``.
                tool_projection_threshold_tokens: Positive prompt-token threshold for progressive projection. Shape: ``int``; example: ``tool_projection_threshold_tokens=32000``.
                tool_projection_margin_tokens: Optional non-negative token margin for projection refresh. Shape: ``int | None``; example: ``tool_projection_margin_tokens=None``.

            Returns:
                Returns ``None`` after composing the registry, runtime, and progressive projection from the supplied backends.

                ``None``; initializes the capability registry, ToolRuntime, policy profile, and projection.

            Example:
                ``platform = BuiltinToolPlatform(filesystem=fs, process=proc, python=py, web=web, artifacts=artifacts, session_control=session, subagent_control=agents)``
        """
        if tool_projection_threshold_tokens <= 0:
            raise ValueError("tool_projection_threshold_tokens must be positive")
        if not isinstance(enable_background_tools, bool):
            raise TypeError("enable_background_tools must be a bool")
        self.enable_background_tools = enable_background_tools
        self.tool_projection_threshold_tokens = tool_projection_threshold_tokens
        if tool_projection_margin_tokens is not None and tool_projection_margin_tokens < 0:
            raise ValueError("tool_projection_margin_tokens must be non-negative")
        self.tool_projection_margin_tokens = tool_projection_margin_tokens
        self.filesystem = filesystem
        self.process = process
        self.python = python
        self.web = web
        self.artifacts = artifacts
        self.session_control = session_control
        self.subagent_control = subagent_control
        self._gateway_audit_events: list[dict[str, Any]] = []
        self.registry = CapabilityRegistry()
        supplied_bindings = tuple(extra_bindings)
        if not self.enable_background_tools:
            supplied_bindings = tuple(
                binding
                for binding in supplied_bindings
                if binding.capability_id != "run.result"
            )
        bindings = (*self._builtin_bindings(), *supplied_bindings)
        for binding in bindings:
            self.registry.register(binding_guard(binding) if binding_guard else binding)
        builtin_ids = frozenset(binding.capability_id for binding in self._builtin_bindings())
        hard_denied = frozenset(hard_denied_capabilities)
        profile = AgentProfile(
            agent_id="main-agent",
            default_capabilities=(
                builtin_ids | frozenset(extra_default_capabilities)
            ) - hard_denied,
            extensible_capabilities=frozenset(extra_extensible_capabilities),
            hard_denied_capabilities=hard_denied,
            default_permission_profile=permission_mode,
        )
        self.runtime = ToolRuntime(
            self.registry,
            profile,
            permission_engine=PermissionEngine(permission_mode),
        )
        merged_briefs = dict(DEFAULT_BRIEFS)
        for capability, backend in (("shell.execute", self.process), ("python.execute", self.python)):
            merged_briefs[capability] = isolation_description(capability, merged_briefs[capability], backend.sandbox_status)
        merged_briefs.update(briefs or {})
        native_capabilities = CORE_NATIVE_CAPABILITIES
        if not self.enable_background_tools:
            native_capabilities -= frozenset({"run.result"})
        self.projection = ProgressiveToolProjection(
            native_capabilities=native_capabilities,
            briefs=merged_briefs,
            max_loaded_per_task=max_loaded_per_task,
        )
        self.refresh()

    @property
    def current_view(self):
        """Return the current progressive tool view.

            Args:

            Returns:
                Returns the current ``ToolView``; its ID identifies the schemas and bindings that the current model response must match.

                Current ``ToolView`` value, or the projection value defined by its current state.

            Example:
                ``view = platform.current_view``
        """
        return self.projection.view

    @property
    def model_view_id(self) -> str:
        """Return the short version advertised to the model for this view.

        Returns:
            The current ``"v1"``, ``"v2"``, … version owned by the projection.
            The full digest remains ``current_view.id`` for runtime,
            authorization, approval, receipt, and journal identity.

        Example:
            ``gateway_arguments["extension_view_id"] = platform.model_view_id``
            yields the same short value shown in the model advertisement.
        """
        return self.projection.model_view_id

    def refresh(self) -> bool:
        """Rebuild the progressive view from the current runtime binding set.

            Args:

            Returns:
                Returns ``True`` when rebuilding changed the projected ToolView, otherwise ``False``.

                Boolean indicating whether the projection changed.

            Example:
                ``changed = platform.refresh()``
        """
        return self.projection.refresh(self.runtime.build_view())

    def openai_tools(self) -> list[dict]:
        """Serialize native and gateway definitions for a model request.

            Args:

            Returns:
                Returns OpenAI function-schema dictionaries for visible native tools plus the fixed search and invoke gateways.

                List of OpenAI tool schema dictionaries, each with function name, description, and parameters.

            Example:
                ``tools = platform.openai_tools()``
        """
        definitions = (
            *self.projection.native_definitions(),
            TOOL_SEARCH_DEFINITION,
            TOOL_INVOKE_DEFINITION,
        )
        return [definition.to_openai_schema() for definition in definitions]

    def default_matrix(self) -> tuple[BuiltinDefaultMatrixEntry, ...]:
        """Describe native visibility and default policy for every bound capability.

            Args:

            Returns:
                Returns one ``BuiltinDefaultMatrixEntry`` per registered capability, sorted by capability ID.

                Tuple of ``BuiltinDefaultMatrixEntry`` records sorted by capability ID.

            Example:
                ``matrix = platform.default_matrix()``
        """
        entries = []
        for binding in self._bindings_by_capability().values():
            entries.append(BuiltinDefaultMatrixEntry(
                capability_id=binding.capability_id,
                native_visible=binding.capability_id in CORE_NATIVE_CAPABILITIES,
                default_allowance=DEFAULT_ALLOWANCE.get(binding.capability_id, "allow"),
                possible_effects=tuple(sorted(binding.policy.possible_effects)),
                default_risk=binding.policy.default_risk,
            ))
        return tuple(sorted(entries, key=lambda item: item.capability_id))

    @property
    def gateway_audit_events(self) -> tuple[dict[str, Any], ...]:
        """Return a snapshot of the bounded gateway audit history.

                Each returned dictionary is a shallow copy, so callers cannot replace stored
                top-level fields through the snapshot. The platform prunes oldest records when
                the configured audit limit is exceeded.

                Args:
            None.

        Returns:
                    Tuple of copied audit mappings in append order. A search record carries
                    ``kind``, ``status``, ``reason``, run/tool/session/agent/view IDs,
                    ``capability_id``, a SHA-256 ``query_digest`` (or ``None``), and the query
                    character count (or ``None``); invocation records include the same
                    correlation envelope.

                Example:
                    After a successful ``tool.search`` for ``"chapter text"``,
                    ``platform.gateway_audit_events[-1]["status"]`` is ``"success"`` and its
                    ``query_digest`` contains the query hash rather than the query text."""
        return tuple(dict(event) for event in self._gateway_audit_events)

    def _audit_gateway(
        self,
        *,
        kind: str,
        context: ToolCallContext,
        status: str,
        capability_id: str | None = None,
        query: str | None = None,
        reason: str = "",
    ) -> None:
        """Append one gateway audit record and trim the oldest records to the runtime limit.

        The raw search query is never retained: the record stores only its SHA-256
        digest and character count. Call identity and current ToolView ID are copied
        from the supplied context and platform state.

        Args:
            kind: Gateway route, such as ``"search"`` or ``"invoke"``.
            context: Tool call correlation context supplying run, call, session, and
                agent IDs.
            status: Outcome label returned by the gateway path, such as ``"success"``
                or ``"failed"``.
            capability_id: Resolved capability ID for invocation, or ``None`` for a
                search that has not selected a capability.
            query: Search text when auditing search, otherwise ``None``.
            reason: Short outcome explanation; defaults to empty text.

        Returns:
            ``None``; appends a mapping with correlation/view fields and optional query
            digest metadata, then drops oldest entries beyond ``runtime.max_audit_events``.

        Example:
            After searching ``"chapter 50 outline"``,
            ``platform._audit_gateway(kind="search", context=context, status="success", query="chapter 50 outline")`` records the digest and length while ``platform.gateway_audit_events`` does not contain the raw query."""
        self._gateway_audit_events.append({
            "kind": kind,
            "status": status,
            "reason": reason,
            "run_id": context.run_id,
            "tool_call_id": context.tool_call_id,
            "session_id": context.session_id,
            "agent_id": context.agent_id,
            "tool_view_id": self.current_view.id,
            "capability_id": capability_id,
            "query_digest": (
                hashlib.sha256(query.encode("utf-8")).hexdigest() if query is not None else None
            ),
        })
        if len(self._gateway_audit_events) > self.runtime.max_audit_events:
            del self._gateway_audit_events[:-self.runtime.max_audit_events]

    async def dispatch_model_call(
        self,
        name: str,
        arguments: str | dict,
        context: ToolCallContext,
        *,
        task_id: str | None = None,
    ) -> PreparedToolCall | ToolResult:
        """Dispatch one native or fixed-gateway model call.

            Args:
                name: Model-visible tool name. Shape: ``str``; example: ``name="fs.read"``.
                arguments: JSON object or already decoded argument mapping. Shape: ``str | dict``; example: ``arguments={"path": "chapters/ch.00012.md", "offset": 0, "limit": 200}``.
                context: Authorization context captured for the current ToolView. Shape: ``ToolCallContext``; example: ``context=chapter_call_context``.
                task_id: Optional task scope for deferred capability routing. Shape: ``str | None``; example: ``task_id=None``.

            Returns:
                Returns ``PreparedToolCall`` when the tool is effectful and accepted for durable execution, or ``ToolResult`` for an immediate result or rejection.

                A prepared durable call or the immediate tool result.

            Example:
                ``result = await platform.dispatch_model_call(name="fs.read", arguments={"path": "chapters/ch.00012.md", "offset": 0, "limit": 200}, context=chapter_call_context, task_id="task-outline-50")``
        """

        if context.tool_view_id != self.current_view.id:
            self._audit_gateway(
                kind=name, context=context, status="failed", reason="tool_view_mismatch"
            )
            return ToolResult(
                status="failed",
                error_code="tool_view_mismatch",
                message="tool call does not belong to the current ToolView",
            )
        parsed = self._parse_model_arguments(arguments, name=name)
        if isinstance(parsed, ToolResult):
            return parsed

        if name == TOOL_SEARCH_DEFINITION.name:
            return await self._dispatch_search_gateway(
                parsed, context, task_id=task_id
            )

        if name == TOOL_INVOKE_DEFINITION.name:
            return await self._dispatch_invoke_gateway(
                parsed, context, task_id=task_id
            )

        return await self._dispatch_native_call(parsed, name, context)

    @staticmethod
    def _parse_model_arguments(arguments: str | dict, *, name: str = "") -> dict[str, Any] | ToolResult:
        """Parse a model Tool payload into an object.

            Args:
                arguments: JSON text or an already-decoded argument mapping. Shape: ``str | dict``; example: ``arguments='{"path": "chapters/ch.00012.md", "offset": 0, "limit": 200}'``.
                name: Tool name selecting a format hint, without changing parsing.

            Returns:
                Returns the decoded ``dict[str, Any]``; malformed JSON or a non-object value returns a failed ``ToolResult`` with ``error_code="bad_arguments_json"``. For ``tool.invoke`` and the native author read/edit tools, a repeated JSON object key is also rejected.

                The decoded mapping, or a failed Tool result for malformed input.

            Example:
                ``parsed = BuiltinToolPlatform._parse_model_arguments('{"path": "chapters/ch.00012.md", "offset": 0, "limit": 200}')``
        """
        try:
            if isinstance(arguments, str):
                parsed = (
                    json.loads(
                        arguments,
                        object_pairs_hook=reject_duplicate_json_keys,
                    )
                    if name in _STRICT_DUPLICATE_KEY_TOOLS
                    else json.loads(arguments)
                )
            else:
                parsed = arguments
            if not isinstance(parsed, dict):
                raise ValueError("arguments must be an object")
        except DuplicateJsonKeyError:
            return ToolResult(
                status="failed",
                error_code="bad_arguments_json",
                message=_argument_feedback(
                    "A JSON object repeats a field name; each field may appear "
                    "only once.",
                    name,
                ),
                error_kind=tool_failure_disposition("bad_arguments_json").kind,
            )
        except (json.JSONDecodeError, ValueError) as exc:
            reason = (f"JSON parsing failed at line {exc.lineno}, column {exc.colno}."
                      if isinstance(exc, json.JSONDecodeError)
                      else "Arguments must be a JSON object.")
            return ToolResult(status="failed", error_code="bad_arguments_json", message=_argument_feedback(reason, name),
                              error_kind=tool_failure_disposition("bad_arguments_json").kind)
        return parsed

    async def _dispatch_search_gateway(
        self,
        parsed: dict[str, Any],
        context: ToolCallContext,
        *,
        task_id: str | None,
    ) -> ToolResult:
        """Execute the metadata-only progressive Tool search gateway.

            Args:
                parsed: Validated candidate gateway arguments. Shape: ``dict[str, Any]``; example: ``parsed={"query": "brass key", "limit": 3}``.
                context: Current Tool call authorization context. Shape: ``ToolCallContext``; example: ``context=chapter_call_context``.
                task_id: Optional Task scope for loaded capabilities. Shape: ``str | None``; example: ``task_id=None``.

            Returns:
                Returns ``ToolResult``: success includes the matching capability metadata; validation/search failures carry the corresponding error code.

                A compact success or structured failure result.

            Example:
                ``result = await platform._dispatch_search_gateway({"query": "brass key", "limit": 3}, chapter_call_context, task_id="task-outline-50")``
        """
        try:
            validate_json_schema(parsed, TOOL_SEARCH_DEFINITION.input_schema)
            data = self.projection.search(
                parsed["query"], task_id=task_id, limit=parsed.get("limit", 1)
            )
            if data["status"] == "failed":
                self._audit_gateway(kind="tool.search", context=context, status="failed",
                                    query=parsed["query"], reason=data["error_code"])
                return ToolResult(status="failed", error_code=data["error_code"],
                                  message="Search selects more capabilities than the task detail limit.")
            self._audit_gateway(
                kind="tool.search",
                context=context,
                status="success",
                query=parsed["query"],
            )
            compact_data = {
                "status": data["status"],
                "view_id": data["view_id"],
                "generation": data["generation"],
                "matches": [
                    {
                        "capability_id": item["capability_id"],
                        "definition_digest": item["definition_digest"],
                        "already_loaded": item["already_loaded"],
                    }
                    for item in data["matches"]
                ],
                "appended_record_ids": data.get("appended_record_ids", []),
                "evicted_capability_ids": data.get("evicted_capability_ids", []),
            }
            return ToolResult(status="success", data=compact_data, effects_applied=("metadata",))
        except Exception as exc:
            self._audit_gateway(
                kind="tool.search",
                context=context,
                status="failed",
                query=str(parsed.get("query", "")),
                reason=getattr(exc, "code", type(exc).__name__),
            )
            return ToolResult(
                status="failed",
                error_code=getattr(exc, "code", "tool_search_failed"),
                message=getattr(exc, "message", str(exc)),
            )

    async def _dispatch_invoke_gateway(
        self,
        parsed: dict[str, Any],
        context: ToolCallContext,
        *,
        task_id: str | None,
    ) -> PreparedToolCall | ToolResult:
        """Authorize and dispatch a previously loaded deferred capability.

            Args:
                parsed: Candidate invocation gateway arguments. Shape: ``dict[str, Any]``; example: ``parsed={"extension_view_id": extension_view_id, "capability_id": "fs.read"}``.
                context: Current Tool call authorization context. Shape: ``ToolCallContext``; example: ``context=chapter_call_context``.
                task_id: Optional Task scope used to authorize the loaded route. Shape: ``str | None``; example: ``task_id=None``.

            Returns:
                Returns ``PreparedToolCall`` for an authorized loaded effectful route, or ``ToolResult`` when the route is stale, unavailable, denied, or immediately completes.

                A prepared effectful call or a completed structured Tool result.

            Example:
                ``result = await platform._dispatch_invoke_gateway({"extension_view_id": extension_view_id, "capability_id": "fs.read"}, chapter_call_context, task_id="task-outline-50")``
        """
        try:
            parsed = normalize_invoke_envelope(parsed)
        except InvokeEnvelopeError as exc:
            self._audit_gateway(
                kind="tool.invoke",
                context=context,
                status="failed",
                capability_id=str(parsed.get("capability_id", "")),
                reason="bad_gateway_arguments",
            )
            return ToolResult(
                status="failed",
                error_code="bad_gateway_arguments",
                error_kind=tool_failure_disposition("bad_gateway_arguments").kind,
                message=_argument_feedback(
                    exc.message, TOOL_INVOKE_DEFINITION.name
                ),
            )
        schema_message = None
        try:
            try:
                validate_json_schema(parsed, TOOL_INVOKE_DEFINITION.input_schema)
            except InvalidArguments as exc:
                schema_message = _invoke_schema_feedback(exc)
                raise
            delivery = parsed.get("delivery", "wait")
            if delivery == "background" and not self.enable_background_tools:
                capability_id = str(parsed.get("capability_id", ""))
                self._audit_gateway(
                    kind="tool.invoke",
                    context=context,
                    status="failed",
                    capability_id=capability_id,
                    reason="background_delivery_disabled",
                )
                return ToolResult(
                    status="failed",
                    error_code="background_delivery_disabled",
                    error_kind="change_strategy",
                    message="background Tool delivery is disabled for this platform",
                )
            binding = self.projection.authorize_route(
                view_id=parsed["extension_view_id"],
                capability_id=parsed["capability_id"],
                task_id=task_id,
            )
        except Exception as exc:
            code = str(exc) if str(exc) in {
                "stale_tool_view", "capability_not_loaded", "loaded_definition_stale",
                "capability_scope_released",
            } else "bad_gateway_arguments"
            self._audit_gateway(
                kind="tool.invoke",
                context=context,
                status="failed",
                capability_id=str(parsed.get("capability_id", "")),
                reason=code,
            )
            if code == "capability_not_loaded":
                message = "Capability not loaded. Use tool.search to discover the contract before tool.invoke."
            elif code == "stale_tool_view":
                message = _argument_feedback(
                    f"The view version is stale; the current version is "
                    f"{self.model_view_id}. Run tool.search again to load the "
                    "current contract.",
                    TOOL_INVOKE_DEFINITION.name,
                )
            else:
                message = schema_message or "deferred capability route was rejected"
            return ToolResult(status="failed", error_code=code, message=message,
                              error_kind=tool_failure_disposition(code).kind)
        model_rejection = _model_schema_rejection(binding.definition, parsed["arguments"])
        if model_rejection is not None:
            self._audit_gateway(
                kind="tool.invoke",
                context=context,
                status="failed",
                capability_id=binding.capability_id,
                reason=model_rejection.error_code or "invalid_arguments",
            )
            return model_rejection
        target_context = replace(
            context,
            capability_id=binding.capability_id,
            tool_view_id=self.current_view.id,
        )
        result = await self.runtime.dispatch_for_runner(
            self.current_view,
            binding.definition.name,
            parsed["arguments"],
            target_context,
            delivery=delivery,
        )
        self._audit_gateway(
            kind="tool.invoke",
            context=context,
            status=(
                "scheduled" if isinstance(result, PreparedToolCall) else result.status
            ),
            capability_id=binding.capability_id,
            reason=(
                "" if isinstance(result, PreparedToolCall)
                else result.error_code or ""
            ),
        )
        return result

    async def _dispatch_native_call(
        self,
        parsed: dict[str, Any],
        name: str,
        context: ToolCallContext,
    ) -> PreparedToolCall | ToolResult:
        """Dispatch a directly addressable core native Tool.

            Args:
                parsed: Parsed native Tool arguments. Shape: ``dict[str, Any]``; example: ``parsed={"path": "chapters/ch.00012.md", "offset": 0, "limit": 200}``.
                name: Registered native Tool name. Shape: ``str``; example: ``name="fs.read"``.
                context: Current Tool call authorization context. Shape: ``ToolCallContext``; example: ``context=chapter_call_context``.

            Returns:
                Returns a prepared call for an effectful binding, or ``ToolResult`` for an immediate completion or dispatch rejection.

                A prepared effectful call or a completed structured Tool result.

            Example:
                ``result = await platform._dispatch_native_call(parsed={"path": "chapters/ch.00012.md", "offset": 0, "limit": 200}, name="fs.read", context=chapter_call_context)``
        """

        binding = self.current_view.binding(name)
        if binding is None:
            return ToolResult(status="failed", error_code="unknown_tool", message="Unknown tool. Use tool.search to discover an available capability.")
        if binding.capability_id not in CORE_NATIVE_CAPABILITIES:
            return ToolResult(
                status="failed",
                error_code="direct_deferred_call",
                message="deferred capabilities must be called through tool.invoke",
            )
        model_rejection = _model_schema_rejection(binding.definition, parsed)
        if model_rejection is not None:
            return model_rejection
        trusted_context = replace(context, capability_id=binding.capability_id)
        return await self.runtime.dispatch_for_runner(
            self.current_view, name, parsed, trusted_context
        )

    def _bindings_by_capability(self) -> dict[str, ToolBinding]:
        """Build a capability-ID index from the authoritative current ToolView.

                Args:
            view: Authoritative current ``ToolView`` whose bindings are indexed by stable capability ID.

        Returns:
                    New dictionary mapping each currently exposed binding's stable
                    ``capability_id`` to its ``ToolBinding``. The dictionary includes only
                    bindings in the current view; deferred tools not loaded into that view are
                    absent.

                Example:
                    When the current projection exposes native ``fs.read`` and loaded
                    ``workspace.search``, the returned mapping has those IDs as keys and their
                    corresponding bindings as values; an unloaded ``fs.write`` key is absent."""
        return {binding.capability_id: binding for binding in self.current_view.bindings_by_name.values()}

    def _builtin_bindings(self) -> tuple[ToolBinding, ...]:
        """Construct the built-in capability bindings for all configured backends.

            Args:

            Returns:
                Returns the configured filesystem, process, Web, artifact, session-control, and SubAgent bindings as a tuple.

                Tuple of ``ToolBinding`` objects supplied by core backends.

            Example:
                ``bindings = platform._builtin_bindings()``
        """
        bindings = (
            *self._filesystem_bindings(),
            *self._process_bindings(),
            *self._web_bindings(),
            *self._artifact_bindings(),
            *self._control_bindings(),
        )
        if not self.enable_background_tools:
            return tuple(
                binding for binding in bindings
                if binding.capability_id != "run.result"
            )
        return bindings

    def _request_candidate_review(self, task_id: str) -> HumanReviewRequest | dict:
        """Request review and suspend the calling tool until the user's response.

        Args:
            task_id: Verifying Task with the exact current candidate.

        Returns:
            Human wait intent, or the existing decided approval mapping.

        Raises:
            ExecutionPolicyError: Candidate or acceptance requirements are invalid.
            RuntimeError: Session control is unavailable.

        Transactions:
            The backend owns approval/event CAS; the runner's existing publisher
            owns suspension, checkpoint and journal publication. Replays reuse
            the approval identity instead of appending another request.
        """
        if self.session_control is None:
            raise RuntimeError('candidate review requires session control')
        approval = self.session_control.task_request_approval(task_id)
        if approval['status'] != 'pending':
            return approval
        return HumanReviewRequest(approval['approval_id'], approval['candidate_digest'], task_id)

    def _bind(self, capability_id, definition, handler, policy) -> ToolBinding:
        """Create a tool binding with the supplied policy and handler.

            Args:
                capability_id: Stable capability ID string, e.g. ``"fs.read"``. Shape: ``str``; e.g. ``"fs.read"``.
                definition: Provider-facing ``ToolDefinition``. Shape: ``ToolDefinition`` created for the same capability ID.
                handler: Callable implementing the capability. Shape: async or sync handler matching the capability input schema, such as ``filesystem.read``.
                policy: ``ToolPolicy`` defining its effect and authorization contract. Shape: ``ToolPolicy`` describing effects, resource domains, risk, and authorization.

            Returns:
                Returns ``ToolBinding`` with provider ``"novelagi.builtin"`` and the supplied capability, schema, handler, and policy.

                ``ToolBinding`` configured with handler, input definition, and policy.

            Example:
                ``binding = platform._bind("fs.read", read_definition, filesystem.read, read_policy)``
        """
        verifier = None
        kind = ToolEffectKind.UNCONFIRMABLE
        if capability_id in {"fs.write", "fs.edit", "fs.apply_patch"}:
            kind = ToolEffectKind.QUERYABLE
            verifier = BackendEffectVerifier(capability_id, self.filesystem.prepare_effect, self.filesystem.verify_effect)
        elif capability_id == "artifact.publish":
            kind = ToolEffectKind.QUERYABLE
            verifier = BackendEffectVerifier(capability_id, self.artifacts.prepare_effect, self.artifacts.verify_effect)
        elif capability_id in {
            'task.create', 'task.update', 'task.cancel', 'task.request_approval',
            'task.decide', 'agent.spawn',
        }:
            backend = self.session_control if capability_id != "agent.spawn" else self.subagent_control
            if backend is not None and hasattr(backend, "store"):
                kind = ToolEffectKind.QUERYABLE
                verifier = SessionOperationVerifier(capability_id, backend.store, backend.context.session_id,
                    decision_planner=self.session_control.plan_task_decision if capability_id == "task.decide" and self.session_control is not None else None,
                    human_review=capability_id == "task.request_approval")
        elif (capability_id.startswith(("web.", "fs.")) or capability_id in {
                "task.get", "task.list", "task.verify", "session.status", "approval.list", "agent.result", "agent.wait",
                "process.monitor", "process.wait", "python.execute", "artifact.read", "artifact.list"}):
            kind = ToolEffectKind.NONE
        return ToolBinding(
            capability_id=capability_id,
            definition=definition,
            handler=handler,
            policy=policy,
            provider="novelagi.builtin",
            effect_kind=kind,
            effect_verifier=verifier,
            recovery_resource=self.process if capability_id in {"shell.execute", "process.monitor", "process.wait", "process.stop"} else None,
            handler_arguments=((lambda args, ctx: {**args, "_call_id": ctx.tool_call_id}) if capability_id == "agent.spawn"
                               else task_call_arguments if capability_id == 'task.create'
                               else mutation_receipt_arguments
                               if capability_id in {'task.update', 'task.cancel'} else None),
        )

    def _filesystem_policy(self, *, write: bool = False, multi: bool = False) -> ToolPolicy:
        """Build the default filesystem policy, optionally for writes or multi-file patches.

            Args:
                write: Whether filesystem writes are included. Shape: ``bool``; example: ``write=True``.
                multi: Whether multi-file write policy is included. Shape: ``bool``; example: ``multi=True``.

            Returns:
                Returns ``ToolPolicy`` whose analyzer resolves each requested filesystem path and classifies read versus write effects.

                ``ToolPolicy`` with a path-aware analyzer for read or write operations.

            Example:
                ``policy = platform._filesystem_policy(write=True)``
        """
        effects = frozenset({"write"} if write else {"read"})
        def assess(arguments: dict, context: ToolCallContext) -> ActionAssessment:
            """Assess one candidate action against this binding policy.

                Args:
                    arguments: Object-shaped tool arguments, e.g. ``{"path": "notes/a.txt"}``. Shape: ``dict``; example: ``arguments={"path": "chapters/ch.00012.md"}``.
                    context: ``ToolCallContext`` with current capability and call identity. Shape: ``ToolCallContext``; example: ``context=chapter_call_context``.

                Returns:
                    Returns ``ActionAssessment`` with the policy effects, resolved filesystem resources, risk, reversibility, summary, fingerprint, and execution mode.

                    ``ActionAssessment`` with effects, resource domains, risk, summary, fingerprint, and execution mode.

                Example:
                    ``assessment = assess(arguments, context)``
            """
            values = arguments.get("patches", ()) if multi else (arguments,)
            resources = []
            flags = set()
            for value in values:
                path = str(value.get("path", "."))
                resources.append(self.filesystem.resource(path, write=write))
                lowered = {part.casefold() for part in Path(path).parts}
                if lowered & {".git", ".env", ".novelagi"}:
                    flags.add("protected_path")
            return ActionAssessment(
                effects=effects,
                resource_domains=frozenset({"local_filesystem"}),
                resolved_resources=tuple(resources),
                reversibility="reversible" if write else "not_applicable",
                risk_flags=frozenset(flags),
                risk_level="medium" if write else "low",
                requested_permissions=tuple(
                    f"filesystem.{'write' if write else 'read'}:{resource}" for resource in resources
                ),
                summary=f"{'write' if write else 'read'} {len(resources)} scoped filesystem target(s)",
                assessment_fingerprint=_fingerprint(context.capability_id, arguments),
            )
        return ToolPolicy(
            possible_effects=effects,
            resource_domains=frozenset({"local_filesystem"}),
            default_risk="medium" if write else "low",
            reversibility="reversible" if write else "not_applicable",
            analyzer=assess,
            sandbox_profile="workspace-filesystem",
            idempotency="conditional" if write else "idempotent",
        )

    def _filesystem_bindings(self) -> tuple[ToolBinding, ...]:
        """Create the scoped filesystem tool bindings.

            Args:

            Returns:
                Returns bindings for the bounded filesystem read/list/write/patch operations, each paired with its path-aware policy.

                Tuple of ``ToolBinding`` objects for filesystem capabilities.

            Example:
                ``bindings = platform._filesystem_bindings()``
        """
        path = {"path": STRING}
        return (
            self._bind("fs.read", _definition("fs.read", "Read a bounded UTF-8 slice from a scoped file.", _object({**path, "offset": INTEGER, "limit": INTEGER}, ("path",))), self.filesystem.read, replace(self._filesystem_policy(), validator=_validate_read_range)),
            self._bind("fs.list", _definition("fs.list", "List bounded entries under a scoped directory.", _object({**path, "recursive": BOOLEAN, "limit": INTEGER})), self.filesystem.list, self._filesystem_policy()),
            self._bind("fs.glob", _definition("fs.glob", "Match a relative glob below a scoped directory.", _object({"pattern": STRING, **path, "limit": INTEGER}, ("pattern",))), self.filesystem.glob, self._filesystem_policy()),
            self._bind("fs.grep", _definition("fs.grep", "Search bounded text files below a scoped path.", _object({"pattern": STRING, **path, "glob": STRING, "regex": BOOLEAN, "case_sensitive": BOOLEAN, "limit": INTEGER}, ("pattern",))), self.filesystem.grep, self._filesystem_policy()),
            self._bind("fs.metadata", _definition("fs.metadata", "Read metadata for a scoped filesystem target.", _object(path, ("path",))), self.filesystem.metadata, self._filesystem_policy()),
            self._bind("fs.write", _definition("fs.write", "Create or replace a scoped UTF-8 file.", _object({**path, "content": STRING, "overwrite": BOOLEAN}, ("path", "content"))), self.filesystem.write, self._filesystem_policy(write=True)),
            self._bind("fs.edit", _definition("fs.edit", "Replace an exact occurrence in a scoped UTF-8 file.", _object({**path, "old_text": STRING, "new_text": STRING, "count": INTEGER}, ("path", "old_text", "new_text"))), self.filesystem.edit, self._filesystem_policy(write=True)),
            self._bind("fs.apply_patch", _definition("fs.apply_patch", "Preflight and apply exact replacements to multiple scoped files.", _object({"patches": {"type": "array", "items": _object({**path, "old_text": STRING, "new_text": STRING, "count": INTEGER}, ("path", "old_text", "new_text"))}}, ("patches",))), self.filesystem.apply_patch, self._filesystem_policy(write=True, multi=True)),
        )

    def _process_bindings(self) -> tuple[ToolBinding, ...]:
        """Create shell, Python, and process-handle tool bindings.

            Args:

            Returns:
                Returns bindings for shell, Python, and process-handle operations with command-aware assessment policies.

                Tuple of ``ToolBinding`` objects for process capabilities.

            Example:
                ``bindings = platform._process_bindings()``
        """
        def shell_assess(arguments: dict, context: ToolCallContext) -> ActionAssessment:
            """Classify a shell command and resolve its execution mode and risk.

                Args:
                    arguments: Object-shaped tool call arguments, e.g. ``{"path": "notes/a.txt"}``. Shape: ``dict``; example: ``arguments={"command": ["git", "status", "--short"]}``.
                    context: ``ToolCallContext`` carrying call and authorization metadata. Shape: ``ToolCallContext``; example: ``context=chapter_call_context``.

                Returns:
                    Returns ``ActionAssessment`` with command-derived effects, resource domains, risk, execution mode, and a fingerprint of the candidate command.

                    ``ActionAssessment``; read-only allowlisted commands are low-risk, other executions carry write/untrusted-code flags.

                Raises:
                    ExecutionPolicyError: Backend preflight rejects argv, cwd,
                        environment, network or timeout before permission evaluation.
                        No process is started by this assessment.

                Example:
                    ``assessment = shell_assess(arguments, context)``
            """
            if self.process.sandbox:
                invocation = self.process.sandbox_invocation(
                    arguments.get("command") or [], cwd=arguments.get("cwd", "."),
                    timeout_ms=arguments.get("timeout_ms"), env=arguments.get("env"),
                    network=arguments.get("network", False), write_dir=arguments.get("write_dir"))
                return assess_invocation(invocation, arguments, context)
            self.process.check_request(
                arguments.get("command") or [], cwd=arguments.get("cwd", "."),
                timeout_ms=arguments.get("timeout_ms"), env=arguments.get("env"),
                network=arguments.get("network", False),
            )
            command = arguments.get("command") or []
            executable = Path(command[0]).name.casefold() if command else "unknown"
            read_only = executable in {"rg", "git"} and (
                executable == "rg" or len(command) > 1 and command[1].casefold() in {"status", "diff", "log", "show"}
            )
            flags = frozenset() if read_only else frozenset({"untrusted_code", "unresolved_target"})
            effects = frozenset({"execute", "read"} if read_only else {"execute", "read", "write"})
            return ActionAssessment(
                effects=effects,
                resource_domains=frozenset({"process", "local_filesystem"}),
                resolved_resources=(f"process:{executable}", f"filesystem:{arguments.get('cwd', '.')}"),
                reversibility="not_applicable" if read_only else "unknown",
                risk_flags=flags,
                risk_level="low" if read_only else "high",
                requested_permissions=(f"process.execute:{executable}",),
                summary=f"execute allowlisted argv program {executable}",
                assessment_fingerprint=_fingerprint(context.capability_id, arguments),
                # A background launch returns a handle quickly; a foreground
                # process owns a Worker lease and durable retry boundary.
                execution_mode=(
                    "inline" if arguments.get("background") is True else "durable"
                ),
            )
        shell_policy = ToolPolicy(
            possible_effects=frozenset({"execute", "read", "write", "network"}),
            resource_domains=frozenset({"process", "local_filesystem", "network"}),
            default_risk="high",
            reversibility="unknown",
            analyzer=shell_assess,
            sandbox_profile="workspace-process-not-strong-sandbox",
            timeout_ms=self.process.max_timeout_ms,
            possible_execution_modes=frozenset({"inline", "durable"}),
            default_execution_mode="durable",
        )
        python_policy = ToolPolicy(
            possible_effects=frozenset({"execute"}),
            resource_domains=frozenset({"process"}),
            default_risk="low",
            reversibility="not_applicable",
            analyzer=_simple_analyzer(
                frozenset({"execute"}), frozenset({"process"}),
                summary="bounded temporary Python calculation",
                execution_mode="durable",
            ),
            sandbox_profile="temporary-python-not-strong-sandbox",
            timeout_ms=self.python.max_timeout_ms,
            possible_execution_modes=frozenset({"durable"}),
            default_execution_mode="durable",
            supports_background=self.enable_background_tools,
        )
        if self.process.sandbox:
            shell_policy = replace(shell_policy, possible_effects=frozenset({"read", "write"}), sandbox_profile=f"{self.process.sandbox_status.backend}/shell")
        if self.python.sandbox:
            def python_assess(arguments: dict, context: ToolCallContext) -> ActionAssessment:
                invocation = self.python.sandbox_invocation(arguments.get("code", ""), timeout_ms=arguments.get("timeout_ms"))
                return assess_invocation(invocation, arguments, context)
            python_policy = replace(python_policy,
                possible_effects=frozenset({"read"}),
                resource_domains=frozenset({"process", "local_filesystem"}),
                default_risk="medium", analyzer=python_assess,
                sandbox_profile=f"{self.python.sandbox_status.backend}/python")
        process_read = ToolPolicy(
            progress_role="poll",
            possible_effects=frozenset({"metadata", "read"}),
            resource_domains=frozenset({"process"}),
            default_risk="low",
            reversibility="not_applicable",
            analyzer=_simple_analyzer(frozenset({"metadata", "read"}), frozenset({"process"}), summary="inspect process handle"),
        )
        process_stop = ToolPolicy(
            possible_effects=frozenset({"execute"}),
            resource_domains=frozenset({"process"}),
            default_risk="medium",
            reversibility="irreversible",
            analyzer=_simple_analyzer(frozenset({"execute"}), frozenset({"process"}), risk_level="medium", reversibility="irreversible", summary="stop process handle"),
        )
        def process_wait_assess(
            arguments: dict, context: ToolCallContext
        ) -> ActionAssessment:
            """Select inline or durable wait mode based on the requested timeout.

                Args:
                    arguments: Object-shaped tool call arguments, e.g. ``{"path": "notes/a.txt"}``. Shape: ``dict``; example: ``arguments={"handle": "process-17", "timeout_ms": 2500}``.
                    context: ``ToolCallContext`` carrying call and authorization metadata. Shape: ``ToolCallContext``; example: ``context=chapter_call_context``.

                Returns:
                    Returns ``ActionAssessment`` with inline execution for waits up to 1,000 ms and durable execution for longer waits.

                    ``ActionAssessment`` selecting durable mode above 1000 ms and inline mode otherwise.

                Example:
                    ``assessment = process_wait_assess(arguments, context)``
            """
            return ActionAssessment(
                effects=frozenset({"metadata", "read"}),
                resource_domains=frozenset({"process"}),
                risk_level="low",
                reversibility="not_applicable",
                summary="wait for a background process handle",
                assessment_fingerprint=_fingerprint(
                    context.capability_id, arguments
                ),
                execution_mode=(
                    "durable"
                    if int(arguments.get("timeout_ms") or 0) > 1_000
                    else "inline"
                ),
            )
        process_wait = ToolPolicy(
            progress_role="poll",
            possible_effects=frozenset({"metadata", "read"}),
            resource_domains=frozenset({"process"}),
            default_risk="low",
            reversibility="not_applicable",
            analyzer=process_wait_assess,
            possible_execution_modes=frozenset({"inline", "durable"}),
        )
        handle_schema = _object({"handle": STRING}, ("handle",))
        shell_fields = {"command": STRING_ARRAY, "cwd": STRING, "timeout_ms": INTEGER, "env": {"type": "object"}, "network": BOOLEAN, "background": BOOLEAN}
        if self.process.sandbox:
            shell_fields["write_dir"] = STRING
        return (
            self._bind("shell.execute", _definition("shell.execute", isolation_description("shell.execute", "Execute an allowlisted argv command with scoped cwd, environment, timeout, and output.", self.process.sandbox_status), _object(shell_fields, ("command",))), self.process.execute, shell_policy),
            self._bind("python.execute", _definition("python.execute", isolation_description("python.execute", "Execute bounded temporary Python calculation code; imports and I/O are disabled.", self.python.sandbox_status), _object({"code": STRING, "timeout_ms": INTEGER}, ("code",))), self.python.execute, python_policy),
            self._bind("process.monitor", _definition("process.monitor", "Inspect a background process without waiting.", handle_schema), self.process.monitor, process_read),
            self._bind("process.wait", _definition("process.wait", "Wait for a background process within a bounded timeout.", _object({"handle": STRING, "timeout_ms": INTEGER}, ("handle",))), self.process.wait, process_wait),
            self._bind("process.stop", _definition("process.stop", "Terminate a background process handle.", handle_schema), self.process.stop, process_stop),
        )

    def _web_bindings(self) -> tuple[ToolBinding, ...]:
        """Create bounded Web search/fetch/open bindings.

            Args:

            Returns:
                Returns bounded Web search/fetch/open bindings; network effects are assigned the configured medium risk and durable execution mode.

                Tuple of ``ToolBinding`` objects for Web capabilities.

            Example:
                ``bindings = platform._web_bindings()``
        """
        policy = ToolPolicy(
            possible_effects=frozenset({"network", "read"}),
            resource_domains=frozenset({"network"}),
            default_risk="medium",
            reversibility="not_applicable",
            analyzer=_simple_analyzer(
                frozenset({"network", "read"}), frozenset({"network"}),
                risk_level="medium", summary="bounded Web evidence request",
                execution_mode="durable",
            ),
            sandbox_profile="web-provider",
            possible_execution_modes=frozenset({"durable"}),
            default_execution_mode="durable",
            supports_background=self.enable_background_tools,
        )
        fetch_definition = _definition("web.fetch", "Fetch an allowlisted URL as bounded untrusted evidence.", _object({"url": STRING}, ("url",)))
        return (
            self._bind("web.search", _definition("web.search", "Search the configured Web provider and return bounded citations.", _object({"query": STRING, "limit": INTEGER}, ("query",))), self.web.search, policy),
            self._bind("web.fetch", fetch_definition, self.web.fetch, policy),
            self._bind("web.open", _definition("web.open", "Open an allowlisted URL as bounded untrusted evidence.", fetch_definition.input_schema), self.web.fetch, policy),
        )

    def _artifact_bindings(self) -> tuple[ToolBinding, ...]:
        """Create artifact read/list/publish bindings.

            Args:

            Returns:
                Returns artifact read/list/publish bindings with read and reversible-write policies.

                Tuple of ``ToolBinding`` objects for artifact capabilities.

            Example:
                ``bindings = platform._artifact_bindings()``
        """
        read_policy = ToolPolicy(
            possible_effects=frozenset({"read"}), resource_domains=frozenset({"artifact"}),
            default_risk="low", reversibility="not_applicable",
            analyzer=_simple_analyzer(frozenset({"read"}), frozenset({"artifact"}), summary="read artifact metadata/body"),
        )
        write_policy = ToolPolicy(
            possible_effects=frozenset({"write"}), resource_domains=frozenset({"artifact"}),
            default_risk="low", reversibility="reversible",
            analyzer=_simple_analyzer(frozenset({"write"}), frozenset({"artifact"}), reversibility="reversible", summary="publish content-addressed artifact"),
        )
        return (
            self._bind("artifact.read", _definition("artifact.read", "Read a bounded artifact body by Session artifact ID.", _object({"artifact_id": STRING, "limit": INTEGER}, ("artifact_id",))), self.artifacts.read, read_policy),
            self._bind("artifact.list", _definition("artifact.list", "List artifact references without copying all bodies.", _object({"limit": INTEGER})), self.artifacts.list, read_policy),
            self._bind("artifact.publish", _definition("artifact.publish", "Publish a bounded content-addressed artifact and Session reference.", _object({"content": STRING, "kind": STRING, "mime_type": STRING, "summary": STRING, "artifact_id": STRING, "producer_task_id": STRING, "scope": STRING_ARRAY, "supersedes": STRING}, ("content", "kind"))), self.artifacts.publish, write_policy),
        )

    def _validate_review_decision(self, arguments: dict, context: ToolCallContext) -> None:
        """Keep model decisions on declared chapter Tasks inside the review mailbox."""
        validate = getattr(self.session_control, 'validate_model_decision', None)
        if validate is not None:
            validate(arguments['task_id'])

    def _validate_agent_spawn(self, arguments: dict, context: ToolCallContext) -> None:
        """Apply chapter ownership restrictions before permission and execution."""
        validate = getattr(self.subagent_control, "validate_model_spawn", None)
        if validate is not None:
            validate(arguments["task_id"])

    def _validate_agent_wait(self, arguments: dict, context: ToolCallContext) -> None:
        """Reject invalid wait bounds before preparing a durable Tool Run.

        Raises:
            InvalidArguments: Timeout is outside the existing backend's limits.
                The diagnostic supplies those limits without echoing input.
        """
        limit = getattr(self.subagent_control, "max_wait_ms", 60000)
        if not 1 <= arguments.get("timeout_ms", 30000) <= limit:
            raise InvalidArguments("$.timeout_ms", f"must be between 1 and {limit} milliseconds; repeat bounded waits and use agent.result for longer work")

    def _control_bindings(self) -> tuple[ToolBinding, ...]:
        """Create session control and SubAgent lifecycle bindings.

            Args:

            Returns:
                Returns session-control and SubAgent lifecycle bindings using the supplied control backends.

                Tuple of ``ToolBinding`` objects for session and agent controls.

            Example:
                ``bindings = platform._control_bindings()``
        """
        session_handler = lambda name: getattr(self.session_control, name)
        agent_handler = lambda name: getattr(self.subagent_control, name)
        metadata_policy = ToolPolicy(
            possible_effects=frozenset({"metadata"}), default_risk="low",
            reversibility="reversible",
            analyzer=_simple_analyzer(frozenset({"metadata"}), reversibility="reversible", summary="Session control metadata operation"),
        )
        read_policy = ToolPolicy(
            possible_effects=frozenset({"metadata", "read"}), default_risk="low",
            reversibility="not_applicable",
            analyzer=_simple_analyzer(frozenset({"metadata", "read"}), summary="read Session control state"),
        )
        agent_policy = ToolPolicy(
            possible_effects=frozenset({"execute", "metadata"}), resource_domains=frozenset({"process"}),
            default_risk="medium", reversibility="unknown",
            analyzer=_simple_analyzer(frozenset({"execute", "metadata"}), frozenset({"process"}), risk_level="medium", summary="control isolated SubAgent run"),
        )
        agent_wait_policy = ToolPolicy(
            validator=self._validate_agent_wait,
            progress_role="poll",
            possible_effects=frozenset({"metadata", "read"}),
            default_risk="low", reversibility="not_applicable",
            analyzer=_simple_analyzer(
                frozenset({"metadata", "read"}),
                summary="wait for an isolated SubAgent run",
                execution_mode="durable",
            ),
            possible_execution_modes=frozenset({"durable"}),
            default_execution_mode="durable",
        )
        run_result_handler = getattr(self.subagent_control, "run_result", None)
        run_result_bindings = (
            (
                self._bind(
                    "run.result",
                    _definition(
                        "run.result",
                        "Read a direct child SubAgent or background Tool result; run_id must belong to the current Agent.",
                        _object({"run_id": STRING}, ("run_id",)),
                    ),
                    run_result_handler,
                    read_policy,
                ),
            )
            if self.enable_background_tools and callable(run_result_handler)
            else ()
        )
        return (
            self._bind("session.status", _definition("session.status", "Read current durable Session status and pending work IDs.", _object({})), session_handler("session_status"), read_policy),
            self._bind("task.create", _definition("task.create", "Create one durable sequential Task owned by the current Session.", _object({"goal": STRING, "mode": {"type": "string", "enum": ["read", "plan", "execute", "service"]}, "task_id": STRING, "parent_task_id": STRING, "dependencies": STRING_ARRAY, "required_capabilities": STRING_ARRAY, "read_set": {"type": "array", "items": {"type": "object"}}, "write_set": {"type": "array", "items": {"type": "object"}}, "input_revision": STRING, "idempotency_key": STRING, "acceptance_spec": {"type": "object"}}, ("goal",))), session_handler("task_create"), metadata_policy),
            self._bind("task.get", _definition("task.get", "Read one current-Session Task.", _object({"task_id": STRING}, ("task_id",))), session_handler("task_get"), read_policy),
            self._bind("task.list", _definition("task.list", "List current-Session Tasks.", _object({"include_terminal": BOOLEAN, "limit": INTEGER})), session_handler("task_list"), read_policy),
            self._bind("task.update", _definition("task.update", "Apply an allowed deterministic transition to a current-Session Task.", _object({"task_id": STRING, "action": {"type": "string", "enum": ["pause", "resume", "fail"]}, "reason": STRING}, ("task_id", "action"))), session_handler("task_update"), metadata_policy),
            self._bind("task.cancel", _definition("task.cancel", "Cancel a nonterminal current-Session Task.", _object({"task_id": STRING, "reason": STRING}, ("task_id",))), session_handler("task_cancel"), metadata_policy),
            self._bind("task.verify", _definition("task.verify", "Run deterministic checks for the current digest-bound Task candidate.", _object({"task_id": STRING}, ("task_id",))), session_handler("task_verify"), read_policy),
            self._bind("task.request_approval", _definition("task.request_approval", "Request human approval for the exact current candidate digest when its acceptance specification requires it.", _object({"task_id": STRING}, ("task_id",))), self._request_candidate_review, metadata_policy),
            self._bind("task.decide", _definition("task.decide", "Submit a semantic verdict bound to the exact candidate and harness report; host checks remain authoritative.", _object({"task_id": STRING, "decision": {"type": "string", "enum": ["accept", "needs_revision", "reject", "escalate"]}, "reason": STRING, "acceptance_spec_digest": STRING, "candidate_digest": STRING, "harness_report_digest": STRING, "remaining_risks": STRING_ARRAY}, ("task_id", "decision", "reason", "acceptance_spec_digest", "candidate_digest", "harness_report_digest"))), session_handler("task_decide"), replace(metadata_policy, validator=self._validate_review_decision)),
            self._bind("approval.list", _definition("approval.list", "List durable permission approvals; this cannot approve them.", _object({"limit": INTEGER})), session_handler("approval_list"), read_policy),
            *(
                ToolBinding(
                    USER_QUESTION_TOOL,
                    _definition(USER_QUESTION_TOOL,
                        "Ask the author one question when their answer changes the current task. "
                        "Call this tool alone in its batch. The author can choose a suggestion or write a reply. "
                        "An answer does not approve a candidate or authorize a write.",
                        _object({
                            "question": {"type": "string", "minLength": 1, "maxLength": MAX_QUESTION_LENGTH},
                            "options": {"type": "array", "maxItems": MAX_OPTIONS,
                                        "items": {"type": "string", "minLength": 1, "maxLength": MAX_OPTION_LENGTH}},
                        }, ("question",))),
                    UserQuestion.create,
                    read_policy,
                    effect_kind=ToolEffectKind.NONE,
                ),
                self._bind("agent.spawn", _definition("agent.spawn", "Spawn an isolated generic SubAgent for a Task. Use memory_edit_start for the memory-edit SubAgent. Chapter drafts start through chapter.draft.start and major revisions use chapter.draft.restart.", _object({"task_id": STRING, "definition_id": STRING}, ("task_id", "definition_id"))), agent_handler("agent_spawn"), replace(agent_policy, validator=self._validate_agent_spawn)),
                *mailbox_bindings(),
                self._bind("agent.wait", _definition("agent.wait", "Wait for an isolated SubAgent run; timeout_ms must be between 1 and 60000. After waiting use agent.result to retrieve the candidate.", _object({"agent_run_id": STRING, "timeout_ms": {"type": "integer", "minimum": 1, "maximum": getattr(self.subagent_control, "max_wait_ms", 60000)}}, ("agent_run_id",))), agent_handler("agent_wait"), agent_wait_policy),
                self._bind("agent.stop", _definition("agent.stop", "Stop an isolated SubAgent run.", _object({"agent_run_id": STRING}, ("agent_run_id",))), agent_handler("agent_stop"), agent_policy),
                self._bind("agent.result", _definition("agent.result", "Read the structured candidate/result of an isolated SubAgent run.", _object({"agent_run_id": STRING}, ("agent_run_id",))), agent_handler("agent_result"), read_policy),
                *run_result_bindings,
            ),
        )
