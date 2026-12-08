"""A real ``ToolRuntime`` for the AD10 acceptance tests, in-process and in Workers.

The Tool is production code end to end — ``CapabilityRegistry``, ``ToolRuntime``,
``prepare`` / ``restore_prepared`` / ``execute_prepared`` — and only its handler
is a test: it writes a marker file (the partial effect) and then raises, or
returns a value that violates its output schema, or returns normally.

The same factory builds the runtime in the test process (to ``prepare`` the
authorized receipt) and in a launched Worker (``real_tool_registry``), so both
sides compute the same deterministic ToolView id and approval id.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Mapping

from agent.tools import (
    ActionAssessment,
    AgentProfile,
    CapabilityRegistry,
    PreparedToolCall,
    ToolBinding,
    ToolCallContext,
    ToolDefinition,
    ToolPolicy,
    ToolRuntime,
)
from durable_control.adapters.registry import AdapterRegistration, TrustedRegistry
from main_agent.durable_v2.tool import ToolAdapter, tool_effect_target

#: Tool name of the test Tool.
TOOL_NAME = "marker_write"
#: Capability of the test Tool.
CAPABILITY = "test.marker_write"
#: Registry entry a launched Worker rebuilds :func:`real_tool_registry` from.
REAL_TOOL_REGISTRY_ENTRY = f"{__name__}:real_tool_registry"

_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "mode": {"type": "string", "enum": ["raise", "bad_output", "succeed"]},
    },
    "required": ["path", "mode"],
}
_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"written": {"type": "boolean"}},
    "required": ["written"],
}


def _handler(path: str, mode: str) -> dict[str, Any]:
    """Write the marker, then behave as ``mode`` says.

    Args:
        path: Marker file the handler appends ``"written\\n"`` to, e.g.
            ``"tmp/novel-17/chapter-marker.txt"``.
        mode: ``"raise"`` to raise after writing, ``"bad_output"`` to return a
            schema-invalid mapping, or ``"succeed"`` to return the valid output.

    Returns:
        ``{"written": True}`` in ``"succeed"`` mode or
        ``{"unexpected": 1}`` in ``"bad_output"`` mode. ``"raise"`` mode
        raises after the marker write.

    Raises:
        RuntimeError: In ``raise`` mode, after the effect.

    Example:
        ``_handler("tmp/novel-17/chapter-marker.txt", "succeed")`` appends the
        marker and returns ``{"written": True}``.
    """
    with Path(path).open("a", encoding="utf-8") as marker:
        marker.write("written\n")
    if mode == "raise":
        raise RuntimeError("tool failed after writing")
    if mode == "bad_output":
        return {"unexpected": 1}
    return {"written": True}


def _analyze(arguments: Any, context: Any) -> ActionAssessment:
    """Assess the test Tool as a low-risk read (so it needs no approval).

    Args:
        arguments: Analyzed Tool arguments; this fixed fake policy does not
            inspect them.
        context: Tool call context; this fixed fake policy does not inspect it.

    Returns:
        Low-risk assessment with read effect, ``test`` resource domain, normal
        sensitivity, no risk flags, and fingerprint ``"marker-write"``.

    Example:
        The ToolRuntime invokes this analyzer during ``prepare`` and receives a
        deterministic assessment that does not request human approval.
    """
    del arguments, context
    return ActionAssessment(
        effects=frozenset({"read"}),
        resource_domains=frozenset({"test"}),
        sensitivity="normal",
        reversibility="not_applicable",
        risk_flags=frozenset(),
        risk_level="low",
        summary="marker write",
        assessment_fingerprint="marker-write",
    )


def real_tool_runtime() -> ToolRuntime:
    """Build the production ``ToolRuntime`` holding the one test Tool.

    Returns:
        Production ``ToolRuntime`` with registered ``marker_write`` capability,
        input fields ``path``/``mode``, and output schema requiring boolean
        ``written``.

    Example:
        ``runtime = real_tool_runtime()`` creates the same Tool configuration
        for receipt preparation and for the launched Worker registry.
    """
    registry = CapabilityRegistry()
    binding = registry.register(
        ToolBinding(
            capability_id=CAPABILITY,
            definition=ToolDefinition(
                name=TOOL_NAME,
                description="write a marker",
                input_schema=_INPUT_SCHEMA,
                output_schema=_OUTPUT_SCHEMA,
            ),
            handler=_handler,
            policy=ToolPolicy(
                possible_effects=frozenset({"read"}),
                resource_domains=frozenset({"test"}),
                reversibility="not_applicable",
                analyzer=_analyze,
            ),
            provider="test",
        )
    )
    return ToolRuntime(
        registry,
        AgentProfile(agent_id="agent", default_capabilities=frozenset({binding.capability_id})),
    )


class RealToolAgent:
    """The parent Agent as the Tool core uses it: a runtime and its ToolView.

    Args:
        runtime: Production runtime returned by ``real_tool_runtime`` and used
            to build or restore the Tool view.

    Example:
        The AD10 fixture wraps each newly rebuilt runtime before the Tool
        Adapter asks it for a ToolView.
    """

    def __init__(self, runtime: ToolRuntime) -> None:
        """
        Wrap a runtime.

        Args:
            runtime: Production ToolRuntime retained by this test Agent wrapper.

        Returns:
            ``None``; the wrapper exposes the runtime to the Adapter.

        Example:
            The Tool Adapter subsequently obtains the runtime view through
            ``agent.runner_tool_view()``.
        """
        self.tool_runtime = runtime

    def runner_tool_view(self) -> Any:
        """Return the runtime's current ToolView.

        Returns:
            Current production ``ToolView`` built from the registered
            ``marker_write`` definition and capability.

        Example:
            The Worker builds this view from the same deterministic Tool
            registration used by ``prepare_receipt``.
        """
        return self.tool_runtime.build_view()


class RealToolResolver:
    """Rebuilds the parent Agent from a fresh production runtime each time.

    Example:
        Each Tool Run resolution builds a fresh ToolRuntime, matching Worker
        process reconstruction while counting how many parent resolutions occur.
    """

    def __init__(self) -> None:
        """
        Start with no resolutions.

        Returns:
            ``None``; the resolution counter starts at zero.

        Example:
            The first call to ``resolve`` increments ``resolutions`` to one.
        """
        self.resolutions = 0

    def resolve(self, parent_run_id: str) -> RealToolAgent:
        """Return an Agent over a fresh runtime.

        Args:
            parent_run_id: Owning parent Run ID; the test definition is the
                same for all parents, so only the number of resolutions matters.

        Returns:
            ``RealToolAgent`` wrapping a fresh ``real_tool_runtime()`` result.

        Example:
            Resolving ``"run-novel17-turn50"`` increments ``resolutions`` and
            returns an Agent with a newly built ToolRuntime.
        """
        del parent_run_id
        self.resolutions += 1
        return RealToolAgent(real_tool_runtime())


def prepare_receipt(marker: Path, mode: str) -> dict[str, Any]:
    """Authorize one call through the production ``prepare`` path.

    Args:
        marker: Marker file path included in the prepared Tool arguments, e.g.
            ``Path("tmp/chapter-12-marker.txt")``.
        mode: Handler scenario, one of ``"raise"``, ``"bad_output"``, or
            ``"succeed"``.

    Returns:
        Durable prepared-call receipt including the deterministic ToolView ID,
        approval identity, and normalized ``path``/``mode`` arguments.

    Example:
        ``prepare_receipt(Path("tmp/chapter-12-marker.txt"), "raise")`` returns
        a receipt the Worker can restore before its handler writes then raises.
    """
    runtime = real_tool_runtime()
    view = runtime.build_view()
    binding = view.binding(TOOL_NAME)
    assert binding is not None
    context = ToolCallContext(
        run_id="parent-agent",
        tool_call_id="call-1",
        agent_id="agent",
        session_id="session",
        iteration=1,
        capability_id=binding.capability_id,
        tool_view_id=view.id,
    )
    prepared = asyncio.run(
        runtime.prepare(view, TOOL_NAME, {"path": str(marker), "mode": mode}, context)
    )
    assert isinstance(prepared, PreparedToolCall), prepared
    return prepared.to_durable_dict()


def real_tool_registry(context: Mapping[str, Any] | None = None) -> TrustedRegistry:
    """Return the registry a launched Worker uses: the v2 Tool Adapter only.

    Args:
        context: Host application context supplied at Worker bootstrap; unused
            because this registry has a fixed test Tool and no external providers.

    Returns:
        TrustedRegistry with one ``ToolAdapter`` registration and its Tool
        effect target.

    Example:
        A launched AD10 Worker calls ``real_tool_registry`` to rebuild the same
        ``marker_write`` adapter and effect target used during preparation.
    """
    del context
    return TrustedRegistry(
        [AdapterRegistration(ToolAdapter(RealToolResolver()), effect_target=tool_effect_target)]
    )
