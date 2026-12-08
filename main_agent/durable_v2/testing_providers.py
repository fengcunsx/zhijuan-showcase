"""Offline providers a real Worker process can rebuild by name (ruling Q18), for tests.

End-to-end scenarios run the production composition root with real Worker
processes. Those processes rebuild the providers from a ``ProviderManifest``,
so everything here is a pure function of the manifest's JSON config:

* the model gateway is *stateless*: it picks its next step from the request
  itself — the number of Tool results after the last user message — so a
  restarted or resumed Agent in another process gets exactly the step it is at;
* the one extra Tool, ``write_note``, appends a line to a file in the
  workspace, so a test can count effects across processes; whether it runs
  inline or in a durable Tool child is part of the config.

Test support only; nothing in production imports it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agent.model import Message, ModelRequest, ModelResponse, ToolCall
from agent.tools import ToolBinding, ToolDefinition, ToolPolicy
from main_agent.runtime_config import ProviderManifest, RuntimeProviders

#: The manifest factory entry.
FACTORY = f"{__name__}:scripted_providers"
#: The capability of the test Tool.
NOTE_CAPABILITY = "notes.write"


class StatelessScriptGateway:
    """A model gateway whose answer depends only on the request.

    Args:
        steps: Scripted model turns, each either a reply mapping, Tool-call
            mapping, or deferred-capability invoke mapping.
        model: Name reported in ModelResponse, defaulting to ``"scripted"``.
        request_log: Optional path where each request's Run ID is appended on a
            separate line for cross-process assertions.

    Example:
        A two-step script can request ``write_note`` first and reply after its
        Tool result; the gateway's selected step is reconstructed from the
        conversation rather than process-local state.
    """

    def __init__(
        self, steps: Sequence[Mapping[str, Any]], model: str = "scripted", *, request_log: Path | None = None
    ) -> None:
        """
        Bind the script.

        Args:
            steps: Ordered response mappings such as
            ``{"tool": "write_note", "args": {"text": "saved ch.00012"}}``
            followed by ``{"reply": "Chapter note saved."}``.
            or ``{"invoke": capability_id, "args": {...}}`` — a
            ``tool.invoke`` of a deferred capability through the view the
            latest ``tool.search`` loaded. An argument value ``"$key"`` is
            replaced by the latest Tool result's value of ``key``.
            model: Model label reported in responses, e.g. ``"scripted-test"``.
            request_log: Optional file for one Run ID per completed request, so
            process-restart tests can count calls.
            another process can count the model calls.

        Returns:
            ``None`` after storing the immutable script reference, model label,
            and optional request-log path.

        Example:
            ``StatelessScriptGateway([{"reply": "Chapter 12 is ready."}], request_log=tmp_path / "requests.log")``
            returns a stateless gateway that can be rebuilt in a Worker.
        """
        self.model = model
        self._steps = steps
        self._log = request_log

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """Return the step the conversation is at.

            The position is the number of Tool results after the user's own last
            message; host-generated context messages (``<...>``) do not count as
            the user's.

        Args:
            request: Agent model request whose messages encode prior Tool
                results and whose ``run_id`` is recorded when logging is enabled.

        Returns:
            ModelResponse for the next scripted step. It uses the count of Tool
            messages after the last human user message; after that count reaches
            the final script entry, the final entry repeats.

        Example:
            After the chapter ``write_note`` Tool result appears in the request,
            a script with a Tool step followed by a reply yields that reply.
        """
        messages = request.messages
        if self._log is not None:
            with self._log.open("a", encoding="utf-8") as handle:
                handle.write(f"{request.run_id}\n")
        last_user = max(
            (
                index
                for index, message in enumerate(messages)
                if message.role == "user" and not message.content.lstrip().startswith("<")
            ),
            default=-1,
        )
        position = sum(1 for message in messages[last_user + 1:] if message.role == "tool")
        step = self._steps[min(position, len(self._steps) - 1)]
        since = messages[last_user + 1:]
        if marker_path := step.get("crash_once_marker"):
            marker = Path(str(marker_path))
            try:
                marker.touch(exist_ok=False)
            except FileExistsError:
                pass
            else:
                os._exit(47)
        if step.get("after_background") and not any(
            message.role == "user" and "<background_completion " in message.content for message in since
        ):
            return ModelResponse(Message("assistant", "The background Tool is running."))
        if "invoke" in step:
            arguments = {
                "extension_view_id": _latest_view_id(since),
                "capability_id": str(step["invoke"]),
                "arguments": _resolve(step.get("args") or {}, since),
            }
            if "delivery" in step:
                arguments["delivery"] = step["delivery"]
            return _call(position, "tool.invoke", arguments)
        if "tool" in step:
            return _call(position, str(step["tool"]), _resolve(step.get("args") or {}, since))
        return ModelResponse(Message("assistant", str(step["reply"])))


def _resolve(arguments: Mapping[str, Any], messages: Any) -> dict[str, Any]:
    """Replace ``"$key"`` argument values by the latest Tool result's value of ``key``.

    Args:
        arguments: Scripted Tool arguments; values beginning with ``"$"`` name
            a key to extract from the latest Tool result.
        messages: Conversation suffix after the last human user message,
            including any earlier Tool result messages.

    Returns:
        New dictionary with each ``"$key"`` value replaced by the latest
        recursively found string value for ``key``; unmatched keys become an
        empty string. Other values are copied unchanged.

    Example:
        If the latest Tool result contains ``{"receipt": {"approval_id": "approval-ch12"}}``,
        ``_resolve({"approval_id": "$approval_id"}, messages)`` returns
        ``{"approval_id": "approval-ch12"}``.
    """
    resolved: dict[str, Any] = {}
    for name, value in arguments.items():
        if isinstance(value, str) and value.startswith("$"):
            resolved[name] = _latest_value(messages, value[1:])
        else:
            resolved[name] = value
    return resolved


def _latest_value(messages: Any, key: str) -> str:
    """Return the latest Tool result's value of ``key``, or an empty string.

    Args:
        messages: Conversation suffix searched newest-first for Tool results.
        key: String field name to locate recursively inside decoded Tool output.

    Returns:
        First truthy string found under ``key`` in a Tool result, or ``""`` if
        no Tool message contains one.

    Example:
        For a Tool result containing ``{"receipt": {"approval_id": "approval-ch12"}}``,
        searching ``"approval_id"`` returns ``"approval-ch12"``.
    """
    for message in reversed(tuple(messages)):
        if message.role == "tool":
            found = _find_key(_decode(message.content), key)
            if found:
                return found
    return ""


def _call(position: int, name: str, arguments: Mapping[str, Any]) -> ModelResponse:
    """Return a response making one Tool call.

    Args:
        position: Zero-based script position used to create ``call-<position>``.
        name: Tool name sent to the Agent, e.g. ``"write_note"``.
        arguments: Arguments attached to that ToolCall, e.g.
            ``{"text": "saved ch.00012"}``.

    Returns:
        ModelResponse containing one assistant ToolCall with ID
        ``"call-<position>"``, the requested Tool name, and a copied arguments
        mapping.

    Example:
        ``_call(0, "write_note", {"text": "saved ch.00012"})`` yields one
        assistant ToolCall named ``write_note`` with ID ``call-0``.
    """
    return ModelResponse(Message("assistant", tool_calls=(ToolCall(f"call-{position}", name, dict(arguments)),)))


def _latest_view_id(messages: Any) -> str:
    """Return the view id the latest ``tool.search`` result loaded (its ``view_id``).

    Args:
        messages: Conversation suffix after the user's last message, including
            the ``tool.search`` result that loads a deferred extension view.

    Returns:
        Latest string ``view_id`` found in a Tool result, or ``""`` when no
        result includes one.

    Example:
        The next scripted ``tool.invoke`` call uses the view ID from the most
        recent ``tool.search`` result rather than an earlier view.
    """
    return _latest_value(messages, "view_id")


def _decode(text: str) -> Any:
    """Decode Tool message content as JSON, returning ``None`` when it is invalid.

    Args:
        text: Tool result content string, usually serialized JSON from
            ``tool.invoke`` or ``write_note``.

    Returns:
        Decoded JSON value, or ``None`` when ``json.loads`` raises ``ValueError``.

    Example:
        ``_decode('{"approval_id":"approval-ch12"}')`` returns a mapping with
        that ID; malformed Tool content returns ``None``.
    """
    try:
        return json.loads(text)
    except ValueError:
        return None


def _find_key(value: Any, key: str) -> str:
    """Recursively find the first string value stored under a key.

    Args:
        value: Decoded JSON mapping or list to search recursively.
        key: Mapping key whose string value is wanted, e.g. ``"approval_id"``.

    Returns:
        First truthy matching string value, or ``""`` when the key is absent,
        non-string, or nested under a non-mapping/list value.

    Example:
        ``_find_key({"receipt": {"approval_id": "approval-ch12"}}, "approval_id")``
        returns ``"approval-ch12"``.
    """
    if isinstance(value, Mapping):
        if isinstance(value.get(key), str):
            return str(value[key])
        values = list(value.values())
    elif isinstance(value, list):
        values = value
    else:
        return ""
    for item in values:
        found = _find_key(item, key)
        if found:
            return found
    return ""


def note_binding(
    notes_file: Path, *, durable: bool, block: bool = False, crash: bool = False,
    background: bool = False,
) -> ToolBinding:
    """Return the ``write_note`` Tool, which appends a line to a file.

    Args:
        notes_file: Workspace note file to append to, e.g.
            ``Path("novel-17/notes.txt")``.
        durable: If true, register ``write_note`` for execution in a durable
            Tool child; otherwise it runs inline.
        block: If true, wait up to 120 seconds for the sibling ``.release`` file
            after writing, allowing cancellation tests to observe an active call.
        crash: If true, terminate the process immediately after the write and
            before returning an outcome; meaningful only inside a Worker.
        background: Advertise the fixture as eligible for background delivery.

    Returns:
        ``ToolBinding`` named ``write_note`` with a string ``text`` input,
        non-idempotent write effect, and execution mode chosen by ``durable``.

    Example:
        ``note_binding(Path("novel-17/notes.txt"), durable=True)`` builds the
        binding used by multi-process chapter-note write tests.
    """

    def write(text: str) -> dict[str, Any]:
        """Append one note line and apply the configured wait or crash behavior.

        Args:
            text: Note content to append, e.g.
                ``"The brass key was found in ch.00012."``.

        Returns:
            ``{"ok": True}`` after the UTF-8 line is appended and any release
            wait completes. Crash mode terminates before returning.

        Example:
            With chapter text supplied, the file receives that exact line and
            the Tool returns ``{"ok": True}`` unless crash mode is enabled.
        """
        with notes_file.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")
        if crash:
            os._exit(9)
        if block:
            import time

            release = notes_file.with_name(notes_file.name + ".release")
            deadline = time.monotonic() + 120
            while not release.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
        return {"ok": True}

    return ToolBinding(
        capability_id=NOTE_CAPABILITY,
        definition=ToolDefinition(
            name="write_note",
            description="write a note",
            input_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        ),
        handler=write,
        policy=ToolPolicy(
            possible_effects=frozenset({"write"}),
            resource_domains=frozenset({"notes"}),
            reversibility="reversible",
            idempotency="non_idempotent",
            possible_execution_modes=frozenset({"durable"}) if durable else frozenset({"inline"}),
            default_execution_mode="durable" if durable else "inline",
            supports_background=background,
        ),
        provider="test",
    )


def scripted_providers(config: Mapping[str, Any]) -> RuntimeProviders:
    """Build the providers a manifest's config describes.

    Args:
        config: Provider configuration with optional ``main`` and ``sub`` step
            sequences, ``notes_file``, ``request_log``, and boolean
            ``durable_notes``/``crash_notes`` settings.

    Returns:
        RuntimeProviders with scripted model gateways, an optional ``write_note``
        Tool binding, and a ProviderManifest containing this factory name and
        the supplied config.

    Example:
        A config containing a MainAgent Tool step and ``notes_file`` creates a
        provider bundle whose ``write_note`` binding appends to that file.
    """
    main_steps = list(config.get("main") or [{"reply": "done"}])
    log = Path(str(config["request_log"])) if config.get("request_log") else None
    sub_steps = list(config.get("sub") or [{"reply": "done"}])
    bindings: tuple[ToolBinding, ...] = ()
    if config.get("notes_file"):
        bindings = (
            note_binding(
                Path(str(config["notes_file"])),
                durable=bool(config.get("durable_notes")),
                block=bool(config.get("block_background_notes")),
                crash=bool(config.get("crash_notes")),
                background=bool(config.get("background_notes")),
            ),
        )
    return RuntimeProviders(
        turn_id=lambda: None,
        main_gateway=lambda _session_id: StatelessScriptGateway(main_steps, request_log=log),
        subagent_gateway=lambda *_args: StatelessScriptGateway(sub_steps),
        memory_bindings=bindings,
        manifest=ProviderManifest(FACTORY, dict(config)),
    )


# --------------------------------------------------------------------------- #
# A MainAgent with ``write_note`` registered directly (not deferred)
# --------------------------------------------------------------------------- #

#: Registry entry of Workers whose MainAgent has ``write_note`` directly.
DIRECT_TOOL_REGISTRY_ENTRY = f"{__name__}:direct_tool_registry"


def direct_tool_agent_factory(config: Mapping[str, Any]) -> Any:
    """Return a MainAgent factory with a directly registered ``write_note`` Tool.

        The production MainAgent exposes extra Tools only as deferred capabilities;
        this factory builds the plain ReAct Agent the legacy HITL tests used, so a
        permission pause is on a directly registered Tool.

    Args:
        config: Provider settings for scripted MainAgent replies, note-file path,
            durable execution, blocking/crash behavior, and permission profile.

    Returns:
        Factory ``(session_id, turn_id) -> ReactAgent`` whose registry includes
        ``write_note`` directly rather than through a deferred capability.

    Example:
        AD10 approval tests use the returned factory to pause a direct
        ``write_note`` call before the handler writes its marker file.
    """
    from agent.react_agent import ReactAgent
    from agent.tools import AgentProfile, CapabilityRegistry

    class _Agent(ReactAgent):
        """Provide the direct Tool Agent used by approval-path tests.

        Example:
            The factory creates this ReAct subclass with the production
            ToolRuntime and scripted model gateway.
        """
        def load_projection(self, *_args: Any, **_kwargs: Any) -> None:
            """Run ``load projection`` for the surrounding workflow.

            Args:
                *_args: Positional projection inputs; ignored to isolate the
                    Tool path in this fixture.
                **_kwargs: Projection options; ignored by this projection-free
                    test subclass.

            Returns:
                ``None``; the fixture deliberately performs no projection load.

            Example:
                A direct Tool approval test exercises the durable Run without
                reconstructing Session projection state.
            """
            return None

    steps = list(config.get("main") or [{"reply": "done"}])
    notes = Path(str(config["notes_file"]))
    durable = bool(config.get("durable_notes"))
    block = bool(config.get("block_notes"))
    crash = bool(config.get("crash_notes"))
    mode = str(config.get("permission_mode", "ask"))

    def create(session_id: str, _turn_id: str) -> Any:
        """Build a fresh scripted Agent for the host-supplied session.

        Args:
            session_id: Session the resulting ReAct Agent is bound to.
            _turn_id: User-turn ID supplied by MainAgentAttemptFactory; this
                fixture does not inspect it.

        Returns:
            ReAct Agent with the configured direct note Tool and stateless
            scripted model gateway.

        Example:
            ``factory("session-1", "turn-1")`` returns the Agent bound to
            ``"session-1"`` for that MainAgent turn.
        """
        registry = CapabilityRegistry()
        registry.register(note_binding(notes, durable=durable, block=block, crash=crash))
        return _Agent(
            "system",
            registry,
            AgentProfile(
                agent_id="main-agent",
                default_capabilities=frozenset({NOTE_CAPABILITY}),
                default_permission_profile=mode,
            ),
            model_gateway=StatelessScriptGateway(steps),
            session_id=session_id,
        )

    return create


def use_direct_tool_agents(assembly: Any) -> None:
    """Swap an application graph's MainAgent attempts for the direct-tool Agent.

    Args:
        assembly: Built application graph whose provider manifest carries the
            direct-Tool Agent settings.

    Returns:
        ``None`` after replacing the graph's MainAgent attempt factory with a
        direct-Tool Agent factory configured from the manifest.

    Example:
        The direct-tool registry entry applies this hook before building the
        registry that a Worker uses for its MainAgent Run.
    """
    from main_agent.context_projection import SessionContextProjector
    from main_agent.main_attempt import MainAgentAttemptFactory

    manifest = assembly.providers.manifest
    assembly.attempt_factory = MainAgentAttemptFactory(
        store=assembly.store,
        agent_factory=direct_tool_agent_factory(dict(manifest.config)),
        context_projector=SessionContextProjector(),
    )


def direct_tool_registry(context: Mapping[str, Any] | None = None) -> Any:
    """Worker registry entry: the production graph with the direct-tool Agent.

    Args:
        context: Host Worker application context forwarded unchanged to
            ``worker_registry_with``.

    Returns:
        TrustedRegistry rebuilt after applying the direct-Tool Agent factory to
        the Worker-local application graph.

    Example:
        A Worker imports this registry entry to rebuild the direct ``write_note``
        Tool registration from its provider manifest.
    """
    from main_agent.durable_v2.composition import worker_registry_with

    return worker_registry_with(context, use_direct_tool_agents)


# --------------------------------------------------------------------------- #
# An executor SubAgent that may use ``write_note``
# --------------------------------------------------------------------------- #

#: Registry entry of Workers whose executor SubAgent definition may use ``write_note``.
NOTE_EXECUTOR_REGISTRY_ENTRY = f"{__name__}:note_executor_registry"


def use_note_executor(assembly: Any) -> None:
    """Let the ``executor`` SubAgent definition extend to ``write_note``.

        The production assembly injects only read-only provider bindings into
        SubAgent definitions; a write Tool reaches an executor only through
        ``EXECUTE_CAPABILITIES``. This test seam adds the note capability to the
        executor's extensible set, so a Task created with
        ``required_capabilities=[note]`` gives the spawned SubAgent a durable
        ``write_note`` — the same capability ceiling machinery, one more allowed id.

    Args:
        assembly: Application graph whose ``executor`` definition will receive
            the note-writing capability.

    Returns:
        ``None`` after replacing the executor definition with one whose
        extensible capabilities include ``notes.write``.

    Example:
        A TaskBrief requiring ``notes.write`` can then grant that Tool to the
        spawned executor SubAgent.
    """
    from dataclasses import replace

    from agent.subagents.registry import SubAgentRegistry

    assembly.definitions = SubAgentRegistry(
        replace(
            definition,
            extensible_capabilities=definition.extensible_capabilities | {NOTE_CAPABILITY},
        )
        if definition.id == "executor"
        else definition
        for definition in assembly.definitions.list()
    )


def note_executor_registry(context: Mapping[str, Any] | None = None) -> Any:
    """Worker registry entry: the production graph with the note-capable executor.

    Args:
        context: Host Worker launch context forwarded unchanged.

    Returns:
        TrustedRegistry rebuilt after extending the executor SubAgent's
        capability ceiling for ``write_note``.

    Example:
        A Worker uses this entry when a test delegates note writing to its
        executor SubAgent.
    """
    from main_agent.durable_v2.composition import worker_registry_with

    return worker_registry_with(context, use_note_executor)


__all__ = [
    "DIRECT_TOOL_REGISTRY_ENTRY",
    "NOTE_EXECUTOR_REGISTRY_ENTRY",
    "FACTORY",
    "StatelessScriptGateway",
    "direct_tool_agent_factory",
    "direct_tool_registry",
    "note_binding",
    "note_executor_registry",
    "scripted_providers",
    "use_direct_tool_agents",
    "use_note_executor",
]
