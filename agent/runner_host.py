"""Typed host boundary consumed by :class:`agent.runner.AgentRunner`.

The runner used to reach directly into ``ReactAgent`` and its subclasses through
private methods.  That worked at runtime, but it made the real extension contract
invisible to type checkers and maintainers.  ``AgentRunnerHost`` records that
contract without making the runner depend on the concrete facade or a domain
Agent subclass.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable

from agent.agent_types import AgentResult
from agent.context import ContextManager
from agent.hooks import HookRegistry
from agent.iteration_extension import IterationExtension
from agent.model import Message, ModelGateway, ModelResponse, ToolCall
from agent.tools import (
    AgentProfile,
    PreparedToolCall,
    ToolCallContext,
    ToolResult,
    ToolRuntime,
    ToolView,
)


@runtime_checkable
class AgentRunnerHost(Protocol):
    """Minimum model/context/tool surface required by the generic runner.

        The attributes are runtime-owned collaborators rather than domain state.
        Domain Agents customize the ``runner_*`` methods through ``ReactAgent``;
        ``AgentRunner`` must not inspect graph, workspace, or product-specific data.

    Attributes:
        profile: Agent identity and tool-policy profile used to build this invocation's runtime view.
        tool_runtime: Runtime that enforces capability eligibility, authorization, preparation, and execution.
        model_gateway: Provider-neutral gateway used for model requests, such as the configured chapter-extraction client.
        max_iterations: Ordinary model/tool work ceiling; ``ReactAgent`` defaults
            to ``30``. An injected correction allowance is counted separately.
        iteration_extension: Optional injected, bounded correction allowance;
            ordinary work cannot consume these extra rounds.
        max_output_tokens: Completion-token cap passed to the model; this host
            may reserve ``4096`` tokens.
        session_id: Stable conversation identity bound to the invocation, such as ``"memory-extract-session"``.
    world_id: Optional graph world line for a graph-backed Agent; ``None`` when the host is not bound to a graph world. Single-novel graph Agents use ``"W0"``.
        state: Agent-local mutable state serialized with a checkpoint; a chapter run may carry ``{"chapter_id": "ch.00012", "world_id": "W0"}``.
        hooks: ``HookRegistry`` that owns the invocation’s registered before-model and after-model callbacks.
        cm: ``ContextManager`` holding the invocation transcript, system instructions, and projected tool context.
        last_run_usage: Per-run counters for prompt/completion tokens, model calls, and cache hits/misses.
    last_result: Most recent invocation result; ``None`` before the host completes its first run, then the completed or suspended ``AgentResult``.

    Example:
        A ``ReactAgent`` implements this protocol; ``AgentRunner`` reads ``runner_tool_view()`` and sends that snapshot with each chapter model request.
    """

    profile: AgentProfile
    tool_runtime: ToolRuntime
    model_gateway: ModelGateway
    max_iterations: int
    iteration_extension: IterationExtension | None
    max_output_tokens: int
    session_id: str
    world_id: str | None
    state: dict[str, Any]
    hooks: HookRegistry
    cm: ContextManager
    last_run_usage: dict[str, int]
    last_result: AgentResult | None

    def runner_state(self, iteration: int) -> dict[str, Any]:
        """Build the state mapping rendered into the next model request.

        Args:
            iteration: One-based model iteration being rendered.

        Returns:
            JSON-compatible mapping containing the host's current Agent state and the
            requested ``iteration`` value.

        Example:
            The host contract is implemented by ``ReactAgent``. Constructing
            ``host = ReactAgent("Extract ch.00012.", CapabilityRegistry(), AgentProfile(agent_id="chapter-extract", default_capabilities=frozenset()), model_gateway=ScriptedModelGateway([]), world_id="W0")`` and setting ``host.state.update({"chapter_id": "ch.00012", "world_id": "W0"})`` makes ``host.runner_state(2)`` return ``{"chapter_id": "ch.00012", "world_id": "W0", "iteration": 2}``.
        """
        ...

    def runner_sync_context(self, iteration: int) -> None:
        """Synchronize host context before state rendering and before_model hooks.

        Args:
            iteration: Model iteration being prepared, including the saved iteration when restoring a suspended tool call.
            whose route state must be rehydrated before tool continuation.

        Returns:
            ``None``; host context is synchronized in place.

        Example:
            For ``ch.00012`` iteration 2, the specialized host refreshes its projected context before state rendering; the hook returns ``None`` and the following ``runner_state(2)`` contains the synchronized chapter/world projection."""
        ...

    def runner_tool_view(self) -> ToolView:
        """Return the authoritative immutable tool view for this invocation.

        Returns:
            Immutable tool view whose ID is attached to the provider request and checked against returned calls.

        Example:
            The runner captures ``view = host.runner_tool_view()`` before requesting the model and uses that same view when dispatching a returned search call.
        """
        ...

    def runner_journal_state(self) -> dict[str, Any]:
        """Export owned auxiliary state without serializing executable objects."""
        ...

    def runner_restore_journal_state(self, state: Mapping[str, Any]) -> None:
        """Restore owned auxiliary state after domain state; execute no effects."""
        ...

    def runner_present_tools(
        self,
        tool_view: ToolView,
    ) -> list[dict[str, Any]] | None:
        """Project the view's tools into the provider request shape.

        Args:
            tool_view: Captured view for this request; its definitions are projected into the provider tool schema list.

        Returns:
            Provider schema dictionaries for the eligible tools, or ``None`` when the captured view has no visible tools.

        Example:
            When ``view`` contains the chapter search capability, ``host.runner_present_tools(view)`` includes its function schema in the request.
        """
        ...

    async def runner_dispatch_tool(
        self,
        tool_view: ToolView,
        tool_call: ToolCall,
        arguments: str | dict[str, Any],
        context: ToolCallContext,
    ) -> PreparedToolCall | ToolResult:
        """Prepare or execute a tool call through the host's ToolRuntime.

        Args:
            tool_view: Exact view captured for the model request, used to reject calls against stale capabilities.
            tool_call: Provider-neutral requested call, carrying its ID, canonical name, and serialized arguments.
            arguments: JSON text or decoded arguments; a chapter search may receive ``{"query": "ch.00012"}``.
            context: Authorization and execution context bound to this call and its parent Agent run.

        Returns:
            ``PreparedToolCall`` when an approval or deferred execution is required; otherwise the terminal ``ToolResult``.

        Example:
            In the chapter flow, the runner dispatches the model's ``search`` call with the captured view and run-bound context; it gets a prepared operation or the search result.
        """
        ...

    def runner_serialize_assistant(self, message: Message) -> dict[str, Any]:
        """Serialize a normalized assistant message for durable conversation storage.

        Args:
            message: Normalized assistant message. A search request carries its tool-call
                ID, canonical name, and JSON arguments.

        Returns:
            Provider-style assistant mapping with ``role="assistant"``, string
            ``content``, and ``tool_calls`` when present. Each call carries an ID, type,
            function name, and JSON-encoded arguments for replay.

        Example:
            Construct ``host = ReactAgent("Extract ch.00012.", CapabilityRegistry(), AgentProfile(agent_id="chapter-extract", default_capabilities=frozenset()), model_gateway=ScriptedModelGateway([]), world_id="W0")`` and ``message = Message("assistant", "", tool_calls=(ToolCall("call-search-12", "search", {"query": "ch.00012"}),))``. ``host.runner_serialize_assistant(message)`` returns ``{"role": "assistant", "content": "", "tool_calls": [{"id": "call-search-12", "type": "function", "function": {"name": "search", "arguments": "{\\"query\\":\\"ch.00012\\"}"}}]}``.
        """
        ...

    def runner_log_tail(
        self,
        invoke_messages: list[dict[str, Any]],
        iteration: int,
    ) -> None:
        """Log a bounded prompt tail for host diagnostics.

        Args:
            invoke_messages: Ordered provider messages, with the Agent state projection as the final user message.
            iteration: Model iteration number. Example: ``1``. Shape: ``int``; example: ``iteration=1``.

        Returns:
            ``None``.

        Example:
            After preparing the chapter request, ``host.runner_log_tail(messages, 2)`` writes its bounded tail diagnostic.
        """
        ...

    def runner_log_usage(
        self,
        response: ModelResponse,
        iteration: int,
    ) -> None:
        """Record normalized model usage for host diagnostics.

        Args:
            response: Normalized model response with optional provider usage counters.
            iteration: Model iteration number. Example: ``1``. Shape: ``int``; example: ``iteration=1``.

        Returns:
            ``None``.

        Example:
            After a model response to the ch.00012 extraction prompt, ``host.runner_log_usage(response, 2)`` records reported token counts.
        """
        ...


__all__ = ["AgentRunnerHost"]
