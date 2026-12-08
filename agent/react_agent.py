"""Configured ReAct Agent facade over the structured AgentRunner."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping
from uuid import uuid4

from agent.agent_types import AgentInvocation, AgentResult, AgentSpec
from agent.context import ContextManager
from agent.context_reprojection import ContextReprojectorFactory
from agent.conversation import Conversation
from agent.context_budget import ContextBudgetManager, TokenCounter
from agent.context_middleware import ContextMiddleware
from agent.hooks import HookRegistry
from agent.iteration_extension import IterationExtension
from agent.output_recovery import EmptyOutputRecovery
from agent.llm import LLM, PRO
from agent.model import Message, ModelGateway, ModelResponse, ToolCall
from agent.providers.openai_compatible import ensure_model_gateway
from agent.runner import AgentRunner
from agent.progress_guard import ProgressGuard, ProgressGuardConfig, ProgressSignalSource
from agent.run_state import RunCheckpoint, SuspensionDecision
from agent.tools import (
    AgentProfile,
    CapabilityRegistry,
    ToolCallContext,
    PreparedToolCall, ToolResult,
    ToolRuntime,
    ToolView,
)

if TYPE_CHECKING:
    from agent.journal import JournalSink
    from agent.skills.runtime import SkillRuntime


class ReactAgent:
    """Provider-neutral ReAct facade whose runner owns invocation control flow.

        The facade wires model, context, tools, and optional Skills together.  It
        intentionally does not own durable Session state; hosts that need crash
        recovery persist the runner's checkpoint through the runtime adapters.

    Example:
        During chapter extraction, build the facade with the extraction prompt,
        the novel-scoped profile, and its search/write capability registry. The
        runner then receives ``Message("user", "Extract entities from ch.00012.")``
        and returns an ``AgentResult`` whose output contains the chapter changes.

    Args:
        system_prompt: System instructions for the extraction run; for example,
            "Extract chapter facts and cite the prose in ch.00012.".
        capabilities: Registry of tools available to this Agent, such as the
            chapter-scoped memory search and write capabilities.
        profile: Policy and identity for the Agent, including its ``agent_id``
            and the capability permissions used to build the ToolRuntime.
        llm: Optional legacy model client. Supply this only when ``model_gateway``
            is absent; the two client arguments are mutually exclusive.
        model: Model identifier used when constructing the default LLM client,
            for example ``"gpt-4o-mini"``.
        summarizer: ``Any | None``; Shape: ``Any | None``; example: ``summarizer=None``.
        trigger_tokens: ``int``; Shape: ``int``; example: ``trigger_tokens=1``.
        keep_recent_tokens: ``int``; Shape: ``int``; example: ``keep_recent_tokens=1``.
        compress_gap_tokens: ``int``; Shape: ``int``; example: ``compress_gap_tokens=1``.
        max_iterations: ``int``; Shape: ``int``; example: ``max_iterations=1``.
        name: Display name and default session-ID prefix, for example
            ``"memory-extract"``.
        hooks: ``HookRegistry | None``; Shape: ``HookRegistry | None``; example: ``hooks=None``.
        session_id: ``str | None``; Shape: ``str | None``; example: ``session_id=None``.
        world_id: Optional world scope attached to this Agent, such as ``"W0"``
            for a single-world novel.
        tool_runtime: ``ToolRuntime | None``; Shape: ``ToolRuntime | None``; example: ``tool_runtime=None``.
        skill_runtime: ``SkillRuntime | None``; Shape: ``SkillRuntime | None``; example: ``skill_runtime=None``.
        token_counter: ``TokenCounter | None``; Shape: ``TokenCounter | None``; example: ``token_counter=None``.
        max_context_tokens: ``int | None``; Shape: ``int | None``; example: ``max_context_tokens=None``.
        reserved_output_tokens: Completion-token allowance reserved from the
            model context window, for example ``4096``.
        max_output_tokens: Positive completion-token cap; the default is ``4096``.
        context_safety_margin_tokens: Extra input-budget margin, for example
            ``1024`` tokens, to leave room for provider accounting differences.
        model_gateway: Optional provider-neutral gateway. Supply this instead of
            ``llm`` when the host already owns a gateway.
        context_reprojector_factory: ``ContextReprojectorFactory | None``; Shape: ``ContextReprojectorFactory | None``; example: ``context_reprojector_factory=None``.
        reprojection_threshold_tokens: ``int``; Shape: ``int``; example: ``reprojection_threshold_tokens=1``.
        reprojection_margin_tokens: ``int | None``; Shape: ``int | None``; example: ``reprojection_margin_tokens=None``.
        progress_guard_config: ``ProgressGuardConfig | None``; Shape: ``ProgressGuardConfig | None``; example: ``progress_guard_config=None``.
        progress_signal_source: ``ProgressSignalSource | None``; Shape: ``ProgressSignalSource | None``; example: ``progress_signal_source=None``.
    """

    empty_response_recovery: EmptyOutputRecovery | None = None

    def __init__(
        self,
        system_prompt: str,
        capabilities: CapabilityRegistry,
        profile: AgentProfile,
        llm: Any | None = None,
        model: str = PRO,
        summarizer: Any | None = None,
        trigger_tokens: int = 200_000,
        keep_recent_tokens: int = 80_000,
        compress_gap_tokens: int = 20_000,
        max_iterations: int = 30,
        name: str = "agent",
        hooks: HookRegistry | None = None,
        session_id: str | None = None,
        world_id: str | None = None,
        tool_runtime: ToolRuntime | None = None,
        skill_runtime: SkillRuntime | None = None,
        token_counter: TokenCounter | None = None,
        max_context_tokens: int | None = None,
        reserved_output_tokens: int = 4096,
        max_output_tokens: int = 4096,
        context_safety_margin_tokens: int = 1024,
        model_gateway: ModelGateway | None = None,
        context_reprojector_factory: ContextReprojectorFactory | None = None,
        reprojection_threshold_tokens: int = 32_000,
        reprojection_margin_tokens: int | None = None,
        progress_guard_config: ProgressGuardConfig | None = None,
        progress_signal_source: ProgressSignalSource | None = None,
        iteration_extension: IterationExtension | None = None,
    ) -> None:
        """Wire model, context, tools, lifecycle hooks, and optional Skills.

        Args:
            system_prompt: System instructions, such as ``"Extract facts from ch.00012 and cite each claim."``.
            capabilities: Registry containing the search and write capabilities this extraction Agent may use.
            profile: Agent identity and capability policy supplied by the host composition.
            llm: Optional legacy model client; mutually exclusive with ``model_gateway``.
            model: Model identifier used for the default client, such as ``"gpt-4o-mini"``.
            summarizer: Optional context-summary provider used after the transcript crosses its compression threshold.
            trigger_tokens: Context-token count that starts compression; default ``200000``.
            keep_recent_tokens: Recent-history token horizon retained during compression; default ``80000``.
            compress_gap_tokens: Target number of tokens removed by compression; default ``20000``.
            max_iterations: Ordinary ReAct work-round ceiling; default ``30``.
                An injected correction extension is a separate bounded allowance.
            name: Display name and default session-ID prefix; for extraction, ``"memory-extract"``.
            hooks: Optional lifecycle-hook registry for AgentRunner events.
            session_id: Optional stable session ID; when omitted, the Agent derives ``"memory-extract-session"`` from the name above.
            world_id: Optional world scope, such as ``"W0"`` for a single-world novel.
            tool_runtime: Optional preconfigured runtime; otherwise built from the supplied registry and profile.
            skill_runtime: Optional Skill lifecycle owner started against this Agent's context and runtime.
            token_counter: Optional model-aware token counter used by the context budget manager.
            max_context_tokens: Optional total model context limit supplied by the host.
            reserved_output_tokens: Completion-token allowance reserved from context input; default ``4096``.
            max_output_tokens: Positive completion-token cap; default ``4096``.
            context_safety_margin_tokens: Input-budget margin for provider accounting differences; default ``1024``.
            model_gateway: Optional provider-neutral gateway, exclusive with ``llm``.
            context_reprojector_factory: Optional factory that creates the host-owned context reprojector.
            reprojection_threshold_tokens: Token count that triggers host-context reprojection; default ``32000``.
            reprojection_margin_tokens: Optional margin applied to the reprojection threshold.
            progress_guard_config: Optional policy that bounds repetitive or unproductive Agent loops.
            progress_signal_source: Optional host source that supplies progress signals to that policy.
            iteration_extension: Optional host-owned correction allowance after
                ordinary work rounds. Its owner restricts tools during extra rounds;
                the runner retains the total ceiling and checkpoint counter.

        Returns:
            ``None``. The configured model gateway, context manager, ToolRuntime,
            hooks, and AgentRunner are available on the initialized instance.

        Raises:
            ValueError: If both client arguments are provided or output cap is not positive.

        Example:
            ``agent = ReactAgent("Extract facts from ch.00012.", capabilities, profile, model="gpt-4o-mini", world_id="W0")``.
        """
        if llm is not None and model_gateway is not None:
            raise ValueError("pass either llm or model_gateway, not both")
        # ToolRuntime is the enforcement boundary.  The model-facing tool list
        # is only a projection of this runtime and is rebuilt per iteration.
        self.profile: AgentProfile = profile
        self.tool_runtime: ToolRuntime = tool_runtime or ToolRuntime(capabilities, profile)
        model_client = model_gateway or llm or LLM(model=model)
        self.llm = model_client
        self.model_gateway: ModelGateway = ensure_model_gateway(model_client, model=model)
        self.max_iterations = max_iterations
        self.iteration_extension = iteration_extension
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        self.max_output_tokens = max_output_tokens
        self.name = name
        self.session_id = session_id or f"{name}-session"
        self.world_id = world_id
        # This is ephemeral domain state for the current Agent instance.  It is
        # included in checkpoints by the runner when continuation requires it;
        # it is not a replacement for SessionStore persistence.
        self.state: dict[str, Any] = {}
        self.journal_anchor_turn_id: str | None = None
        self.hooks: HookRegistry = hooks or HookRegistry()
        self.last_run_usage: dict[str, int] = {
            "prompt": 0,
            "completion": 0,
            "calls": 0,
            "cache_hit": 0,
            "cache_miss": 0,
        }
        self.last_result: AgentResult | None = None
        budget_manager = ContextBudgetManager(
            token_counter=token_counter,
            model_id=self.model_gateway.model,
            max_context_tokens=max_context_tokens,
            reserved_output_tokens=reserved_output_tokens,
            safety_margin_tokens=context_safety_margin_tokens,
        )
        self.spec = AgentSpec(
            agent_id=profile.agent_id,
            name=name,
            system_prompt=system_prompt,
            profile=profile,
            model=self.model_gateway.model,
            max_iterations=max_iterations,
        )
        conversation = Conversation()
        reprojector = (
            context_reprojector_factory(conversation, self.state)
            if context_reprojector_factory is not None else None
        )
        self.cm = ContextManager(
            system_prompt,
            summarizer=summarizer,
            trigger_tokens=trigger_tokens,
            keep_recent_tokens=keep_recent_tokens,
            compress_gap_tokens=compress_gap_tokens,
            budget_manager=budget_manager,
            conversation=conversation,
            reprojector=reprojector,
            reprojection_threshold_tokens=reprojection_threshold_tokens,
            reprojection_margin_tokens=reprojection_margin_tokens,
        )
        self.skill_runtime: SkillRuntime | None = skill_runtime
        if self.skill_runtime is not None:
            self.skill_runtime.start(
                self.cm,
                self.tool_runtime,
                self.hooks,
                state_provider=lambda: self.state,
            )
        if progress_guard_config is not None:
            ProgressGuard(progress_guard_config, progress_signal_source).install(self.hooks)
        ContextMiddleware().install(self.hooks)
        self.runner: AgentRunner = AgentRunner(self)

    @property
    def msgs(self) -> list[dict[str, Any]]:
        """Expose the current provider-neutral context messages.

        Returns:
            Ordered provider-neutral message mappings from ``ContextManager``.
            For a new chapter run, the first item is the system message and the
            latest user item contains the extraction request.

        Example:
            ``messages = agent.msgs``.
        """
        return self.cm.msgs

    def _state(self, iteration: int) -> dict[str, Any]:
        """Build current domain state with the loop iteration included.

        Args:
            iteration: Current ReAct loop iteration number. Shape: ``int``; example: ``iteration=1``.

        Returns:
            Shallow copy of ``self.state`` with the current integer ``iteration``
            added. For iteration 2 and state ``{"chapter_id": "ch.00012"}``,
            the returned mapping is ``{"chapter_id": "ch.00012", "iteration": 2}``.

        Example:
            ``state = agent._state(2)``.
        """
        return {**self.state, "iteration": iteration}

    def _tool_view(self) -> ToolView:
        """Return the authoritative view for one iteration.

            Specialized hosts may keep authority in this view while presenting a
            smaller provider-native surface.

        Returns:
            The immutable ``ToolView`` snapshot used for tool authorization and
            provider presentation in this iteration.

        Example:
            ``view = agent._tool_view()``.
        """

        return self.tool_runtime.build_view()

    def _openai_tools(self, tool_view: ToolView) -> list[dict[str, Any]] | None:
        """Project the authoritative ToolView into provider tool schemas.

        Args:
            tool_view: Immutable per-iteration capability snapshot returned by
                ``_tool_view``.

        Returns:
            Provider tool-definition mappings for eligible tools, or ``None``
            when the view contains no provider-visible tools.

        Example:
            ``tools = agent._openai_tools(agent._tool_view())``.
        """
        return tool_view.openai_tools()

    async def _dispatch_tool(
        self,
        tool_view: ToolView,
        tool_call: ToolCall,
        arguments: str | dict[str, Any],
        context: ToolCallContext,
    ) -> PreparedToolCall | ToolResult:
        """Delegate a model Tool call to ToolRuntime using the captured view.

        Args:
            tool_view: Authority snapshot captured before the model request.
            tool_call: Provider-neutral tool call, such as ``ToolCall("call-search-12", "search", "{\"query\": \"ch.00012\"}")``.
            arguments: The call's JSON argument string or its decoded mapping,
                for example ``{"query": "ch.00012"}``.
            context: Runtime context carrying this invocation's run, session,
                and authorization information.

        Returns:
            ``PreparedToolCall`` when approval or execution is deferred; otherwise
            the resulting ``ToolResult``.

        Example:
            ``result = await agent._dispatch_tool(view, call, call.arguments, context)``.
        """
        return await self.tool_runtime.dispatch_for_runner(
            tool_view, tool_call.name, arguments, context
        )

    @staticmethod
    def _assistant_to_durable(message: Message) -> dict[str, Any]:
        """Serialize an assistant message into durable provider-neutral history.

        Args:
            message: Structured assistant message, including any requested tool
                calls; a search request for chapter 12 carries the call ID,
                ``"search"`` name, and serialized ``{"query": "ch.00012"}`` args.

        Returns:
            Provider-format message mapping suitable for checkpoint conversation
            storage, retaining role, content, and serialized tool calls.

        Example:
            ``stored = ReactAgent._assistant_to_durable(message)``.
        """
        return message.to_provider_dict()

    # AgentRunner consumes this named, typed boundary.  The older private
    # methods remain the subclass customization seam for now, so existing
    # MemoryAgent/MainAgent overrides continue to work during staged migration.
    def bind_run_journal(self, sink: JournalSink, seq: int) -> None:
        """Bind the Worker's injected sink before invoke or checkpoint restoration.

        The journal starts from the accepted Run sequence and stages the fresh
        host's initial layout; resume subsequently stages its restored layout.

        Args:
            sink: Restricted Worker batch port; no database handle is exposed.
            seq: Last accepted Run sequence read through that Worker port.

        Returns:
            None after replacing the standalone transcript port with RunJournal.
        """
        from agent.journal import RunJournal

        journal = RunJournal(sink, self.runner_journal_state,
            seq=seq, anchor_turn_id=self.journal_anchor_turn_id)
        journal.change("replace", self.cm.conversation.records)
        self.cm.conversation.journal = journal

    def runner_journal_state(self) -> dict[str, Any]:
        """Export owned auxiliary state without serializing handlers or hooks."""
        exporter = getattr(self.iteration_extension, "journal_state", None)
        extra = exporter() if exporter is not None else {"submission_result": None}
        return {**extra, "process_handles": sorted({handle for resource in self.tool_runtime.recovery_resources()
                                                    for handle in resource.journal_handles()})}

    def runner_restore_journal_state(self, state: Mapping[str, Any]) -> None:
        """Restore optional extension state without invoking its tools or hooks."""
        restorer = getattr(self.iteration_extension, "restore_journal_state", None)
        for resource in self.tool_runtime.recovery_resources():
            resource.restore_handles(list(state.get("process_handles", [])))
        if restorer is not None:
            restorer(state)

    def runner_state(self, iteration: int) -> dict[str, Any]:
        """Expose the named AgentRunner boundary for iteration state.

        Args:
            iteration: One-based ReAct model iteration; the first request uses
                ``1`` and a follow-up request uses ``2``.

        Returns:
            Shallow copy of the Agent state mapping with ``iteration`` set to the
            supplied value. AgentRunner places this mapping in request context.

        Example:
            If ``agent.state`` is ``{"chapter_id": "ch.00012"}``,
            ``agent.runner_state(2)`` returns
            ``{"chapter_id": "ch.00012", "iteration": 2}``.
        """
        return self._state(iteration)

    def runner_sync_context(self, iteration: int) -> None:
        """Synchronize host projections before state rendering and model hooks.

            Generic Agents have no external context projection to synchronize.

        Args:
            iteration: Current loop iteration for specialized host overrides. Shape: ``int``; example: ``iteration=1``.

        Returns:
            None; generic Agents have no external projection to synchronize.

        Example:
            For the generic chapter Agent, ``agent.runner_sync_context(1)`` returns ``None`` and leaves ``agent.cm`` unchanged because this facade has no external host projection; specialized hosts perform their projection update in this hook."""

    def runner_tool_view(self) -> ToolView:
        """Expose the current authoritative runtime view to AgentRunner.

        Returns:
            Immutable ``ToolView`` built from the current runtime capabilities.

            Immutable ToolView built from current runtime capabilities.

        Example:
            ``view = agent.runner_tool_view()``.
        """
        return self._tool_view()

    def runner_present_tools(
        self,
        tool_view: ToolView,
    ) -> list[dict[str, Any]] | None:
        """Expose provider tool schemas for one captured ToolView.

        Args:
            tool_view: Per-iteration immutable tool-eligibility snapshot returned by ``runner_tool_view``.

        Returns:
            Provider tool-schema mappings for eligible tools, or ``None`` when the view has no provider-visible tools.

            OpenAI-compatible tool schema list, or ``None`` if empty.

        Example:
            ``schemas = agent.runner_present_tools(view)``.
        """
        return self._openai_tools(tool_view)

    async def runner_dispatch_tool(
        self,
        tool_view: ToolView,
        tool_call: ToolCall,
        arguments: str | dict[str, Any],
        context: ToolCallContext,
    ) -> PreparedToolCall | ToolResult:
        """Dispatch a Tool call through the runtime under its captured view.

        Args:
            tool_view: Per-iteration view used to authorize the call.
            tool_call: Structured call carrying its provider call ID, tool name, and arguments.
            arguments: JSON string or decoded mapping; a chapter search can use ``{"query": "ch.00012"}``.
            context: Tool runtime execution context carrying the run, session, and authorization identities.

        Returns:
            ``PreparedToolCall`` requiring a later execute step, or the completed ``ToolResult``.

            PreparedToolCall requiring a later execute step, or a ToolResult.

        Example:
            ``result = await agent.runner_dispatch_tool(view, call, call.arguments, context)``.
        """
        return await self._dispatch_tool(tool_view, tool_call, arguments, context)

    def runner_serialize_assistant(self, message: Message) -> dict[str, Any]:
        """Serialize an assistant turn for durable conversation storage.

        Args:
            message: Normalized assistant ``Message``; tool calls include their
                provider-neutral IDs, names, and argument mappings.

        Returns:
            Provider-neutral dictionary containing assistant role and content,
            plus serialized tool calls when requested. The runner stores this in
            the continuation transcript.

        Example:
            A returned chapter search call is serialized with its call ID and
            ``search`` arguments so resumed conversation retains the same pairing.
        """
        return self._assistant_to_durable(message)

    def runner_log_tail(
        self,
        invoke_messages: list[dict[str, Any]],
        iteration: int,
    ) -> None:
        """Emit the debug log for the final state message in a model request.

        Args:
            invoke_messages: Ordered provider request mappings; the last item must
            be the state-bearing user message.
            iteration: Current loop iteration number. Shape: ``int``; example: ``iteration=1``.

        Returns:
            None; prints a concise context-window diagnostic.

        Example:
            ``agent.runner_log_tail(messages, 2)``.
        """
        self._log_tail(invoke_messages, iteration)

    def runner_log_usage(
        self,
        response: ModelResponse,
        iteration: int,
    ) -> None:
        """Emit provider usage counters for a model response.

        Args:
            response: Model response carrying optional provider usage data.
            iteration: Current loop iteration number. Shape: ``int``; example: ``iteration=1``.

        Returns:
            None; prints token counts, using unknown values when absent.

        Example:
            ``agent.runner_log_usage(response, 2)``.
        """
        self._log_usage(response, iteration)

    def create_invocation(
        self,
        user_msg: str,
        *,
        invocation_id: str | None = None,
        mode: str = "run",
        metadata: Mapping[str, Any] | None = None,
    ) -> AgentInvocation:
        """Build a session-bound invocation for this Agent.

        Args:
            user_msg: User text, such as ``"Extract entities and events from ch.00012."``.
            invocation_id: Optional stable ID; defaults to a generated UUID hex string. Shape: ``str | None``; example: ``invocation_id=None``.
            mode: Invocation mode string; defaults to ``"run"``; extraction callers may set ``"extract"``.
            metadata: Optional host-owned mapping with run and routing information. Shape: ``Mapping[str, Any] | None``; example: ``metadata=None``.

        Returns:
            ``AgentInvocation`` containing the user message and this Agent's session ID.

            AgentInvocation containing a user Message and this Agent's session ID.

        Example:
            ``invocation = agent.create_invocation("hello", mode="execute")``.
        """

        return AgentInvocation(
            invocation_id=invocation_id or uuid4().hex,
            session_id=self.session_id,
            message=Message("user", user_msg),
            mode=mode,
            metadata=metadata or {},
        )

    async def invoke(
        self,
        invocation: AgentInvocation,
        verbose: bool = True,
    ) -> AgentResult:
        """Execute one provider-neutral invocation and return its structured result.

        Args:
            invocation: AgentInvocation whose session ID must match this Agent;
                a chapter request carries its prompt, run mode, and metadata.
            verbose: Whether the runner emits progress logging; defaults true. Shape: ``bool``; example: ``verbose=True``.

        Returns:
            ``AgentResult`` with terminal or suspended status and structured output; extraction completion includes its reported changes.

            AgentResult with terminal or suspended status and structured output.

        Raises:
            TypeError: If input is not an ``AgentInvocation``.
            ValueError: If its session ID belongs to another Agent session.

        Example:
            ``invocation = AgentInvocation("invoke-ch12", agent.session_id, Message("user", "Extract facts from ch.00012."), mode="extract", metadata={"chapter_id": "ch.00012"})``
            followed by ``result = await agent.invoke(invocation, verbose=False)``
            returns an ``AgentResult``; a completed extraction exposes its
            reported changes in ``result.output``.
        """

        # Validate the session before entering AgentRunner so a checkpoint from
        # another conversational owner cannot be resumed through this facade.
        if not isinstance(invocation, AgentInvocation):
            raise TypeError("invoke() requires AgentInvocation")
        if invocation.session_id != self.session_id:
            raise ValueError("AgentInvocation session_id does not match this Agent session")
        return await self.runner.run(invocation, verbose=verbose)

    async def recover(self, snapshot, *, verbose: bool = True) -> AgentResult:
        """Continue a materialized journal position without replaying a decision."""
        from agent.runner import AgentRunner
        return await AgentRunner(self).recover(snapshot, verbose=verbose)

    async def resume(
        self,
        checkpoint: RunCheckpoint | Mapping[str, Any],
        decision: SuspensionDecision | Mapping[str, Any],
        *,
        verbose: bool = True,
    ) -> AgentResult:
        """Resume the same suspended run from a durable, version-bound checkpoint.

        Args:
            checkpoint: Suspended run checkpoint, as ``RunCheckpoint`` or its serialized mapping.
            decision: Resume decision bound to that checkpoint, as ``SuspensionDecision`` or its serialized mapping.
            verbose: Whether to emit progress logging; defaults true. Shape: ``bool``; example: ``verbose=True``.

        Returns:
            ``AgentResult`` with terminal or suspended status and structured output; extraction completion includes its reported changes.

            AgentResult for the resumed run, possibly suspended again.

        Example:
            ``result = await agent.resume(checkpoint, decision)``.
        """

        return await self.runner.resume(checkpoint, decision, verbose=verbose)

    def _log_tail(
        self,
        invoke_messages: list[dict[str, Any]],
        iteration: int,
    ) -> None:
        """Print the request tail invariant and current context size.

        Args:
            invoke_messages: Ordered request message mappings; last must be a user
            message containing the ``<state>`` projection.
            iteration: Current loop iteration number. Shape: ``int``; example: ``iteration=1``.

        Returns:
            None; writes a diagnostic line to stdout.

        Raises:
            AssertionError: If the final request message does not contain the state.

        Example:
            ``agent._log_tail(messages, 2)``.
        """
        tail = invoke_messages[-1]
        ok = tail["role"] == "user" and "<state>" in tail["content"]
        assert ok, "invariant broken: <state> must be the trailing message"
        print(
            f"[iter {iteration}] window={len(self.cm.msgs)} msgs | "
            f"summary={len(self.cm.summary)}c | tail=<state>: OK"
        )

    @staticmethod
    def _log_usage(response: ModelResponse, iteration: int) -> None:
        """Print token usage reported for one model response.

        Args:
            response: Structured model response carrying optional usage data.
            iteration: Current loop iteration number. Shape: ``int``; example: ``iteration=1``.

        Returns:
            None; emits one diagnostic line to stdout.

        Example:
            ``ReactAgent._log_usage(response, 2)``.
        """
        usage = response.usage.to_dict() if response.usage else {}
        print(
            f"[iter {iteration}] usage prompt={usage.get('prompt_tokens')} "
            f"cache_hit={usage.get('cache_hit_tokens')} "
            f"cache_miss={usage.get('cache_miss_tokens')} "
            f"completion={usage.get('completion_tokens')}"
        )
