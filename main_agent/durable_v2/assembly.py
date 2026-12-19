"""The MainAgent application graph, built the same way in the host process and in every Worker.

A Worker process rebuilds what an attempt runs from the application context and
the provider manifest (ruling Q18); the host process builds the same graph to
coordinate turns. This module is that graph — tool platforms, Agent factories,
the SubAgent definitions and factory, the Agent run coordinator, the service
router — and nothing durable: it neither creates Runs nor knows how they
execute. SubAgent control reaches it through a port bound after the durable
gateway exists.

Nothing here is bound to one session (ruling Q19): the tool platform, the
TaskBrief provider and the SubAgent control port are all made for the session a
call names.
"""

from __future__ import annotations

from agent.user_question import USER_QUESTION_TOOL

from main_agent.novel_commit_composition import compose_novel_commits
from main_agent.novel_commit_gate import NovelCommitGate
from main_agent.chapter_commit import CommitBindingCheck
from main_agent.chapter_commit import ChapterCommitBackend
from main_agent.chapter_sequence_composition import chapter_sequence

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable

from agent.execution import FilesystemBackend, ProcessBackend, PythonBackend, WebBackend
from main_agent.sandbox_composition import executor_from_config
from agent.subagents import SubAgentFactory, SubAgentRegistry, builtin_definitions
from agent.tools import AgentProfile
from main_agent.acceptance import AcceptanceHarness
from main_agent.agent_factory import ScopedMainAgentFactory, SessionTaskBriefProvider
from main_agent.builtin_tools import (
    ArtifactBackend,
    BuiltinToolPlatform,
    ControlContext,
    SessionControlBackend,
    SubAgentControlBackend,
)
from main_agent.context_projection import SessionContextProjector
from main_agent.domain_services import CanonicalServiceRouter
from main_agent.main_attempt import MainAgentAttemptFactory
from main_agent.persistence.continuations import AgentContinuationStore
from main_agent.run_coordinator import AgentRunCoordinator
from main_agent.tool_retry_gate import ToolRetryGate
from durable_control.caller import RunReader
from main_agent.runtime_config import MainAgentRuntimeConfig, RuntimeProviders
from main_agent.session_store import SessionStore
from main_agent.chapter_draft import DRAFT_READS
from main_agent.chapter_submission import submitted_hard_check, chapter_submission_gate
from main_agent.chapter_submission_review import ChapterSubmissionReview
from main_agent.chapter_review_events import SoftEvidenceCheck
from main_agent.chapter_draft_backend import ChapterDraftBackend, draft_origin
from main_agent.chapter_draft_io import LocalDraftWorkspace
from main_agent.observability import AgentTraceObserver

#: The session and turn the capability ceiling is computed under; only the
#: capability ids of that platform are used, never its session.
_CEILING_CONTEXT = ControlContext(session_id="composition", turn_id="composition")


class SubAgentControlSlot:
    """The SubAgent control, bound after the durable gateway exists.

        Tool platforms are built before the gateway (the registry the gateway binds
        with is built from this very graph); a tool call only happens later, so the
        slot is filled by then.

    Example:
        The composition builds Tool platforms first, then binds the slot to
        ``V2SubAgentControl`` after creating the durable gateway.
    """

    def __init__(self) -> None:
        """Start unbound.

            Returns:
                Returns ``None``; the slot exists but has no bound session-agnostic control until ``bind`` succeeds.

                No SubAgent control is created or bound by construction.

            Example:
                ``slot = SubAgentControlSlot()``
        """
        self._control: Any = None

    def bind(self, control: Any) -> None:
        """Bind the session-agnostic control.

            Args:
                control: A :class:`~main_agent.durable_v2.subagent_control.V2SubAgentControl`. Shape: ``Any``; example: ``control=v2_subagent_control``.

            Returns:
                Returns ``None`` after binding the supplied control; a second bind is rejected by the slot invariant.

                The slot now resolves future per-session calls through this control.

            Example:
                ``slot.bind(v2_subagent_control)``
        """
        self._control = control

    def for_session(self, session_id: str) -> Any:
        """Return the control port bound to a session.

            Args:
                session_id: The session. Shape: ``str``; example: ``session_id="session-novel-17"``.

            Returns:
                Returns the port bound to ``session-novel-17``; later calls are delegated with that session identity.

                The port.

            Raises:
                RuntimeError: If nothing was bound.

            Example:
                ``port = slot.for_session(session_id="session-novel-17")``
        """
        if self._control is None:
            raise RuntimeError("the SubAgent control was not bound")
        return self._control.for_session(session_id)

    @property
    def control(self) -> Any:
        """The bound session-agnostic control.

            Returns:
                Returns the bound session-agnostic SubAgent control.

                Raises ``RuntimeError`` when the slot has not yet been bound.

            Example:
                ``control = slot.control``
        """
        if self._control is None:
            raise RuntimeError("the SubAgent control was not bound")
        return self._control


@dataclass
class MainAgentAssembly:
    """The application graph of one workspace.

        Attributes:
            store: The session store over the workspace control database. Shape: ``SessionStore``; used by ``build_assembly`` to compose the runtime for ``session-novel-17``.
            config: The runtime configuration. Shape: ``MainAgentRuntimeConfig``; used by ``build_assembly`` to compose the runtime for ``session-novel-17``.
            providers: The providers. Shape: ``RuntimeProviders``; used by ``build_assembly`` to compose the runtime for ``session-novel-17``.
            subagents: Where the SubAgent control is bound. Shape: ``SubAgentControlSlot``; used by ``build_assembly`` to compose the runtime for ``session-novel-17``.
            run_coordinator: The Agent run coordinator. Shape: ``AgentRunCoordinator``; used by ``build_assembly`` to compose the runtime for ``session-novel-17``.
            definitions: The SubAgent definitions. Shape: ``SubAgentRegistry``; used by ``build_assembly`` to compose the runtime for ``session-novel-17``.
            subagent_factory: Builds isolated SubAgents. Shape: ``SubAgentFactory``; used by ``build_assembly`` to compose the runtime for ``session-novel-17``.
            agent_factory: Builds scoped MainAgents. Shape: ``ScopedMainAgentFactory``; used by ``build_assembly`` to compose the runtime for ``session-novel-17``.
            attempt_factory: Rebuilds a MainAgent attempt from a Run. Shape: ``MainAgentAttemptFactory``; used by ``build_assembly`` to compose the runtime for ``session-novel-17``.
            service_router: Routes canonical service requests. Shape: ``CanonicalServiceRouter``; used by ``build_assembly`` to compose the runtime for ``session-novel-17``.

        Example:
            ``item = MainAgentAssembly(store=session_store, config=runtime_config, providers=runtime_providers)``

        Args:
            store: Workspace session event/state store used by the assembled runtime.
            config: Workspace paths, permissions, model, and runtime limits.
            providers: Injected model, memory, acceptance, and service ports.
            subagents: ``SubAgentControlSlot`` holding the session-agnostic child control after composition.
            run_coordinator: ``AgentRunCoordinator`` backed by the workspace continuation store.
            definitions: ``SubAgentRegistry`` of versioned, digest-bound SubAgent roles.
            subagent_factory: ``SubAgentFactory`` for building mode-scoped child Agents.
            agent_factory: ``ScopedMainAgentFactory`` for binding a Session and Turn.
            attempt_factory: ``MainAgentAttemptFactory`` for restoring a persisted Run.
            service_router: ``CanonicalServiceRouter`` over injected canonical service handlers.
            _backends: Runtime backend instances keyed by their platform
                names, such as ``filesystem``, ``process``, ``python``, and
                ``web``.
    """

    store: SessionStore
    config: MainAgentRuntimeConfig
    providers: RuntimeProviders
    subagents: SubAgentControlSlot
    run_coordinator: AgentRunCoordinator
    definitions: SubAgentRegistry
    subagent_factory: SubAgentFactory
    agent_factory: ScopedMainAgentFactory
    attempt_factory: MainAgentAttemptFactory
    service_router: CanonicalServiceRouter
    _backends: dict[str, Any]

    def task_briefs(self, session_id: str) -> Callable[[str], Any]:
        """Return the TaskBrief provider of a session.

            Args:
                session_id: The session. Shape: ``str``; example: ``session_id="session-novel-17"``.

            Returns:
                Returns a callable that loads the persisted TaskBrief for a Task ID in ``session-novel-17``.

                The provider.

            Example:
                ``task_brief_provider = assembly.task_briefs(session_id="session-novel-17")``
        """
        return SessionTaskBriefProvider(self.store, session_id)

    def submission_review(self, brief, run_id):
        """Construct the application review port for one immutable executor.

        Args:
            brief: Original scoped TaskBrief with review authority.
            run_id: Executor identity; the eventual ToolCall revalidates it.

        Returns:
            Per-attempt candidate/inspection adapter with no open resources.

        Raises:
            Exception: Session or host review configuration is unavailable.

        Transactions:
            Construction reads session state only; the port owns later writes.
        """
        state = self.store.load_state(brief.session_id)
        turn = state.session.active_turn_id
        if turn is None:
            raise ValueError('executor review requires its active parent turn')
        context = ControlContext(brief.session_id, turn)
        tasks = SessionControlBackend(self.store, context, acceptance_harness=self.acceptance_harness(),
                                      input_revision_provider=self._input_revision)
        tasks.acceptance_harness.checks['chapter.draft.soft'] = SoftEvidenceCheck(self.store, brief.session_id)
        chapter = self._chapter_backend(tasks, None, self._draft_workspace(brief.session_id))
        return ChapterSubmissionReview(self.store, chapter, brief)

    def acceptance_harness(self) -> AcceptanceHarness:
        """Return a fresh acceptance harness over the providers' checks.

            Returns:
                Returns a fresh ``AcceptanceHarness`` backed by ``providers.acceptance_checks``.

                The harness.

            Example:
                ``harness = assembly.acceptance_harness()``
        """
        return AcceptanceHarness({**dict(self.providers.acceptance_checks or {}), "chapter.draft.hard": submitted_hard_check,
                                  "chapter.commit.binding": CommitBindingCheck(self.store)})

    async def prepare_service(self, session_id: str, task_id: str, service_id: str,
                              request: dict[str, Any], *, request_digest: str) -> dict:
        """Persist a service candidate through the coordinator bound at gateway composition.

        Preparation has no domain effects. Execution remains owned by the normal
        turn-completion barrier after exact service acceptance.
        """
        return await self._backends["services"].prepare(
            session_id, task_id, service_id, request, request_digest=request_digest)

    def _input_revision(self, task: Any) -> str | None:
        """Recheck host draft sources; preserve the injected policy for other Tasks."""
        state_session = getattr(task, "session_id", None)
        if state_session and draft_origin(self.store, state_session, task.task_id) is not None:
            origin = draft_origin(self.store, state_session, task.task_id)
            assert origin is not None
            references = tuple(item["path"] for item in origin["brief"].get("draft_references", ()))
            return LocalDraftWorkspace(self._backends["root"], self._backends["filesystem"]).snapshot(references).digest
        return self.providers.input_revision(task) if self.providers.input_revision else None

    def observe_subagent(self, agent: Any, brief: Any) -> None:
        """Install metadata-only child tracing in the owning host Session stream.

        Child model/tool results never place prose or argument values in traces.
        Installation is per reconstructed Agent, before its hooks are frozen.
        """
        task = self.store.load_state(brief.session_id).tasks[brief.task_id]
        AgentTraceObserver(self.store, turn_id=task.last_touched_turn_id, task_id=brief.task_id,
                           host_session_id=brief.session_id, metadata_only=True).install(agent.hooks)

    def platform(
        self, session_id: str, turn_id: str, *, enable_background_tools: bool = True,
    ) -> BuiltinToolPlatform:
        """Return the tool platform of one session and turn.

            Args:
                session_id: The session. Shape: ``str``; example: ``session_id="session-novel-17"``.
                turn_id: The turn. Shape: ``str``; example: ``turn_id="turn-outline-50"``.
                enable_background_tools: Whether the Run was admitted with the
                    background Tool delivery and query bindings.

            Returns:
                Returns the session/turn platform after restoring worksets for active Tasks in that Session.

                The platform, with the workset of the session's active Tasks restored.

            Example:
                ``platform = assembly.platform(session_id="session-novel-17", turn_id="turn-outline-50")``
        """
        context = ControlContext(session_id, turn_id)
        platform = self._build_platform(
            SessionControlBackend(
                self.store,
                context,
                acceptance_harness=self.acceptance_harness(),
                input_revision_provider=self._input_revision,
                execution_view=lambda run_id: self.subagents.control.execution_view(session_id, run_id),
            ),
            context,
            SubAgentControlBackend(self.store, context, _LazyPort(self.subagents, session_id),
                                   approval_preview=self.providers.approval_preview),
            enable_background_tools=enable_background_tools,
        )
        capability_ids = platform.registry.capability_ids()
        active_worksets = {
            task.task_id: tuple(dict.fromkeys(
                capability
                for capability in task.required_capabilities
                if capability in capability_ids
                and capability not in platform.projection.native_capabilities
            ))[:platform.projection.max_loaded_per_task]
            for task in self.store.load_state(session_id).tasks.values()
            if task.status.value not in {"completed", "failed", "cancelled"}
        }
        platform.projection.restore_workset(active_worksets)
        return platform

    def _build_platform(
        self, session_control: Any, artifact_context: Any, subagent_control: Any,
        *, enable_background_tools: bool = True,
    ) -> BuiltinToolPlatform:
        """Run the internal ``build platform`` step.

            Args:
                session_control: ``Any`` For example: ``session_control=session_backend``. Shape: ``Any``; example: ``session_control=session_backend``.
                artifact_context: ``Any`` For example: ``artifact_context=artifact_backend``. Shape: ``Any``; example: ``artifact_context=artifact_backend``.
                subagent_control: ``Any`` For example: ``subagent_control=subagent_backend``. Shape: ``Any``; example: ``subagent_control=subagent_backend``.
                enable_background_tools: Include the new query and delivery
                    capabilities only for Runs that admit them.

            Returns:
                Returns a platform composed from the supplied control, artifact, and SubAgent backends.

                The constructed platform uses these backend objects for their matching builtin capabilities.

            Example:
                ``platform = assembly._build_platform(session_control=session_backend, artifact_context=artifact_backend, subagent_control=subagent_backend)``
        """
        memory = self.providers.memory_bindings
        if self.providers.author_workspace is not None:
            memory = (*memory, *self.providers.author_workspace.bind(
                self.store, session_control.context, self._backends['novel_gate'].require_idle,
            ))
        if self.providers.memory_edit_provider is not None and self.providers.memory_edit_novel:
            from main_agent.memory_edit import MemoryEditDispatch

            memory = (*memory, MemoryEditDispatch(
                self.store, session_control.context, subagent_control,
                self.providers.memory_edit_novel, self.providers.memory_edit_provider.list_worlds,
            ).binding())
        workspace = self._draft_workspace(session_control.context.session_id)
        session_control.acceptance_harness.checks["chapter.draft.soft"] = SoftEvidenceCheck(self.store, session_control.context.session_id)
        chapter = self._chapter_backend(session_control, subagent_control, workspace)
        commit = ChapterCommitBackend(self.store, session_control, self, workspace)
        novel = self._backends.get('novel_commits')
        commit_binding = novel.binding(session_control.context) if novel else commit.binding()
        if novel:
            memory = (*memory, novel.status_binding())
        subagent_control.candidate_projection = chapter.inspect_candidate
        return BuiltinToolPlatform(
            filesystem=self._backends["filesystem"],
            process=self._backends["process"],
            python=self._backends["python"],
            web=self._backends["web"],
            artifacts=ArtifactBackend(self._backends["root"], store=self.store, context=artifact_context),
            session_control=session_control,
            subagent_control=subagent_control,
            enable_background_tools=enable_background_tools,
            permission_mode=self.config.permission_mode,
            max_loaded_per_task=self.config.max_loaded_per_task,
            tool_projection_threshold_tokens=self.config.tool_projection_threshold_tokens,
            tool_projection_margin_tokens=self.config.tool_projection_margin_tokens,
            extra_bindings=(*memory, chapter.binding(), chapter.restart_binding(), commit_binding),
            binding_guard=self._backends['novel_gate'].wrap,
            extra_default_capabilities=(*tuple(binding.capability_id for binding in memory), "chapter.draft.start", "chapter.draft.restart", "chapter.commit.request", USER_QUESTION_TOOL),
        )

    def _chapter_backend(self, session_control, subagent_control, workspace):
        world_reader = next((binding.handler for binding in self.providers.memory_bindings
                             if binding.capability_id == "memory.graph.worlds.list"), None)
        return ChapterDraftBackend(
            self.store, session_control, subagent_control, workspace, DRAFT_READS,
            self.providers.draft_sanitize or (lambda text: text), self.config.permission_mode,
            ArtifactBackend(self._backends["root"], store=self.store,
                            context=lambda: replace(session_control.context, actor="chapter-draft-host")),
            reviewer=self.providers.draft_reviewer(workspace) if self.providers.draft_reviewer else None,
            list_memory_worlds=world_reader,
        )

    def _draft_workspace(self, session_id: str) -> LocalDraftWorkspace:
        """Bind journal reads at the composition boundary; no external graph access."""
        root = self._backends['root']
        def novel_id() -> str:
            value = self.store.load_state(session_id).session.novel_id
            if not value:
                raise ValueError('chapter writing requires a novel-scoped session')
            return value
        return LocalDraftWorkspace(root, self._backends['filesystem'],
            chapter_sequence(root, novel_id))


class _LazyPort:
    """Resolve the current session control port at call time."""

    def __init__(self, slot: SubAgentControlSlot, session_id: str) -> None:
        """Initialize instance state and validate constructor inputs.

            Args:
                slot: ``SubAgentControlSlot`` For example: ``slot=subagent_slot``. Shape: ``SubAgentControlSlot``; example: ``slot=subagent_slot``.
                session_id: ``str`` For example: ``session_id="session-novel-17"``. Shape: ``str``; example: ``session_id="session-novel-17"``.

            Returns:
                Returns ``None`` after storing the slot and session ID on this proxy.

                Stores the supplied slot and session ID; binding still occurs through ``SubAgentControlSlot.bind``.

            Example:
                ``proxy = _LazyPort(subagent_slot, "session-novel-17")``
        """
        self._slot = slot
        self._session_id = session_id

    def _port(self) -> Any:
        """Run the internal ``port`` step.

            Returns:
                Returns the bound control port for this proxy's session.

                Raises ``RuntimeError`` when the shared slot has not been bound.

            Example:
                ``control = proxy._port()``
        """
        return self._slot.for_session(self._session_id)

    async def dispatch(self, attachment):
        """Submit one scoped, transactional dispatch through the bound caller."""
        return await self._port().spawn(task_id=attachment.task_id, definition_id=attachment.definition_id,
            parent_agent_run_id=attachment.parent_id, dispatch=attachment)

    async def spawn(self, **values: Any) -> dict:
        """Forward to the bound port.

            Args:
                values: ``Any`` Shape: ``Any``; example: ``task_id="task-outline-50", definition_id="outline-check"``.

            Returns:
                Returns the child-run envelope produced by the bound port, including its ``agent_run_id`` and status.

                The proxy forwards the call with ``session-novel-17`` and does not alter the envelope.

            Example:
                ``run = await proxy.spawn(task_id="task-outline-50", definition_id="outline-check")``
        """
        return await self._port().spawn(**values)

    async def send(self, *, agent_run_id: str, message: str) -> dict:
        """Forward to the bound port.

            Args:
                agent_run_id: ``str`` Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.
                message: ``str`` Shape: ``str``; example: ``message="Check whether the chapter-50 outline preserves the brass-key reveal."``.

            Returns:
                Returns the bound port's JSON-compatible send receipt unchanged.

                The proxy supplies ``session-novel-17`` as the session scope.

            Example:
                ``receipt = await proxy.send(agent_run_id="run-outline-check-1", message="Check whether the chapter-50 outline preserves the brass-key reveal.")``
        """
        return await self._port().send(agent_run_id=agent_run_id, message=message)

    async def wait(self, *, agent_run_id: str, timeout_ms: int) -> dict:
        """Forward to the bound port.

            Args:
                agent_run_id: ``str`` Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.
                timeout_ms: ``int`` Shape: ``int``; example: ``timeout_ms=5000``.

            Returns:
                Returns the bound port's wait outcome unchanged, including its completion or timeout status.

                The proxy supplies ``session-novel-17`` as the session scope.

            Example:
                ``outcome = await proxy.wait(agent_run_id="run-outline-check-1", timeout_ms=5000)``
        """
        return await self._port().wait(agent_run_id=agent_run_id, timeout_ms=timeout_ms)

    async def stop(self, *, agent_run_id: str) -> dict:
        """Forward to the bound port.

            Args:
                agent_run_id: ``str`` Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.

            Returns:
                Returns the bound port's stop outcome unchanged.

                The proxy supplies ``session-novel-17`` as the session scope.

            Example:
                ``outcome = await proxy.stop(agent_run_id="run-outline-check-1")``
        """
        return await self._port().stop(agent_run_id=agent_run_id)

    async def result(self, *, agent_run_id: str) -> dict:
        """Forward to the bound port.

            Args:
                agent_run_id: ``str`` Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.

            Returns:
                Returns the bound port's result envelope unchanged.

                The proxy supplies ``session-novel-17`` as the session scope.

            Example:
                ``outcome = await proxy.result(agent_run_id="run-outline-check-1")``
        """
        return await self._port().result(agent_run_id=agent_run_id)

    async def run_result(
        self, *, agent_run_id: str, requester_run_id: str
    ) -> dict:
        """Forward a unified direct-child result through the session slot."""
        return await self._port().run_result(
            agent_run_id=agent_run_id,
            requester_run_id=requester_run_id,
        )

    def pending_approval_identity(self, agent_run_id: str) -> dict | None:
        """Forward to the bound port.

            Args:
                agent_run_id: ``str`` Shape: ``str``; example: ``agent_run_id="run-outline-check-1"``.

            Returns:
                Returns the pending approval identity mapping for the child run, or ``None`` when it has no pending approval.

                When present, the identity is the bound port's persisted approval correlation record.

            Example:
                ``identity = proxy.pending_approval_identity(agent_run_id="run-outline-check-1")``
        """
        return self._port().pending_approval_identity(agent_run_id)


def build_assembly(
    store: SessionStore, config: MainAgentRuntimeConfig, providers: RuntimeProviders
) -> MainAgentAssembly:
    """Build the application graph of a workspace.

        Args:
            store: The session store over the workspace control database. Shape: ``SessionStore``; example: ``store=session_store``.
            config: The runtime configuration. Shape: ``MainAgentRuntimeConfig``; example: ``config=runtime_config``.
            providers: The providers. Shape: ``RuntimeProviders``; example: ``providers=runtime_providers``.

        Returns:
            Returns a ``MainAgentAssembly`` whose SubAgent slot remains unbound until the child factory is composed below.

            The assembly; its SubAgent control slot is still unbound.

        Example:
            ``result = build_assembly(store=session_store, config=runtime_config, providers=runtime_providers)``
    """
    root = Path(config.workspace_root).resolve()
    sandbox = executor_from_config(config)
    backends: dict[str, Any] = {
        "root": root,
        "filesystem": FilesystemBackend(root, write_roots=config.write_roots,
                                        excluded_read_roots=(root / ".novelagi",)),
        "process": ProcessBackend(root, allowed_commands=config.allowed_commands, sandbox=sandbox, write_roots=config.write_roots),
        "python": PythonBackend(workspace_root=root, sandbox=sandbox),
        "web": WebBackend(providers.web, allowed_domains=config.allowed_web_domains),
    }
    slot = SubAgentControlSlot()
    continuations = AgentContinuationStore(store)
    run_coordinator = AgentRunCoordinator(
        continuations, retry_gate=ToolRetryGate(continuations.effects, RunReader(store.database)),
    )
    services = dict(providers.canonical_services or {})
    if providers.chapter_commit_factory is not None:
        services["chapter.commit"] = providers.chapter_commit_factory(store, config.chapter_commit_timeout_seconds)
    service_router = CanonicalServiceRouter(services)
    novel, query, adapter = compose_novel_commits(root, store, config, providers)
    backends.update(novel_commits=novel, novel_query=query, novel_adapter=adapter)
    gate = NovelCommitGate(root, query)
    backends['novel_gate'] = gate
    backends['filesystem'].read_guard = gate
    assembly = MainAgentAssembly(
        store=store,
        config=config,
        providers=providers,
        subagents=slot,
        run_coordinator=run_coordinator,
        definitions=SubAgentRegistry(()),
        subagent_factory=None,  # type: ignore[arg-type]  # set below
        agent_factory=None,  # type: ignore[arg-type]  # set below
        attempt_factory=None,  # type: ignore[arg-type]  # set below
        service_router=service_router,
        _backends=backends,
    )
    # Build the parent capability ceiling before constructing delegated runtimes.
    ceiling_platform = assembly._build_platform(
        SessionControlBackend(
            store,
            _CEILING_CONTEXT,
            acceptance_harness=assembly.acceptance_harness(),
            input_revision_provider=assembly._input_revision,
        ),
        _CEILING_CONTEXT,
        SubAgentControlBackend(store, _CEILING_CONTEXT, _LazyPort(slot, _CEILING_CONTEXT.session_id),
                               approval_preview=providers.approval_preview),
    )
    # Composition-injected read providers (MemoryBridge today, future read-only
    # providers later) are safe extensions of read/plan profiles. Definitions
    # still form a real ceiling: write/execute capabilities are never inferred
    # into those profiles merely because the parent registry contains them.
    injected_read = frozenset(
        binding.capability_id
        for binding in providers.memory_bindings
        if binding.policy.possible_effects <= {"read", "metadata"}
    )
    assembly.definitions = SubAgentRegistry(
        replace(definition, extensible_capabilities=definition.extensible_capabilities | injected_read)
        for definition in builtin_definitions()
    )
    parent_ceiling = AgentProfile(
        agent_id="main-agent-parent-ceiling",
        default_capabilities=frozenset(ceiling_platform.registry.capability_ids()),
        default_permission_profile=config.permission_mode,
    )
    domain_factories = {}
    if providers.memory_edit_provider is not None and providers.memory_edit_novel:
        from main_agent.memory_edit import create_memory_edit, memory_edit_definition

        definition = memory_edit_definition()
        assembly.definitions.register(definition)
        domain_factories = {
            definition.id: partial(create_memory_edit, providers.memory_edit_provider,
                                   providers.subagent_gateway, config.permission_mode),
        }
    assembly.subagent_factory = SubAgentFactory(
        ceiling_platform.registry, parent_ceiling, providers.subagent_gateway,
        submission_gate=chapter_submission_gate, submission_review=assembly.submission_review,
        domain_factories=domain_factories,
    )
    agent_factory = partial(
        ScopedMainAgentFactory,
        store=store,
        model_gateway_factory=providers.main_gateway,
        summarizer_factory=providers.summarizer,
        chapter_status=novel.model_snapshot if novel else None,
    )
    assembly.agent_factory = agent_factory(platform_factory=assembly.platform)
    assembly.attempt_factory = MainAgentAttemptFactory(
        store=store,
        agent_factory=assembly.agent_factory,
        context_projector=SessionContextProjector(),
        project_memory_projector=providers.project_memory_projector,
        memory_scope=providers.memory_scope,
        legacy_agent_factory=agent_factory(
            platform_factory=partial(assembly.platform, enable_background_tools=False),
        ),
    )
    return assembly


__all__ = ["MainAgentAssembly", "SubAgentControlSlot", "build_assembly"]
