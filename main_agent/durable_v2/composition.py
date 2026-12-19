"""The v2 composition root of the MainAgent runtime, and what a Worker rebuilds from.

Two entry points build the same application graph (``assembly.py``) and the
same trusted registry of the four Adapters:

* :func:`create_v2_main_agent_runtime` — the host process. It classifies the
  workspace database *before* anything opens it for writing (ruling D1): only a
  new database or a complete v2 database may start, and only a new one is
  written for the first time here. It then acquires this process's host for the
  database (ruling Q19), and returns a ``TurnCoordinator`` whose MainAgent and
  service executors create Runs and wait for caller boundaries, never execute.
* :func:`worker_registry` — the ``"module:factory"`` every Worker process
  rebuilds its trusted registry from, given the host's application context
  (ruling Q18). It builds the same graph from the context and the provider
  manifest; nothing is inherited from the host.

:func:`compose_turn_coordinator` is the part both the production root and the
tests' in-process host share: everything above the host.
"""

from __future__ import annotations

import importlib
from main_agent.durable_v2.registry import service_registration

import dataclasses
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any, Protocol

from control_plane.database import ControlDatabase
from durable_control.adapters.registry import TrustedRegistry
from durable_control.caller import RunReader
from durable_control.engine.context import EngineLimits
from durable_control.host import DurableHostConfig, HostLease, acquire_host
from durable_control.model.evidence import canonical_json
from durable_control.ports import Clock, SystemClock
from durable_control.schema.bootstrap import install_durable_control_schema
from main_agent.approval_continuation import SubAgentApprovalHandler
from main_agent.approval_resolution import create_approval_coordinator
from main_agent.effect_approval import JournalEffectApprovalSource
from main_agent.durable_v2.assembly import MainAgentAssembly, build_assembly
from main_agent.durable_v2.attempts import V2MainAgentAttempts, V2SubAgentAttempts, V2ToolParents
from main_agent.durable_v2.persistence.database_kind import require_startable
from main_agent.durable_v2.persistence.user_questions import read_author_questions
from main_agent.durable_v2.executors import V2MainAgentExecutor, V2ServiceExecutor
from main_agent.durable_v2.gateway import DurableGateway, gateway_for
from main_agent.durable_v2.user_questions import DurableAuthorQuestions
from main_agent.durable_v2.persistence.context import (
    ContinuationCheckpointPublisher,
    SessionContextAppender,
)
from main_agent.durable_v2.registry import V2Dependencies, build_production_registry
from main_agent.durable_v2.remote_stop_probe import RemoteStopProbeLoop
from main_agent.durable_v2.effect_decisions import decidable_effects, decide_effect
from main_agent.durable_v2.inline_effect_decisions import (
    answer_inline_effect, describe_inline_effect, inline_obligation, open_inline_effects,
)
from main_agent.persistence.effects import ToolEffectJournal
from main_agent.durable_v2.sessions import archive_session
from durable_control.caller.decisions import DecidableObligation
from durable_control.model.human_decision import DecisionResult, HumanAnswer
from main_agent.durable_v2.subagent_control import V2SubAgentControl
from main_agent.runtime import TurnCoordinator
from main_agent.runtime_config import MainAgentRuntimeConfig, ProviderManifest, RuntimeProviders
from main_agent.sandbox_composition import probe_sandbox_config, sandbox_status_from_wire
from main_agent.service_commit import CanonicalServiceCoordinator
from main_agent.session_store import SessionStore
from main_agent.persistence.agent_journal import AgentJournalPublisher
from main_agent.turn_completion import TurnCompletionService
from main_agent.turn_recovery import TurnRecoveryService

#: What Workers rebuild their registry from.
WORKER_REGISTRY_ENTRY = f"{__name__}:worker_registry"
#: Bound on a wait made inside a Worker. Commits of other processes announce
#: nothing to a Worker, so its waits end on this recheck (the phase 3-4
#: cross-process safety net), which is therefore kept short.
WORKER_WAIT_RECHECK_US = 1_000_000
#: SubAgent Runs a session may hold live at once.
MAX_LIVE_SUBAGENTS = 1


class ExecutionHost(Protocol):
    """What the turn layer needs from whatever advances the Engine.

    Example:
        ``_LeasedHost`` implements this contract by forwarding database,
        limits, serving checks, and release to the shared process host.
    """

    @property
    def database(self) -> ControlDatabase:
        """The control database handle commands and waits go through.

            Returns:
                Returns the host-managed ``ControlDatabase`` handle for Session and durable Run projections.

                The handle is shared by the Engine and Session event store on this process host.

            Example:
                ``database = host.database()``
        """
        ...

    @property
    def limits(self) -> EngineLimits:
        """The Engine limits, for the waiter's recheck bound.

            Returns:
                Returns the Engine limits selected for this process host.

                The returned limits bound scans, actions, timeouts, leases, and cancellation checks.

            Example:
                ``limits = host.limits()``
        """
        ...

    def require_serving(self) -> None:
        """Raise when nothing advances the Engine.

            Returns:
                Returns ``None`` while the host is serving; otherwise raises before a new operation is admitted.

                Does not start serving or acquire a lease.

            Example:
                ``host.require_serving()``
        """
        ...

    def release(self, *, timeout_s: float) -> bool:
        """Give the host up; the last user drains and closes it.

            Args:
                timeout_s: ``float`` Shape: ``float``; example: ``timeout_s=0.5``.

            Returns:
                Returns whether the host lease was released within ``timeout_s``.

                A false result means the host did not confirm release before the bound expired.

            Example:
                ``released = host.release(timeout_s=0.5)``
        """
        ...


class ServiceEffectsUnavailable:
    """``ServiceEffectLookup`` for services that cannot be asked about an effect.

        The canonical service router offers no lookup by idempotency key, so a
        reconciliation of a lost service execution cannot be answered by the
        service: the finding is "cannot say", which is not evidence, and the
        obligation stays open for a person.

    Example:
        When a service write loses its process after T2, this lookup raises
        ``LookupError`` so the effect remains unresolved for human reconciliation.
    """

    def lookup(self, service_id: str, idempotency_key: str) -> Mapping[str, Any] | None:
        """Refuse to answer.

        Args:
            service_id: Canonical service whose idempotency record is requested,
                e.g. ``"chapter-export"``.
            idempotency_key: Accepted idempotency key for the chapter-export
                request, such as ``"export:session-novel-17:ch.00012"``.

        Raises:
            LookupError: Always.

        Returns:
            Never returns: this composition has no service effect lookup port
            and raises ``LookupError`` for every requested key.

        Example:
            Looking up the lost ``"export:session-novel-17:ch.00012"`` request
            raises ``LookupError``; the reconciliation obligation stays open.
        """
        raise LookupError(f"service {service_id!r} cannot be asked about {idempotency_key!r}")


# --------------------------------------------------------------------------- #
# The registry, built identically in the host process and in Workers
# --------------------------------------------------------------------------- #


def build_registry(assembly: MainAgentAssembly, database: ControlDatabase) -> TrustedRegistry:
    """Build the four trusted Adapter registrations for an application graph.

    Args:
        assembly: Built application graph supplying MainAgent, SubAgent,
            service, and effect-journal dependencies.
        database: Same workspace control database used for Run-reader checks
            when reconstructing Tool parents and SubAgent lineage.

    Returns:
        TrustedRegistry with MainAgent and SubAgent checkpoint/context ports,
        Tool and Service effect targets, and the configured trusted contracts.

        Example:
        The host and each Worker call ``build_registry(assembly, database)``;
        each gets registrations built from its own process-local application graph.
    """
    reader = RunReader(database)
    main = V2MainAgentAttempts(assembly.attempt_factory)
    sub = V2SubAgentAttempts(assembly.definitions, assembly.subagent_factory, assembly.task_briefs, reader,
                           observe=assembly.observe_subagent)
    continuations = assembly.run_coordinator.store
    novel_adapter = assembly._backends.get('novel_adapter')
    extra_registrations = [service_registration(novel_adapter)] if novel_adapter else []
    # Dreaming is a host-started SERVICE Run.  The Worker reconstructs its
    # scoped ports from the same provider manifest instead of receiving a live
    # host object or a model-facing capability.
    if assembly.providers.memory_scope is not None:
        from main_agent.dreaming_production import build_dreaming
        from main_agent.dreaming_service import DreamingServiceAdapter

        novel_lifecycle = assembly._backends.get("novel_commits")
        chapter_active = getattr(novel_lifecycle, "has_active_commit", None)
        dreaming_worker = build_dreaming(
            assembly.store,
            assembly.providers,
            chapter_is_active=(lambda: bool(chapter_active())) if callable(chapter_active) else None,
        )
        extra_registrations.append(
            service_registration(DreamingServiceAdapter(
                dreaming_worker, assembly.providers.memory_scope,
            ))
        )
    return build_production_registry(
        V2Dependencies(
            agent_factory=main,
            subagent_factory=sub,
            runner=assembly.run_coordinator,
            tool_resolver=V2ToolParents(reader, main, sub),
            sessions=assembly.store,
            router=assembly.service_router,
            service_effects=ServiceEffectsUnavailable(),
            context_appender=SessionContextAppender(),
            checkpoint_publisher=ContinuationCheckpointPublisher(
                continuations,
                approval_preview=assembly.providers.approval_preview,
            ),
            journal_publisher=AgentJournalPublisher(assembly.store.event_log),
            effect_journal=continuations.effects,
            tool_retry_gate=assembly.run_coordinator.retry_gate,
        ), *tuple(extra_registrations)
    )


def bind_subagent_control(assembly: MainAgentAssembly, gateway: DurableGateway) -> V2SubAgentControl:
    """Bind the graph's SubAgent control to the durable gateway.

    Args:
        assembly: Application graph whose TaskBrief provider and control slot
            will be used for delegated chapter tasks.
        gateway: Durable gateway backed by the same host database and trusted
            registry.

    Returns:
        Bound ``V2SubAgentControl`` enforcing ``MAX_LIVE_SUBAGENTS`` and
        available through ``assembly.subagents``.

        Example:
        Once bound, the approval coordinator can route an approved delegated
        chapter task through ``assembly.subagents``.
    """
    control = V2SubAgentControl(
        gateway, assembly.definitions, assembly.task_briefs, max_concurrent=MAX_LIVE_SUBAGENTS,
        effect_approval=JournalEffectApprovalSource(assembly.run_coordinator.store.effects),
    )
    assembly.subagents.bind(control)
    assembly._backends["services"] = CanonicalServiceCoordinator(
        store=assembly.store, router=assembly.service_router,
        executor=V2ServiceExecutor(gateway, assembly.store))
    return control


# --------------------------------------------------------------------------- #
# The application context a Worker rebuilds from (ruling Q18)
# --------------------------------------------------------------------------- #


def application_context(
    database_path: Path, config: MainAgentRuntimeConfig, manifest: ProviderManifest
) -> dict[str, Any]:
    """Build the JSON-safe, non-secret context a Worker process reconstructs from.

    Args:
        database_path: Workspace control database path; it is resolved to an
            absolute path for the Worker launch configuration.
        config: Runtime settings serialized as data, including workspace root,
            session, permissions, and worker limits.
        manifest: Provider factory and serializable provider configuration used
            by the Worker to rebuild process-local providers.

    Returns:
        Mapping with ``database_path``, nested ``config``, and ``providers``
        keys. Paths are absolute strings, collection settings are JSON lists,
        and no provider implementation objects or secrets are included.

    Raises:
        ValueError: If ``config.acceptance_checks`` contains code; executable
            acceptance callbacks must be loaded from the provider manifest.

    Example:
        For ``novel-17``, the result carries the absolute control database path
        and provider factory name; an attempt to put acceptance callbacks in
        ``config`` raises before a Worker can be launched.
    """
    if config.acceptance_checks:
        raise ValueError(
            "acceptance checks are code and cannot reach a Worker through the "
            "configuration; supply them as RuntimeProviders.acceptance_checks from "
            "the provider manifest"
        )
    return {
        "database_path": str(Path(database_path).resolve()),
        "config": {
            "workspace_root": str(Path(config.workspace_root).resolve()),
            "session_id": config.session_id,
            "permission_mode": config.permission_mode,
            "allowed_web_domains": list(config.allowed_web_domains),
            "allowed_commands": list(config.allowed_commands),
            "sandbox_mode": config.sandbox_mode,
            "wsl_distro": config.wsl_distro,
            "sandbox_status": dataclasses.asdict(config.sandbox_status) if config.sandbox_status else None,
            "write_roots": [str(root) for root in config.write_roots],
            "worker_count": config.worker_count,
            "worker_bootstrap_timeout_seconds": config.worker_bootstrap_timeout_seconds,
            "chapter_commit_timeout_seconds": config.chapter_commit_timeout_seconds,
        },
        "providers": {"factory": manifest.factory, "config": dict(manifest.config)},
    }


def load_providers(manifest: Mapping[str, Any]) -> RuntimeProviders:
    """Import a provider factory from a Worker manifest and invoke it with its config.

    Args:
        manifest: Mapping containing ``factory`` as ``"module:attribute"`` and
            optional serializable ``config``. For the novel runtime, the
            factory reconstructs its model, Tool, and acceptance providers.

    Returns:
        The factory's ``RuntimeProviders`` with the parsed ``ProviderManifest``
        attached for further Worker reconstruction.

    Raises:
        KeyError: If the required ``factory`` key is absent.
        ImportError or AttributeError: If the module or named factory cannot be
            loaded.
        TypeError: If the imported callable returns something other than
            ``RuntimeProviders``.

    Example:
        A manifest naming ``"novel_runtime.providers:build"`` invokes that
        factory with the manifest config and records the same manifest on the
        returned provider bundle.
    """

    described = ProviderManifest(str(manifest["factory"]), dict(manifest.get("config") or {}))
    module, _, attribute = described.factory.partition(":")
    providers = getattr(importlib.import_module(module), attribute)(described.config)
    if not isinstance(providers, RuntimeProviders):
        raise TypeError(f"provider factory {described.factory!r} did not return RuntimeProviders")
    return dataclasses.replace(providers, manifest=described)


def worker_registry(context: Mapping[str, Any] | None = None) -> TrustedRegistry:
    """Rebuild the trusted registry through the configured Worker registry entry.

    Args:
        context: Host-supplied application context from the worker launch spec;
            when omitted, the worker runtime supplies it to the registry entry.

    Returns:
        Trusted registry reconstructed from the context's provider manifest and
        database path, with the SubAgent control bound to a gateway over this
        Worker process's database handle.

    Example:
        A Worker calls ``worker_registry(worker_context)`` at bootstrap and
        builds a registry that uses the same manifest as the host but local
        provider instances.
    """
    return worker_registry_with(context)


def worker_registry_with(
    context: Mapping[str, Any] | None,
    customize: Callable[[MainAgentAssembly], None] | None = None,
) -> TrustedRegistry:
    """Rebuild a Worker graph, optionally customizing it before registrations are made.

    Args:
        context: Host launch context containing the absolute workspace database
            path, serialized runtime settings, and provider manifest.
        customize: Optional callback applied to the reconstructed assembly
            before Adapter registrations are built; tests use it to substitute
            process-local factories.

    Returns:
        Trusted registry built from the reconstructed graph and this Worker's
        database handle.

    Raises:
        ValueError: If no host application context is supplied.

    Example:
        The Worker registry entry passes its launch context with no callback;
        a test can supply a callback that replaces the assembly's provider
        before ``build_registry`` runs.
    """
    if not context:
        raise ValueError("a Worker needs the host's application context")
    values = dict(context["config"])
    config = MainAgentRuntimeConfig(
        workspace_root=values["workspace_root"],
        session_id=values["session_id"],
        permission_mode=values["permission_mode"],
        allowed_web_domains=tuple(values["allowed_web_domains"]),
        allowed_commands=tuple(values["allowed_commands"]),
        sandbox_mode=values.get("sandbox_mode", "auto"),
        wsl_distro=values.get("wsl_distro", "Ubuntu-24.04"),
        sandbox_status=sandbox_status_from_wire(values.get("sandbox_status")),
        write_roots=tuple(values["write_roots"]),
        worker_count=int(values["worker_count"]),
        worker_bootstrap_timeout_seconds=float(values["worker_bootstrap_timeout_seconds"]),
        chapter_commit_timeout_seconds=float(values.get("chapter_commit_timeout_seconds", 600)),
    )
    providers = load_providers(context["providers"])
    store = SessionStore(context["database_path"])
    assembly = build_assembly(store, config, providers)
    if customize is not None:
        customize(assembly)
    registry = build_registry(assembly, store.database)
    gateway = gateway_for(
        store.database,
        registry=registry,
        clock=SystemClock(),
        limits=EngineLimits(max_idle_recheck_us=WORKER_WAIT_RECHECK_US),
        require_serving=_no_host_check,
        checkpoint_materializer=assembly.run_coordinator.store,
    )
    bind_subagent_control(assembly, gateway)
    novel = assembly._backends.get('novel_commits')
    if novel:
        novel.coordinator.query.runs.bind(gateway)
    return registry


def _no_host_check() -> None:
    """A Worker runs only because a host started it; waits inside it are bounded by their callers.

        Returns:
            Returns ``None`` when the host precondition holds.

            Raises the configured runtime error if execution would run without the required host lease.

        Worker waits recheck through their caller's bounded deadline; this
        adapter hook does not acquire or renew the host's serving lease.

    Example:
        When the serving host already owns its lease, ``_no_host_check()`` returns ``None``; this adapter does not acquire or renew the lease."""


# --------------------------------------------------------------------------- #
# The turn layer over a host
# --------------------------------------------------------------------------- #


def compose_turn_coordinator(
    assembly: MainAgentAssembly,
    host: ExecutionHost,
    *,
    registry: TrustedRegistry,
    clock: Clock | None = None,
) -> TurnCoordinator:
    """Compose turn services over an Engine host that owns durable Run advancement.

    Args:
        assembly: Workspace application graph containing the session store,
            service router, Agent attempts, and SubAgent bindings.
        host: Serving Engine host that owns the same control database and
            accepts durable Run commands.
        registry: Trusted registry used both by this gateway and every created
            Run.
        clock: Clock used for host waits and reconciliation timestamps; defaults
            to ``SystemClock``.

    Returns:
        TurnCoordinator that submits MainAgent and service Runs to the gateway;
        ``aclose()`` closes its waiter and releases the host lease.

        Example:
        The process composition passes its rebuilt assembly, active host, and
        production registry; the returned coordinator never runs Run handlers
        inline.
    """
    gateway = gateway_for(
        host.database,
        registry=registry,
        clock=clock or SystemClock(),
        limits=host.limits,
        require_serving=host.require_serving,
        checkpoint_materializer=assembly.run_coordinator.store,
    )
    control = bind_subagent_control(assembly, gateway)
    novel = assembly._backends.get('novel_commits')
    if novel:
        novel.coordinator.query.runs.bind(gateway)
    store = assembly.store
    main_executor = V2MainAgentExecutor(gateway, assembly.run_coordinator)
    effect_approval = JournalEffectApprovalSource(assembly.run_coordinator.store.effects)
    services = CanonicalServiceCoordinator(
        store=store,
        router=assembly.service_router,
        executor=V2ServiceExecutor(gateway, store),
    )
    approvals = create_approval_coordinator(
        store=store,
        main_executor=main_executor,
        services=services,
        continuation_handlers=(SubAgentApprovalHandler(control),),
        grant_identity_provider=assembly.providers.grant_identity,
        accepted_candidate=novel.approved if novel else None,
        effect_approval=effect_approval,
    )
    completion = TurnCompletionService(
        approval_reply=novel.approval_reply if novel else None,
        store=store, services=services,
        approval_preview=assembly.providers.approval_preview,
        effect_approval=effect_approval,
    )
    recovery = TurnRecoveryService(
        store=store,
        main_executor=main_executor,
        approvals=approvals,
        services=services,
        completion=completion,
        grant_identity_provider=assembly.providers.grant_identity,
        accepted_candidate=novel.approved if novel else None,
    )

    def close() -> None:
        """Close the gateway waiter and release the process's host lease.

        Returns:
            ``None`` after attempting bounded host-lease release.

        Example:
            ``TurnCoordinator.aclose()`` invokes this closer once during runtime
            shutdown.
        """
        gateway.waiter.close()
        host.release(timeout_s=30.0)

    coordinator = TurnCoordinator(
        store=store,
        main_executor=main_executor,
        services=services,
        approvals=approvals,
        completion=completion,
        recovery=recovery,
        archiver=lambda session_id: archive_session(store, session_id),
        effects=_HostEffectDecisions(store, host.database, clock or SystemClock()),
        closers=(close,),
        novel_commits=novel,
        run_reader=RunReader(host.database),
        user_questions=DurableAuthorQuestions(partial(read_author_questions, host.database), gateway),
    )
    # Host-started maintenance services submit through the same gateway as
    # foreground Runs.  Keep this as a host-only capability; it is not added to
    # any model ToolView or Session conversation.
    coordinator.durable_gateway = gateway
    return coordinator


class _HostEffectDecisions:
    """Expose Q23 reconciliation reads and decisions to the turn host.

    It uses the same workspace database as Session events and obtains decision
    timestamps from the injected host clock.

    Example:
        ``compose_turn_coordinator`` binds this port so the UI can list
        answerable obligations and submit a ``HumanAnswer`` for a reconciliation ID.
    """

    def __init__(self, store: SessionStore, database: ControlDatabase, clock: Clock) -> None:
        """Bind the shared Session store, control database, and timestamp source.

        Args:
            store: SessionStore whose event log appends decision events.
            database: Control database shared with the host's durable engine so
                committed decisions become visible to recovery and later turns.
            clock: Host clock used to timestamp decision evaluation.

        Returns:
            ``None``; later calls use these dependencies for Q23 operations.

        Example:
            The composition root supplies its workspace ``SessionStore``, the
            matching ``ControlDatabase``, and its ``SystemClock``.
        """
        self._store = store
        self._database = database
        self._clock = clock
        self._inline_effects = ToolEffectJournal(database)

    def decide(
        self, session_id: str, principal_id: str, reconciliation_id: str, answer: HumanAnswer
    ) -> DecisionResult:
        """Submit a human answer through the trusted, atomic decision entry.

        Args:
            session_id: Session that owns the open obligation, e.g.
                ``"session-novel-17"``.
            principal_id: Session principal submitting the answer, e.g.
                ``"author-7"``; the trusted entry checks ownership.
            reconciliation_id: Exact obligation being answered, such as
                ``"recon-ch12-write-4"``.
            answer: Typed ``HumanAnswer`` resolving or waiving that effect.

        Returns:
            ``DecisionResult`` after the submitted answer and first disposition
            are committed in one transaction. A conflict result is raised as
            ``EffectDecisionConflict`` after its event has committed.

        Example:
            ``decisions.decide("session-novel-17", "author-7", "recon-ch12-write-4", answer)``
            returns the applied disposition for the chapter-write obligation.
        """
        try:
            inline_record = self._inline_effects.get(reconciliation_id)
        except KeyError:
            inline_record = None
        if inline_record is not None and inline_record.outcome.get("agent_review") is True:
            return answer_inline_effect(
                self._inline_effects, inline_record, session_id=session_id, principal_id=principal_id,
                expected_principal=self._store.load_state(session_id).session.principal_id, answer=answer,
            )
        return decide_effect(
            self._store,
            self._database,
            session_id=session_id,
            principal_id=principal_id,
            reconciliation_id=reconciliation_id,
            answer=answer,
            now_us=self._clock.now_us(),
        )

    def decidable(self, session_id: str) -> tuple[DecidableObligation, ...]:
        """List unresolved obligations that currently accept a human answer.

        Args:
            session_id: Session whose reconciliation state is displayed, e.g.
                ``"session-novel-17"``.

        Returns:
            Tuple of current ``DecidableObligation`` records in stable order;
            an empty tuple means the Session has none eligible at the clock's
            current instant.

        Example:
            Before opening the chapter-12 reconciliation prompt, the host calls
            ``decisions.decidable("session-novel-17")`` and renders only returned
            obligations.
        """
        return (*decidable_effects(self._database, session_id, now_us=self._clock.now_us()),
                *(inline_obligation(record) for record in open_inline_effects(self._inline_effects, session_id)))

    def describe_inline(self, session_id: str):
        """Describe optional author decisions for Agent-owned inline effects."""
        return tuple(describe_inline_effect(record) for record in open_inline_effects(self._inline_effects, session_id))


class _LeasedHost:
    """Adapt a process HostLease and optional stop probe to the turn-layer host port.

    Example:
        ``compose_on_process_host`` wraps its acquired lease here so the
        TurnCoordinator can release the host and stop the remote-stop probe.
    """

    def __init__(self, lease: HostLease, probe_loop: RemoteStopProbeLoop | None = None) -> None:
        """Retain the host lease and optional remote-stop probe loop.

        Args:
            lease: Process lease acquired for this workspace's durable host.
            probe_loop: Background loop to close before releasing the lease, or
                ``None`` when no remote-stop probing is configured.

        Returns:
            ``None``; host methods subsequently delegate to the retained lease.

        Example:
            Process composition supplies the ``HostLease`` returned by
            ``host_factory`` and the probe loop it started for the same host.
        """
        self._lease = lease
        self._probe_loop = probe_loop

    @property
    def database(self) -> ControlDatabase:
        """Expose the control database owned by the underlying host.

        Returns:
            The host's ``ControlDatabase`` handle shared with session events and
            durable Run projections.

        Example:
            ``compose_turn_coordinator`` passes ``host.database`` to
            ``gateway_for`` so commands and waits use the same database.
        """
        return self._lease.host.database

    @property
    def limits(self) -> EngineLimits:
        """Expose the Engine limits configured for the underlying process host.

        Returns:
            ``EngineLimits`` used to bound gateway reads, waits, and durable
            Engine operations.

        Example:
            The Worker composition supplies a shorter recheck interval through
            these limits so its waits notice cross-process commits promptly.
        """
        return self._lease.host.config.limits

    def require_serving(self) -> None:
        """Reject gateway operations while the process host is no longer serving.

        Returns:
            ``None`` while the lease is active.

        Raises:
            The underlying host runtime error when serving has stopped.

        Example:
            ``gateway_for`` invokes this precondition before admitting a new
            command through this host.
        """
        self._lease.host.require_serving()

    def release(self, *, timeout_s: float) -> bool:
        """Run ``release`` for the surrounding workflow.

            Args:
                timeout_s: ``float`` For example: ``timeout_s=5.0``. Shape: ``float``; example: ``timeout_s=5.0``.

            Returns:
                Returns whether releasing the underlying host lease completed before the supplied timeout.

                ``bool`` value with shape ``True``; example: ``True``.

            Example:
                ``released = host.release(timeout_s=5.0)``
        """
        if self._probe_loop is not None:
            self._probe_loop.close()
        return self._lease.release(timeout_s=timeout_s)


def create_v2_main_agent_runtime(
    config: MainAgentRuntimeConfig,
    providers: RuntimeProviders,
    *,
    host_factory: Callable[[DurableHostConfig], HostLease] = acquire_host,
) -> TurnCoordinator:
    """Compose the MainAgent runtime of one workspace on ``durable_control``.

            The workspace database is classified read-only first; a database that may
            not start is refused before anything writes to it. A new database gets the
            Session schema and then the durable schema; a complete v2 database is
            verified, not rewritten.

        Args:
            config: The runtime configuration. Shape: ``MainAgentRuntimeConfig``; example: ``config=runtime_config``.
            providers: The providers; ``providers.manifest`` must name how Workers Shape: ``RuntimeProviders``; example: ``providers=runtime_providers``.
            rebuild them.
            host_factory: Acquires this process's host for the database. Shape: ``Callable[[DurableHostConfig], HostLease]``; example: ``host_factory=acquire_host``.

        Returns:
            Returns the composed ``TurnCoordinator`` bound to the database and host lease acquired for this runtime.

            The coordinator; call ``aclose()`` when done with it.

        Raises:
            WorkspaceDatabaseRefused: If the workspace database may not start;
            nothing was written to it.
            ValueError: If the providers carry no manifest, or the configuration
            carries acceptance checks.

        Example:
            ``coordinator = create_v2_main_agent_runtime(config=runtime_config, providers=runtime_providers, host_factory=acquire_host)``
    """
    path = SessionStore.workspace_database_path(config.workspace_root)
    require_startable(path)
    if providers.manifest is None:
        raise ValueError("the v2 runtime needs RuntimeProviders.manifest so Workers can rebuild them")
    config = probe_sandbox_config(config)
    store = SessionStore(path)
    assembly = build_assembly(store, config, providers)
    return compose_on_process_host(assembly, registry_entry=WORKER_REGISTRY_ENTRY, host_factory=host_factory)


def compose_on_process_host(
    assembly: MainAgentAssembly,
    *,
    registry_entry: str,
    host_factory: Callable[[DurableHostConfig], HostLease] = acquire_host,
) -> TurnCoordinator:
    """Install the durable schema if needed, acquire the process host and compose the turn layer.

            The caller has already classified the database and built the graph; the
            registry Workers rebuild from ``registry_entry`` must be the one this graph
            produces.

        Args:
            assembly: The application graph, over the workspace database. Shape: ``MainAgentAssembly``; example: ``assembly=main_assembly``.
            registry_entry: What launched Workers rebuild their registry from. Shape: ``str``; example: ``registry_entry="main_agent.durable_v2.composition:worker_registry"``.
            host_factory: Acquires this process's host for the database. Shape: ``Callable[[DurableHostConfig], HostLease]``; example: ``host_factory=acquire_host``.

        Returns:
            Returns the process-host ``TurnCoordinator`` after validating the registry entry and binding the workspace assembly.

            The coordinator; ``aclose()`` releases the host.

        Raises:
            ValueError: If the providers carry no manifest.

        Example:
            ``coordinator = compose_on_process_host(assembly=main_assembly, registry_entry="main_agent.durable_v2.composition:worker_registry", host_factory=acquire_host)``
    """
    manifest = assembly.providers.manifest
    if manifest is None:
        raise ValueError("the v2 runtime needs RuntimeProviders.manifest so Workers can rebuild them")
    path = Path(assembly.store.path)
    context = canonical_json(application_context(path, assembly.config, manifest))
    install_durable_control_schema(assembly.store.database, now_us=SystemClock().now_us())
    registry = build_registry(assembly, assembly.store.database)

    probe_loop = RemoteStopProbeLoop(
        assembly.store, assembly.store.database, registry, SystemClock(),
    )
    lease = host_factory(
        DurableHostConfig(
            database_path=path,
            registry=registry,
            registry_entry=registry_entry,
            log_directory=path.parent / "worker-logs",
            application_context_json=context,
            limits=EngineLimits(startup_us=int(assembly.config.worker_bootstrap_timeout_seconds * 1_000_000)),
            after_cycle=lambda _report: probe_loop.kick(),
        )
    )
    host = _LeasedHost(lease, probe_loop)
    try:
        probe_loop.start()
        return compose_turn_coordinator(assembly, host, registry=registry)
    except BaseException:
        host.release(timeout_s=30.0)
        raise


__all__ = [
    "ExecutionHost",
    "WORKER_REGISTRY_ENTRY",
    "application_context",
    "build_registry",
    "compose_on_process_host",
    "compose_turn_coordinator",
    "create_v2_main_agent_runtime",
    "load_providers",
    "worker_registry",
    "worker_registry_with",
]
