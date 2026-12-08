"""Builds the trusted registry of the four v2 Adapters from injected dependencies.

The production composition root builds it through
``main_agent.durable_v2.composition.build_registry``, in the host process and,
from the application context, in every Worker (ruling Q18). Tests call
:func:`build_v2_registry` with the dependencies they choose.
"""

from __future__ import annotations

from dataclasses import dataclass

from durable_control.adapters.registry import AdapterRegistration, TrustedRegistry
from durable_control.adapters.contract import RemoteStopControl
from durable_control.model.enums import CancellationCapability, RunKind
from durable_control.ports import CheckpointPublisher, ContextAppender, JournalPublisher
from main_agent.durable_v2.agent import (
    AgentAttemptFactory,
    MainAgentAdapter,
    SubAgentAdapter,
    SubAgentAttemptFactory,
    agent_effect_target,
)
from main_agent.durable_v2.service import (
    ServiceAdapter,
    ServiceEffectLookup,
    SessionStateReader,
    service_effect_target,
)
from main_agent.durable_v2.tool import ToolAdapter, ToolAgentResolver, tool_effect_target
from main_agent.durable_v2.policies import REMOTE_STOP_WINDOW_US
from main_agent.durable_v2.contracts import LEGACY_AGENT_VERSION
from main_agent.handler_cores.agent_attempt import AgentRunner
from main_agent.handler_cores.service import ServiceRouter
from main_agent.handler_cores.tool import EarlierToolEffects, EffectJournal


@dataclass(frozen=True, slots=True)
class V2Dependencies:
    """Provide the application-owned dependencies used to construct all four Adapters.

    Attributes:
        agent_factory: Reconstructs the MainAgent and invocation for a claimed
            Agent Run.
        subagent_factory: Reconstructs the isolated delegated Agent attempt.
        runner: Coordinates initial and checkpoint-resumed Agent invocations.
        tool_resolver: Resolves the Agent that owns an approved Tool binding.
        sessions: Reads current session state to revalidate accepted service
            Tasks.
        router: Routes canonical service executions.
        service_effects: Looks up effects by accepted service idempotency key
            during recovery.
        context_appender: Consumes pending notifications for MainAgent Runs.
        checkpoint_publisher: Publishes Agent suspensions to continuation
            storage.
        effect_journal: Optional host Tool-effect journal used by the Tool
            Adapter.
        journal_publisher: Shared Agent journal participant used by MainAgent
            and SubAgent Worker batch commits.

    Example:
        The production composition gathers these from ``MainAgentAssembly`` and
        the host before calling ``build_production_registry``.
    """

    agent_factory: AgentAttemptFactory
    subagent_factory: SubAgentAttemptFactory
    runner: AgentRunner
    tool_resolver: ToolAgentResolver
    sessions: SessionStateReader
    router: ServiceRouter
    service_effects: ServiceEffectLookup
    context_appender: ContextAppender
    checkpoint_publisher: CheckpointPublisher
    effect_journal: EffectJournal | None = None
    journal_publisher: JournalPublisher | None = None
    tool_retry_gate: EarlierToolEffects | None = None


def service_registration(adapter: ServiceAdapter) -> AdapterRegistration:
    """Register an application SERVICE under the fixed service-effect target.

    All trusted AdapterRegistration construction remains in this module (AD16).
    The caller supplies its authorization adapter; this function neither creates
    a Run nor weakens the production contract validation on the final registry.

    Raises:
        ValueError: The supplied adapter is not a SERVICE adapter.
    """
    if adapter.kind != RunKind.SERVICE:
        raise ValueError('expected a SERVICE adapter')
    return AdapterRegistration(adapter, effect_target=service_effect_target)


def v2_registrations(deps: V2Dependencies) -> tuple[AdapterRegistration, ...]:
    """Return six exact bindings for four Run kinds, including legacy Agents.

    Args:
        deps: Complete application dependencies for the MainAgent, SubAgent,
            Tool, and canonical Service Adapters.

    Returns:
        Current MainAgent/SubAgent v2, unchanged Tool/Service v1, then legacy
        MainAgent/SubAgent v1 with their original FORBID contract and digest.

    Example:
        ``registrations = v2_registrations(deps)`` returns entries for all four
        built-in Run kinds before optional application registrations are added.
    """
    return (
        AdapterRegistration(
            MainAgentAdapter(deps.agent_factory, deps.runner),
            effect_target=agent_effect_target,
            context_appender=deps.context_appender,
            checkpoint_publisher=deps.checkpoint_publisher,
            journal_publisher=deps.journal_publisher,
        ),
        AdapterRegistration(
            SubAgentAdapter(deps.subagent_factory, deps.runner),
            effect_target=agent_effect_target,
            context_appender=deps.context_appender,
            checkpoint_publisher=deps.checkpoint_publisher,
            journal_publisher=deps.journal_publisher,
        ),
        AdapterRegistration(
            ToolAdapter(deps.tool_resolver, deps.effect_journal, retry_gate=deps.tool_retry_gate),
            effect_target=tool_effect_target,
        ),
        AdapterRegistration(
            ServiceAdapter(deps.sessions, deps.router, deps.service_effects),
            effect_target=service_effect_target,
        ),
        AdapterRegistration(
            MainAgentAdapter(deps.agent_factory, deps.runner, adapter_version=LEGACY_AGENT_VERSION),
            effect_target=agent_effect_target, context_appender=deps.context_appender,
            checkpoint_publisher=deps.checkpoint_publisher, journal_publisher=deps.journal_publisher,
        ),
        AdapterRegistration(
            SubAgentAdapter(deps.subagent_factory, deps.runner, adapter_version=LEGACY_AGENT_VERSION),
            effect_target=agent_effect_target, checkpoint_publisher=deps.checkpoint_publisher,
            journal_publisher=deps.journal_publisher,
        ),
    )


def build_v2_registry(
    deps: V2Dependencies, *extra: AdapterRegistration
) -> TrustedRegistry:
    """Build the trusted registry of the v2 Adapters.

    Args:
        deps: Complete dependencies used for the current built-in Adapter registrations and both legacy Agent bindings.
        *extra: Additional trusted Adapter registrations, such as an explicitly
            versioned Service implementation.

    Returns:
        TrustedRegistry containing current and legacy built-in registrations followed by
        ``extra`` and configured remote-stop windows.

    Example:
        ``registry = build_v2_registry(deps)`` creates the test registry used
        by ``new_v2_host`` while preserving the trusted built-in contracts.
    """
    return TrustedRegistry(
        (*v2_registrations(deps), *extra), remote_stop_windows=REMOTE_STOP_WINDOW_US
    )


class ProductionContractRefused(ValueError):
    """A registration asks for a capability the production assembly does not support.

    Example:
        ``build_production_registry`` raises this when an extra Adapter declares
        remote cancellation without implementing ``RemoteStopControl``.
    """


#: Q24's trusted probe and finite terminal exit permit both remote capabilities.
REFUSED_CANCELLATION: frozenset[CancellationCapability] = frozenset()


def refuse_unsupported_contracts(registrations: tuple[AdapterRegistration, ...]) -> None:
    """Refuse any registration the production assembly may not bind.

    Args:
        registrations: Complete ordered candidate registrations, including the
            current and legacy built-ins and any application-provided additions.

    Raises:
        ProductionContractRefused: If a contract uses a refused capability.

    Returns:
        ``None`` when each remote-cancellation registration implements the
        required stop-control protocol.

    Example:
        A registered remote-confirmable Service without ``RemoteStopControl``
        raises ``ProductionContractRefused`` before the trusted registry is
        built.
    """
    for registration in registrations:
        adapter = registration.adapter
        if adapter.contract.cancellation in {
            CancellationCapability.REMOTE_CONFIRMABLE,
            CancellationCapability.BEST_EFFORT,
        } and not isinstance(adapter, RemoteStopControl):
            raise ProductionContractRefused(
                f"{adapter.kind}/{adapter.adapter_id}@{adapter.adapter_version} is "
                f"{adapter.contract.cancellation} without RemoteStopControl"
            )


def build_production_registry(
    deps: V2Dependencies, *extra: AdapterRegistration
) -> TrustedRegistry:
    """Build the registry the production composition root binds Runs through.

    Args:
        deps: Application-owned dependencies for the built-in Adapter set.
        *extra: Optional additional Adapter registrations that must satisfy
            production cancellation requirements.

    Returns:
        Production TrustedRegistry containing the built-in registrations and
        additions after the unsupported-contract check passes.

    Raises:
        ProductionContractRefused: If a remote registration lacks stop control.

    Example:
        The composition root calls ``build_production_registry(deps)`` before
        binding Run creation to the host; an unsupported remote contract raises
        before any Run can be created.
    """
    registrations = (*v2_registrations(deps), *extra)
    refuse_unsupported_contracts(registrations)
    return TrustedRegistry(registrations, remote_stop_windows=REMOTE_STOP_WINDOW_US)
