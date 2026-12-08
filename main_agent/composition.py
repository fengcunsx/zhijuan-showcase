"""Trusted composition root for one scoped conversational MainAgent runtime.

Since the phase-6 cutover the one production path is ``durable_control``:
this module delegates to :func:`main_agent.durable_v2.composition.create_v2_main_agent_runtime`,
which classifies the workspace database before anything writes to it, acquires
this process's durable host and composes the turn layer over it. There is no
second durable assembly.
"""
from __future__ import annotations

from main_agent.durable_v2.composition import create_v2_main_agent_runtime
from main_agent.runtime import TurnCoordinator
from main_agent.runtime_config import MainAgentRuntimeConfig, RuntimeProviders


def create_main_agent_runtime(
    config: MainAgentRuntimeConfig,
    providers: RuntimeProviders,
) -> TurnCoordinator:
    """Compose the production TurnCoordinator for one workspace on the durable control plane.

    Args:
        config: MainAgent runtime configuration, including the workspace and session/database location.
        providers: Runtime dependencies and process-rebuild manifest required by durable Worker processes.

    Returns:
        A ``TurnCoordinator`` backed by the phase-6 durable-control runtime. Call ``aclose()`` when the workspace runtime is no longer needed so the durable host can drain and close.

    Raises:
        WorkspaceDatabaseRefused: The workspace database is legacy, session-only, partial, or unknown; refusal happens before any write.
        ValueError: The provider set has no manifest describing how Worker processes rebuild runtime dependencies.

    Example:
        Application startup passes the workspace's ``MainAgentRuntimeConfig`` and manifest-bearing ``RuntimeProviders`` to ``create_main_agent_runtime``; the returned coordinator handles chapter turns and is closed with ``await coordinator.aclose()`` at shutdown."""
    return create_v2_main_agent_runtime(config, providers)


__all__ = ["create_main_agent_runtime"]
