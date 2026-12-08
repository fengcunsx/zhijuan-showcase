"""Typed configuration and provider dependencies for runtime composition."""

from __future__ import annotations
from main_agent.chapter_review import ChapterReviewerFactory

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Protocol, Sequence

from agent.subagents import TaskBrief
from agent.execution.sandbox.contracts import SandboxStatus
from agent.tools import ToolBinding
from main_agent.approval_preview import ApprovalPreviewPort
from main_agent.chapter_draft_backend import DraftEvents
from main_agent.chapter_commit_effect import ChapterExecution
from main_agent.commit_dependencies import CommitDependencyProbe

if TYPE_CHECKING:
    from graphMemory.models.correction_records import MemoryEditRequest
    from main_agent.author_workspace import AuthorWorkspace


class CanonicalChapterCommit(Protocol):
    """Exact service effect port, reached only after canonical acceptance."""

    async def __call__(self, request: Mapping[str, Any], *, idempotency_key: str) -> dict: ...


class ChapterCommitFactory(Protocol):
    """Build the effect handler after workspace control storage is classified."""

    def __call__(self, store: DraftEvents, timeout: float) -> CanonicalChapterCommit: ...


class MemoryEditProvider(Protocol):
    """Supply the novel's readable directory and reconstruct the child's ports."""

    def list_worlds(self) -> Sequence[Mapping[str, Any]]: ...

    def __call__(self, request: MemoryEditRequest) -> tuple[Any, Any, Any]: ...


@dataclass(frozen=True)
class MainAgentRuntimeConfig:
    """Immutable scalar and collection settings for one MainAgent runtime.

    Worker count bounds shared process-isolated capacity. Startup timeout bounds
    claim-to-READY; tool limits bound deferred contracts and trigger host-owned
    context rebuilding independently of summarization.

    Args:
        workspace_root: Filesystem root used by the runtime's workspace tools.
        session_id: Session ID used by in-process composition.
        permission_mode: Default tool permission mode; defaults to ``"ask"``.
        allowed_web_domains: Exact web host allowlist; empty means no configured
            allowed hosts.
        allowed_commands: Command allowlist passed to the process backend.
        sandbox_mode: ``auto`` probes at host composition; ``off`` retains the
            restricted legacy execution path without probing.
        wsl_distro: Windows sandbox distribution; defaults to Ubuntu-24.04.
        sandbox_status: Internal immutable host probe result serialized to Workers;
            absent contexts remain restricted and Workers never probe themselves.
        write_roots: Roots that filesystem tools may write.
        acceptance_checks: Optional deterministic candidate check mapping.
        worker_count: Positive shared Worker limit; defaults to 8.
        worker_bootstrap_timeout_seconds: Positive startup bound; defaults to 10.
        max_loaded_per_task: Positive per-task deferred contract bound; defaults to 16.
        tool_projection_threshold_tokens: Positive token threshold for host rebuild;
            defaults to 32000.
        tool_projection_margin_tokens: Optional nonnegative rebuild margin.
        chapter_commit_timeout_seconds: Canonical chapter execution timeout;
            defaults to 600 and must be at least twice the observed 139 seconds.

    Example:
        The chapter-writing runtime for workspace ``tcjbf`` uses
        ``MainAgentRuntimeConfig(workspace_root=Path("story/tcjbf"), session_id="session-novel-17", allowed_web_domains=("docs.python.org",), worker_count=4)``; other settings retain their defaults.
    """

    workspace_root: str | Path
    session_id: str
    permission_mode: str = "ask"
    allowed_web_domains: tuple[str, ...] = ()
    allowed_commands: tuple[str, ...] = ()
    sandbox_mode: str = "auto"
    wsl_distro: str = "Ubuntu-24.04"
    sandbox_status: SandboxStatus | None = None
    write_roots: tuple[str | Path, ...] = ()
    acceptance_checks: Mapping[str, Any] | None = None
    worker_count: int = 8
    worker_bootstrap_timeout_seconds: float = 10.0
    max_loaded_per_task: int = 16
    tool_projection_threshold_tokens: int = 32_000
    tool_projection_margin_tokens: int | None = None
    chapter_commit_timeout_seconds: float = 600.0

    def __post_init__(self) -> None:
        """Reject invalid Worker and tool-context limits at construction time.

        Returns:
            ``None`` when configured capacities, timeouts, and projection thresholds
            satisfy their invariants.

        Raises:
            ValueError: If a required limit is not positive or the optional
                projection margin is negative. Validation precedes composition.

        Example:
            Constructing a chapter runtime with ``worker_count=0`` raises
            ``ValueError`` before any Worker starts; a positive count passes.
        """

        if self.sandbox_mode not in {"auto", "off"}:
            raise ValueError("sandbox_mode must be auto or off")
        if not self.wsl_distro or "\x00" in self.wsl_distro:
            raise ValueError("invalid WSL distribution")
        if self.worker_count <= 0:
            raise ValueError("worker_count must be positive")
        if not 278 <= self.chapter_commit_timeout_seconds < float("inf"):
            raise ValueError("chapter_commit_timeout_seconds must be finite and at least 278")
        if min(self.max_loaded_per_task, self.tool_projection_threshold_tokens) <= 0:
            raise ValueError("tool context limits must be positive")
        if self.tool_projection_margin_tokens is not None and self.tool_projection_margin_tokens < 0:
            raise ValueError("tool projection margin must be non-negative")
        if self.worker_bootstrap_timeout_seconds <= 0:
            raise ValueError("worker_bootstrap_timeout_seconds must be positive")


@dataclass(frozen=True)
class ProviderManifest:
    """Describe how an isolated Worker reconstructs host-owned providers.

    A Worker imports ``factory`` and calls it with ``config`` to build equivalent
    ``RuntimeProviders``. Configuration must be JSON-serializable and contain no
    secrets; credentials come from the Worker environment.

    Args:
        factory: Import reference in ``"package.module:callable"`` form.
        config: Nonsecret JSON settings passed to the factory; defaults to an empty
            mapping.

    Example:
        ``ProviderManifest(factory="novel_runtime.providers:build", config={"workspace": "story/tcjbf"})``
        tells the Worker to call ``build(config)`` from that module.
    """

    factory: str
    config: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the import reference before a Worker launch specification is serialized.

        Returns:
            ``None`` when ``factory`` contains a non-empty module and attribute
            separated by ``":"``.

        Raises:
            ValueError: If the factory reference is missing either side of the
                separator.

        Example:
            ``"novel_runtime.providers:build"`` passes validation; omitting the
            callable after the colon is rejected before Worker launch.
        """
        module, sep, attribute = self.factory.partition(":")
        if not sep or not module or not attribute:
            raise ValueError(f"provider factory {self.factory!r} is not 'module:callable'")


@dataclass(frozen=True)
class RuntimeProviders:
    """Hold host-owned gateways, ports, and optional services for composition.

    The durable v2 composition requires a manifest so isolated Workers can
    reconstruct providers. Acceptance checks remain executable host code and are
    kept here rather than serialized into ``MainAgentRuntimeConfig``.

    Args:
        turn_id: Callable returning the current turn ID or ``None``.
        main_gateway: Factory accepting the model name and returning its gateway.
        subagent_gateway: Factory accepting model, ``TaskBrief``, and run ID.
        project_memory_projector: Optional bounded project-memory context provider.
        memory_scope: Optional scope supplied to memory projection.
        memory_bindings: Optional memory ``ToolBinding`` values registered for the
            MainAgent.
        web: Optional web provider port.
        grant_identity: Optional external grant identity provider.
        input_revision: Optional provider for current input revision.
        canonical_services: Optional canonical service router.
        summarizer: Optional context summarizer callable.
        acceptance_checks: Optional deterministic acceptance-check mapping.
        manifest: Optional Worker provider reconstruction manifest; required by the
            durable v2 composition root.
        approval_preview: Optional display-only argument formatter, excluded from
            approval identity and reconstructed by the provider factory.
        draft_sanitize: Composition-owned credential redactor used to reject
            secret-bearing chapter briefs and verbatim user attachments.
        draft_reviewer: Optional factory for the chapter's host-owned advisory
            reviewer; production pins deepseek-flash independently of MainAgent.
        chapter_commit_factory: Optional composition factory receiving the
            classified session store and configured timeout, returning the
            canonical chapter handler without opening external clients eagerly.
        chapter_execution: Pure canonical chapter effect used by novel-owned
            background commits; it must never append conversation events.
        commit_dependency_probe: Bounded read-only admission probe for external
            chapter dependencies. None declares that an injected effect has no
            external dependencies; production always supplies this with its effect.

    Example:
        Runtime composition passes ``turn_id=lambda: "turn-chapter-12"``, a model
        gateway factory, a ``TaskBrief``-aware subagent factory, and
        ``ProviderManifest(factory="novel_runtime.providers:build")``; the Worker
        factory uses the manifest while the host keeps the live gateway objects.
    """

    turn_id: Callable[[], str | None]
    main_gateway: Callable[[str], Any]
    subagent_gateway: Callable[[Any, TaskBrief, str], Any]
    project_memory_projector: Any = None
    memory_scope: Any = None
    memory_bindings: tuple[ToolBinding, ...] = ()
    web: Any = None
    grant_identity: Any = None
    input_revision: Any = None
    canonical_services: Any = None
    summarizer: Callable[[Any], Any] | None = None
    acceptance_checks: Mapping[str, Any] | None = None
    manifest: ProviderManifest | None = None
    approval_preview: ApprovalPreviewPort | None = None
    draft_sanitize: Callable[[str], str] | None = None
    draft_reviewer: ChapterReviewerFactory | None = None
    chapter_commit_factory: ChapterCommitFactory | None = None
    chapter_execution: ChapterExecution | None = None
    commit_dependency_probe: CommitDependencyProbe | None = None
    memory_edit_provider: MemoryEditProvider | None = None
    memory_edit_novel: str | None = None
    author_workspace: AuthorWorkspace | None = None
