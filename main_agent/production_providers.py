"""Production model composition with a nonsecret, worker-rebuildable manifest."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Literal, TYPE_CHECKING

from dotenv import load_dotenv
from openai import AsyncOpenAI

from agent.context import ConversationSummarizer
from agent.model import ModelError, ModelRequest
from agent.providers.openai_compatible import OpenAICompatibleGateway, model_response_from_openai
from graphMemory.config import resolve_model
from graphMemory import config as graph_config
from main_agent.chat_security import SecretRedactor
from main_agent.approval_preview import ToolArgumentPreview
from main_agent.runtime_config import ProviderManifest, RuntimeProviders
from main_agent.production_wire import ProviderToolNames
from agent.tools import ToolBinding
from main_agent.production_read_audit import ReadAudit

if TYPE_CHECKING:
    from main_agent.production_project_memory import ProjectMemoryPorts

ReadAuditKind = Literal["graph", "project"]

FACTORY = "main_agent.production_providers:build"
_CONFIG_KEYS = {"model", "workspace", "novel", "audit_path", "embedding_service_url"}


@dataclass(frozen=True)
class ProviderConnection:
    """Process-local provider authority; excluded from manifests and audit records."""

    api_key: str = field(repr=False)
    base_url: str

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "ProviderConnection":
        """Resolve credentials once at host/Worker assembly, without exposing them.

        Args:
            environment: Snapshot supplied by the composition root.

        Returns:
            Immutable connection settings, never included in the provider manifest.

        Raises:
            ValueError: DEEPSEEK_API_KEY is missing or empty.
        """
        key = environment.get("DEEPSEEK_API_KEY", "")
        if not key:
            raise ValueError("DEEPSEEK_API_KEY is required in the environment")
        return cls(key, environment.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"))


class ProductionGateway(OpenAICompatibleGateway):
    """Use request-scoped SDK clients and persist only allowlisted call metadata.

    Clients close after each call, including failures. No raw response, request
    content or credential is persisted by this adapter. Diagnostics preserve
    exception details only after applying the injected redaction policy.
    """

    def __init__(self, model: str, audit: Callable[[Mapping[str, Any]], None],
                 client_factory: Callable[..., Any], clock: Callable[[], float],
                 connection: ProviderConnection, redactor: SecretRedactor,
                 output_tokens: int | None = None) -> None:
        """Bind process-local dependencies without creating a client or reading globals.

        Args:
            model: Model pinned for all requests through this gateway.
            audit: Sink receiving only model names, duration, and usage counters.
            client_factory: Async SDK context-manager factory; one client per call.
            clock: Injected monotonic elapsed-time source.
            connection: Credential/URL resolved once during provider assembly.
            redactor: Known-secret snapshot applied before errors reach Agent storage.
            output_tokens: Optional host output cap for chapter candidates; None
                preserves the caller's budget for ordinary work.

        Raises:
            ValueError: The base gateway refuses an empty model.
        """
        super().__init__(model=model)
        self._audit, self._client_factory, self._clock = audit, client_factory, clock
        self._connection, self._redactor = connection, redactor
        self._output_tokens = output_tokens

    async def complete(self, request: ModelRequest):
        """Call the configured model and normalize before discarding SDK data.

        Args:
            request: Provider-neutral input; its model is pinned to this gateway.

        Returns:
            Normalized response excluding hidden provider reasoning. Unknown
            tool names remain for ToolRuntime rejection; their redacted,
            64-character diagnostic previews accompany normal model/usage audit.

        Raises:
            ModelError: Provider/client failure with redacted diagnostic details.
            OSError: Safe metadata audit could not be written.
        """
        started = self._clock()
        if self._output_tokens is not None:
            request = replace(request, max_output_tokens=self._output_tokens)
        names = ProviderToolNames.for_request(request)
        raw = await self._request(names.request(replace(request, model=self.model)))
        normalized = model_response_from_openai(raw)
        response = names.response(normalized)
        self._audit({
            "requested_model": self.model,
            "response_model": str(raw.model),
            "elapsed_seconds": round(self._clock() - started, 6),
            "usage": response.usage.to_dict() if response.usage else None,
            "undeclared_tool_names": tuple(self._redactor.redact(name)[:64]
                                           for name in names.undeclared_names(normalized)),
        })
        return response

    async def _request(self, request: ModelRequest):
        """Own the SDK client lifetime and translate failures before persistence.

        Args:
            request: Wire-encoded, model-pinned request.

        Returns:
            SDK response for immediate normalization; never an audit payload.

        Raises:
            ModelError: SDK/gateway failure; preserves code, HTTP status and
                retryability, with details redacted using assembly-time secrets.
                Unexpected client errors become production_model_error.
        """
        try:
            async with self._client_factory(
                api_key=self._connection.api_key,
                base_url=self._connection.base_url,
                max_retries=0,
                timeout=120.0,
            ) as client:
                gateway = OpenAICompatibleGateway(model=self.model, async_client=client)
                return await gateway.invoke_raw(request)
        except ModelError as error:
            message = self._diagnostic(error.code, error.status_code, str(error))
            raise ModelError(error.code, message, retryable=error.retryable,
                             provider="deepseek", status_code=error.status_code) from None
        except Exception as error:
            status = getattr(error, "status_code", None)
            message = self._diagnostic("production_model_error", status, f"{type(error).__name__}: {error}")
            raise ModelError("production_model_error", message, provider="deepseek", status_code=status) from None

    def _diagnostic(self, code: str, status: int | None, detail: str) -> str:
        """Include metadata in text because TurnResult projects only code/message.

        Args:
            code: Stable gateway error code.
            status: HTTP status if available.
            detail: Original exception description, potentially containing secrets.

        Returns:
            Redacted description carrying provider, code and HTTP status for both
            the existing Agent error projection and terminal diagnostics.
        """
        return self._redactor.redact(f"[deepseek code={code} status={status}] {detail}")


class JsonlCallAudit:
    """Filesystem adapter for safe model metadata, shared by host and Workers."""

    def __init__(self, path: Path | None) -> None:
        self.path = path

    def __call__(self, entry: Mapping[str, Any]) -> None:
        """Append one metadata record; an absent path explicitly disables auditing.

        Args:
            entry: Allowlisted model names, elapsed seconds, and usage counters.

        Raises:
            OSError: Parent directory creation or append failed.
        """
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(entry), ensure_ascii=False) + "\n")


def build(config: Mapping[str, Any]) -> RuntimeProviders:
    """Resolve nonsecret settings and expose equivalent host/worker factories.

    Args:
        config: JSON string values: model, workspace, novel, optional audit_path
            and embedding_service_url.
            Unknown keys are refused so credentials cannot enter a manifest.

    Returns:
        Providers with one resolved model and a reconstructible manifest; model
        clients are opened only on completion. Chapter commit is registered only
        when the manifest binds both the workspace and novel.

    Raises:
        ValueError: Unknown/non-string settings, empty model, or missing credential.
    """
    load_dotenv()
    settings = _settings(config)
    environment = dict(os.environ)
    connection = ProviderConnection.from_environment(environment)
    redactor = SecretRedactor.from_environment({**environment, "NEO4J_PASSWORD": graph_config.NEO4J_PASSWORD})
    audit = JsonlCallAudit(Path(settings["audit_path"]) if settings.get("audit_path") else None)
    project = _project_memory(settings, redactor)
    from main_agent.chapter_submission import submitted_hard_check
    from main_agent.chapter_review import HostChapterReviewer
    from main_agent.chapter_review_graph import BindingGraphFacts
    memory_bindings = (*_workspace_reads(settings.get("workspace"), settings.get("novel")), *_graph_reads(settings, redactor), *project.bindings)
    from main_agent.graph_connection import GraphConnection
    from main_agent.production_chapter_commit import chapter_commit_factory, chapter_execution, chapter_dependency_probe
    from main_agent.production_memory_edit import ProductionMemoryEditProvider
    edit_provider = ProductionMemoryEditProvider(
        settings['workspace'], settings['novel'],
        GraphConnection.from_config(embedding_url=settings['embedding_service_url']).memory,
    ) if settings.get('workspace') and settings.get('novel') else None

    chapter_model = settings["model"] if environment.get("NOVELAGI_PROVIDER") else "deepseek-flash"
    def commit_gateway(progress):
        def commit_audit(entry):
            audit({**entry, "purpose": "chapter.commit", "phase": progress.phase})
        return ProductionGateway(chapter_model, commit_audit, AsyncOpenAI, perf_counter, connection, redactor)
    return RuntimeProviders(
        turn_id=lambda: None,
        main_gateway=lambda _session: ProductionGateway(settings["model"], audit, AsyncOpenAI, perf_counter, connection, redactor),
        subagent_gateway=lambda _definition, brief, _run: ProductionGateway(
            settings["model"], audit, AsyncOpenAI, perf_counter, connection, redactor,
            output_tokens=None),
        summarizer=lambda gateway: ConversationSummarizer(gateway),
        manifest=ProviderManifest(FACTORY, settings),
        approval_preview=ToolArgumentPreview(redactor),
        draft_sanitize=redactor.redact,
        draft_reviewer=lambda workspace: HostChapterReviewer(
            workspace, BindingGraphFacts(memory_bindings),
            ProductionGateway(chapter_model, audit, AsyncOpenAI, perf_counter, connection, redactor),
            redactor.redact, perf_counter, lambda: datetime.now(timezone.utc).isoformat()),
        acceptance_checks={"chapter.draft.hard": submitted_hard_check},
        memory_bindings=memory_bindings,
        project_memory_projector=project.projector,
        memory_scope=project.scope,
        commit_dependency_probe=chapter_dependency_probe(
            GraphConnection.from_config(embedding_url=settings['embedding_service_url']))
            if settings.get('workspace') and settings.get('novel') else None,
        chapter_execution=chapter_execution(settings,
            GraphConnection.from_config(embedding_url=settings['embedding_service_url']), commit_gateway)
            if settings.get('workspace') and settings.get('novel') else None,
        chapter_commit_factory=chapter_commit_factory(settings,
            GraphConnection.from_config(embedding_url=settings["embedding_service_url"]), commit_gateway, redactor)
            if settings.get("workspace") and settings.get("novel") else None,
        memory_edit_novel=settings.get("novel"),
        memory_edit_provider=edit_provider,
        author_workspace=_author_workspace(project, edit_provider, redactor),
    )


def _author_workspace(project, edit_provider, redactor):
    """Reuse the configured novel's world reader and project-memory owner."""
    if edit_provider is None or project.bridge is None:
        return None
    from main_agent.author_workspace import AuthorWorkspace
    from workspace import WorkspaceManager
    from workspace.author_documents import AuthorDocumentStore

    workspace = WorkspaceManager(edit_provider.workspace_root)
    return AuthorWorkspace(workspace.vfs.root, edit_provider.novel_id, AuthorDocumentStore(workspace),
                           project.bridge, edit_provider.list_worlds,
                           lambda: datetime.now(timezone.utc).isoformat(), redactor.redact,
                           workspace.author_files)


def _graph_reads(settings: Mapping[str, str], redactor: SecretRedactor) -> tuple[ToolBinding, ...]:
    """Wire lazy local graph reads only when a manifest binds a novel.

    Returns:
        Declared graph reads with process-local settings from the shared
        graph config. No driver, embedder or graph session opens during assembly.
        The manifest contains only the existing nonsecret scalar settings.
    """
    if not settings.get("novel"):
        return ()
    from main_agent.graph_connection import GraphConnection
    from main_agent.production_graph import graph_read_bindings

    connection = GraphConnection.from_config(embedding_url=settings["embedding_service_url"])
    from orchestration.evidence import WorkspaceOriginals
    originals = WorkspaceOriginals(settings.get("workspace"))
    return graph_read_bindings(settings["novel"], connection.memory, redactor,
                               _read_audit(settings, "graph"), perf_counter, originals)


def _project_memory(settings: Mapping[str, str], redactor: SecretRedactor) -> ProjectMemoryPorts:
    """Use Workspace's existing memory store when both scope identifiers exist."""
    from main_agent.production_project_memory import ProjectMemoryPorts, project_memory_ports

    if not settings.get("workspace") or not settings.get("novel"):
        return ProjectMemoryPorts()
    return project_memory_ports(settings["workspace"], settings["novel"], redactor,
                                _read_audit(settings, "project"), perf_counter)


def _read_audit(settings: Mapping[str, str], kind: ReadAuditKind) -> ReadAudit:
    path = Path(settings["audit_path"]).with_suffix(f".{kind}-reads.jsonl") if settings.get("audit_path") else None
    sink = JsonlCallAudit(path)
    return lambda evidence: sink(asdict(evidence))


def _workspace_reads(workspace: str | None, novel: str | None = None) -> tuple[ToolBinding, ...]:
    """Compose only Workspace bindings whose declared effect ceiling is read.

    Args:
        workspace: Novel root from the nonsecret manifest, or absent for model-only use.

    Returns:
        Declared-read bindings, preserving their original handlers and policy.
        Does not initialize/write workspace data or connect to graph memory.
    """
    if workspace is None:
        return ()
    from workspace import WorkspaceManager, WorkspaceToolLayer

    from functools import partial
    from orchestration.journal import ChapterJournalStore

    finalized = partial(ChapterJournalStore(workspace).finalized_chapters, novel) if novel else None
    layer = WorkspaceToolLayer(WorkspaceManager(workspace), finalized=finalized)
    return tuple(binding for capability in layer.capabilities.capability_ids()
                 if (binding := layer.capabilities.get(capability)) is not None
                 and binding.policy.possible_effects == frozenset({"read"}))


def _settings(config: Mapping[str, Any]) -> dict[str, str]:
    """Validate nonsecret manifest settings without reading provider credentials.

    Args:
        config: Only model, workspace, novel, audit_path and embedding_service_url
            string settings. The service URL is loopback-only and carries no secrets.

    Returns:
        New mapping with a resolved model and absolute nonempty paths.

    Raises:
        ValueError: Unknown keys, non-string values or an empty selected model.
            Unknown keys are rejected without including their values in errors.
    """
    if set(config) - _CONFIG_KEYS or any(not isinstance(v, str) for v in config.values()):
        raise ValueError("provider config accepts only named nonsecret string settings")
    settings = dict(config)
    settings["model"] = resolve_model(settings.get("model"))
    from graphMemory.embedding.service_client import local_endpoint
    settings.setdefault("embedding_service_url", graph_config.EMBEDDING_SERVICE_URL)
    local_endpoint(settings["embedding_service_url"])
    for key in ("workspace", "audit_path"):
        if settings.get(key):
            settings[key] = str(Path(settings[key]).resolve())
    return settings
