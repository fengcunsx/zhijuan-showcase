"""Canonical single-chapter saga from ADR-0007."""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from typing import Callable

from agent.llm import FLASH
from agent.chapter_memory_context import ChapterMemoryContext
from agent.memory_agent import MemoryAgent
from evaluation.bridge import AgentEvaluationBridge
from evaluation.contracts import EvaluationBundle, EvaluationPhase
from graphMemory.models.change_records import WikiMemoryChanged, summarize_update_shape
from graphMemory.models.merge_projection import (
    merge_reference_for_world, merged_reference_maps, normalize_merge_changes,
)
from graphMemory.scope import NovelWorldScope
from orchestration.checkpoint import GitWorkspaceCheckpointStore, WorkspaceRestoreConflict
from orchestration.workspace_mutation import workspace_mutation
from orchestration.journal import ChapterJournalStore, utc_now
from orchestration.lifecycle import (
    ChapterResumeAction,
    ChapterResumePolicy,
    ChapterTransitionPolicy,
    GraphCommitMarker,
)
from orchestration.memory_session import MemorySessionStore
from orchestration.models import (
    ChapterProgressSink,
    ChapterEvent,
    ChapterPhase,
    ChapterReport,
    ChapterRequest,
)
from workspace.tool_layer import WorkspaceToolLayer


class ChapterConflictError(ValueError):
    """The chapter slot already belongs to different approved prose.

    Example:
        ``raise ChapterConflictError("chapter text conflicts")``."""


class ChapterExecutionError(RuntimeError):
    """Execution failure annotated with the last durable chapter phase.

Attributes:
    phase: Serialized ``ChapterPhase`` associated with the failure.

Args:
    message: Failure message preserved for the chapter report.
    phase: Durable phase at the failure boundary.

Example:
    If graph projection fails after workspace text was checkpointed, ``ChapterExecutionError("graph projection failed", phase="GRAPH_PROJECTED")`` lets recovery select the correct saga path."""

    def __init__(self, message, *, phase):
        """Create a failure with a message and the saga phase where it occurred.

        Args:
            message: Error text passed to RuntimeError; e.g. ``"graph failed"``.
            phase: Serialized phase name; e.g. ``"GRAPH_PROJECTED"``.

        Returns:

            None. The phase is available on the exception instance.

        Example:
            ``error = ChapterExecutionError("graph failed", phase="GRAPH_PROJECTED")``."""
        super().__init__(message)
        self.phase = phase


@dataclass
class _ChapterSagaState:
    """Mutable artifacts accumulated across one chapter transaction saga.

    Example:
        ``_ChapterSagaState(graph_changes={}, warnings=[])``.

    Attributes:
        graph_committed: ``bool``
        graph_changes: ``dict``
        update_shape: ``dict``
        tool_calls: ``list``
        model_turns: ``list``
        workspace_outputs: ``list``
        verification: ``dict``
        evaluation: ``dict``
        usage: ``dict``
        correlations: ``dict``
        runtime_events: ``list``
        warnings: ``list``
        checkpoint: ``dict | None``
        memory_agent: ``MemoryAgent | None``
        changes: ``list``

    Args:
        graph_committed: Whether the graph transaction marker committed; false
            until the write transaction succeeds.
        graph_changes: Counts keyed by change-record type, such as
            ``{"EntityCreated": 2}``.
        update_shape: Counts separating property-history updates from summary
            rewrites, such as ``{"property_updates": 1, "summary_rewrites": 0}``.
        tool_calls: Ordered MemoryAgent tool-call records later reduced to a safe
            bounded journal projection.
        model_turns: Ordered ReAct model-turn records later reduced to bounded
            content excerpts and digests.
        workspace_outputs: Workspace-relative paths written by chapter derivation.
        verification: Deterministic check names and values for this projection.
        evaluation: Optional injected evaluation results for this chapter.
        usage: Model token/request counters accumulated during extraction.
        correlations: IDs linking journal, graph, Workspace, and evaluation activity.
        runtime_events: Bounded runtime diagnostic events from MemoryAgent.
        warnings: Structured non-fatal warnings retained in the report.
        checkpoint: Checkpoint metadata used to restore the pre-chapter Workspace.
        memory_agent: Active agent instance, when graph projection has started.
        changes: Raw graph change records returned by the active memory session."""

    graph_committed: bool = False
    graph_changes: dict = field(default_factory=dict)
    update_shape: dict = field(default_factory=dict)
    tool_calls: list = field(default_factory=list)
    model_turns: list = field(default_factory=list)
    workspace_outputs: list = field(default_factory=list)
    verification: dict = field(default_factory=dict)
    evaluation: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    correlations: dict = field(default_factory=dict)
    runtime_events: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    checkpoint: dict | None = None
    memory_agent: MemoryAgent | None = None
    changes: list = field(default_factory=list)
    memory_context: ChapterMemoryContext | None = None
    wiki_changes: list[dict] = field(default_factory=list)
    wiki_reference_maps: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _ChapterAttempt:
    """Carry the request identity and durable state into chapter execution.

    Attributes:
        key: Stable idempotency key for the request.
        draft_digest: Digest of the normalized chapter prose.
        record: Existing or newly initialized journal record.
        completed_report: Early finalized report returned without replay.

    Example:
        ``_ChapterAttempt(key="k", draft_digest="d", record={"phase": "PREPARED"})``.

    Args:
        key: Stable idempotency hash for this novel/workspace/chapter request.
        draft_digest: SHA-256 of the requested prose after trailing-newline removal.
        record: Version-2 chapter journal mapping selected for this attempt.
        completed_report: Existing finalized report for an idempotent retry, or
            ``None`` while approval, replay, or saga execution remains."""

    key: str
    draft_digest: str
    record: dict
    completed_report: ChapterReport | None = None


def _digest_text(text: str) -> str:
    """Compute a SHA-256 digest of UTF-8 text.

    Args:
        text: Exact UTF-8 text to fingerprint; the chapter path passes text with
            trailing newline characters removed before calling this helper.

    Returns:
        The lowercase 64-character SHA-256 hex digest of the encoded text.

    Example:
        ``digest = _digest_text("秦始皇下令焚书。")`` produces the same stable
        digest whenever those exact Unicode characters are supplied."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _idempotency_key(workspace_root, request: ChapterRequest) -> str:
    """Hash the normalized Workspace and exact chapter request identity.

    Args:
        workspace_root: Filesystem root of the per-novel Workspace; path spelling
            is case-folded before hashing.
        request: Validated novel/world/chapter request. The key includes novel ID,
            primary and active worlds, volume, chapter, and prose with trailing
            newlines removed; a changed field produces a different key.

    Returns:
        Lowercase 64-character SHA-256 hex idempotency key used by the chapter
        journal and graph commit marker.

    Example:
        ``key = _idempotency_key(Path("workspace/tcjbf"), ChapterRequest(novel_id="tcjbf", chapter=12, volume=1, text="秦始皇下令焚书。"))`` creates the replay key for that exact chapter request."""
    canonical = json.dumps(
        {
            "workspace": str(workspace_root).casefold(),
            "novel_id": request.novel_id,
            "primary_world_id": request.primary_world_id,
            "active_world_ids": request.active_world_ids,
            "volume": request.volume,
            "chapter": request.chapter,
            "text": request.text.rstrip("\n"),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return _digest_text(canonical)


MAX_LOGGED_TOOL_CALLS = 400
MAX_LOGGED_ARGUMENT_CHARS = 400
MAX_LOGGED_MODEL_TURNS = 100
MAX_LOGGED_MODEL_CONTENT_CHARS = 2000


def bounded_tool_calls(calls, *, max_calls=MAX_LOGGED_TOOL_CALLS,
                       max_chars=MAX_LOGGED_ARGUMENT_CHARS):
    """Project a run's tool calls into a bounded, durable diagnostic log.

    Canonical digests retain exact-repeat evidence without copying prose or secrets
    into the recovery journal.  Per-field shape/digests make differing arguments
    localizable, while the full digest remains untruncated so long inputs cannot be
    conflated.  The tail is kept rather than the head when a chapter overflows.

    Args:
        calls: Tool-call mappings captured during MemoryAgent extraction. Each may
            contain ``name``, ``arguments``, ``status``, ``domain_status``,
            ``error_code``, and ``message``; raw arguments/messages are not copied.
        max_calls: Maximum number of most recent calls retained; zero retains none.
        max_chars: Maximum serialized characters for each safe argument-shape map;
            the full digest and original serialized length are retained separately.

    Returns:
        Tail-ordered list of mappings with ``name``, shape-only ``arguments``,
        truncation/redaction flags, full argument digest/length, argument key names,
        statuses, message kind, and message digest. No ellipsis placeholder is
        inserted into the returned data.

    Example:
        ``logged = bounded_tool_calls([{"name": "search", "arguments": {"query": "秦咸阳宫"}, "status": "ok"}], max_calls=1)`` returns one record whose ``argument_keys`` is ``["query"]`` and whose ``arguments_redacted`` is true."""

    projected = []
    for call in list(calls)[-max_calls:]:
        arguments = call.get("arguments")
        if isinstance(arguments, str):
            try:
                parsed_arguments = json.loads(arguments)
            except (TypeError, json.JSONDecodeError):
                parsed_arguments = arguments
        else:
            parsed_arguments = arguments
        canonical = json.dumps(
            parsed_arguments,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        argument_keys = (
            sorted(str(key) for key in parsed_arguments)
            if isinstance(parsed_arguments, dict)
            else []
        )
        argument_shape = {}
        if isinstance(parsed_arguments, dict):
            for key in argument_keys:
                value = parsed_arguments.get(key)
                encoded = json.dumps(
                    value,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    default=str,
                )
                argument_shape[key] = {
                    "chars": len(encoded),
                    "digest": _digest_text(encoded)[:16],
                    "type": type(value).__name__,
                }
        safe_arguments = json.dumps(
            argument_shape,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        raw_message = str(call.get("message", "") or "")
        message_kind = raw_message.split(":", 1)[0][:80] if ":" in raw_message else ""
        projected.append({
            "name": str(call.get("name", "")),
            "arguments": safe_arguments[:max_chars],
            "arguments_truncated": len(safe_arguments) > max_chars,
            "arguments_redacted": True,
            "arguments_digest": _digest_text(canonical),
            "arguments_chars": len(canonical),
            "argument_keys": argument_keys,
            "status": str(call.get("status", "")),
            "domain_status": str(call.get("domain_status", "") or ""),
            "error_code": str(call.get("error_code", "") or ""),
            "message": message_kind,
            "message_digest": _digest_text(raw_message) if raw_message else "",
        })
    return projected


def bounded_model_turns(
    turns,
    *,
    max_turns=MAX_LOGGED_MODEL_TURNS,
    max_content_chars=MAX_LOGGED_MODEL_CONTENT_CHARS,
):
    """Keep a safe durable projection of the model side of the ReAct trace.

    Args:
        turns: Model-turn mappings recorded by the ReAct runner. Each turn may
            provide ``iteration``, assistant ``content``, ``tool_calls``,
            ``finish_reason``, and ``usage``.
        max_turns: Maximum number of most recent turns retained in order.
        max_content_chars: Maximum assistant-text excerpt length; the full content
            length and digest remain available when text is truncated.

    Returns:
        Tail-ordered list of turn mappings containing the bounded content excerpt,
        full content length and digest, truncation flag, iteration, finish reason,
        copied usage counters, and tool-call names/IDs/argument keys/digests.

    Example:
        ``safe = bounded_model_turns([{"iteration": 1, "content": "正在检索秦始皇焚书记载。", "tool_calls": [], "usage": {"total_tokens": 23}}], max_turns=1)`` returns one turn with the supplied iteration and token usage while retaining a digest of the full assistant content."""

    projected = []
    for turn in list(turns)[-max_turns:]:
        content = str(turn.get("content", "") or "")
        tool_calls = []
        for call in turn.get("tool_calls", ()):
            arguments = call.get("arguments", {})
            canonical = json.dumps(
                arguments,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            )
            tool_calls.append({
                "id": str(call.get("id", "")),
                "name": str(call.get("name", "")),
                "argument_keys": (
                    sorted(str(key) for key in arguments)
                    if isinstance(arguments, dict) else []
                ),
                "arguments_chars": len(canonical),
                "arguments_digest": _digest_text(canonical),
            })
        projected.append({
            "iteration": int(turn.get("iteration", 0) or 0),
            "content": content[:max_content_chars],
            "content_chars": len(content),
            "content_digest": _digest_text(content),
            "content_truncated": len(content) > max_content_chars,
            "tool_calls": tool_calls,
            "finish_reason": turn.get("finish_reason"),
            "usage": dict(turn.get("usage") or {}),
        })
    return projected


def _change_payload(change):
    """Convert a graph change record into a stable digest payload.

    Args:
        change: Graph change dataclass such as ``EntityCreated`` or an unexpected
            diagnostic value. Dataclasses are recursively converted with
            ``dataclasses.asdict``; other values are represented with ``repr``.

    Returns:
        Mapping with ``_type`` set to the concrete class name plus the dataclass
        fields, or a ``value`` field containing the representation of a non-dataclass.

    Example:
        ``payload = _change_payload("unparsed graph result")`` returns
        ``{"_type": "str", "value": "'unparsed graph result'"}``."""
    data = (
        asdict(change)
        if is_dataclass(change) and not isinstance(change, type)
        else {"value": repr(change)}
    )
    return {"_type": type(change).__name__, **data}


class ChapterOrchestrator:
    """Commit one approved chapter across graph memory and Workspace storage.

    This deterministic application service owns cross-store ordering, transaction boundaries,
    and recovery. Creative drafting stays upstream; the memory agent extracts graph changes,
    and ``ChapterDerivation`` supplies already-decided workspace projections.

    Args:
        workspace: Per-novel Workspace for chapter text, summaries, outlines, and related projections.
        memory: Novel-scoped graph memory interface used for the atomic chapter write unit.
        memory_agent_factory: Optional factory for the extraction agent.
        journal: Optional durable chapter journal store.
        checkpoints: Optional Git-backed workspace checkpoint store.
        memory_sessions: Optional per-novel derived-memory session store.
        failure_injector: Optional phase callback used by recovery/failure tests or host policy.
        evaluation_runner: Optional runner for required pre-commit and advisory post-finalize checks.

    Example:
        During ``CorpusAuditRunner.run``, an approved corpus chapter is packaged as ``request = ChapterRequest(novel_id=self.novel_id, chapter=chapter, volume=self.manifest.volume, text=text, title=title, primary_world_id=self.manifest.primary_world_id, active_world_ids=self.manifest.active_world_ids, approved=True, derivation=ChapterDerivation(summary=text.strip()[:800]))``; ``report = await orchestrator.execute(request)`` sends that exact chapter text through the durable commit saga.
    """

    def __init__(
        self,
        workspace,
        memory,
        *,
        memory_agent_factory: Callable | None = None,
        journal: ChapterJournalStore | None = None,
        checkpoints: GitWorkspaceCheckpointStore | None = None,
        memory_sessions: MemorySessionStore | None = None,
        failure_injector: Callable[[ChapterPhase], None] | None = None,
        evaluation_runner=None,
        progress: ChapterProgressSink | None = None,
    ):
        """Compose the stores, adapters, recovery services, and optional hooks.

        Args:
            workspace: Per-novel WorkspaceManager used for text and derived files; e.g. ``workspace=workspace``.
            memory: GraphMemory system exposing scoped sessions and commit markers; e.g. ``memory=memory``.
            memory_agent_factory: Optional callable creating a MemoryAgent from; e.g. ``memory_agent_factory=memory_agent_factory``.
            reader/writer and world-window arguments.
            journal: Optional ChapterJournalStore override; e.g. ``journal=journal``.
            checkpoints: Optional GitWorkspaceCheckpointStore override; e.g. ``checkpoints=12``.
            memory_sessions: Optional MemorySessionStore override; e.g. ``memory_sessions=memory_sessions``.
            failure_injector: Optional callable invoked after durable transitions; e.g. ``failure_injector=failure_injector``.
            evaluation_runner: Optional evaluator receiving bounded EvaluationBundle values; e.g. ``evaluation_runner=evaluation_runner``.
            progress: Optional nonthrowing observer of durably saved transitions.
                The observer never owns a transaction or determines saga success.

        Returns:

            None. Missing stores/adapters are constructed from ``workspace``.

        Example:
            ``orchestrator = ChapterOrchestrator(workspace, memory)``."""
        self.workspace = workspace
        self.memory = memory
        self.workspace_tools = WorkspaceToolLayer(workspace)
        self.memory_agent_factory = memory_agent_factory or self._default_memory_agent
        self.journal = journal or ChapterJournalStore(workspace.vfs.root)
        self.checkpoints = checkpoints or GitWorkspaceCheckpointStore(workspace.vfs.root)
        self.memory_sessions = memory_sessions or MemorySessionStore(workspace, journal=self.journal)
        self.failure_injector = failure_injector
        self.evaluation_runner = evaluation_runner
        self.progress = progress

    @staticmethod
    def _default_memory_agent(
        reader,
        writer,
        *,
        novel_id,
        primary_world_id,
        active_world_ids,
        initial_window,
        memory_context=None,
    ):
        """Build the production MemoryAgent with the supplied scoped graph ports.

        Args:
            reader: Novel-scoped Graph reader; e.g. ``reader=reader``.
            writer: Novel-scoped Graph writer; e.g. ``writer=writer``.
            novel_id: Novel tenancy key; e.g. ``"novel-a"``.
            primary_world_id: Primary world ID; e.g. ``"W0"``.
            active_world_ids: Active world ID sequence; e.g. ``("W0",)``.
            initial_window: Bounded chapter context items; e.g; e.g. ``initial_window=initial_window``.
            For a chapter-12 commit, ``[{"chapter": "ch.11", "text": "李斯建议焚书，秦始皇召集群臣议决。", "world_ids": ["W0"]}]`` supplies the prior raw-text context.

        Returns:

            A MemoryAgent configured with FLASH and ``cure=False``.

        Example:
            ``agent = ChapterOrchestrator._default_memory_agent(reader, writer, novel_id="n1", primary_world_id="W0", active_world_ids=("W0",), initial_window=[], memory_context=context)``."""
        return MemoryAgent(
            reader,
            writer,
            novel_id=novel_id,
            primary_world_id=primary_world_id,
            active_world_ids=active_world_ids,
            initial_window=initial_window,
            memory_context=memory_context,
            model=FLASH,
            cure=False,
        )

    def _maybe_fail(self, phase: ChapterPhase) -> None:
        """Invoke the optional failure hook for a just-persisted phase.

        Args:
            phase: ChapterPhase just persisted to the journal; the hook receives
                ``ChapterPhase.TEXT_COMMITTED`` after chapter prose is written.

        Returns:

            None. With no injector configured, the call is a no-op.

        Example:
            ``orchestrator._maybe_fail(ChapterPhase.TEXT_COMMITTED)``."""
        if self.failure_injector is not None:
            self.failure_injector(phase)

    def _transition(
        self,
        record,
        phase,
        *,
        status="running",
        detail=None,
        inject=True,
    ):
        """
        Validate and persist one legal chapter-saga transition.

        Args:
            record: Mutable journal record with the run, novel, chapter, world, and idempotency identity; the method updates its phase/status/events and saves it.
            phase: Next ChapterPhase allowed by ChapterTransitionPolicy, such as PREPARED after creation or TEXT_COMMITTED after the prose write.
            status: Status string recorded for this phase; defaults to ``"active"``.
            detail: Optional safe phase metadata, such as the workspace checkpoint and commit revisions; raw prose and prompts do not belong here.
            inject: If true, invoke the configured failure hook after the event is durable; false is used during recovery transitions.

        Returns:
            None. The input mapping and journal store are updated before the optional hook runs.

        Raises:
            InvalidSagaTransition: The requested phase edge is not legal from the record's current phase.

        Example:
            After a newly imported chapter record is prepared, ``orchestrator._transition(record, ChapterPhase.PREPARED)`` appends and saves the PREPARED event before any chapter text is written.
        """

        event = self._append_transition(record, phase, status=status, detail=detail)
        self.journal.save(record)
        self._publish_progress(event)
        if inject:
            self._maybe_fail(phase)

    @staticmethod
    def _append_transition(record, phase, *, status, detail) -> ChapterEvent:
        """Stage a legal event without I/O so a journal transaction can publish a batch."""
        ChapterTransitionPolicy.require(record.get("phase", ""), phase)
        event = ChapterEvent(
            run_id=record["run_id"],
            novel_id=record["novel_id"],
            chapter_id=record["chapter_id"],
            primary_world_id=record["primary_world_id"],
            active_world_ids=tuple(record["active_world_ids"]),
            idempotency_key=record["idempotency_key"],
            phase=phase.value,
            status=status,
            timestamp=utc_now(),
            detail=dict(detail or {}),
        )
        record["phase"] = phase.value
        record["status"] = status
        record.setdefault("events", []).append(asdict(event))
        return event

    def _publish_progress(self, event: ChapterEvent) -> None:
        """Observe a durable transition without participating in its transaction.

        Observer failures are logged with correlation metadata only. They must
        never roll back or interrupt the canonical saga; exception values and
        tracebacks are omitted because third-party observers may include prose.
        """
        if self.progress is not None:
            try:
                self.progress.publish(event)
            except Exception as error:
                logging.getLogger(__name__).warning(
                    "chapter_progress_observer_failed run_id=%s phase=%s error_code=%s",
                    event.run_id, event.phase, type(error).__name__,
                )

    @staticmethod
    def _validate_request(request: ChapterRequest) -> None:
        """Validate the ChapterRequest shape and novel/world scope invariants.

        Args:
            request: ChapterRequest whose chapter and volume are positive, prose is
                nonblank after stripping, and primary/active worlds pass
                ``NovelWorldScope`` validation; e.g. a chapter-12 request for novel
                ``tcjbf`` with primary world ``W0`` and active worlds ``("W0",)``.

        Returns:

            None when the request is valid.

        Raises:
            TypeError: If the value is not a ChapterRequest.
            ValueError: If chapter/volume is invalid, text is empty, or world scope
            fails NovelWorldScope validation.

        Example:
            ``ChapterOrchestrator._validate_request(request)``."""
        if not isinstance(request, ChapterRequest):
            raise TypeError("ChapterOrchestrator.execute() requires ChapterRequest")
        if request.chapter <= 0 or request.volume <= 0:
            raise ValueError("chapter and volume must be positive")
        if not request.text.strip():
            raise ValueError("chapter text must not be empty")
        NovelWorldScope(
            novel_id=request.novel_id,
            primary_world_id=request.primary_world_id,
            active_world_ids=tuple(request.active_world_ids),
        )

    def _new_record(self, request, key, draft_digest):
        """Create the initial mutable journal mapping for a chapter attempt.

        Args:
            request: Validated request whose novel, volume, chapter, and worlds are
                copied into the journal record.
            key: Full idempotency key returned by ``_idempotency_key`` for this
                exact Workspace and chapter request.
            draft_digest: Full SHA-256 digest of request prose after trailing
                newline removal.

        Returns:

            Version-2 journal mapping with run/novel/chapter/world identity, empty
            events, ``phase=""``, ``status="running"``, and no report.

        Example:
            ``record = orchestrator._new_record(request, key, digest)``."""
        return {
            "version": 2,
            "run_id": uuid.uuid4().hex,
            "novel_id": request.novel_id,
            "chapter_id": f"ch.{request.chapter}",
            "chapter": request.chapter,
            "volume": request.volume,
            "primary_world_id": request.primary_world_id,
            "active_world_ids": list(request.active_world_ids),
            "idempotency_key": key,
            "draft_digest": draft_digest,
            "phase": "",
            "status": "running",
            "events": [],
            "report": None,
        }

    def _report(
        self,
        record,
        *,
        status,
        graph_changes=None,
        update_shape=None,
        tool_calls=(),
        model_turns=(),
        workspace_outputs=(),
        usage=None,
        correlations=None,
        runtime_events=(),
        verification=None,
        evaluation=None,
        recovery_actions=(),
        warnings=(),
        error=None,
    ):
        """Build a ``ChapterReport`` from the durable journal identity and accumulated chapter artifacts.

        Args:
            record: Journal mapping produced by the chapter saga. It must contain run, novel, chapter, world, idempotency, phase, and digest fields; the example below supplies those keys.
            status: Report outcome, such as ``"finalized"`` or ``"recovery_required"``.
            graph_changes: Optional counts keyed by GraphMemory change-record class name.
            update_shape: Optional property-version and alias update counts.
            tool_calls: Bounded safe Tool-call diagnostics; no raw prompt or chapter prose is stored here.
            model_turns: Bounded safe model-turn projections.
            workspace_outputs: Workspace-relative paths persisted by the chapter operation.
            usage: Model token or request counters.
            correlations: Subsystem correlation IDs.
            runtime_events: Bounded runtime event mappings.
            verification: Chapter verification result mapping.
            evaluation: Pre-commit or post-finalize evaluation results.
            recovery_actions: Recovery actions applied to this chapter.
            warnings: Structured warnings carried into the report.
            error: Optional safe error type/message mapping.

        Returns:
            ``ChapterReport`` with the journal IDs and phase copied, count mappings copied, and sequence-valued fields normalized to tuples.

        Example:
            ``record = {"run_id": "run-tcjbf-ch12", "novel_id": "tcjbf", "chapter_id": "ch.12", "primary_world_id": "W0", "active_world_ids": ["W0"], "idempotency_key": "op1", "phase": "FINALIZED", "draft_digest": "a" * 64}``
            ``report = orchestrator._report(record, status="finalized", graph_changes={"EntityCreated": 1})`` has ``report.chapter_id == "ch.12"`` and ``report.graph_changes == {"EntityCreated": 1}``."""
        return ChapterReport(
            run_id=record["run_id"],
            novel_id=record["novel_id"],
            chapter_id=record["chapter_id"],
            primary_world_id=record["primary_world_id"],
            active_world_ids=tuple(record["active_world_ids"]),
            idempotency_key=record["idempotency_key"],
            status=status,
            phase=record["phase"],
            draft_digest=record["draft_digest"],
            graph_changes=dict(graph_changes or {}),
            update_shape=dict(update_shape or {}),
            tool_calls=tuple(tool_calls),
            model_turns=tuple(model_turns),
            operation_audit=tuple(record.get("operation_audit", ())),
            extraction_diagnostics=dict(record.get("extraction_diagnostics", {})),
            unverified_text_count=sum(row.get("operation") == "text_review_text_unverified" for row in record.get("operation_audit", ())),
            unverified_name_count=sum(row.get("operation") == "text_review_name_unverified" for row in record.get("operation_audit", ())),
            incomplete_citation_count=sum(row.get("operation") == "text_review_citation_incomplete" for row in record.get("operation_audit", ())),
            review_fallback_summary=dict(record.get("review_fallback_summary", {})),
            workspace_outputs=tuple(workspace_outputs),
            usage=dict(usage or {}),
            correlations=dict(correlations or {}),
            runtime_events=tuple(runtime_events),
            verification=dict(verification or {}),
            evaluation=dict(evaluation or {}),
            recovery_actions=tuple(recovery_actions),
            warnings=tuple(warnings),
            error=error,
            events=tuple(
                ChapterEvent(
                    **{
                        **item,
                        "active_world_ids": tuple(item["active_world_ids"]),
                    }
                )
                for item in record.get("events", [])
            ),
        )

    def _recover_finalizing(self, record):
        """Resolve the only ambiguous crash window using the graph commit marker.

        ``FINALIZING`` is journaled before Neo4j commits.  After a crash, the marker
        therefore distinguishes "graph committed" from "graph rolled back" without
        guessing from partially derived Workspace files.

        Args:
            record: Mutable journal mapping in ``FINALIZING`` with its novel ID,
                idempotency key, primary world, serialized report, and last event
                detail containing the expected Workspace base/commit revisions.

        Returns:

            None. The method finalizes from a marker or restores the pre-commit base.

        Example:
            When chapter 12's journal is ``FINALIZING`` and the graph marker matches
            the recorded Workspace commit, ``_recover_finalizing(record)`` rebuilds
            the memory window and returns a ``FINALIZED`` report; an absent marker
            restores the checkpoint and returns ``None``."""

        marker = self.memory.get_orchestration_commit(
            record["novel_id"],
            record["idempotency_key"],
        )
        if marker is None:
            # Neo4j did not commit, so the exact pre-chapter file snapshot is the
            # authoritative recovery point.
            self.checkpoints.restore(record["idempotency_key"])
            self._transition(
                record,
                ChapterPhase.FAILED,
                status="rolled_back",
                detail={"recovery": "workspace_restored_marker_absent"},
            )
            return None
        finalizing_detail = (record.get("events") or [{}])[-1].get("detail", {})
        expected_marker = {
            "novel_id": record["novel_id"],
            "primary_world_id": record["primary_world_id"],
            "workspace_base": finalizing_detail.get("workspace_base"),
            "workspace_commit": finalizing_detail.get("workspace_commit"),
        }
        mismatches = {
            key: {"expected": expected, "actual": marker.get(key)}
            for key, expected in expected_marker.items()
            if expected is not None and marker.get(key) != expected
        }
        if mismatches:
            raise ChapterConflictError(
                f"graph commit marker does not match Workspace revision: {mismatches}"
            )
        # The graph and Git revision are already durable.  Refreshing from
        # Workspace repairs a missing/stale prompt-window cache after a crash.
        self.memory_sessions.rebuild(
            record["novel_id"], record["primary_world_id"]
        )
        candidate = ChapterReport.from_dict(record["report"])
        final = replace(
            candidate,
            status="completed",
            phase=ChapterPhase.FINALIZED.value,
            recovery_actions=(*candidate.recovery_actions, "finalized_from_graph_marker"),
        )
        record["report"] = final.to_dict()
        self._transition(
            record,
            ChapterPhase.FINALIZED,
            status="completed",
            detail={"recovery": "graph_marker_confirmed"},
        )
        final = replace(
            final,
            events=tuple(
                ChapterEvent(
                    **{
                        **item,
                        "active_world_ids": tuple(item["active_world_ids"]),
                    }
                )
                for item in record["events"]
            ),
        )
        record["report"] = final.to_dict()
        self.journal.save(record)
        return final

    @staticmethod
    def _entity_mentions(changes):
        """Project each created or updated entity UID once, preserving the first-seen order.

        Args:
            changes: Chapter GraphMemory change records. Entity-created and entity-updated records are included; relation and event records are ignored.

        Returns:
            Ordered list of mappings with the exact ``uid`` and ``name`` keys. Repeated changes for one UID produce one mapping.

        Example:
            ``changes = [EntityCreated(uid="uid-linye-01", name="Lin Yue", type="Person"), EntityUpdated(uid="uid-linye-01", name="Lin Yue", added_aliases=[{"name": "CC"}])]``
            ``ChapterOrchestrator._entity_mentions(changes)`` returns ``[{"uid": "uid-linye-01", "name": "Lin Yue"}]``."""
        result = []
        seen = set()
        for change in changes:
            if type(change).__name__ not in {"EntityCreated", "EntityUpdated"}:
                continue
            uid = getattr(change, "uid", "")
            name = getattr(change, "name", "")
            if uid and name and uid not in seen:
                seen.add(uid)
                result.append({"uid": uid, "name": name})
        return result

    def _verify(self, request, memory_result):
        """Compare chapter text and derived outputs against the supplied result.

        Args:
            request: ChapterRequest whose prose is compared using the chapter
                store's canonical form; approval identity remains unchanged.
            memory_result: Completed MemoryAgent result. Its ``output`` must contain
                ``window_policy`` with pinned token counts; optional coverage gaps
                are recorded but do not fail verification after the retry gate.

        Returns:
            Mapping with ``text_matches``, ``extract_exists``, ``summary_exists``,
            ``memory_completed``, ``window_bounded``, aggregate ``ok``, coverage
            gaps, retry count, and coverage-gap count.

        Example:
            After chapter 12 has been committed and its summary/extract written,
            ``checks = orchestrator._verify(request, memory_result)`` reports those
            existence checks and the pinned-window bound; residual coverage gaps
            remain visible without changing the ``ok`` result."""
        text_matches = (
            self.workspace.chapters.read(request.chapter, request.volume)
            == self.workspace.chapters.canonical_body(request.text)
        )
        extract_exists = request.chapter in self.workspace.extracts.list_extracts()
        summary_exists = request.chapter in self.workspace.summaries.list_chapter_summaries()
        window_bounded = (
            memory_result.output["window_policy"]["pinned_tokens"]
            <= memory_result.output["window_policy"]["pinned_token_cap"]
        )
        checks = {
            "text_matches": text_matches,
            "extract_exists": extract_exists,
            "summary_exists": summary_exists,
            "memory_completed": memory_result.status == "completed",
            "window_bounded": window_bounded,
        }
        checks["ok"] = all(checks.values())
        # Coverage gaps are reported, never a verification failure: the gate releases a
        # chapter after its retry budget by design. Carrying them here keeps the residual
        # gap in the durable chapter report instead of only in a printed line.
        gaps = dict(memory_result.output.get("coverage_gaps") or {})
        checks["coverage_gaps"] = gaps
        checks["gate_retries"] = memory_result.output.get("gate_retries", 0)
        checks["coverage_gap_count"] = sum(
            len(gaps.get(key) or ())
            for key in ("entities", "relations", "events", "updates")
        )
        return checks

    async def _evaluate(self, phase, record, request, artifacts):
        """Run an injected evaluator over a bounded, immutable projection.

        Args:
            phase: Evaluation gate being run, normally ``PRE_COMMIT`` before the
                graph marker or ``POST_FINALIZE`` after durable completion.
            record: Journal mapping containing ``run_id``, ``chapter_id``,
                ``idempotency_key``, and ``draft_digest`` for the evaluation bundle.
            request: ChapterRequest supplying novel and world scope.
            artifacts: Immutable projection mapping; at pre-commit it includes
                verification, scope, memory status, window policy, coverage gaps,
                graph counts, output count, and usage.

        Returns:

            Evaluation report mapping, or ``None`` when no evaluator is configured.

        Example:
            At chapter 12's pre-commit gate, ``await orchestrator._evaluate(EvaluationPhase.PRE_COMMIT, record, request, artifacts)`` passes the bounded verification and extraction evidence to the configured evaluation runner; with no runner configured it returns ``None``."""

        if self.evaluation_runner is None:
            return None
        report = await self.evaluation_runner.run(EvaluationBundle(
            phase=phase,
            run_id=record["run_id"],
            novel_id=request.novel_id,
            chapter_id=record["chapter_id"],
            primary_world_id=request.primary_world_id,
            active_world_ids=tuple(request.active_world_ids),
            artifacts=artifacts,
            metadata={
                "idempotency_key": record["idempotency_key"],
                "draft_digest": record["draft_digest"],
            },
        ))
        return report.to_dict()

    async def execute(self, request: ChapterRequest, *, verbose=False) -> ChapterReport:
        """Run or resume the durable single-chapter saga.

        Repeated calls are expected: an unapproved call pauses for human review,
        the approved call resumes it, and a post-crash call finalizes or restores
        from durable evidence.  A different text digest is never treated as a
        retry; it belongs to a future explicit chapter-edit workflow.

        Args:
            request: ChapterRequest containing the novel/world scope, chapter number,
                exact prose, approval flag, and caller-reviewed derivations.
            verbose: Whether the MemoryAgent invocation may emit diagnostic output;
                it does not change saga ordering or approval requirements.

        Returns:

            A durable chapter report describing the completed, paused, or failed
            saga phase.

        Example:
            ``report = orchestrator.execute(request, verbose=False)``.

        Raises:
            ChapterConflictError: The journal slot or graph commit marker belongs to
                a different idempotency identity; edits are not silently treated as
                retries.
            ValueError: Request fields or Workspace initialization fail validation."""

        with workspace_mutation(self.workspace.vfs.root):
            return await self._execute_locked(request, verbose)

    async def _execute_locked(self, request: ChapterRequest, verbose: bool) -> ChapterReport:
        """Drive chapter preparation, effects and recovery under the Workspace writer lock."""
        attempt = self._prepare_chapter_attempt(request)
        if attempt.completed_report is not None:
            return attempt.completed_report
        if not request.approved:
            return self._pause_for_approval(attempt.record, attempt.draft_digest)
        self._approve_chapter_attempt(attempt)
        state = _ChapterSagaState(correlations={
            "orchestrator_run_id": attempt.record["run_id"]
        })
        try:
            await self._run_chapter_saga(
                request, attempt.record, attempt.key, verbose, state
            )
            return await self._finalize_chapter_saga(request, attempt.record, state)
        except Exception as exc:
            return self._handle_chapter_failure(
                attempt.record, attempt.key, state, exc
            )

    def _prepare_chapter_attempt(self, request: ChapterRequest) -> _ChapterAttempt:
        """Validate and classify durable evidence for one chapter request.

        Args:
            request: Exact chapter request whose workspace, novel, and world scope
                will be validated before its journal and graph marker are classified.

        Returns:

            Prepared attempt with a record and any early completed report.

        Example:
            On the first call for an approved ``ChapterRequest(novel_id="tcjbf", chapter=12, volume=1, text="秦始皇下令焚书。", approved=True)``, this method validates the initialized novel workspace, derives the idempotency key, and returns a newly journaled attempt.

        Raises:
            ChapterConflictError: If journal and graph evidence conflict.
            ValueError: If the request or Workspace is invalid.
            request: ``ChapterRequest``"""

        self._validate_request(request)
        issues = self.workspace.validate_workspace()
        if issues:
            raise ValueError(f"workspace is not initialized: {issues}")
        key = _idempotency_key(self.workspace.vfs.root, request)
        draft_digest = _digest_text(request.text.rstrip("\n"))
        record = self.journal.load(
            request.novel_id, request.volume, request.chapter
        )
        marker = self.memory.get_orchestration_commit(request.novel_id, key)
        previous_marker = (self.memory.get_orchestration_commit(request.novel_id, record['idempotency_key'])
                           if record is not None and record['idempotency_key'] != key else marker)
        action = ChapterResumePolicy.classify(
            record,
            idempotency_key=key,
            marker_exists=marker is not None,
            previous_marker_exists=previous_marker is not None,
        )
        return self._apply_resume_action(
            request, key, draft_digest, record, action
        )

    def _apply_resume_action(
        self,
        request: ChapterRequest,
        key: str,
        draft_digest: str,
        record: dict | None,
        action: ChapterResumeAction,
    ) -> _ChapterAttempt:
        """
        Apply the typed action selected from durable journal and graph-marker evidence.

        Args:
            request: Validated ChapterRequest whose identity is the basis for this resume decision.
            key: Full Workspace-scoped idempotency key for the exact request.
            draft_digest: SHA-256 digest of the request prose after trailing newlines are removed.
            record: Existing version-2 chapter journal record, or None when no journal exists for this slot.
            action: ChapterResumeAction returned by ChapterResumePolicy.classify; START_NEW initializes an imported-draft journal, while conflict actions raise.

        Returns:
            _ChapterAttempt containing the matching record, or an already reconstructed report when the action is RETURN_FINALIZED or recovery completes.

        Raises:
            ChapterConflictError: The journal key conflicts with the request, or a graph marker exists without its journal.
            RuntimeError: The policy returned an action that produced no record.

        Example:
            When chapter 12 for ``tcjbf`` has no journal or marker and classification is START_NEW, this method creates its initial journal and returns an attempt with no completed report.
        """

        if action == ChapterResumeAction.CONFLICTING_JOURNAL:
            assert record is not None
            raise ChapterConflictError(
                f"{record['chapter_id']} already has a different idempotency key"
            )
        if action == ChapterResumeAction.ORPHAN_GRAPH_MARKER:
            raise ChapterConflictError(
                "graph commit marker exists but the chapter journal is missing"
            )
        if action == ChapterResumeAction.START_NEW:
            record = self._start_chapter_record(request, key, draft_digest)
        elif action == ChapterResumeAction.SUPERSEDE_FAILED:
            assert record is not None
            record = self._supersede_failed(request, key, draft_digest, record)
        elif action == ChapterResumeAction.RETURN_FINALIZED:
            assert record is not None
            return _ChapterAttempt(
                key, draft_digest, record, ChapterReport.from_dict(record["report"])
            )
        elif action == ChapterResumeAction.RECOVER_FINALIZING:
            assert record is not None
            recovered = self._recover_finalizing(record)
            if recovered is not None:
                return _ChapterAttempt(key, draft_digest, record, recovered)
        elif action == ChapterResumeAction.REPLAY_INCOMPLETE:
            assert record is not None
            self._restore_incomplete_attempt(record)
        if record is None:
            raise RuntimeError("chapter resume policy produced no journal record")
        return _ChapterAttempt(key, draft_digest, record)

    def _supersede_failed(self, request, key: str, draft_digest: str, previous: dict) -> dict:
        """Stage initial events before the storage transaction replaces the failed slot.

        No graph or Workspace write occurs. A published new generation is already
        QUALITY_PASSED so a crash immediately after replacement is resumable.
        The journal store owns atomic publication and exact history preservation.
        """
        record = self._new_record(request, key, draft_digest)
        events = [self._append_transition(record, phase, status='running', detail=detail)
                  for phase, detail in ((ChapterPhase.PREPARED, {}),
                                        (ChapterPhase.DRAFTED, {'source': 'imported', 'draft_digest': draft_digest}),
                                        (ChapterPhase.QUALITY_PASSED, {}))]
        self.journal.supersede(previous, record)
        for event in events:
            self._publish_progress(event)
        return record

    def _start_chapter_record(
        self,
        request: ChapterRequest,
        key: str,
        draft_digest: str,
    ) -> dict:
        """
        Create and persist the initial journal for an imported chapter draft.

        Args:
            request: Validated ChapterRequest whose novel, volume, chapter, and world identity is copied into the journal.
            key: Full idempotency key for the exact Workspace and request identity.
            draft_digest: Full SHA-256 digest of the prose with trailing newline characters removed.

        Returns:
            Version-2 mutable journal record after PREPARED, imported DRAFTED, and QUALITY_PASSED events have been saved in order.

        Example:
            Starting the first attempt for chapter 12 of ``tcjbf`` returns a record at QUALITY_PASSED; ``execute`` then pauses for exact-text approval before creating a Workspace checkpoint.
        """

        record = self._new_record(request, key, draft_digest)
        self._transition(record, ChapterPhase.PREPARED)
        self._transition(
            record,
            ChapterPhase.DRAFTED,
            detail={"source": "imported", "draft_digest": draft_digest},
        )
        self._transition(record, ChapterPhase.QUALITY_PASSED)
        return record

    def _restore_incomplete_attempt(self, record: dict) -> None:
        """Restore Workspace state before replaying an interrupted durable phase.

        Args:
            record: Interrupted journal record containing the ``idempotency_key``
                of the Git-backed pre-chapter checkpoint.

        Returns:

            None. Workspace files and the memory window return to the checkpoint base.

        Example:
            If chapter 12 stopped after a Workspace write but before the graph marker, this method restores the checkpoint keyed by that record and journals a replay transition at ``USER_APPROVED``."""

        self.checkpoints.restore(record["idempotency_key"])
        self._transition(
            record,
            ChapterPhase.USER_APPROVED,
            detail={"recovery": "workspace_restored_before_replay"},
            inject=False,
        )

    def _approve_chapter_attempt(self, attempt: _ChapterAttempt) -> None:
        """Bind exact approved prose and advance to the write-capable phase.

        Args:
            attempt: Prepared chapter attempt awaiting approval handling; e.g. ``attempt=attempt``.

        Raises:
            ChapterConflictError: If approved prose differs from the journaled draft.

        Returns:

            None. A valid exact draft advances to the write-capable saga phase.

        Example:
            ``orchestrator._approve_chapter_attempt(attempt)``."""

        if attempt.record["draft_digest"] != attempt.draft_digest:
            raise ChapterConflictError(
                "approved text does not match the paused draft digest"
            )
        if attempt.record["phase"] == ChapterPhase.USER_APPROVED.value:
            return
        self._transition(
            attempt.record,
            ChapterPhase.USER_APPROVED,
            detail={"approval_digest": attempt.draft_digest},
        )

    def _pause_for_approval(self, record, draft_digest: str) -> ChapterReport:
        """
        Persist the pre-write pause for the exact chapter draft digest.

        Args:
            record: Mutable journal record already at QUALITY_PASSED for this chapter attempt.
            draft_digest: Full digest of the exact prose awaiting caller approval.

        Returns:
            ChapterReport with paused status and phase, plus the durable events accumulated so far.

        Example:
            When chapter 12 is submitted with ``approved=False``, ``execute`` returns this paused report without creating a Git checkpoint, writing chapter text, or opening graph writes.
        """

        if record["phase"] != ChapterPhase.PAUSED.value:
            self._transition(
                record,
                ChapterPhase.PAUSED,
                status="paused",
                detail={"approval_digest": draft_digest},
            )
        report = self._report(record, status="paused")
        record["report"] = report.to_dict()
        self.journal.save(record)
        return report

    async def _run_chapter_saga(
        self,
        request: ChapterRequest,
        record,
        key: str,
        verbose: bool,
        state: _ChapterSagaState,
    ) -> None:
        """Execute checkpoint, graph, Workspace, verification, and marker phases.

        Args:
            request: Approved request carrying the exact text, chapter/world scope,
                and reviewed Workspace derivations.
            record: Mutable journal mapping for this attempt; phase updates are saved
                as the saga advances.
            key: Idempotency key shared with the Git checkpoint and graph marker.
            verbose: Whether MemoryAgent diagnostics may be emitted.
            state: Mutable per-attempt artifacts updated with checkpoint, extraction,
                verification, Workspace, evaluation, and usage evidence.

        Returns:

            None. Graph, Workspace, verification, and journal effects update the state.

        Example:
            For an approved chapter-12 request, the caller runs this saga inside ``execute``; the chapter text is checkpointed and written before extraction, derived Workspace files are verified, and only then are the Workspace revision and graph marker committed."""
        initial_window = self._checkpoint_chapter(request, record, key, state)
        def observe(target, temporary):
            self.checkpoints.record_replacement(key, target, temporary)

        with self.workspace.vfs.observe_atomic_writes(observe):
            with self.memory.chapter_unit_of_work() as graph:
                self._commit_chapter_text(request, record, state)
                memory_result = await self._project_chapter_graph(
                    request, record, graph, initial_window, verbose, state
                )
                self._derive_chapter_workspace(request, record, state)
                await self._verify_chapter_projection(
                    request, record, memory_result, state
                )
                self._commit_workspace_and_graph(request, record, graph, key, state)

    def _checkpoint_chapter(
        self,
        request: ChapterRequest,
        record,
        key: str,
        state: _ChapterSagaState,
    ):
        """Create the recovery base and load the prior Agent window.

        Args:
            request: Validated request providing novel/world scope for the previous
                MemoryAgent prompt window.
            record: Mutable journal record advanced to ``CHECKPOINTED`` after the
                checkpoint is created.
            key: Exact request idempotency key used to identify the checkpoint.
            state: Saga state receiving the checkpoint metadata for rollback.

        Returns:

            The persisted MemoryAgent prompt window for this novel and scope.

        Example:
            Before writing the approved chapter-12 text, the saga creates a Git snapshot under its request key and loads the ``tcjbf`` memory window for active world ``W0``."""
        state.checkpoint = self.checkpoints.create(key)
        initial_window = self.memory_sessions.load(
            request.novel_id,
            tuple(request.active_world_ids),
            request.primary_world_id,
        )
        self._transition(record, ChapterPhase.CHECKPOINTED)
        return initial_window

    def _commit_chapter_text(
        self,
        request: ChapterRequest,
        record,
        state: _ChapterSagaState,
    ) -> None:
        """Write approved prose inside the open chapter saga.

        Args:
            request: Approved request supplying chapter number, volume, exact prose,
                and optional title.
            record: Journal record whose phase advances to ``TEXT_COMMITTED`` after
                the Workspace text write succeeds.
            state: Saga state that receives the Workspace chapter path.

        Returns:

            None. The text path is added to ``state.workspace_outputs``.

        Example:
            In the approved chapter-12 saga, this writes the exact supplied prose to the Workspace chapter path and records that path before graph extraction starts."""
        self.workspace.step_commit_text(
            request.chapter,
            request.volume,
            request.text,
            title=request.title,
        )
        state.workspace_outputs.append(
            self.workspace.vfs.chapter_path(request.chapter, request.volume)
        )
        self._transition(record, ChapterPhase.TEXT_COMMITTED)

    async def _project_chapter_graph(
        self,
        request: ChapterRequest,
        record,
        graph,
        initial_window,
        verbose: bool,
        state: _ChapterSagaState,
    ):
        """Invoke MemoryAgent and capture graph projection evidence.

        Args:
            request: Approved chapter request supplying novel, world scope and
                chapter location. Extraction uses committed readback, not request text.
            record: Journal identity for the current attempt.
            graph: Active graph unit of work opened by ``_run_chapter_saga``.
            initial_window: Prior bounded MemoryAgent context loaded before graph
                writes begin.
            verbose: Whether the extraction invocation may emit diagnostics.
            state: Per-attempt collector for raw changes, safe traces, correlations,
                and usage counters.

        Returns:

            The completed MemoryAgent result.

        Raises:
            ChapterExecutionError: If MemoryAgent does not complete successfully.

        Example:
            For chapter 12 of ``tcjbf``, this installs the scoped MemoryAgent against the open graph unit of work, invokes it on the approved text and prior ``W0`` window, then returns its completed extraction result for Workspace derivation."""
        memory_context = ChapterMemoryContext.from_workspace(
            self.workspace, request, initial_window,
            world_directory=graph.reader.list_worlds(novel_id=request.novel_id),
        )
        state.memory_context = memory_context
        factory_kwargs = {
            "novel_id": request.novel_id,
            "primary_world_id": request.primary_world_id,
            "active_world_ids": tuple(request.active_world_ids),
            "initial_window": initial_window,
            "memory_context": memory_context,
        }
        parameters = inspect.signature(self.memory_agent_factory).parameters
        if "memory_context" not in parameters and not any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        ):
            # Keep old offline/test factories usable while the production
            # MemoryAgent adopts the narrow context port.
            factory_kwargs.pop("memory_context")
        memory_agent = self.memory_agent_factory(graph.reader, graph.writer, **factory_kwargs)
        state.memory_agent = memory_agent
        from orchestration.evidence import FileReviewReceipts, SentenceEvidence, WorkspaceBodies
        memory_agent.configure_evidence(
            SentenceEvidence(WorkspaceBodies(self.workspace.chapters),
                             committed=lambda chapter: chapter in self.workspace.extracts.list_extracts()),
            FileReviewReceipts(self.workspace.vfs.root, record["idempotency_key"]),
            record["idempotency_key"],
        )
        evaluation_bridge = None
        if self.evaluation_runner is not None and hasattr(memory_agent, "hooks"):
            evaluation_bridge = AgentEvaluationBridge(self.evaluation_runner)
            evaluation_bridge.install(memory_agent.hooks)
        invocation = memory_agent.create_invocation(
            self.workspace.chapters.read(request.chapter, request.volume),
            mode="extract",
            metadata={"chapter_id": f"ch.{request.chapter}"},
        )
        memory_result = await memory_agent.invoke(invocation, verbose=verbose)
        if evaluation_bridge is not None:
            state.evaluation["agent"] = evaluation_bridge.summary()
        state.correlations.update({
            "memory_invocation_id": str(getattr(invocation, "invocation_id", "")),
            "memory_agent_run_id": str(memory_result.output.get("run_id", "")),
        })
        state.tool_calls = bounded_tool_calls(
            memory_result.output.get("tool_calls", ())
        )
        state.model_turns = bounded_model_turns(
            memory_result.output.get("model_turns", ())
        )
        tool_runtime = getattr(memory_agent, "tool_runtime", None)
        state.runtime_events = [
            dict(event) for event in getattr(tool_runtime, "audit_events", ())
        ]
        record["operation_audit"] = list(memory_result.output.get("operation_audit", ()))
        record["extraction_diagnostics"] = dict(memory_result.output.get("extraction_diagnostics", {}))
        record["review_fallback_summary"] = dict(memory_result.output.get("review_fallback_summary", {}))
        if memory_result.status != "completed":
            message = (
                memory_result.error.message
                if memory_result.error is not None
                else memory_result.status
            )
            raise ChapterExecutionError(message, phase=ChapterPhase.GRAPH_PROJECTED)

        raw_changes = list(memory_result.output.get("changes", []))
        # Writer merge records intentionally retain the absorbed UID for audit,
        # while every later record in this chapter must point at the surviving
        # UID before the immutable extract is persisted.
        state.changes = normalize_merge_changes(raw_changes, request.primary_world_id)
        state.wiki_reference_maps = merged_reference_maps(
            [*self.workspace.corrections.novel_merges(request.novel_id), *raw_changes],
            request.primary_world_id,
        )
        state.wiki_changes = self._collect_wiki_changes(memory_result, memory_context)
        state.wiki_changes = self._remap_wiki_entity_refs(
            state.wiki_changes,
            state.wiki_reference_maps,
            active_world_ids=tuple(request.active_world_ids),
        )
        state.correlations["collision_dispositions"] = [
            dict(item) for item in memory_result.output.get("collision_candidates", ())
            if isinstance(item, dict)
        ]
        state.correlations["wiki_proposals"] = [
            {"source_range": dict(item.get("source_range", {})),
             "storyline_updates": len(item.get("storyline_updates", ())),
             "foreshadow_add": len(item.get("foreshadow_add", ())),
             "foreshadow_pay": len(item.get("foreshadow_pay", ())),
             "foreshadow_abandon": len(item.get("foreshadow_abandon", ())),}
            for item in state.wiki_changes
        ]
        memory_agent.verify_changes(state.changes)
        for change in state.changes:
            name = type(change).__name__
            state.graph_changes[name] = state.graph_changes.get(name, 0) + 1
        state.update_shape = summarize_update_shape(state.changes)
        state.usage = dict(getattr(memory_agent, "last_run_usage", {}) or {})
        self._transition(
            record,
            ChapterPhase.GRAPH_PROJECTED,
            detail={
                "change_counts": state.graph_changes,
                "wiki_proposal_count": len(state.wiki_changes),
            },
        )
        return memory_result

    @staticmethod
    def _remap_wiki_entity_refs(proposals, reference_maps, *, active_world_ids):
        """Project explicit Wiki entity UID references through world-aware merges.

        Wiki foreshadow records currently do not carry a world column.  A
        world-less UID is therefore rewritten only when the active single-world
        scope is unambiguous, or when every active world independently resolves
        it to the same survivor.  A merge visible in only one of several active
        worlds is rejected instead of silently rewriting a W1 reference using a
        W0 mapping.
        """

        def resolve(uid, source_world):
            if not isinstance(uid, str) or not uid:
                return uid
            worlds = (source_world,) if source_world else tuple(active_world_ids)
            resolved = {
                refs.resolve_entity(uid) if refs else uid
                for world in worlds
                for refs in (merge_reference_for_world(reference_maps, world),)
            }
            if len(resolved) != 1:
                raise ChapterExecutionError(
                    f"ambiguous world-less Wiki entity reference {uid!r}; provide source_range.world_id",
                    phase=ChapterPhase.GRAPH_PROJECTED,
                )
            return resolved.pop()

        result = []
        for proposal in proposals:
            item = json.loads(json.dumps(proposal, ensure_ascii=False, default=str))
            source = item.get("source_range") or {}
            source_world = source.get("world_id")
            if source_world and source_world not in active_world_ids:
                raise ChapterExecutionError(
                    f"Wiki source world {source_world!r} is outside the active chapter scope",
                    phase=ChapterPhase.GRAPH_PROJECTED,
                )
            for addition in item.get("foreshadow_add", ()):
                if not isinstance(addition, Mapping):
                    continue
                if isinstance(addition, dict) and isinstance(addition.get("entities"), list):
                    addition["entities"] = [
                        resolve(uid, source_world) for uid in addition["entities"]
                    ]
            result.append(item)
        return result

    @staticmethod
    def _collect_wiki_changes(memory_result, memory_context: ChapterMemoryContext) -> list[dict]:
        """Collect validated Wiki proposals emitted during one MemoryAgent run.

        The context is the authoritative proposal sink because a model output can
        be retried or summarized by the Agent kernel.  ``wiki_changes`` and
        ``wiki_proposals`` output keys remain accepted for compatibility with a
        custom MemoryAgent, but each external record is passed through the same
        context validator before the orchestrator sees it.
        """

        proposals = [dict(item) for item in memory_context.pending_wiki_changes]
        output = getattr(memory_result, "output", {}) or {}
        for key in ("wiki_changes", "wiki_proposals"):
            candidate = output.get(key)
            if not candidate:
                continue
            if isinstance(candidate, Mapping):
                candidate = [candidate]
            if not isinstance(candidate, (list, tuple)):
                raise ChapterExecutionError(
                    f"MemoryAgent {key} must be a list", phase=ChapterPhase.GRAPH_PROJECTED,
                )
            existing = {
                json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
                for item in memory_context.pending_wiki_changes
            }
            for item in candidate:
                if not isinstance(item, Mapping):
                    raise ChapterExecutionError(
                        f"MemoryAgent {key} contains a non-object proposal",
                        phase=ChapterPhase.GRAPH_PROJECTED,
                    )
                # A custom agent may return a proposal in its result rather than
                # using the bound submit tool.  Revalidate it here; no arbitrary
                # Wiki write is accepted merely because it appears in output.
                marker = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
                if marker in existing:
                    continue
                try:
                    memory_context.submit_wiki_changes(item)
                    existing.add(marker)
                except (TypeError, ValueError) as error:
                    raise ChapterExecutionError(
                        f"invalid Wiki proposal: {error}", phase=ChapterPhase.GRAPH_PROJECTED,
                    ) from error
            proposals = [dict(item) for item in memory_context.pending_wiki_changes]
        return proposals

    @staticmethod
    def _merge_wiki_derivation(request, proposals):
        """Fold validated MemoryAgent Wiki proposals into reviewed projections.

        Proposal source evidence is retained in the run diagnostics, while the
        existing Workspace tools receive only their typed derivation fields.  The
        operation is deterministic and preserves the caller's already-approved
        values; it does not let a proposal replace the approved summary or plan.
        """

        if not proposals:
            return request.derivation

        def extend_unique(original, additions):
            result = list(original)
            for item in additions:
                if item not in result:
                    result.append(item)
            return tuple(result)

        return replace(
            request.derivation,
            storylines_touched=extend_unique(
                request.derivation.storylines_touched,
                (item for proposal in proposals for item in proposal.get("storylines_touched", ())),
            ),
            storyline_updates=extend_unique(
                request.derivation.storyline_updates,
                (item for proposal in proposals for item in proposal.get("storyline_updates", ())),
            ),
            foreshadow_add=extend_unique(
                request.derivation.foreshadow_add,
                (item for proposal in proposals for item in proposal.get("foreshadow_add", ())),
            ),
            foreshadow_pay=extend_unique(
                request.derivation.foreshadow_pay,
                (item for proposal in proposals for item in proposal.get("foreshadow_pay", ())),
            ),
            foreshadow_abandon=extend_unique(
                request.derivation.foreshadow_abandon,
                (item for proposal in proposals for item in proposal.get("foreshadow_abandon", ())),
            ),
        )

    def _derive_chapter_workspace(
        self,
        request: ChapterRequest,
        record,
        state: _ChapterSagaState,
    ) -> None:
        """Materialize extracts and derived Workspace projections.

        Args:
            request: Approved chapter request containing caller-reviewed summary,
                entity, storyline, foreshadow, and next-plan projections.
            record: Current journal record receiving the ``WORKSPACE_DERIVED`` phase.
            state: Saga state containing graph changes used by fallback summary
                extraction and accumulating every derived output path.

        Returns:

            None. Derived Workspace files are written from the supplied derivation.

        Example:
            After chapter 12 extraction, supplied storyline advances and foreshadow payments are written through Workspace tools; if summary text is empty, the orchestrator uses its bounded chapter-text fallback."""
        direct_derivation = {
            "source_range": {
                "chapter": request.chapter,
                "start": 0,
                "end": len(request.text),
                "revision": _digest_text(request.text),
                "world_id": request.primary_world_id,
            },
            "foreshadow_add": tuple(request.derivation.foreshadow_add),
        }
        if request.derivation.foreshadow_add and state.wiki_reference_maps:
            direct_derivation = self._remap_wiki_entity_refs(
                [direct_derivation], state.wiki_reference_maps,
                active_world_ids=tuple(request.active_world_ids),
            )[0]
        direct_request = replace(
            request,
            derivation=replace(
                request.derivation,
                foreshadow_add=tuple(direct_derivation.get("foreshadow_add", ())),
            ),
        )
        derivation = self._merge_wiki_derivation(direct_request, state.wiki_changes)
        self._validate_workspace_wiki_derivation(derivation)
        entities = list(derivation.entities) or self._entity_mentions(
            state.changes
        )
        summary = derivation.summary or request.text.strip()[:800]
        self.workspace_tools.commit_summary(
            request.chapter,
            request.volume,
            summary,
            entities,
            storylines_touched=list(derivation.storylines_touched),
            title=request.title,
        )
        state.workspace_outputs.append(
            self.workspace.vfs.chapter_summary_path(request.chapter)
        )
        if derivation.storyline_updates:
            self.workspace_tools.advance_storylines(
                request.chapter,
                list(derivation.storyline_updates),
            )
        foreshadow_before = {
            str(item_id): self.workspace.foreshadowing.get(str(item_id))
            for item_id in derivation.foreshadow_pay
        }
        foreshadow_before.update({
            str(item.get("id")): self.workspace.foreshadowing.get(str(item.get("id")))
            for item in derivation.foreshadow_abandon
            if item.get("id")
        })
        if any((
            derivation.foreshadow_add,
            derivation.foreshadow_pay,
            derivation.foreshadow_abandon,
        )):
            self.workspace_tools.update_foreshadowing(
                request.chapter,
                add=list(derivation.foreshadow_add),
                pay=list(derivation.foreshadow_pay),
                abandon=list(derivation.foreshadow_abandon),
            )
        # Wiki writes are now complete and still inside the chapter saga.  Their
        # typed provenance records become part of the same authoritative extract
        # before it is persisted; a Wiki failure therefore cannot leave a graph
        # extract claiming that the corresponding Wiki change happened.
        applied_wiki_proposals = list(state.wiki_changes)
        proposal_add_ids = {
            str(item.get("id")) for proposal in state.wiki_changes
            for item in proposal.get("foreshadow_add", ()) if item.get("id")
        }
        proposal_pay_ids = {
            str(item) for proposal in state.wiki_changes
            for item in proposal.get("foreshadow_pay", ())
        }
        proposal_abandon_ids = {
            str(item.get("id")) for proposal in state.wiki_changes
            for item in proposal.get("foreshadow_abandon", ()) if item.get("id")
        }
        direct_additions = [
            item for item in derivation.foreshadow_add
            if str(item.get("id")) not in proposal_add_ids
            and self.workspace.foreshadowing.get(str(item.get("id"))) is not None
        ]
        direct_payments = [
            item_id for item_id in derivation.foreshadow_pay
            if str(item_id) not in proposal_pay_ids
            if foreshadow_before.get(str(item_id)) is not None
            and foreshadow_before[str(item_id)].status == "open"
            and (current := self.workspace.foreshadowing.get(str(item_id))) is not None
            and current.status == "paid"
            and current.paid_chapter == request.chapter
        ]
        direct_abandonments = [
            item for item in derivation.foreshadow_abandon
            if str(item.get("id")) not in proposal_abandon_ids
            if (before := foreshadow_before.get(str(item.get("id")))) is not None
            and before.status == "open"
            and (current := self.workspace.foreshadowing.get(str(item.get("id")))) is not None
            and current.status == "abandoned"
            and current.abandoned_chapter == request.chapter
        ]
        if any((derivation.storyline_updates, direct_additions, direct_payments, direct_abandonments)):
            # Legacy host-reviewed derivations predate the source-bound submit
            # tool.  Keep them auditable as full-chapter evidence rather than
            # dropping their Wiki effects from the authoritative extract.
            applied_wiki_proposals.append({
                "source_range": {
                    "chapter": request.chapter,
                    "start": 0,
                    "end": len(request.text),
                    "revision": _digest_text(request.text),
                    "world_id": request.primary_world_id,
                },
                "storyline_updates": tuple(derivation.storyline_updates),
                "foreshadow_add": tuple(direct_additions),
                "foreshadow_pay": tuple(direct_payments),
                "foreshadow_abandon": tuple(direct_abandonments),
            })
        state.changes.extend(self._wiki_change_records(request, applied_wiki_proposals))
        merge_paths, wiki_references = self.workspace.sync_novel_merge_references(
            state.changes, novel_id=request.novel_id,
        )
        state.workspace_outputs.extend(merge_paths)
        state.workspace_outputs.extend(dict.fromkeys(item["source_path"] for item in wiki_references))
        state.changes.extend(
            WikiMemoryChanged(
                novel_id=request.novel_id,
                operation="identity_reference_rebound",
                entry_id=item["item_id"],
                source_range={"chapter": request.chapter},
            )
            for item in wiki_references
        )
        self.workspace_tools.commit_extract(request.chapter, state.changes)
        state.workspace_outputs.append(self.workspace.vfs.extract_path(request.chapter))
        self.workspace.step_update_outline(request.chapter, request.volume)
        if derivation.next_plan:
            self.workspace_tools.write_next_plan(derivation.next_plan)
        self.workspace.step_refresh_memory(request.chapter)
        self._transition(
            record,
            ChapterPhase.WORKSPACE_DERIVED,
            detail={"outputs": list(state.workspace_outputs)},
        )

    def _validate_workspace_wiki_derivation(self, derivation) -> None:
        """Reject direct/legacy Wiki projections that could corrupt lifecycle state."""

        for item in derivation.foreshadow_add:
            if not isinstance(item, Mapping) or not item.get("id") or not item.get("description"):
                raise ChapterExecutionError("foreshadow add requires id and description", phase=ChapterPhase.GRAPH_PROJECTED)
            for field_name in ("planted_chapter", "expected_payoff_start", "expected_payoff_end"):
                if type(item.get(field_name)) is not int or item[field_name] <= 0:
                    raise ChapterExecutionError(f"foreshadow add requires {field_name}", phase=ChapterPhase.GRAPH_PROJECTED)
            if item["expected_payoff_start"] > item["expected_payoff_end"]:
                raise ChapterExecutionError("foreshadow payoff start exceeds end", phase=ChapterPhase.GRAPH_PROJECTED)
        additions = [str(item.get("id")) for item in derivation.foreshadow_add if item.get("id")]
        payments = [str(item) for item in derivation.foreshadow_pay]
        abandonments = [str(item.get("id")) for item in derivation.foreshadow_abandon if item.get("id")]
        storyline_ids = [str(item.get("storyline_id")) for item in derivation.storyline_updates if item.get("storyline_id")]
        if len(additions) != len(set(additions)):
            raise ChapterExecutionError("duplicate foreshadow add", phase=ChapterPhase.GRAPH_PROJECTED)
        if len(payments) != len(set(payments)):
            raise ChapterExecutionError("duplicate foreshadow pay", phase=ChapterPhase.GRAPH_PROJECTED)
        if len(abandonments) != len(set(abandonments)):
            raise ChapterExecutionError("duplicate foreshadow abandon", phase=ChapterPhase.GRAPH_PROJECTED)
        if set(payments) & set(abandonments):
            raise ChapterExecutionError("the same foreshadow cannot be paid and abandoned", phase=ChapterPhase.GRAPH_PROJECTED)
        if len(storyline_ids) != len(set(storyline_ids)):
            raise ChapterExecutionError("duplicate storyline update", phase=ChapterPhase.GRAPH_PROJECTED)
        for item_id in additions:
            if self.workspace.foreshadowing.get(item_id) is not None:
                raise ChapterExecutionError(f"foreshadow already exists: {item_id}", phase=ChapterPhase.GRAPH_PROJECTED)
        for item_id in payments + abandonments:
            current = self.workspace.foreshadowing.get(item_id)
            if current is None:
                raise ChapterExecutionError(f"unknown foreshadow id: {item_id}", phase=ChapterPhase.GRAPH_PROJECTED)
            if current.status != "open":
                raise ChapterExecutionError(f"foreshadow is not open: {item_id}", phase=ChapterPhase.GRAPH_PROJECTED)

    @staticmethod
    def _wiki_change_records(request: ChapterRequest, proposals) -> list[WikiMemoryChanged]:
        """Create typed extract records for Wiki items applied in this chapter."""

        timestamp = utc_now()
        records: list[WikiMemoryChanged] = []
        for proposal in proposals:
            source = dict(proposal.get("source_range") or {})
            world_id = str(source.get("world_id") or request.primary_world_id)
            for item in proposal.get("foreshadow_add", ()):
                records.append(WikiMemoryChanged(
                    timestamp=timestamp, novel_id=request.novel_id,
                    world_id=world_id, operation="foreshadow_added",
                    entry_id=str(item.get("id", "")), source_range=source,
                ))
            for entry_id in proposal.get("foreshadow_pay", ()):
                records.append(WikiMemoryChanged(
                    timestamp=timestamp, novel_id=request.novel_id,
                    world_id=world_id, operation="foreshadow_paid",
                    entry_id=str(entry_id), source_range=source,
                ))
            for item in proposal.get("foreshadow_abandon", ()):
                records.append(WikiMemoryChanged(
                    timestamp=timestamp, novel_id=request.novel_id,
                    world_id=world_id, operation="foreshadow_abandoned",
                    entry_id=str(item.get("id", "")), source_range=source,
                ))
            for item in proposal.get("storyline_updates", ()):
                records.append(WikiMemoryChanged(
                    timestamp=timestamp, novel_id=request.novel_id,
                    world_id=world_id, operation="storyline_advanced",
                    entry_id=str(item.get("storyline_id", "")), source_range=source,
                ))
        return records

    async def _verify_chapter_projection(
        self,
        request: ChapterRequest,
        record,
        memory_result,
        state: _ChapterSagaState,
    ) -> None:
        """Run deterministic and injected pre-commit verification.

        Args:
            request: Approved request whose prose, chapter number, and volume are
                checked against Workspace state.
            record: Mutable journal record supplying evaluator run and chapter IDs.
            memory_result: Completed extraction result with status, output window
                policy, and optional coverage-gap data.
            state: Per-attempt state receiving deterministic checks and evaluation
                findings before the verified phase is journaled.

        Raises:
            ChapterExecutionError: If required verification or evaluation fails.

        Returns:

            None. Verification/evaluation mappings are stored in ``state``.

        Example:
            Before committing chapter 12, this stores text/extract/summary/window checks, sends their bounded evidence to the pre-commit evaluator when configured, and raises ``ChapterExecutionError`` if a required check fails."""
        state.verification = self._verify(request, memory_result)
        if not state.verification["ok"]:
            raise ChapterExecutionError(
                f"verification failed: {state.verification}",
                phase=ChapterPhase.VERIFIED,
            )
        pre_commit = await self._evaluate(
            EvaluationPhase.PRE_COMMIT,
            record,
            request,
            {
                "verification": state.verification,
                "scope": {
                    "novel_id": request.novel_id,
                    "primary_world_id": request.primary_world_id,
                    "active_world_ids": list(request.active_world_ids),
                },
                "memory_status": memory_result.status,
                "window_policy": memory_result.output.get("window_policy", {}),
                "coverage_gaps": memory_result.output.get("coverage_gaps", {}),
                "gate_retries": memory_result.output.get("gate_retries", 0),
                "graph_changes": state.graph_changes,
                "change_count": len(state.changes),
                "workspace_output_count": len(state.workspace_outputs),
                "usage": state.usage,
            },
        )
        if pre_commit is not None:
            state.evaluation["pre_commit"] = pre_commit
            if pre_commit["decision"] == "fail":
                blocking = [
                    finding["evaluator_id"]
                    for finding in pre_commit["findings"]
                    if finding["required"]
                    and finding["status"] in {"fail", "unknown"}
                ]
                raise ChapterExecutionError(
                    f"required pre-commit evaluation failed: {blocking}",
                    phase=ChapterPhase.VERIFIED,
                )
        self._transition(
            record,
            ChapterPhase.VERIFIED,
            detail={"checks": state.verification},
        )

    def _commit_workspace_and_graph(
        self,
        request: ChapterRequest,
        record,
        graph,
        key: str,
        state: _ChapterSagaState,
    ) -> None:
        """Commit the verified Workspace revision and graph marker.

        Args:
            request: Approved request supplying the novel/world identity and chapter
                text digest that must match the graph commit marker.
            record: Mutable journal record containing the Git checkpoint/commit IDs.
            graph: Active graph unit of work whose commit marker is written atomically
                with extracted graph changes.
            key: Exact chapter idempotency key associated with this Workspace snapshot.
            state: Saga artifacts supplying Workspace revision and accumulating commit
                warnings.

        Returns:

            None. The verified Workspace commit and graph marker are committed.

        Example:
            Once chapter-12 verification passes, the saga records ``FINALIZING``, commits the Workspace revision, and writes the graph marker with that revision and the request's text digest in the same graph unit of work."""
        if state.memory_agent is not None:
            state.memory_agent.verify_changes(state.changes)
        checkpoint = self.checkpoints.commit(
            key,
            f"Zhijuan {request.novel_id} ch.{request.chapter}",
            verified_writes=True,
        )
        state.checkpoint = checkpoint
        change_digest = _digest_text(json.dumps(
            [_change_payload(change) for change in state.changes],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ))
        candidate = self._report(
            record,
            status="finalizing",
            graph_changes=state.graph_changes,
            update_shape=state.update_shape,
            tool_calls=state.tool_calls,
            model_turns=state.model_turns,
            workspace_outputs=state.workspace_outputs,
            usage=state.usage,
            correlations=state.correlations,
            runtime_events=state.runtime_events,
            verification=state.verification,
            evaluation=state.evaluation,
        )
        record["report"] = candidate.to_dict()
        self._transition(
            record,
            ChapterPhase.FINALIZING,
            status="finalizing",
            detail={
                "change_digest": change_digest,
                "workspace_base": checkpoint["base_commit"],
                "workspace_commit": checkpoint["workspace_commit"],
            },
        )
        marker = GraphCommitMarker(
            idempotency_key=key,
            run_id=record["run_id"],
            chapter_id=record["chapter_id"],
            novel_id=request.novel_id,
            primary_world_id=request.primary_world_id,
            active_world_ids=tuple(request.active_world_ids),
            workspace_base=checkpoint["base_commit"],
            workspace_commit=checkpoint["workspace_commit"],
            change_digest=change_digest,
        )
        marker.write(graph)
        state.warnings = graph.commit()
        state.graph_committed = True

    async def _finalize_chapter_saga(
        self,
        request: ChapterRequest,
        record,
        state: _ChapterSagaState,
    ) -> ChapterReport:
        """Persist the post-graph window, final journal state, and report.

        Args:
            request: Approved request supplying final report identity and scope.
            record: Journal record after graph/Workspace commit and marker validation.
            state: Completed saga artifacts used to assemble the report, persist the
                post-chapter MemoryAgent window, and run optional post-finalize eval.

        Returns:

            The finalized chapter report.

        Example:
            After chapter 12's graph marker commits, finalization persists the updated memory window, journals ``FINALIZED``, and returns a completed ``ChapterReport`` with ordered events and output paths."""

        memory_agent = state.memory_agent
        if memory_agent is None:
            raise ChapterExecutionError(
                "completed graph projection lost its MemoryAgent state",
                phase=ChapterPhase.FINALIZED,
            )
        self.memory_sessions.rebuild(request.novel_id, request.primary_world_id)
        self._maybe_fail(ChapterPhase.FINALIZED)
        self._transition(
            record,
            ChapterPhase.FINALIZED,
            status="completed",
            detail={"warnings": len(state.warnings)},
            inject=False,
        )
        report = self._report(
            record,
            status="completed",
            graph_changes=state.graph_changes,
            update_shape=state.update_shape,
            tool_calls=state.tool_calls,
            model_turns=state.model_turns,
            workspace_outputs=state.workspace_outputs,
            usage=state.usage,
            correlations=state.correlations,
            runtime_events=state.runtime_events,
            verification=state.verification,
            evaluation=state.evaluation,
            warnings=state.warnings,
        )
        record["report"] = report.to_dict()
        self.journal.save(record)

        post_finalize = await self._evaluate(
            EvaluationPhase.POST_FINALIZE,
            record,
            request,
            {
                "chapter_report": report.to_dict(),
                "verification": state.verification,
                "graph_changes": state.graph_changes,
                "workspace_output_count": len(state.workspace_outputs),
                "usage": state.usage,
            },
        )
        if post_finalize is not None:
            state.evaluation["post_finalize"] = post_finalize
            report = replace(report, evaluation=dict(state.evaluation))
            record["report"] = report.to_dict()
            self.journal.save(record)
        return report

    def _handle_chapter_failure(
        self,
        record,
        key: str,
        state: _ChapterSagaState,
        exc: Exception,
    ) -> ChapterReport:
        """Restore pre-commit state or report marker-owned recovery.

        Args:
            record: Journal mapping describing the last durable phase and report identity.
            key: Request idempotency key for restoring the pre-chapter Workspace snapshot.
            state: Partial artifacts indicating whether the graph marker committed and
                what can safely be included in the failure report.
            exc: Original exception raised by checkpoint, graph, Workspace, or
                verification work.

        Returns:

            A failed or recovery-required chapter report.

        Example:
            If chapter-12 extraction fails before the graph marker, the handler restores the checkpoint and returns a failed report; if the marker already owns the commit, it reports recovery-required instead of rolling back committed graph data."""

        if self._preserve_chapter_workspace(record, key, state.graph_committed):
            # Neo4j is already durable, so rolling Workspace back here would
            # create cross-store disagreement.  Preserve files and require a
            # replay, which confirms the marker and finishes the journal.
            return self._report(
                record,
                status="recovery_required",
                graph_changes=state.graph_changes,
                update_shape=state.update_shape,
                tool_calls=state.tool_calls,
                model_turns=state.model_turns,
                workspace_outputs=state.workspace_outputs,
                usage=state.usage,
                correlations=state.correlations,
                runtime_events=state.runtime_events,
                verification=state.verification,
                evaluation=state.evaluation,
                recovery_actions=("resume_finalizing_from_graph_marker",),
                warnings=state.warnings,
                error={"type": type(exc).__name__, "message": str(exc)[:2_000]},
            )

        recovery_actions = []
        restore_failed = False
        try:
            # Before graph commit, whole-chapter rollback is safe: the graph
            # transaction is gone and this restores every managed file, not
            # just the chapter text.
            if state.checkpoint is None and isinstance(exc, WorkspaceRestoreConflict):
                recovery_actions.append("workspace_unchanged")
            else:
                self.checkpoints.restore(key)
                recovery_actions.append("workspace_restored")
        except Exception as restore_exc:
            restore_failed = True
            if isinstance(restore_exc, WorkspaceRestoreConflict):
                recovery_actions.append(f"workspace_restore_conflict:{restore_exc.reason}")
            else:
                recovery_actions.append(f"workspace_restore_failed:{type(restore_exc).__name__}")
        error_phase = getattr(exc, "phase", record.get("phase", "unknown"))
        failure_status = "recovery_required" if restore_failed else "failed"
        self._transition(
            record,
            ChapterPhase.FAILED,
            status=("recovery_required" if restore_failed else "rolled_back"),
            detail={
                "error_type": type(exc).__name__,
                "error_phase": str(error_phase),
                "recovery_actions": recovery_actions,
            },
        )
        report = self._report(
            record,
            status=failure_status,
            graph_changes=state.graph_changes,
            update_shape=state.update_shape,
            tool_calls=state.tool_calls,
            model_turns=state.model_turns,
            workspace_outputs=state.workspace_outputs,
            usage=state.usage,
            correlations=state.correlations,
            runtime_events=state.runtime_events,
            verification=state.verification,
            evaluation=state.evaluation,
            recovery_actions=recovery_actions,
            error={
                "type": type(exc).__name__,
                "message": str(exc)[:2_000],
                "phase": str(error_phase),
            },
        )
        record["report"] = report.to_dict()
        self.journal.save(record)
        return report

    def _preserve_chapter_workspace(self, record: dict, key: str, graph_committed: bool) -> bool:
        """Keep files when a graph commit succeeded or its outcome is unavailable."""
        if graph_committed:
            return True
        if record.get("phase") != ChapterPhase.FINALIZING.value:
            return False
        try:
            return self.memory.get_orchestration_commit(record["novel_id"], key) is not None
        except Exception:
            return True
