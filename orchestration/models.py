"""Project-owned contracts for the canonical chapter orchestrator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from collections.abc import Mapping
from copy import deepcopy
from typing import Any, Protocol


class ChapterPhase(str, Enum):
    """Name the durable phases of one chapter commit saga.

    These values record the orchestrator's write progression, not MainAgent chat
    states. Approval/pause phases precede chapter writes; checkpoint, text,
    graph, derived Workspace, verification, and finalization phases describe the
    commit saga and its recovery boundary.

    Example:
        After the exact approved chapter text is checkpointed and written,
        ``ChapterPhase.TEXT_COMMITTED.value`` is ``"TEXT_COMMITTED"``.
    """

    # Planning/import and approval are side-effect free with respect to chapter
    # prose, graph knowledge, and derived Workspace artifacts.
    PREPARED = "PREPARED"
    DRAFTED = "DRAFTED"
    QUALITY_PASSED = "QUALITY_PASSED"
    USER_APPROVED = "USER_APPROVED"
    PAUSED = "PAUSED"

    # Persistent work starts only after the exact Workspace checkpoint exists.
    CHECKPOINTED = "CHECKPOINTED"
    TEXT_COMMITTED = "TEXT_COMMITTED"
    GRAPH_PROJECTED = "GRAPH_PROJECTED"
    WORKSPACE_DERIVED = "WORKSPACE_DERIVED"
    VERIFIED = "VERIFIED"

    # FINALIZING brackets the Neo4j commit crash window.  Recovery checks the
    # transaction-local graph marker to decide whether to restore or finalize.
    FINALIZING = "FINALIZING"
    FINALIZED = "FINALIZED"
    FAILED = "FAILED"


class ChapterProgressSink(Protocol):
    """Observe saved saga transitions without owning their transactions.

    Implementations must not raise: progress display cannot roll back canonical
    effects. The returned ChapterReport remains the authoritative final result.
    """

    def publish(self, event: ChapterEvent) -> None: ...


@dataclass(frozen=True)
class ChapterDerivation:
    """Carry caller-reviewed Workspace projections to commit beside chapter prose.

    The orchestrator does not invent these creative decisions. Empty values let it
    use its normal fallback for summary/entity mentions; populated values are sent
    to the corresponding Workspace tool methods during derivation.

    Attributes:
        summary: Markdown summary text; empty defaults to the first 800 stripped
            characters of the chapter prose in the orchestrator.
        entities: Entity mention mappings with ``uid`` and ``name`` keys, used for
            the chapter summary; empty falls back to entities from graph changes.
        storylines_touched: Storyline IDs associated with the chapter summary.
        storyline_updates: Advance mappings passed to ``WorkspaceToolLayer``; each
            has ``storyline_id`` and ``new_beats`` and may replace ``current_state``,
            ``open_hook``, or ``status``.
        foreshadow_add: New foreshadow mappings passed to the Workspace tool layer.
        foreshadow_pay: Foreshadow IDs to mark paid in this chapter.
        foreshadow_abandon: ID/reason mappings for hooks intentionally abandoned.
        next_plan: Replacement text for the next-chapter plan; empty skips that
            write.

    Args:
        summary: Reviewed summary Markdown, or empty to use the orchestrator's
            bounded chapter-text fallback.
        entities: Tuple of ``{"uid": actual_graph_uid, "name": "嬴政"}`` mappings.
        storylines_touched: Storyline IDs, such as ``("qin_unification",)``.
        storyline_updates: Mapping entries following the Workspace advance tool
            contract; ``new_beats`` contains ``StorylineBeat`` objects for the
            current chapter.
        foreshadow_add: New hook mappings using the Workspace foreshadowing tool's
            input fields.
        foreshadow_pay: Existing hook IDs resolved by this chapter.
        foreshadow_abandon: Mappings identifying a hook and a reason to stop
            tracking it.
        next_plan: Reviewed prose for the next chapter's plan.

    Example:
        ``derivation = ChapterDerivation(summary="李斯提出焚书主张，秦始皇下令执行。", storylines_touched=("qin_unification",), next_plan="写出焚书令传到郡县后的执行情况。")`` supplies reviewed summary and plan text without inventing graph entity IDs.
    """

    summary: str = ""
    entities: tuple[dict[str, str], ...] = ()
    storylines_touched: tuple[str, ...] = ()
    storyline_updates: tuple[dict[str, Any], ...] = ()
    foreshadow_add: tuple[dict[str, Any], ...] = ()
    foreshadow_pay: tuple[str, ...] = ()
    foreshadow_abandon: tuple[dict[str, str], ...] = ()
    next_plan: str = ""


@dataclass(frozen=True)
class ChapterRequest:
    """Describe the exact novel-scoped chapter text and approved derivations to commit.

    The orchestrator validates positive chapter/volume, nonblank text, and
    ``NovelWorldScope``. ``approved=False`` is the default and pauses the saga for
    approval; approval applies to the exact requested text. This dataclass itself
    does not perform validation or normalize text.

    Attributes:
        novel_id: Novel/tenant identity.
        chapter: One-based chapter number; must be positive when executed.
        volume: One-based volume number; must be positive when executed.
        text: Exact chapter prose supplied for writing and graph extraction.
        title: Optional chapter title used in summary projection.
        primary_world_id: Primary world ID; defaults to ``"W0"``.
        active_world_ids: World scope included in extraction; defaults to
            ``("W0",)``.
        approved: Whether the caller has approved this exact text; defaults false.
        approved_brief: Immutable projection of the already authorized
            ``ChapterBrief``.  It is context for extraction, not a second approval
            input; defaults to an empty tuple.
        derivation: Caller-reviewed non-graph projections; defaults to a fresh
            empty ``ChapterDerivation``.

    Args:
        novel_id: Stable novel/tenant ID, such as ``"tcjbf"``.
        chapter: Positive chapter number, such as ``12``.
        volume: Positive volume number, such as ``1``.
        text: Exact chapter prose, for example the paragraph where Li Si proposes
            burning the books.
        title: Optional title shown in derived chapter summary data.
        primary_world_id: Primary world identifier, normally ``"W0"``.
        active_world_ids: Tuple of worlds to include in the chapter extraction.
        approved: False until the exact text is approved by its caller.
        approved_brief: Existing host-authorized brief fields carried into the
            extraction run without allowing the MemoryAgent to replace them.
        derivation: Reviewed summary/storyline/foreshadow/next-plan projections.

    Example:
        ``request = ChapterRequest(novel_id="tcjbf", chapter=12, volume=1, text="秦始皇三十四年，丞相李斯上书，请焚百家之书。", title="焚书令", approved=False)`` begins as an unapproved Qin-history chapter draft.
    """

    novel_id: str
    chapter: int
    volume: int
    text: str
    title: str = ""
    primary_world_id: str = "W0"
    active_world_ids: tuple[str, ...] = ("W0",)
    approved: bool = False
    derivation: ChapterDerivation = field(default_factory=ChapterDerivation)
    approved_brief: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        """Freeze the host-approved brief at the orchestration boundary.

        ``ChapterRequest`` is frozen, but a plain nested dictionary would still
        let a caller mutate the authorization context after the request was
        constructed.  The request accepts a JSON mapping for production replay
        and stores a deterministic tuple of copied key/value pairs internally.
        The original brief remains the source of truth in the host event log.
        """

        brief = self.approved_brief
        if isinstance(brief, Mapping):
            brief = tuple((str(key), deepcopy(value)) for key, value in brief.items())
        elif isinstance(brief, (list, tuple)):
            brief = tuple((str(item[0]), deepcopy(item[1])) for item in brief if isinstance(item, (list, tuple)) and len(item) == 2)
        else:
            raise TypeError("approved_brief must be a mapping or key/value pairs")
        object.__setattr__(self, "approved_brief", brief)


@dataclass(frozen=True)
class ChapterEvent:
    """Record one safe state transition in the durable chapter journal.

    Events identify the run, novel/chapter/world scope, phase, status, timestamp,
    and structured diagnostic detail. The dataclass does not redact detail itself;
    callers must keep it free of raw chapter prose and prompts.

    Attributes:
        run_id: Idempotent orchestration attempt ID.
        novel_id: Owning novel/tenant ID.
        chapter_id: Canonical chapter label, such as ``"ch.12"``.
        primary_world_id: Primary world ID used by the run.
        active_world_ids: Active world IDs captured for that event.
        idempotency_key: Stable chapter request key for replay detection.
        phase: Serialized ``ChapterPhase`` value.
        status: Status recorded at that phase, such as ``"active"``.
        timestamp: Event time string from the journal clock.
        detail: Safe structured phase metadata, such as derived output paths.

    Args:
        run_id: Durable orchestration run identity.
        novel_id: Owning novel/tenant identity.
        chapter_id: Canonical chapter ID.
        primary_world_id: Primary world ID.
        active_world_ids: World scope for the event.
        idempotency_key: Stable key for this chapter attempt.
        phase: Durable saga phase string.
        status: Phase status string.
        timestamp: Event timestamp as serialized by the journal.
        detail: Safe structured diagnostics; do not store chapter prose or prompts.

    Example:
        ``event = ChapterEvent(run_id="run-tcjbf-ch12", novel_id="tcjbf", chapter_id="ch.12", primary_world_id="W0", active_world_ids=("W0",), idempotency_key="tcjbf:1:12", phase="WORKSPACE_DERIVED", status="active", timestamp="2026-10-08T12:00:00+08:00", detail={"outputs": ["summaries/ch.00012.md"]})`` records a derived-output path without copying the chapter prose into the journal.
    """

    run_id: str
    novel_id: str
    chapter_id: str
    primary_world_id: str
    active_world_ids: tuple[str, ...]
    idempotency_key: str
    phase: str
    status: str
    timestamp: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChapterReport:
    """Expose the durable outcome and accumulated evidence for one chapter saga.

    The report is returned to a caller or reconstructed from the journal after
    recovery. It includes identifiers and bounded diagnostics, not the full chapter
    prose or model prompt. The dataclass constructor itself does not validate the
    consistency between status and phase.

    Attributes:
        run_id: Orchestration attempt ID.
        novel_id: Novel/tenant ID.
        chapter_id: Canonical chapter ID.
        primary_world_id: Primary world ID.
        active_world_ids: World scope included in the attempt.
        idempotency_key: Replay key for the exact request identity.
        status: Overall result, such as ``"completed"`` or ``"paused"``.
        phase: Last durable ``ChapterPhase`` value.
        draft_digest: SHA-256 digest of normalized chapter prose.
        graph_changes: Counts keyed by graph change-record category.
        update_shape: Counts distinguishing property updates from summary rewrites.
        workspace_outputs: Persisted paths produced by derivation.
        usage: Model usage counters accumulated during the run.
        correlations: IDs correlating graph, workspace, or evaluation activity.
        runtime_events: Bounded runtime diagnostic records.
        tool_calls: Bounded safe tool-call diagnostics.
        model_turns: Bounded projection of model turns.
        verification: Deterministic checks and their values.
        evaluation: Optional evaluation-run report data.
        recovery_actions: Recovery actions recorded while resuming.
        warnings: Structured warnings collected by the saga.
        error: Optional error type/message mapping.
        events: Ordered journal ``ChapterEvent`` values.

    Args:
        run_id: Orchestration attempt ID.
        novel_id: Novel/tenant ID.
        chapter_id: Canonical chapter ID.
        primary_world_id: Primary world ID.
        active_world_ids: Active world ID tuple.
        idempotency_key: Stable replay key.
        status: Overall outcome string.
        phase: Last durable phase string.
        draft_digest: Digest of normalized exact prose.
        graph_changes: Change-record counts.
        update_shape: Property/history change shape counts.
        workspace_outputs: Paths committed by Workspace projection.
        usage: Usage counters.
        correlations: Cross-subsystem identifiers.
        runtime_events: Bounded runtime events.
        tool_calls: Bounded safe tool-call projections.
        model_turns: Bounded model-turn projections.
        verification: Verification result mapping.
        evaluation: Evaluation result mapping.
        recovery_actions: Recovery action labels.
        warnings: Structured warning entries.
        error: Error metadata, if the saga failed.
        events: Ordered chapter event tuple.

    Example:
        ``report = orchestrator.execute(request)`` returns a report whose
        ``phase`` is ``"FINALIZED"`` on success; ``payload = report.to_dict()``
        provides the journal serialization.
    """

    run_id: str
    novel_id: str
    chapter_id: str
    primary_world_id: str
    active_world_ids: tuple[str, ...]
    idempotency_key: str
    status: str
    phase: str
    draft_digest: str
    graph_changes: dict[str, int] = field(default_factory=dict)
    # How the chapter expressed change (property versions vs. summary-only rewrites).
    # `graph_changes` counts record classes, which cannot separate the two.
    update_shape: dict[str, int] = field(default_factory=dict)
    workspace_outputs: tuple[str, ...] = ()
    usage: dict[str, int] = field(default_factory=dict)
    correlations: dict[str, str] = field(default_factory=dict)
    runtime_events: tuple[dict[str, Any], ...] = ()
    # Bounded tool-call diagnostics. Arguments and failure messages are represented
    # by safe shape metadata plus full digests, so repeat loops remain attributable
    # without duplicating prose or secrets into the durable recovery journal.
    tool_calls: tuple[dict[str, Any], ...] = ()
    # Bounded ReAct model-turn projection. Assistant content is kept as a short
    # excerpt plus a full digest; Tool arguments remain shape-only here because
    # their executed form is recorded separately in ``tool_calls``.
    model_turns: tuple[dict[str, Any], ...] = ()
    operation_audit: tuple[dict[str, Any], ...] = ()
    extraction_diagnostics: dict[str, Any] = field(default_factory=dict)
    unverified_name_count: int = 0
    unverified_text_count: int = 0
    incomplete_citation_count: int = 0
    review_fallback_summary: dict[str, Any] = field(default_factory=dict)
    verification: dict[str, Any] = field(default_factory=dict)
    evaluation: dict[str, Any] = field(default_factory=dict)
    recovery_actions: tuple[str, ...] = ()
    warnings: tuple[dict[str, Any], ...] = ()
    error: dict[str, str] | None = None
    events: tuple[ChapterEvent, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report recursively using ``dataclasses.asdict``.

        Nested ``ChapterEvent`` dataclasses become dictionaries. Tuple-valued fields
        remain tuples in the Python result; the JSON encoder converts tuples to arrays
        when the journal writes JSON.

        Args:
            None; the report's fields provide the serialized values.

        Returns:
            Nested plain dataclass data as ``dict[str, Any]``. For a Qin-history report,
            ``active_world_ids`` and ``events`` are Python tuples in this mapping, and
            event records are nested dictionaries.

        Example:
            ``payload = report.to_dict()`` before the chapter journal persists the
            completed report.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ChapterReport":
        """Reconstruct a report from a mapping produced by ``to_dict`` or JSON decoding.

        Nested event dictionaries become ``ChapterEvent`` objects. List-valued fields
        from JSON are converted back to tuples for world IDs, outputs, runtime events,
        tool calls, model turns, recovery actions, warnings, and events.

        Args:
            payload: Report mapping; for example, ``json.loads(json.dumps(report.to_dict()))``
                after a finalized chapter report has been written to the journal.

        Returns:
            ``ChapterReport`` with nested events reconstructed and tuple fields restored.

        Raises:
            TypeError: The payload omits required report/event fields or supplies values
                that cannot be accepted by the dataclass constructors.

        Example:
            ``restored = ChapterReport.from_dict(json.loads(json.dumps(report.to_dict())))``
            restores the serialized chapter-12 result for recovery.
        """
        data = dict(payload)
        data["events"] = tuple(
            ChapterEvent(
                **{
                    **item,
                    "active_world_ids": tuple(item.get("active_world_ids", [])),
                }
            )
            for item in data.get("events", [])
        )
        data["active_world_ids"] = tuple(data.get("active_world_ids", []))
        for field_name in (
            "workspace_outputs",
            "runtime_events",
            "tool_calls",
            "model_turns",
            "operation_audit",
            "recovery_actions",
            "warnings",
        ):
            data[field_name] = tuple(data.get(field_name, []))
        return cls(**data)
