"""Contracts for scoped memory access and owner-routed promotion."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Mapping


def _required(value: str | None, name: str) -> str:
    """Require a nonblank identifier and return its whitespace-trimmed form.

    Args:
        value: Candidate identifier, which is converted to text before checking; e.g. ``"  novel-tcjbf  "``.
        name: Field label included in the validation error, e.g. ``"novel_id"``.

    Returns:
        Trimmed nonempty ``str``; ``"  novel-tcjbf  "`` becomes ``"novel-tcjbf"``.

    Raises:
        ValueError: ``value`` is None, empty, or whitespace-only.

    Example:
        ``_required("  ch.00012  ", "source_id")`` returns ``"ch.00012"`` for a memory citation.
    """
    result = str(value or "").strip()
    if not result:
        raise ValueError(f"{name} is required")
    return result


class MemoryAuthority(str, Enum):
    """Authority provenance categories used to distinguish memory origin.

    Members distinguish user-confirmed facts, authorial intent, graph-committed knowledge, and evidence scoped to the current session. They are labels; this enum does not itself grant write permission.

    Example:
        A chapter constraint stated by the author may carry ``MemoryAuthority.AUTHORIAL_INTENT`` while a persisted entity fact uses ``GRAPH_COMMITTED``.
    """
    USER_CONFIRMED = "user_confirmed"
    AUTHORIAL_INTENT = "authorial_intent"
    GRAPH_COMMITTED = "graph_committed"
    SESSION_EVIDENCE = "session_evidence"


class CandidateModality(str, Enum):
    """Certainty of an extracted memory candidate.

    ``EXPLICIT`` and ``ACCEPTED`` represent directly stated or accepted evidence; ``INFERRED`` and ``TENTATIVE`` require review rather than automatic promotion under ``MemoryCandidatePolicy``.

    Example:
        The user says ``"本书不写后宫"``: use ``EXPLICIT``; the extractor guesses a character may be hiding a name: use ``TENTATIVE``.
    """
    EXPLICIT = "explicit"
    ACCEPTED = "accepted"
    INFERRED = "inferred"
    TENTATIVE = "tentative"


class CandidateAction(str, Enum):
    """Proposed disposition of an extracted memory candidate.

    ``IGNORE`` drops it, ``REMEMBER_PROJECT`` proposes project-memory content, ``ROUTE_WORKSPACE`` targets a Workspace owner, and ``PROPOSE_GRAPH_EDIT`` requests a graph edit. The value proposes a route; host authorization and owner validation still apply.

    Example:
        An explicit preference ``"本书不写后宫"`` can use ``REMEMBER_PROJECT``; an explicit character fact can use ``PROPOSE_GRAPH_EDIT`` for review by the graph-edit path.
    """
    IGNORE = "ignore"
    REMEMBER_PROJECT = "remember_project"
    ROUTE_WORKSPACE = "route_workspace"
    PROPOSE_GRAPH_EDIT = "propose_graph_edit"


@dataclass(frozen=True)
class MemoryScope:
    """Identify the principal, project, Workspace, novel, worlds, and optional task for a memory operation.

    Required tenant/workspace identifiers are trimmed and must be nonblank. World IDs are trimmed, empty values removed, and duplicates dropped in first-seen order. A world scope requires ``novel_id``; a supplied primary world must be included in a nonempty active-world set. ``as_of_chapter`` must be positive and ``anchor_rank`` nonnegative.

    Args:
        principal_id: Requesting user/principal, e.g. ``"u1"``.
        project_id: Project identity, e.g. ``"p1"``.
        workspace_id: Novel Workspace identity, e.g. ``"tcjbf-workspace"``.
        novel_id: Optional novel identity required when worlds are constrained, e.g. ``"tcjbf"``.
        primary_world_id: Optional primary world, e.g. ``"W0"``.
        active_world_ids: World IDs available to the operation, such as ``("W0", "W1")``.
        task_id: Optional Task restriction, e.g. ``"task-ch12-review"``.
        as_of_chapter: Optional positive chapter cutoff for readers that apply temporal context, e.g. ``12``.
        anchor_rank: Optional nonnegative story-order anchor rank, e.g. ``12_000_000``.

    Example:
        ``MemoryScope("u1", "tcjbf", "tcjbf-workspace", novel_id="tcjbf", primary_world_id="W0", active_world_ids=("W0",))`` binds one novel operation to its single-line world.
    """
    principal_id: str
    project_id: str
    workspace_id: str
    novel_id: str | None = None
    primary_world_id: str | None = None
    active_world_ids: tuple[str, ...] = ()
    task_id: str | None = None
    as_of_chapter: int | None = None
    anchor_rank: int | None = None

    def __post_init__(self) -> None:
        """Validate and normalize the frozen tenant and world scope fields.

        Args:
            self: New scope whose required identities are trimmed and whose active worlds are deduplicated in first-seen order.

        Returns:
            ``None`` after validation; frozen fields are normalized with ``object.__setattr__``.

        Raises:
            ValueError: A required principal/project/Workspace is blank; a primary world is absent from a nonempty active-world set; world scope lacks a novel ID; chapter cutoff is nonpositive; or anchor rank is negative.

        Example:
            ``MemoryScope("u1", "p1", "w1", novel_id="n1", primary_world_id="W0", active_world_ids=("W0", "W0"))`` stores ``active_world_ids == ("W0",)``.
        """
        for name in ("principal_id", "project_id", "workspace_id"):
            object.__setattr__(self, name, _required(getattr(self, name), name))
        worlds = tuple(dict.fromkeys(
            str(item).strip() for item in self.active_world_ids if str(item).strip()
        ))
        object.__setattr__(self, "active_world_ids", worlds)
        if self.primary_world_id:
            primary = str(self.primary_world_id).strip()
            object.__setattr__(self, "primary_world_id", primary)
            if worlds and primary not in worlds:
                raise ValueError("active_world_ids must contain primary_world_id")
        if (self.primary_world_id or worlds) and not self.novel_id:
            raise ValueError("world scope requires novel_id")
        if self.as_of_chapter is not None and self.as_of_chapter <= 0:
            raise ValueError("as_of_chapter must be positive")
        if self.anchor_rank is not None and self.anchor_rank < 0:
            raise ValueError("anchor_rank must be non-negative")

    def allows(self, requested: "MemoryScope") -> bool:
        """Check identity and world/Task containment of a requested scope.

        Args:
            requested: Scope for the operation. Principal, project, and Workspace must match; a bound novel and Task must match exactly; requested worlds must be a subset of the bound active/primary worlds when the bound scope constrains worlds.

        Returns:
            ``True`` only when those identity constraints fit; temporal hints such as ``as_of_chapter`` and ``anchor_rank`` are not compared by this method.

        Example:
            A scope bound to principal ``u1``, novel ``tcjbf``, and world ``W0`` allows a request for the same IDs and ``("W0",)``; it returns ``False`` for principal ``u2`` or a requested world ``W1``.
        """
        if (self.principal_id, self.project_id, self.workspace_id) != (
            requested.principal_id, requested.project_id, requested.workspace_id,
        ):
            return False
        if self.novel_id is not None and requested.novel_id != self.novel_id:
            return False
        allowed_worlds = set(self.active_world_ids)
        requested_worlds = set(requested.active_world_ids)
        if self.primary_world_id:
            allowed_worlds.add(self.primary_world_id)
        if requested.primary_world_id:
            requested_worlds.add(requested.primary_world_id)
        if allowed_worlds and not requested_worlds.issubset(allowed_worlds):
            return False
        if self.task_id is not None and requested.task_id != self.task_id:
            return False
        return True


@dataclass(frozen=True)
class MemorySourceRef:
    """Cite a versioned source for a candidate or promotion request.

    The reference carries source type, identity, revision, source role, and optional session/turn/Task IDs. A source role is provenance, not proof that the payload is true.

    Args:
        source_type: Source category such as ``"session_event"``.
        source_id: Stable source item ID, e.g. ``"event-ch12-4"``.
        revision: Version of the cited source, e.g. ``"3"``.
        source_role: One of ``"user"``, ``"acceptance"``, ``"assistant"``, or ``"host"``; defaults to ``"user"``.
        session_id: Optional host session identity, e.g. ``"session-novel-3"``.
        turn_id: Optional turn identity, e.g. ``"turn-12"``.
        task_id: Optional delegated Task identity, e.g. ``"task-ch12-review"``.

    Example:
        ``MemorySourceRef("session_event", "event-ch12-4", "3", source_role="user", session_id="session-novel-3", turn_id="turn-12")`` cites the user's chapter-12 statement at source revision 3.
    """
    source_type: str
    source_id: str
    revision: str
    source_role: str = "user"
    session_id: str | None = None
    turn_id: str | None = None
    task_id: str | None = None

    def __post_init__(self) -> None:
        """Validate required source-citation identifiers and the provenance role.

        Args:
            self: Newly constructed reference; source type, ID, and revision are stored trimmed.

        Returns:
            ``None`` after validation.

        Raises:
            ValueError: A required citation field is blank or ``source_role`` is not user, acceptance, assistant, or host.

        Example:
            ``MemorySourceRef("session_event", "event-4", "3", source_role="user")`` succeeds; role ``"model"`` raises ``ValueError``.
        """
        _required(self.source_type, "source_type")
        _required(self.source_id, "source_id")
        _required(self.revision, "revision")
        if self.source_role not in {"user", "acceptance", "assistant", "host"}:
            raise ValueError("unsupported memory source_role")


@dataclass(frozen=True)
class MemoryCandidate:
    """Represent one extracted fact or memory suggestion with scope and source provenance.

    Candidates are immutable input to policy/review; construction validates required IDs/text but does not decide promotion eligibility.

    Attributes:
        candidate_id: Stable candidate identity used to refer to this extraction.
        action: Proposed disposition such as ``REMEMBER_PROJECT`` or ``ROUTE_WORKSPACE``.
        kind: Owner-specific kind, e.g. ``"preference"`` or ``"settings"``.
        content: Candidate text, e.g. ``"本书不写后宫"``.
        modality: Certainty label; tentative/inferred candidates require review.
        scope: Tenant, novel, world, and optional Task boundaries.
        source: Versioned source citation and role.
        canonical_target: Optional owner-specific canonical ID, such as ``"workspace.settings:writing_constraints"``.
        review_after: Optional chapter or condition after which the candidate should be revisited.

    Example:
        ``MemoryCandidate("candidate-12-1", CandidateAction.REMEMBER_PROJECT, "preference", "本书不写后宫", CandidateModality.EXPLICIT, scope, user_source)`` represents an explicit user preference for later host-approved project-memory promotion.
    """
    candidate_id: str
    action: CandidateAction
    kind: str
    content: str
    modality: CandidateModality
    scope: MemoryScope
    source: MemorySourceRef
    canonical_target: str | None = None
    review_after: str | None = None

    def __post_init__(self) -> None:
        """Validate the candidate identity, kind, and content without mutating the frozen record.

        Args:
            self: Candidate whose ``candidate_id``, ``kind``, and ``content`` must be nonblank.

        Returns:
            ``None`` after validation.

        Raises:
            ValueError: Any of those required text fields is empty or whitespace-only.

        Example:
            A candidate containing ``"本书不写后宫"`` constructs successfully; an empty content string is rejected before policy assessment.
        """
        _required(self.candidate_id, "candidate_id")
        _required(self.kind, "kind")
        _required(self.content, "content")


@dataclass(frozen=True)
class PromotionRequest:
    """Bind a proposed durable promotion to its target, scope, source, content digest, and optional write precondition.

    The dataclass stores the request only; it does not verify the digest, route, scope, authorization, or expected revision. ``MemoryBridge.preview_promotion`` and ``apply_promotion`` perform those checks.

    Args:
        promotion_id: Stable host-visible proposal ID, e.g. ``"promotion-ch12-pref-1"``.
        target_kind: Owner-recognized kind, e.g. ``"preference"`` for project memory or ``"story_fact"`` for graph-edit routing.
        scope: Scope authorized for the proposed write.
        key: Stable owner entry key, e.g. ``"pref-language"``.
        payload: Content mapping, e.g. ``{"content": "默认使用中文回复。"}``.
        source: Versioned user/host evidence citation.
        subject_digest: SHA-256 from ``promotion_digest(payload)``.
        expected_revision: Optional owner revision read before preparing a project-memory write; required when applying that route.
        authorized: Whether host verified exact authority for this request; defaults to false.

    Example:
        ``payload = {"content": "默认使用中文回复。"}; PromotionRequest("promotion-ch12-pref-1", "preference", scope, "pref-language", payload, source, promotion_digest(payload), expected_revision=index["revision"], authorized=True)`` binds the preference to the reviewed index revision.
    """
    promotion_id: str
    target_kind: str
    scope: MemoryScope
    key: str
    payload: Mapping[str, Any]
    source: MemorySourceRef
    subject_digest: str
    expected_revision: str | None = None
    authorized: bool = False


@dataclass(frozen=True)
class PromotionResult:
    """Report the validation decision and canonical owner route for one promotion.

    Attributes:
        promotion_id: Proposal identity echoed from the request.
        decision: ``"rejected"``, ``"approval_required"``, ``"ready"``, ``"routed"``, or ``"applied"`` according to preview/apply stage.
        target_kind: Proposed owner kind.
        target_id: Owner-assigned or request-derived ID when available; otherwise ``None``.
        route: Canonical owner service such as ``"workspace.memory"`` or ``"memory_edit"``; absent for a rejected unsupported item.
        payload: Decision details, promoted content fields, or the new revision after apply.

    Example:
        Previewing a valid but not yet authorized ``preference`` request returns a result with ``decision="approval_required"`` and ``route="workspace.memory"``; applying the authorized request returns ``decision="applied"`` and adds the new revision to payload.
    """
    promotion_id: str
    decision: str
    target_kind: str
    target_id: str | None = None
    route: str | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)


def memory_jsonable(value: Any) -> Any:
    """Convert memory-model structures recursively to JSON-shaped values where supported.

    Enums become their ``value``; dataclasses become field mappings; mapping keys become strings; tuple/list containers become lists. Other values are returned unchanged, so callers still need a JSON encoder for arbitrary leaves.

    Args:
        value: Enum, dataclass, mapping, tuple/list, or primitive. For example, a candidate's ``CandidateAction.REMEMBER_PROJECT`` and ``active_world_ids=("W0",)`` are converted to a string and list.

    Returns:
        Recursively converted value; the candidate fragment becomes ``{"action": "remember_project", "scope": {"active_world_ids": ["W0"]}}``.

    Example:
        ``memory_jsonable({"action": CandidateAction.REMEMBER_PROJECT, "worlds": ("W0",)})`` returns ``{"action": "remember_project", "worlds": ["W0"]}``.
    """
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "__dataclass_fields__"):
        return memory_jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): memory_jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [memory_jsonable(item) for item in value]
    return value


__all__ = [
    "CandidateAction", "CandidateModality", "MemoryAuthority", "MemoryCandidate",
    "MemoryScope", "MemorySourceRef", "PromotionRequest", "PromotionResult",
    "memory_jsonable",
]
