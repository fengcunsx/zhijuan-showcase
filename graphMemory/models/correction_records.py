"""Contracts for append-only corrections to committed graph projections.

Corrections are maintenance events, not narrative chapters.  Each operation owns
its chapter attribution so one correction may repair several original extracts
without confusing detection time, reveal time, and story time.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping


CORRECTION_REASONS = frozenset({
    "narrative_change",
    "later_reveal",
    "extraction_error",
    "prose_revision",
    "reveal_sync",
})

def _mapping(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """Copy an optional evidence/payload mapping into a mutable plain dictionary.

    Args:
        value: Mapping to copy, or ``None`` for an empty object.
        mapping
        correction operation.

    Returns:
        New dictionary with the same entries; ``None`` becomes ``{}``.

    Example:
        ``payload = _mapping({"uid": "entity-1", "name": "林弦"})``"""
    return dict(value or {})


def _canonical(value: Any) -> str:
    """Encode JSON-compatible correction evidence as deterministic compact JSON.

    Args:
        value: Nested JSON data to bind into an evidence ID; e.g. ``value="巡夜人"``.
        mapping/list/scalars

    Returns:
        UTF-8-ready JSON string with sorted keys and no insignificant spaces; the
        example encodes as ``{"chapter":1,"novel_id":"novel-a","text":"林弦进入仓库。"}``.

    Example:
        ``encoded = _canonical({"novel_id": "novel-a", "chapter": 1, "text": "林弦进入仓库。"})``"""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


@dataclass(frozen=True)
class EvidenceRef:
    """Identify one revision-bound source supporting a memory correction.

    Args:
        source_kind: Evidence medium; e.g. ``source_kind="林越"``.
        example: ``source_kind="prose"`` for the chapter manuscript.
        source_ref: Workspace-relative source locator; e.g. ``source_ref="林越"``.
        chapter: One-based source chapter when applicable; e.g. ``chapter=12``.
        or ``None``
        revision: Source revision digest; e.g. ``revision="林越"``.
        ``revision=hashlib.sha256("林弦进入仓库。".encode("utf-8")).hexdigest()``.
        span: Optional quote/location within the source; e.g. ``span="林越"``.
        authority: Provenance level; e.g. ``authority="林越"``.
        ``authority="source"`` for chapter prose.
        status: Evidence lifecycle; e.g. ``status="active"``.
        ``superseded``

    Example:
        ``evidence = EvidenceRef("prose", "chapters/vol001/0001.md", chapter=1, revision=revision, authority="source")``"""

    source_kind: str
    source_ref: str
    chapter: int | None = None
    revision: str = ""
    span: str = ""
    authority: str = "derived"
    status: str = "active"

    def __post_init__(self) -> None:
        """Validate required source identity and normalize evidence status inputs.

        Returns:
            None after validation; the frozen record is ready for request/evidence
            digest binding.

        Raises:
            ValueError: If source kind/reference is empty, chapter is not positive, or
            status is outside ``active``, ``disputed``, and ``superseded``.

        Example:
            ``EvidenceRef("prose", "chapters/vol001/0001.md", chapter=1, revision=revision, authority="source")``"""
        if not self.source_kind or not self.source_ref:
            raise ValueError("evidence requires source_kind and source_ref")
        if self.chapter is not None and self.chapter <= 0:
            raise ValueError("evidence chapter must be positive")
        if self.status not in {"active", "disputed", "superseded"}:
            raise ValueError(f"invalid evidence status: {self.status!r}")


@dataclass(frozen=True)
class StoredChange:
    """Wrap one immutable extracted ChangeRecord payload with its ledger position.

    Args:
        change_id: Stable source record identity; e.g. ``change_id="change-ch0012-01"``.
        example: ``change_id=original.change_id`` for chapter 1 extraction.
        chapter: One-based extraction chapter; e.g. ``chapter=12``.
        sequence: Zero-based position within the chapter's stored extraction list; e.g. ``sequence=12``.
        payload: Original ChangeRecord serialized mapping; e.g. ``payload="林越"``.
        source: Record source label; e.g. ``source="林越"``.

    Example:
        ``stored = StoredChange(original.change_id, 1, 0, original.to_dict())``"""

    change_id: str
    chapter: int
    sequence: int
    payload: Mapping[str, Any]
    source: str = "extract"

    def __post_init__(self) -> None:
        """Validate the stored-record envelope and copy its payload defensively.

        Returns:
            None. The frozen instance retains a plain copied mapping for serialization.

        Raises:
            ValueError: For an empty change ID, non-positive chapter, or negative
            sequence number.

        Example:
            ``stored = StoredChange(original.change_id, 1, 0, original.to_dict())``"""
        if not self.change_id:
            raise ValueError("change_id must not be empty")
        if self.chapter <= 0:
            raise ValueError("stored change chapter must be positive")
        if self.sequence < 0:
            raise ValueError("stored change sequence must be non-negative")
        object.__setattr__(self, "payload", _mapping(self.payload))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the envelope while preserving the raw ChangeRecord payload.

        Returns:
            Mapping with ``change_id``, ``chapter``, ``sequence``, copied ``payload``,
            and ``source``. For the repair fixture, the payload still says
            ``"name": "林玄"`` until the correction is projected.

        Example:
            ``payload = stored.to_dict(); payload["payload"]["name"] == "林玄"``"""
        return {
            "change_id": self.change_id,
            "chapter": self.chapter,
            "sequence": self.sequence,
            "payload": dict(self.payload),
            "source": self.source,
        }


@dataclass(frozen=True)
class CorrectionOperation:
    """Describe one proposed graph mutation and its effective-log projection.

    Args:
        operation_id: Stable operation identity within a patch; e.g. ``operation_id="林越"``.
        string
        op: Graph operation kind; e.g. ``op="林越"``.
        ``op="entity.set_name"``.
        origin_chapter: Chapter of the source record being corrected; e.g. ``origin_chapter=12``.
        positive integer
        effective_chapter: Chapter where the correction becomes visible; e.g. ``effective_chapter=12``.
        positive integer
        error.
        target_change_ids: Raw records replaced by the operation; e.g. ``target_change_ids="林越"``.
        change IDs
        target_uid: Stable entity/fact UID; e.g. ``target_uid="uid-linye-01"``.
        ``target_uid="entity-1"``.
        reveal_chapter: Optional narrative reveal chapter; e.g. ``reveal_chapter=12``.
        or ``None``
        world_id: Graph world scope; e.g. ``world_id="W0"``.
        arguments: Graph-writer arguments; e.g. ``arguments="林越"``.
        ``arguments={"uid": "entity-1", "name": "林弦"}``.
        before: Expected prior values; e.g. ``before="林越"``.
        ``before={"name": "林玄"}``.
        after: Corrected values; e.g. ``after="林越"``.
        ``after={"name": "林弦"}``.
        replacement_records: Effective-log replacement envelopes; e.g. ``replacement_records="林越"``.
        mappings
        ``林弦`` in ``novel-a``/``W0``.

    Example:
        ``operation = CorrectionOperation("op-1", "entity.set_name", 1, 1, target_change_ids=(original.change_id,), target_uid="entity-1", world_id="W0", arguments={"uid": "entity-1", "name": "林弦"}, before={"name": "林玄"}, after={"name": "林弦"})``"""

    operation_id: str
    op: str
    origin_chapter: int
    effective_chapter: int
    target_change_ids: tuple[str, ...] = ()
    target_uid: str = ""
    reveal_chapter: int | None = None
    world_id: str = ""
    arguments: Mapping[str, Any] = field(default_factory=dict)
    before: Mapping[str, Any] = field(default_factory=dict)
    after: Mapping[str, Any] = field(default_factory=dict)
    replacement_records: tuple[Mapping[str, Any], ...] = ()
    cognition: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate operation identity/chapter bounds and defensively copy nested mappings.

        Returns:
            None. Sequence and mapping fields are normalized to immutable tuples and
            copied dictionaries.

        Raises:
            ValueError: If operation ID/kind is empty or origin/effective/reveal chapter
            is not positive.

        Example:
            ``operation = CorrectionOperation("op-1", "entity.set_name", 1, 1, arguments={"uid": "entity-1", "name": "林弦"})``"""
        if not self.operation_id or not self.op:
            raise ValueError("correction operation requires operation_id and op")
        if self.origin_chapter <= 0 or self.effective_chapter <= 0:
            raise ValueError("origin/effective chapter must be positive")
        if self.reveal_chapter is not None and self.reveal_chapter <= 0:
            raise ValueError("reveal_chapter must be positive")
        object.__setattr__(self, "target_change_ids", tuple(self.target_change_ids))
        object.__setattr__(self, "arguments", _mapping(self.arguments))
        object.__setattr__(self, "before", _mapping(self.before))
        object.__setattr__(self, "after", _mapping(self.after))
        object.__setattr__(self, "cognition", _mapping(self.cognition))
        object.__setattr__(
            self,
            "replacement_records",
            tuple(_mapping(record) for record in self.replacement_records),
        )


@dataclass(frozen=True)
class CorrectionRecord:
    """Represent one committed append-only correction ledger entry.

    This is the durable record written after an approved repair; proposed edits are
    represented by ``MemoryPatch`` instead.

    Args:
        correction_id: Stable committed correction ID; e.g. ``correction_id="change-ch0012-01"``.
        example: ``correction_id="correction-1"``.
        novel_id: Tenant/novel identity; e.g. ``novel_id="tcjbf"``.
        ``novel_id="novel-a"``.
        reason_kind: Correction reason; e.g. ``reason_kind="林越"``.
        ``reason_kind="extraction_error"``.
        detected_at: Detection timestamp; e.g. ``detected_at="林越"``.
        operations: Committed graph/log operations; e.g. ``operations=[]``.
        evidence_refs: Version-bound evidence references; e.g. ``evidence_refs=[]``.
        status: Ledger state; e.g. ``status="active"``.
        ``status="committed"``.
        request_digest: Digest of the approved edit request; e.g. ``request_digest="林越"``.
        evidence_bundle_digest: Digest-derived evidence bundle ID; e.g. ``evidence_bundle_digest="林越"``.
        note: Optional audit explanation; e.g. ``note="林越"``.
        ``note="Corrected the extracted name against chapter 1 prose."``.

    Example:
        ``record = CorrectionRecord("correction-1", "novel-a", "extraction_error", detected_at, (operation,), (evidence,), request_digest=request_digest(request), evidence_bundle_digest=bundle.bundle_id)``"""

    correction_id: str
    novel_id: str
    reason_kind: str
    detected_at: str
    operations: tuple[CorrectionOperation, ...]
    evidence_refs: tuple[EvidenceRef, ...] = ()
    status: str = "committed"
    request_digest: str = ""
    evidence_bundle_digest: str = ""
    note: str = ""
    wiki_patches: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        """Enforce committed-ledger invariants and normalize nested records.

        Returns:
            None after operation/evidence sequences are normalized.

        Raises:
            ValueError: If IDs, reason, timestamp, committed status, or non-empty
            operations/evidence invariants are invalid.

        Example:
            ``CorrectionRecord("correction-1", "novel-a", "extraction_error", detected_at, (operation,), (evidence,), request_digest=digest, evidence_bundle_digest=bundle.bundle_id)``"""
        if not self.correction_id or not self.novel_id:
            raise ValueError("correction requires correction_id and novel_id")
        if self.reason_kind not in CORRECTION_REASONS:
            raise ValueError(f"invalid correction reason: {self.reason_kind!r}")
        if self.status != "committed":
            raise ValueError("CorrectionRecord is a committed ledger entry only")
        if not self.detected_at:
            raise ValueError("detected_at must not be empty")
        if not self.operations and not self.wiki_patches:
            raise ValueError("correction requires a graph, projection, or Wiki change")
        object.__setattr__(self, "wiki_patches", tuple(_mapping(item) for item in self.wiki_patches))
        object.__setattr__(self, "operations", tuple(self.operations))
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the committed correction record, including nested operations/evidence.

        Returns:
            JSON-compatible mapping with all ledger fields. The repair fixture retains
            ``novel_id="novel-a"``, ``reason_kind="extraction_error"``, operation ID
            ``op-1``, and the prose evidence path.

        Example:
            ``payload = record.to_dict(); payload["operations"][0]["after"]["name"] == "林弦"``"""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CorrectionRecord":
        """Reconstruct a typed correction record from its durable mapping.

        Args:
            cls: Record class used by the classmethod; normally ``CorrectionRecord``.
            payload: Serialized committed-ledger mapping; e.g. ``payload="林越"``.
            ``record.to_dict()``
            ``novel-a`` extraction correction.

        Returns:
            ``CorrectionRecord`` with ``CorrectionOperation`` and ``EvidenceRef``
            instances restored from their serialized mappings.

        Raises:
            TypeError: For incompatible field values.
            ValueError: If the restored record violates committed-ledger invariants.

        Example:
            ``restored = CorrectionRecord.from_dict(record.to_dict()); restored == record``"""
        data = dict(payload)
        data["evidence_refs"] = tuple(
            EvidenceRef(**item) for item in data.get("evidence_refs", ())
        )
        data["operations"] = tuple(
            CorrectionOperation(**item) for item in data.get("operations", ())
        )
        return cls(**data)


@dataclass(frozen=True)
class MemoryEditRequest:
    """Bind an edit instruction to the novel, worlds, target scope, and evidence policy.

    Args:
        novel_id: Novel whose memory may be corrected; e.g. ``novel_id="tcjbf"``.
        example: ``novel_id="novel-a"``.
        instruction: User's requested correction; e.g. ``instruction="林越"``.
        instruction
        correction_type: Correction classification; e.g. ``correction_type="林越"``.
        primary_world_id: Primary graph world; e.g. ``primary_world_id="W0"``.
        active_world_ids: Worlds involved in this repair, including the primary world.
        read_world_ids: Host-bound readable world IDs. Omission uses the active worlds.
        write_world_ids: Explicit writable subset of active worlds, including an
            empty tuple for an investigation.
        target_uids: Requested entity/fact scope; e.g. ``target_uids="林越"``.
        target_chapters: Chapters whose records are in scope; e.g. ``target_chapters=12``.
        positive chapter numbers
        allowed_uids: Maximum UID scope validator may accept; e.g. ``allowed_uids="林越"``.
        allowed_chapters: Maximum chapter scope; e.g. ``allowed_chapters=12``.
        ``allowed_chapters=(1,)``.
        allow_creates: Whether planning may create new graph entities; e.g. ``allow_creates=True``.
        evidence_refs: Source references supporting the request; e.g. ``evidence_refs=[]``.
        ``EvidenceRef``
        affected_layers: Persistent layers eligible for repair; e.g. ``affected_layers="林越"``.
        ``graph``/``wiki`` names

    Example:
        ``request = MemoryEditRequest("novel-a", "把误写的林玄修正为林弦", "extraction_error", target_uids=("entity-1",), target_chapters=(1,), allowed_uids=("entity-1",), allowed_chapters=(1,))``"""

    novel_id: str
    instruction: str
    correction_type: str
    primary_world_id: str = "W0"
    active_world_ids: tuple[str, ...] = ("W0",)
    target_uids: tuple[str, ...] = ()
    target_chapters: tuple[int, ...] = ()
    allowed_uids: tuple[str, ...] = ()
    allowed_chapters: tuple[int, ...] = ()
    allow_creates: bool = False
    evidence_refs: tuple[EvidenceRef, ...] = ()
    affected_layers: tuple[str, ...] = ("graph",)
    read_chapters: tuple[int, ...] | None = None
    write_world_ids: tuple[str, ...] | None = None
    allowed_wiki_items: tuple[str, ...] | None = None
    allow_novel_writes: bool | None = None
    read_world_ids: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        """Validate request identity, world membership, and bounded target scope.

        Returns:
            None after evidence references and scope sequences are normalized.

        Raises:
            ValueError: If identity/instruction is empty, the primary world is absent,
            layers are unsupported, scope exceeds 16 UIDs or 8 chapters, chapters
            are non-positive, or requested scope exceeds allowed scope.

        Example:
            ``MemoryEditRequest("novel-a", "把误写的林玄修正为林弦", "extraction_error", target_uids=("entity-1",), target_chapters=(1,), allowed_uids=("entity-1",), allowed_chapters=(1,))``"""
        if not self.novel_id or not self.instruction.strip():
            raise ValueError("edit request requires novel_id and instruction")
        if self.correction_type not in CORRECTION_REASONS:
            raise ValueError(f"invalid correction type: {self.correction_type!r}")
        if not self.active_world_ids or self.primary_world_id not in self.active_world_ids:
            raise ValueError("active worlds must contain the primary world")
        object.__setattr__(self, "active_world_ids", tuple(self.active_world_ids))
        object.__setattr__(self, "target_uids", tuple(self.target_uids))
        object.__setattr__(self, "target_chapters", tuple(self.target_chapters))
        object.__setattr__(
            self, "allowed_uids", tuple(self.allowed_uids or self.target_uids)
        )
        object.__setattr__(
            self,
            "allowed_chapters",
            tuple(self.allowed_chapters or self.target_chapters),
        )
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        object.__setattr__(self, "affected_layers", tuple(self.affected_layers))
        for field_name in ("read_chapters", "read_world_ids", "write_world_ids", "allowed_wiki_items"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, tuple(dict.fromkeys(value)))
        if self.read_chapters is not None:
            if any(type(chapter) is not int or chapter <= 0 for chapter in self.read_chapters):
                raise ValueError("read chapters must be positive integers")
            if not set(self.allowed_chapters) <= set(self.read_chapters):
                raise ValueError("write chapters must also be readable")
        if self.write_world_ids is not None and not set(self.write_world_ids) <= set(self.active_world_ids):
            raise ValueError("write worlds must be a subset of active worlds")
        if self.read_world_ids is not None and not set(self.active_world_ids) <= set(self.read_world_ids):
            raise ValueError("active worlds must be a subset of readable worlds")
        if self.read_world_ids is not None and self.write_world_ids is None:
            raise ValueError("a separate read scope requires an explicit write scope")
        if self.allowed_wiki_items is not None and any(
            not isinstance(item, str)
            or item.partition(":")[0] not in {"memory", "storyline", "foreshadow"}
            or not item.partition(":")[2]
            for item in self.allowed_wiki_items
        ):
            raise ValueError("Wiki write scope requires typed Wiki item IDs")
        if self.allow_novel_writes is not None and type(self.allow_novel_writes) is not bool:
            raise ValueError("allow_novel_writes must be a boolean")
        if any(
            chapter <= 0
            for chapter in (*self.target_chapters, *self.allowed_chapters)
        ):
            raise ValueError("target/allowed chapters must be positive")
        if len(set(self.allowed_chapters)) > 8:
            raise ValueError("edit scope may contain at most 8 chapters")
        if len(set(self.allowed_uids)) > 16:
            raise ValueError("edit scope may contain at most 16 UIDs")
        if not set(self.target_uids) <= set(self.allowed_uids):
            raise ValueError("target_uids must be contained in allowed_uids")
        if not set(self.target_chapters) <= set(self.allowed_chapters):
            raise ValueError("target_chapters must be contained in allowed_chapters")
        if not set(self.affected_layers) <= {"graph", "wiki"}:
            raise ValueError("affected_layers may contain only graph/wiki")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the scoped request for stable digest binding and durable review.

        Returns:
            JSON-compatible mapping with scope sequences retain their tuple shape in this Python mapping and nested
            evidence refs become mappings; ``json.dumps`` emits tuples as JSON arrays. For the example, target IDs/chapters
            are ``["entity-1"]`` and ``[1]``, with ``primary_world_id="W0"``.

        Example:
            ``request_data = request.to_dict(); request_data["target_chapters"] == [1]``"""
        payload = asdict(self)
        if self.read_world_ids is None:
            del payload["read_world_ids"]
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MemoryEditRequest":
        """Rebuild a durable edit request and validate its nested evidence references.

        Args:
            payload: Host-persisted request mapping as produced by to_dict.

        Returns:
            An immutable request with normalized read and write scope.

        Raises:
            TypeError: The mapping contains an invalid field or evidence reference.
            ValueError: The request's scope or identity is invalid.
        """
        fields = dict(payload)
        fields["evidence_refs"] = tuple(EvidenceRef(**ref) for ref in fields.get("evidence_refs", ()))
        return cls(**fields)

    @property
    def readable_chapters(self) -> tuple[int, ...]:
        """Return chapters available as evidence in this request."""
        return self.allowed_chapters if self.read_chapters is None else self.read_chapters

    @property
    def writable_worlds(self) -> tuple[str, ...]:
        """Return the worlds in which a repair may mutate records."""
        return self.active_world_ids if self.write_world_ids is None else self.write_world_ids

    @property
    def readable_worlds(self) -> tuple[str, ...]:
        """Return the world IDs available for read-only investigation."""
        return self.active_world_ids if self.read_world_ids is None else self.read_world_ids


@dataclass(frozen=True)
class EvidenceBundle:
    """Collect bounded, version-bound evidence before an edit patch is submitted.

    Args:
        bundle_id: Content-derived evidence ID; e.g. ``bundle_id="林越"``.
        example: use ``EvidenceBundle.create`` to compute it.
        novel_id: Bound novel ID; e.g. ``novel_id="tcjbf"``.
        request_digest: Digest binding this evidence to the edit request; e.g. ``request_digest="林越"``.
        string
        prose_refs: Source revisions cited; e.g. ``prose_refs=[]``.
        prose_excerpts: Bounded text excerpts; e.g. ``prose_excerpts="林越"``.
        raw_changes: Original stored records; e.g. ``raw_changes="林越"``.
        effective_changes: Current projected records; e.g. ``effective_changes="林越"``.
        graph_snapshots: Relevant graph read snapshots; e.g. ``graph_snapshots="林越"``.
        correction_history: Prior correction ledger entries; e.g. ``correction_history="林越"``.
        mappings
        truncated: Whether evidence collection hit its cap; e.g. ``truncated=True``.

    Example:
        ``bundle = EvidenceBundle.create(novel_id="novel-a", request_digest=request_digest(request), prose_refs=(evidence,), prose_excerpts=({"chapter": 1, "text": "林弦进入仓库。"},), raw_changes=(original.to_dict(),), effective_changes=(original.to_dict(),))``"""

    bundle_id: str
    novel_id: str
    request_digest: str
    prose_refs: tuple[EvidenceRef, ...] = ()
    prose_excerpts: tuple[Mapping[str, Any], ...] = ()
    raw_changes: tuple[Mapping[str, Any], ...] = ()
    effective_changes: tuple[Mapping[str, Any], ...] = ()
    graph_snapshots: tuple[Mapping[str, Any], ...] = ()
    correction_history: tuple[Mapping[str, Any], ...] = ()
    truncated: bool = False

    def __post_init__(self) -> None:
        """Normalize evidence collections and verify the content-derived bundle ID.

        Returns:
            None after mapping sequences are copied into immutable tuples.

        Raises:
            ValueError: If bundle identity/request binding is empty or its ID differs
            from the digest of the remaining content. ``"pending"`` is accepted
            only during ``create`` before the final ID is assigned.

        Example:
            ``bundle = EvidenceBundle.create(novel_id="novel-a", request_digest=digest, prose_refs=(evidence,))``"""
        if not self.bundle_id or not self.novel_id or not self.request_digest:
            raise ValueError("evidence bundle requires identity and request binding")
        object.__setattr__(self, "prose_refs", tuple(self.prose_refs))
        for name in (
            "prose_excerpts", "raw_changes", "effective_changes",
            "graph_snapshots", "correction_history",
        ):
            object.__setattr__(
                self, name, tuple(_mapping(item) for item in getattr(self, name))
            )
        if self.bundle_id != "pending" and self.bundle_id != self.compute_id():
            raise ValueError("evidence bundle digest does not match its content")

    def _content(self) -> dict[str, Any]:
        """Return the bundle fields whose canonical bytes determine its ID.

        Returns:
            JSON-compatible mapping containing novel/request identity and all evidence
            collections, with ``bundle_id`` removed. The chapter-1 repair content
            includes the prose ref, excerpt, and raw/effective extracted record.

        Example:
            ``content = bundle._content(); "bundle_id" not in content``"""
        payload = asdict(self)
        payload.pop("bundle_id", None)
        return payload

    def compute_id(self) -> str:
        """Compute the deterministic content-addressed ID for this evidence bundle.

        Returns:
            String ``"evb-"`` followed by the SHA-256 hex digest of canonical bundle
            content. Editing the cited prose excerpt changes the ID.

        Example:
            ``bundle.compute_id() == bundle.bundle_id``"""
        digest = hashlib.sha256(_canonical(self._content()).encode("utf-8")).hexdigest()
        return "evb-" + digest

    def to_dict(self) -> dict[str, Any]:
        """Serialize the evidence bundle and its source references for review/storage.

        Returns:
            Python mapping of identity/evidence fields; tuple fields retain their tuple
            shape, nested EvidenceRef records become mappings, and the ``evb-`` ID is
            preserved for tamper checking. ``json.dumps`` emits tuple fields as arrays.

        Example:
            ``payload = bundle.to_dict(); payload["prose_excerpts"][0]["text"] == "林弦进入仓库。"``"""
        return asdict(self)

    @classmethod
    def create(cls, **values) -> "EvidenceBundle":
        """Create a validated evidence bundle and derive its ID from content.

        Args:
            cls: Class receiving the classmethod; normally ``EvidenceBundle``.
            values: Keyword fields except ``bundle_id``.
            example: ``novel_id="novel-a"``, request digest, chapter-1 prose ref,
            excerpt ``林弦进入仓库。``, and the stored raw/effective change.

        Returns:
            ``EvidenceBundle`` with ``bundle_id="evb-"`` plus a SHA-256 digest bound
            to all supplied evidence fields.

        Raises:
            TypeError: For incompatible nested field values.
            ValueError: If identity/request binding is missing.

        Example:
            ``bundle = EvidenceBundle.create(novel_id="novel-a", request_digest=digest, prose_refs=(evidence,), prose_excerpts=({"chapter": 1, "text": "林弦进入仓库。"},), raw_changes=(original.to_dict(),), effective_changes=(original.to_dict(),))``"""
        candidate = cls(bundle_id="pending", **values)
        object.__setattr__(candidate, "bundle_id", candidate.compute_id())
        return candidate

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EvidenceBundle":
        """Rebuild evidence references and validate a serialized bundle's content ID.

        Args:
            cls: Class receiving the call; normally ``EvidenceBundle``.
            payload: Serialized bundle mapping; e.g. ``payload="林越"``.
            example: ``payload=bundle.to_dict()`` from the chapter-1 correction.

        Returns:
            ``EvidenceBundle`` with nested prose refs restored as ``EvidenceRef`` values.

        Raises:
            TypeError: For incompatible field values.
            ValueError: If required identity is missing or the content-derived ID does
            not match the serialized content.

        Example:
            ``EvidenceBundle.from_dict(bundle.to_dict()) == bundle``"""
        data = dict(payload)
        data["prose_refs"] = tuple(
            EvidenceRef(**item) for item in data.get("prose_refs", ())
        )
        return cls(**data)


@dataclass(frozen=True)
class MemoryPatch:
    """Represent a validated proposed correction before the orchestrator commits it.

    Args:
        patch_id: Stable proposal ID; e.g. ``patch_id="林越"``.
        novel_id: Target novel; e.g. ``novel_id="tcjbf"``.
        reason_kind: Correction reason; e.g. ``reason_kind="林越"``.
        ``reason_kind="extraction_error"``.
        request_digest: Digest of the exact approved request; e.g. ``request_digest="林越"``.
        example: ``request_digest=request_digest(request)``.
        operations: Non-empty proposed graph/log operations; e.g. ``operations=[]``.
        evidence_refs: Supporting references; e.g. ``evidence_refs=[]``.
        evidence_bundle: Optional content-addressed evidence bundle; e.g. ``evidence_bundle=evidence_bundle``.
        ``EvidenceBundle | None``
        wiki_patches: Optional workspace wiki updates; e.g. ``wiki_patches="林越"``.

    Example:
        ``patch = MemoryPatch("patch-1", "novel-a", "extraction_error", request_digest(request), (operation,), (evidence,), bundle)``"""

    patch_id: str
    novel_id: str
    reason_kind: str
    request_digest: str
    operations: tuple[CorrectionOperation, ...]
    evidence_refs: tuple[EvidenceRef, ...] = ()
    evidence_bundle: EvidenceBundle | None = None
    wiki_patches: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        """Validate patch identity/reason and normalize operation/evidence sequences.

        Returns:
            None after nested mappings are defensively copied.

        Raises:
            TypeError: If a non-``EvidenceBundle`` value is supplied for
            ``evidence_bundle``.
            ValueError: If IDs/request digest are empty, reason is unsupported, or the
            patch contains no operation.

        Example:
            ``patch = MemoryPatch("patch-1", "novel-a", "extraction_error", digest, (operation,), (evidence,), bundle)``"""
        if not self.patch_id or not self.novel_id or not self.request_digest:
            raise ValueError("patch requires patch_id, novel_id, and request_digest")
        if self.reason_kind not in CORRECTION_REASONS:
            raise ValueError(f"invalid patch reason: {self.reason_kind!r}")
        if not self.operations and not self.wiki_patches:
            raise ValueError("patch requires a graph, projection, or Wiki change")
        if self.evidence_bundle is not None and not isinstance(
            self.evidence_bundle, EvidenceBundle
        ):
            raise TypeError("evidence_bundle must be an EvidenceBundle")
        object.__setattr__(self, "operations", tuple(self.operations))
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        object.__setattr__(
            self,
            "wiki_patches",
            tuple(_mapping(item) for item in self.wiki_patches),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the proposed patch, including nested evidence and operations.

        Returns:
            Python mapping with nested dataclasses expanded and tuple-valued fields
            retained as tuples. The example includes operation ``op-1`` and the
            ``evb-`` evidence bundle ID; ``json.dumps`` emits the tuples as arrays.

        Example:
            ``payload = patch.to_dict(); payload["operations"][0]["after"]["name"] == "林弦"``"""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MemoryPatch":
        """Rebuild typed operations, evidence references, and optional evidence bundle.

        Args:
            cls: Class receiving the call; normally ``MemoryPatch``.
            payload: Serialized patch mapping; e.g. ``payload="林越"``.
            example: ``payload=patch.to_dict()`` for ``patch-1``.

        Returns:
            ``MemoryPatch`` with ``CorrectionOperation`` and ``EvidenceRef`` instances
            restored, plus an ``EvidenceBundle`` reconstructed when present.

        Raises:
            TypeError: If a field has an incompatible value type.
            ValueError: If the reconstructed patch violates its required identity,
            reason, operation, or evidence invariants.

        Example:
            ``MemoryPatch.from_dict(patch.to_dict()) == patch``"""
        data = dict(payload)
        data["operations"] = tuple(
            CorrectionOperation(**item) for item in data.get("operations", ())
        )
        data["evidence_refs"] = tuple(
            EvidenceRef(**item) for item in data.get("evidence_refs", ())
        )
        if data.get("evidence_bundle") is not None:
            data["evidence_bundle"] = EvidenceBundle.from_dict(
                data["evidence_bundle"]
            )
        data["wiki_patches"] = tuple(data.get("wiki_patches", ()))
        return cls(**data)
