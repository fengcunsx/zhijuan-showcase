from dataclasses import dataclass, field
from typing import Literal

# Re-export ChangeRecord hierarchy from change_records for backward compat
from graphMemory.models.change_records import (  # noqa: F401
    AliasDeleted,
    AliasSet,
    ChangeRecord,
    EdgeCreated,
    EdgeDeleted,
    EdgeInvalidated,
    EdgeStoryChanged,
    EdgeTimeChanged,
    EdgeUpdated,
    EntityCreated,
    EntityDeleted,
    EntitiesMerged,
    EntityInvalidated,
    EntityNameChanged,
    EntityStoryChanged,
    EntitySummaryChanged,
    EntityTypeChanged,
    EntityUpdated,
    PropertyDeleted,
    PropertyAliasAdded,
    PropertyAliasDeprecated,
    PropertyCanonicalRenamed,
    PropertySet,
    PropertyRevealChanged,
    PropertyStoryChanged,
    WorldCreated,
    WorldUpdated,
)


@dataclass
class AliasInfo:
    """Describe one name alias and the intervals in which it identifies an entity.

Attributes:
    uid: Stable graph UID of the owning entity.
    name: Alias text accepted during identity resolution.
    valid_from: First reveal chapter, empty when unbounded.
    valid_until: Exclusive end chapter, empty while active.
    story_from: Story-rank start of this alias.
    story_until: Exclusive story-rank end, empty while active.

Example:
    The writer can project ``AliasInfo(uid="e-linxian", name="林弦", valid_from="ch.12")`` after a character is first revealed under that name."""
    uid: str
    name: str
    valid_from: str = ""
    valid_until: str = ""
    story_from: int = 0
    story_until: str = ""


@dataclass
class PropInput:
    """Describe one property-value write together with the identity-resolution decision that authorizes it.

Attributes:
    key: Requested property wording; it may be an existing canonical key or alias.
    values: Ordered values to store in the property's K3/K4 history row.
    property_uid: Existing slot UID when the caller already resolved identity.
    create_new: Whether an explicitly authorized new property slot may be created.
    resolution_action: Decision such as ``reuse_existing``, ``keep_distinct``, or ``rename_canonical``.
    keep_old_as_alias: Whether a canonical rename retains the prior key as an active alias.
    valid_from: Reveal chapter for the supplied value.
    valid_until: Optional exclusive chapter end.
    world_id: Story world for this property version.
    story_from: Optional preallocated story rank.
    temporal: Optional extraction-time temporal directive used before persistence.
    placement: Optional typed story placement for a historical insertion.

Example:
    ``PropInput(key="境界", values=["筑基期"], valid_from="ch.12", world_id="W0")`` describes Lin Xian's chapter-12 realm update; a new slot still needs an explicit resolution decision."""
    key: str
    values: list[str]
    property_uid: str = ""
    create_new: bool = False
    resolution_action: str = ""
    keep_old_as_alias: bool = True
    valid_from: str = ""
    valid_until: str = ""
    world_id: str = ""
    story_from: int = None
    temporal: dict = None
    placement: "StoryPlacement | None" = None


@dataclass
class EntityUpdates:
    """Collect the independent fields and property operations requested for one existing entity.

Attributes:
    add_aliases: Alias records to add, each optionally carrying chapter/story bounds.
    set_properties: Property writes with slot-resolution metadata.
    invalidate_properties: Property invalidations with a key or resolved property UID and end boundary.
    summary: Replacement summary, or ``None`` when the caller is not changing it.

Example:
    ``EntityUpdates(add_aliases=[{"alias": "林掌门"}], set_properties=[PropInput(key="境界", values=["金丹期"])])`` batches a newly revealed alias and a realm change for one entity update."""
    add_aliases: list[dict] = field(default_factory=list)
    set_properties: list[PropInput] = field(default_factory=list)
    invalidate_properties: list[dict] = field(default_factory=list)
    summary: str = None


@dataclass
class EntityInfo:
    """Project one novel-scoped entity read, including its current identity and property state.

Attributes:
    uid: Stable entity identity within the novel.
    name: Current canonical display name.
    type: Entity category used for graph labels and type validation.
    aliases: Active and historical aliases with temporal bounds.
    active_labels: Current labels materialized from graph facts.
    current_properties: Current property slots keyed by canonical property name.
    valid_from: Reveal chapter for the entity.
    valid_until: Exclusive chapter end, empty while current.
    story_from: Story-order rank when the entity became valid.
    story_until: Exclusive end rank, empty while current.
    summary: Current prose summary of the entity.
    match_score: Optional score from identity search.
    match_source: Optional search tier that produced the match.

Example:
    A scoped recall for UID ``e-linxian`` projects Lin Xian's current ``境界`` value with its active aliases and does not merge another tenant's same-named character."""
    uid: str
    name: str
    type: str
    aliases: list[AliasInfo] = field(default_factory=list)
    active_labels: list[str] = field(default_factory=list)
    current_properties: dict = field(default_factory=dict)
    valid_from: str = ""
    valid_until: str = ""
    story_from: int = 0
    story_until: str = ""
    summary: str = ""
    match_score: float = None
    match_source: str = None


@dataclass
class FactInfo:
    """Project one directed graph fact with both reveal-time and story-time validity.

Attributes:
    uid: Stable relationship UID.
    direction: Whether the fact is outgoing or incoming from the requested entity.
    relation: Canonical relation type, such as ``BELONGS_TO``.
    role: Optional narrative role for the edge.
    description: Prose evidence describing the relationship.
    source: Source entity projection.
    target: Target entity projection.
    valid_from: Reveal chapter where the fact becomes visible.
    valid_until: Exclusive reveal end, empty while current.
    is_valid: Whether the fact is currently active.
    world_id: Tenant-local world key for this fact.
    story_from: Story-rank start.
    story_until: Exclusive story-rank end, empty while current.
    revealed_at: Chapter IDs where the fact was revealed.
    event_uid: Optional event associated with the fact.

Example:
    A W0 read can return Lin Xian's ``BELONGS_TO`` fact to Tian Cai Club with ``revealed_at=["ch.12"]`` and a story rank, while retaining an invalidated fact for history reads."""
    uid: str
    direction: str
    relation: str
    role: str = ""
    description: str = ""
    source: dict = field(default_factory=dict)
    target: dict = field(default_factory=dict)
    valid_from: str = ""
    valid_until: str = ""
    is_valid: bool = True
    world_id: str = ""
    story_from: int = 0
    story_until: str = ""
    revealed_at: list = field(default_factory=list)
    event_uid: str = ""


@dataclass
class TimelineEvent:
    """Represent one projected change in an entity's narrative timeline.

Attributes:
    time: Reveal chapter displayed for the event.
    event_type: Projection kind, such as ``prop_set``, ``label_added``, or ``edge_created``.
    detail: Event-specific values such as property key/value or relation endpoints.
    story_from: Story-rank ordering point for this event.
    world_id: World whose timeline contains the event.

Example:
    A transition from ``境界=["筑基期"]`` to ``["金丹期"]`` becomes a ``prop_updated`` event with its old/new values and W0 story rank."""
    time: str
    event_type: str
    detail: dict = field(default_factory=dict)
    story_from: int = 0
    world_id: str = ""


@dataclass
class WriteResult:
    """Accumulate the observable outcome of one graph write batch.

Attributes:
    batch_id: Caller-supplied idempotency/correlation ID for the write plan.
    entities_created: UIDs created in the batch.
    entities_updated: UIDs whose persisted entity state changed.
    facts_created: Created fact records or their persisted identifiers.
    facts_invalidated: UIDs of facts closed by the batch.
    skipped_duplicates: Number of duplicate fact proposals skipped.
    llm_judgments_made: Identity/duplicate judgments performed during the batch.
    property_outcomes: Per-property status, resolution decision, and affected slot details, including skipped outcomes.
    changes: Typed change records emitted for downstream projection only when a persisted change occurred.

Example:
    For a repeated ``境界=金丹期`` update, the result can carry a skipped property outcome while ``entities_updated`` and ``changes`` remain empty."""
    batch_id: str
    entities_created: list[str] = field(default_factory=list)
    entities_updated: list[str] = field(default_factory=list)
    facts_created: list[dict] = field(default_factory=list)
    facts_invalidated: list[str] = field(default_factory=list)
    skipped_duplicates: int = 0
    llm_judgments_made: int = 0
    property_outcomes: list[dict] = field(default_factory=list)
    merge_results: list[dict] = field(default_factory=list)
    changes: list = field(default_factory=list)


@dataclass
class RelationMeta:
    """Declare endpoint constraints and behavior for one canonical relation type.

Attributes:
    source_types: Allowed source entity types; ``"*"`` permits any type.
    target_types: Allowed target entity types; ``"*"`` permits any type.
    triggers_label: Whether writing the relation materializes a label on an endpoint.
    reversible: Whether reverse-direction matching is allowed for identity/evaluation.
    typical_roles: Suggested narrative role strings for extraction and review.

Example:
    Registry metadata for ``BELONGS_TO`` constrains faction membership endpoints and can trigger a faction label used by novel-scoped cleanup."""
    source_types: list[str]
    target_types: list[str]
    triggers_label: bool = False
    reversible: bool = False
    typical_roles: list[str] = field(default_factory=list)


# ── Write operation descriptors ────────────────────────────


@dataclass(frozen=True)
class StoryAnchor:
    """Identify one persisted story-time endpoint used for placement.

    ``uid`` may identify an event entity or an existing fact edge in the same
    novel/world. ``endpoint`` selects its inclusive start or exclusive end
    coordinate. The anchor is resolved inside the writer transaction so a
    placement cannot accidentally use a similarly named object from another
    world.
    """

    uid: str
    endpoint: Literal["start", "end"] = "start"

    def __post_init__(self) -> None:
        if not isinstance(self.uid, str) or not self.uid.strip():
            raise ValueError("story anchor uid is required")
        if self.endpoint not in {"start", "end"}:
            raise ValueError("story anchor endpoint must be 'start' or 'end'")


@dataclass(frozen=True)
class StoryPlacement:
    """Describe a story-rank slot bounded by zero, one, or two anchors.

    ``after`` is the lower bound and ``before`` is the upper bound. With no
    anchors, ``past=True`` requires a frozen ``fallback_upper_rank`` and uses
    the interval ``[0, fallback_upper_rank]``. The caller supplies the bound
    using the chapter-entry frontier or a known scene.
    """

    after: StoryAnchor | None = None
    before: StoryAnchor | None = None
    past: bool = False
    fallback_upper_rank: int | None = None

    def __post_init__(self) -> None:
        if self.after is not None and not isinstance(self.after, StoryAnchor):
            raise TypeError("placement.after must be a StoryAnchor")
        if self.before is not None and not isinstance(self.before, StoryAnchor):
            raise TypeError("placement.before must be a StoryAnchor")
        if type(self.past) is not bool:
            raise TypeError("placement.past must be a boolean")
        if self.after is None and self.before is None and not self.past:
            raise ValueError("placement requires an anchor or past=true")
        if self.past and self.before is None and self.fallback_upper_rank is None:
            raise ValueError("past placement without a before anchor requires fallback_upper_rank")
        if not self.past and self.fallback_upper_rank is not None:
            raise ValueError("fallback_upper_rank requires past placement")
        if self.fallback_upper_rank is not None:
            if type(self.fallback_upper_rank) is not int or self.fallback_upper_rank < 0:
                raise ValueError("fallback_upper_rank must be a non-negative integer")


@dataclass
class EntityWriteOp:
    """Describe one entity create/update/delete phase in an ordered write plan.

Attributes:
    op_type: Entity operation family, such as ``create`` or ``update``.
    entity_data: Tenant/world-scoped entity fields and requested scalar changes.
    prop_ops: Ordered property operations applied as part of the entity update.

Example:
    An update operation can carry Lin Xian's UID, ``novel_id="novel-a"``, ``local_world_id="W0"``, and a property set to ``境界=金丹期``."""
    op_type: str
    entity_data: dict = field(default_factory=dict)
    prop_ops: list = field(default_factory=list)


@dataclass
class EntityMergeWriteOp:
    """Describe a novel identity merge and the world authority of its caller.

    The operation deliberately carries the model's explicit merge groups rather
    than making the writer infer semantic equivalence. Records outside those
    groups are reattached conservatively; selected property groups can combine
    their version chains and selected edge groups can union their rank bounds.

    Attributes:
        survivor_uid: UID retained as the entity identity.
        absorbed_uid: UID whose records are redirected for the selected world.
        novel_id: Novel tenant owning both entities.
        world_id: Tenant-qualified storage world, for example "novel-a::W0".
        local_world_id: Caller-visible world ID used in change records.
        chapter: Normalized chapter at which this merge becomes readable.
        property_merges: Explicit property-slot merge groups.
        edge_merges: Explicit relationship merge groups.
        reason: Human/audit explanation for the identity decision.

    Example:
        A merge in W0 can keep "p-name" and combine "p-name-copy" with
        mode="combine_history" while leaving unlisted slots separate."""

    survivor_uid: str
    absorbed_uid: str
    novel_id: str
    world_id: str
    local_world_id: str = ""
    chapter: str = ""
    property_merges: list[dict] = field(default_factory=list)
    edge_merges: list[dict] = field(default_factory=list)
    reason: str = ""
    authorized_world_ids: tuple[str, ...] = ()


@dataclass
class FactWriteOp:
    """Describe one fact operation with resolved endpoint identity and temporal scope.

Attributes:
    op_type: Fact operation, such as create, invalidate, update, or delete.
    source_uid: Resolved source entity UID.
    target_uid: Resolved target entity UID.
    relation: Canonical relation name.
    role: Optional relation role.
    description: Evidence text retained with the fact.
    valid_from: Reveal chapter start.
    valid_until: Optional exclusive reveal end.
    existing_uid: Existing fact UID when mutating a fact.
    source_text: Original text used for resolution/diagnostics.
    world_id: Storage world identifier for the graph write.
    novel_id: Required tenant scope.
    local_world_id: Caller-visible world ID before storage scoping.
    story_from: Optional allocated story rank.
    story_until: Optional exclusive story-rank end.
    revealed_at: Chapter attached to the fact operation.
    event_uid: Optional associated event UID.
    inherits_event_start: Whether this participation start follows its event.
    temporal: Extraction temporal directive, including anchor metadata when applicable.

Example:
    A chapter-12 extraction can plan ``Lin Xian -[BELONGS_TO]-> Tian Cai Club`` with tenant ``novel-a``, local world W0, reveal ``ch.12``, and the resolved endpoint UIDs."""
    op_type: str
    source_uid: str = ""
    target_uid: str = ""
    relation: str = ""
    role: str | None = ""
    description: str | None = ""
    valid_from: str = ""
    valid_until: str = ""
    existing_uid: str = ""
    source_text: str = ""
    world_id: str = ""
    novel_id: str = ""
    local_world_id: str = ""
    story_from: int = None
    story_until: int | str | None = None
    revealed_at: str = ""
    event_uid: str = ""
    inherits_event_start: bool = False
    temporal: dict | None = None


@dataclass
class WorldWriteOp:
    """Describe one world creation or metadata update in a graph write plan.

Attributes:
    op_type: World operation, such as ``create`` or ``update``.
    world_data: World ID and fields such as label, description, fork parent, and fork rank.

Example:
    The first chapter write can include ``WorldWriteOp("create", {"world_id": "W0", "label": "主线"})`` before creating W0 entities."""
    op_type: str
    world_data: dict = field(default_factory=dict)


@dataclass
class LabelWriteOp:
    """Describe one label change tied to an entity UID and reveal timestamp.

Attributes:
    op_type: Label operation, usually add or remove.
    entity_uid: UID of the entity receiving the label.
    label_name: Label text materialized for this novel.
    timestamp: Reveal chapter for the label change.

Example:
    A W0 ``BELONGS_TO`` fact for Lin Xian and Tian Cai Club can produce an add-label operation for ``天才俱乐部`` at ``ch.12``."""
    op_type: str
    entity_uid: str = ""
    label_name: str = ""
    timestamp: str = ""


@dataclass
class AliasWriteOp:
    """Describe an alias mutation for one already-resolved entity.

Attributes:
    op_type: Alias operation, such as set or delete.
    entity_uid: Stable UID of the entity whose names are changing.
    alias_data: Alias text and any chapter/story validity bounds.

Example:
    When Lin Xian is later called ``林掌门``, an alias operation targets the same entity UID and records the reveal chapter instead of creating a duplicate entity."""
    op_type: str
    entity_uid: str = ""
    alias_data: dict = field(default_factory=dict)


@dataclass
class PropertyWriteOp:
    """Describe one resolved property-slot mutation or temporal correction.

Attributes:
    op_type: Property operation such as set, invalidate, set_reveal, canonical_rename, or alias change.
    entity_uid: Owner entity UID.
    property_uid: Stable UID of the property slot when known.
    key: Requested or canonical property name.
    world_id: Storage-world identifier for the property version.
    novel_id: Tenant owning the entity and slot.
    story_from: Story rank for the new version or correction.
    reveal_at: Narrative chapter for the value change.
    values: Ordered property values written by a set operation.
    create_new: Whether an explicitly approved new slot may be created.
    resolution_action: Identity decision governing reuse, separation, or rename.
    keep_old_as_alias: Whether a canonical rename retains the prior name as an alias.

Example:
    Updating Lin Xian's resolved ``p-realm`` slot to ``境界=["金丹期"]`` in novel-a/W0 at ``ch.12`` preserves slot identity and appends a version at the supplied story rank."""
    op_type: str
    entity_uid: str = ""
    property_uid: str = ""
    key: str = ""
    world_id: str = ""
    novel_id: str = ""
    story_from: int = 0
    reveal_at: str = ""
    values: list = field(default_factory=list)
    create_new: bool = False
    resolution_action: str = ""
    keep_old_as_alias: bool = True
    # Story-axis correction fields.  They are populated only for ``set_story``
    # operations, leaving normal set/reveal/delete calls unchanged.
    version: int | None = None
    version_uid: str = ""
    expected_story_from: int | None = None
    new_story_from: int | None = None
    story_until: int | str | None = None
    previous_version: int | None = None
    previous_version_uid: str = ""
    placement: StoryPlacement | None = None


@dataclass
class EventUpdates:
    """Collect changes to one existing event, including its properties and temporal bounds.

Attributes:
    set_properties: Property writes applied to the event entity.
    invalidate_properties: Property slots whose values are invalidated.
    summary: Replacement event summary, or ``None`` when unchanged.
    valid_from: Reveal start chapter, or ``None`` when not changed.
    valid_until: Exclusive reveal end, or ``None`` when not changed.
    story_from: Optional story-rank update.
    name: New canonical name, or None to retain the name; UID and edges stay fixed.

Example:
    Updating the event ``逆流河之战`` can set its summary and close its reveal interval at ``ch.210`` without changing its other fields."""
    set_properties: list[PropInput] = field(default_factory=list)
    invalidate_properties: list[dict] = field(default_factory=list)
    summary: str = None
    valid_from: str = None
    valid_until: str = None
    story_from: int = None
    story_until: int | str | None = None
    end_placement: StoryPlacement | None = None
    end_story: bool = False
    name: str | None = None


@dataclass(frozen=True)
class EmbeddingTarget:
    """Identify one entity requiring an embedding refresh under its owning novel scope.

Attributes:
    novel_id: Tenant that owns the entity; must be non-empty.
    uid: Stable entity UID within the tenant; must be non-empty.

Example:
    When two novels both contain UID ``shared-uid``, ``EmbeddingTarget("novel-a", "shared-uid")`` and ``EmbeddingTarget("novel-b", "shared-uid")`` remain distinct refresh targets."""

    novel_id: str
    uid: str

    def __post_init__(self) -> None:
        """Reject an embedding target that lacks either tenant or entity identity.

Returns:
    None: Accepts a target only after both IDs contain non-whitespace text.

Raises:
    ValueError: If ``novel_id`` or ``uid`` is empty or whitespace-only, preventing an unscoped deferred embedding refresh.

Example:
    ``EmbeddingTarget("novel-a", "shared-uid")`` is valid; ``EmbeddingTarget("", "shared-uid")`` raises ``ValueError`` before the target enters a write plan."""

        if not self.novel_id.strip() or not self.uid.strip():
            raise ValueError("embedding target requires novel_id and uid")


@dataclass
class AssertionPatch:
    """Update an existing semantic object's assertion properties in its owning transaction."""

    kind: str
    uid: str
    novel_id: str
    updates: dict = field(default_factory=dict)


@dataclass
class WritePlan:
    """Group ordered graph mutation operations and the derived write/effect metadata for one batch.

Attributes:
    batch_id: Stable batch/correlation ID.
    world_ops: World operations executed before dependent entities.
    entity_ops: Entity operations in plan order.
    fact_ops: Relationship operations after endpoint writes.
    label_ops: Explicit label changes.
    alias_ops: Alias mutations.
    property_ops: Property-slot changes.
    affected_entity_uids: UIDs used for validation and reporting.
    embed_targets: Tenant/UID pairs whose vectors need post-commit refresh.
    all_ops_for_logging: Serializable operation descriptions for audit/logging.

Example:
    A chapter batch creates W0, creates Lin Xian, writes a ``BELONGS_TO`` fact, and records ``EmbeddingTarget("novel-a", "uid-linxian")`` for post-commit refresh; the transaction layer owns commit/rollback."""
    batch_id: str
    assertion_ops: list[AssertionPatch] = field(default_factory=list)
    world_ops: list[WorldWriteOp] = field(default_factory=list)
    entity_ops: list[EntityWriteOp] = field(default_factory=list)
    fact_ops: list[FactWriteOp] = field(default_factory=list)
    label_ops: list[LabelWriteOp] = field(default_factory=list)
    alias_ops: list[AliasWriteOp] = field(default_factory=list)
    property_ops: list[PropertyWriteOp] = field(default_factory=list)
    entity_merge_ops: list[EntityMergeWriteOp] = field(default_factory=list)
    affected_entity_uids: set = field(default_factory=set)
    embed_targets: set[EmbeddingTarget] = field(default_factory=set)
    all_ops_for_logging: list[dict] = field(default_factory=list)


@dataclass
class MatchResult:
    """Represent entity identity resolution for one extracted name before a write decision.

Attributes:
    query: Extracted name or mention being resolved.
    match: Selected entity when resolution is unambiguous.
    candidates: Ranked alternatives inspected by the resolver or judge.
    confidence: Resolution confidence category.
    needs_llm_judgment: Whether an explicit judge is required before choosing a UID.

Example:
    Searching a chapter mention ``林掌门`` may return ``林弦`` as a candidate via an active alias; if confidence is insufficient, the result requests judgment rather than creating/merging identity blindly."""
    query: str
    match: EntityInfo = None
    candidates: list[EntityInfo] = field(default_factory=list)
    confidence: str = "none"
    needs_llm_judgment: bool = False


@dataclass
class ExtractionResult:
    """Hold the entity and relation proposals extracted from a chapter before persistence.

Attributes:
    entities: Entity proposal mappings with names, types, aliases, and properties.
    relations: Relation proposal mappings with source/target mentions and temporal metadata.

Example:
    A chapter extraction can propose Lin Xian's ``境界=金丹期`` plus a ``BELONGS_TO`` relation to Tian Cai Club; resolution and write planning happen after this value is returned."""
    entities: list[dict] = field(default_factory=list)
    relations: list[dict] = field(default_factory=list)


@dataclass
class WorldInfo:
    """Project the metadata and story-order counter for one world inside a novel.

Attributes:
    world_id: Caller-visible local world ID, such as W0.
    label: Human-readable world label.
    description: World branch description.
    progress: Current narrative progress summary.
    forked_from: Parent world ID for a branch, empty for the primary world.
    fork_rank: Parent story-rank snapshot at which the branch begins.
    story_counter: Next-allocation state for story ranks in this world.

Example:
    A W1 flashback branch can report ``forked_from="W0"`` and a fork rank while keeping its own story counter separate from W0."""
    world_id: str
    label: str = ""
    description: str = ""
    progress: str = ""
    forked_from: str = ""
    fork_rank: str = ""
    story_counter: int = 0


@dataclass
class JudgeQuestion:
    """Package one unresolved identity or relation decision for an explicit judgment step.

Attributes:
    question_id: Stable identifier used to correlate the judge response.
    question_type: Decision category such as entity identity or relation validity.
    context: Evidence and requested decision details from the chapter extraction.
    existing_entities: Candidate entity projections shown to the judge.

Example:
    When chapter prose calls Lin Xian ``林掌门``, the question context can include that mention plus the candidate's UID, canonical name, and aliases so the judge can decide reuse versus a distinct entity."""
    question_id: str
    question_type: str
    context: dict = field(default_factory=dict)
    existing_entities: list[EntityInfo] = field(default_factory=list)
