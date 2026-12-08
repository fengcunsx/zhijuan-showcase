"""ChangeRecord subclasses for tracking all Neo4j write operations."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field


def summarize_update_shape(changes) -> dict[str, int]:
    """Count semantic update effects across live records or serialized extraction records.

    Only entity creation and entity update records contribute to the returned
    counters. Other graph changes are ignored so callers can compare property,
    alias, and summary effects between extraction runs.

    Args:
        changes: Iterable of live change dataclasses or serialized mappings; e.g. ``changes=[]``.
        one creation of 方源 with ``境界=凡人`` and one update adding
        ``境界=元婴期`` plus alias ``血海老祖``.

    Returns:
        Counter values as a plain mapping.
        input, ``{"properties_on_create": 1, "property_versions": 1, "aliases_added": 1}``.

    Example:
        ``shape = summarize_update_shape([EntityCreated(uid="entity-fang-yuan", properties=[{"key": "境界", "values": ["凡人"]}]), EntityUpdated(uid="entity-fang-yuan", added_properties=[{"key": "境界", "values": ["元婴期"]}], added_aliases=[{"name": "血海老祖"}])])``
        The same accounting works when those records have first been serialized to dictionaries."""

    def field(item, name, default=None):
        """Read one named value from either a persisted change mapping or a live dataclass.

        Args:
            item: Stored graph change; e.g. ``item=item``.
            an ``EntityUpdated`` record for 方源's cultivation property.
            name: Field to read; e.g. ``name="林越"``.
            default: Value used when that field is absent; e.g. ``default=default``.
            ``()`` for an absent property list.

        Returns:
            The mapping value, dataclass attribute, or supplied default.
            field-dependent; for the example, ``field(change, "added_properties", ())``
            returns the list of chapter-50 property versions.

        Example:
            ``added = field(change, "added_properties", ())``
            This lets one summary pass handle both retained JSON extracts and live changes."""
        # Stored extracts are dicts carrying `_type`; live changes are dataclasses.
        # Accepting both lets the same accounting re-read retained runs, which is how
        # a pre-change baseline is obtained without paying for another run.
        if isinstance(item, Mapping):
            return item.get(name, default)
        return getattr(item, name, default)

    shape = Counter()
    for item in changes:
        kind = (
            str(item.get("_type", "")) if isinstance(item, Mapping)
            else type(item).__name__
        )
        if kind == "EntityCreated":
            shape["properties_on_create"] += len(field(item, "properties") or ())
            continue
        if kind != "EntityUpdated":
            continue
        added = list(field(item, "added_properties") or ())
        ended = list(field(item, "invalidated_properties") or ())
        aliases = list(field(item, "added_aliases") or ())
        shape["property_versions"] += len(added)
        shape["properties_ended"] += len(ended)
        shape["aliases_added"] += len(aliases)
        if field(item, "summary_changed", False) and not (added or ended or aliases):
            shape["summary_only"] += 1
    return dict(shape)


@dataclass
class ChangeRecord:
    """Base record for all Neo4j write operations.

    Attributes:
        timestamp: ``str``
        novel_id: ``str``

    Example:
        ``ChangeRecord(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        timestamp: ``str``
        novel_id: ``str``"""
    timestamp: str = ""
    novel_id: str = ""
    change_id: str = field(default="", kw_only=True)
    origin_sequence: int = field(default=0, kw_only=True)
    assertion: dict = field(default_factory=dict, kw_only=True)
    graph_projection: list = field(default_factory=list, kw_only=True)


# ── World ──────────────────────────────────────────────────


@dataclass
class WorldCreated(ChangeRecord):
    """Record one worldcreated graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        world_id: ``str`` value recorded for this change.
        label: ``str`` value recorded for this change.
        description: ``str`` value recorded for this change.
        progress: ``str`` value recorded for this change.
        forked_from: ``str`` value recorded for this change.
        fork_rank: ``str`` value recorded for this change.

    Example:
        ``WorldCreated(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", world_id="W0", label="主线", description="方源重生后的主线世界", progress="方源在第五十章突破至元婴期")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        world_id: ``str``
        label: ``str``
        description: ``str``
        progress: ``str``
        forked_from: ``str``
        fork_rank: ``str``"""
    world_id: str = ""
    label: str = ""
    description: str = ""
    progress: str = ""
    forked_from: str = ""
    fork_rank: str = ""


@dataclass
class WorldUpdated(ChangeRecord):
    """Record one worldupdated graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        world_id: ``str`` value recorded for this change.
        label: ``str`` value recorded for this change.
        description: ``str`` value recorded for this change.
        progress: ``str`` value recorded for this change.

    Example:
        ``WorldUpdated(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", world_id="W0", progress="方源在第五十章突破至元婴期")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        world_id: ``str``
        label: ``str``
        description: ``str``
        progress: ``str``"""
    world_id: str = ""
    label: str = ""
    description: str = ""
    progress: str = ""


# ── Entity ─────────────────────────────────────────────────


@dataclass
class EntityCreated(ChangeRecord):
    """Record one entitycreated graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        uid: ``str`` value recorded for this change.
        name: ``str`` value recorded for this change.
        type: ``str`` value recorded for this change.
        world_id: ``str`` value recorded for this change.
        story_from: ``int`` value recorded for this change.
        story_until: ``str`` value recorded for this change.
        aliases: ``list`` value recorded for this change.
        properties: ``list`` value recorded for this change.
        summary: ``str`` value recorded for this change.
        valid_from: Narrative start chapter at creation, when recorded.
        valid_until: Exclusive narrative end chapter at creation, when recorded.

    Example:
        ``EntityCreated(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", uid="entity-fang-yuan", name="方源", type="人物", world_id="W0", aliases=[{"name": "古月方源", "valid_from": "ch.00001", "valid_until": ""}], properties=[{"key": "境界", "values": ["凡人"], "valid_from": "ch.00001"}], summary="古月一族少年")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        uid: ``str``
        name: ``str``
        type: ``str``
        world_id: ``str``
        story_from: ``int``
        story_until: ``str``
        aliases: ``list``
        properties: ``list``
        summary: ``str``"""
    uid: str = ""
    name: str = ""
    type: str = ""
    world_id: str = ""
    story_from: int = 0
    story_until: str = ""
    aliases: list = field(default_factory=list)
    properties: list = field(default_factory=list)
    summary: str = ""
    valid_from: str = ""
    valid_until: str = ""


@dataclass
class EntityUpdated(ChangeRecord):
    """Record one entityupdated graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        uid: ``str`` value recorded for this change.
        name: ``str`` value recorded for this change.
        world_id: ``str`` value recorded for this change.
        added_aliases: ``list`` value recorded for this change.
        added_properties: ``list`` value recorded for this change.
        invalidated_properties: ``list`` value recorded for this change.
        summary_changed: ``bool`` value recorded for this change.
        story_interval_changed: ``bool`` value recorded for this change.

    Example:
        ``EntityUpdated(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", uid="entity-fang-yuan", name="方源", world_id="W0", added_properties=[{"key": "境界", "values": ["元婴期"], "valid_from": "ch.00050"}], invalidated_properties=[{"key": "境界", "valid_until": "ch.00050"}])``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        uid: ``str``
        name: ``str``
        world_id: ``str``
        added_aliases: ``list``
        added_properties: ``list``
        invalidated_properties: ``list``
        summary_changed: ``bool``
        story_interval_changed: ``bool``"""
    uid: str = ""
    name: str = ""
    world_id: str = ""
    added_aliases: list = field(default_factory=list)
    added_properties: list = field(default_factory=list)
    invalidated_properties: list = field(default_factory=list)
    summary_changed: bool = False
    summary: str = ""
    story_interval_changed: bool = False


@dataclass
class EntityNameChanged(ChangeRecord):
    """Record one entitynamechanged graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        uid: ``str`` value recorded for this change.
        old_name: ``str`` value recorded for this change.
        new_name: ``str`` value recorded for this change.

    Example:
        ``EntityNameChanged(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", uid="entity-fang-yuan", old_name="古月方源", new_name="方源")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        uid: ``str``
        old_name: ``str``
        new_name: ``str``"""
    uid: str = ""
    old_name: str = ""
    new_name: str = ""


@dataclass
class EntityTypeChanged(ChangeRecord):
    """Record one entitytypechanged graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        uid: ``str`` value recorded for this change.
        name: ``str`` value recorded for this change.
        old_type: ``str`` value recorded for this change.
        new_type: ``str`` value recorded for this change.

    Example:
        ``EntityTypeChanged(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", uid="entity-fang-yuan", name="方源", old_type="概念", new_type="人物")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        uid: ``str``
        name: ``str``
        old_type: ``str``
        new_type: ``str``"""
    uid: str = ""
    name: str = ""
    old_type: str = ""
    new_type: str = ""


@dataclass
class EntitySummaryChanged(ChangeRecord):
    """Record one entitysummarychanged graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        uid: ``str`` value recorded for this change.
        name: ``str`` value recorded for this change.
        old_summary: ``str`` value recorded for this change.
        new_summary: ``str`` value recorded for this change.

    Example:
        ``EntitySummaryChanged(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", uid="entity-fang-yuan", name="方源", old_summary="古月一族少年", new_summary="方源在第五十章突破至元婴期")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        uid: ``str``
        name: ``str``
        old_summary: ``str``
        new_summary: ``str``"""
    uid: str = ""
    name: str = ""
    old_summary: str = ""
    new_summary: str = ""


@dataclass
class EntityStoryChanged(ChangeRecord):
    """Record one entitystorychanged graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        uid: ``str`` value recorded for this change.
        name: ``str`` value recorded for this change.
        old_story_from: ``int`` value recorded for this change.
        new_story_from: ``int`` value recorded for this change.
        old_story_until: ``str`` value recorded for this change.
        new_story_until: ``str`` value recorded for this change.

    Example:
        ``EntityStoryChanged(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", uid="entity-fang-yuan", name="方源", old_story_from=0, new_story_from=50000000)``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        uid: ``str``
        name: ``str``
        old_story_from: ``int``
        new_story_from: ``int``
        old_story_until: ``str``
        new_story_until: ``str``"""
    uid: str = ""
    name: str = ""
    old_story_from: int = 0
    new_story_from: int = 0
    old_story_until: str = ""
    new_story_until: str = ""
    world_id: str = ""


@dataclass
class EntityInvalidated(ChangeRecord):
    """Record one entityinvalidated graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        uid: ``str`` value recorded for this change.
        name: ``str`` value recorded for this change.
        story_until: ``str`` value recorded for this change.

    Example:
        ``EntityInvalidated(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", uid="entity-fang-yuan", name="方源", story_until="80000000")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        uid: ``str``
        name: ``str``
        story_until: ``str``"""
    uid: str = ""
    name: str = ""
    story_until: str = ""


@dataclass
class EntitiesMerged(ChangeRecord):
    """Two entities were merged into one (post-edge re-dedup).

    Attributes:
        survivor_uid: ``str``
        survivor_name: ``str``
        absorbed_uid: ``str``
        absorbed_name: ``str``
        merge_reason: ``str``
        confidence: ``str``
        properties_migrated: ``int``
        edges_migrated: ``int``
        aliases_migrated: ``list``

    Example:
        ``EntitiesMerged(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", survivor_uid="entity-fang-yuan", survivor_name="方源", absorbed_uid="entity-fang-yuan-duplicate", absorbed_name="古月方源", merge_reason="duplicate extraction for the same person", confidence="high", properties_migrated=1, edges_migrated=2, aliases_migrated=["古月方源"])``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        survivor_uid: ``str``
        survivor_name: ``str``
        absorbed_uid: ``str``
        absorbed_name: ``str``
        merge_reason: ``str``
        confidence: ``str``
        properties_migrated: ``int``
        edges_migrated: ``int``
        aliases_migrated: ``list``"""
    survivor_uid: str = ""
    survivor_name: str = ""
    absorbed_uid: str = ""
    absorbed_name: str = ""
    merge_reason: str = ""       # "name_rename" | "alias_collision"
    confidence: str = ""         # "high" | "medium" | "low"
    properties_migrated: int = 0
    edges_migrated: int = 0
    aliases_migrated: list = field(default_factory=list)
    world_id: str = ""
    property_uid_remaps: dict[str, str] = field(default_factory=dict)
    version_uid_remaps: dict[str, str] = field(default_factory=dict)
    edge_uid_remaps: dict[str, str] = field(default_factory=dict)
    new_edges: list[dict] = field(default_factory=list)
    novel_wide: bool = False
    affected_world_ids: list[str] = field(default_factory=list)
    retired_edges: list[dict] = field(default_factory=list)


@dataclass
class WikiMemoryChanged(ChangeRecord):
    """An applied chapter Wiki change tied to a range in the approved prose."""

    world_id: str = ""
    operation: str = ""
    entry_id: str = ""
    source_range: dict = field(default_factory=dict)


@dataclass
class EntityDeleted(ChangeRecord):
    """Entity physically deleted (absorbed during merge, or hard-deleted via delete_entity).

    Attributes:
        uid: ``str``
        name: ``str``
        merged_into_uid: ``str``
        edges_deleted: ``int``
        aliases_deleted: ``int``
        props_deleted: ``int``
        labels_revoked: ``int``

    Example:
        ``EntityDeleted(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", uid="entity-fang-yuan-duplicate", name="古月方源", merged_into_uid="entity-fang-yuan", edges_deleted=2, aliases_deleted=1, props_deleted=1)``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        uid: ``str``
        name: ``str``
        merged_into_uid: ``str``
        edges_deleted: ``int``
        aliases_deleted: ``int``
        props_deleted: ``int``
        labels_revoked: ``int``"""
    uid: str = ""
    name: str = ""
    merged_into_uid: str = ""
    # Impact面 (hard delete via delete_entity) — default 0 keeps merge usage unaffected
    edges_deleted: int = 0
    aliases_deleted: int = 0
    props_deleted: int = 0
    labels_revoked: int = 0


# ── Property ───────────────────────────────────────────────


@dataclass
class PropertySet(ChangeRecord):
    """Record one propertyset graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        entity_uid: ``str`` value recorded for this change.
        property_uid: ``str`` value recorded for this change.
        canonical_key: ``str`` value recorded for this change.
        requested_key: ``str`` value recorded for this change.
        values: ``list`` value recorded for this change.
        world_id: ``str`` value recorded for this change.
        story_from: ``int`` value recorded for this change.

    Example:
        ``PropertySet(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", entity_uid="entity-fang-yuan", property_uid="property-fang-yuan-cultivation-v1", canonical_key="境界", requested_key="修为境界", values=["元婴期"], world_id="W0", story_from=50000000)``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        entity_uid: ``str``
        property_uid: ``str``
        canonical_key: ``str``
        requested_key: ``str``
        values: ``list``
        world_id: ``str``
        story_from: ``int``"""
    entity_uid: str = ""
    property_uid: str = ""
    canonical_key: str = ""
    requested_key: str = ""
    values: list = field(default_factory=list)
    world_id: str = ""
    story_from: int = 0
    version_uid: str = ""
    story_until: str = ""
    end_revealed_at: str = ""
    end_reveal_mode: str = ""
    end_reveal_source_uid: str = ""
    predecessor_version_uid: str = ""
    successor_version_uid: str = ""
    predecessor_story_until: str = ""
    predecessor_end_revealed_at: str = ""


@dataclass
class PropertyDeleted(ChangeRecord):
    """Record one propertydeleted graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        entity_uid: ``str`` value recorded for this change.
        property_uid: ``str`` value recorded for this change.
        canonical_key: ``str`` value recorded for this change.
        requested_key: ``str`` value recorded for this change.
        world_id: ``str`` value recorded for this change.
        story_from: ``int`` value recorded for this change.

    Example:
        ``PropertyDeleted(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", entity_uid="entity-fang-yuan", property_uid="property-fang-yuan-cultivation-v1", canonical_key="境界", requested_key="境界", world_id="W0", story_from=50000000)``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        entity_uid: ``str``
        property_uid: ``str``
        canonical_key: ``str``
        requested_key: ``str``
        world_id: ``str``
        story_from: ``int``"""
    entity_uid: str = ""
    property_uid: str = ""
    canonical_key: str = ""
    requested_key: str = ""
    world_id: str = ""
    story_from: int = 0
    version_uid: str = ""
    story_until: str = ""
    end_revealed_at: str = ""


@dataclass
class PropertyRevealChanged(ChangeRecord):
    """Record one propertyrevealchanged graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        entity_uid: ``str`` value recorded for this change.
        property_uid: ``str`` value recorded for this change.
        canonical_key: ``str`` value recorded for this change.
        requested_key: ``str`` value recorded for this change.
        world_id: ``str`` value recorded for this change.
        story_from: ``int`` value recorded for this change.
        old_reveal_at: ``str`` value recorded for this change.
        new_reveal_at: ``str`` value recorded for this change.

    Example:
        ``PropertyRevealChanged(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", entity_uid="entity-fang-yuan", property_uid="property-fang-yuan-cultivation-v1", canonical_key="境界", requested_key="境界", old_reveal_at="ch.00001", new_reveal_at="ch.00050")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        entity_uid: ``str``
        property_uid: ``str``
        canonical_key: ``str``
        requested_key: ``str``
        world_id: ``str``
        story_from: ``int``
        old_reveal_at: ``str``
        new_reveal_at: ``str``"""
    entity_uid: str = ""
    property_uid: str = ""
    canonical_key: str = ""
    requested_key: str = ""
    world_id: str = ""
    story_from: int = 0
    old_reveal_at: str = ""
    new_reveal_at: str = ""
    version_uid: str = ""
    linked_previous_version_uid: str = ""
    old_previous_end_reveal: str = ""
    new_previous_end_reveal: str = ""


@dataclass
class PropertyStoryChanged(ChangeRecord):
    """Record a story-axis correction on one exact property version.

    The property history keeps the value identity and narrative reveal chapter
    stable while this record reports the old/new story interval.  If the caller
    explicitly repaired the immediately preceding version, its old/new end is
    included as well; otherwise those fields remain empty.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        entity_uid: Owning entity UID.
        property_uid: Stable property-slot UID.
        canonical_key: Current canonical property key.
        requested_key: Key supplied by the caller, if any.
        world_id: Storage-qualified world ID projected for the caller.
        version: Corrected property version number.
        old_story_from: Previous inclusive story start.
        new_story_from: Corrected inclusive story start.
        old_story_until: Previous exclusive story end.
        new_story_until: Corrected exclusive story end.
        previous_version: Explicitly repaired adjacent version, or ``0``.
        previous_old_story_until: Its previous exclusive story end.
        previous_new_story_until: Its corrected exclusive story end.

    Example:
        Moving v2 from rank ``30`` to ``40`` while explicitly moving v1's
        matching end to ``40`` emits one record containing both interval edits.
    """

    entity_uid: str = ""
    property_uid: str = ""
    canonical_key: str = ""
    requested_key: str = ""
    world_id: str = ""
    version: int = 0
    old_story_from: int = 0
    new_story_from: int = 0
    old_story_until: str = ""
    new_story_until: str = ""
    previous_version: int = 0
    previous_old_story_until: str = ""
    previous_new_story_until: str = ""
    version_uid: str = ""
    previous_version_uid: str = ""


@dataclass
class PropertyAliasAdded(ChangeRecord):
    """Record one propertyaliasadded graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        entity_uid: ``str`` value recorded for this change.
        property_uid: ``str`` value recorded for this change.
        canonical_key: ``str`` value recorded for this change.
        alias: ``str`` value recorded for this change.
        world_id: ``str`` value recorded for this change.

    Example:
        ``PropertyAliasAdded(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", entity_uid="entity-fang-yuan", property_uid="property-fang-yuan-cultivation-v1", canonical_key="境界", alias="修为境界", world_id="W0")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        entity_uid: ``str``
        property_uid: ``str``
        canonical_key: ``str``
        alias: ``str``
        world_id: ``str``"""
    entity_uid: str = ""
    property_uid: str = ""
    canonical_key: str = ""
    alias: str = ""
    world_id: str = ""


@dataclass
class PropertyAliasDeprecated(ChangeRecord):
    """Record one propertyaliasdeprecated graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        entity_uid: ``str`` value recorded for this change.
        property_uid: ``str`` value recorded for this change.
        canonical_key: ``str`` value recorded for this change.
        alias: ``str`` value recorded for this change.
        world_id: ``str`` value recorded for this change.

    Example:
        ``PropertyAliasDeprecated(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", entity_uid="entity-fang-yuan", property_uid="property-fang-yuan-cultivation-v1", canonical_key="境界", alias="修为境界", world_id="W0")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        entity_uid: ``str``
        property_uid: ``str``
        canonical_key: ``str``
        alias: ``str``
        world_id: ``str``"""
    entity_uid: str = ""
    property_uid: str = ""
    canonical_key: str = ""
    alias: str = ""
    world_id: str = ""


@dataclass
class PropertyCanonicalRenamed(ChangeRecord):
    """Record one propertycanonicalrenamed graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        entity_uid: ``str`` value recorded for this change.
        property_uid: ``str`` value recorded for this change.
        old_canonical_key: ``str`` value recorded for this change.
        new_canonical_key: ``str`` value recorded for this change.
        old_name_kept_as_alias: ``bool`` value recorded for this change.
        world_id: ``str`` value recorded for this change.

    Example:
        ``PropertyCanonicalRenamed(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", entity_uid="entity-fang-yuan", property_uid="property-fang-yuan-cultivation-v1", old_canonical_key="境界", new_canonical_key="修为", world_id="W0", old_name_kept_as_alias=True)``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        entity_uid: ``str``
        property_uid: ``str``
        old_canonical_key: ``str``
        new_canonical_key: ``str``
        old_name_kept_as_alias: ``bool``
        world_id: ``str``"""
    entity_uid: str = ""
    property_uid: str = ""
    old_canonical_key: str = ""
    new_canonical_key: str = ""
    old_name_kept_as_alias: bool = True
    world_id: str = ""


# ── Alias ──────────────────────────────────────────────────


@dataclass
class AliasSet(ChangeRecord):
    """Record one aliasset graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        entity_uid: ``str`` value recorded for this change.
        old_name: ``str`` value recorded for this change.
        new_name: ``str`` value recorded for this change.

    Example:
        ``AliasSet(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", entity_uid="entity-fang-yuan", old_name="古月方源", new_name="方源")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        entity_uid: ``str``
        old_name: ``str``
        new_name: ``str``"""
    entity_uid: str = ""
    old_name: str = ""
    new_name: str = ""


@dataclass
class AliasDeleted(ChangeRecord):
    """Record one aliasdeleted graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        entity_uid: ``str`` value recorded for this change.
        name: ``str`` value recorded for this change.

    Example:
        ``AliasDeleted(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", entity_uid="entity-fang-yuan", name="古月方源")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        entity_uid: ``str``
        name: ``str``"""
    entity_uid: str = ""
    name: str = ""


# ── Edge ───────────────────────────────────────────────────


@dataclass
class EdgeCreated(ChangeRecord):
    """Record one edgecreated graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        uid: ``str`` value recorded for this change.
        source_uid: ``str`` value recorded for this change.
        target_uid: ``str`` value recorded for this change.
        relation: ``str`` value recorded for this change.
        role: ``str`` value recorded for this change.
        world_id: ``str`` value recorded for this change.
        story_from: ``int`` value recorded for this change.
        story_until: ``str`` value recorded for this change.
        description: ``str`` value recorded for this change.
        revealed_at: ``list`` value recorded for this change.
        valid_from: Inclusive narrative validity chapter.

    Example:
        ``EdgeCreated(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", uid="edge-fang-yuan-hostile-tian-ting", source_uid="entity-fang-yuan", target_uid="entity-tian-ting", relation="HOSTILE_TO", role="追杀目标", world_id="W0", story_from=50000000, description="天庭持续追查方源的行踪", revealed_at=["ch.00050"])``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        uid: ``str``
        source_uid: ``str``
        target_uid: ``str``
        relation: ``str``
        role: ``str``
        world_id: ``str``
        story_from: ``int``
        story_until: ``str``
        description: ``str``
        revealed_at: ``list``"""
    uid: str = ""
    source_uid: str = ""
    target_uid: str = ""
    relation: str = ""
    role: str = ""
    world_id: str = ""
    story_from: int = 0
    story_until: str = ""
    description: str = ""
    revealed_at: list = field(default_factory=list)
    valid_from: str = ""


@dataclass
class EdgeInvalidated(ChangeRecord):
    """Record one edgeinvalidated graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        uid: ``str`` value recorded for this change.
        source_uid: ``str`` value recorded for this change.
        target_uid: ``str`` value recorded for this change.
        relation: ``str`` value recorded for this change.
        story_until: ``str`` value recorded for this change.
        story_from: Inclusive start rank of the fact being closed.
        valid_until: Chapter where the closing became known.
        world_id: Local world that owns the fact.

    Example:
        ``EdgeInvalidated(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", uid="edge-fang-yuan-hostile-tian-ting", source_uid="entity-fang-yuan", target_uid="entity-tian-ting", relation="HOSTILE_TO", story_until="80000000")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        uid: ``str``
        source_uid: ``str``
        target_uid: ``str``
        relation: ``str``
        story_until: ``str``"""
    uid: str = ""
    source_uid: str = ""
    target_uid: str = ""
    relation: str = ""
    story_until: str = ""
    story_from: int | None = None
    valid_until: str = ""
    world_id: str = ""


@dataclass
class EdgeDeleted(ChangeRecord):
    """Edge physically deleted (hard delete via delete_fact).

    Attributes:
        uid: ``str``
        source_uid: ``str``
        target_uid: ``str``
        relation: ``str``

    Example:
        ``EdgeDeleted(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", uid="edge-fang-yuan-hostile-tian-ting", source_uid="entity-fang-yuan", target_uid="entity-tian-ting", relation="HOSTILE_TO")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        uid: ``str``
        source_uid: ``str``
        target_uid: ``str``
        relation: ``str``"""
    uid: str = ""
    source_uid: str = ""
    target_uid: str = ""
    relation: str = ""


@dataclass
class EdgeUpdated(ChangeRecord):
    """Record one edgeupdated graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        uid: ``str`` value recorded for this change.
        source_uid: ``str`` value recorded for this change.
        target_uid: ``str`` value recorded for this change.
        relation: ``str`` value recorded for this change.
        new_role: ``str`` value recorded for this change.
        new_description: ``str`` value recorded for this change.
        revealed_at: ``str`` value recorded for this change.

    Example:
        ``EdgeUpdated(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", uid="edge-fang-yuan-hostile-tian-ting", source_uid="entity-fang-yuan", target_uid="entity-tian-ting", relation="HOSTILE_TO", new_role="主要追杀目标", new_description="天庭持续追查方源的行踪", revealed_at="ch.00050")``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        uid: ``str``
        source_uid: ``str``
        target_uid: ``str``
        relation: ``str``
        new_role: ``str``
        new_description: ``str``
        revealed_at: ``str``"""
    uid: str = ""
    source_uid: str = ""
    target_uid: str = ""
    relation: str = ""
    new_role: str = ""
    new_description: str = ""
    revealed_at: str = ""
    world_id: str = ""
    updated_fields: tuple[str, ...] = ()


@dataclass
class EdgeStoryChanged(ChangeRecord):
    """Record one edgestorychanged graph-memory change.

    Attributes:
        timestamp: Timestamp of the graph write, inherited from ``ChangeRecord``.
        novel_id: Novel scope for the graph write, inherited from ``ChangeRecord``.
        uid: ``str`` value recorded for this change.
        source_uid: ``str`` value recorded for this change.
        target_uid: ``str`` value recorded for this change.
        relation: ``str`` value recorded for this change.
        old_story_from: ``int`` value recorded for this change.
        new_story_from: ``int`` value recorded for this change.
        old_story_until: ``str`` value recorded for this change.
        new_story_until: ``str`` value recorded for this change.

    Example:
        ``EdgeStoryChanged(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", uid="edge-fang-yuan-hostile-tian-ting", source_uid="entity-fang-yuan", target_uid="entity-tian-ting", relation="HOSTILE_TO", old_story_from=0, new_story_from=50000000)``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        uid: ``str``
        source_uid: ``str``
        target_uid: ``str``
        relation: ``str``
        old_story_from: ``int``
        new_story_from: ``int``
        old_story_until: ``str``
        new_story_until: ``str``"""
    uid: str = ""
    source_uid: str = ""
    target_uid: str = ""
    relation: str = ""
    old_story_from: int = 0
    new_story_from: int = 0
    old_story_until: str = ""
    new_story_until: str = ""
    world_id: str = ""


@dataclass
class EdgeTimeChanged(ChangeRecord):
    """One edge's narrative reveal and story start moved in place.

    Attributes:
        uid: ``str``
        source_uid: ``str``
        target_uid: ``str``
        relation: ``str``
        old_valid_from: ``str``
        new_valid_from: ``str``
        old_story_from: ``int``
        new_story_from: ``int``
        old_revealed_at: ``list``
        new_revealed_at: ``list``

    Example:
        ``EdgeTimeChanged(timestamp="2026-10-08T09:00:00+08:00", novel_id="tcjbf", uid="edge-fang-yuan-hostile-tian-ting", source_uid="entity-fang-yuan", target_uid="entity-tian-ting", relation="HOSTILE_TO", old_valid_from="ch.00001", new_valid_from="ch.00050", old_story_from=0, new_story_from=50000000, old_revealed_at=["ch.00001"], new_revealed_at=["ch.00050"])``
        This change record captures the corresponding novel-scoped graph write.

    Args:
        uid: ``str``
        source_uid: ``str``
        target_uid: ``str``
        relation: ``str``
        old_valid_from: ``str``
        new_valid_from: ``str``
        old_story_from: ``int``
        new_story_from: ``int``
        old_revealed_at: ``list``
        new_revealed_at: ``list``"""
    uid: str = ""
    source_uid: str = ""
    target_uid: str = ""
    relation: str = ""
    old_valid_from: str = ""
    new_valid_from: str = ""
    old_story_from: int = 0
    new_story_from: int = 0
    old_revealed_at: list = field(default_factory=list)
    new_revealed_at: list = field(default_factory=list)
    world_id: str = ""
