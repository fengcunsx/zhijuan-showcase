"""Apply Graph merge identities to references in change records."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace

from graphMemory.models.change_records import (
    ChangeRecord, EdgeCreated, EntitiesMerged, EntityCreated, EntityDeleted, EntityUpdated,
)


NOVEL_MERGE_SCOPE = ""
_VERSION_FIELDS = (
    "version_uid", "end_reveal_source_uid", "linked_previous_version_uid",
    "previous_version_uid", "predecessor_version_uid", "successor_version_uid",
)


def _follow(mapping: Mapping[str, str], uid: str) -> str:
    """Follow consecutive successful merges while rejecting a corrupt cycle."""
    visited = set()
    while uid in mapping and mapping[uid] != uid:
        if uid in visited:
            raise ValueError("cyclic merge reference in chapter changes")
        visited.add(uid)
        uid = mapping[uid]
    return uid


@dataclass
class MergeReferenceMap:
    """The successful identity and record replacements for one world and chapter."""

    entities: dict[str, str] = field(default_factory=dict)
    properties: dict[str, str] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)
    edges: dict[str, str] = field(default_factory=dict)
    entity_names: dict[str, str] = field(default_factory=dict)
    edge_results: dict[str, dict] = field(default_factory=dict)
    retired_edges: set[str] = field(default_factory=set)

    def resolve_entity(self, uid: str) -> str:
        """Return the final surviving reference in this world."""
        return _follow(self.entities, uid)


def merged_reference_maps(
    changes: Sequence[ChangeRecord], primary_world_id: str,
) -> dict[str, MergeReferenceMap]:
    """Index Writer mappings by world and under the novel-wide scope key."""
    worlds: dict[str, MergeReferenceMap] = {}
    for change in changes:
        if not isinstance(change, EntitiesMerged):
            continue
        world_id = NOVEL_MERGE_SCOPE if change.novel_wide else change.world_id or primary_world_id
        world = worlds.setdefault(world_id, MergeReferenceMap())
        world.entities[change.absorbed_uid] = change.survivor_uid
        world.entity_names[change.survivor_uid] = change.survivor_name
        world.properties.update(change.property_uid_remaps)
        world.versions.update(change.version_uid_remaps)
        world.edges.update(change.edge_uid_remaps)
        world.edge_results.update((edge["uid"], edge) for edge in change.new_edges if "uid" in edge)
        world.retired_edges.update(edge["uid"] for edge in change.retired_edges)
    return worlds


def merge_reference_for_world(worlds, world_id: str) -> MergeReferenceMap | None:
    """Resolve local redirects together with the novel's canonical identity map."""
    local = worlds.get(world_id)
    shared = worlds.get(NOVEL_MERGE_SCOPE)
    if local is None or shared is None or local is shared:
        return local or shared
    return MergeReferenceMap(
        entities=local.entities | shared.entities,
        properties=local.properties | shared.properties,
        versions=local.versions | shared.versions,
        edges=local.edges | shared.edges,
        entity_names=local.entity_names | shared.entity_names,
        edge_results=local.edge_results | shared.edge_results,
        retired_edges=local.retired_edges | shared.retired_edges,
    )


def _property_refs(value: Mapping, world: MergeReferenceMap) -> dict:
    result = dict(value)
    if result.get("property_uid"):
        result["property_uid"] = _follow(world.properties, result["property_uid"])
    if result.get("entity_uid"):
        result["entity_uid"] = world.resolve_entity(result["entity_uid"])
    for key in _VERSION_FIELDS:
        if result.get(key):
            result[key] = _follow(world.versions, result[key])
    return result


def _normalize_entity_payload(change, world_id, worlds):
    world = merge_reference_for_world(worlds, world_id)
    names = ("properties",) if isinstance(change, EntityCreated) else (
        "added_properties", "invalidated_properties",
    )
    updates = {}
    for name in names:
        updates[name] = [
            _property_refs(item, references) if references else item
            for item in getattr(change, name)
            for item_world in (item.get("world_id") or world_id,)
            for references in (merge_reference_for_world(worlds, item_world),)
        ]
    uid = world.resolve_entity(change.uid) if world else change.uid
    if uid == change.uid:
        return replace(change, **updates)
    name = world.entity_names.get(uid) or change.name
    if isinstance(change, EntityCreated):
        return EntityUpdated(timestamp=change.timestamp, novel_id=change.novel_id,
                             uid=uid, name=name, world_id=world_id,
                             added_properties=updates["properties"])
    return replace(change, uid=uid, name=name, **updates)


def _normalize_record(change: ChangeRecord, world: MergeReferenceMap, *,
                      authoritative_edges: bool) -> ChangeRecord | None:
    supported = {item.name for item in fields(change)}
    updates = _property_refs(
        {key: getattr(change, key) for key in supported & {
            "entity_uid", "property_uid", *_VERSION_FIELDS,
        }}, world,
    )
    if "source_uid" in supported and "target_uid" in supported:
        edge_uid = _follow(world.edges, change.uid)
        if edge_uid in world.retired_edges:
            return None
        updates.update(source_uid=world.resolve_entity(change.source_uid),
                       target_uid=world.resolve_entity(change.target_uid))
        updates["uid"] = edge_uid
    elif "uid" in supported:
        updates["uid"] = world.resolve_entity(change.uid)
        if "name" in supported and updates["uid"] != change.uid:
            updates["name"] = world.entity_names.get(updates["uid"]) or change.name
    if "event_uid" in supported and change.event_uid:
        updates["event_uid"] = world.resolve_entity(change.event_uid)
    if isinstance(change, EdgeCreated) and authoritative_edges:
        authoritative = world.edge_results.get(updates["uid"], {})
        updates.update({k: v for k, v in authoritative.items() if k in supported
                        and k not in {"novel_id", "timestamp"}})
    return replace(change, **updates) if updates else change


def project_merged_change(
    change: ChangeRecord, worlds: Mapping[str, MergeReferenceMap], primary_world_id: str,
    *, authoritative_edges: bool = False,
) -> ChangeRecord | None:
    """Canonically resolve one change, retaining original audit and temporal evidence."""
    if isinstance(change, (EntitiesMerged, EntityDeleted)):
        return change
    world_id = getattr(change, "world_id", "") or primary_world_id
    references = merge_reference_for_world(worlds, world_id)
    if isinstance(change, (EntityCreated, EntityUpdated)):
        return _normalize_entity_payload(change, world_id, worlds)
    if references is not None:
        return _normalize_record(change, references, authoritative_edges=authoritative_edges)
    return change


def normalize_merge_changes(
    changes: Sequence[ChangeRecord], primary_world_id: str,
) -> list[ChangeRecord]:
    """Project this chapter's live references through its successful merges.

    Merge and deletion audit records retain the original subject UIDs. Records
    from other worlds retain their references. This only transforms the current
    chapter before persistence or display and does not rewrite earlier extracts.
    """
    worlds = merged_reference_maps(changes, primary_world_id)
    if not worlds:
        return list(changes)
    normalized = []
    created_edges = set()
    for change in _partition_remapped_entities(changes, worlds, primary_world_id):
        world_id = getattr(change, "world_id", "") or primary_world_id
        change = project_merged_change(change, worlds, primary_world_id, authoritative_edges=True)
        if change is None:
            continue
        if isinstance(change, EdgeCreated):
            identity = (world_id, change.uid)
            if change.uid and identity in created_edges:
                continue
            created_edges.add(identity)
        normalized.append(change)
    return normalized


def _partition_remapped_entities(changes, worlds, primary_world_id):
    """Split mixed-world property payloads before rewriting their owner UID."""
    for change in changes:
        if isinstance(change, (EntityCreated, EntityUpdated)):
            by_world = changes_by_world((change,), primary_world_id)
            if len(by_world) > 1 and any(
                world in worlds and worlds[world].resolve_entity(change.uid) != change.uid
                for world in by_world
            ):
                for records in by_world.values():
                    yield from records
                continue
        yield change


def changes_by_world(
    changes: Sequence[ChangeRecord], primary_world_id: str,
) -> dict[str, list[ChangeRecord]]:
    """Partition chapter changes and embedded properties by their actual world.

    Args:
        changes: Writer records in chapter order.
        primary_world_id: Chapter scope for records without a world-specific effect.

    Returns:
        Per-world records. A property written in another world has its own
        update projection without inheriting the parent record's other effects.
    """
    by_world: dict[str, list[ChangeRecord]] = defaultdict(list)
    for change in changes:
        world = getattr(change, "world_id", "") or primary_world_id
        if not isinstance(change, (EntityCreated, EntityUpdated)):
            by_world[world].append(change)
            continue
        fields = ("properties",) if isinstance(change, EntityCreated) else (
            "added_properties", "invalidated_properties",
        )
        by_property_world: dict[str, dict[str, list[dict]]] = {world: {}}
        for field in fields:
            for item in getattr(change, field):
                item_world = item.get("world_id") or world
                by_property_world.setdefault(item_world, {}).setdefault(field, []).append(item)
        for item_world, props in by_property_world.items():
            if item_world == world:
                projected = replace(change, **{field: props.get(field, []) for field in fields})
            else:
                projected = EntityUpdated(
                    timestamp=change.timestamp, novel_id=change.novel_id,
                    uid=change.uid, name=change.name, world_id=item_world,
                    added_properties=props.get("properties", props.get("added_properties", [])),
                    invalidated_properties=props.get("invalidated_properties", []),
                )
            by_world[item_world].append(projected)
    return dict(by_world)
