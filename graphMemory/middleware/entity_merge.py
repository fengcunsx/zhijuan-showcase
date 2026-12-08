"""Atomic novel-wide identity merge with world-local record migration.

The MemoryAgent chooses identity and semantic merge groups.  This module only
applies that explicit decision inside the transaction supplied by the chapter
or direct write-plan owner.  It never opens, commits, or rolls back a nested
transaction.
"""

from __future__ import annotations

import datetime
import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from graphMemory.middleware.label_sync import _lock_label_owner, _safe_label
from graphMemory.middleware.merge_scope import find_entity_merge_worlds
from graphMemory.middleware.rank_allocator import lock_world
from graphMemory.models.dataclasses import (
    EntitiesMerged,
    EntityMergeWriteOp,
    WriteResult,
)
from graphMemory.scope import local_world_id, storage_world_id
from graphMemory.utils.helpers import generate_uid, normalize_chapter


_STRUCTURAL_RELATIONS = frozenset({"HAS_ALIAS", "HAS_HISTORY", "HAS_LABEL"})
_RELATION_TOKEN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass
class _MergeEffects:
    properties_migrated: int = 0
    edges_migrated: int = 0
    property_remaps: dict[str, str] = field(default_factory=dict)
    version_remaps: dict[str, str] = field(default_factory=dict)
    edge_remaps: dict[str, str] = field(default_factory=dict)
    new_edges: list[dict] = field(default_factory=list)
    retired_edges: list[dict] = field(default_factory=list)


def execute_entity_merge(tx, op: EntityMergeWriteOp, result: WriteResult) -> None:
    """Consolidate one novel identity in the caller's transaction.

    All affected worlds and fine groups are validated before state migration.
    The caller owns commit and rollback, including Neo4j mutation failures.

    Raises:
        ValueError: A UID, affected world, or explicit group is invalid.
    """
    _validate_operation(op)
    chapter = normalize_chapter(op.chapter)
    if not chapter:
        raise ValueError("entity merge requires a reveal chapter")
    survivor, absorbed, world_ops = _prepare_novel_merge(tx, op, chapter)
    effects = _apply_world_migrations(tx, world_ops, chapter)
    aliases = _move_merge_aliases(tx, op, survivor, absorbed)
    _persist_redirect(tx, op, chapter, property_uid_remaps=effects.property_remaps,
                      version_uid_remaps=effects.version_remaps, edge_uid_remaps=effects.edge_remaps)
    _delete_absorbed_identity(tx, op)
    _record_novel_merge(result, op, survivor, absorbed, world_ops, effects, aliases)


def _prepare_novel_merge(tx, op, chapter):
    """Lock and validate every affected world before the first migration."""
    focal = op.local_world_id or local_world_id(op.novel_id, op.world_id)
    affected = find_entity_merge_worlds(
        tx, novel_id=op.novel_id, absorbed_uid=op.absorbed_uid, fallback_world_id=focal,
    )
    outside = sorted(set(affected) - set(op.authorized_world_ids))
    if outside:
        raise ValueError(f"entity merge requires write authority for world(s) {outside}")
    for world in affected:
        lock_world(tx, storage_world_id(op.novel_id, world))
    for uid in sorted((op.survivor_uid, op.absorbed_uid)):
        _lock_label_owner(tx, uid)
    survivor = _load_entity(tx, op.survivor_uid, op.novel_id)
    absorbed = _load_entity(tx, op.absorbed_uid, op.novel_id)
    if survivor is None or absorbed is None:
        raise ValueError("entity merge requires two live entities in this novel")
    latest_worlds = find_entity_merge_worlds(
        tx, novel_id=op.novel_id, absorbed_uid=op.absorbed_uid, fallback_world_id=focal,
    )
    if latest_worlds != affected:
        raise ValueError("merge world inventory changed; inspect the entities again")
    plans = [
        replace(op, world_id=storage_world_id(op.novel_id, world), local_world_id=world,
                chapter=chapter, property_merges=[], edge_merges=[])
        for world in affected
    ]
    _assign_merge_groups(tx, op, plans)
    for plan in plans:
        _validate_event_identity(survivor, absorbed, plan)
        _preflight_merge(tx, plan)
    return survivor, absorbed, plans


def _assign_merge_groups(tx, op, plans):
    """Route each explicit record group to the single world containing it."""
    for groups, attribute, uid_key in (
        (op.property_merges, "property_merges", "property_uids"),
        (op.edge_merges, "edge_merges", "edge_uids"),
    ):
        if not groups:
            continue
        inventory = [
            (plan, _incident_edges(tx, plan) if attribute == "edge_merges" else {
                **_property_slots(tx, plan.survivor_uid, plan),
                **_property_slots(tx, plan.absorbed_uid, plan),
            })
            for plan in plans
        ]
        for group in groups:
            members = set(group[uid_key])
            matching = [plan for plan, records in inventory if members <= records.keys()]
            if len(matching) != 1:
                raise ValueError(f"merge group {sorted(members)!r} must belong to one affected world")
            getattr(matching[0], attribute).append(group)


def _apply_world_migrations(tx, plans, chapter):
    """Reuse the existing fine-group and default reattachment primitives."""
    effects = _MergeEffects()
    for plan in plans:
        properties = _merge_properties(tx, plan)
        facts = _merge_fact_edges(tx, plan, chapter)
        retired = _retire_internal_edges(tx, plan)
        labels = _migrate_label_edges(tx, plan)
        retired_ids = {item["uid"] for item in retired}
        effects.properties_migrated += properties["migrated"]
        effects.edges_migrated += facts["migrated"] + labels["migrated"] - len(retired)
        effects.property_remaps.update(properties["property_uid_remaps"])
        effects.version_remaps.update(properties["version_uid_remaps"])
        effects.edge_remaps.update(facts["edge_uid_remaps"])
        effects.edge_remaps.update(labels["edge_uid_remaps"])
        effects.new_edges.extend(
            edge for edge in facts["new_edges"] + labels["new_edges"] if edge["uid"] not in retired_ids
        )
        effects.retired_edges.extend(retired)
    return effects


def _retire_internal_edges(tx, op):
    """Keep the evidence of A/B relations without creating ordinary self-loops."""
    retired = []
    for edge in _incident_edges(tx, op).values():
        if op.absorbed_uid not in {edge["source_uid"], edge["target_uid"]}:
            continue
        source, target = _mapped_endpoints(edge, op)
        if source != target:
            continue
        props = edge["props"]
        evidence = _edge_payload(edge, op, local_uid=edge["uid"])
        evidence["properties"] = json.loads(json.dumps(props, default=str))
        retired.append(evidence)
        _delete_old_edge(tx, edge, op)
        for row in tx.run(
            """
            MATCH (n:Entity {novel_id: $novel_id})-[support:HAS_LABEL]->(label:Label)
            WHERE support.world_id = $world_id AND support.source_fact_uid = $fact_uid
            DELETE support
            RETURN n.uid AS owner_uid, label.name AS name
            """,
            novel_id=op.novel_id, world_id=op.world_id, fact_uid=edge["uid"],
        ).data():
            _refresh_native_label(tx, op, row["owner_uid"], row["name"])
    return retired


def _move_merge_aliases(tx, op, survivor, absorbed):
    """Move existing alias nodes and keep the duplicate's name searchable."""
    params = {
        "novel_id": op.novel_id, "survivor": op.survivor_uid, "absorbed": op.absorbed_uid,
    }
    names = [row["name"] for row in tx.run(
        """
        MATCH (b:Entity {novel_id: $novel_id, uid: $absorbed})-[old:HAS_ALIAS]->
              (alias:Alias {novel_id: $novel_id})
        MATCH (a:Entity {novel_id: $novel_id, uid: $survivor})
        MERGE (a)-[:HAS_ALIAS]->(alias)
        DELETE old
        RETURN alias.name AS name
        """,
        **params,
    )]
    former_name = absorbed["name"]
    if former_name and former_name != survivor["name"]:
        tx.run(
            """
            MATCH (a:Entity {novel_id: $novel_id, uid: $survivor})
            WHERE NOT EXISTS { MATCH (a)-[:HAS_ALIAS]->(:Alias {name: $name, novel_id: $novel_id}) }
            CREATE (a)-[:HAS_ALIAS]->(:Alias {
                uid: $uid, name: $name, novel_id: $novel_id, valid_from: $chapter,
                valid_until: '', story_from: 0, story_until: ''
            })
            """,
            **params, name=former_name, uid=generate_uid(),
            chapter=absorbed["valid_from"] or "",
        ).consume()
        names.append(former_name)
    return list(dict.fromkeys(names))


def _delete_absorbed_identity(tx, op):
    """Delete only a detached Entity. Unexpected links abort the write plan."""
    tx.run(
        "MATCH (b:Entity {novel_id: $novel_id, uid: $uid}) DELETE b",
        novel_id=op.novel_id, uid=op.absorbed_uid,
    ).consume()


def _record_novel_merge(result, op, survivor, absorbed, plans, effects, aliases):
    """Publish one novel merge receipt with per-record world evidence."""
    change = EntitiesMerged(
        timestamp=datetime.datetime.now().isoformat(),
        novel_id=op.novel_id,
        world_id=op.local_world_id or local_world_id(op.novel_id, op.world_id),
        survivor_uid=op.survivor_uid, survivor_name=survivor["name"],
        absorbed_uid=op.absorbed_uid, absorbed_name=absorbed["name"],
        merge_reason=op.reason or "explicit_agent_merge", confidence="explicit",
        properties_migrated=effects.properties_migrated, edges_migrated=effects.edges_migrated,
        aliases_migrated=aliases, property_uid_remaps=effects.property_remaps,
        version_uid_remaps=effects.version_remaps, edge_uid_remaps=effects.edge_remaps,
        new_edges=effects.new_edges, retired_edges=effects.retired_edges,
        novel_wide=True, affected_world_ids=[plan.local_world_id for plan in plans],
    )
    result.changes.append(change)
    if op.survivor_uid not in result.entities_updated:
        result.entities_updated.append(op.survivor_uid)
    result.merge_results.append(asdict(change))


def _validate_operation(op: EntityMergeWriteOp) -> None:
    """Validate operation identity, storage scope, and explicit groups."""
    if not isinstance(op.novel_id, str) or not op.novel_id.strip():
        raise ValueError("entity merge requires novel_id")
    if not op.survivor_uid or not op.absorbed_uid:
        raise ValueError("entity merge requires survivor_uid and absorbed_uid")
    if op.survivor_uid == op.absorbed_uid:
        raise ValueError("survivor_uid and absorbed_uid must differ")
    if not op.world_id.startswith(f"{op.novel_id}::"):
        raise ValueError(
            "entity merge world_id must be tenant-qualified storage world"
        )
    for group in op.property_merges:
        _normalise_property_group(group)
    for group in op.edge_merges:
        _normalise_edge_group(group)


def _normalise_property_group(group: Mapping[str, Any]) -> dict:
    """Validate and copy one model-facing property merge group."""
    if not isinstance(group, Mapping):
        raise ValueError("property merge groups must be mappings")
    uids = _unique_uids(group.get("property_uids"))
    keep = str(group.get("keep_property_uid") or "")
    mode = str(group.get("mode") or "combine_history")
    if not uids:
        raise ValueError("property merge group requires property_uids")
    if not keep or keep not in uids:
        raise ValueError("keep_property_uid must be one of property_uids")
    if mode not in {"combine_history", "preserve_both"}:
        raise ValueError(
            "property merge mode must be combine_history or preserve_both"
        )
    return {
        "property_uids": uids,
        "keep_property_uid": keep,
        "mode": mode,
        **{
            key: group[key]
            for key in ("values", "override_values", "canonical_key")
            if key in group
        },
    }


def _normalise_edge_group(group: Mapping[str, Any]) -> dict:
    """Validate and copy one model-facing relationship merge group."""
    if not isinstance(group, Mapping):
        raise ValueError("edge merge groups must be mappings")
    uids = _unique_uids(group.get("edge_uids"))
    keep = str(group.get("keep_edge_uid") or "")
    mode = str(group.get("time_mode") or "union_if_continuous")
    if not uids:
        raise ValueError("edge merge group requires edge_uids")
    if not keep or keep not in uids:
        raise ValueError("keep_edge_uid must be one of edge_uids")
    if mode not in {"union_if_continuous", "preserve_both"}:
        raise ValueError("edge time_mode must be union_if_continuous or preserve_both")
    return {
        "edge_uids": uids,
        "keep_edge_uid": keep,
        "time_mode": mode,
        **{key: group[key] for key in ("role", "description") if key in group},
    }


def _unique_uids(raw: Any) -> list[str]:
    """Return non-empty UID strings in first-seen order."""
    if not isinstance(raw, (list, tuple, set)):
        return []
    values: list[str] = []
    seen: set[str] = set()
    for item in raw:
        uid = str(item or "").strip()
        if uid and uid not in seen:
            seen.add(uid)
            values.append(uid)
    return values


def _record_value(record: Any, key: str, default: Any = None) -> Any:
    """Read a key from a Neo4j record, mapping, or small test fake."""
    if record is None:
        return default
    try:
        value = record.get(key, default)
    except (AttributeError, TypeError):
        try:
            value = record[key]
        except (KeyError, IndexError, TypeError):
            return default
    return default if value is None else value


def _load_entity(tx, uid: str, novel_id: str) -> dict | None:
    """Load the identity fields needed by the merge change record."""
    row = tx.run(
        """
        MATCH (n:Entity {uid: $uid, novel_id: $novel_id})
        RETURN n.uid AS uid, n.name AS name, n.type AS type, n.world_id AS world_id,
               n.story_from AS story_from, n.story_until AS story_until, n.valid_from AS valid_from
        """,
        uid=uid,
        novel_id=novel_id,
    ).single()
    if row is None:
        return None
    return {
        "uid": _record_value(row, "uid", uid),
        "name": _record_value(row, "name", ""),
        "type": _record_value(row, "type", ""),
        "world_id": _record_value(row, "world_id", ""),
        "story_from": _record_value(row, "story_from"),
        "story_until": _record_value(row, "story_until", ""),
        "valid_from": _record_value(row, "valid_from", ""),
    }


def _validate_event_identity(survivor: dict, absorbed: dict, op: EntityMergeWriteOp) -> None:
    """Keep inherited participant ranks consistent with the surviving event anchor."""
    if "事件" not in {survivor["type"], absorbed["type"]}:
        return
    if any(entity["type"] != "事件" or entity["world_id"] != op.world_id or entity["story_from"] is None
           for entity in (survivor, absorbed)):
        raise ValueError("event identity merge requires two event anchors in the target world")
    if any(survivor[key] != absorbed[key] for key in ("story_from", "story_until")):
        raise ValueError("event anchors have different story bounds; defer the identity decision")


def _preflight_merge(tx, op: EntityMergeWriteOp) -> None:
    """Validate every referenced record before the first logical mutation.

    Tool runtimes may catch a domain ValueError and continue the chapter loop.
    A complete preflight therefore matters even though the outer Neo4j
    transaction can roll back: it prevents a failed edge check from following
    an already-applied property move in a reused transaction.
    """
    survivor_redirect = tx.run(
        """
        MATCH (m:EntityMergeRedirect {
            novel_id: $novel_id, world_id: $world_id,
            absorbed_uid: $uid
        })
        RETURN m.survivor_uid AS survivor_uid
        ORDER BY m.reveal_at DESC
        LIMIT 1
        """,
        novel_id=op.novel_id,
        world_id=op.world_id,
        uid=op.survivor_uid,
    ).single()
    if survivor_redirect is not None:
        raise ValueError(
            f"survivor {op.survivor_uid!r} already has a merge redirect"
        )
    absorbed_redirect = tx.run(
        """
        MATCH (m:EntityMergeRedirect {
            novel_id: $novel_id, world_id: $world_id,
            absorbed_uid: $uid
        })
        RETURN m.survivor_uid AS survivor_uid
        ORDER BY m.reveal_at DESC
        LIMIT 1
        """,
        novel_id=op.novel_id,
        world_id=op.world_id,
        uid=op.absorbed_uid,
    ).single()
    if absorbed_redirect is not None:
        old_survivor = _record_value(absorbed_redirect, "survivor_uid", "")
        if old_survivor != op.survivor_uid:
            raise ValueError(
                f"absorbed {op.absorbed_uid!r} already redirects to "
                f"{old_survivor!r} in this world"
            )
        raise ValueError(
            f"absorbed {op.absorbed_uid!r} was already merged in this world"
        )
    chapter = normalize_chapter(op.chapter)
    if not chapter:
        raise ValueError("entity merge requires a normalized reveal chapter")

    slots = {
        **_property_slots(tx, op.survivor_uid, op),
        **_property_slots(tx, op.absorbed_uid, op),
    }
    edges = _incident_edges(tx, op)
    property_groups = [_normalise_property_group(group) for group in op.property_merges]
    edge_groups = [_normalise_edge_group(group) for group in op.edge_merges]
    _validate_group_membership(property_groups, "property_uids", slots)
    _validate_group_membership(edge_groups, "edge_uids", edges)
    _validate_explicit_edge_union(op, chapter, edges)
    for group in property_groups:
        if group["mode"] == "combine_history":
            _validate_property_combination(group, slots, op, chapter)
    for group in edge_groups:
        if group["time_mode"] == "union_if_continuous":
            selected = [edges[uid] for uid in group["edge_uids"]]
            if any(_mapped_endpoints(edge, op)[0] == _mapped_endpoints(edge, op)[1] for edge in selected):
                raise ValueError("an internal identity edge cannot be combined into a fact")
            _edge_union_bounds(selected, group, op)
            supports = _edge_supports(tx, op, group["edge_uids"])
            if len({row["label"] for row in supports}) > 1 or any(
                not _edge_reveal(row["props"]) or _is_prior_evidence(_edge_reveal(row["props"]), chapter)
                for row in supports
            ):
                raise ValueError("edge union would change label evidence; use preserve_both")


def _validate_group_membership(groups, field, available) -> None:
    """Require each selected record to exist in this world and appear once."""
    seen = set()
    for group in groups:
        uids = set(group[field])
        if uids - available.keys():
            raise ValueError(f"{field} missing in target world: {sorted(uids - available.keys())}")
        if uids & seen:
            raise ValueError(f"{field} repeated across groups: {sorted(uids & seen)}")
        seen.update(uids)


def _validate_property_combination(group, slots, op, chapter) -> None:
    """Keep prior slot identity and prevent one slot from masking conflicting values."""
    selected = [slots[uid] for uid in group["property_uids"]]
    keep = slots[group["keep_property_uid"]]
    for slot in selected:
        _validate_property_history(slot)
        if slot is keep:
            continue
        if slot.get("_owner_uid") == op.survivor_uid and any(
            not array[0] or _is_prior_evidence(str(array[0]), chapter)
            for _, array in _property_arrays(slot)
        ):
            raise ValueError("combine_history must keep the prior-visible property UID or use preserve_both")
        if slot.get("canonical_key") != keep.get("canonical_key") and any(
            not array[0] or _is_prior_evidence(str(array[0]), chapter)
            for _, array in _property_arrays(keep)
        ):
            raise ValueError("combining a new property name into a prior-visible slot would rewrite its aliases; use preserve_both")
    versions = [(slot["property_uid"], array) for slot in selected for _, array in _property_arrays(slot)]
    for index, (uid, left) in enumerate(versions):
        for other, right in versions[index + 1:]:
            if uid != other and left[4:] != right[4:] and _property_ranges_overlap(left, right):
                raise ValueError("selected property histories overlap with different values; use preserve_both")


def _property_ranges_overlap(left: list, right: list) -> bool:
    """Check intersection on the story axis without altering either version."""
    start_left, start_right = int(left[1]), int(right[1])
    end_left = int(left[2]) if left[2] not in (None, "") else None
    end_right = int(right[2]) if right[2] not in (None, "") else None
    return (end_left is None or start_right < end_left) and (end_right is None or start_left < end_right)


def _validate_explicit_edge_union(op, chapter, edges):
    """Guard early survivor facts when the model asks to collapse records."""
    # A group with a prior-visible survivor edge is a destructive operation:
    # `_merge_edge_group` removes the selected source rows and emits one union.
    # It cannot be made safe merely by retaining the final UID because the
    # endpoint/interval/metadata as-of the earlier reveal would change.
    for group in op.edge_merges:
        normalised = _normalise_edge_group(group)
        if normalised["time_mode"] == "preserve_both":
            continue
        selected = [edges[uid] for uid in normalised["edge_uids"] if uid in edges]
        for edge in selected:
            if (
                edge.get("source_uid") != op.survivor_uid
                and edge.get("target_uid") != op.survivor_uid
            ):
                continue
            reveal = _edge_reveal(edge.get("props") or {})
            if not reveal or _is_prior_evidence(reveal, chapter):
                raise ValueError(
                    "edge merge group "
                    f"{normalised['edge_uids']!r} includes prior-visible "
                    f"survivor edge {edge.get('uid')!r} revealed at {reveal!r}; "
                    "use time_mode=preserve_both to retain both histories"
                )


def _property_arrays(slot: dict):
    """Yield populated ``(vN, array)`` entries from a PropHistory node."""
    try:
        version_count = int(slot.get("ver") or 0)
    except (TypeError, ValueError):
        version_count = 0
    for index in range(1, version_count + 1):
        array = slot.get(f"v{index}")
        if array:
            yield index, list(array)


def _edge_reveal(props: dict) -> str:
    """Return the earliest narrative reveal bound for a graph record."""
    reveals = props.get("revealed_at")
    if isinstance(reveals, (list, tuple)):
        values = [normalize_chapter(str(value)) for value in reveals if value]
    elif reveals:
        values = [normalize_chapter(str(reveals))]
    else:
        values = []
    if not values and props.get("valid_from"):
        values = [normalize_chapter(str(props["valid_from"]))]
    return min((value for value in values if value), default="")


def _is_prior_evidence(reveal: str, chapter: str) -> bool:
    """Return whether a record is known to predate the merge chapter."""
    return bool(reveal) and normalize_chapter(reveal) < normalize_chapter(chapter)


def _validate_property_history(slot: dict) -> None:
    """Reject malformed ranks before a selected history is rewritten."""
    try:
        version_count = int(slot.get("ver") or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError("property history has an invalid version count") from exc
    if version_count < 0:
        raise ValueError("property history has a negative version count")
    for index in range(1, version_count + 1):
        arr = slot.get(f"v{index}")
        if not arr:
            continue
        if len(arr) < 4 or _as_rank(arr[1], default=None) is None:
            raise ValueError("property merge requires each version to have a story start rank")
        if arr[2] not in (None, ""):
            _as_rank(arr[2], default=None)


def _edge_union_bounds(edges: list[dict], group: dict, op: EntityMergeWriteOp) -> tuple[int, int | str]:
    """Validate one same-relation continuous episode and return its story bounds."""
    endpoints = {_mapped_endpoints(edge, op) for edge in edges}
    if (len(edges) < 2 or len({edge["relation"] for edge in edges}) != 1
            or len(endpoints) != 1 or any(source == target for source, target in endpoints)):
        raise ValueError("edge union requires two edges of one relation and matching endpoints; use preserve_both")
    props = [edge["props"] for edge in edges]
    cognition = ("status", "speaker", "addressee", "end_status", "end_speaker", "end_addressee")
    if len({tuple(item.get(key) or "" for key in cognition) for item in props}) != 1:
        raise ValueError("edge union would combine different statements; use preserve_both")
    if any(any(item.get(key) for key in cognition) for item in props):
        for field in ("role", "description"):
            values = {item.get(field) or "" for item in props}
            if len(values) != 1 or (field in group and group[field] not in values):
                raise ValueError("edit statement text separately before union; use preserve_both")
    chapter_fields = ("valid_from", "valid_until", "event_uid", "inherits_event_start", "source_text")
    if (len({tuple(item.get(key) or "" for key in chapter_fields) for item in props}) != 1
            or len({_edge_reveal(item) for item in props}) != 1
            or any(item.get("fact_metadata_history") for item in props)):
        raise ValueError("edge union would change narrative evidence or metadata history; use preserve_both")
    for field in ("role", "description"):
        if field not in group and len({item.get(field) or "" for item in props}) > 1:
            raise ValueError(f"edge union needs an explicit {field} or time_mode=preserve_both")
    intervals = []
    for item in props:
        start = _as_rank(item.get("story_from"), default=None)
        end = _as_rank(item.get("story_until"), default=None)
        if start is None or (end is None and item.get("is_valid") is False) or (end is not None and end <= start):
            raise ValueError("edge union requires known story bounds; use preserve_both")
        intervals.append((start, end))
    intervals.sort(key=lambda interval: interval[0])
    first, end = intervals[0]
    for start, next_end in intervals[1:]:
        if end is None:
            break
        if start > end:
            raise ValueError("edge story intervals have a gap; use preserve_both")
        end = None if next_end is None else max(end, next_end)
    return first, "" if end is None else end


def _property_slots(tx, uid: str, op: EntityMergeWriteOp) -> dict[str, dict]:
    """Read target-world PropHistory slots before mutating their links."""
    slots: dict[str, dict] = {}
    for row in tx.run(
        """
        MATCH (:Entity {uid: $uid, novel_id: $novel_id})-[:HAS_HISTORY]->(h:PropHistory)
        WHERE h.novel_id = $novel_id AND h.world_id = $world_id
        RETURN h
        """,
        uid=uid,
        novel_id=op.novel_id,
        world_id=op.world_id,
    ):
        node = _record_value(row, "h")
        if node is None:
            continue
        slot = dict(node)
        property_uid = str(slot.get("property_uid") or "")
        if property_uid:
            slot["_owner_uid"] = uid
            slots[property_uid] = slot
    return slots


def _merge_properties(tx, op: EntityMergeWriteOp) -> dict:
    """Move unlisted slots and combine only explicitly selected histories."""
    survivor_slots = _property_slots(tx, op.survivor_uid, op)
    absorbed_slots = _property_slots(tx, op.absorbed_uid, op)
    slots = {**survivor_slots, **absorbed_slots}
    groups = [_normalise_property_group(group) for group in op.property_merges]
    by_uid = {
        property_uid: group
        for group in groups
        for property_uid in group["property_uids"]
    }
    missing = [uid for uid in by_uid if uid not in slots]
    if missing:
        raise ValueError(
            f"property merge group references missing target-world UID(s): {missing}"
        )

    property_uid_remaps: dict[str, str] = {}
    version_uid_remaps: dict[str, str] = {}
    migrated = 0
    processed: set[str] = set()
    for group in groups:
        uids = group["property_uids"]
        keep_uid = group["keep_property_uid"]
        processed.update(uids)
        if group["mode"] == "preserve_both":
            for property_uid in uids:
                property_uid_remaps.setdefault(property_uid, property_uid)
                if slots[property_uid]["_owner_uid"] == op.absorbed_uid:
                    _reparent_property(
                        tx, op.absorbed_uid, op.survivor_uid, property_uid, op
                    )
                    migrated += 1
            continue

        migrated += _combine_property_slots(
            tx,
            op,
            [slots[property_uid] for property_uid in uids],
            keep_uid=keep_uid,
            version_uid_remaps=version_uid_remaps,
        )
        for property_uid in uids:
            property_uid_remaps[property_uid] = keep_uid

    # No semantic inference here: same-key slots not selected by the Agent
    # remain separate and both histories remain readable.
    for property_uid, slot in absorbed_slots.items():
        if property_uid in processed:
            continue
        _reparent_property(
            tx, op.absorbed_uid, op.survivor_uid, property_uid, op
        )
        migrated += 1
    return {
        "migrated": migrated,
        "property_uid_remaps": property_uid_remaps,
        "version_uid_remaps": version_uid_remaps,
    }


def _reparent_property(
    tx,
    from_uid: str,
    to_uid: str,
    property_uid: str,
    op: EntityMergeWriteOp,
) -> None:
    """Move one PropHistory link without rewriting temporal arrays."""
    existing = tx.run(
        """
        MATCH (:Entity {uid: $to_uid, novel_id: $novel_id})
              -[:HAS_HISTORY]->(h:PropHistory {property_uid: $property_uid})
        WHERE h.novel_id = $novel_id AND h.world_id = $world_id
        RETURN h.property_uid AS property_uid
        """,
        to_uid=to_uid,
        novel_id=op.novel_id,
        property_uid=property_uid,
        world_id=op.world_id,
    ).single()
    if existing is None:
        tx.run(
            """
            MATCH (to:Entity {uid: $to_uid, novel_id: $novel_id})
            MATCH (from:Entity {uid: $from_uid, novel_id: $novel_id})
                  -[old:HAS_HISTORY]->(h:PropHistory {property_uid: $property_uid})
            WHERE h.novel_id = $novel_id AND h.world_id = $world_id
            CREATE (to)-[:HAS_HISTORY]->(h)
            SET h.entity_uid = $to_uid, h.updated_at = datetime()
            DELETE old
            """,
            to_uid=to_uid,
            from_uid=from_uid,
            property_uid=property_uid,
            novel_id=op.novel_id,
            world_id=op.world_id,
        ).consume()
    else:
        tx.run(
            """
            MATCH (from:Entity {uid: $from_uid, novel_id: $novel_id})
                  -[old:HAS_HISTORY]->(h:PropHistory {property_uid: $property_uid})
            WHERE h.novel_id = $novel_id AND h.world_id = $world_id
            SET h.merge_survivor_uid = $to_uid,
                h.merge_world_id = $world_id,
                h.updated_at = datetime()
            DELETE old
            """,
            from_uid=from_uid,
            to_uid=to_uid,
            property_uid=property_uid,
            novel_id=op.novel_id,
            world_id=op.world_id,
        ).consume()


def _combine_property_slots(
    tx,
    op: EntityMergeWriteOp,
    slots: list[dict],
    *,
    keep_uid: str,
    version_uid_remaps: dict[str, str],
) -> int:
    """Combine selected property arrays without collision-based deletion."""
    keep_slot = next(slot for slot in slots if slot["property_uid"] == keep_uid)
    entries: list[dict] = []
    aliases: list[str] = []
    deprecated: list[str] = []
    seen_aliases: set[str] = set()
    for slot in slots:
        canonical = str(slot.get("canonical_key") or "")
        names = [canonical] + list(slot.get("active_aliases") or [])
        for name in names:
            if name and name != keep_slot.get("canonical_key") and name not in seen_aliases:
                aliases.append(name)
                seen_aliases.add(name)
        for name in list(slot.get("deprecated_aliases") or []):
            if name and name not in deprecated:
                deprecated.append(name)
        try:
            ver = int(slot.get("ver") or 0)
        except (TypeError, ValueError):
            ver = 0
        for index in range(1, ver + 1):
            arr = slot.get(f"v{index}")
            if not arr:
                continue
            entries.append(
                {
                    "property_uid": slot["property_uid"],
                    "index": index,
                    "arr": list(arr),
                    "version_uid": str(slot.get(f"v{index}_uid") or ""),
                    "end_reveal": slot.get(f"v{index}_end_reveal") or "",
                    "end_mode": slot.get(f"v{index}_end_reveal_mode") or "",
                    "end_source": slot.get(f"v{index}_end_reveal_source_uid") or "",
                    "explicit_reveal": slot.get(f"v{index}_explicit_end_reveal") or "",
                    "explicit_rank": slot.get(f"v{index}_explicit_end_rank") or "",
                }
            )
    entries.sort(key=_property_entry_sort_key)
    used_version_uids: set[str] = set()
    for entry in entries:
        old_uid = entry["version_uid"]
        new_uid = old_uid or generate_uid()
        if new_uid in used_version_uids:
            new_uid = generate_uid()
        used_version_uids.add(new_uid)
        entry["new_version_uid"] = new_uid
        if old_uid and old_uid != new_uid:
            version_uid_remaps[old_uid] = new_uid

    set_parts = [
        "h.ver = $ver",
        "h.active_aliases = $active_aliases",
        "h.deprecated_aliases = $deprecated_aliases",
        "h.updated_at = datetime()",
    ]
    params: dict[str, Any] = {
        "property_uid": keep_uid,
        "novel_id": op.novel_id,
        "world_id": op.world_id,
        "ver": len(entries),
        "active_aliases": aliases,
        "deprecated_aliases": deprecated,
    }
    for position, entry in enumerate(entries, start=1):
        suffix = f"v{position}"
        params[f"arr_{position}"] = entry["arr"]
        params[f"uid_{position}"] = entry["new_version_uid"]
        params[f"end_reveal_{position}"] = entry["end_reveal"]
        params[f"end_mode_{position}"] = entry["end_mode"]
        params[f"end_source_{position}"] = entry["end_source"]
        params[f"explicit_reveal_{position}"] = entry["explicit_reveal"]
        params[f"explicit_rank_{position}"] = entry["explicit_rank"]
        set_parts.extend(
            [
                f"h.{suffix} = $arr_{position}",
                f"h.{suffix}_uid = $uid_{position}",
                f"h.{suffix}_end_reveal = $end_reveal_{position}",
                f"h.{suffix}_end_reveal_mode = $end_mode_{position}",
                f"h.{suffix}_end_reveal_source_uid = $end_source_{position}",
                f"h.{suffix}_explicit_end_reveal = $explicit_reveal_{position}",
                f"h.{suffix}_explicit_end_rank = $explicit_rank_{position}",
            ]
        )
    try:
        old_ver = int(keep_slot.get("ver") or 0)
    except (TypeError, ValueError):
        old_ver = 0
    for position in range(len(entries) + 1, old_ver + 1):
        suffix = f"v{position}"
        set_parts.extend(
            [
                f"h.{suffix} = null",
                f"h.{suffix}_uid = null",
                f"h.{suffix}_end_reveal = null",
                f"h.{suffix}_end_reveal_mode = null",
                f"h.{suffix}_end_reveal_source_uid = null",
                f"h.{suffix}_explicit_end_reveal = null",
                f"h.{suffix}_explicit_end_rank = null",
            ]
        )
    tx.run(
        f"""
        MATCH (h:PropHistory {{property_uid: $property_uid,
                               novel_id: $novel_id, world_id: $world_id}})
        SET {", ".join(set_parts)}
        """,
        **params,
    ).consume()

    if keep_slot.get("_owner_uid") == op.absorbed_uid:
        _reparent_property(
            tx, op.absorbed_uid, op.survivor_uid, keep_uid, op
        )
    for slot in slots:
        property_uid = slot["property_uid"]
        if property_uid == keep_uid:
            continue
        _detach_merged_property(
            tx,
            slot.get("_owner_uid") or op.absorbed_uid,
            op.survivor_uid,
            property_uid,
            op,
        )
    return sum(
        1 for slot in slots if slot.get("_owner_uid") == op.absorbed_uid
    )


def _detach_merged_property(
    tx,
    from_uid: str,
    survivor_uid: str,
    property_uid: str,
    op: EntityMergeWriteOp,
) -> None:
    """Detach a merged source slot while retaining its historical node."""
    tx.run(
        """
        MATCH (from:Entity {uid: $from_uid, novel_id: $novel_id})
              -[old:HAS_HISTORY]->(h:PropHistory {property_uid: $property_uid})
        WHERE h.novel_id = $novel_id AND h.world_id = $world_id
        SET h.merge_survivor_uid = $survivor_uid,
            h.merge_world_id = $world_id,
            h.updated_at = datetime()
        DELETE old
        """,
        from_uid=from_uid,
        novel_id=op.novel_id,
        property_uid=property_uid,
        survivor_uid=survivor_uid,
        world_id=op.world_id,
    ).consume()


def _property_entry_sort_key(entry: dict) -> tuple[int, str, int]:
    """Sort history by story start, then stable slot UID and array index."""
    arr = entry.get("arr") or ()
    try:
        story_from = int(arr[1]) if len(arr) > 1 else 0
    except (TypeError, ValueError):
        story_from = 0
    return (
        story_from,
        str(entry.get("property_uid") or ""),
        int(entry.get("index") or 0),
    )


def _incident_edges(tx, op: EntityMergeWriteOp) -> dict[str, dict]:
    """Read all target-world entity relationships, preserving direction."""
    rows: dict[str, dict] = {}
    for uid in (op.survivor_uid, op.absorbed_uid):
        for row in tx.run(
            """
            MATCH (a:Entity)-[r]->(b:Entity)
            WHERE r.novel_id = $novel_id AND r.world_id = $world_id
              AND a.novel_id = $novel_id AND b.novel_id = $novel_id
              AND (a.uid = $uid OR b.uid = $uid)
              AND NOT (type(r) IN $structural)
            RETURN a.uid AS source_uid, b.uid AS target_uid,
                   type(r) AS relation, properties(r) AS props,
                   b.type AS target_type, b.name AS target_name,
                   a.type AS source_type, a.name AS source_name
            """,
            novel_id=op.novel_id,
            world_id=op.world_id,
            uid=uid,
            structural=list(_STRUCTURAL_RELATIONS),
        ):
            props = dict(_record_value(row, "props", {}) or {})
            edge_uid = str(props.get("uid") or "")
            if not edge_uid:
                continue
            rows[edge_uid] = {
                "uid": edge_uid,
                "source_uid": _record_value(row, "source_uid", ""),
                "target_uid": _record_value(row, "target_uid", ""),
                "relation": _record_value(row, "relation", ""),
                "props": props,
                "target_type": _record_value(row, "target_type", ""),
                "target_name": _record_value(row, "target_name", ""),
                "source_type": _record_value(row, "source_type", ""),
                "source_name": _record_value(row, "source_name", ""),
            }
    return rows


def _merge_fact_edges(tx, op: EntityMergeWriteOp, chapter: str) -> dict:
    """Reattach unlisted facts and apply selected rank unions."""
    edges = _incident_edges(tx, op)
    groups = [_normalise_edge_group(group) for group in op.edge_merges]
    explicit = {
        edge_uid: group
        for group in groups
        for edge_uid in group["edge_uids"]
    }
    missing = [edge_uid for edge_uid in explicit if edge_uid not in edges]
    if missing:
        raise ValueError(
            f"edge merge group references missing target-world UID(s): {missing}"
        )

    remaps: dict[str, str] = {}
    new_edges: list[dict] = []
    migrated = 0
    processed: set[str] = set()
    for group in groups:
        group_edges = [edges[edge_uid] for edge_uid in group["edge_uids"]]
        processed.update(group["edge_uids"])
        if group["time_mode"] == "union_if_continuous":
            group_remaps, created, count = _merge_edge_group(
                tx, op, chapter, group, group_edges
            )
            remaps.update(group_remaps)
            new_edges.extend(created)
            migrated += count
        else:
            for edge in group_edges:
                if (
                    edge["source_uid"] == op.absorbed_uid
                    or edge["target_uid"] == op.absorbed_uid
                ):
                    new_uid, payload = _reattach_edge(tx, op, chapter, edge)
                    remaps[edge["uid"]] = new_uid
                    if payload:
                        new_edges.append(payload)
                    migrated += int(payload is not None)

    for edge in edges.values():
        if edge["uid"] in processed:
            continue
        if (
            edge["source_uid"] != op.absorbed_uid
            and edge["target_uid"] != op.absorbed_uid
        ):
            continue
        new_uid, payload = _reattach_edge(tx, op, chapter, edge)
        remaps[edge["uid"]] = new_uid
        if payload:
            new_edges.append(payload)
        migrated += int(payload is not None)
    return {
        "migrated": migrated,
        "edge_uid_remaps": remaps,
        "new_edges": new_edges,
    }


def _mapped_endpoints(edge: dict, op: EntityMergeWriteOp) -> tuple[str, str]:
    """Return edge endpoints after mapping the absorbed UID."""
    source = (
        op.survivor_uid
        if edge["source_uid"] == op.absorbed_uid
        else edge["source_uid"]
    )
    target = (
        op.survivor_uid
        if edge["target_uid"] == op.absorbed_uid
        else edge["target_uid"]
    )
    return source, target


def _reattach_edge(
    tx,
    op: EntityMergeWriteOp,
    chapter: str,
    edge: dict,
) -> tuple[str, dict | None]:
    """Reattach one fact while retaining its stable UID and time bounds."""
    new_source, new_target = _mapped_endpoints(edge, op)
    if new_source == new_target:
        # Leave the internal edge for retirement and audit after reattachment.
        return edge["uid"], _edge_payload(edge, op, local_uid=edge["uid"])
    if new_source == edge["source_uid"] and new_target == edge["target_uid"]:
        return edge["uid"], _edge_payload(edge, op, local_uid=edge["uid"])

    props = dict(edge["props"])
    if props.get("event_uid") == op.absorbed_uid:
        props["event_uid"] = op.survivor_uid
    # Relationship endpoints are immutable, but the UID can be preserved by
    # creating the replacement first and deleting only the old endpoint copy.
    # The copied metadata keeps both temporal axes unchanged.
    new_uid = edge["uid"]
    props["uid"] = new_uid
    _create_relationship(
        tx,
        relation=edge["relation"],
        source_uid=new_source,
        target_uid=new_target,
        novel_id=op.novel_id,
        props=props,
    )
    _delete_old_edge(tx, edge, op)
    return new_uid, _edge_payload_from_props(
        edge,
        props,
        op,
        source_uid=new_source,
        target_uid=new_target,
        local_uid=new_uid,
    )


def _merge_edge_group(
    tx,
    op: EntityMergeWriteOp,
    chapter: str,
    group: dict,
    edges: list[dict],
) -> tuple[dict[str, str], list[dict], int]:
    """Union selected same-relation, same-endpoint story intervals."""
    keep_uid = group["keep_edge_uid"]
    keep = next(edge for edge in edges if edge["uid"] == keep_uid)
    mapped_source, mapped_target = _mapped_endpoints(keep, op)
    story_from, story_until = _edge_union_bounds(edges, group, op)
    reveal_sources = sorted({value for edge in edges for value in _reveal_values(edge["props"].get("revealed_at"))})
    changes = {
        "story_from": story_from,
        "story_until": str(story_until),
        "is_valid": not story_until,
        "role": group.get("role", keep["props"].get("role", "")),
        "description": group.get("description", keep["props"].get("description", "")),
        "revealed_at": reveal_sources,
    }
    final_props = {**keep["props"], **changes}
    if (keep["source_uid"], keep["target_uid"]) == (mapped_source, mapped_target):
        relation = _cypher_relation(keep["relation"])
        tx.run(
            f"""
            MATCH (:Entity)-[r:{relation} {{
                uid: $uid, novel_id: $novel_id, world_id: $world_id
            }}]->(:Entity)
            SET r += $changes, r.updated_at = datetime()
            """,
            uid=keep_uid, novel_id=op.novel_id, world_id=op.world_id, changes=changes,
        ).consume()
    else:
        _create_relationship(
            tx, relation=keep["relation"], source_uid=mapped_source,
            target_uid=mapped_target, novel_id=op.novel_id, props=final_props,
        )
        _delete_old_edge(tx, keep, op)
    for edge in edges:
        if edge["uid"] != keep_uid:
            _delete_old_edge(tx, edge, op)
    created = _edge_payload_from_props(
        keep, final_props, op, source_uid=mapped_source,
        target_uid=mapped_target, local_uid=keep_uid,
    )
    remaps = {edge["uid"]: keep_uid for edge in edges}
    label_remaps, label = _combine_edge_supports(tx, op, group, mapped_source, final_props)
    remaps.update(label_remaps)
    return remaps, [created, *([label] if label else [])], len(edges)


def _edge_supports(tx, op, fact_uids) -> list[dict]:
    """Read the fact-owned label support relationships for an explicit union."""
    return tx.run(
        """
        MATCH (n:Entity {novel_id: $novel_id})-[r:HAS_LABEL]->(l:Label {novel_id: $novel_id})
        WHERE r.world_id = $world_id AND r.novel_id = $novel_id AND r.source_fact_uid IN $fact_uids
        RETURN n.uid AS source, l.name AS label, properties(r) AS props, elementId(r) AS id
        ORDER BY r.uid
        """,
        novel_id=op.novel_id, world_id=op.world_id, fact_uids=fact_uids,
    ).data()


def _combine_edge_supports(tx, op, group, source, fact_props):
    """End with one support per surviving fact, sharing the fact's story bounds."""
    rows = _edge_supports(tx, op, group["edge_uids"])
    if not rows:
        return {}, None
    keep = next((row for row in rows if row["props"]["source_fact_uid"] == group["keep_edge_uid"]), rows[0])
    label = keep["label"]
    props = {
        **keep["props"], "source_fact_uid": group["keep_edge_uid"],
        **{key: fact_props[key] for key in ("story_from", "story_until", "is_valid")},
    }
    for uid in sorted({source, *(row["source"] for row in rows)}):
        _lock_label_owner(tx, uid)
    _create_label_relationship(tx, source_uid=source, label_name=label, novel_id=op.novel_id, props=props)
    tx.run(
        """
        MATCH (n:Entity {novel_id: $novel_id})-[r:HAS_LABEL]->(:Label {novel_id: $novel_id})
        WHERE r.world_id = $world_id AND r.uid IN $uids
          AND elementId(r) IN $originals
        DELETE r
        """,
        novel_id=op.novel_id, world_id=op.world_id,
        uids=[row["props"]["uid"] for row in rows], originals=[row["id"] for row in rows],
    ).consume()
    for uid in {source, *(row["source"] for row in rows)}:
        _refresh_native_label(tx, op, uid, label)
    payload = _edge_payload_from_props({"relation": "HAS_LABEL"}, props, op, source_uid=source,
                                       target_uid=label, local_uid=props["uid"])
    return {row["props"]["uid"]: props["uid"] for row in rows}, payload


def _create_relationship(
    tx,
    *,
    relation: str,
    source_uid: str,
    target_uid: str,
    novel_id: str,
    props: dict,
) -> None:
    """Create a copied relationship with its exact metadata map."""
    tx.run(
        f"""
        MATCH (a:Entity {{uid: $source_uid, novel_id: $novel_id}})
        MATCH (b:Entity {{uid: $target_uid, novel_id: $novel_id}})
        CREATE (a)-[r:{_cypher_relation(relation)}]->(b)
        SET r = $props
        """,
        source_uid=source_uid,
        target_uid=target_uid,
        novel_id=novel_id,
        props=props,
    ).consume()


def _delete_old_edge(tx, edge: dict, op: EntityMergeWriteOp) -> None:
    """Delete only the old endpoint copy after metadata-preserving reattach."""
    relation = _cypher_relation(edge["relation"])
    tx.run(
        f"""
        MATCH (a:Entity {{uid: $source_uid, novel_id: $novel_id}})
              -[r:{relation} {{
                  uid: $uid, novel_id: $novel_id, world_id: $world_id
              }}]->
              (b:Entity {{uid: $target_uid, novel_id: $novel_id}})
        DELETE r
        """,
        uid=edge["uid"],
        novel_id=op.novel_id,
        world_id=op.world_id,
        source_uid=edge["source_uid"],
        target_uid=edge["target_uid"],
    ).consume()


def _migrate_label_edges(tx, op: EntityMergeWriteOp) -> dict:
    """Move explicit and fact-owned labels with their exact original intervals."""
    for uid in sorted((op.absorbed_uid, op.survivor_uid)):
        _lock_label_owner(tx, uid)
    rows = tx.run(
        """
        MATCH (:Entity {uid: $uid, novel_id: $novel_id})
              -[r:HAS_LABEL]->(label:Label {novel_id: $novel_id})
        WHERE r.novel_id = $novel_id AND r.world_id = $world_id
        RETURN properties(r) AS props, label.name AS label_name
        """,
        uid=op.absorbed_uid, novel_id=op.novel_id, world_id=op.world_id,
    ).data()
    remaps, created = {}, []
    for row in rows:
        props, name = dict(row["props"]), row["label_name"]
        uid = props["uid"]
        _create_label_relationship(
            tx, source_uid=op.survivor_uid, label_name=name, novel_id=op.novel_id, props=props,
        )
        tx.run(
            """
            MATCH (:Entity {uid: $source, novel_id: $novel_id})
                  -[r:HAS_LABEL {uid: $uid, novel_id: $novel_id, world_id: $world_id}]->(:Label)
            DELETE r
            """,
            source=op.absorbed_uid, uid=uid, novel_id=op.novel_id, world_id=op.world_id,
        ).consume()
        _refresh_native_label(tx, op, op.absorbed_uid, name)
        _refresh_native_label(tx, op, op.survivor_uid, name)
        remaps[uid] = uid
        created.append(_edge_payload_from_props(
            {"relation": "HAS_LABEL"}, props, op, source_uid=op.survivor_uid,
            target_uid=name, local_uid=uid,
        ))
    return {"migrated": len(created), "edge_uid_remaps": remaps, "new_edges": created}


def _create_label_relationship(
    tx,
    *,
    source_uid: str,
    label_name: str,
    novel_id: str,
    props: dict,
) -> None:
    """Create a copied HAS_LABEL relationship to the novel's label node."""
    tx.run(
        """
        MATCH (source:Entity {uid: $source_uid, novel_id: $novel_id})
        MATCH (label:Label {name: $label_name, novel_id: $novel_id})
        CREATE (source)-[r:HAS_LABEL]->(label)
        SET r = $props
        """,
        source_uid=source_uid,
        label_name=label_name,
        novel_id=novel_id,
        props=props,
    ).consume()


def _refresh_native_label(tx, op: EntityMergeWriteOp, uid: str, label: str) -> None:
    """Maintain the native label across the entity's still-active world supports."""
    support = tx.run(
        """
        MATCH (:Entity {uid: $uid, novel_id: $novel_id})
              -[:HAS_LABEL {action: 'add', is_valid: true}]->
              (:Label {name: $label, novel_id: $novel_id})
        RETURN count(*) AS count
        """,
        uid=uid, novel_id=op.novel_id, label=label,
    ).single()
    clause = "SET" if support["count"] else "REMOVE"
    tx.run(
        f"MATCH (n:Entity {{uid: $uid, novel_id: $novel_id}}) {clause} n:{_safe_label(label)}",
        uid=uid, novel_id=op.novel_id,
    ).consume()


def _persist_redirect(
    tx,
    op: EntityMergeWriteOp,
    chapter: str,
    *,
    property_uid_remaps: dict[str, str],
    version_uid_remaps: dict[str, str],
    edge_uid_remaps: dict[str, str],
) -> None:
    """Persist the novel identity redirect independently of its evidence chapter."""
    old_properties = list(property_uid_remaps)
    old_versions = list(version_uid_remaps)
    old_edges = list(edge_uid_remaps)
    tx.run(
        """
        MERGE (m:EntityMergeRedirect {
            novel_id: $novel_id,
            world_id: $redirect_scope,
            absorbed_uid: $absorbed_uid
        })
        SET m.survivor_uid = $survivor_uid,
            m.novel_wide = true,
            m.reveal_at = $reveal_at,
            m.reason = $reason,
            m.old_property_uids = $old_property_uids,
            m.new_property_uids = $new_property_uids,
            m.old_version_uids = $old_version_uids,
            m.new_version_uids = $new_version_uids,
            m.old_edge_uids = $old_edge_uids,
            m.new_edge_uids = $new_edge_uids,
            m.updated_at = datetime()
        """,
        novel_id=op.novel_id,
        redirect_scope="",
        absorbed_uid=op.absorbed_uid,
        survivor_uid=op.survivor_uid,
        reveal_at=chapter,
        reason=op.reason or "explicit_agent_merge",
        old_property_uids=old_properties,
        new_property_uids=[property_uid_remaps[key] for key in old_properties],
        old_version_uids=old_versions,
        new_version_uids=[version_uid_remaps[key] for key in old_versions],
        old_edge_uids=old_edges,
        new_edge_uids=[edge_uid_remaps[key] for key in old_edges],
    ).consume()


def _edge_payload(edge: dict, op: EntityMergeWriteOp, *, local_uid: str) -> dict:
    """Project an unchanged relationship into a local-world payload."""
    return _edge_payload_from_props(
        edge,
        dict(edge.get("props") or {}),
        op,
        source_uid=edge.get("source_uid") or "",
        target_uid=edge.get("target_uid") or "",
        local_uid=local_uid,
    )


def _edge_payload_from_props(
    edge: dict,
    props: dict,
    op: EntityMergeWriteOp,
    *,
    source_uid: str,
    target_uid: str,
    local_uid: str,
) -> dict:
    """Build a complete relationship change projection."""
    return {
        "uid": local_uid,
        "source_uid": source_uid,
        "target_uid": target_uid,
        "relation": edge.get("relation") or "",
        "role": props.get("role") or "",
        "description": props.get("description") or "",
        "world_id": op.local_world_id or local_world_id(op.novel_id, op.world_id),
        "story_from": _as_rank(props.get("story_from"), default=0),
        "story_until": props.get("story_until") or "",
        "valid_from": props.get("valid_from") or "",
        "valid_until": props.get("valid_until") or "",
        "revealed_at": _reveal_values(props.get("revealed_at")),
        "is_valid": bool(props.get("is_valid", True)),
    }


def _as_rank(value: Any, *, default: int | None) -> int | None:
    """Convert a stored rank to an integer without accepting sentinels."""
    if value in (None, ""):
        return default
    try:
        rank = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid story rank {value!r}") from exc
    if rank < 0:
        raise ValueError("story rank must be non-negative")
    return rank


def _reveal_values(value: Any) -> list[str]:
    """Project both legacy scalar and list reveal metadata as chapter strings."""
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item]
    return [str(value)] if value else []


def _cypher_relation(value: str) -> str:
    """Return a safe existing relationship type token."""
    value = str(value or "")
    if not _RELATION_TOKEN.fullmatch(value):
        raise ValueError(f"invalid relationship type {value!r}")
    return value
