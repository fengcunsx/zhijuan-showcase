"""Project a committed entity merge into the effective chapter extracts."""

from dataclasses import asdict, replace

from graphMemory.models.correction_records import CorrectionOperation
from graphMemory.models.merge_projection import (
    NOVEL_MERGE_SCOPE, merged_reference_maps, merge_reference_for_world, normalize_merge_changes,
)
from workspace.extract_store import deserialize_change_record


def merge_projections(workspace, request, operation, merge) -> tuple[CorrectionOperation, ...]:
    """Replace affected records after the merge boundary and retain raw evidence.

    Args:
        workspace: Workspace supplying raw extracts and the effective fold.
        request: Authorized chapters and novel identity.
        operation: The original correction operation.
        merge: Authoritative EntitiesMerged record from the Writer.

    Returns:
        The merge audit operation followed by effective-only replacement operations.

    Raises:
        ValueError: A modified projection falls outside the authorized chapters.
    """
    result = [replace(operation, replacement_records=(_payload(merge),))]
    if merge.novel_wide:
        return tuple(result)
    for chapter in workspace.extracts.list_extracts():
        if chapter < operation.effective_chapter:
            continue
        stored = workspace.extracts.read_stored(chapter)
        effective = workspace.corrections.fold(chapter, stored, novel_id=request.novel_id)
        for change in effective:
            if change.payload.get("novel_id") != request.novel_id:
                continue
            entry = deserialize_change_record(change.payload)
            projections = normalize_merge_changes([entry, merge], getattr(entry, "world_id", "") or request.primary_world_id)[:-1]
            if projections == [entry]:
                continue
            if not getattr(entry, "world_id", "") and not isinstance(
                getattr(entry, "properties", getattr(entry, "added_properties", None)), list
            ):
                raise ValueError(f"merge cannot rewrite an effective record without a world: {change.change_id}")
            if chapter not in request.allowed_chapters:
                raise ValueError(f"entity merge changes effective chapter {chapter}; expand repair scope")
            result.append(CorrectionOperation(
                operation_id=f"{operation.operation_id}:{chapter}:{change.change_id}",
                op="projection.replace", origin_chapter=chapter, effective_chapter=chapter,
                world_id=merge.world_id, target_change_ids=(change.change_id,),
                replacement_records=tuple(_payload(item) for item in projections),
            ))
    return tuple(result)


def _payload(change) -> dict:
    return {"_type": type(change).__name__, **asdict(change)}


def remap_wiki_changes(items, wiki_reader, graph_changes, primary_world_id: str) -> list[dict]:
    """Keep typed Wiki references aligned with merges from the same repair.

    A structured Wiki edit identifies its world explicitly when it contains a
    reference affected by a merge. Unrelated item fields pass through intact.
    """
    worlds = merged_reference_maps(graph_changes, primary_world_id)
    if not worlds:
        return list(items)
    result = []
    for item in items:
        kind = item["kind"].removesuffix("_update")
        item_id = item.get("item_id") or item.get(f"{kind}_id")
        current = wiki_reader.read(kind, item_id)
        current = current["meta"] if kind == "storyline" else current
        update = dict(item.get("set", {}))
        entities = tuple(update.get("entities", current.get("entities", ())))
        beats = list(item.get("replace_beats", ()))
        source_uids = set(entities) | {
            beat["event_uid"] for beat in beats if beat.get("event_uid")
        }
        world = item.get("world_id")
        shared = worlds.get(NOVEL_MERGE_SCOPE)
        if not world and any(
            source_uids & (set(refs.entities) - set(shared.entities if shared else ()))
            for scope, refs in worlds.items() if scope != NOVEL_MERGE_SCOPE
        ):
            raise ValueError(f"Wiki item {kind}:{item_id} needs a world to remap merged UID references")
        remaps = merge_reference_for_world(worlds, world or NOVEL_MERGE_SCOPE)
        if remaps is None:
            result.append(item)
            continue
        canonical = tuple(dict.fromkeys(remaps.resolve_entity(uid) for uid in entities))
        if canonical != entities:
            update["entities"] = list(canonical)
        replacement = {**item, "set": update}
        if beats:
            replacement["replace_beats"] = [
                {**beat, "event_uid": remaps.resolve_entity(beat["event_uid"])}
                if beat.get("event_uid") else beat for beat in beats
            ]
        result.append(replacement)
    return result
