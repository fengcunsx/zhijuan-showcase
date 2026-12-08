"""Render the same scoped chapter change log before and after a cache rebuild."""

from collections.abc import Mapping, Sequence

from agent.extraction_audit import assertion_label

from graphMemory.models.change_records import (
    ChangeRecord, EdgeCreated, EntitiesMerged, EntityCreated, EntityDeleted, EntityUpdated,
    WikiMemoryChanged, EdgeUpdated, EdgeInvalidated, EdgeStoryChanged, EdgeTimeChanged,
    PropertyStoryChanged, PropertyRevealChanged, EntityStoryChanged,
)
from graphMemory.models.merge_projection import (
    MergeReferenceMap,
    changes_by_world,
    merged_reference_maps,
    normalize_merge_changes,
)
from graphMemory.utils.helpers import display_chapter

_MAX_PROPERTIES = 4
_MAX_VALUE_CHARS = 24
_WIKI_OPERATIONS = {
    "foreshadow_added": "新增伏笔",
    "foreshadow_paid": "兑现伏笔",
    "foreshadow_abandoned": "放弃伏笔",
    "storyline_advanced": "推进故事线",
    "identity_reference_rebound": "同步实体引用",
}


def _timing(start=None, end=None, chapter: str = "") -> str:
    """Format the available story coordinates and their narrative evidence."""
    fields = []
    if start not in (None, ""):
        fields.append(f"起始 rank {int(start)}")
    if end not in (None, ""):
        fields.append(f"结束 rank {int(end)}")
    if chapter:
        fields.append(f"{display_chapter(chapter)} 揭示")
    return f"（{'，'.join(fields)}）" if fields else ""


def _property_lines(items: Sequence[dict], *, ended: bool = False) -> list[str]:
    """Render bounded property updates, including the timing of each version."""
    lines = []
    for item in items[:_MAX_PROPERTIES]:
        key = str(item.get("canonical_key") or item.get("requested_key") or "").strip()
        if not key:
            continue
        if ended:
            lines.append(f"-[{key}]已结束" + _timing(
                end=item.get("story_until"), chapter=item.get("end_revealed_at") or item.get("valid_until", ""),
            ))
        else:
            value = "、".join(str(value) for value in item.get("values") or [])
            lines.append(f"{key}={value[:_MAX_VALUE_CHARS]}" + assertion_label(item) + _timing(
                item.get("story_from"), item.get("story_until"), item.get("valid_from", ""),
            ))
    return lines


def _aliases(aliases) -> str:
    """Render the aliases stored with one chapter change."""
    return "、".join(str(item.get("name", "")) + assertion_label(item)
                    if isinstance(item, dict) else str(item) for item in aliases)


def _assertion_properties(change: ChangeRecord) -> dict:
    """Read the final assertion projection, preserving legacy records without one."""
    uid = getattr(change, "uid", "") or getattr(change, "entity_uid", "")
    primary = next((cell["properties"] for cell in change.graph_projection
                    if cell["uid"] == uid and not cell.get("deleted")), {})
    return primary or change.assertion


def _entity_line(change: ChangeRecord) -> str:
    """Render the visible creation or update of an entity."""
    if isinstance(change, EntityCreated):
        assertion = _assertion_properties(change)
        alias_tag = f",别名[{_aliases(change.aliases)}]" if change.aliases else ""
        properties = _property_lines(change.properties)
        parts = [f"{change.name}({change.type}{alias_tag})" + assertion_label(assertion)]
        if change.type == "事件":
            parts.append(_timing(change.story_from, change.story_until, change.valid_from))
        if properties:
            parts.append("｜" + " ".join(properties))
        if change.summary:
            parts.append(" — " + change.summary)
        return "".join(parts)
    if isinstance(change, EntityUpdated):
        assertion = _assertion_properties(change)
        parts = [f"+别名[{_aliases(change.added_aliases)}]"] if change.added_aliases else []
        if change.summary_changed and change.summary:
            parts.append("简介：" + change.summary)
        parts.extend(_property_lines(change.added_properties))
        parts.extend(_property_lines(change.invalidated_properties, ended=True))
        label = assertion_label(assertion)
        return f"{change.name}{label} {' '.join(parts)}" if parts or label else ""
    return ""


def render_chapter_log(
    chapter: str,
    changes: Sequence[ChangeRecord],
    world_ids: Sequence[str],
    *,
    known_names: Mapping[str, str] | None = None,
) -> str:
    """Render scoped changes for MemoryAgent's bounded prompt window.

    Args:
        chapter: Reveal chapter represented by the log.
        changes: Ordered records already restricted to the selected worlds.
        world_ids: Worlds represented by these records.
        known_names: UID names previously learned in these worlds.

    Returns:
        One compact chapter log, including boundaries for facts and properties.
    """
    changes = normalize_merge_changes(changes, world_ids[0] if world_ids else "W0")
    names = dict(known_names or {})
    names.update({change.uid: change.name for change in changes
                  if isinstance(change, (EntityCreated, EntityUpdated)) and change.name})
    names.update({change.survivor_uid: change.survivor_name for change in changes
                  if isinstance(change, EntitiesMerged) and change.survivor_name})
    deleted = {(getattr(c, "world_id", ""), c.uid) for c in changes if isinstance(c, EntityDeleted)}
    entities = []
    relations = []
    wiki = []
    for change in changes:
        kind = type(change).__name__
        if isinstance(change, EntitiesMerged):
            world = change.world_id or (world_ids[0] if world_ids else "W0")
            entities.append(f"[{world}] 实体合并 {change.absorbed_name or change.absorbed_uid}"
                            f" → {change.survivor_name or change.survivor_uid}")
        elif isinstance(change, WikiMemoryChanged):
            wiki.append(f"{_WIKI_OPERATIONS.get(change.operation, change.operation)} {change.entry_id}")
        elif isinstance(change, (EntityCreated, EntityUpdated)) and (
            (change.world_id, change.uid) not in deleted and ("", change.uid) not in deleted
        ):
            line = _entity_line(change)
            if line:
                entities.append(line)
        elif isinstance(change, (EdgeCreated, EdgeUpdated, EdgeInvalidated, EdgeStoryChanged, EdgeTimeChanged)):
            source = change.source_uid
            target = change.target_uid
            line = f"{names.get(source, source[:6])} -{change.relation}-> {names.get(target, target[:6])}"
            line += assertion_label(_assertion_properties(change))
            if isinstance(change, EdgeInvalidated):
                line += " 已结束" + _timing(end=change.story_until, chapter=change.valid_until)
            elif isinstance(change, EdgeCreated):
                if change.description:
                    line += "：" + change.description
                reveal = next((chapter for chapter in change.revealed_at if chapter), change.valid_from)
                line += _timing(change.story_from, change.story_until, reveal)
            elif isinstance(change, EdgeUpdated):
                names_by_field = {"role": "角色", "description": "描述"}
                updates = []
                for field in change.updated_fields or ("role", "description"):
                    value = getattr(change, f"new_{field}")[:_MAX_VALUE_CHARS]
                    updates.append(f"{names_by_field[field]}：{value or '（已清空）'}")
                line += " 更新" + "，".join(updates) + _timing(chapter=change.revealed_at)
            else:
                line += " 时间修订" + _timing(
                    change.new_story_from, getattr(change, "new_story_until", None),
                    getattr(change, "new_valid_from", ""),
                )
            relations.append(line)
        elif kind in {"PropertyStoryChanged", "PropertyRevealChanged", "EntityStoryChanged"}:
            uid = getattr(change, "entity_uid", "") or getattr(change, "uid", "")
            key = getattr(change, "canonical_key", "")
            entities.append(f"{names.get(uid, getattr(change, 'name', '') or uid[:6])} {key}时间修订" + _timing(
                getattr(change, "new_story_from", getattr(change, "story_from", None)),
                getattr(change, "new_story_until", None), getattr(change, "new_reveal_at", ""),
            ))
    lines = [f"【{chapter} 抽取结果｜世界:{','.join(world_ids)}】"]
    if entities:
        lines.append("实体: " + "; ".join(entities))
    if relations:
        lines.append("关系: " + "; ".join(relations))
    if wiki:
        lines.append("Wiki: " + "; ".join(wiki))
    return "\n".join(lines)
