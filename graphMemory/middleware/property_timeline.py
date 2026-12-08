"""Pure projection helpers for property-version story histories.

The graph stores a property slot as a ``PropHistory`` node whose value
versions are dynamic ``vN`` arrays.  The physical ``vN`` position is an
implementation detail; callers should use the immutable ``version_uid``
sidecar when selecting a version for a correction.

This module deliberately has no Neo4j or transaction dependency.  The Writer
uses it while planning a mutation and the Reader uses the same projection
rules when building chapter snapshots.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from graphMemory.utils.helpers import display_chapter, normalize_chapter, parse_prop


def add_property_projection(properties: dict, key: str, value: dict) -> None:
    """Keep parallel slots visible when a merge preserves the same canonical key."""
    previous = properties.get(key)
    if previous is None:
        properties[key] = value
    elif previous.get("status") == "ambiguous":
        previous["candidates"].append(value)
    else:
        properties[key] = {"status": "ambiguous", "candidates": [previous, value]}


def compact_property_projection(value: dict, fields: tuple[str, ...]) -> dict:
    """Reduce one projection to a reader's fields without losing ambiguous slots."""
    if value.get("status") == "ambiguous":
        return {
            "status": "ambiguous",
            "candidates": [
                {field: item[field] for field in ("property_uid", *fields) if field in item}
                for item in value["candidates"]
            ],
        }
    return {field: value[field] for field in fields if field in value}


def _history_entries(history: Any) -> Iterable[tuple[int, list, str, str, str, str, str, str]]:
    """Yield physical version slots and their reveal sidecars.

    ``history`` may be the detached ``PropHistory`` mapping returned by the
    property manager, or an iterable of mappings used by small pure callers.
    The latter form is useful for Reader projections and does not require a
    Neo4j record.
    """
    if isinstance(history, Mapping):
        try:
            version_count = int(history.get("ver", 0) or 0)
        except (TypeError, ValueError):
            version_count = 0
        for index in range(1, version_count + 1):
            arr = history.get(f"v{index}")
            if not arr:
                continue
            yield (
                index,
                list(arr),
                str(history.get(f"v{index}_uid") or ""),
                str(history.get(f"v{index}_end_reveal") or ""),
                str(history.get(f"v{index}_end_reveal_mode") or ""),
                str(history.get(f"v{index}_end_reveal_source_uid") or ""),
                str(history.get(f"v{index}_explicit_end_reveal") or ""),
                str(history.get(f"v{index}_explicit_end_rank") or ""),
            )
        return

    for fallback_index, item in enumerate(history or (), start=1):
        if not isinstance(item, Mapping):
            continue
        arr = item.get("arr")
        if arr is None:
            # A projected mapping is accepted as input as well.  Reconstructing
            # the array is only needed for the common pure-reader path.
            values = list(item.get("values") or ())
            story_from = item.get("story_from", 0)
            story_until = item.get("story_until", "")
            world_id = item.get("world_id", "")
            arr = [
                item.get("reveal_at", ""),
                str(story_from),
                str(story_until) if story_until != "" else "",
                *([world_id] if world_id else []),
                *values,
            ]
        yield (
            int(item.get("version", fallback_index) or fallback_index),
            list(arr),
            str(item.get("version_uid") or ""),
            str(item.get("end_revealed_at") or item.get("end_reveal") or ""),
            str(item.get("end_reveal_mode") or ""),
            str(item.get("end_reveal_source_uid") or ""),
            str(item.get("explicit_end_reveal_at") or ""),
            str(item.get("explicit_end_story_until") or ""),
        )


def project_property_history(
    history: Any,
    *,
    chapter: str | None = None,
) -> list[dict]:
    """Project property history into stable, chapter-aware version records.

    Args:
        history: A detached ``PropHistory`` mapping (``ver`` plus ``vN``
            arrays and sidecars), or an iterable of detached version mappings.
        chapter: Optional narrative knowledge cutoff.  Versions revealed after
            this chapter are omitted.  A story end whose ``end_revealed_at`` is
            later than the cutoff is masked as an open interval, because the
            earlier chapter cannot know that the value ended.

    Returns:
        A list sorted by ``story_from`` and then physical storage position.
        Every item contains ``version`` (the physical slot index), immutable
        ``version_uid``, ``story_from``, ``story_until``, ``reveal_at``,
        ``end_revealed_at``, ``values``, and ``is_valid``.  ``world_id``,
        ``end_reveal_mode`` and ``end_reveal_source_uid`` are included when
        available so Writer callers can preserve provenance.  ``version`` is
        never a correction identity; use ``version_uid`` for that purpose.

    Example:
        ``project_property_history(slot["history"], chapter="ch.8")``
        returns values known by chapter 8 while hiding a later-revealed story
        end from the projected interval.
    """
    cutoff = normalize_chapter(chapter) if chapter else None
    visible: list[dict] = []
    for (
        index,
        arr,
        version_uid,
        end_reveal,
        end_mode,
        end_reveal_source_uid,
        explicit_end_reveal,
        explicit_end_rank,
    ) in _history_entries(history):
        parsed = parse_prop(arr)
        if not parsed:
            continue
        reveal_at = parsed.get("reveal_at", "") or ""
        if cutoff and reveal_at and normalize_chapter(reveal_at) > cutoff:
            continue

        visible.append({
            "version": index,
            "version_uid": version_uid or f"v{index}",
            "story_from": parsed.get("story_from", 0),
            "stored_story_until": parsed.get("story_until", ""),
            "reveal_at": reveal_at,
            "stored_end_reveal": end_reveal,
            "end_reveal_mode": end_mode,
            "end_reveal_source_uid": end_reveal_source_uid,
            "explicit_end_reveal": explicit_end_reveal,
            "explicit_end_rank": explicit_end_rank,
            "values": list(parsed.get("values") or ()),
            "world_id": parsed.get("world_id", ""),
        })

    visible.sort(key=lambda item: (item["story_from"], item["version"]))
    projected: list[dict] = []
    for position, source in enumerate(visible):
        next_visible = visible[position + 1] if position + 1 < len(visible) else None
        stored_end = source["stored_story_until"]
        end_reveal = source["stored_end_reveal"]
        end_visible = not (
            cutoff and end_reveal and normalize_chapter(end_reveal) > cutoff
        )
        explicit_reveal = source["explicit_end_reveal"]
        explicit_rank = source["explicit_end_rank"]
        explicit_rank_value = (
            int(explicit_rank) if explicit_rank not in (None, "") else ""
        )
        explicit_visible = not (
            cutoff
            and explicit_reveal
            and normalize_chapter(explicit_reveal) > cutoff
        )

        # A hidden auto-close cannot erase a later visible successor.  The
        # first successor known at this chapter is the best visible boundary,
        # even when the physical immediate successor is a later-revealed
        # insertion.  This prevents an early chapter from resurrecting v1 over
        # an already-known v2/v3 chain.
        successor_end = next_visible["story_from"] if next_visible else ""
        if end_visible:
            story_until = stored_end
            end_revealed_at = display_chapter(end_reveal)
            is_valid = bool(source["stored_story_until"] == "")
        elif explicit_visible and explicit_rank_value != "":
            story_until = explicit_rank_value
            end_revealed_at = display_chapter(explicit_reveal)
            is_valid = False
        elif successor_end != "":
            story_until = successor_end
            end_revealed_at = display_chapter(next_visible["reveal_at"])
            is_valid = False
        else:
            story_until = ""
            end_revealed_at = ""
            is_valid = True

        # A visible successor always bounds an open or over-wide current
        # interval, including when the current end evidence is visible.
        if successor_end != "":
            if story_until == "" or int(story_until) > int(successor_end):
                story_until = successor_end
                if not end_visible or not end_revealed_at:
                    end_revealed_at = display_chapter(next_visible["reveal_at"])
                is_valid = False

        projected.append({
            "version": source["version"],
            "version_uid": source["version_uid"],
            "story_from": source["story_from"],
            "story_until": story_until,
            "reveal_at": source["reveal_at"],
            "end_revealed_at": end_revealed_at,
            "values": source["values"],
            "is_valid": is_valid,
            "world_id": source["world_id"],
            "end_reveal_mode": source["end_reveal_mode"] if end_visible else "",
            "end_reveal_source_uid": source["end_reveal_source_uid"] if end_visible else "",
            "explicit_end_reveal_at": (
                display_chapter(explicit_reveal) if explicit_visible else ""
            ),
            "explicit_end_story_until": explicit_rank_value if explicit_visible else "",
        })
    return projected
