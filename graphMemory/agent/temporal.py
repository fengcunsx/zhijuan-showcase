"""Pure temporal metadata normalization used by graph extraction fixtures."""

from __future__ import annotations


def _normalize_temporal(
    entities: list[dict],
    relations: list[dict],
    default_world: str = "W0",
) -> None:
    """Fill missing temporal metadata on in-memory extraction records.

    The helper does not access Graph storage. It mutates the supplied entity
    property and relation dictionaries in place, preserving any existing
    temporal fields while filling missing ``world`` and ``mode`` values.

    Args:
        entities: Extracted entity dictionaries containing optional properties; e.g. ``entities=({"name": "林弦", "type": "人物", "aliases": ["CC"]},)``.
        relations: Extracted relation dictionaries; e.g. ``relations=[]``.
        default_world: World identifier used when a temporal record omits one; e.g. ``default_world="林越"``.

    Returns:

        ``None`` value

    Example:
        ``result = _normalize_temporal(entities={}, relations={}, default_world="tcjbf")``"""
    for entity in entities:
        for prop in entity.get("properties", []) or []:
            temporal = prop.get("temporal")
            if not temporal or not isinstance(temporal, dict):
                prop["temporal"] = {"world": default_world, "mode": "current"}
                continue
            if "world" not in temporal or not temporal["world"]:
                temporal["world"] = default_world
            if "mode" not in temporal:
                temporal["mode"] = "current"

    for relation in relations:
        temporal = relation.get("temporal")
        if not temporal or not isinstance(temporal, dict):
            relation["temporal"] = {"world": default_world, "mode": "current"}
            continue
        if "world" not in temporal or not temporal["world"]:
            temporal["world"] = default_world
        if "mode" not in temporal:
            temporal["mode"] = "current"
