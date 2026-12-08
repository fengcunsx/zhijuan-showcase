"""Compose Agent world context from Graph identity and Wiki description text."""

from collections.abc import Iterable, Mapping
from typing import Any


def worlds_with_descriptions(
    directory: Iterable[Mapping[str, Any]],
    descriptions: Mapping[str, str],
    *,
    include_unconfigured: bool = False,
) -> tuple[dict[str, str], ...]:
    """Project selected Graph worlds with descriptions supplied by Wiki.

    Args:
        directory: Selected Graph entries, in prompt order. Only public IDs
            and labels are read.
        descriptions: Wiki text, indexed by public world ID.
        include_unconfigured: Include selected worlds missing a Wiki entry with
            an empty description.

    Returns:
        ID, Graph label, and Wiki description for each included world. A Wiki
        entry cannot add a world to this result.
    """
    return tuple(
        {
            "world_id": world["world_id"],
            "label": world.get("label") or world["world_id"],
            "description": descriptions.get(world["world_id"], ""),
        }
        for world in directory
        if include_unconfigured or world["world_id"] in descriptions
    )
