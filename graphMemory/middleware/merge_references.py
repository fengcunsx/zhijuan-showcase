"""Resolve novel identity and any earlier world-scoped redirects."""

from dataclasses import dataclass, field

from graphMemory.utils.helpers import normalize_chapter


def follow_reference(mapping: dict[str, str], uid: str) -> str:
    """Return the surviving UID, rejecting a corrupt cycle."""
    visited = set()
    while uid in mapping and mapping[uid] != uid:
        if uid in visited:
            raise ValueError("cyclic entity merge redirect")
        visited.add(uid)
        uid = mapping[uid]
    return uid


@dataclass
class MergeReferences:
    """Graph redirects visible in one world and narrative snapshot."""

    entities: dict[str, str] = field(default_factory=dict)
    entity_reveals: dict[str, str] = field(default_factory=dict)
    properties: dict[str, str] = field(default_factory=dict)
    edges: dict[str, str] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)
    retired_entities: set[str] = field(default_factory=set)


def read_merge_references(session, *, novel_id: str, storage_world: str | None,
                          chapter: str | None = None) -> MergeReferences:
    """Read redirects from the caller's session or open chapter transaction.

    Args:
        session: Read port owned by the surrounding graph operation.
        novel_id: Validated novel owning the redirects.
        storage_world: Tenant-qualified world ID, or None for novel redirects.
        chapter: Inclusive reveal cutoff, or None for current state.

    Returns:
        Maps from historical UIDs to their successors. Novel identity is
        canonical across all chapter cutoffs.
    """
    result = MergeReferences()
    rows = session.run(
        """
        MATCH (m:EntityMergeRedirect {novel_id: $novel_id})
        WHERE m.novel_wide = true OR m.world_id = $world_id
        RETURN properties(m) AS redirect
        """,
        novel_id=novel_id, world_id=storage_world,
    )
    cutoff = normalize_chapter(chapter) if chapter else None
    redirects = sorted(
        (row["redirect"] for row in rows if row.get("redirect")),
        key=lambda item: (bool(item.get("novel_wide")), item.get("reveal_at", "")),
    )
    for row in redirects:
        shared = row.get("novel_wide", False)
        if not shared and cutoff is not None and row.get("reveal_at", "") > cutoff:
            continue
        if row.get("absorbed_uid") and row.get("survivor_uid"):
            absorbed = row["absorbed_uid"]
            result.entities[absorbed] = row["survivor_uid"]
            result.entity_reveals[absorbed] = row.get("reveal_at", "")
            if shared:
                result.retired_entities.add(absorbed)
        result.properties.update(zip(row.get("old_property_uids") or (), row.get("new_property_uids") or ()))
        result.edges.update(zip(row.get("old_edge_uids") or (), row.get("new_edge_uids") or ()))
        result.versions.update(zip(row.get("old_version_uids") or (), row.get("new_version_uids") or ()))
    return result
