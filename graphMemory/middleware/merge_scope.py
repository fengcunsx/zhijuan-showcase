"""Discover the Graph worlds affected by a novel-wide identity merge."""

from graphMemory.scope import local_world_id


def find_entity_merge_worlds(session, *, novel_id: str, absorbed_uid: str,
                             fallback_world_id: str) -> tuple[str, ...]:
    """Read the worlds of the duplicate's stored graph links.

    The caller owns the transaction and validates that these worlds can be
    locked and changed. Alias links belong to the novel identity.

    Returns:
        Sorted public world IDs, or the focal world for a record-free entity.

    Raises:
        ValueError: The entity has state without a world in this novel.
    """
    rows = session.run(
        """
        MATCH (b:Entity {novel_id: $novel_id, uid: $uid})-[r]-(other)
        WHERE type(r) <> 'HAS_ALIAS'
        RETURN DISTINCT CASE WHEN type(r) = 'HAS_HISTORY'
                            THEN other.world_id ELSE r.world_id END AS world
        """,
        novel_id=novel_id, uid=absorbed_uid,
    )
    worlds = set()
    for row in rows:
        world = row["world"]
        if not world:
            raise ValueError("absorbed entity has a graph link without a world")
        worlds.add(local_world_id(novel_id, world))
    return tuple(sorted(worlds or {fallback_world_id}))
