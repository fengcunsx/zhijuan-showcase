"""Scoped entity projection helpers shared by the graph read APIs.

The old module also exposed connection-owning fuzzy-search tiers. Search now
belongs to :class:`graphMemory.tools.memory_reader.MemoryReader`, where every
tier receives an explicit ``novel_id``. Only the projection helpers remain
here so low-level reads cannot silently open an unscoped graph session.
"""

from graphMemory.middleware.label_sync import get_active_labels
from graphMemory.models.dataclasses import AliasInfo, EntityInfo
from graphMemory.utils.helpers import display_chapter, parse_prop


def _current_slot_values(
    session,
    uid: str,
    world_id: str,
    *,
    novel_id: str = "",
) -> dict:
    """Return the latest active property value for each stable slot.

    ``world_id`` is normally the storage-world identifier, which already
    contains the novel scope. ``novel_id`` is also applied when available so
    callers that hold the explicit tenant context fail closed on malformed
    legacy data.

    Args:
        session: Active Neo4j session, or ``None`` for an empty projection.
        uid: Entity UID whose current property slots should be read; e.g. ``uid="uid-linye-01"`` for 林越.
        world_id: Storage-world identifier used to select versions; e.g. ``world_id="W0"``.
        novel_id: Novel scope used for alias, label and property reads; e.g. ``novel_id="tcjbf"`` while extracting chapter 12.

    Returns:

        A mapping from canonical property key to its current value.

    Example:
        ``result = _current_slot_values(session=graph_read_session, uid="uid-linye-01", world_id="W0", novel_id="tcjbf")``"""
    if not session or not uid or not world_id:
        return {}
    novel_clause = " AND h.novel_id = $novel_id" if novel_id else ""
    records = session.run(
        "MATCH (:Entity {uid: $uid})-[:HAS_HISTORY]->(h:PropHistory) "
        f"WHERE h.world_id = $world_id{novel_clause} RETURN h",
        uid=uid,
        world_id=world_id,
        novel_id=novel_id,
    )
    current = {}
    for record in records:
        history = dict(record["h"])
        version = history.get("ver", 0) or 0
        parsed = parse_prop(history.get(f"v{version}")) if version else None
        if parsed and parsed["is_valid"]:
            current[history.get("canonical_key", "")] = parsed["value"]
    return current


def _nodes_to_alias_infos(alias_nodes) -> list[AliasInfo]:
    """Convert Neo4j alias nodes into the public alias value objects.

    Args:
        alias_nodes: Iterable of Neo4j alias-node property mappings with ``uid``, ``name``, validity bounds and optional story-rank bounds; e.g. ``[{"uid": "alias-linye-chen", "name": "陈掌柜", "valid_from": "ch.00012", "valid_until": ""}]``.

    Returns:

        ``list[AliasInfo]`` value

    Example:
        ``result = _nodes_to_alias_infos([{"uid": "alias-linye-chen", "name": "陈掌柜", "valid_from": "ch.00012", "valid_until": ""}])``"""
    if not alias_nodes:
        return []
    return [
        AliasInfo(
            uid=a.get("uid", ""),
            name=a.get("name", ""),
            valid_from=display_chapter(a.get("valid_from", "")),
            valid_until=display_chapter(a.get("valid_until", "")),
            story_from=a.get("story_from", 0),
            story_until=a.get("story_until", ""),
        )
        for a in alias_nodes
    ]


def _node_to_entity_info(
    node,
    score: float = None,
    source: str = None,
    aliases: list[AliasInfo] = None,
    session=None,
    world_id: str = "",
    novel_id: str = "",
) -> EntityInfo:
    """Build one ``EntityInfo`` value from a Neo4j entity node.

    Alias fallback reads are performed only when ``novel_id`` is present. A
    caller without tenant context therefore receives an entity projection
    without accidentally querying aliases from another novel.

    Args:
        node: Entity node or its property mapping, with fields such as ``uid``, ``name``, ``type`` and ``novel_id``; e.g. the 林越 node mapping ``{"uid": "uid-linye-01", "name": "林越", "type": "人物", "novel_id": "tcjbf"}``.
        score: Optional search score; e.g. ``score=0.75``.
        source: Optional search tier that produced the hit, such as ``"name"``, ``"alias"`` or ``"semantic"``.
        aliases: Preloaded alias projections, when available; e.g. ``aliases=[]``.
        session: Optional open Neo4j session used only when aliases or labels were not preloaded; the caller owns its transaction and lifetime.
        world_id: Storage-world identifier used for labels and properties; e.g. ``world_id="W0"``.
        novel_id: Novel scope used for alias and property reads; e.g. ``novel_id="tcjbf"``.

    Returns:

        The normalized ``EntityInfo`` projection.

    Example:
        ``result = _node_to_entity_info({"uid": "uid-linye-01", "name": "林越", "type": "人物", "novel_id": "tcjbf"}, source="name", world_id="W0", novel_id="tcjbf")``"""
    props = dict(node)
    uid = props.get("uid", "")

    if aliases is None and session and uid and novel_id:
        alias_result = session.run(
            "MATCH (:Entity {uid: $uid, novel_id: $novel_id})-[:HAS_ALIAS]->"
            "(a:Alias {novel_id: $novel_id}) RETURN a",
            uid=uid,
            novel_id=novel_id,
        )
        aliases = _nodes_to_alias_infos([dict(r["a"]) for r in alias_result])
    if aliases is None:
        aliases = []

    labels: list[dict] = []
    if session and uid and world_id:
        labels = get_active_labels(session, uid=uid, world_id=world_id)

    return EntityInfo(
        uid=uid,
        name=props.get("name", ""),
        type=props.get("type", ""),
        aliases=aliases,
        active_labels=[label["name"] for label in labels],
        current_properties=_current_slot_values(
            session, uid, world_id, novel_id=novel_id
        ),
        valid_from=display_chapter(props.get("valid_from", "")),
        valid_until=display_chapter(props.get("valid_until", "")),
        story_from=props.get("story_from") or 0,
        story_until=props.get("story_until") or "",
        summary=props.get("summary", ""),
        match_score=score,
        match_source=source,
    )
