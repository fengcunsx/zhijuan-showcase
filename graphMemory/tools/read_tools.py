from collections import defaultdict
from dataclasses import dataclass
from typing import Generic, TypeVar, cast

from neo4j import Query, Session

from graphMemory.middleware.entity_matcher import _node_to_entity_info
from graphMemory.middleware.fact_timeline import fact_metadata_at
from graphMemory.middleware.property_manager import resolve_property_slot
from graphMemory.middleware.property_timeline import (
    add_property_projection, compact_property_projection, project_property_history,
)
from graphMemory.models.dataclasses import EntityInfo, FactInfo, TimelineEvent
from graphMemory.utils.helpers import (
    chapter_profile_value,
    display_chapter,
    normalize_chapter,
    parse_prop,
    rank_snapshot_predicate,
)
from graphMemory.scope import validate_scope_id


def _build_temporal_filters(
    chapter=None,
    anchor_rank=None,
    prefix="r",
    *,
    snapshot_at_rank: bool = False,
    reveal_at_is_list: bool = True,
):
    """Build narrative-time and story-time predicates plus their Cypher parameters.

Args:
    chapter: Optional reveal-chapter boundary, such as ``"ch.00012"``; when absent, filter by the stored ``is_valid`` flag unless a rank snapshot is requested.
    anchor_rank: Optional story-rank snapshot boundary; when present, include rows whose interval contains this rank.
    prefix: Cypher variable alias for the temporal row, usually ``"r"`` for relations or ``"e"`` for an edge-bound path.
    snapshot_at_rank: Whether the requested rank is a historical snapshot. With no chapter, an open rank interval requires current validity.
    reveal_at_is_list: Whether ``revealed_at`` is stored as a list (facts) or
        a scalar chapter (derived label edges).

Returns:
    tuple[str, str, dict[str, str | int]]: Narrative-validity clause, story-interval clause, and only the bound ``chapter``/``anchor_rank`` parameters used by those clauses.

Example:
    ``_build_temporal_filters("ch.00012", 12_000_000, "e", snapshot_at_rank=True)``
    returns clauses comparing ``e.valid_from`` to ``$chapter`` and
    ``e.story_from`` to ``$anchor_rank``.  With both boundaries present, the
    chapter clause establishes what the narrator knows and the rank predicate
    selects the story state inside that known slice.  A rank-only snapshot
    retains the stricter current-validity guard for open intervals."""
    extra = {}
    valid_clause = ""
    if chapter is not None:
        end_operator = ">=" if anchor_rank is not None and snapshot_at_rank else ">"
        reveal_clause = (
            f"(coalesce({prefix}.revealed_at, []) = [] OR "
            f"any(reveal IN {prefix}.revealed_at WHERE reveal <> '' AND reveal <= $chapter))"
            if reveal_at_is_list
            else f"(coalesce({prefix}.revealed_at, '') = '' OR {prefix}.revealed_at <= $chapter)"
        )
        if anchor_rank is not None and snapshot_at_rank:
            # In a combined read, chapter is a knowledge cutoff.  A later
            # chapter may still inspect an earlier story rank, so a known
            # narrative end never removes the historical row by itself; the
            # rank predicate below decides whether that row held then.
            valid_clause = (
                f" AND {prefix}.valid_from <= $chapter AND {reveal_clause}"
            )
        else:
            valid_clause = (
                f" AND {prefix}.valid_from <= $chapter AND "
                f"((coalesce({prefix}.valid_until, '') = '' AND {prefix}.is_valid = true) OR "
                f"coalesce({prefix}.valid_until, '') {end_operator} $chapter) "
                f"AND {reveal_clause}"
            )
        extra["chapter"] = chapter
    elif not snapshot_at_rank or anchor_rank is None:
        valid_clause = f" AND {prefix}.is_valid = true"

    if anchor_rank is not None:
        if snapshot_at_rank:
            predicate = rank_snapshot_predicate(
                prefix,
                require_active_when_open=chapter is None,
                allow_unrevealed_story_end=chapter is not None,
            )
            story_clause = f" AND {predicate}"
        else:
            story_clause = f" AND {prefix}.story_from <= $anchor_rank AND ({prefix}.story_until = '' OR toInteger({prefix}.story_until) > $anchor_rank)"
        extra["anchor_rank"] = anchor_rank
    else:
        story_clause = ""

    return valid_clause, story_clause, extra


def _visible_temporal_end(
    valid_until: str | None,
    story_until,
    chapter: str | None,
) -> tuple[str, int | str]:
    """Project an interval end only when its narrative reveal is known.

    A relationship may already have a story-rank end while the chapter that
    reveals that end is still in the future.  Returning the endpoint early
    leaks future plot state, so the two end coordinates are masked together.
    """
    valid_until = valid_until or ""
    if (
        chapter
        and valid_until
        and normalize_chapter(valid_until) > normalize_chapter(chapter)
    ):
        return "", ""
    return display_chapter(valid_until), story_until or ""


def _visible_temporal_validity(
    stored_is_valid: bool | None,
    *,
    chapter: str | None,
    anchor_rank: int | None,
) -> bool:
    """Project validity at a requested snapshot instead of leaking current state.

    ``is_valid`` is the graph's present-day mutation flag, not the answer to a
    historical query.  A chapter or story-rank read has already selected an
    interval that exists at that point, so an edge/property/label that is now
    closed is still valid in that projection.  Only an unqualified current
    read should expose the stored flag.
    """
    if chapter is not None or anchor_rank is not None:
        return True
    return bool(stored_is_valid) if stored_is_valid is not None else True


def _resolve_entity(
    session: Session,
    uid: str = None,
    name: str = None,
    *,
    novel_id: str,
) -> dict:
    """Resolve an entity by UID within an explicit novel scope.

    The UID is checked against ``novel_id`` before any projection is returned.
    Name-only resolution remains deliberately unsupported; callers should use
    the scoped ``MemoryReader.search`` flow first.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        uid: Entity UID to resolve; e.g. ``uid="uid-linye-01"``.
        name: Optional name to verify against the resolved UID; e.g. ``name="林越"``.
        novel_id: Novel that owns the entity; e.g. ``novel_id="tcjbf"``.

    Returns:

        The matching Neo4j entity properties as a dictionary.

    Raises:
        ValueError: If the scope is invalid, the UID is absent, the supplied
        name does not match, or neither ``uid`` nor ``name`` is provided.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = _resolve_entity(session=neo4j_session, uid="uid-linye-01", name="林越", novel_id="tcjbf")"""
    if uid:
        validate_scope_id(novel_id, field="novel_id")
        result = session.run(
            "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) RETURN n",
            uid=uid,
            novel_id=novel_id,
        )
        record = result.single()
        if not record:
            raise ValueError(f"Entity not found by uid: {uid}")
        node = dict(record["n"])
        if name and node.get("name") != name:
            raise ValueError(
                f"UID-Name mismatch: uid={uid} resolves to '{node.get('name')}', "
                f"but name '{name}' was provided"
            )
        return node

    if name:
        raise ValueError(
            f"Resolving by name alone is not supported. "
            f"Use MemoryReader.search to look up the uid for '{name}' first."
        )

    raise ValueError("Either uid or name must be provided")


def get_entity_by_uid(session: Session, uid: str, *, novel_id: str) -> EntityInfo:
    """Return entity information by UID inside one novel scope.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        uid: Entity UID to load; e.g. ``uid="uid-linye-01"``.
        novel_id: Novel that owns the entity; e.g. ``novel_id="tcjbf"``.

    Returns:

        A projected ``EntityInfo`` value for the scoped entity.

    Raises:
        ValueError: If ``uid`` is not present in ``novel_id``.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = get_entity_by_uid(session=neo4j_session, uid="uid-linye-01", novel_id="tcjbf")"""
    validate_scope_id(novel_id, field="novel_id")
    result = session.run(
        "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) RETURN n",
        uid=uid,
        novel_id=novel_id,
    )
    record = result.single()
    if not record:
        raise ValueError(f"Entity not found by uid: {uid}")
    info = _node_to_entity_info(record["n"], session=session, novel_id=novel_id)
    # Keep dated profile arrays on the read value as private projection data.
    # ``EntityInfo`` remains backward-compatible while snapshot readers avoid a
    # second entity query solely to mask a future name or summary.
    node_props = dict(record["n"])
    setattr(info, "_profile_names", list(node_props.get("profile_names") or []))
    setattr(info, "_profile_summaries", list(node_props.get("profile_summaries") or []))
    setattr(
        info,
        "_has_profile_history",
        "profile_names" in node_props or "profile_summaries" in node_props,
    )
    return info


def get_property_history(
    session: Session,
    entity_uid: str,
    world_id: str,
    *,
    novel_id: str,
    property_uid: str = "",
    key: str = "",
) -> dict:
    """Return full histories as stable property slots.

    Filtering by name uses the same exact canonical/active-alias resolver as the
    write path.  Ambiguity is returned explicitly instead of selecting a slot.

    Args:
        session: Caller-owned Neo4j session used for the scoped read; no commit or close is performed here.
        entity_uid: UID of the entity whose persistent property slots are being inspected.
        world_id: Storage-world ID whose property versions are returned.
        novel_id: Owning novel scope.
        property_uid: Optional exact property-slot UID; takes precedence over name resolution.
        key: Optional canonical key or active alias; ambiguity is reported rather than choosing a slot.

    Returns:

        A dictionary with ``entity_uid``, ``world_id``, ``properties`` and optional resolution metadata; each property entry contains its stable slot identity and ordered version history.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = get_property_history(session=neo4j_session, entity_uid="uid-linye-01", world_id="W0", novel_id="tcjbf", property_uid="prop-uid-linye-mood", key="mood")"""
    node = _resolve_entity(session, uid=entity_uid, novel_id=novel_id)
    if property_uid or key:
        resolved = resolve_property_slot(
            session,
            entity_uid,
            novel_id=novel_id,
            world_id=world_id,
            property_uid=property_uid,
            key=key,
        )
        if resolved["status"] != "resolved":
            return {
                "status": resolved["status"],
                "entity": {"uid": node["uid"], "name": node["name"], "type": node["type"]},
                "properties": [],
                "candidates": resolved.get("candidates", []),
            }
        property_uid = resolved["slot"]["property_uid"]

    uid_filter = "AND h.property_uid = $property_uid" if property_uid else ""
    result = session.run(
        "MATCH (n:Entity {uid: $uid})-[:HAS_HISTORY]->(h:PropHistory) "
        "WHERE h.novel_id = $novel_id AND h.entity_uid = $uid "
        f"AND h.world_id = $world_id {uid_filter} "
        "RETURN h ORDER BY h.canonical_key, h.property_uid",
        uid=entity_uid,
        novel_id=novel_id,
        world_id=world_id,
        property_uid=property_uid,
    )

    properties = []
    for record in result:
        h = dict(record["h"])
        versions = project_property_history(h)
        if versions:
            properties.append({
                "property_uid": h.get("property_uid", ""),
                "canonical_key": h.get("canonical_key", ""),
                "active_aliases": list(h.get("active_aliases") or []),
                "deprecated_aliases": list(h.get("deprecated_aliases") or []),
                "world_id": h.get("world_id", ""),
                "versions": versions,
            })

    return {
        "status": "ok",
        "entity": {"uid": node["uid"], "name": node["name"], "type": node["type"]},
        "properties": properties,
    }


def get_facts(
    session: Session,
    entity_uid: str = None,
    entity_name: str = None,
    relation: str = None,
    summary_mode: bool = False,
    limit: int = 50,
    *,
    novel_id: str,
    world_id: str,
    valid_only: bool = True,
    chapter: str | None = None,
    anchor_rank: int | None = None,
) -> list[FactInfo] | dict:
    """Query relationships for an entity with dual-axis temporal filtering.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        entity_uid: UID of the entity to inspect; e.g. ``entity_uid="uid-linye-01"``.
        entity_name: Deprecated name input; UID resolution is preferred; e.g. ``entity_name="林越"``.
        relation: Optional relationship type filter; e.g. ``relation="KNOWS"``.
        summary_mode: Whether to return the compact summary representation; e.g. ``summary_mode=True``.
        limit: Maximum number of relationships to return; e.g. ``limit=5``.
        novel_id: Novel that owns the entity and relationships; e.g. ``novel_id="tcjbf"``.
        world_id: Storage-world identifier used for filtering; e.g. ``world_id="W0"``.
        valid_only: Whether to exclude invalidated relationships; e.g. ``valid_only=True``.
        chapter: Narrative reveal boundary in normalized form, such as ``"ch.00012"``.
        anchor_rank: Story-internal rank for the point-in-time filter; e.g. ``anchor_rank=12000000``.

    Returns:

        A list of ``FactInfo`` values, or a summary dictionary when
        ``summary_mode`` is true.

    Raises:
        ValueError: If the novel scope or entity resolution is invalid.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = get_facts(session=neo4j_session, entity_uid="uid-linye-01", entity_name="林越", relation="KNOWS", summary_mode=True, limit=1, novel_id="tcjbf", world_id="W0", valid_only=True, chapter="ch.00012", anchor_rank=12000000)"""
    validate_scope_id(novel_id, field="novel_id")
    chapter = normalize_chapter(chapter) if chapter else None
    node = _resolve_entity(
        session, uid=entity_uid, name=entity_name, novel_id=novel_id
    )
    uid = node["uid"]

    rel_filter = "AND type(r) <> 'HAS_HISTORY' AND type(r) <> 'HAS_ALIAS' AND type(r) <> 'HAS_LABEL'"
    if relation:
        rel_filter += f" AND type(r) = '{relation}'"
    rel_filter += " AND r.world_id = $world_id AND r.novel_id = $novel_id AND m.novel_id = $novel_id"

    if chapter is None and not valid_only:
        valid_clause = ""
        story_clause, temporal_params = _build_temporal_filters(None, anchor_rank)[1:]
    else:
        valid_clause, story_clause, temporal_params = _build_temporal_filters(
            chapter,
            anchor_rank,
            snapshot_at_rank=True,
        )

    params = {
        "uid": uid,
        "limit": limit,
        "novel_id": novel_id,
        "world_id": world_id,
        **temporal_params,
    }

    result = session.run(
        f"""
        MATCH (n:Entity {{uid: $uid, novel_id: $novel_id}})-[r]->(m:Entity)
        WHERE 1=1 {rel_filter}{valid_clause}{story_clause}
        RETURN 'outgoing' AS direction, type(r) AS relation, r.uid AS uid,
               r.role AS role, r.description AS description,
               r.fact_metadata_history AS history,
               r.valid_from AS valid_from, r.valid_until AS valid_until, r.is_valid AS is_valid,
               r.world_id AS world_id, r.story_from AS story_from, r.story_until AS story_until,
               r.revealed_at AS revealed_at, r.event_uid AS event_uid,
               m.uid AS target_uid, m.name AS target_name
        UNION
        MATCH (m:Entity)-[r]->(n:Entity {{uid: $uid, novel_id: $novel_id}})
        WHERE 1=1 {rel_filter}{valid_clause}{story_clause}
        RETURN 'incoming' AS direction, type(r) AS relation, r.uid AS uid,
               r.role AS role, r.description AS description,
               r.fact_metadata_history AS history,
               r.valid_from AS valid_from, r.valid_until AS valid_until, r.is_valid AS is_valid,
               r.world_id AS world_id, r.story_from AS story_from, r.story_until AS story_until,
               r.revealed_at AS revealed_at, r.event_uid AS event_uid,
               m.uid AS target_uid, m.name AS target_name
        LIMIT $limit
        """,
        **params,
    )

    records = list(result)

    if summary_mode:
        summary: dict[str, dict] = {}
        for r in records:
            data = dict(r)
            rel = data["relation"]
            if rel not in summary:
                summary[rel] = {"count": 0, "targets": []}
            summary[rel]["count"] += 1
            summary[rel]["targets"].append(data["target_name"])
        return summary

    facts = []
    for r in records:
        data = dict(r)
        visible_valid_until, visible_story_until = _visible_temporal_end(
            data.get("valid_until"), data.get("story_until"), chapter
        )
        revealed_at = [
            display_chapter(ch)
            for ch in (data.get("revealed_at") or [])
            if not chapter or (ch and normalize_chapter(ch) <= normalize_chapter(chapter))
        ]
        role, description = fact_metadata_at(
            data.get("history"), chapter=chapter, role=data["role"], description=data["description"],
        )
        facts.append(FactInfo(
            uid=data["uid"],
            direction=data["direction"],
            relation=data["relation"],
            role=role,
            description=description,
            source={"uid": uid, "name": node["name"]},
            target={"uid": data["target_uid"], "name": data["target_name"]},
            valid_from=display_chapter(data["valid_from"] or ""),
            valid_until=visible_valid_until,
            is_valid=_visible_temporal_validity(
                data.get("is_valid"), chapter=chapter, anchor_rank=anchor_rank,
            ),
            world_id=data.get("world_id") or "",
            story_from=data.get("story_from") or 0,
            story_until=visible_story_until,
            revealed_at=revealed_at,
            event_uid=data.get("event_uid") or "",
        ))
    return facts


def get_related(
    session: Session,
    entity_uid: str = None,
    entity_name: str = None,
    hops: int = 2,
    relation_filter: list[str] = None,
    max_results: int = 50,
    *,
    novel_id: str,
    world_id: str,
    chapter: str = None,
    anchor_rank: int = None,
) -> list[dict]:
    """BFS exploration from an entity with dual-axis temporal filtering.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        entity_uid: UID of the starting entity; e.g. ``entity_uid="uid-linye-01"``.
        entity_name: Deprecated name input; UID resolution is preferred; e.g. ``entity_name="林越"``.
        hops: Maximum graph traversal depth; e.g. ``hops=12``.
        relation_filter: Optional relationship type allowlist; e.g. ``relation_filter=["KNOWS", "LOCATED_IN"]``.
        max_results: Maximum number of related entities to return; e.g. ``max_results=12``.
        novel_id: Novel that owns the traversal; e.g. ``novel_id="tcjbf"``.
        world_id: Storage-world identifier used for filtering; e.g. ``world_id="W0"``.
        chapter: Narrative chapter filter; e.g. ``chapter="ch.00012"``.
        anchor_rank: Story-internal rank for point-in-time filtering; e.g. ``anchor_rank=12000000``.

    Returns:

        Related-entity dictionaries ordered by traversal result order.

    Raises:
        ValueError: If the novel scope or starting entity is invalid.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = get_related(session=neo4j_session, entity_uid="uid-linye-01", entity_name="林越", hops=1, relation_filter=["KNOWS", "LOCATED_IN"], max_results=1, novel_id="tcjbf", world_id="W0", chapter="ch.00012", anchor_rank=12000000)"""
    validate_scope_id(novel_id, field="novel_id")
    chapter = normalize_chapter(chapter) if chapter else None
    node = _resolve_entity(
        session, uid=entity_uid, name=entity_name, novel_id=novel_id
    )
    uid = node["uid"]

    valid_clause, story_clause, temporal_params = _build_temporal_filters(
        chapter,
        anchor_rank,
        snapshot_at_rank=anchor_rank is not None,
    )

    cypher = f"""
        MATCH path = (n:Entity {{uid: $uid}})-[*1..{hops}]-(m:Entity)
        WHERE ALL(node IN nodes(path) WHERE node.novel_id = $novel_id)
          AND ALL(r IN relationships(path) WHERE type(r) <> 'HAS_HISTORY' AND type(r) <> 'HAS_ALIAS' AND type(r) <> 'HAS_LABEL'{valid_clause}{story_clause} AND r.world_id = $world_id AND r.novel_id = $novel_id)
    """
    if relation_filter:
        rel_list = '["' + '","'.join(relation_filter) + '"]'
        cypher += f" AND ALL(r IN relationships(path) WHERE type(r) IN {rel_list})"

    label_valid_clause, label_story_clause, label_temporal_params = _build_temporal_filters(
        chapter,
        anchor_rank,
        snapshot_at_rank=anchor_rank is not None,
        reveal_at_is_list=False,
    )
    temporal_params.update(label_temporal_params)
    cypher += (
        " RETURN DISTINCT m, "
        " [r IN relationships(path) | type(r)] AS rel_path, "
        " [n IN nodes(path) | n.name] AS node_path, "
        " [n IN nodes(path) | n.uid] AS node_uids, "
        " [r IN relationships(path) | {source_uid: startNode(r).uid, target_uid: endNode(r).uid, relation: type(r), role: coalesce(r.role, ''), description: coalesce(r.description, ''), history: r.fact_metadata_history, story_from: coalesce(r.story_from, 0), story_until: coalesce(r.story_until, ''), valid_from: coalesce(r.valid_from, ''), valid_until: coalesce(r.valid_until, '')}] AS edge_details "
        " LIMIT $limit"
    )

    params = {
        "uid": uid,
        "limit": max_results,
        "novel_id": novel_id,
        "world_id": world_id,
        **temporal_params,
    }

    result = session.run(cypher, **params)
    records = list(result)

    # Batch query labels for all result entities
    labels_by_uid: dict[str, list[str]] = {}
    if records:
        result_uids = [dict(r)["m"].get("uid", "") for r in records]
        result_uids = [u for u in result_uids if u]
        if result_uids:
            label_result = session.run(
                f"""
                MATCH (n:Entity)-[r:HAS_LABEL {{action: 'add'}}]->(l:Label)
                WHERE n.uid IN $uids AND n.novel_id = $novel_id
                  AND r.world_id = $world_id AND l.novel_id = $novel_id{label_valid_clause}{label_story_clause}
                RETURN n.uid AS uid, collect(DISTINCT l.name) AS labels
                """,
                uids=result_uids, novel_id=novel_id, world_id=world_id,
                **temporal_params,
            )
            for lr in label_result:
                labels_by_uid[lr["uid"]] = lr["labels"] or []

    results = []
    for r in records:
        data = dict(r)
        m_node = data["m"]
        m_uid = m_node.get("uid", "")
        edge_details = []
        for edge in data.get("edge_details", []):
            edge = dict(edge)
            uids = data.get("node_uids") or ()
            if edge.get("source_uid") and len(uids) > len(edge_details):
                edge["direction"] = "outgoing" if edge["source_uid"] == uids[len(edge_details)] else "incoming"
            edge["role"], edge["description"] = fact_metadata_at(
                edge.pop("history", None), chapter=chapter,
                role=edge["role"], description=edge["description"],
            )
            visible_valid_until, visible_story_until = _visible_temporal_end(
                edge.get("valid_until"), edge.get("story_until"), chapter,
            )
            edge_details.append({
                **edge,
                "valid_until": visible_valid_until,
                "story_until": visible_story_until,
            })
        results.append({
            "entity": {
                "uid": m_uid,
                "name": m_node.get("name", ""),
                "type": m_node.get("type", ""),
                "labels_active": labels_by_uid.get(m_uid, []),
                "summary": m_node.get("summary", ""),
            },
            "rel_path": data["rel_path"],
            "node_path": data.get("node_path", []),
            # UIDs are an internal projection seam used by MemoryReader to
            # resolve chapter-dated names.  The public explore shape remains
            # unchanged and does not expose this list.
            "node_uids": data.get("node_uids", []),
            "edge_details": edge_details,
            "distance": len(data["rel_path"]),
        })
    return results


def get_paths(
    session: Session,
    entity_a_uid: str = None,
    entity_a_name: str = None,
    entity_b_uid: str = None,
    entity_b_name: str = None,
    max_hops: int = 3,
    max_paths: int = 5,
    *,
    novel_id: str,
    world_id: str,
    chapter: str = None,
    anchor_rank: int = None,
) -> list[dict]:
    """Find shortest paths between two entities with dual-axis temporal filtering.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        entity_a_uid: UID of the first endpoint; e.g. ``entity_a_uid="uid-linye-01"``.
        entity_a_name: Deprecated name input for the first endpoint; e.g. ``entity_a_name="林越"``.
        entity_b_uid: UID of the second endpoint; e.g. ``entity_b_uid="uid-fangyuan-02"``.
        entity_b_name: Deprecated name input for the second endpoint; e.g. ``entity_b_name="方源"``.
        max_hops: Maximum path length to search; e.g. ``max_hops=12``.
        max_paths: Maximum number of shortest paths to return; e.g. ``max_paths=12``.
        novel_id: Novel that owns both endpoints and all traversed nodes; e.g. ``novel_id="tcjbf"``.
        world_id: Storage-world identifier used for filtering; e.g. ``world_id="W0"``.
        chapter: Narrative chapter filter; e.g. ``chapter="ch.00012"``.
        anchor_rank: Story-internal rank for point-in-time filtering; e.g. ``anchor_rank=12000000``.

    Returns:

        Path dictionaries containing nodes, relationships, and path length.

    Raises:
        ValueError: If the scope or either endpoint is invalid.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = get_paths(session=neo4j_session, entity_a_uid="uid-linye-01", entity_a_name="林越", entity_b_uid="uid-fangyuan-02", entity_b_name="方源", max_hops=1, max_paths=1, novel_id="tcjbf", world_id="W0", chapter="ch.00012", anchor_rank=12000000)"""
    validate_scope_id(novel_id, field="novel_id")
    chapter = normalize_chapter(chapter) if chapter else None
    node_a = _resolve_entity(
        session, uid=entity_a_uid, name=entity_a_name, novel_id=novel_id
    )
    node_b = _resolve_entity(
        session, uid=entity_b_uid, name=entity_b_name, novel_id=novel_id
    )

    valid_clause, story_clause, temporal_params = _build_temporal_filters(
        chapter,
        anchor_rank,
        snapshot_at_rank=anchor_rank is not None,
    )

    params = {
        "uid_a": node_a["uid"],
        "uid_b": node_b["uid"],
        "max_paths": max_paths,
        "novel_id": novel_id,
        "world_id": world_id,
        **temporal_params,
    }

    result = session.run(
        f"""
        MATCH path = allShortestPaths(
            (a:Entity {{uid: $uid_a, novel_id: $novel_id}})-[*..{max_hops}]-(b:Entity {{uid: $uid_b, novel_id: $novel_id}})
        )
        WHERE ALL(node IN nodes(path) WHERE node.novel_id = $novel_id)
          AND ALL(r IN relationships(path) WHERE type(r) <> 'HAS_HISTORY' AND type(r) <> 'HAS_ALIAS' AND type(r) <> 'HAS_LABEL' AND r.world_id = $world_id AND r.novel_id = $novel_id{valid_clause}{story_clause})
        RETURN path LIMIT $max_paths
        """,
        **params,
    )

    paths = []
    for record in result:
        path = record["path"]
        nodes = []
        rels = []
        for node in path.nodes:
            nodes.append({"uid": node.get("uid"), "name": node.get("name"), "type": node.get("type")})
        for rel in path.relationships:
            visible_valid_until, visible_story_until = _visible_temporal_end(
                rel.get("valid_until"), rel.get("story_until"), chapter,
            )
            rels.append({
                "direction": "outgoing" if rel.start_node == path.nodes[len(rels)] else "incoming",
                "source_uid": rel.start_node.get("uid"), "target_uid": rel.end_node.get("uid"),
                "relation": type(rel).__name__,
                "role": rel.get("role", ""),
                "description": rel.get("description", ""),
                "story_from": rel.get("story_from") or 0,
                "story_until": visible_story_until,
                "valid_from": rel.get("valid_from") or "",
                "valid_until": visible_valid_until,
            })
        paths.append({"nodes": nodes, "relationships": rels, "length": len(rels)})

    return paths


def _property_history_events(
    history: dict,
    *,
    property_uid: str,
    key: str,
    world_id: str = "",
    include_transitions: bool,
) -> list[TimelineEvent]:
    """Project versioned property history into timeline events.

    Args:
        history: Property-history node projection containing version arrays; e.g. ``history={}``.
        property_uid: Stable property-slot UID represented by the history; e.g. ``property_uid="prop-uid-linye-mood"``.
        key: Canonical property name displayed in event details; e.g. ``key="林越"``.
        world_id: Optional world identifier attached to each event; e.g. ``world_id="W0"``.
        include_transitions: Whether updates expose explicit ``from``/``to``
        values instead of the compact all-properties ``value`` detail.

    Returns:

        Timeline events in property-version order.

    Example:
        ``result = _property_history_events(history={}, property_uid="prop-uid-linye-mood", key="mood", world_id="W0", include_transitions=True)``"""
    events: list[TimelineEvent] = []
    versions = project_property_history(history)
    for version_position, prop in enumerate(versions):
        version_index = prop["version"]
        event_type = "prop_set" if version_position == 0 else "prop_updated"
        detail = {"property_uid": property_uid, "key": key}
        if include_transitions and event_type == "prop_updated":
            previous = versions[version_position - 1]
            detail["from"] = previous["values"]
            detail["to"] = prop["values"]
        else:
            detail["value"] = prop["values"]
        events.append(
            TimelineEvent(
                time=prop["reveal_at"] or "",
                event_type=event_type,
                detail=detail,
                story_from=prop["story_from"],
                world_id=world_id or prop.get("world_id", ""),
            )
        )
        successor = versions[version_position + 1] if version_position + 1 < len(versions) else None
        replaced = (
            successor is not None
            and prop.get("story_until") == successor["story_from"]
            and prop.get("end_reveal_mode") != "explicit_end"
        )
        if prop.get("story_until") != "" and not replaced:
            events.append(
                TimelineEvent(
                    time=prop.get("end_revealed_at", "") or "",
                    event_type="prop_invalidated",
                    detail={
                        "property_uid": property_uid,
                        "key": key,
                        "value": prop["values"],
                        "story_until": prop["story_until"],
                        "version": version_index,
                        "version_uid": prop.get("version_uid", ""),
                    },
                    story_from=prop["story_until"],
                    world_id=world_id or prop.get("world_id", ""),
                )
            )
    return events


def _filtered_property_timeline(
    session: Session,
    uid: str,
    *,
    novel_id: str,
    world_id: str,
    property_uid: str,
    prop_key: str | None,
) -> list[TimelineEvent]:
    """Load one resolved property slot's detailed version timeline.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        uid: Entity UID that owns the property slot; e.g. ``uid="uid-linye-01"``.
        novel_id: Novel scope for the entity and slot; e.g. ``novel_id="tcjbf"``.
        world_id: Local world scope for the slot; e.g. ``world_id="W0"``.
        property_uid: Optional explicit stable property-slot UID; e.g. ``property_uid="prop-uid-linye-mood"``.
        prop_key: Optional canonical name or active alias; e.g. ``prop_key="mood"``.

    Returns:

        Detailed property events, or an empty list when the slot is unresolved.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = _filtered_property_timeline(session=neo4j_session, uid="uid-linye-01", novel_id="tcjbf", world_id="W0", property_uid="prop-uid-linye-mood", prop_key="mood")"""
    resolved = resolve_property_slot(
        session,
        uid,
        novel_id=novel_id,
        world_id=world_id,
        property_uid=property_uid,
        key=prop_key or "",
    )
    if resolved["status"] != "resolved":
        return []
    slot = resolved["slot"]
    resolved_uid = slot["property_uid"]
    record = session.run(
        "MATCH (h:PropHistory {property_uid: $property_uid, "
        "novel_id: $novel_id}) RETURN h",
        property_uid=resolved_uid,
        novel_id=novel_id,
    ).single()
    if not record:
        return []
    return _property_history_events(
        dict(record["h"]),
        property_uid=resolved_uid,
        key=slot["canonical_key"],
        include_transitions=True,
    )


def _all_property_timeline(
    session: Session,
    uid: str,
    *,
    novel_id: str,
    world_id: str,
) -> list[TimelineEvent]:
    """Load every property-slot history for one entity and world.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        uid: Entity UID whose histories are loaded; e.g. ``uid="uid-linye-01"``.
        novel_id: Novel scope for the entity and histories; e.g. ``novel_id="tcjbf"``.
        world_id: Local world scope for the histories; e.g. ``world_id="W0"``.

    Returns:

        Compact property timeline events from all matching slots.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = _all_property_timeline(session=neo4j_session, uid="uid-linye-01", novel_id="tcjbf", world_id="W0")"""
    records = session.run(
        "MATCH (n:Entity {uid: $uid})-[:HAS_HISTORY]->(h:PropHistory) "
        "WHERE n.novel_id = $novel_id AND h.novel_id = $novel_id "
        "AND h.world_id = $world_id "
        "RETURN h, h.property_uid AS property_uid, h.canonical_key AS key, "
        "h.world_id AS world_id",
        uid=uid,
        novel_id=novel_id,
        world_id=world_id,
    )
    events: list[TimelineEvent] = []
    for record in records:
        events.extend(
            _property_history_events(
                dict(record["h"]),
                property_uid=record["property_uid"],
                key=record["key"],
                world_id=record.get("world_id") or "",
                include_transitions=False,
            )
        )
    return events


def _timeline_story_rank(value) -> int | str:
    """Normalize a stored timeline rank while retaining an open-end sentinel.

    Args:
        value: Neo4j story-rank value. Starts are normally integers while
            exclusive ends are commonly stored as decimal strings; an empty
            value means that the interval has no end.

    Returns:
        The rank as an integer when it is known, or ``""`` when the bound is
        open/missing. Timeline payloads use the integer form for ordering.

    Example:
        ``_timeline_story_rank("000000000000090")`` returns ``90`` and
        ``_timeline_story_rank("")`` returns ``""``.
    """
    if value in (None, ""):
        return ""
    return int(value)


_LABEL_SUPPORT_QUERY = """
    MATCH (n:Entity {uid: $uid, novel_id: $novel_id})-[r:HAS_LABEL]->(l:Label)
    WHERE l.novel_id = $novel_id AND r.world_id = $world_id
    RETURN l.name AS name, r.action AS action, r.story_from AS sr,
           r.story_until AS su, r.valid_from AS vf, r.valid_until AS vu,
           r.is_valid AS is_valid
"""


@dataclass(frozen=True)
class _LabelSupport:
    """One label source with independently recorded story and chapter bounds."""

    name: str
    story_from: int | None
    story_until: int | None
    valid_from: str
    valid_until: str
    is_valid: bool
    action: str


_LabelBound = TypeVar("_LabelBound", int, str)


@dataclass(frozen=True)
class _LabelSpan(Generic[_LabelBound]):
    """One continuous label interval on a chosen axis and its boundary sources."""

    start: _LabelBound
    end: _LabelBound | None
    first: _LabelSupport
    last: _LabelSupport


@dataclass(frozen=True)
class _LabelChange:
    """One projected opening or closing of a label's union of supports."""

    action: str
    rank: int | None
    chapter: str
    first: _LabelSupport
    name: str


def _label_supports(records) -> list[_LabelSupport]:
    """Read support rows once and treat absent or malformed ranks as unknown."""
    def story_rank(value) -> int | None:
        try:
            rank = _timeline_story_rank(value)
        except (TypeError, ValueError):
            return None
        return rank if isinstance(rank, int) and rank >= 0 else None

    supports = []
    for row in records:
        supports.append(_LabelSupport(
            name=row["name"],
            story_from=story_rank(row.get("sr")),
            story_until=story_rank(row.get("su")),
            valid_from=row.get("vf") or "",
            valid_until=row.get("vu") or "",
            is_valid=row.get("is_valid") is not False,
            action=row.get("action") or "add",
        ))
    return supports


def _merge_label_spans(spans: list[_LabelSpan[_LabelBound]]) -> list[_LabelSpan[_LabelBound]]:
    """Union overlapping and touching half-open spans on a single time axis."""
    merged: list[_LabelSpan[_LabelBound]] = []
    for span in sorted(spans, key=lambda s: (s.start, s.first.valid_from, s.first.valid_until)):
        if span.end is not None and span.end <= span.start:
            continue
        if not merged:
            merged.append(span)
            continue
        previous = merged[-1]
        if previous.end is None:
            continue
        if span.start > previous.end:
            merged.append(span)
        elif span.end is None or span.end > previous.end:
            merged[-1] = _LabelSpan(previous.start, span.end, previous.first, span.last)
    return merged


def _story_label_changes(
    supports: list[_LabelSupport], *, chapter: str | None = None,
) -> list[_LabelChange]:
    """Project label changes on the story axis before clipping a rank window.

    At a chapter cutoff, only revealed starts contribute. Ends revealed later
    leave their supports open for this projection.
    """
    by_name: dict[str, list[_LabelSpan[int]]] = defaultdict(list)
    for support in supports:
        if support.action != "add" or support.story_from is None:
            continue
        end = support.story_until
        if chapter is not None:
            if not support.valid_from or support.valid_from > chapter:
                continue
            if not support.valid_until or support.valid_until > chapter:
                end = None
        if end is None and not support.is_valid:
            end_is_unprovable = (
                support.story_until is None and not support.valid_until
            )
            end_was_revealed = (
                chapter is None
                or bool(support.valid_until and support.valid_until <= chapter)
            )
            if end_is_unprovable or end_was_revealed:
                continue
        by_name[support.name].append(_LabelSpan(support.story_from, end, support, support))

    changes = []
    for name, spans in by_name.items():
        for span in _merge_label_spans(spans):
            changes.append(_LabelChange(
                "add", span.start, span.first.valid_from, span.first, name,
            ))
            if span.end is not None:
                changes.append(_LabelChange(
                    "remove", span.end, span.last.valid_until, span.first, name,
                ))
    return changes


def _chapter_only_label_changes(supports: list[_LabelSupport]) -> list[_LabelChange]:
    """Project trace entries whose source could not form a story interval."""
    by_name: dict[str, list[_LabelSpan[str]]] = defaultdict(list)
    changes = []
    for support in supports:
        if support.action != "add":
            changes.append(_LabelChange(
                "remove", support.story_from, support.valid_from, support, support.name,
            ))
        elif support.valid_from:
            by_name[support.name].append(_LabelSpan(
                support.valid_from, support.valid_until or None, support, support,
            ))

    for name, spans in by_name.items():
        for span in _merge_label_spans(spans):
            first, last = span.first, span.last
            if first.story_from is None or (not first.is_valid and first.story_until is None):
                changes.append(_LabelChange("add", first.story_from, first.valid_from, first, name))
            if span.end is not None and (last.story_until is None or last.story_from is None):
                changes.append(_LabelChange("remove", last.story_until, last.valid_until, first, name))
    return changes


def _label_timeline(
    session: Session,
    uid: str,
    *,
    novel_id: str,
    world_id: str,
) -> list[TimelineEvent]:
    """Read net label changes for one entity and world on the caller's session."""
    supports = _label_supports(session.run(
        _LABEL_SUPPORT_QUERY, uid=uid, novel_id=novel_id, world_id=world_id,
    ))
    return [
        TimelineEvent(
            time=display_chapter(change.chapter),
            event_type="label_added" if change.action == "add" else "label_invalidated",
            detail={"label": change.name},
            story_from=change.rank if change.rank is not None else 0,
            world_id=world_id,
        )
        for change in (*_story_label_changes(supports), *_chapter_only_label_changes(supports))
    ]


def _edge_timeline(
    session: Session,
    uid: str,
    *,
    novel_id: str,
    world_id: str,
) -> list[TimelineEvent]:
    """Load relation creation and invalidation history for an entity.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        uid: Entity UID whose incoming and outgoing edges are loaded; e.g. ``uid="uid-linye-01"``.
        novel_id: Novel scope for both relation endpoints and edges; e.g. ``novel_id="tcjbf"``.
        world_id: Local world scope for the edges; e.g. ``world_id="W0"``.

    Returns:

        Relation timeline events in database iteration order. Every fact has a
        ``fact_created`` occurrence, including ended facts; a recorded end adds
        a separate ``fact_invalidated`` occurrence at that end chapter/rank.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = _edge_timeline(session=neo4j_session, uid="uid-linye-01", novel_id="tcjbf", world_id="W0")"""
    world_filter = (
        " AND r.world_id = $world_id AND r.novel_id = $novel_id "
        "AND m.novel_id = $novel_id"
    )
    records = session.run(
        f"""
        MATCH (n:Entity {{uid: $uid}})-[r]->(m:Entity)
        WHERE type(r) <> 'HAS_HISTORY' AND type(r) <> 'HAS_ALIAS'
          AND type(r) <> 'HAS_LABEL'{world_filter}
        RETURN r, type(r) AS rel_type, m.name AS target_name,
               'outgoing' AS direction
        UNION
        MATCH (m:Entity)-[r]->(n:Entity {{uid: $uid}})
        WHERE type(r) <> 'HAS_HISTORY' AND type(r) <> 'HAS_ALIAS'
          AND type(r) <> 'HAS_LABEL'{world_filter}
        RETURN r, type(r) AS rel_type, m.name AS target_name,
               'incoming' AS direction
        """,
        uid=uid,
        novel_id=novel_id,
        world_id=world_id,
    )
    events: list[TimelineEvent] = []
    for record in records:
        relation = dict(record["r"])
        story_from = _timeline_story_rank(relation.get("story_from")) or 0
        story_until = _timeline_story_rank(relation.get("story_until"))
        role, description = fact_metadata_at(
            relation.get("fact_metadata_history"),
            chapter=relation.get("valid_from"),
            role=relation.get("role", ""), description=relation.get("description", ""),
        )
        detail = {
            "fact_uid": relation.get("uid", ""),
            "relation": record["rel_type"],
            "target": record["target_name"],
            "direction": record["direction"],
            "role": role,
            "description": description,
            "story_from": story_from,
            "story_until": story_until,
        }
        relation_world = relation.get("world_id") or ""
        # The start occurrence remains part of the historical trace after a
        # fact is closed. Its end, when recorded on either time axis, is a
        # distinct occurrence ordered by the actual end rank, even when the
        # validity flag was not changed by the same write.
        events.append(
            TimelineEvent(
                time=display_chapter(relation.get("valid_from", "")),
                event_type="fact_created",
                detail=detail,
                story_from=story_from,
                world_id=relation_world,
            )
        )
        if relation.get("valid_until") or relation.get("story_until"):
            end_role, end_description = fact_metadata_at(
                relation.get("fact_metadata_history"),
                chapter=relation.get("valid_until"),
                role=relation.get("role", ""), description=relation.get("description", ""),
            )
            events.append(
                TimelineEvent(
                    time=display_chapter(relation.get("valid_until", "")),
                    event_type="fact_invalidated",
                    detail={**detail, "role": end_role, "description": end_description},
                    story_from=story_until or 0,
                    world_id=relation_world,
                )
            )
    return events


def _timeline_payload(node: dict, events: list[TimelineEvent]) -> dict:
    """Sort timeline events and project the public response shape.

    Args:
        node: Resolved entity node projection; e.g. ``node={}``.
        events: Timeline events collected from property, label, and edge reads; e.g. ``events=[]``.

    Returns:

        Public entity and event mapping consumed by graph readers.

    Example:
        ``result = _timeline_payload(node={}, events=[])``"""
    events.sort(key=lambda event: event.story_from)
    return {
        "entity": {"name": node["name"], "uid": node["uid"]},
        "events": [
            {
                "time": event.time,
                "type": event.event_type,
                "detail": event.detail,
                "story_from": event.story_from,
            }
            for event in events
        ],
    }


def get_timeline(
    session: Session,
    entity_uid: str = None,
    entity_name: str = None,
    prop_key: str = None,
    property_uid: str = "",
    time_range: dict = None,
    *,
    world_id: str,
    novel_id: str,
) -> dict:
    """Get an entity's historical timeline within one novel and world.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        entity_uid: UID of the entity to inspect; e.g. ``entity_uid="uid-linye-01"``.
        entity_name: Deprecated name input; UID resolution is preferred; e.g. ``entity_name="林越"``.
        prop_key: Optional canonical property key to filter; e.g. ``prop_key="mood"``.
        property_uid: Optional stable property-slot UID to filter; e.g. ``property_uid="prop-uid-linye-mood"``.
        time_range: Optional narrative range mapping with inclusive ``start`` and ``end`` chapter keys; e.g. ``time_range={"start": "ch.00012", "end": "ch.00018"}``.
        world_id: Storage-world identifier used for filtering; e.g. ``world_id="W0"``.
        novel_id: Novel that owns the entity and property history; e.g. ``novel_id="tcjbf"``.

    Returns:

        A dictionary containing the entity projection and timeline events.

    Raises:
        ValueError: If the scope or entity resolution is invalid.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = get_timeline(session=neo4j_session, entity_uid="uid-linye-01", entity_name="林越", prop_key="mood", property_uid="prop-uid-linye-mood", time_range={}, world_id="W0", novel_id="tcjbf")"""
    validate_scope_id(novel_id, field="novel_id")
    node = _resolve_entity(
        session, uid=entity_uid, name=entity_name, novel_id=novel_id
    )
    uid = node["uid"]
    if prop_key or property_uid:
        events = _filtered_property_timeline(
            session,
            uid,
            novel_id=novel_id,
            world_id=world_id,
            property_uid=property_uid,
            prop_key=prop_key,
        )
    else:
        events = _all_property_timeline(
            session, uid, novel_id=novel_id, world_id=world_id
        )
        events.extend(
            _label_timeline(
                session, uid, novel_id=novel_id, world_id=world_id
            )
        )
        events.extend(
            _edge_timeline(
                session, uid, novel_id=novel_id, world_id=world_id
            )
        )
    return _timeline_payload(node, events)


def get_event(
    session: Session,
    uid: str = None,
    name: str = None,
    *,
    novel_id: str,
) -> EntityInfo:
    """Return a single event by UID inside one novel scope.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        uid: Event UID to load; e.g. ``uid="uid-linye-01"``.
        name: Event name; name resolution is delegated to ``MemoryReader.search``.
        novel_id: Novel that owns the event; e.g. ``novel_id="tcjbf"``.

    Returns:

        The event as an ``EntityInfo`` value.

    Raises:
        ValueError: If the event is missing, is not an event entity, or name
        lookup is requested through this low-level function.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = get_event(session=neo4j_session, uid="uid-linye-01", name="林越", novel_id="tcjbf")"""
    validate_scope_id(novel_id, field="novel_id")
    if uid:
        entity = _node_to_entity_info(
            _resolve_entity(session, uid=uid, novel_id=novel_id),
            session=session,
            novel_id=novel_id,
        )
        if entity.type != "事件":
            raise ValueError(f"Entity '{entity.name}' is not an event")
        return entity
    if name:
        raise ValueError(
            "Event lookup by name is not supported; use MemoryReader.search "
            "with novel_id first."
        )
    raise ValueError("Either uid or name must be provided")


def get_event_timeline(
    session: Session,
    event_uid: str = None,
    event_name: str = None,
    prop_key: str = None,
    time_range: dict = None,
    *,
    novel_id: str,
    world_id: str,
) -> dict:
    """Get the historical timeline for an event and its participants.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        event_uid: UID of the event to inspect; e.g. ``event_uid="uid-battle-12"``.
        event_name: Deprecated name input; UID resolution is preferred; e.g. ``event_name="青石巷交锋"``.
        prop_key: Optional canonical property key to filter; e.g. ``prop_key="mood"``.
        time_range: Optional narrative range mapping with inclusive ``start`` and ``end`` chapter keys; e.g. ``time_range={"start": "ch.00012", "end": "ch.00018"}``.
        novel_id: Novel that owns the event; e.g. ``novel_id="tcjbf"``.
        world_id: Storage-world identifier used for filtering; e.g. ``world_id="W0"``.

    Returns:

        A dictionary containing event timeline entries.

    Raises:
        ValueError: If the scope or event resolution is invalid.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = get_event_timeline(session=neo4j_session, event_uid="tcjbf", event_name="tcjbf", prop_key="mood", time_range={}, novel_id="tcjbf", world_id="W0")"""
    validate_scope_id(novel_id, field="novel_id")
    node = _resolve_entity(
        session, uid=event_uid, name=event_name, novel_id=novel_id
    )
    if node.get("type") != "事件":
        raise ValueError(f"Entity '{node.get('name')}' is not an event")
    return get_timeline(session, entity_uid=node["uid"], prop_key=prop_key,
                        time_range=time_range, world_id=world_id,
                        novel_id=novel_id)


def _execute_prepared_read_query(session: Session, query: str, params: dict):
    """Execute a prepared read query without changing its parameter mapping.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        query: Prepared Cypher text; e.g. ``query="旧钥匙"``.
        params: Bound values for the prepared Cypher query; e.g. ``params={"novel_id": "tcjbf", "world_id": "W0", "uid": "uid-linye-01"}``.

    Returns:

        The raw Neo4j result in database order.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = _execute_prepared_read_query(session=neo4j_session, query="旧钥匙", params={})"""
    return session.run(cast(Query, query), **params)


def _prepare_event_path_query(
    seed_uids: list[str],
    max_hops: int,
    norm_start: str,
    norm_end: str,
    low_cost: float,
    high_cost: float,
    world_edge_filter: str,
    temporal_filter: str,
    temporal_params: dict,
) -> tuple[list[list[str]], str, dict]:
    """Build the pairwise event-path Cypher and its original parameter mapping.

    Args:
        seed_uids: Deduplicated seed UIDs in caller order; e.g. ``seed_uids=["uid-linye-01", "uid-fangyuan-02"]``.
        max_hops: Requested maximum graph traversal depth; e.g. ``max_hops=12``.
        norm_start: Normalized inclusive window start; e.g. ``norm_start="林越"``.
        norm_end: Normalized inclusive window end; e.g. ``norm_end="林越"``.
        low_cost: Cost assigned to in-window edges; e.g. ``low_cost=0.75``.
        high_cost: Cost assigned to out-of-window edges; e.g. ``high_cost=0.75``.
        world_edge_filter: Storage-world and novel path-edge filter; e.g. ``world_edge_filter="林越"``.
        temporal_filter: Validity and story-time path-edge filters; e.g. ``temporal_filter="林越"``.
        temporal_params: Existing temporal, world, and novel query parameters; e.g. ``temporal_params={}``.

    Returns:

        Pair list, Cypher text, and parameter mapping for one path query.

    Example:
        ``result = _prepare_event_path_query(seed_uids=["uid-linye-01", "uid-fangyuan-02"], max_hops=1, norm_start="tcjbf", norm_end="tcjbf", low_cost=0.5, high_cost=0.5, world_edge_filter="tcjbf", temporal_filter="tcjbf", temporal_params={})``"""
    pairs = [
        [seed_uids[i], seed_uids[j]]
        for i in range(len(seed_uids))
        for j in range(i + 1, len(seed_uids))
    ]
    hops = max(1, max_hops)
    query = f"""
            UNWIND $pairs AS pair
            MATCH path = (a:Entity {{uid: pair[0], novel_id: $novel_id}})-[*1..{hops}]-(b:Entity {{uid: pair[1], novel_id: $novel_id}})
            WHERE all(node IN nodes(path) WHERE node.novel_id = $novel_id)
              AND all(r IN relationships(path)
              WHERE type(r) <> 'HAS_HISTORY' AND type(r) <> 'HAS_ALIAS' AND type(r) <> 'HAS_LABEL'{world_edge_filter}{temporal_filter})
            WITH pair, path,
                 reduce(cost = 0.0, r IN relationships(path) |
                   cost + CASE
                     WHEN r.valid_from <= $norm_end
                       AND (r.valid_until = '' OR r.valid_until >= $norm_start)
                     THEN $low_cost
                     ELSE $high_cost
                   END
                 ) AS total_cost
            ORDER BY pair[0], pair[1], total_cost ASC
            WITH pair, collect(path)[0] AS best_path
            WHERE best_path IS NOT NULL
            WITH collect(best_path) AS all_paths
            UNWIND all_paths AS p
            UNWIND nodes(p) AS n
            RETURN collect(DISTINCT n.uid) AS discovered_uids, size(all_paths) AS path_count
            """
    params = {
        "pairs": pairs,
        "norm_start": norm_start,
        "norm_end": norm_end,
        "low_cost": low_cost,
        "high_cost": high_cost,
        **temporal_params,
    }
    return pairs, query, params


def _select_event_path_members(member_uids: list[str], record) -> tuple[list[str], int]:
    """Select discovered members and path count from one path-query record.

    Args:
        member_uids: Seed members in stable caller order; e.g. ``member_uids=["uid-linye-01", "uid-fangyuan-02"]``.
        record: The single aggregate record returned by the pairwise path query, containing the collected path members and path count; callers pass the Neo4j ``Record`` returned by ``.single()``.

    Returns:

        Updated member UIDs and the number of found paths.

    Example:
        ``result = _select_event_path_members(member_uids=["uid-linye-01", "uid-fangyuan-02"], record=pairwise_path_result.single())``"""
    paths_found = 0
    if record and record["discovered_uids"]:
        discovered = record["discovered_uids"]
        member_uids = list(dict.fromkeys(member_uids + discovered))
        paths_found = record.get("path_count", 0) or 0
    return member_uids, paths_found


def _prepare_event_induced_query(
    member_uids: list[str],
    norm_start: str,
    norm_end: str,
    temporal_params: dict,
    *,
    chapter: str = None,
    anchor_rank: int = None,
) -> tuple[str, dict]:
    """Build the induced-subgraph Cypher and original parameter mapping.

    Args:
        member_uids: Candidate member UIDs in discovery order; e.g. ``member_uids=["uid-linye-01", "uid-fangyuan-02"]``.
        norm_start: Normalized inclusive window start; e.g. ``norm_start="林越"``.
        norm_end: Normalized inclusive window end; e.g. ``norm_end="林越"``.
        temporal_params: Existing temporal, world, and novel query parameters; e.g. ``temporal_params={}``.
        chapter: Optional narrative chapter validity boundary; e.g. ``chapter="ch.00012"``.
        anchor_rank: Optional story-time boundary; e.g. ``anchor_rank=12000000``.

    Returns:

        Cypher text and parameter mapping for one induced-edge query.

    Example:
        ``result = _prepare_event_induced_query(member_uids=["uid-linye-01", "uid-fangyuan-02"], norm_start="tcjbf", norm_end="tcjbf", temporal_params={}, chapter="ch.00012", anchor_rank=12000000)``"""
    valid_where, story_where, _ = _build_temporal_filters(
        chapter,
        anchor_rank,
        prefix="e",
        snapshot_at_rank=anchor_rank is not None,
    )
    query = f"""
            MATCH (a:Entity)-[e]->(b:Entity)
            WHERE a.uid IN $member_uids
              AND b.uid IN $member_uids
              AND a.novel_id = $novel_id
              AND b.novel_id = $novel_id
              AND type(e) <> 'HAS_HISTORY'
              AND type(e) <> 'HAS_ALIAS'
              AND e.valid_from <= $norm_end
              AND (e.valid_until = '' OR e.valid_until >= $norm_start)
              AND e.world_id = $world_id
              AND e.novel_id = $novel_id{valid_where}{story_where}
            RETURN a.uid AS source_uid, a.name AS source_name, a.type AS source_type,
                   type(e) AS relation, e.uid AS edge_uid, e.role AS role,
                   e.description AS description,
                   e.valid_from AS valid_from, e.valid_until AS valid_until, e.is_valid AS is_valid,
                   e.story_from AS story_from, e.story_until AS story_until,
                   b.uid AS target_uid, b.name AS target_name, b.type AS target_type
            """
    params = {
        "member_uids": member_uids,
        "norm_start": norm_start,
        "norm_end": norm_end,
        **temporal_params,
    }
    return query, params


def _project_event_discovery(
    session: Session,
    member_uids: list[str],
    edge_result,
    *,
    novel_id: str,
    chapter: str | None = None,
) -> tuple[list[dict], list[dict]]:
    """Project induced edges and candidate members in their existing order.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        member_uids: Candidate member UIDs in discovery order; e.g. ``member_uids=["uid-linye-01", "uid-fangyuan-02"]``.
        edge_result: Raw induced-edge result, or ``None`` when no query was run.
        novel_id: Novel used to scope each entity lookup; e.g. ``novel_id="tcjbf"``.

    Returns:

        Projected members and event edges in their original result orders.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = _project_event_discovery(session=neo4j_session, member_uids=["uid-linye-01", "uid-fangyuan-02"], edge_result=induced_edge_result, novel_id="tcjbf")"""
    chapter_profiles = {} if chapter is not None else None
    entities = {}
    for uid in member_uids:
        try:
            entity = get_entity_by_uid(session, uid, novel_id=novel_id)
        except ValueError:
            continue
        entities[uid] = entity
        if chapter_profiles is not None and hasattr(entity, "_has_profile_history"):
            chapter_profiles[uid] = (
                chapter_profile_value(
                    getattr(entity, "_profile_names", []),
                    normalize_chapter(chapter),
                ),
                chapter_profile_value(
                    getattr(entity, "_profile_summaries", []),
                    normalize_chapter(chapter),
                ),
            )

    edges = []
    edge_records = list(edge_result) if edge_result is not None else []
    if edge_records:
        for record in edge_records:
            data = dict(record)
            source_name = data["source_name"]
            target_name = data["target_name"]
            if chapter_profiles is not None:
                source_profile = chapter_profiles.get(data["source_uid"])
                target_profile = chapter_profiles.get(data["target_uid"])
                if source_profile is not None:
                    source_name = source_profile[0] or data["source_uid"]
                if target_profile is not None:
                    target_name = target_profile[0] or data["target_uid"]
            visible_valid_until, visible_story_until = _visible_temporal_end(
                data.get("valid_until"), data.get("story_until"), chapter
            )
            edges.append({
                "source_uid": data["source_uid"],
                "source_name": source_name,
                "source_type": data["source_type"],
                "target_uid": data["target_uid"],
                "target_name": target_name,
                "target_type": data["target_type"],
                "relation": data["relation"],
                "edge_uid": data["edge_uid"],
                "role": data["role"] or "",
                "description": data["description"] or "",
                "valid_from": display_chapter(data["valid_from"] or ""),
                "valid_until": visible_valid_until,
                "is_valid": _visible_temporal_validity(
                    data.get("is_valid"), chapter=chapter, anchor_rank=None,
                ),
                "story_from": data["story_from"] or 0,
                "story_until": visible_story_until,
            })

    members = []
    for uid in member_uids:
        entity = entities.get(uid)
        if entity is None:
            continue
        try:
            name = entity.name
            summary = entity.summary
            aliases = entity.aliases
            if chapter_profiles is not None and uid in chapter_profiles:
                name, summary = chapter_profiles[uid]
                name = name or uid
                aliases = [
                    alias
                    for alias in aliases
                    if alias.valid_from
                    and normalize_chapter(alias.valid_from) <= normalize_chapter(chapter)
                    and (
                        not alias.valid_until
                        or normalize_chapter(alias.valid_until)
                        > normalize_chapter(chapter)
                    )
                ]
            members.append({
                "uid": entity.uid,
                "name": name,
                "type": entity.type,
                "aliases": [
                    {
                        "name": a.name,
                        "valid_from": display_chapter(a.valid_from),
                        "valid_until": display_chapter(a.valid_until),
                    }
                    for a in aliases
                ],
                "summary": summary,
            })
        except ValueError:
            pass
    return members, edges


def discover_event_candidates(
    session: Session,
    seed_uids: list[str],
    window_start: str = "",
    window_end: str = "",
    low_cost: float = 0.1,
    high_cost: float = 1,
    max_hops: int = 10,
    *,
    novel_id: str,
    world_id: str,
    chapter: str = None,
    anchor_rank: int = None,
) -> dict:
    """Discover potential event subgraphs from seed entities.

    Phase 1 selects time-weighted shortest paths between seed pairs. Phase 2
    projects the induced subgraph among the resulting member entities.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        seed_uids: Entity UIDs that seed event discovery; e.g. ``seed_uids=["uid-linye-01", "uid-fangyuan-02"]``.
        window_start: Inclusive narrative start chapter; e.g. ``window_start="ch.00012"``.
        window_end: Inclusive narrative end chapter; e.g. ``window_end="ch.00018"``.
        low_cost: Cost assigned to edges inside the window; e.g. ``low_cost=0.75``.
        high_cost: Cost assigned to edges outside the window; e.g. ``high_cost=0.75``.
        max_hops: Maximum path depth for pairwise discovery; e.g. ``max_hops=12``.
        novel_id: Novel that owns all seed and traversed entities; e.g. ``novel_id="tcjbf"``.
        world_id: Storage-world identifier used for filtering; e.g. ``world_id="W0"``.
        chapter: Narrative chapter used for validity filtering; e.g. ``chapter="ch.00012"``.
        anchor_rank: Story-internal rank used for temporal filtering; e.g. ``anchor_rank=12000000``.

    Returns:

        A dictionary containing members, edges, and path statistics.

    Raises:
        ValueError: If the novel scope or seed entities are invalid.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = discover_event_candidates(session=neo4j_session, seed_uids=["uid-linye-01", "uid-fangyuan-02"], window_start="ch.00012", window_end="ch.00018", low_cost=0.5, high_cost=0.5, max_hops=1, novel_id="tcjbf", world_id="W0", chapter="ch.00012", anchor_rank=12000000)"""
    validate_scope_id(novel_id, field="novel_id")
    chapter = normalize_chapter(chapter) if chapter else None
    seed_uids = list(dict.fromkeys(seed_uids))
    member_uids = list(seed_uids)
    paths_found = 0
    paths_missed = 0
    norm_start = normalize_chapter(window_start)
    norm_end = normalize_chapter(window_end)
    if not norm_start and not norm_end:
        norm_end = "~"
    world_edge_filter = " AND r.world_id = $world_id AND r.novel_id = $novel_id"
    valid_edge_filter, story_edge_filter, temporal_params = _build_temporal_filters(
        chapter,
        anchor_rank,
        snapshot_at_rank=anchor_rank is not None,
    )
    temporal_params["world_id"] = world_id
    temporal_params["novel_id"] = novel_id

    if len(seed_uids) >= 2:
        pairs, path_query, path_params = _prepare_event_path_query(
            seed_uids,
            max_hops,
            norm_start,
            norm_end,
            low_cost,
            high_cost,
            world_edge_filter,
            valid_edge_filter + story_edge_filter,
            temporal_params,
        )
        path_record = _execute_prepared_read_query(
            session, path_query, path_params
        ).single()
        member_uids, paths_found = _select_event_path_members(
            member_uids, path_record
        )
        paths_missed = len(pairs) - paths_found

    induced_query, induced_params = _prepare_event_induced_query(
        member_uids,
        norm_start,
        norm_end,
        temporal_params,
        chapter=chapter,
        anchor_rank=anchor_rank,
    )
    edge_result = None
    if len(member_uids) >= 2:
        edge_result = _execute_prepared_read_query(
            session, induced_query, induced_params
        )
    members, edges = _project_event_discovery(
        session,
        member_uids,
        edge_result,
        novel_id=novel_id,
        chapter=chapter,
    )
    return {
        "member_uids": member_uids,
        "members": members,
        "edges": edges,
        "paths_found": paths_found,
        "paths_missed": paths_missed,
    }


def list_worlds(session: Session, *, novel_id: str) -> list[dict]:
    """Return world lines belonging to one novel.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        novel_id: Novel whose world lines should be returned; e.g. ``novel_id="tcjbf"``.

    Returns:

        World-node dictionaries ordered by their world identifier.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = list_worlds(session=neo4j_session, novel_id="tcjbf")"""
    validate_scope_id(novel_id, field="novel_id")
    result = session.run(
        "MATCH (w:World {novel_id: $novel_id}) RETURN w ORDER BY w.world_id",
        novel_id=novel_id,
    )
    return [dict(record["w"]) for record in result]


def get_edges_between(
    session: Session,
    uid_a: str,
    uid_b: str,
    relation: str = None,
    *,
    novel_id: str,
    world_id: str,
    chapter: str = None,
    anchor_rank: int = None,
) -> list[dict]:
    """Return all edges between two entities with dual-axis filtering.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        uid_a: UID of the first endpoint; e.g. ``uid_a="uid-linye-01"``.
        uid_b: UID of the second endpoint; e.g. ``uid_b="uid-fangyuan-02"``.
        relation: Optional relationship type filter; e.g. ``relation="KNOWS"``.
        novel_id: Novel that owns both endpoints and edges; e.g. ``novel_id="tcjbf"``.
        world_id: Storage-world identifier used for filtering; e.g. ``world_id="W0"``.
        chapter: Narrative chapter filter; e.g. ``chapter="ch.00012"``.
        anchor_rank: Story-internal rank for point-in-time filtering; e.g. ``anchor_rank=12000000``.

    Returns:

        Edge dictionaries for both endpoint directions.

    Raises:
        ValueError: If the novel scope is invalid.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = get_edges_between(session=neo4j_session, uid_a="uid-linye-01", uid_b="uid-fangyuan-02", relation="KNOWS", novel_id="tcjbf", world_id="W0", chapter="ch.00012", anchor_rank=12000000)"""
    validate_scope_id(novel_id, field="novel_id")
    chapter = normalize_chapter(chapter) if chapter else None
    rel_filter = "AND type(r) <> 'HAS_HISTORY' AND type(r) <> 'HAS_ALIAS' AND type(r) <> 'HAS_LABEL' AND r.novel_id = $novel_id"
    if relation:
        rel_filter += f" AND type(r) = '{relation}'"

    valid_clause, story_clause, temporal_params = _build_temporal_filters(
        chapter,
        anchor_rank,
        snapshot_at_rank=anchor_rank is not None,
    )

    params = {
        "uid_a": uid_a,
        "uid_b": uid_b,
        "novel_id": novel_id,
        "world_id": world_id,
        **temporal_params,
    }

    result = session.run(
        f"""
        MATCH (a:Entity {{uid: $uid_a, novel_id: $novel_id}})-[r]->(b:Entity {{uid: $uid_b, novel_id: $novel_id}})
        WHERE r.world_id = $world_id {rel_filter}{valid_clause}{story_clause}
        RETURN type(r) AS relation, r.role AS role, r.description AS description,
               r.fact_metadata_history AS history,
               r.story_from AS story_from, r.story_until AS story_until,
               r.valid_from AS valid_from, r.valid_until AS valid_until,
               r.revealed_at AS revealed_at, r.is_valid AS is_valid, 'a->b' AS direction
        UNION
        MATCH (b:Entity {{uid: $uid_b, novel_id: $novel_id}})-[r]->(a:Entity {{uid: $uid_a, novel_id: $novel_id}})
        WHERE r.world_id = $world_id {rel_filter}{valid_clause}{story_clause}
        RETURN type(r) AS relation, r.role AS role, r.description AS description,
               r.fact_metadata_history AS history,
               r.story_from AS story_from, r.story_until AS story_until,
               r.valid_from AS valid_from, r.valid_until AS valid_until,
               r.revealed_at AS revealed_at, r.is_valid AS is_valid, 'b->a' AS direction
        """,
        **params,
    )
    edges = []
    for rec in result:
        visible_valid_until, visible_story_until = _visible_temporal_end(
            rec.get("valid_until"), rec.get("story_until"), chapter,
        )
        revealed_at = [
            display_chapter(value)
            for value in (rec.get("revealed_at") or [])
            if not chapter
            or (value and normalize_chapter(value) <= normalize_chapter(chapter))
        ]
        role, description = fact_metadata_at(
            rec.get("history"), chapter=chapter, role=rec["role"], description=rec["description"],
        )
        edges.append({
            "relation": rec["relation"],
            "direction": rec["direction"],
            "role": role,
            "description": description,
            "story_from": rec["story_from"] or 0,
            "story_until": visible_story_until,
            "valid_from": display_chapter(rec["valid_from"] or ""),
            "valid_until": visible_valid_until,
            "revealed_at": revealed_at,
            "is_valid": _visible_temporal_validity(
                rec.get("is_valid"), chapter=chapter, anchor_rank=anchor_rank,
            ),
        })
    return edges


def get_current_story_rank(session: Session, world_id: str, *, novel_id: str) -> int:
    """Return the current story counter for one novel's world line.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        world_id: Local or storage-world identifier; e.g. ``world_id="W0"``.
        novel_id: Novel that owns the world line; e.g. ``novel_id="tcjbf"``.

    Returns:

        The current story counter, or zero when the stored value is empty.

    Raises:
        ValueError: If the scope is invalid or the world does not exist.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = get_current_story_rank(session=neo4j_session, world_id="W0", novel_id="tcjbf")"""
    validate_scope_id(novel_id, field="novel_id")
    result = session.run(
        "MATCH (w:World {world_id: $wid, novel_id: $novel_id}) RETURN w.story_counter AS sc",
        wid=world_id,
        novel_id=novel_id,
    )
    record = result.single()
    if not record:
        raise ValueError(f"World not found: {world_id}")
    return record["sc"] or 0


def _prepare_recall_queries(
    uid: str,
    anchor_rank: int,
    *,
    novel_id: str,
    world_id: str,
    chapter: str | None = None,
) -> tuple[str, dict, str, dict]:
    """Build the property and edge queries for one temporal snapshot.

    Args:
        uid: Entity UID at the center of the snapshot; e.g. ``uid="uid-linye-01"``.
        anchor_rank: Story rank at which edges must be active; e.g. ``anchor_rank=12000000``.
        novel_id: Novel that owns all queried records; e.g. ``novel_id="tcjbf"``.
        world_id: Storage-world identifier used for filtering; e.g. ``world_id="W0"``.
        chapter: Optional narrative chapter validity boundary; e.g. ``chapter="ch.00012"``.

    Returns:

        Property query and parameters, followed by edge query and parameters.

    Example:
        ``result = _prepare_recall_queries(uid="uid-linye-01", anchor_rank=12000000, novel_id="tcjbf", world_id="W0", chapter="ch.00012")``"""
    history_query = """
        MATCH (n:Entity {uid: $uid})-[:HAS_HISTORY]->(h:PropHistory)
        WHERE h.novel_id = $novel_id AND h.world_id = $world_id
        RETURN h.property_uid AS property_uid, h.canonical_key AS pk, h.ver AS ver, h
        """
    history_params = {"uid": uid, "novel_id": novel_id, "world_id": world_id}
    valid_clause, story_clause, temporal_params = _build_temporal_filters(
        chapter,
        anchor_rank,
        snapshot_at_rank=True,
    )
    edge_params = {
        "uid": uid,
        "novel_id": novel_id,
        "world_id": world_id,
        **temporal_params,
    }
    edge_query = f"""
        MATCH (n:Entity {{uid: $uid, novel_id: $novel_id}})-[r]->(m:Entity {{novel_id: $novel_id}})
        WHERE type(r) <> 'HAS_HISTORY' AND type(r) <> 'HAS_ALIAS' AND type(r) <> 'HAS_LABEL'
          AND r.world_id = $world_id AND r.novel_id = $novel_id{valid_clause}{story_clause}
        RETURN type(r) AS rel, r.role AS role, r.description AS desc,
               r.fact_metadata_history AS history,
               r.story_from AS sr, r.story_until AS su,
               r.valid_from AS vf, r.valid_until AS vu,
               r.revealed_at AS ra, m.uid AS target_uid, m.name AS target,
               m.profile_names AS target_profile_names,
               m.profile_summaries AS target_profile_summaries,
               (m.profile_names IS NOT NULL OR m.profile_summaries IS NOT NULL)
                   AS target_profile_present,
               true AS target_profile_row,
               'outgoing' AS dir
        UNION
        MATCH (m:Entity {{novel_id: $novel_id}})-[r]->(n:Entity {{uid: $uid, novel_id: $novel_id}})
        WHERE type(r) <> 'HAS_HISTORY' AND type(r) <> 'HAS_ALIAS' AND type(r) <> 'HAS_LABEL'
          AND r.world_id = $world_id AND r.novel_id = $novel_id{valid_clause}{story_clause}
        RETURN type(r) AS rel, r.role AS role, r.description AS desc,
               r.fact_metadata_history AS history,
               r.story_from AS sr, r.story_until AS su,
               r.valid_from AS vf, r.valid_until AS vu,
               r.revealed_at AS ra, m.uid AS target_uid, m.name AS target,
               m.profile_names AS target_profile_names,
               m.profile_summaries AS target_profile_summaries,
               (m.profile_names IS NOT NULL OR m.profile_summaries IS NOT NULL)
                   AS target_profile_present,
               true AS target_profile_row,
               'incoming' AS dir
        """
    return history_query, history_params, edge_query, edge_params


def _select_recall_property_versions(
    hist_result,
    *,
    anchor_rank: int,
    chapter: str | None = None,
) -> dict:
    """Select the latest property version valid at a temporal snapshot point.

    Args:
        hist_result: Raw Neo4j result from the scoped property-history query; its records carry slot/version fields selected by this helper.
        anchor_rank: Story rank at which a version must be valid; e.g. ``anchor_rank=12000000``.
        chapter: Optional narrative chapter reveal boundary; e.g. ``chapter="ch.00012"``.

    Returns:

        Property versions keyed by canonical property key in result order.

    Example:
        ``result = _select_recall_property_versions(hist_result=property_history_result, anchor_rank=12000000, chapter="ch.00012")``"""
    props_at_time = {}
    for rec in hist_result:
        pk = rec["pk"]
        h = dict(rec["h"])
        h.setdefault("ver", rec.get("ver"))
        best_version = None
        best_rank = -1
        for prop in project_property_history(h, chapter=chapter):
            if prop["story_from"] > anchor_rank:
                continue
            until = prop.get("story_until", "")
            if until != "" and until <= anchor_rank:
                continue
            if prop["story_from"] > best_rank:
                best_version = prop
                best_rank = prop["story_from"]
        if best_version:
            best_version = {**best_version, "property_uid": rec["property_uid"]}
            best_version["is_valid"] = True
            add_property_projection(props_at_time, pk, best_version)
    return props_at_time


def _project_recall_edges(
    edge_result,
    *,
    chapter_profiles: dict[str, tuple[str, str]] | None = None,
    chapter: str | None = None,
) -> list[dict]:
    """Project temporal-snapshot edge records without reordering them.

    Args:
        edge_result: Raw Neo4j result from the temporal-snapshot edge query; pass the result object before iteration so this helper preserves its record order.

    Returns:

        Edge dictionaries in the raw result order.

    Example:
        ``result = _project_recall_edges(edge_result=induced_edge_result)``"""
    edges_at_time = []
    for rec in edge_result:
        target_uid = rec.get("target_uid", "")
        target_name = rec["target"]
        if chapter_profiles is not None and target_uid in chapter_profiles:
            target_name = chapter_profiles[target_uid][0] or target_uid
        visible_valid_until, visible_story_until = _visible_temporal_end(
            rec.get("vu"), rec.get("su"), chapter
        )
        revealed_at = [
            display_chapter(value)
            for value in (rec.get("ra") or [])
            if not chapter
            or (value and normalize_chapter(value) <= normalize_chapter(chapter))
        ]
        role, description = fact_metadata_at(
            rec.get("history"), chapter=chapter, role=rec["role"], description=rec["desc"],
        )
        edges_at_time.append({
            "relation": rec["rel"],
            "direction": rec["dir"],
            "target": target_name,
            "role": role,
            "description": description,
            "story_from": rec["sr"],
            "story_until": visible_story_until,
            "valid_from": display_chapter(rec["vf"] or ""),
            "valid_until": visible_valid_until,
            "revealed_at": revealed_at,
        })
    return edges_at_time


def recall_during(
    session: Session,
    uid: str,
    anchor_rank: int,
    *,
    novel_id: str,
    world_id: str,
    chapter: str | None = None,
) -> dict:
    """Return the state of an entity at a specific point in story time.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        uid: Entity UID to recall; e.g. ``uid="uid-linye-01"``.
        anchor_rank: Story rank to query at; e.g. ``anchor_rank=12000000``.
        novel_id: Novel that owns the entity; e.g. ``novel_id="tcjbf"``.
        world_id: Storage-world identifier used for state filtering; e.g. ``world_id="W0"``.
        chapter: Optional narrative chapter validity boundary; e.g. ``chapter="ch.00012"``.

    Returns:

        A temporal entity snapshot with properties, edges, and labels.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = recall_during(session=neo4j_session, uid="uid-linye-01", anchor_rank=12000000, novel_id="tcjbf", world_id="W0", chapter="ch.00012")"""
    validate_scope_id(novel_id, field="novel_id")
    entity = get_entity_by_uid(session, uid, novel_id=novel_id)
    (
        history_query,
        history_params,
        edge_query,
        edge_params,
    ) = _prepare_recall_queries(
        uid,
        anchor_rank,
        novel_id=novel_id,
        world_id=world_id,
        chapter=chapter,
    )
    hist_result = _execute_prepared_read_query(
        session, history_query, history_params
    )
    props_at_time = _select_recall_property_versions(
        hist_result, anchor_rank=anchor_rank, chapter=chapter
    )
    edge_rows = list(_execute_prepared_read_query(session, edge_query, edge_params))
    chapter_profiles = None
    entity_name = entity.name
    if chapter is not None:
        chapter_profiles = {}
        if hasattr(entity, "_has_profile_history"):
            chapter_profiles[uid] = (
                chapter_profile_value(
                    getattr(entity, "_profile_names", []),
                    normalize_chapter(chapter),
                ),
                chapter_profile_value(
                    getattr(entity, "_profile_summaries", []),
                    normalize_chapter(chapter),
                ),
            )
        for row in edge_rows:
            target_uid = row.get("target_uid", "")
            if not target_uid or not row.get("target_profile_row"):
                continue
            chapter_profiles[target_uid] = (
                chapter_profile_value(
                    row.get("target_profile_names") or [],
                    normalize_chapter(chapter),
                ),
                chapter_profile_value(
                    row.get("target_profile_summaries") or [],
                    normalize_chapter(chapter),
                ),
            )
        if uid in chapter_profiles:
            entity_name = chapter_profiles[uid][0]
    edges_at_time = _project_recall_edges(
        edge_rows,
        chapter_profiles=chapter_profiles,
        chapter=chapter,
    )

    from graphMemory.middleware.label_sync import get_active_labels as _get_labels

    labels_at_time = _get_labels(
        session,
        uid=uid,
        world_id=world_id,
        chapter=chapter,
        anchor_rank=anchor_rank,
    )
    return {
        "entity": {
            "uid": entity.uid,
            "name": entity_name,
            "type": entity.type,
        },
        "anchor_rank": anchor_rank,
        "world_id": world_id,
        "properties": {
            key: compact_property_projection(value, ("values", "story_from", "reveal_at"))
            for key, value in props_at_time.items()
        },
        "edges": edges_at_time,
        "labels": labels_at_time,
    }


def _window_occurrences(chapter: str | None, *, start_action: str) -> str:
    """Expand a relationship into start and end occurrences within a rank window.

    Args:
        chapter: Optional inclusive reveal cutoff for each occurrence.
        start_action: Internal Cypher expression naming the opening action.

    Returns:
        Cypher that binds an occurrence as ``change`` using the caller's rank
        bounds. A missing start or end rank never produces an occurrence.
    """
    cutoff = " AND change.chapter <> '' AND change.chapter <= $chapter" if chapter else ""
    return f"""
        WITH *, reduce(latest = '', reveal IN coalesce(r.revealed_at, []) |
            CASE WHEN reveal > latest THEN reveal ELSE latest END) AS actual_reveal
        UNWIND [
            {{action: {start_action}, rank: r.story_from,
              chapter: CASE WHEN actual_reveal <> '' THEN actual_reveal ELSE r.valid_from END}},
            {{action: 'remove', rank: toInteger(r.story_until), chapter: r.valid_until}}
        ] AS change
        WITH * WHERE $from_rank <= change.rank AND change.rank < $to_rank{cutoff}
    """


def _prepare_window_queries(
    uid: str,
    from_rank: int,
    to_rank: int,
    *,
    novel_id: str,
    world_id: str,
    chapter: str | None = None,
) -> tuple[str, dict, str, dict, str]:
    """Build scoped edge, property, and label queries for one change window.

    Args:
        uid: Entity UID at the center of the window; e.g. ``uid="uid-linye-01"``.
        from_rank: Inclusive lower story rank; e.g. ``from_rank=12``.
        to_rank: Exclusive upper story rank; e.g. ``to_rank=12``.
        novel_id: Novel that owns the queried records; e.g. ``novel_id="tcjbf"``.
        world_id: Storage-world identifier used for filtering; e.g. ``world_id="W0"``.
        chapter: Optional narrative chapter validity boundary; e.g. ``chapter="ch.00012"``.

    Returns:

        Edge query and parameters, property query and parameters, and label query.

    Example:
        ``result = _prepare_window_queries(uid="uid-linye-01", from_rank=1, to_rank=1, novel_id="tcjbf", world_id="W0", chapter="ch.00012")``"""
    edge_params = {
        "uid": uid,
        "novel_id": novel_id,
        "world_id": world_id,
        "from_rank": from_rank,
        "to_rank": to_rank,
    }
    if chapter is not None:
        edge_params["chapter"] = chapter
    edge_occurrences = _window_occurrences(chapter, start_action="'add'")
    edge_query = f"""
        MATCH (n:Entity {{uid: $uid, novel_id: $novel_id}})-[r]-(m:Entity {{novel_id: $novel_id}})
        WHERE type(r) <> 'HAS_HISTORY' AND type(r) <> 'HAS_ALIAS' AND type(r) <> 'HAS_LABEL'
          AND r.world_id = $world_id AND r.novel_id = $novel_id
        WITH DISTINCT n, r, m
        {edge_occurrences}
        RETURN type(r) AS rel, r.role AS role, r.description AS desc,
               r.fact_metadata_history AS history,
               r.story_from AS sr, r.story_until AS su,
               r.valid_from AS vf, r.valid_until AS vu, r.uid AS edge_uid,
               m.uid AS target_uid, m.name AS target,
               m.profile_names AS target_profile_names,
               CASE WHEN startNode(r) = n THEN 'outgoing' ELSE 'incoming' END AS dir,
               change.action AS action, change.rank AS change_rank, change.chapter AS change_chapter
        ORDER BY change_rank, edge_uid, action
        """
    property_query = """
        MATCH (n:Entity {uid: $uid, novel_id: $novel_id})-[:HAS_HISTORY]->(h:PropHistory)
        WHERE h.novel_id = $novel_id AND h.world_id = $world_id
        RETURN h.property_uid AS property_uid, h.canonical_key AS pk, h.ver AS ver, h
        """
    property_params = {"uid": uid, "novel_id": novel_id, "world_id": world_id}
    return edge_query, edge_params, property_query, property_params, _LABEL_SUPPORT_QUERY


def _project_window_edges(
    edge_result,
    *,
    chapter: str | None = None,
) -> list[dict]:
    """Project window-edge records without changing database ordering.

    Args:
        edge_result: Raw Neo4j result from the window-edge query; pass the result object before iteration so this helper preserves its record order.
        chapter: Optional narrative cutoff used to mask a later-revealed edge end and project the target's dated name.

    Returns:

        Edge dictionaries in the raw result order.

    Example:
        ``result = _project_window_edges(edge_result=induced_edge_result, chapter="ch.00012")``"""
    edges = []
    for rec in edge_result:
        target_name = rec["target"]
        if chapter:
            target_name = chapter_profile_value(
                rec.get("target_profile_names") or [],
                normalize_chapter(chapter),
            ) or rec.get("target_uid", "") or target_name
        visible_valid_until, visible_story_until = _visible_temporal_end(
            rec.get("vu"), rec.get("su"), chapter,
        )
        role, description = fact_metadata_at(
            rec.get("history"), chapter=chapter, role=rec["role"], description=rec["desc"],
        )
        edges.append({
            "uid": rec["edge_uid"],
            "relation": rec["rel"],
            "direction": rec["dir"],
            "target": target_name,
            "role": role,
            "description": description,
            "story_from": rec["sr"],
            "story_until": visible_story_until,
            "valid_from": display_chapter(rec["vf"] or ""),
            "valid_until": visible_valid_until,
            "action": rec["action"],
            "change_rank": rec["change_rank"],
            "change_chapter": display_chapter(rec["change_chapter"] or ""),
        })
    return edges


def _select_window_property_changes(
    hist_result,
    *,
    from_rank: int,
    to_rank: int,
    chapter: str | None = None,
) -> list[dict]:
    """Project property starts and ends as independent window occurrences.

    Args:
        hist_result: Raw Neo4j result from the scoped property-history query; its records carry slot/version fields selected by this helper.
        from_rank: Inclusive lower story rank; e.g. ``from_rank=12``.
        to_rank: Exclusive upper story rank; e.g. ``to_rank=12``.
        chapter: Optional reveal cutoff.  A version whose start is revealed
            later is omitted; a later-revealed end is projected as open.

    Returns:

        Property-change dictionaries sorted by change rank.  A version may
        produce both a ``set`` occurrence at ``story_from`` and an ``end``
        occurrence at ``story_until``; the latter is emitted even when its
        start lies outside the requested window.

    Example:
        ``result = _select_window_property_changes(hist_result=property_history_result, from_rank=1, to_rank=1, chapter="ch.00012")``"""
    prop_changes = []
    for rec in hist_result:
        pk = rec["pk"]
        h = dict(rec["h"])
        h.setdefault("ver", rec.get("ver"))
        for prop in project_property_history(h, chapter=chapter):
            base = {
                "property_uid": rec["property_uid"],
                "key": pk,
                "version": prop["version"],
                "version_uid": prop.get("version_uid", ""),
                "story_from": prop["story_from"],
                "story_until": prop.get("story_until", ""),
                "values": prop["values"],
                "reveal_at": prop.get("reveal_at", ""),
                "end_revealed_at": prop.get("end_revealed_at", ""),
                "is_valid": prop.get("is_valid", True),
            }
            if from_rank <= prop["story_from"] < to_rank:
                prop_changes.append({
                    **base,
                    "action": "set",
                    "change_rank": prop["story_from"],
                    "change_chapter": prop.get("reveal_at", ""),
                })
            story_until = prop.get("story_until", "")
            if story_until != "" and from_rank <= story_until < to_rank:
                prop_changes.append({
                    **base,
                    "action": "end",
                    "change_rank": story_until,
                    "change_chapter": prop.get("end_revealed_at", ""),
                    "is_valid": False,
                })
    prop_changes.sort(
        key=lambda prop: (
            prop["change_rank"],
            prop["property_uid"],
            prop["version"],
            0 if prop["action"] == "end" else 1,
        )
    )
    return prop_changes


def window_query(
    session: Session,
    uid: str,
    from_rank: int = 0,
    to_rank: int = None,
    *,
    novel_id: str,
    world_id: str,
    chapter: str | None = None,
) -> dict:
    """Return events (edges + property changes) within a story-time window.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        uid: Entity UID to inspect; e.g. ``uid="uid-linye-01"``.
        from_rank: Inclusive lower story rank; e.g. ``from_rank=12``.
        to_rank: Exclusive upper story rank; ``None`` includes the current rank.
        novel_id: Novel that owns the entity; e.g. ``novel_id="tcjbf"``.
        world_id: Storage-world identifier used for filtering; e.g. ``world_id="W0"``.
        chapter: Optional inclusive narrative cutoff for relation and label occurrences.

    Returns:

        A dictionary with bounds, property changes, and individual relation and
        label occurrences. A relationship can have an add and a remove row in
        the same window, each with its own ``change_rank`` and ``change_chapter``.

    Raises:
        ValueError: If the scope or entity is invalid.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = window_query(session=neo4j_session, uid="uid-linye-01", from_rank=1, to_rank=1, novel_id="tcjbf", world_id="W0", chapter="ch.00012")"""
    validate_scope_id(novel_id, field="novel_id")
    entity = get_entity_by_uid(session, uid, novel_id=novel_id)
    if to_rank is None:
        to_rank = get_current_story_rank(session, world_id, novel_id=novel_id) + 1
    chapter = normalize_chapter(chapter) if chapter else None

    (
        edge_query,
        edge_params,
        property_query,
        property_params,
        label_query,
    ) = _prepare_window_queries(
        uid,
        from_rank,
        to_rank,
        novel_id=novel_id,
        world_id=world_id,
        chapter=chapter,
    )
    edge_result = list(_execute_prepared_read_query(session, edge_query, edge_params))
    edges = _project_window_edges(edge_result, chapter=chapter)
    hist_result = _execute_prepared_read_query(
        session, property_query, property_params
    )
    prop_changes = _select_window_property_changes(
        hist_result, from_rank=from_rank, to_rank=to_rank, chapter=chapter,
    )
    label_result = _execute_prepared_read_query(session, label_query, property_params)
    label_changes = sorted(
        (
            {
                "name": change.name,
                "action": change.action,
                "story_from": change.first.story_from,
                "valid_from": display_chapter(change.first.valid_from),
                "change_rank": change.rank,
                "change_chapter": display_chapter(change.chapter),
            }
            for change in _story_label_changes(_label_supports(label_result), chapter=chapter)
            if change.rank is not None and from_rank <= change.rank < to_rank
        ),
        key=lambda item: (item["change_rank"], item["name"], item["action"]),
    )
    entity_name = entity.name
    if chapter:
        entity_name = chapter_profile_value(
            getattr(entity, "_profile_names", []), chapter,
        ) or entity.uid
    return {
        "entity": {"uid": entity.uid, "name": entity_name, "type": entity.type},
        "window": {"from_rank": from_rank, "to_rank": to_rank},
        "world_id": world_id,
        "edges": edges,
        "prop_changes": prop_changes,
        "label_changes": label_changes,
    }


def compare_worlds(
    session: Session,
    uid: str,
    world_a: str = "W0",
    world_b: str = "W1",
    *,
    novel_id: str,
    resolved_uids: dict[str, str] | None = None,
) -> dict:
    """Compare an entity's properties and edges across two world lines.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        uid: Entity UID to compare; e.g. ``uid="uid-linye-01"``.
        world_a: First local or storage-world identifier; e.g. ``world_a="林越"``.
        world_b: Second local or storage-world identifier; e.g. ``world_b="林越"``.
        novel_id: Novel that owns the entity and both worlds; e.g. ``novel_id="tcjbf"``.

    Returns:

        A dictionary containing the entity projection and per-world data.

    Raises:
        ValueError: If the novel scope or entity is invalid.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = compare_worlds(session=neo4j_session, uid="uid-linye-01", world_a="tcjbf", world_b="tcjbf", novel_id="tcjbf")"""
    validate_scope_id(novel_id, field="novel_id")
    entity = get_entity_by_uid(session, uid, novel_id=novel_id)
    result = {"entity": {"uid": entity.uid, "name": entity.name, "type": entity.type},
              "worlds": {}}

    for world_id in [world_a, world_b]:
        world_uid = (resolved_uids or {}).get(world_id, uid)
        world_data = {"properties": {}, "edges": [], "labels": []}

        # Labels in this world
        label_result = session.run(
            """
            MATCH (n:Entity {uid: $uid, novel_id: $novel_id})-[r:HAS_LABEL]->(l:Label)
            WHERE l.novel_id = $novel_id AND r.world_id = $world_id
              AND r.is_valid = true AND r.action = 'add'
            RETURN l.name AS name, 'add' AS action, min(r.story_from) AS sr
            ORDER BY sr, name
            """,
            uid=world_uid,
            novel_id=novel_id,
            world_id=world_id,
        )
        for lr in label_result:
            world_data["labels"].append({
                "name": lr["name"],
                "action": lr["action"],
                "story_from": lr["sr"],
            })

        # Latest property values in this world
        hist_result = session.run(
            """
            MATCH (n:Entity {uid: $uid, novel_id: $novel_id})-[:HAS_HISTORY]->(h:PropHistory)
            WHERE h.novel_id = $novel_id AND h.world_id = $world_id
            RETURN h.property_uid AS property_uid, h.canonical_key AS pk, h.ver AS ver, h
            """,
            uid=world_uid,
            novel_id=novel_id,
            world_id=world_id,
        )
        for rec in hist_result:
            pk = rec["pk"]
            h = dict(rec["h"])
            last_arr = h.get(f"v{rec['ver']}")
            if last_arr:
                prop = parse_prop(last_arr)
                if prop:
                    add_property_projection(world_data["properties"], pk, {
                        "property_uid": rec["property_uid"],
                        "values": prop["values"],
                        "is_valid": prop["is_valid"],
                        "story_from": prop["story_from"],
                        "reveal_at": prop["reveal_at"],
                    })

        # Edges in this world
        edge_result = session.run(
            """
            MATCH (n:Entity {uid: $uid, novel_id: $novel_id})-[r]->(m:Entity {novel_id: $novel_id})
            WHERE type(r) <> 'HAS_HISTORY' AND type(r) <> 'HAS_ALIAS' AND type(r) <> 'HAS_LABEL'
              AND r.novel_id = $novel_id AND r.world_id = $world_id
            RETURN type(r) AS rel, r.role AS role, r.description AS desc,
                   r.story_from AS sr, m.name AS target, 'outgoing' AS dir
            UNION
            MATCH (m:Entity {novel_id: $novel_id})-[r]->(n:Entity {uid: $uid, novel_id: $novel_id})
            WHERE type(r) <> 'HAS_HISTORY' AND type(r) <> 'HAS_ALIAS' AND type(r) <> 'HAS_LABEL'
              AND r.novel_id = $novel_id AND r.world_id = $world_id
            RETURN type(r) AS rel, r.role AS role, r.description AS desc,
                   r.story_from AS sr, m.name AS target, 'incoming' AS dir
            """,
            uid=world_uid,
            novel_id=novel_id,
            world_id=world_id,
        )
        for rec in edge_result:
            world_data["edges"].append({
                "relation": rec["rel"],
                "direction": rec["dir"],
                "target": rec["target"],
                "role": rec["role"] or "",
                "description": rec["desc"] or "",
                "story_from": rec["sr"],
            })

        result["worlds"][world_id] = world_data

    return result


def get_edge_by_uid(
    session: Session, uid: str, *, novel_id: str, world_id: str = ""
) -> dict | None:
    """Return a single edge by uid with full metadata.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        uid: Edge UID to load; e.g. ``uid="uid-linye-01"``.
        novel_id: Novel that owns the edge; e.g. ``novel_id="tcjbf"``.
        world_id: Optional storage-qualified world identity.  When supplied,
            lookup is exact to that world instead of selecting an arbitrary edge
            sharing the UID across world lines.

    Returns:

        A dictionary with UID, relation, endpoint, validity, temporal, and
        event metadata, or ``None`` when the edge is absent from ``novel_id``.

    Raises:
        ValueError: If ``novel_id`` is empty or malformed.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = get_edge_by_uid(session=neo4j_session, uid="uid-linye-01", novel_id="tcjbf")"""
    validate_scope_id(novel_id, field="novel_id")
    world_clause = " AND r.world_id = $world_id" if world_id else ""
    result = session.run(
        f"""
        MATCH (a:Entity {{novel_id: $novel_id}})-[r {{novel_id: $novel_id}}]->(b:Entity {{novel_id: $novel_id}})
        WHERE r.uid = $uid{world_clause}
        RETURN r.uid AS uid, type(r) AS relation, r.role AS role, r.description AS description,
               r.valid_from AS valid_from, r.valid_until AS valid_until, r.is_valid AS is_valid,
               r.world_id AS world_id, r.story_from AS story_from, r.story_until AS story_until,
               r.revealed_at AS revealed_at, r.event_uid AS event_uid,
               a.uid AS source_uid, a.name AS source_name,
               b.uid AS target_uid, b.name AS target_name
        """,
        uid=uid,
        novel_id=novel_id,
        **({"world_id": world_id} if world_id else {}),
    )
    record = result.single()
    if not record:
        return None
    data = dict(record)
    return {
        "uid": data["uid"],
        "relation": data["relation"],
        "role": data["role"] or "",
        "description": data["description"] or "",
        "source_uid": data["source_uid"],
        "source_name": data["source_name"],
        "target_uid": data["target_uid"],
        "target_name": data["target_name"],
        "valid_from": display_chapter(data["valid_from"] or ""),
        "valid_until": display_chapter(data["valid_until"] or ""),
        "is_valid": data["is_valid"] if data["is_valid"] is not None else True,
        "world_id": data.get("world_id") or "",
        "story_from": data.get("story_from") or 0,
        "story_until": data.get("story_until") or "",
        "revealed_at": [display_chapter(ch) for ch in (data.get("revealed_at") or [])],
        "event_uid": data.get("event_uid") or "",
    }


def get_property_keys(session: Session, uid: str, *, novel_id: str) -> dict:
    """Return entity info and property keys grouped by world_id.

    Args:
        session: Open Neo4j session supplied by the caller. This read helper neither commits nor closes it; the surrounding graph operation owns its transaction and lifecycle.
        uid: Entity UID to inspect; e.g. ``uid="uid-linye-01"``.
        novel_id: Novel that owns the entity and property slots; e.g. ``novel_id="tcjbf"``.

    Returns:

        A dictionary with the entity projection and world-grouped property
        slot metadata. Missing entities return a mapping whose ``entity`` value is ``None`` and whose ``worlds`` value is an empty mapping.

    Raises:
        ValueError: If ``novel_id`` is empty or malformed.

    Example:
        The graph operation opens the session and owns its transaction:
        with graph_driver.session() as neo4j_session:
            result = get_property_keys(session=neo4j_session, uid="uid-linye-01", novel_id="tcjbf")"""
    validate_scope_id(novel_id, field="novel_id")
    entity_result = session.run(
        "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) "
        "RETURN n.uid AS uid, n.name AS name, n.type AS type",
        uid=uid,
        novel_id=novel_id,
    )
    ent = entity_result.single()
    if not ent:
        return {"entity": None, "worlds": {}}
    entity_info = {"uid": ent["uid"], "name": ent["name"], "type": ent["type"]}

    prop_result = session.run(
        """
        MATCH (n:Entity {uid: $uid, novel_id: $novel_id})-[:HAS_HISTORY]->(h:PropHistory)
        WHERE h.novel_id = $novel_id
        RETURN h.property_uid AS property_uid, h.canonical_key AS canonical_key,
               h.active_aliases AS active_aliases, h.world_id AS world_id
        ORDER BY world_id, canonical_key, property_uid
        """,
        uid=uid,
        novel_id=novel_id,
    )
    worlds: dict[str, dict] = {}
    for rec in prop_result:
        wid = rec["world_id"] or ""
        if wid not in worlds:
            world_label = ""
            w_rec = session.run(
                "MATCH (w:World {world_id: $wid, novel_id: $novel_id}) "
                "RETURN w.label AS label",
                wid=wid,
                novel_id=novel_id,
            ).single()
            if w_rec:
                world_label = w_rec["label"] or ""
            worlds[wid] = {"label": world_label, "properties": []}
        worlds[wid]["properties"].append({
            "property_uid": rec["property_uid"],
            "canonical_key": rec["canonical_key"],
            "active_aliases": list(rec["active_aliases"] or []),
        })

    return {"entity": entity_info, "worlds": worlds}
