"""Memory Reader — high-level read API for LLM agents.

Design:
  - 探索层：search(query) → 文本进来，候选 uid 出去，LLM 自己判断是不是目标
  - 精准层：recall/explore/connect/trace/discover_event(uid) → uid 进来，结构化信息出去
"""

import logging
from typing import Sequence, cast

import graphMemory.config as _cfg
from graphMemory.embedding.embedder import Embedder
from graphMemory.models.dataclasses import AliasInfo, EntityInfo, FactInfo
from graphMemory.middleware.entity_matcher import _node_to_entity_info, _nodes_to_alias_infos
from graphMemory.middleware.label_sync import get_active_labels
from graphMemory.middleware.property_timeline import (
    add_property_projection, compact_property_projection, project_property_history,
)
from graphMemory.middleware.merge_references import MergeReferences, follow_reference, read_merge_references
from graphMemory.middleware.merge_scope import find_entity_merge_worlds
from graphMemory.tools.read_tools import (
    compare_worlds,
    discover_event_candidates,
    get_edge_by_uid,
    get_edges_between,
    get_entity_by_uid,
    get_event,
    get_event_timeline,
    get_facts,
    get_paths,
    get_property_history,
    get_property_keys,
    get_related,
    get_timeline,
    list_worlds,
    recall_during,
    window_query,
)
from graphMemory.scope import local_world_id, storage_world_id, validate_scope_id
from graphMemory.utils.helpers import chapter_profile_value, normalize_chapter

logger = logging.getLogger(__name__)

_SOURCE_PRIORITY = {"name": 0, "alias": 1, "bm25": 2, "semantic": 3}
_LUCENE_RESERVED = frozenset(r'+-&|!(){}[]^"~*?:\/')


def _escape_fulltext_query(query: str) -> str:
    """Treat agent-provided text as terms, not Lucene query syntax.

    ``db.index.fulltext.queryNodes`` parses its argument with Lucene's query
    parser.  Entity surfaces commonly contain punctuation such as ``/``; passing
    those values verbatim can raise and poison the surrounding chapter
    transaction.  Escaping each reserved character preserves fuzzy term search
    while preventing accidental query-language fragments.

    Args:
        query: ``str``

    Returns:

        ``str`` value

    Example:
        ``result = _escape_fulltext_query(query="旧钥匙")``"""

    return "".join(f"\\{char}" if char in _LUCENE_RESERVED else char for char in query)


def _format_path(node_path: list[str], edge_details: list[dict]) -> str:
    """Format a graph path into readable text.

    Example: "方源 -[BELONGS_TO (核心成员)]-> 蛊修联盟 -[HOSTILE_TO]-> 天庭"

    Args:
        node_path: ``list[str]``
        edge_details: ``list[dict]``

    Returns:

        ``str`` value

    Example:
        ``result = _format_path(node_path="tcjbf", edge_details={})``"""
    if not node_path or not edge_details:
        parts = [f"[{r['relation']}]" for r in edge_details]
        return " -> ".join(parts) if parts else ""

    segments = []
    for i, edge in enumerate(edge_details):
        source, target = node_path[i:i+2]
        if edge.get("direction") == "incoming":
            source, target = target, source
        seg = f"{source}"
        role = f" ({edge['role']})" if edge.get("role") else ""
        desc = f" {edge['description']}" if edge.get("description") else ""
        seg += f" -[{edge['relation']}{role}]{desc}-> {target}"
        segments.append(seg)
    return "  |  ".join(segments) if len(segments) > 1 else (segments[0] if segments else "")


def _format_timeline_event(ev: dict) -> str:
    """Format a single timeline event into readable text.

    Args:
        ev: ``dict``

    Returns:

        ``str`` value

    Example:
        ``result = _format_timeline_event(ev={})``"""
    t = ev["type"]
    d = ev["detail"]

    if t == "prop_set":
        return f"{d['key']} = {d.get('value', d.get('values', []))}"
    if t == "prop_updated":
        old = d.get("from", [])
        new = d.get("to", d.get("value", []))
        return f"{d['key']}: {old} -> {new}"
    if t == "prop_invalidated":
        return f"{d['key']} ended at story rank {d.get('story_until', '')}"
    if t == "label_added":
        return f"+ {d['label']}"
    if t == "label_invalidated":
        return f"- {d['label']}"
    if t == "fact_created":
        arrow = "->" if d.get("direction") == "outgoing" else "<-"
        role = f" ({d['role']})" if d.get("role") else ""
        desc = f"  {d['description']}" if d.get("description") else ""
        return f"{arrow}[{d['relation']}{role}] {d.get('target', d.get('source', ''))}{desc}"
    if t == "fact_invalidated":
        arrow = "x->" if d.get("direction") == "outgoing" else "<-x"
        role = f" ({d['role']})" if d.get("role") else ""
        desc = f"  {d['description']}" if d.get("description") else ""
        return f"{arrow}[{d['relation']}{role}] {d.get('target', d.get('source', ''))}{desc}"
    return str(d)


def _format_entity_brief(entity) -> dict:
    """Format an EntityInfo to the brief search-result shape.

    Args:
        entity: ``EntityInfo`` selected by a search tier, including its UID, display name, type, aliases, summary and match metadata; e.g. the ``EntityInfo`` for 林越 returned from the chapter-12 inventory search.

    Returns:

        ``dict`` value

    Example:
        ``brief = _format_entity_brief(linye_entity_info)`` produces a mapping with ``uid``, ``name``, ``type``, ``aliases``, ``summary``, ``match_source`` and ``score`` for the chapter-12 林越 search hit."""
    return {
        "uid": entity.uid,
        "name": entity.name,
        "type": entity.type,
        "aliases": [a.name for a in entity.aliases],
        "summary": entity.summary,
        "match_source": entity.match_source or "",
        "score": entity.match_score or 0,
    }


def _merge_into(entity, best_by_uid: dict) -> bool:
    """Insert *entity* into *best_by_uid* keyed by uid.  Higher-priority sources
    (lower _SOURCE_PRIORITY) and higher scores win ties.  Returns True iff this
    entity was newly inserted (no prior entry for this uid).

    Args:
        entity: ``EntityInfo`` selected by a search tier, including its UID, display name, type, aliases, summary and match metadata; e.g. the ``EntityInfo`` for 林越 returned from the chapter-12 inventory search.
        best_by_uid: Mutable UID-to-``EntityInfo`` result map shared by the search tiers; a new candidate replaces an existing one only when its source priority or score is better.

    Returns:

        ``bool`` value

    Example:
        ``best = {}; inserted = _merge_into(linye_name_hit, best); inserted`` is ``True`` the first time the chapter-12 林越 UID is seen, and a later alias hit updates the winner only if its source priority/score is better."""
    existing = best_by_uid.get(entity.uid)
    if existing is None:
        best_by_uid[entity.uid] = entity
        return True
    new_prio = _SOURCE_PRIORITY.get(entity.match_source, 99)
    old_prio = _SOURCE_PRIORITY.get(existing.match_source, 99)
    if new_prio < old_prio or (
        new_prio == old_prio and entity.match_score > existing.match_score
    ):
        best_by_uid[entity.uid] = entity
    return False


def _search_name_tier(
    session,
    query: str,
    entity_type: str | None,
    *,
    novel_id: str,
    world_id: str,
) -> list:
    """Run the definitive exact-name entity search tier.

    Args:
        session: Open Neo4j session or transaction owned by the surrounding MemoryReader operation; this helper performs a scoped read and does not close it.
        query: Exact entity name to match; e.g. ``query="旧钥匙"``.
        entity_type: Optional entity type filter; e.g. ``entity_type="人物"``.
        novel_id: Novel scope for the entity and alias reads; e.g. ``novel_id="tcjbf"``.
        world_id: Tenant-scoped storage world identifier for projection; e.g. ``world_id="W0"``.

    Returns:

        Entity-info records tagged with the ``name`` match source.

    Example:
        ``name_hits = _search_name_tier(session=graph_read_session, query="林越", entity_type="人物", novel_id="tcjbf", world_id="W0")`` runs the definitive exact-name tier for the chapter-12 entity inventory."""
    type_where = "AND n.type = $type" if entity_type else ""
    params = {"name": query, "novel_id": novel_id}
    if entity_type:
        params["type"] = entity_type
    result = session.run(
        f"MATCH (n:Entity {{novel_id: $novel_id, name: $name}}) "
        f"WHERE 1=1 {type_where} "
        f"OPTIONAL MATCH (n)-[:HAS_ALIAS]->(a:Alias) "
        f"RETURN n, collect(a) AS alias_nodes",
        **params,
    )
    return [
        _node_to_entity_info(
            record["n"],
            score=1.0,
            source="name",
            aliases=_nodes_to_alias_infos(record.get("alias_nodes", [])),
            session=session,
            world_id=world_id,
            novel_id=novel_id,
        )
        for record in result
    ]


def _search_alias_tier(
    session,
    query: str,
    entity_type: str | None,
    *,
    novel_id: str,
    world_id: str,
) -> list:
    """Run exact active-alias matching for one novel.

    Args:
        session: Open Neo4j session or transaction owned by the surrounding MemoryReader operation; this helper performs a scoped read and does not close it.
        query: Exact alias name to match; e.g. ``query="旧钥匙"``.
        entity_type: Optional entity type filter; e.g. ``entity_type="人物"``.
        novel_id: Novel scope for the entity and alias reads; e.g. ``novel_id="tcjbf"``.
        world_id: Tenant-scoped storage world identifier for projection; e.g. ``world_id="W0"``.

    Returns:

        Entity-info records tagged with the ``alias`` match source.

    Example:
        ``alias_hits = _search_alias_tier(session=graph_read_session, query="陈掌柜", entity_type="人物", novel_id="tcjbf", world_id="W0")`` finds a chapter-12 entity through its previously registered alias."""
    type_where = "AND n.type = $type" if entity_type else ""
    result = session.run(
        f"MATCH (n:Entity {{novel_id: $novel_id}})-[:HAS_ALIAS]->"
        f"(a:Alias {{novel_id: $novel_id, name: $name}}) WHERE 1=1 "
        f"{type_where} "
        f"OPTIONAL MATCH (n)-[:HAS_ALIAS]->(a2:Alias) "
        f"RETURN n, collect(a2) AS alias_nodes",
        novel_id=novel_id,
        name=query,
        type=entity_type,
    )
    return [
        _node_to_entity_info(
            record["n"],
            score=1.0,
            source="alias",
            aliases=_nodes_to_alias_infos(record.get("alias_nodes", [])),
            session=session,
            world_id=world_id,
            novel_id=novel_id,
        )
        for record in result
    ]


def _search_bm25_tier(
    session,
    query: str,
    entity_type: str | None,
    limit: int,
    *,
    novel_id: str,
    world_id: str,
) -> list:
    """Run the fail-soft BM25 full-text search tier.

    Args:
        session: Open Neo4j session or transaction owned by the surrounding MemoryReader operation; this helper performs a scoped read and does not close it.
        query: User or agent search text; e.g. ``query="旧钥匙"``.
        entity_type: Optional entity type filter; e.g. ``entity_type="人物"``.
        limit: Maximum number of full-text candidates; e.g. ``limit=5``.
        novel_id: Novel scope for the indexed nodes and aliases; e.g. ``novel_id="tcjbf"``.
        world_id: Tenant-scoped storage world identifier for projection; e.g. ``world_id="W0"``.

    Returns:

        BM25 entity candidates, or an empty list when the full-text index is
        unavailable or rejects the escaped query.

    Example:
        ``text_hits = _search_bm25_tier(session=graph_read_session, query="青石巷交锋", entity_type="事件", limit=5, novel_id="tcjbf", world_id="W0")`` retrieves full-text event candidates for the chapter-12 review."""
    type_condition = "AND node.type = $type" if entity_type else ""
    params = {
        "search_query": _escape_fulltext_query(query),
        "threshold": _cfg.MEMORY_SEARCH_BM25_THRESHOLD,
        "limit": limit,
        "novel_id": novel_id,
    }
    if entity_type:
        params["type"] = entity_type
    try:
        result = session.run(
            "CALL db.index.fulltext.queryNodes('entity_search', $search_query) "
            "YIELD node, score "
            "WHERE score > $threshold AND node.novel_id = $novel_id "
            + type_condition
            + " WITH node, score "
            "OPTIONAL MATCH (node)-[:HAS_ALIAS]->(a:Alias) "
            "RETURN node, score, collect(a) AS alias_nodes "
            "ORDER BY score DESC LIMIT $limit",
            **params,
        )
        return [
            _node_to_entity_info(
                record["node"],
                score=record["score"],
                source="bm25",
                aliases=_nodes_to_alias_infos(record.get("alias_nodes", [])),
                session=session,
                world_id=world_id,
                novel_id=novel_id,
            )
            for record in result
        ]
    except Exception:
        logger.warning(
            "BM25 full-text search failed for query %r", query, exc_info=True
        )
        return []


def _search_semantic_tier(
    session,
    embedder: Embedder,
    query: str,
    entity_type: str | None,
    limit: int,
    *,
    novel_id: str,
    world_id: str,
) -> list:
    """Run the fail-soft semantic cosine-similarity search tier.

    Args:
        session: Open Neo4j session or transaction owned by the surrounding MemoryReader operation; this helper performs a scoped read and does not close it.
        embedder: Embedder used to convert the query into a vector; e.g. ``embedder=embedder``.
        query: User or agent search text; e.g. ``query="旧钥匙"``.
        entity_type: Optional entity type filter; e.g. ``entity_type="人物"``.
        limit: Maximum number of semantic candidates; e.g. ``limit=5``.
        novel_id: Novel scope for the indexed nodes and aliases; e.g. ``novel_id="tcjbf"``.
        world_id: Tenant-scoped storage world identifier for projection; e.g. ``world_id="W0"``.

    Returns:

        Semantic entity candidates, or an empty list when embedding or vector
        search is unavailable.

    Example:
        ``semantic_hits = _search_semantic_tier(session=graph_read_session, embedder=embedder, query="林越在青石巷追问旧钥匙来源", entity_type="事件", limit=5, novel_id="tcjbf", world_id="W0")`` retrieves semantically related event candidates for chapter 12."""
    try:
        embedding = embedder.embed(query)
    except Exception:
        embedding = None
    if not embedding:
        return []

    type_condition = "AND node.type = $type" if entity_type else ""
    params = {
        "embedding": embedding,
        "threshold": _cfg.MEMORY_SEARCH_SEMANTIC_THRESHOLD,
        "limit": limit,
        "novel_id": novel_id,
    }
    if entity_type:
        params["type"] = entity_type
    try:
        result = session.run(
            "MATCH (node:Entity) "
            "WHERE node.embedding IS NOT NULL AND node.novel_id = $novel_id "
            "WITH node, vector.similarity.cosine(node.embedding, $embedding) AS score "
            "WHERE score > $threshold "
            + type_condition
            + " OPTIONAL MATCH (node)-[:HAS_ALIAS]->(a:Alias) "
            "RETURN node, score, collect(a) AS alias_nodes "
            "ORDER BY score DESC LIMIT $limit",
            **params,
        )
        return [
            _node_to_entity_info(
                record["node"],
                score=record["score"],
                source="semantic",
                aliases=_nodes_to_alias_infos(record.get("alias_nodes", [])),
                session=session,
                world_id=world_id,
                novel_id=novel_id,
            )
            for record in result
        ]
    except Exception:
        logger.warning(
            "Semantic search failed for query %r", query, exc_info=True
        )
        return []


class MemoryReader:
    """Provide deterministic, tenant-scoped graph read operations.

    Args:
        session: Open Neo4j session or chapter transaction scope used for scoped reads; the MemoryReader does not own or close a caller-provided scope.
        embedder: Embedder used by the semantic search tier; e.g. ``embedder=embedder``.

    Example:
        ``reader = MemoryReader(graph_read_session, embedder); result = reader.search("林越", "人物", novel_id="tcjbf", world_id="W0")``"""

    def __init__(self, session, embedder: Embedder):
        """Initialize instance state and validate constructor inputs.

        Args:
            session: Session or chapter transaction scope used by this reader; caller-owned session lifetime remains with the surrounding graph operation.
            embedder: Optional embedder used for semantic search; the reader retains it for the lifetime of its scoped session.

        Returns:

            ``None``; construction stores the session and embedder on the instance.

        Example:
            ``reader = MemoryReader(graph_read_session, embedder)``"""
        self._session = session
        self._embedder = embedder

    def read_assertions(self, identities: list[str], *, novel_id: str, world_id: str,
                        chapter: str | None = None) -> list[dict]:
        """Read statement-part references; the composition layer supplies originals.

        Uses this reader's existing context and tenant scope; never opens a second
        session or reads workspace data. Missing provenance remains absent.
        """
        from graphMemory.assertions import read_assertions
        validate_scope_id(novel_id, field="novel_id")
        return read_assertions(self._session, novel_id, identities, world_id, chapter=chapter)

    def _require_entity_novel(self, uid: str, novel_id: str) -> None:
        """Run the internal ``require entity novel`` step.

        Args:
            uid: ``str``
            novel_id: ``str``

        Returns:

            ``None``; construction stores the session and embedder on the instance.

        Example:
            ``reader._require_entity_novel(uid="uid-linye-01", novel_id="tcjbf")`` validates that the UID belongs to the chapter-12 tcjbf graph before reading its history."""
        validate_scope_id(novel_id, field="novel_id")
        record = self._session.run(
            "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) RETURN n.uid AS uid",
            uid=uid,
            novel_id=novel_id,
        ).single()
        if record is None:
            raise ValueError(f"Entity {uid!r} not found in novel {novel_id!r}")

    def _merge_references(self, novel_id: str, world_id: str | None, chapter=None) -> MergeReferences:
        validate_scope_id(novel_id, field="novel_id")
        return read_merge_references(
            self._session, novel_id=novel_id,
            storage_world=storage_world_id(novel_id, world_id) if world_id else None,
            chapter=chapter,
        )

    def resolve_entity_names(
        self,
        uids: Sequence[str],
        *,
        novel_id: str,
        world_id: str,
        chapter: str | None = None,
    ) -> dict[str, str]:
        """Resolve many entity UIDs to names in one novel/world-scoped read.

        The UID-to-UID merge redirect is world-scoped, while the surviving
        entity node is novel-scoped.  Resolve redirects once for the selected
        world and then fetch every surviving node with one ``IN`` query.  This
        is intentionally a name-only projection for presentation callers; it
        does not perform full ``recall`` work (properties, labels, or edges).

        Args:
            uids: Entity UIDs to resolve; duplicates and blank values are
                ignored.
            novel_id: Novel tenant whose entities may be returned.
            world_id: Local world used to select merge redirects.
            chapter: Optional inclusive chapter cutoff for dated display names.

        Returns:
            A mapping from each input UID found in the selected novel to its
            display name.  Missing or retired UIDs are omitted.  An empty input
            returns an empty mapping without touching the graph.

        Raises:
            ValueError: If the novel or world scope is invalid.
        """
        validate_scope_id(novel_id, field="novel_id")
        validate_scope_id(world_id, field="world_id")
        requested = tuple(dict.fromkeys(
            uid.strip() for uid in uids
            if isinstance(uid, str) and uid.strip()
        ))
        if not requested:
            return {}
        normalized_chapter = normalize_chapter(chapter) if chapter else None
        refs = self._merge_references(novel_id, world_id, normalized_chapter)
        canonical = {
            uid: follow_reference(refs.entities, uid)
            for uid in requested
        }
        rows = self._session.run(
            "MATCH (n:Entity {novel_id: $novel_id}) "
            "WHERE n.uid IN $uids "
            "RETURN n.uid AS uid, n.name AS name, "
            "n.profile_names AS profile_names",
            novel_id=novel_id,
            uids=list(dict.fromkeys(canonical.values())),
        )
        names: dict[str, str] = {}
        for row in rows:
            uid = row.get("uid")
            if not uid:
                continue
            name = str(row.get("name") or "")
            if normalized_chapter:
                name = chapter_profile_value(
                    row.get("profile_names") or [], normalized_chapter,
                ) or name
            if name:
                names[str(uid)] = name
        return {
            uid: names[resolved]
            for uid, resolved in canonical.items()
            if resolved in names
        }

    def resolve_entity_uid(self, uid: str, *, novel_id: str, world_id: str | None = None,
                           chapter: str | None = None) -> str:
        """Resolve the live novel identity, including any scoped historical mapping."""
        return follow_reference(self._merge_references(novel_id, world_id, chapter).entities, uid)

    def resolve_fact_uid(self, uid: str, *, novel_id: str, world_id: str) -> str:
        """Resolve a superseded fact UID inside the selected world."""
        return follow_reference(self._merge_references(novel_id, world_id).edges, uid)

    def resolve_property_uid(self, uid: str, *, novel_id: str, world_id: str) -> str:
        """Resolve a superseded property-slot UID inside the selected world."""
        return follow_reference(self._merge_references(novel_id, world_id).properties, uid)

    def resolve_version_uid(self, uid: str, *, novel_id: str, world_id: str) -> str:
        """Resolve a superseded property-version UID inside the selected world."""
        return follow_reference(self._merge_references(novel_id, world_id).versions, uid)

    def _redirect_hits(self, hits, novel_id: str, refs: MergeReferences):
        if not refs.entities:
            return list(hits)
        from dataclasses import replace

        distinct = {}
        for hit in hits:
            uid = follow_reference(refs.entities, hit.uid)
            if uid != hit.uid:
                canonical = get_entity_by_uid(self._session, uid, novel_id=novel_id)
                hit = replace(canonical, match_source=hit.match_source, match_score=hit.match_score)
            _merge_into(hit, distinct)
        return list(distinct.values())

    def _aliases_after_merges(self, entity, novel_id: str, refs: MergeReferences) -> list[AliasInfo]:
        """Project the absorbed names as aliases only in worlds that merged them."""
        from dataclasses import replace

        aliases = list(entity.aliases)
        for old_uid in refs.entities:
            if old_uid in refs.retired_entities:
                continue
            if follow_reference(refs.entities, old_uid) != entity.uid:
                continue
            old = get_entity_by_uid(self._session, old_uid, novel_id=novel_id)
            reveal = refs.entity_reveals[old_uid]
            parent = refs.entities[old_uid]
            while parent in refs.entities:
                reveal = max(reveal, refs.entity_reveals[parent])
                parent = refs.entities[parent]
            aliases.extend(
                replace(alias, valid_from=max(reveal, normalize_chapter(alias.valid_from) or ""))
                for alias in old.aliases if alias.name != entity.name
                and (not alias.valid_until or normalize_chapter(alias.valid_until) > reveal)
            )
            if old.name and old.name != entity.name:
                aliases.append(AliasInfo(uid=old_uid, name=old.name, valid_from=reveal))
        distinct = {(item.name, item.valid_from, item.valid_until, item.story_from, item.story_until): item
                    for item in aliases}
        return list(distinct.values())

    # ── 探索层 ─────────────────────────────────────────────

    def search_exact(self, query: str, *, novel_id: str, world_id: str = "",
                     chapter: str | None = None) -> list[EntityInfo]:
        """Return all exact name/alias identities, never fuzzy suggestions.

        Args:
            query: Literal canonical name or alias to resolve.
            novel_id: Required tenant scope; no cross-novel lookup is performed.
            world_id: Local world scope used to project the matching entities.

        Returns:
            UID-deduplicated EntityInfo records, including every exact candidate
            so a read caller can distinguish absence from genuine ambiguity.
            No embeddings, model calls, graph writes or transaction commits occur.

        Raises:
            ValueError: The novel scope is invalid.
            Exception: The caller-owned graph session cannot complete the read.
        """
        validate_scope_id(novel_id, field="novel_id")
        scoped_world = storage_world_id(novel_id, world_id) if world_id else ""
        results = self._exact_identities(query, novel_id, scoped_world)
        return self._redirect_hits(results, novel_id, self._merge_references(novel_id, world_id, chapter)) if (
            world_id and results
        ) else results

    def _exact_identities(self, query: str, novel_id: str, world_id: str) -> list[EntityInfo]:
        """Union exact tiers by UID while preserving name-before-alias order.

        The caller supplies a validated novel and storage-world scope and owns
        the graph transaction. Multiple different UIDs are never collapsed.
        """
        hits = {}
        for tier in (_search_name_tier, _search_alias_tier):
            for entity in tier(self._session, query, None, novel_id=novel_id, world_id=world_id):
                hits.setdefault(entity.uid, entity)
        return list(hits.values())

    def search(self, query: str, type: str = None, limit: int = 10,
               *, novel_id: str, world_id: str = "", chapter: str | None = None) -> dict:
        """Search one novel through the four entity-match tiers.

        One exact name UID is definitive. Multiple exact name UIDs are all
        returned as candidates. Without a name hit only a unique alias resolves.

        Args:
            query: Search text; e.g. ``query="旧钥匙"``.
            type: Optional entity type filter; e.g. ``type="人物"``.
            limit: Candidate cap, except that every ambiguous exact name is retained.
            novel_id: Novel in which the search is scoped; e.g. ``novel_id="tcjbf"``.
            world_id: Optional local world-line filter; e.g. ``world_id="W0"``.

        Returns:

            A dictionary containing an optional ``match`` and candidate list.

        Example:
            ``result = reader.search(query="林越", type="人物", limit=5, novel_id="tcjbf", world_id="W0")`` searches chapter-12 memory by canonical name, alias, full text and embedding tiers."""
        validate_scope_id(novel_id, field="novel_id")
        session = self._session
        scoped_world = storage_world_id(novel_id, world_id) if world_id else ""
        name_hits = _search_name_tier(
            session,
            query,
            type,
            novel_id=novel_id,
            world_id=scoped_world,
        )
        alias_hits: list = []
        best_by_uid: dict = {}

        # Alias hits are tracked separately because a unique alias is a
        # definitive ``match`` while BM25/semantic hits remain candidates.
        for entity in _search_alias_tier(
            session,
            query,
            type,
            novel_id=novel_id,
            world_id=scoped_world,
        ):
            if _merge_into(entity, best_by_uid):
                alias_hits.append(entity)

        for entity in _search_bm25_tier(
            session,
            query,
            type,
            limit,
            novel_id=novel_id,
            world_id=scoped_world,
        ):
            _merge_into(entity, best_by_uid)

        for entity in _search_semantic_tier(
            session,
            self._embedder,
            query,
            type,
            limit,
            novel_id=novel_id,
            world_id=scoped_world,
        ):
            _merge_into(entity, best_by_uid)

        if world_id and (name_hits or best_by_uid):
            refs = self._merge_references(novel_id, world_id, chapter)
            name_hits = self._redirect_hits(name_hits, novel_id, refs)
            alias_hits = self._redirect_hits(alias_hits, novel_id, refs)
            best_by_uid = {hit.uid: hit for hit in self._redirect_hits(best_by_uid.values(), novel_id, refs)}
        ranked = sorted(
            best_by_uid.values(),
            key=lambda c: (_SOURCE_PRIORITY.get(c.match_source, 99), -(c.match_score or 0)),
        )
        candidates = ranked[:limit]

        match = None
        if len(name_hits) == 1:
            match = _format_entity_brief(name_hits[0])
        elif len(name_hits) > 1:
            exact_ids = {item.uid for item in name_hits}
            others = [item for item in ranked if item.uid not in exact_ids]
            candidates = [*name_hits, *others[:max(0, limit - len(name_hits))]]
        elif len(alias_hits) == 1:
            match = _format_entity_brief(alias_hits[0])

        return {
            "match": match,
            "candidates": [_format_entity_brief(c) for c in candidates],
        }

    # ── 精准层 ─────────────────────────────────────────────

    def _current_properties(self, uid: str, *, novel_id: str, storage_world: str,
                            chapter: str | None = None, anchor_rank: int | None = None) -> dict:
        """Select the version of each property in force at the requested point.

        Shared by ``recall`` and ``list_properties`` so a single entity cannot
        report two different "current" values depending on which tool asked.
        ``storage_world`` is already tenant-scoped; callers hold that conversion.

        Args:
            uid: ``str``
            novel_id: ``str``
            storage_world: ``str``
            chapter: ``str``
            anchor_rank: ``int``

        Returns:

            ``dict`` value

        Example:
            ``props = reader._current_properties(uid="uid-linye-01", novel_id="tcjbf", storage_world=storage_world_id("tcjbf", "W0"), chapter="ch.00012", anchor_rank=12000000)`` reads 林越 properties at the chapter-12 reveal boundary and story rank."""

        history = get_property_history(
            self._session,
            entity_uid=uid,
            world_id=storage_world,
            novel_id=novel_id,
        )
        chapter = normalize_chapter(chapter) if chapter else None
        current = {}
        for slot in history.get("properties", []):
            key = slot["canonical_key"]
            versions = project_property_history(
                slot.get("versions", []), chapter=chapter,
            )
            best = None
            for version in versions or ():
                if anchor_rank is None and not version["is_valid"]:
                    continue
                # Story gate: skip if not yet happened or already expired
                if anchor_rank is not None:
                    if version["story_from"] > anchor_rank:
                        continue
                    story_until = version.get("story_until")
                    if story_until and story_until <= anchor_rank:
                        continue
                if best is None or version["story_from"] > best["story_from"]:
                    best = version
            if best:
                add_property_projection(current, key, {
                    "property_uid": slot["property_uid"],
                    "canonical_key": key,
                    "active_aliases": list(slot.get("active_aliases") or []),
                    "values": best["values"],
                    "story_from": best["story_from"],
                    "story_until": best["story_until"],
                    "reveal_at": best["reveal_at"],
                    "version": best.get("version", 0),
                    "version_uid": best["version_uid"],
                    "end_revealed_at": best.get("end_revealed_at", ""),
                    "is_valid": True if chapter is not None or anchor_rank is not None else best["is_valid"],
                })
        return current

    def list_properties(self, uid: str, *, novel_id: str, world_id: str,
                        chapter: str = None) -> dict:
        """Return an entity's property keys with their current values only.

        Args:
            uid: Entity UID; e.g. ``uid="uid-linye-01"``.
            novel_id: Novel that owns the entity; e.g. ``novel_id="tcjbf"``.
            world_id: Local world-line identifier; e.g. ``world_id="W0"``.
            chapter: Optional narrative chapter filter; e.g. ``chapter=12``.

        Returns:

            A compact entity and current-property projection.

            The cheap read to take before writing a property.  A full ``recall`` on the
            protagonist is ~21.7k characters, of which properties are ~3% — the rest is
            edges and aliases — so using it to answer "which keys does this entity
            already have" costs about 30x what the question needs, and the agent
            rationally skips it.  This shape stays small as a novel grows: property
            *keys* saturate (林弦 reached 7 by ch.10 and gained none through ch.23)
            while it is the *versions* that accumulate, and versions are not returned
            here.  Use ``property_history`` when a key's past values are needed.

        Example:
            ``properties = reader.list_properties(uid="uid-linye-01", novel_id="tcjbf", world_id="W0", chapter="ch.00012")`` lists 林越 property slots visible by chapter 12."""

        uid = self.resolve_entity_uid(uid, novel_id=novel_id, world_id=world_id, chapter=chapter)
        self._require_entity_novel(uid, novel_id)
        entity = get_entity_by_uid(self._session, uid, novel_id=novel_id)
        current = self._current_properties(
            uid,
            novel_id=novel_id,
            storage_world=storage_world_id(novel_id, world_id),
            chapter=chapter,
        )
        return {
            "entity": {"uid": entity.uid, "name": entity.name, "type": entity.type},
            "properties": {
                key: compact_property_projection(value, (
                    "property_uid", "canonical_key", "active_aliases", "values",
                    "reveal_at", "version", "end_revealed_at",
                ))
                for key, value in current.items()
            },
        }

    def _chapter_profiles(
        self, uids: list[str], *, novel_id: str, chapter: str,
    ) -> dict[str, tuple[str, str]]:
        """Load dated entity names and summaries for a single chapter snapshot.

        Args:
            uids: Subject and visible neighbor UIDs resolved by the scoped read.
            novel_id: Tenant whose profile revisions can be consulted.
            chapter: Normalized, inclusive reveal cutoff.

        Returns:
            Each matched UID's dated name and summary. Empty values indicate
            that the snapshot has no evidence for that field.
        """
        rows = self._session.run(
            "MATCH (n:Entity {novel_id: $novel_id}) WHERE n.uid IN $uids "
            "RETURN n.uid AS uid, n.profile_names AS names, n.profile_summaries AS summaries",
            novel_id=novel_id, uids=list(dict.fromkeys(uids)),
        )
        return {
            row["uid"]: (
                chapter_profile_value(row.get("names") or [], chapter),
                chapter_profile_value(row.get("summaries") or [], chapter),
            )
            for row in rows
        }

    @staticmethod
    def _visible_chapter_aliases(aliases: list[AliasInfo], chapter: str) -> list[AliasInfo]:
        """Keep aliases with a known reveal and an active chapter interval.

        Args:
            aliases: Alias records for the already scoped entity.
            chapter: Normalized chapter cutoff.

        Returns:
            Aliases known by the cutoff whose chapter end has not arrived.
        """
        return [
            alias for alias in aliases
            if alias.valid_from and normalize_chapter(alias.valid_from) <= chapter
            and (not alias.valid_until or chapter < normalize_chapter(alias.valid_until))
        ]

    def recall(self, uid: str, *, novel_id: str, world_id: str,
               chapter: str | None = None, anchor_rank: int | None = None) -> dict:
        """Return a full entity snapshot with dual-axis temporal filtering.

        Args:
            uid: Entity UID to recall; e.g. ``uid="uid-linye-01"``.
            novel_id: Novel that owns the entity; e.g. ``novel_id="tcjbf"``.
            world_id: Local world identifier; e.g. ``world_id="W0"``.
            chapter: Optional reveal cutoff such as ``"ch.12"``. Dates bound
                the profile and aliases. A profile field with no dated evidence
                is empty, and a neighbor with no known name is identified by UID.
            anchor_rank: Optional story-time boundary; e.g. ``anchor_rank=12``.

        Returns:

            Entity, property, label, and relation data.

        Example:
            ``snapshot = reader.recall(uid="uid-linye-01", novel_id="tcjbf", world_id="W0", chapter="ch.00012", anchor_rank=12000000)`` returns 林越 current properties and edges at both chapter and story-time boundaries."""
        refs = self._merge_references(novel_id, world_id, chapter)
        uid = follow_reference(refs.entities, uid)
        self._require_entity_novel(uid, novel_id)
        world_id = storage_world_id(novel_id, world_id)
        chapter = normalize_chapter(chapter) if chapter else None
        entity = get_entity_by_uid(self._session, uid, novel_id=novel_id)

        facts = cast(list[FactInfo], get_facts(
            self._session, entity_uid=uid, summary_mode=False,
            novel_id=novel_id, world_id=world_id, chapter=chapter, anchor_rank=anchor_rank,
        ))
        name, summary = entity.name, entity.summary
        aliases = self._aliases_after_merges(entity, novel_id, refs)
        profiles = None
        if chapter is not None:
            profiles = self._chapter_profiles(
                [uid, *(fact.target["uid"] for fact in facts)], novel_id=novel_id, chapter=chapter,
            )
            name, summary = profiles.get(uid, ("", ""))
            aliases = self._visible_chapter_aliases(aliases, chapter)

        outgoing = []
        incoming = []
        for f in facts:
            neighbor = f.target
            neighbor_name = neighbor["name"] if profiles is None else (
                profiles.get(neighbor["uid"], ("", ""))[0] or neighbor["uid"]
            )
            if f.direction == "outgoing":
                outgoing.append({
                    "uid": f.uid,
                    "relation": f.relation,
                    "target": neighbor_name,
                    "role": f.role,
                    "description": f.description,
                    "valid_from": f.valid_from,
                    "valid_until": f.valid_until,
                    "story_from": f.story_from,
                    "story_until": f.story_until,
                })
            else:
                incoming.append({
                    "uid": f.uid,
                    "relation": f.relation,
                    "source": neighbor_name,
                    "role": f.role,
                    "description": f.description,
                    "valid_from": f.valid_from,
                    "valid_until": f.valid_until,
                    "story_from": f.story_from,
                    "story_until": f.story_until,
                })

        # Enrich properties with time metadata, filtered by dual-axis
        enriched_props = {}
        try:
            enriched_props = self._current_properties(
                uid,
                novel_id=novel_id,
                storage_world=world_id,
                chapter=chapter,
                anchor_rank=anchor_rank,
            )
        except Exception:
            # Direct Entity properties are a legacy cross-world cache and cannot
            # be used safely in a shared, multi-world graph.  Fail closed instead
            # of leaking another world's current value into this snapshot.
            logger.warning(
                "Property history lookup failed for %r; returning no properties",
                uid,
                exc_info=True,
            )
            enriched_props = {}

        # Labels with dual-axis filtering
        labels = get_active_labels(self._session, uid=uid, world_id=world_id,
                                   chapter=chapter, anchor_rank=anchor_rank)

        entity_valid_until = entity.valid_until
        entity_story_until = entity.story_until
        if (
            chapter
            and entity_valid_until
            and normalize_chapter(entity_valid_until) > normalize_chapter(chapter)
        ):
            entity_valid_until = ""
            entity_story_until = ""

        return {
            "entity": {
                "uid": entity.uid,
                "name": name,
                "type": entity.type,
                "aliases": [
                    {"name": a.name, "valid_from": a.valid_from,
                     "valid_until": a.valid_until,
                     "story_from": a.story_from,
                     "story_until": a.story_until}
                    for a in aliases
                ],
                "labels": labels,
                "properties": enriched_props,
                "story_from": entity.story_from,
                "story_until": entity_story_until,
                "summary": summary,
                "valid_from": entity.valid_from,
                "valid_until": entity_valid_until,
            },
            "relations": {
                "outgoing": outgoing,
                "incoming": incoming,
            },
        }

    def explore(
        self, uid: str, hops: int = 2, filters: list[str] = None, limit: int = 20,
        *, novel_id: str, world_id: str, chapter: str = None, anchor_rank: int = None,
    ) -> list[dict]:
        """BFS graph exploration with dual-axis temporal filtering.

        Each result includes a human-readable path_text field showing the full path
        with intermediate nodes, relation types, roles, and descriptions.

        Args:
            uid: Starting entity UID; e.g. ``uid="uid-linye-01"``.
            hops: Maximum traversal depth; e.g. ``hops=12``.
            filters: Optional allowed relationship types; e.g. ``filters="林越"``.
            limit: Maximum result count; e.g. ``limit=5``.
            novel_id: Novel that owns the graph records; e.g. ``novel_id="tcjbf"``.
            world_id: Local world identifier; e.g. ``world_id="W0"``.
            chapter: Optional narrative-time boundary; e.g. ``chapter=12``.
            anchor_rank: Optional story-time boundary; e.g. ``anchor_rank=12``.

        Returns:

            Nearby entity records with readable paths.

        Example:
            ``neighbors = reader.explore(uid="uid-linye-01", hops=2, filters=["KNOWS", "LOCATED_IN"], limit=20, novel_id="tcjbf", world_id="W0", chapter="ch.00012", anchor_rank=12000000)`` explores the chapter-12 graph around 林越 through the selected relation types."""
        uid = self.resolve_entity_uid(uid, novel_id=novel_id, world_id=world_id, chapter=chapter)
        self._require_entity_novel(uid, novel_id)
        world_id = storage_world_id(novel_id, world_id)
        chapter = normalize_chapter(chapter) if chapter else None
        raw = get_related(
            self._session,
            entity_uid=uid,
            hops=hops,
            relation_filter=filters,
            max_results=limit,
            novel_id=novel_id,
            world_id=world_id,
            chapter=chapter,
            anchor_rank=anchor_rank,
        )
        profiles = None
        if chapter is not None and raw:
            profile_uids = [uid]
            for item in raw:
                profile_uids.append(item["entity"]["uid"])
                profile_uids.extend(item.get("node_uids", []))
            profiles = self._chapter_profiles(
                profile_uids, novel_id=novel_id, chapter=chapter,
            )
        results = []
        for r in raw:
            entity = dict(r["entity"])
            node_path = list(r.get("node_path", []))
            if profiles is not None:
                entity_profile = profiles.get(entity["uid"], ("", ""))
                entity["name"] = entity_profile[0] or entity["uid"]
                entity["summary"] = entity_profile[1]
                node_uids = r.get("node_uids", [])
                if len(node_uids) == len(node_path):
                    node_path = [
                        profiles.get(node_uid, ("", ""))[0] or node_uid
                        for node_uid in node_uids
                    ]
            path_text = _format_path(node_path, r.get("edge_details", []))
            results.append({
                "entity": entity,
                "distance": r["distance"],
                "path": path_text,
            })
        return results

    def connect(self, uid_a: str, uid_b: str, max_hops: int = 3,
                *, novel_id: str, world_id: str, chapter: str = None, anchor_rank: int = None) -> list[dict]:
        """Shortest paths between two entities with dual-axis temporal filtering.

        Each result includes a human-readable path_text field.

        Args:
            uid_a: First entity UID; e.g. ``uid_a="林越"``.
            uid_b: Second entity UID; e.g. ``uid_b="林越"``.
            max_hops: Maximum path length; e.g. ``max_hops=12``.
            novel_id: Novel that owns both entities; e.g. ``novel_id="tcjbf"``.
            world_id: Local world identifier; e.g. ``world_id="W0"``.
            chapter: Optional narrative-time boundary; e.g. ``chapter=12``.
            anchor_rank: Optional story-time boundary; e.g. ``anchor_rank=12``.

        Returns:

            Matching paths with nodes, relationships, and readable text.

        Example:
            ``paths = reader.connect(uid_a="uid-linye-01", uid_b="uid-fangyuan-02", max_hops=3, novel_id="tcjbf", world_id="W0", chapter="ch.00012", anchor_rank=12000000)`` searches for valid paths between 林越 and 方源 in the chapter-12 snapshot."""
        refs = self._merge_references(novel_id, world_id, chapter)
        uid_a = follow_reference(refs.entities, uid_a)
        uid_b = follow_reference(refs.entities, uid_b)
        self._require_entity_novel(uid_a, novel_id)
        self._require_entity_novel(uid_b, novel_id)
        world_id = storage_world_id(novel_id, world_id)
        chapter = normalize_chapter(chapter) if chapter else None
        raw = get_paths(
            self._session,
            entity_a_uid=uid_a,
            entity_b_uid=uid_b,
            max_hops=max_hops,
            max_paths=5,
            novel_id=novel_id,
            world_id=world_id,
            chapter=chapter,
            anchor_rank=anchor_rank,
        )
        profiles = None
        if chapter is not None:
            profile_uids = [
                node["uid"]
                for path in raw
                for node in path.get("nodes", [])
                if node.get("uid")
            ]
            profiles = (
                self._chapter_profiles(
                    profile_uids, novel_id=novel_id, chapter=chapter,
                )
                if profile_uids else {}
            )
        results = []
        for p in raw:
            nodes = [dict(node) for node in p["nodes"]]
            if profiles is not None:
                for node in nodes:
                    profile = profiles.get(node.get("uid", ""), ("", ""))
                    node["name"] = profile[0] or node.get("uid", "")
            node_path = [n["name"] for n in nodes]
            edge_details = [
                {"relation": r["relation"], "direction": r.get("direction"), "role": r.get("role", ""),
                 "description": r.get("description", "")}
                for r in p["relationships"]
            ]
            path_text = _format_path(node_path, edge_details)
            results.append({
                "nodes": nodes,
                "relationships": p["relationships"],
                "length": p["length"],
                "path": path_text,
            })
        return results

    def trace(self, uid: str, prop_key: str = None, property_uid: str = "", *,
              novel_id: str, world_id: str) -> dict:
        """Historical timeline with human-readable event descriptions.

        Events are sorted by story_from and include story_from in output.

        Args:
            uid: Entity UID to trace; e.g. ``uid="uid-linye-01"``.
            prop_key: Optional legacy property key filter; e.g. ``prop_key="林越"``.
            property_uid: Optional stable property-slot UID filter; e.g. ``property_uid="林越"``.
            novel_id: Novel that owns the entity; e.g. ``novel_id="tcjbf"``.
            world_id: Local world identifier; e.g. ``world_id="W0"``.

        Returns:

            Entity identity and ordered timeline events.

        Example:
            ``timeline = reader.trace(uid="uid-linye-01", prop_key="mood", novel_id="tcjbf", world_id="W0")`` returns the version history for 林越 canonical ``mood`` property in W0."""
        refs = self._merge_references(novel_id, world_id)
        uid = follow_reference(refs.entities, uid)
        property_uid = follow_reference(refs.properties, property_uid)
        self._require_entity_novel(uid, novel_id)
        world_id = storage_world_id(novel_id, world_id)
        raw = get_timeline(
            self._session,
            entity_uid=uid,
            prop_key=prop_key,
            property_uid=property_uid,
            novel_id=novel_id,
            world_id=world_id,
        )
        events = []
        for ev in raw["events"]:
            events.append({
                "time": ev["time"],
                "type": ev["type"],
                "detail": ev["detail"],
                "summary": _format_timeline_event(ev),
                "story_from": ev.get("story_from", 0),
            })
        return {
            "entity": raw["entity"],
            "events": events,
        }

    def discover_event(self, seed_uids: list[str], time_window: dict = None,
                       *, novel_id: str, world_id: str, chapter: str = None,
                       anchor_rank: int = None) -> dict:
        """Discover an event subgraph around scoped seed entities.

        Args:
            seed_uids: Entity UIDs used to seed discovery; e.g. ``seed_uids="林越"``.
            time_window: Optional narrative-time start and end mapping; e.g. ``time_window={}``.
            novel_id: Novel that owns the graph records; e.g. ``novel_id="tcjbf"``.
            world_id: Local world identifier; e.g. ``world_id="W0"``.
            chapter: Optional narrative-time boundary; e.g. ``chapter=12``.
            anchor_rank: Optional story-time boundary; e.g. ``anchor_rank=12``.

        Returns:

            Ranked event candidates and their connecting subgraph.

        Example:
            ``candidates = reader.discover_event(seed_uids=["uid-linye-01", "uid-fangyuan-02"], time_window={"start": "ch.00012", "end": "ch.00018"}, novel_id="tcjbf", world_id="W0", chapter="ch.00012", anchor_rank=12000000)`` discovers candidate event subgraphs around the two chapter-12 participants."""
        refs = self._merge_references(novel_id, world_id, chapter)
        seed_uids = list(dict.fromkeys(follow_reference(refs.entities, uid) for uid in seed_uids))
        for uid in seed_uids:
            self._require_entity_novel(uid, novel_id)
        tw = time_window or {}
        return discover_event_candidates(
            self._session,
            seed_uids=seed_uids,
            window_start=tw.get("start", ""),
            window_end=tw.get("end", ""),
            novel_id=novel_id,
            world_id=storage_world_id(novel_id, world_id),
            chapter=chapter,
            anchor_rank=anchor_rank,
        )

    def recall_during(self, uid: str, anchor_rank: int, *,
                      novel_id: str, world_id: str, chapter: str | None = None) -> dict:
        """Return an entity snapshot at a specific story rank.

        Returns properties, edges, and labels valid at *anchor_rank*. An explicit
        story end is exclusive. With no chapter, a rank interval without an end
        is open only if its relationship is still active.
        Args:
            uid: Entity UID to recall; e.g. ``uid="uid-linye-01"``.
            anchor_rank: Story-time rank at which to read state; e.g. ``anchor_rank=12``.
            novel_id: Novel that owns the entity; e.g. ``novel_id="tcjbf"``.
            world_id: Local world identifier; e.g. ``world_id="W0"``.
            chapter: Optional narrative-time boundary; e.g. ``chapter=12``.

        Returns:

            Properties and edges valid at the requested rank.

        Example:
            ``snapshot = reader.recall_during(uid="uid-linye-01", anchor_rank=12000000, novel_id="tcjbf", world_id="W0", chapter="ch.00012")`` reads 林越 as of the chapter-12 story rank."""
        uid = self.resolve_entity_uid(uid, novel_id=novel_id, world_id=world_id, chapter=chapter)
        self._require_entity_novel(uid, novel_id)
        raw = recall_during(
            self._session,
            uid=uid,
            anchor_rank=anchor_rank,
            novel_id=novel_id,
            world_id=storage_world_id(novel_id, world_id),
            chapter=normalize_chapter(chapter) if chapter else None,
        )
        return raw

    def window(self, uid: str, from_rank: int = 0, to_rank: int = None,
               *, novel_id: str, world_id: str, chapter: str = None) -> dict:
        """Return changes within a half-open story-time window.

        Omitting ``to_rank`` includes occurrences through the current story rank.
        Args:
            uid: Entity UID to inspect; e.g. ``uid="uid-linye-01"``.
            from_rank: Inclusive starting story rank; e.g. ``from_rank=12``.
            to_rank: Exclusive ending rank, or None to include the world's latest rank.
            novel_id: Novel that owns the entity; e.g. ``novel_id="tcjbf"``.
            world_id: Local world identifier; e.g. ``world_id="W0"``.
            chapter: Optional inclusive reveal cutoff for edge and label occurrences.

        Returns:

            Edges and property changes within the requested window.

        Example:
            ``changes = reader.window(uid="uid-linye-01", from_rank=11000000, to_rank=13000000, novel_id="tcjbf", world_id="W0", chapter="ch.00012")`` returns 林越 edge and property changes whose story ranks fall within that half-open window."""
        uid = self.resolve_entity_uid(uid, novel_id=novel_id, world_id=world_id, chapter=chapter)
        self._require_entity_novel(uid, novel_id)
        return window_query(
            self._session,
            uid=uid,
            from_rank=from_rank,
            to_rank=to_rank,
            novel_id=novel_id,
            world_id=storage_world_id(novel_id, world_id),
            chapter=chapter,
        )

    def compare(self, uid: str, *, novel_id: str, world_a: str = "W0", world_b: str = "W1") -> dict:
        """Compare an entity across two world lines.

        Args:
            uid: Entity UID to compare; e.g. ``uid="uid-linye-01"``.
            novel_id: Novel that owns the entity; e.g. ``novel_id="tcjbf"``.
            world_a: First local world identifier; e.g. ``world_a="林越"``.
            world_b: Second local world identifier; e.g. ``world_b="林越"``.

        Returns:

            Side-by-side world snapshots and their differences.

        Example:
            ``comparison = reader.compare(uid="uid-linye-01", novel_id="tcjbf", world_a="W0", world_b="W1")`` compares 林越 W0 state with the W1 alternate-world state."""
        self._require_entity_novel(uid, novel_id)
        worlds = (world_a, world_b)
        storage_worlds = {storage_world_id(novel_id, world): self.resolve_entity_uid(
            uid, novel_id=novel_id, world_id=world,
        ) for world in worlds}
        return compare_worlds(
            self._session, uid=uid,
            world_a=storage_world_id(novel_id, world_a),
            world_b=storage_world_id(novel_id, world_b),
            novel_id=novel_id,
            resolved_uids=storage_worlds,
        )

    def edges_between(self, uid_a: str, uid_b: str, relation: str = None,
                      *, novel_id: str, world_id: str = "W0", chapter: str = None,
                      anchor_rank: int = None) -> list[dict]:
        """Return all scoped edges between two entities.

        Args:
            uid_a: First entity UID; e.g. ``uid_a="林越"``.
            uid_b: Second entity UID; e.g. ``uid_b="林越"``.
            relation: Optional relationship-type filter; e.g. ``relation="林越"``.
            novel_id: Novel that owns both entities; e.g. ``novel_id="tcjbf"``.
            world_id: Local world identifier; e.g. ``world_id="W0"``.
            chapter: Optional narrative-time boundary; e.g. ``chapter=12``.
            anchor_rank: Optional story-time boundary; e.g. ``anchor_rank=12``.

        Returns:

            Matching edge dictionaries with temporal metadata.

        Example:
            ``edges = reader.edges_between(uid_a="uid-linye-01", uid_b="uid-fangyuan-02", relation="KNOWS", novel_id="tcjbf", world_id="W0", chapter="ch.00012", anchor_rank=12000000)`` returns matching edge projections in both endpoint directions."""
        refs = self._merge_references(novel_id, world_id, chapter)
        uid_a = follow_reference(refs.entities, uid_a)
        uid_b = follow_reference(refs.entities, uid_b)
        self._require_entity_novel(uid_a, novel_id)
        self._require_entity_novel(uid_b, novel_id)
        return get_edges_between(self._session, uid_a=uid_a, uid_b=uid_b,
                                  relation=relation,
                                  novel_id=novel_id,
                                  world_id=storage_world_id(novel_id, world_id),
                                 chapter=chapter, anchor_rank=anchor_rank)

    def get_edge(self, uid: str, *, novel_id: str, world_id: str | None = None) -> dict | None:
        """Return one scoped edge by UID.

        Returns None if the edge is not found.

        Args:
            uid: Edge UID to retrieve; e.g. ``uid="uid-linye-01"``.
            novel_id: Novel that owns the edge; e.g. ``novel_id="tcjbf"``.

        Returns:

            Edge metadata, or None when it is not found in the novel.

        Example:
            ``edge = reader.get_edge(uid="edge-linye-fangyuan-knows", novel_id="tcjbf")`` loads one novel-scoped relationship by its edge UID."""
        if world_id is not None:
            uid = self.resolve_fact_uid(uid, novel_id=novel_id, world_id=world_id)
        record = self._session.run(
            "MATCH ()-[r {uid: $uid, novel_id: $novel_id}]->() RETURN r.uid AS uid",
            uid=uid,
            novel_id=novel_id,
        ).single()
        edge = get_edge_by_uid(self._session, uid, novel_id=novel_id) if record else None
        if edge and world_id is not None and edge["world_id"] not in (
            world_id, storage_world_id(novel_id, world_id),
        ):
            return None
        return edge

    def get_event(self, *, novel_id: str, uid: str = "", name: str = ""):
        """Fetch one scoped event by UID or resolvable name.

        Args:
            novel_id: Novel that owns the event; e.g. ``novel_id="tcjbf"``.
            uid: Optional exact event UID; e.g. ``uid="uid-linye-01"``.
            name: Event name used when UID is omitted; e.g. ``name="林越"``.

        Returns:

            The event entity and its metadata.

        Raises:
            ValueError: If the supplied name cannot resolve uniquely.

        Example:
            ``event = reader.get_event(novel_id="tcjbf", uid="uid-event-ch12-alley")`` loads the chapter-12 青石巷交锋 event by UID."""
        if not uid:
            match = self.search(name, type="事件", novel_id=novel_id).get("match")
            if match is None:
                raise ValueError(f"Event not found by name: {name}")
            uid = match["uid"]
        uid = self.resolve_entity_uid(uid, novel_id=novel_id)
        self._require_entity_novel(uid, novel_id)
        return get_event(self._session, uid=uid, novel_id=novel_id)

    def find_events(self, query: str, *, novel_id: str, limit: int = 10) -> list:
        """Search for event entities inside one novel.

        Args:
            query: Event name or descriptive search text; e.g. ``query="旧钥匙"``.
            novel_id: Novel in which to search; e.g. ``novel_id="tcjbf"``.
            limit: Maximum number of events to return; e.g. ``limit=5``.

        Returns:

            Exact and candidate event matches without duplicate UIDs.

        Example:
            ``events = reader.find_events(query="青石巷交锋", novel_id="tcjbf", limit=5)`` searches the novel event entities for the chapter-12 confrontation."""
        result = self.search(query, type="事件", limit=limit, novel_id=novel_id)
        found = []
        if result.get("match"):
            found.append(result["match"])
        seen = {item["uid"] for item in found}
        found.extend(
            item for item in result.get("candidates", []) if item["uid"] not in seen
        )
        return found

    def get_event_timeline(self, uid: str, *, novel_id: str, world_id: str) -> dict:
        """Return the change timeline for an event entity.

        Args:
            uid: Event UID to trace; e.g. ``uid="uid-linye-01"``.
            novel_id: Novel that owns the event; e.g. ``novel_id="tcjbf"``.
            world_id: Local world identifier; e.g. ``world_id="W0"``.

        Returns:

            Ordered event-property and participant changes.

        Example:
            ``timeline = reader.get_event_timeline(uid="uid-event-ch12-alley", novel_id="tcjbf", world_id="W0")`` reads the event properties, participants and timeline in W0."""
        uid = self.resolve_entity_uid(uid, novel_id=novel_id, world_id=world_id)
        self._require_entity_novel(uid, novel_id)
        return get_event_timeline(
            self._session,
            event_uid=uid,
            novel_id=novel_id,
            world_id=storage_world_id(novel_id, world_id),
        )

    def list_worlds(self, *, novel_id: str) -> list[dict]:
        """List all world lines for one novel.

        Args:
            novel_id: Novel whose local worlds are requested; e.g. ``novel_id="tcjbf"``.

        Returns:

            World metadata with storage IDs converted to local IDs.

        Example:
            ``worlds = reader.list_worlds(novel_id="tcjbf")`` lists local world lines configured for the tcjbf novel."""
        validate_scope_id(novel_id, field="novel_id")
        result = self._session.run(
            "MATCH (w:World {novel_id: $novel_id}) RETURN w ORDER BY w.local_world_id",
            novel_id=novel_id,
        )
        worlds = []
        for record in result:
            item = dict(record["w"])
            item["world_id"] = item.get("local_world_id") or local_world_id(
                novel_id, item["world_id"]
            )
            worlds.append(item)
        return worlds

    def get_property_history(self, entity_uid: str, *, novel_id: str, world_id: str,
                             property_uid: str = "", key: str = "") -> dict:
        """Return property slots and all value versions.

        Args:
            entity_uid: Entity whose property history is requested; e.g. ``entity_uid="uid-linye-01"``.
            novel_id: Novel that owns the entity; e.g. ``novel_id="tcjbf"``.
            world_id: Local world identifier; e.g. ``world_id="W0"``.
            property_uid: Optional exact stable property-slot UID; e.g. ``property_uid="林越"``.
            key: Optional unique canonical key or alias; e.g. ``key="林越"``.

        Returns:

            Property-slot metadata and complete temporal versions.

        Example:
            ``history = reader.get_property_history(entity_uid="uid-linye-01", novel_id="tcjbf", world_id="W0", key="mood")`` resolves 林越 mood slot and returns its stored versions."""
        refs = self._merge_references(novel_id, world_id)
        entity_uid = follow_reference(refs.entities, entity_uid)
        property_uid = follow_reference(refs.properties, property_uid)
        self._require_entity_novel(entity_uid, novel_id)
        return get_property_history(
            self._session,
            entity_uid=entity_uid,
            world_id=storage_world_id(novel_id, world_id),
            novel_id=novel_id,
            property_uid=property_uid,
            key=key,
        )

    def get_property_keys(self, uid: str, *, novel_id: str) -> dict:
        """Return entity info and property slots grouped by world_id.

        Args:
            uid: Entity UID to inspect; e.g. ``uid="uid-linye-01"``.
            novel_id: Novel that owns the entity; e.g. ``novel_id="tcjbf"``.

        Returns:

            Entity identity plus property-slot summaries for each local world.

        Example:
            ``slots = reader.get_property_keys(uid="uid-linye-01", novel_id="tcjbf")`` returns 林越 property-slot metadata grouped by world ID."""
        uid = self.resolve_entity_uid(uid, novel_id=novel_id)
        self._require_entity_novel(uid, novel_id)
        result = get_property_keys(self._session, uid, novel_id=novel_id)
        result["worlds"] = {
            local_world_id(novel_id, world_id): value
            for world_id, value in result.get("worlds", {}).items()
        }
        return result

    def inspect_entity_merge(self, survivor_uid: str, absorbed_uid: str, *,
                             novel_id: str, world_id: str) -> dict:
        """Read two unmodified candidate inventories scoped to one selected world.

        The result exposes stable property and edge UIDs, including ended edges.
        No data is classified or modified. A caller can read version histories
        and full relation metadata separately before submitting a merge.
        """
        storage = storage_world_id(novel_id, world_id)
        result = {"world_id": world_id}
        for side, uid in (("survivor", survivor_uid), ("absorbed", absorbed_uid)):
            entity = get_entity_by_uid(self._session, uid, novel_id=novel_id)
            property_keys = self.get_property_keys(uid, novel_id=novel_id)["worlds"]
            edges = self._session.run(
                """
                MATCH (n:Entity {uid: $uid, novel_id: $novel_id})-[r]-(m:Entity)
                WHERE r.novel_id = $novel_id AND r.world_id = $world_id AND r.uid IS NOT NULL
                  AND NOT type(r) IN ['HAS_ALIAS', 'HAS_HISTORY', 'HAS_LABEL']
                RETURN DISTINCT r.uid AS edge_uid, startNode(r).uid AS source_uid,
                       endNode(r).uid AS target_uid, m.name AS other_name, type(r) AS relation,
                       r.role AS role, substring(coalesce(r.description, ''), 160) AS description,
                       r.story_from AS story_from, r.story_until AS story_until,
                       r.valid_from AS valid_from, r.valid_until AS valid_until
                ORDER BY relation, edge_uid
                """,
                uid=uid, novel_id=novel_id, world_id=storage,
            )
            result[side] = {
                "uid": uid, "name": entity.name, "type": entity.type,
                "aliases": sorted(alias.name for alias in entity.aliases), "summary": entity.summary,
                "properties": property_keys.get(world_id, {}).get("properties", []),
                "edges": [dict(edge) for edge in edges],
            }
        return result

    def inspect_novel_entity_merge(self, survivor_uid: str, absorbed_uid: str, *,
                                   novel_id: str, world_id: str) -> dict:
        """Read the candidate pair and all affected world inventories.

        The focal world's entity envelopes also remain accessible at the
        top level. The write side rechecks the complete inventory and authority.
        """
        self._require_entity_novel(survivor_uid, novel_id)
        self._require_entity_novel(absorbed_uid, novel_id)
        affected = find_entity_merge_worlds(
            self._session, novel_id=novel_id, absorbed_uid=absorbed_uid, fallback_world_id=world_id,
        )
        worlds = {
            world: self.inspect_entity_merge(survivor_uid, absorbed_uid, novel_id=novel_id, world_id=world)
            for world in dict.fromkeys((world_id, *affected))
        }
        return {**worlds[world_id], "affected_world_ids": list(affected), "worlds": worlds}
