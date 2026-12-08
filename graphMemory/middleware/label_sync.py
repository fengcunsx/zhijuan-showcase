"""Label management via HAS_LABEL edges → Label nodes.

Each label event stores full dual-axis time metadata on the HAS_LABEL relationship:
  - world_id, story_from, story_until (story axis)
  - valid_from, valid_until, is_valid           (narrative axis)
  - action: "add" | "remove"

Label nodes are reused within one novel: identity is ``(name, novel_id)``.

ADR-0011: the novel scope is not decoration. Keyed by name alone, these were the only
nodes in the graph escaping ADR-0008's tenancy rule — an audit found 38 label nodes
genuinely shared by entities from different novels. Scoping also lets `cleanup_novel`
reclaim them (61 orphans had accumulated) and stops `delete_label`'s orphan sweep,
which matched by name alone, from reaching another tenant's identically-named label.

Note on what this does *not* claim: concurrent tenants were once observed stalling on
this write path, but isolated reproductions of the suspected lock all failed, so the
stall's mechanism is unknown and this change is not a concurrency fix.
"""

from graphMemory.models.registry import LABEL_TRIGGER_RELATIONS
from graphMemory.utils.helpers import generate_uid, normalize_chapter, rank_snapshot_predicate


def _safe_label(name: str) -> str:
    """Escape a dynamic Neo4j label token and wrap it in backticks.

    Args:
        name: User/domain label text that will become a node label after escaping embedded backticks.

    Returns:
        Cypher-safe label token, including surrounding backticks.

    Example:
        ``_safe_label("盟主`候选")`` returns ``"`盟主``候选`"`` so the embedded backtick cannot terminate the token."""
    return f"`{name.replace('`', '``')}`"


def _require_novel(novel_id: str) -> None:
    """Reject label mutations that are not scoped to one novel.

    Args:
        novel_id: Required non-empty tenant ID, such as ``"tcjbf"``.

    Returns:
        None when the scope is present.

    Raises:
        ValueError: If ``novel_id`` is empty; this guard runs before any Cypher write.

    Example:
        ``_require_novel("tcjbf")`` permits a label write for that novel; ``_require_novel("")`` raises before a label can be globally shared."""

    if not novel_id:
        raise ValueError("label operations require a non-empty novel_id")


def _lock_label_owner(tx, entity_uid: str) -> None:
    """Serialize source-fact label projection changes on one entity node.

    The write-shaped update obtains Neo4j's entity lock until the caller's
    transaction ends.  Small direct-helper fakes may return ``None`` instead
    of a Neo4j ``Result``; those callers still exercise the same mutation path.
    """
    result = tx.run(
        "MATCH (n:Entity {uid: $uid}) "
        "SET n._label_sync_lock = true "
        "REMOVE n._label_sync_lock",
        uid=entity_uid,
    )
    consume = getattr(result, "consume", None)
    if consume is not None:
        consume()


def add_label(tx, entity_uid: str, label_name: str, *, novel_id: str,
              valid_from: str = "", story_from: int = 0,
              world_id: str = "", revealed_at: str = "",
              source_fact_uid: str = ""):
    """Create a novel-scoped label node and temporal ``HAS_LABEL`` edge for an entity.

    Args:
        tx: Open caller-owned Neo4j transaction; this helper does not commit it.
        entity_uid: UID of the entity receiving the label, such as 林弦's ``"entity-linxian"``.
        label_name: Domain label, such as ``"青云宗"``.
        novel_id: Non-empty tenant scope; must match the novel owning the entity.
        valid_from: Narrative-time chapter when the label becomes valid, such as ``"ch.00008"``; normalized before storage.
        story_from: Integer story-order rank for when the label holds, such as ``8_000_000``.
        world_id: Local world carrying this label, normally ``"W0"`` for a single-line novel.
        revealed_at: Chapter where the relationship was revealed; defaults to ``valid_from`` when empty.
        source_fact_uid: Optional UID of the triggering fact. When present, this
            is the idempotency and cleanup key, independent of the current label name.

    Returns:
        None. If a support edge for the same source fact (or, for legacy direct
        calls, an active same-name edge) already exists, the call is idempotent;
        otherwise it merges the ``(name, novel_id)`` Label node, creates an
        active add edge with both time axes, and adds the Cypher node label.

    Raises:
        ValueError: If the novel scope is empty.

    Example:
        ``add_label(tx, "entity-linxian", "青云宗", novel_id="tcjbf", valid_from="ch.00008", story_from=8_000_000, world_id="W0", revealed_at="ch.00008")``
        stages 林弦's 青云宗 label for chapter 8 in the caller's chapter transaction; the caller commits the graph unit of work."""
    _require_novel(novel_id)
    if source_fact_uid:
        _lock_label_owner(tx, entity_uid)
    if not revealed_at:
        revealed_at = valid_from
    valid_from = normalize_chapter(valid_from)

    # A normal fact owns one support edge. The legacy empty UID keeps direct
    # helper callers idempotent by the old entity/name/world key.
    if source_fact_uid:
        existing = tx.run(
            """
            MATCH (n:Entity {uid: $uid})-[r:HAS_LABEL]->(l:Label {novel_id: $novel_id})
            WHERE r.novel_id = $novel_id AND r.action = 'add' AND r.world_id = $world_id
              AND r.source_fact_uid = $source_fact_uid
            RETURN r.uid AS ruid
            """,
            uid=entity_uid, novel_id=novel_id,
            world_id=world_id, source_fact_uid=source_fact_uid,
        ).single()
    else:
        existing = tx.run(
            """
            MATCH (n:Entity {uid: $uid})-[r:HAS_LABEL]->(l:Label {name: $name, novel_id: $novel_id})
            WHERE r.novel_id = $novel_id AND r.action = 'add' AND r.world_id = $world_id AND r.is_valid = true
            RETURN r.uid AS ruid
            """,
            uid=entity_uid, name=label_name, novel_id=novel_id, world_id=world_id,
        ).single()
    if existing:
        return

    # Get or create this novel's Label node. The novel_id is part of the merge key,
    # so concurrent novels never contend on the same node.
    label_node = tx.run(
        "MERGE (l:Label {name: $name, novel_id: $novel_id}) RETURN l",
        name=label_name, novel_id=novel_id,
    ).single()
    if not label_node:
        return

    edge_uid = generate_uid()
    safe_lb = _safe_label(label_name)
    tx.run(
        f"""
        MATCH (n:Entity {{uid: $uid}})
        MATCH (l:Label {{name: $name, novel_id: $novel_id}})
        CREATE (n)-[r:HAS_LABEL {{
            uid: $edge_uid,
            action: $action,
            world_id: $world_id,
            story_from: $story_from,
            story_until: '',
            valid_from: $valid_from,
            valid_until: '',
            is_valid: true,
            revealed_at: $revealed_at,
            source_fact_uid: $source_fact_uid,
            novel_id: $novel_id
        }}]->(l)
        SET n:{safe_lb}
        """,
        uid=entity_uid, name=label_name, novel_id=novel_id,
        edge_uid=edge_uid, action="add",
        world_id=world_id, story_from=story_from,
        valid_from=valid_from, revealed_at=revealed_at,
        source_fact_uid=source_fact_uid,
    )


def invalidate_label(tx, entity_uid: str, label_name: str, *, novel_id: str,
                     world_id: str = "", valid_until: str = "",
                     story_until: str = "", source_fact_uid: str = ""):
    """Soft-invalidate an active label edge while preserving its temporal history.

    Args:
        tx: Open caller-owned Neo4j transaction; this helper does not commit it.
        entity_uid: UID of the labeled entity.
        label_name: Label edge to invalidate.
        novel_id: Non-empty tenant scope used to select only this novel's Label node.
        world_id: Local world whose active label edge is invalidated; an edge in another world is left untouched.
        valid_until: Exclusive narrative-time end chapter, such as ``"ch.00009"``; normalized before storage.
        story_until: Exclusive story-rank end stored on the edge, such as ``"9000000"``.
        source_fact_uid: Optional UID of the triggering fact. When present,
            the current ``label_name`` is only a fallback; the matched Label
            node supplies the actual native token to remove/check.

    Returns:
        None. A matching active add edge gets ``is_valid=False`` and end bounds. The node label is removed only when no other active same-name edge remains for the entity; if no active edge matched, the operation is a no-op.

    Raises:
        ValueError: If the novel scope is empty.

    Example:
        ``invalidate_label(tx, "entity-linxian", "青云宗", novel_id="tcjbf", world_id="W0", valid_until="ch.00009", story_until="9000000")``
        ends the active label interval after 林弦 leaves 青云宗 at chapter 9 without deleting its historical edge."""
    _require_novel(novel_id)
    if source_fact_uid:
        _lock_label_owner(tx, entity_uid)
    valid_until = normalize_chapter(valid_until)
    if source_fact_uid:
        result = tx.run(
            """
            MATCH (n:Entity {uid: $uid})-[r:HAS_LABEL {action: 'add'}]->(l:Label {novel_id: $novel_id})
            WHERE r.novel_id = $novel_id AND r.world_id = $world_id
              AND r.source_fact_uid = $source_fact_uid
              AND r.is_valid = true
            SET r.is_valid = false,
                r.valid_until = $valid_until, r.story_until = $story_until
            RETURN r.uid AS ruid, l.name AS label_name
            """,
            uid=entity_uid, novel_id=novel_id,
            world_id=world_id, source_fact_uid=source_fact_uid,
            valid_until=valid_until, story_until=story_until,
        )
    else:
        result = tx.run(
            """
            MATCH (n:Entity {uid: $uid})-[r:HAS_LABEL {action: 'add'}]->(l:Label {name: $name, novel_id: $novel_id})
            WHERE r.world_id = $world_id AND r.is_valid = true
            SET r.is_valid = false,
                r.valid_until = $valid_until, r.story_until = $story_until
            RETURN r.uid AS ruid
            """,
            uid=entity_uid, name=label_name, novel_id=novel_id, world_id=world_id,
            valid_until=valid_until, story_until=story_until,
        )
    matched = result.single()
    if not matched:
        return
    actual_label_name = matched.get("label_name") or label_name
    safe_lb = _safe_label(actual_label_name)

    # Check if any other active HAS_LABEL with same name remains;
    # if not, remove the Neo4j label in the same query
    still_active = tx.run(
        f"""
        MATCH (n:Entity {{uid: $uid}})-[r:HAS_LABEL]->(l:Label {{name: $name, novel_id: $novel_id}})
        WHERE r.action = 'add' AND r.is_valid = true
        RETURN count(r) > 0 AS active
        """,
        uid=entity_uid, name=actual_label_name, novel_id=novel_id,
    ).single()
    if still_active and not still_active["active"]:
        tx.run(f"MATCH (n:Entity {{uid: $uid}}) REMOVE n:{safe_lb}", uid=entity_uid)


def delete_label(tx, entity_uid: str, label_name: str, *, novel_id: str,
                 world_id: str = "", source_fact_uid: str = ""):
    """Hard-delete label edges, optionally limited to one storage world.

    Args:
        tx: Open caller-owned Neo4j transaction; this helper does not commit it.
        entity_uid: UID of the entity whose edges are deleted.
        label_name: Label to remove from that entity.
        novel_id: Non-empty tenant scope; the Label node lookup is keyed by both name and novel ID.
        world_id: Storage-qualified world whose edge is deleted. An empty value
            preserves the explicit novel-global cleanup used by entity deletion.

    Returns:
        None. Deletes the matching same-name ``HAS_LABEL`` edge(s), removes the
        entity's Cypher node label only when no same-name edge remains in any
        world, and deletes this novel's Label node only when it has no incoming
        ``HAS_LABEL`` relationships.

    Raises:
        ValueError: If the novel scope is empty.

    Example:
        ``delete_label(tx, "entity-linxian", "青云宗", novel_id="tcjbf")``
        removes 林弦's 青云宗 relationships and deletes the ``tcjbf`` Label node only if no other entity still uses it."""
    _require_novel(novel_id)
    if source_fact_uid:
        _lock_label_owner(tx, entity_uid)
    filters = []
    if world_id:
        filters.append("r.world_id = $world_id")
    if source_fact_uid:
        filters.append("r.source_fact_uid = $source_fact_uid")
    where_filter = "WHERE " + " AND ".join(filters) if filters else ""
    edge_params = {
        "uid": entity_uid,
        "name": label_name,
        "novel_id": novel_id,
    }
    if world_id:
        edge_params["world_id"] = world_id
    if source_fact_uid:
        edge_params["source_fact_uid"] = source_fact_uid

    actual_label_name = label_name

    # 1. Physically delete the selected HAS_LABEL edge(s). Fact deletion passes
    # the edge's storage world; entity deletion intentionally omits it to retain
    # its existing novel-global cleanup semantics.
    if source_fact_uid:
        matched = tx.run(
            """
            MATCH (n:Entity {uid: $uid})-[r:HAS_LABEL]->(l:Label {novel_id: $novel_id})
            WHERE r.novel_id = $novel_id AND r.source_fact_uid = $source_fact_uid
            """ + (" AND r.world_id = $world_id" if world_id else "") + "\n"
            "WITH r, l.name AS label_name DELETE r RETURN label_name",
            **edge_params,
        ).single()
        if not matched:
            return
        actual_label_name = matched.get("label_name") or label_name
    else:
        delete_query = (
            """
            MATCH (n:Entity {uid: $uid})-[r:HAS_LABEL]->(l:Label {name: $name, novel_id: $novel_id})
            """
            + where_filter
            + """
            DELETE r
            """
        )
        tx.run(delete_query, **edge_params)

    # 2. If no HAS_LABEL of this name remains on the entity, drop the node-label
    remain = tx.run(
        """
        MATCH (n:Entity {uid: $uid})-[r:HAS_LABEL]->(l:Label {name: $name, novel_id: $novel_id})
        WHERE r.action = 'add' AND r.is_valid = true
        RETURN count(r) AS c
        """,
        uid=entity_uid, name=actual_label_name, novel_id=novel_id,
    ).single()
    if remain and remain["c"] == 0:
        tx.run(f"MATCH (n:Entity {{uid: $uid}}) REMOVE n:{_safe_label(actual_label_name)}", uid=entity_uid)

    # 3. Delete this novel's Label node if it is now orphaned. The novel filter keeps
    #    one tenant's cleanup from reaching another tenant's identically-named label.
    tx.run(
        """
        MATCH (l:Label {name: $name, novel_id: $novel_id})
        WHERE NOT (l)<-[:HAS_LABEL]-()
        DETACH DELETE l
        """,
        name=actual_label_name, novel_id=novel_id,
    )


def sync_label_on_edge_create(tx, edge_relation: str, source_uid: str,
                              target_type: str, target_name: str, *,
                              novel_id: str,
                              valid_from: str = "",
                              story_from: int = 0, world_id: str = "",
                              revealed_at: str = "", source_fact_uid: str = "",
                              ):
    """Add a label when a newly created relation belongs to the label-trigger set.

    Args:
        tx: Open caller-owned Neo4j transaction forwarded to ``add_label``.
        edge_relation: Relation type; supported triggers include ``"BELONGS_TO"`` and ``"LEADS"``.
        source_uid: UID of the entity receiving the target's name as a label.
        target_type: Target entity type; only ``"势力"`` and ``"事件"`` trigger label sync.
        target_name: Name stored as the label text.
        novel_id: Non-empty tenant scope.
        valid_from: Narrative chapter for the relation start.
        story_from: Story rank for the relation start.
        world_id: World of the source relation.
        revealed_at: Reveal chapter; ``add_label`` falls back to ``valid_from`` when empty.

    Returns:
        None. For a configured relation to a 势力 or 事件, forwards the temporal metadata to ``add_label``; all other relation/type pairs are ignored.

    Example:
        Creating 林弦's ``BELONGS_TO`` edge to 青云宗 with target type ``"势力"`` and ``valid_from="ch.00008"`` stages the same ch.8 label metadata in that transaction."""
    if edge_relation in LABEL_TRIGGER_RELATIONS and target_type in ("势力", "事件"):
        add_label(tx, source_uid, target_name, novel_id=novel_id,
                  valid_from=valid_from, story_from=story_from,
                  world_id=world_id, revealed_at=revealed_at,
                  source_fact_uid=source_fact_uid)


def sync_label_on_edge_invalidate(tx, edge_relation: str, source_uid: str,
                                  target_type: str, target_name: str, *,
                                  novel_id: str,
                                  world_id: str = "",
                                  valid_until: str = "",
                                  story_until: str = "", source_fact_uid: str = ""):
    """Soft-invalidate the label produced by an invalidated trigger relation.

    Args:
        tx: Open caller-owned Neo4j transaction forwarded to ``invalidate_label``.
        edge_relation: Relation type; only configured label-trigger relations qualify.
        source_uid: UID of the entity whose label is derived from the relation target.
        target_type: Target type; only ``"势力"`` and ``"事件"`` qualify.
        target_name: Label text derived from the relation target.
        novel_id: Non-empty tenant scope.
        world_id: Local world whose derived label edge is invalidated.
        valid_until: Exclusive narrative-time end chapter.
        story_until: Exclusive story-rank end.
        source_fact_uid: Optional UID of the triggering fact. When present,
            deletion is restricted to that fact and the actual matched Label
            name is used for native-label/orphan cleanup.

    Returns:
        None. Qualifying edges call ``invalidate_label``; unrelated relation/type pairs do not mutate labels.

    Example:
        Invalidating 林弦's ch.8 ``BELONGS_TO 青云宗`` edge at ``valid_until="ch.00009"`` forwards the chapter-9 narrative end and story end to the label edge."""
    if edge_relation in LABEL_TRIGGER_RELATIONS and (source_fact_uid or target_type in ("势力", "事件")):
        invalidate_label(
            tx, source_uid, target_name, novel_id=novel_id, world_id=world_id,
            valid_until=valid_until, story_until=story_until, source_fact_uid=source_fact_uid,
        )


def sync_label_on_edge_delete(tx, edge_relation: str, source_uid: str,
                              target_type: str, target_name: str, *, novel_id: str,
                              world_id: str = "", source_fact_uid: str = ""):
    """Hard-delete the label derived from a hard-deleted trigger relation.

    Args:
        tx: Open caller-owned Neo4j transaction forwarded to ``delete_label``.
        edge_relation: Relation type; only configured label-trigger relations qualify.
        source_uid: UID of the entity whose label was derived from the relation target.
        target_type: Target type; only ``"势力"`` and ``"事件"`` qualify.
        target_name: Label text derived from the relation target.
        novel_id: Non-empty tenant scope.
        world_id: Storage-qualified world of the deleted trigger edge. An empty
            value preserves explicit novel-global cleanup callers.

    Returns:
        None. Qualifying edges call ``delete_label``; other relation/type pairs are ignored.

    Example:
        Hard-deleting 林弦's ``BELONGS_TO 青云宗`` edge for ``novel_id="tcjbf"`` removes the corresponding label relationship in the same caller transaction."""
    if edge_relation in LABEL_TRIGGER_RELATIONS and (source_fact_uid or target_type in ("势力", "事件")):
        delete_label(
            tx, source_uid, target_name, novel_id=novel_id, world_id=world_id,
            source_fact_uid=source_fact_uid,
        )


def sync_label_story_correction(
    tx, *, source_uid: str, fact_uid: str, novel_id: str, world_id: str,
    story_from: int, story_until: str, valid_from: str | None = None,
    revealed_at: str | None = None,
) -> None:
    """Update the one fact-owned label source in the caller's graph transaction.

    The caller has already validated the fact's new interval and locked its
    world. A fact with no label source makes this an idempotent no-op.
    """
    updates = {"story_from": story_from, "story_until": story_until}
    if valid_from is not None:
        updates["valid_from"] = valid_from
    if revealed_at is not None:
        updates["revealed_at"] = revealed_at
    tx.run(
        """
        MATCH (:Entity {uid: $source_uid, novel_id: $novel_id})
              -[r:HAS_LABEL {source_fact_uid: $fact_uid, world_id: $world_id}]->
              (:Label {novel_id: $novel_id})
        SET r += $updates
        """,
        source_uid=source_uid, fact_uid=fact_uid, novel_id=novel_id,
        world_id=world_id, updates=updates,
    ).consume()


def get_active_labels(session, uid: str, *, world_id: str,
                      chapter: str | None = None, anchor_rank: int | None = None) -> list[dict]:
    """Read each label with at least one support at the requested time.

    Args:
        session: Open Neo4j session used for the read; it is scoped by the UID, world, and label-edge data.
        uid: Entity UID whose label edges are read.
        world_id: Required local world filter, such as ``"W0"``.
        chapter: Optional narrative-time chapter label, such as ``"ch.00008"``. Without a chapter or rank, reads current labels.
        anchor_rank: Optional integer story-rank point. When supplied, applies ``story_from <= anchor_rank < story_until`` with an open upper bound allowed.

    Returns:
        One mapping per label name. The time fields describe the earliest
        matching support. Trace and window expose changes in total support.

    Example:
        For an active 林弦→青云宗 edge in W0 valid from ``ch.00005`` through ``ch.00009``, ``get_active_labels(session, "entity-linxian", world_id="W0", chapter="ch.00008", anchor_rank=8_000_000)`` returns one mapping named ``"青云宗"`` with those stored bounds."""
    chapter = normalize_chapter(chapter) if chapter else None
    filters = ["type(r) = 'HAS_LABEL'", "r.world_id = $world_id"]
    params: dict[str, str | int] = {"uid": uid, "world_id": world_id}

    if chapter is not None:
        if anchor_rank is not None:
            filters.append("r.valid_from <= $chapter")
        else:
            filters.append(
                "r.valid_from <= $chapter AND "
                "((coalesce(r.valid_until, '') = '' AND r.is_valid = true) OR "
                "coalesce(r.valid_until, '') > $chapter)"
            )
        filters.append("(coalesce(r.revealed_at, '') = '' OR r.revealed_at <= $chapter)")
        params["chapter"] = chapter
    elif anchor_rank is None:
        filters.append("r.is_valid = true")

    if anchor_rank is not None:
        filters.append(
            rank_snapshot_predicate(
                "r",
                require_active_when_open=chapter is None,
                allow_unrevealed_story_end=chapter is not None,
            )
        )
        params["anchor_rank"] = anchor_rank

    where = " AND ".join(filters)

    result = session.run(
        f"""
        MATCH (n:Entity {{uid: $uid}})-[r:HAS_LABEL]->(l:Label)
        WHERE {where} AND r.action = 'add' AND l.novel_id = n.novel_id
        RETURN l.name AS name, r.story_from AS story_from, r.story_until AS story_until,
               r.valid_from AS valid_from, r.valid_until AS valid_until, r.is_valid AS is_valid
        ORDER BY r.story_from, l.name, r.uid
        """,
        **params,
    )
    labels: dict[str, dict] = {}
    for rec in result:
        if rec["name"] in labels:
            continue
        valid_until = rec["valid_until"] or ""
        story_until = (
            int(rec["story_until"])
            if rec["story_until"] not in (None, "")
            else ""
        )
        if (
            chapter
            and valid_until
            and normalize_chapter(valid_until) > normalize_chapter(chapter)
        ):
            valid_until = ""
            story_until = ""
        labels[rec["name"]] = {
            "name": rec["name"],
            "story_from": int(rec["story_from"] or 0),
            "story_until": story_until,
            "valid_from": rec["valid_from"] or "",
            "valid_until": valid_until,
            "is_valid": (
                True
                if chapter is not None or anchor_rank is not None
                else rec["is_valid"] if rec["is_valid"] is not None else True
            ),
        }
    return list(labels.values())
