from graphMemory.middleware.duplicate_detector import check_duplicate_edge
from graphMemory.middleware.property_manager import invalidate_property
from graphMemory.middleware.relation_validator import validate_relation
from graphMemory.middleware.transaction import GraphWriteContext as Session
from graphMemory.models.change_records import EdgeCreated, EdgeInvalidated, EntityStoryChanged
from graphMemory.models.dataclasses import (
    AliasWriteOp,
    EntityUpdates,
    EntityWriteOp,
    EventUpdates,
    FactWriteOp,
    PropInput,
    PropertyWriteOp,
    StoryPlacement,
    WorldWriteOp,
    WritePlan,
    WriteResult,
)
from graphMemory.models.registry import ENTITY_TYPES, LABEL_TRIGGER_RELATIONS, get_relation_meta
from graphMemory.scope import storage_world_id, validate_scope_id
from graphMemory.utils.helpers import display_chapter, generate_uid, normalize_chapter
from graphMemory.extraction import InferredReading


def _explicit_event_anchor(anchor_event_uid: str, anchor_position: str) -> dict | None:
    """Validate and normalize the optional event-anchor pair for a write.

    Args:
        anchor_event_uid: Existing event UID, or an empty string when no anchor
            is requested.
        anchor_position: Relative placement, ``"before"`` or ``"after"``.

    Returns:
        A temporal directive for the transaction layer, or ``None`` when both
        arguments are empty.

    Raises:
        ValueError: If exactly one argument is supplied or the position is not a
            supported explicit insertion side.

    Example:
        ``_explicit_event_anchor("event-1", "before")`` returns the directive
        consumed by ``rank_for_event_anchor``.
    """
    anchor_event_uid = str(anchor_event_uid or "").strip()
    anchor_position = str(anchor_position or "").strip().lower()
    if not anchor_event_uid and not anchor_position:
        return None
    if not anchor_event_uid or not anchor_position:
        raise ValueError(
            "anchor_event_uid and anchor_position must be supplied together"
        )
    if anchor_position not in {"before", "after"}:
        raise ValueError("anchor_position must be 'before' or 'after'")
    return {
        "anchor_event_uid": anchor_event_uid,
        "anchor_position": anchor_position,
    }


def _story_placement_temporal(placement: StoryPlacement | None) -> dict | None:
    """Keep the validated placement in the write plan's temporal directive."""
    if placement is None:
        return None
    if not isinstance(placement, StoryPlacement):
        raise TypeError("placement must be a StoryPlacement")

    return {"placement": placement}


def _normalize_alias_input(alias, *, reveal_chapter: str = "") -> dict:
    """Normalize an extracted alias into the temporal record used by entity writes.

    Args:
        alias: Extracted alias string or temporal alias mapping; for chapter 120, ``{"alias": "\u8840\u6d77\u8001\u7956", "valid_from": "ch.120"}`` records a newly revealed name.
        ``{"alias": "血海老祖", "valid_from": "ch.120"}``.
        reveal_chapter: Default narrative reveal when the alias has no start.

    Returns:
        Mapping with name, normalized narrative bounds, and story bounds.
        ``dict``; for that input, ``{"name": "血海老祖", "valid_from": "ch.00120", "valid_until": "", "story_from": 0, "story_until": ""}``.

    Example:
        When chapter 120 reveals 方源's alias 血海老祖, pass the extracted alias
        mapping above; the result is ready for ``EntityWriteOp.entity_data``."""
    if isinstance(alias, str):
        return {"name": alias, "valid_from": normalize_chapter(reveal_chapter), "valid_until": "",
                "story_from": 0, "story_until": ""}
    return {
        "name": alias.get("name", alias.get("alias", "")),
        "valid_from": normalize_chapter(alias.get("valid_from") or reveal_chapter),
        "valid_until": normalize_chapter(alias.get("valid_until", "")),
        "story_from": alias.get("story_from", 0),
        "story_until": alias.get("story_until", ""),
    }


def _assert_entity_in_novel(session: Session, uid: str, novel_id: str) -> None:
    """Check that a UID belongs to the novel whose graph is being changed.

    Args:
        session: Open graph context used to verify that the target UID belongs to the requested novel before any write; for this call, the lookup is scoped to ``tcjbf``.
        ``Session``; the context supplied to ``MemoryWriter``.
        uid: Previously resolved entity UID; e.g. ``uid="uid-linye-01"``.
        ``fang_yuan_uid = created["data"]["uid"]``.
        novel_id: Owning novel scope; e.g. ``novel_id="tcjbf"``.
        from the graph-memory fixture.

    Raises:
        ValueError: If the UID is missing from the requested novel.

    Returns:
        ``None`` after the entity is found in that novel.

    Example:
        Before writing a relation for 方源, call
        ``_assert_entity_in_novel(session, fang_yuan_uid, TEST_NOVEL_ID)``."""
    record = session.run(
        "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) RETURN n.uid AS uid",
        uid=uid,
        novel_id=novel_id,
    ).single()
    if record is None:
        raise ValueError(f"Entity {uid!r} not found in novel {novel_id!r}")


def _new_entity_update_aliases(
    session: Session,
    uid: str,
    novel_id: str,
    aliases: list,
    *,
    reveal_chapter: str = "",
) -> list[dict]:
    """Normalize proposed aliases and remove names already linked to the entity.

    Args:
        session: Open graph context used for the entity-and-novel-scoped alias lookup; for chapter 12, resolve aliases on ``uid-linye-01`` in novel ``tcjbf`` before adding them.
        ``Session``; the context used by ``update_entity``.
        uid: Entity being updated; e.g. ``uid="uid-linye-01"``.
        novel_id: Entity's novel; e.g. ``novel_id="tcjbf"``.
        aliases: Names extracted for 方源; e.g. ``aliases=[]``.
        ``["血海老祖", {"name": "古月方源", "valid_from": "ch.1"}]``.
        reveal_chapter: Default reveal chapter for aliases introduced here.

    Returns:
        Normalized records for aliases not already attached.
        e.g., ``[{"name": "血海老祖", "valid_from": "", "valid_until": "", "story_from": 0, "story_until": ""}]``.

    Example:
        Use this before building the alias portion of 方源's update operation;
        an existing alias is omitted so the update does not duplicate its link."""

    normalized = [_normalize_alias_input(alias, reveal_chapter=reveal_chapter) for alias in aliases]
    if not normalized:
        return normalized
    requested_names = {
        item.get("name", "") for item in normalized if item.get("name")
    }
    existing_names = {
        str(record["name"])
        for record in session.run(
            "MATCH (:Entity {uid: $uid, novel_id: $novel_id})-[:HAS_ALIAS]->(a:Alias) "
            "WHERE a.name IN $names RETURN a.name AS name",
            uid=uid,
            novel_id=novel_id,
            names=sorted(requested_names),
        )
    }
    return [
        item for item in normalized if item.get("name") not in existing_names
    ]


def _entity_update_property_ops(
    updates: EntityUpdates,
    *,
    novel_id: str,
    world_id: str,
    stored_world_id: str,
) -> list[dict]:
    """Translate property sets and invalidations into transaction-layer operations.

    Args:
        updates: ``EntityUpdates`` containing property set records and/or
            invalidation mappings. For example, a chapter-50 ``境界`` set to
            ``元婴期`` plus invalidation of the old key ``旧境界``.
        novel_id: Owning novel used to qualify each set property's world;
            e.g. ``"tcjbf"``.
        world_id: Default caller-visible world for sets without an override;
            e.g. ``"W0"``.
        stored_world_id: Novel-qualified world key used by invalidations;
            e.g. ``storage_world_id("tcjbf", "W0") == "tcjbf::W0"``.

    Returns:
        Ordered list of operation mappings. A set includes the source fields
        ``key``, ``values``, ``property_uid``, ``create_new``,
        ``resolution_action``, ``keep_old_as_alias``, chapter bounds,
        novel-qualified ``world_id``, ``story_from``, and ``temporal``. An
        invalidation has ``action="invalidate"``, empty ``values``, and the
        supplied stored world ID.

    Example:
        ``updates = EntityUpdates(set_properties=[PropInput(key="境界", values=["元婴期"], valid_from="ch.50")], invalidate_properties=[{"key": "旧境界", "valid_until": "ch.50"}])``
        passed with ``novel_id="tcjbf"``, ``world_id="W0"``, and
        ``stored_world_id="tcjbf::W0"`` yields two ordered operations: the set
        has ``world_id="tcjbf::W0"`` and the invalidation has
        ``action="invalidate"`` with ``values=[]``."""

    prop_ops = [
        {
            "key": prop.key,
            "values": prop.values,
            "property_uid": prop.property_uid,
            "create_new": prop.create_new,
            "resolution_action": prop.resolution_action,
            "keep_old_as_alias": prop.keep_old_as_alias,
            "valid_from": prop.valid_from,
            "valid_until": prop.valid_until,
            "world_id": storage_world_id(novel_id, prop.world_id or world_id),
            "story_from": prop.story_from,
            "temporal": prop.temporal,
            "placement": prop.placement,
        }
        for prop in updates.set_properties
    ]
    prop_ops.extend(
        {
            "key": invalidation["key"],
            "property_uid": invalidation.get("property_uid", ""),
            "values": [],
            "valid_until": invalidation.get("valid_until", ""),
            "story_until": invalidation.get("story_until"),
            "placement": invalidation.get("placement"),
            "version_uid": invalidation.get("version_uid", ""),
            "world_id": stored_world_id,
            "action": "invalidate",
        }
        for invalidation in updates.invalidate_properties
    )
    return prop_ops


def _entity_update_data(
    node,
    updates: EntityUpdates,
    aliases: list[dict],
    *,
    novel_id: str,
    world_id: str,
    story_from: int | None,
    story_until: str | None,
) -> dict:
    """Build the entity-data portion of a resolved entity update operation.

    Args:
        node: Entity mapping returned by novel-scoped resolution, containing
            ``uid``, ``name``, and current ``summary``; e.g. the 林弦 node
            ``{"uid": "uid-linye-01", "name": "林弦", "summary": "修士"}``.
        updates: Requested summary and property changes in an ``EntityUpdates``
            object; e.g. a chapter-50 ``境界`` update to ``元婴期``.
        aliases: Already-normalized aliases not yet linked to this entity; each
            mapping has ``name``, chapter bounds, and story bounds.
        novel_id: Owning novel; e.g. ``"tcjbf"``.
        world_id: Default local world; e.g. ``"W0"``.
        story_from: Optional inclusive story rank to write; ``None`` omits this
            field and preserves the current bound. Example: ``12_000_000``.
        story_until: Optional exclusive story bound; ``None`` preserves the
            current bound, while a supplied value is copied to ``story_until``.

    Returns:
        Entity operation mapping with ``uid``, canonical ``name``,
        ``add_aliases``, ``summary``, ``novel_id``, and local ``world_id``;
        supplied story bounds are included. An unchanged requested summary is
        represented as ``None`` so the write layer does not rewrite it.

    Example:
        For the resolved node ``{"uid": "uid-linye-01", "name": "林弦", "summary": "修士"}``,
        ``updates=EntityUpdates(summary="修士")`` and ``aliases=[]`` produce
        ``{"uid": "uid-linye-01", "name": "林弦", "add_aliases": [], "summary": None, "novel_id": "tcjbf", "local_world_id": "W0"}``;
        the unchanged summary is omitted from the graph mutation."""

    summary = updates.summary
    if summary is not None and summary == (node.get("summary", "") or ""):
        summary = None
    data = {
        "uid": node["uid"],
        "name": node["name"],
        "add_aliases": aliases,
        "summary": summary,
        "novel_id": novel_id,
        "local_world_id": world_id,
    }
    if story_from is not None:
        data["story_from"] = story_from
    if story_until is not None:
        data["story_until"] = story_until
    return data


def _entity_update_response(uid: str, name: str, result: WriteResult) -> dict:
    """Project a transaction result into the public entity-update response.

    Args:
        uid: Resolved entity UID; e.g. ``uid="uid-linye-01"``.
        name: Current canonical name; e.g. ``name="林越"``.
        result: ``WriteResult`` after the entity update transaction; it contains typed ``changes`` and ``property_outcomes`` that determine whether the public status is ``updated`` or ``skipped``.
        setting 方源's ``境界`` to ``元婴期`` at ``ch.50``.

    Returns:
        Mapping with ``ok=True``, ``status``, ``data.uid``, ``data.name``,
        ``data.property_outcomes``, and ``changes``. If ``result.changes`` is
        empty, status is ``skipped`` and the response also includes ``message``.

    Example:
        If ``result`` contains only the skipped ``职位`` outcome for 林弦 and
        no changes, ``_entity_update_response("uid-linye-01", "林弦", result)``
        returns ``status="skipped"``, preserves that outcome under
        ``data.property_outcomes``, sets ``changes=[]``, and adds the no-retry
        message."""

    status = "updated" if result.changes else "skipped"
    response = {
        "ok": True,
        "status": status,
        "data": {
            "uid": uid,
            "name": name,
            "property_outcomes": result.property_outcomes,
        },
        "changes": result.changes,
    }
    if status == "skipped":
        response["message"] = (
            "No graph change: the requested values, summary, and aliases are already "
            "current. Treat this item as covered and do not retry the same update."
        )
    return response


def add_entity(
    session: Session,
    name: str,
    type: str,
    aliases: list[str] = None,
    properties: list[PropInput] = None,
    summary: str = None,
    *,
    novel_id: str,
    world_id: str,
    story_from: int = None,
    story_until: str = "",
    reveal_chapter: str = "",
) -> dict:
    """Create one entity and its initial properties, or report an exact existing match.

    Name-and-type lookup is scoped to the novel. A match is returned for caller
    review; it is not silently merged. A new entity and its initial properties
    are committed in one WritePlan.

    Args:
        session: Open graph context used for novel-scoped identity resolution and one write-plan commit; for the example chapter, the tenant is ``tcjbf`` and the local world is ``W0``.
        ``MemoryWriter`` for the novel.
        name: Canonical entity name; e.g. ``name="林越"``.
        type: Registered entity kind; e.g. ``type="人物"``.
        aliases: Known names; e.g. ``aliases="林越"``.
        properties: Initial temporal properties; e.g. ``properties=[]``.
        ``[PropInput(key="境界", values=["凡人"], valid_from="ch.1")]``.
        summary: Entity summary; e.g. ``summary="林越发现旧钥匙后返回旧城。"``.
        novel_id: Owning novel; e.g. ``novel_id="tcjbf"``.
        world_id: Local world; e.g. ``world_id="W0"``.
        story_from: Optional inclusive rank; e.g. ``story_from=12``.
        story_until: Exclusive end bound, empty while current; e.g. ``story_until="林越"``.
        e.g., ``""`` for a current entity.
        reveal_chapter: Chapter in which the initial name, summary, and undated aliases are revealed.

    Returns:
        ``ok/status/data/changes`` mapping.
        ``{"ok": True, "status": "created", "data": {"uid": created_uid, "name": "方源", "type": "人物"}, "changes": graph_write_result.changes}``; an exact match returns ``status="exists"`` with current aliases and summary.

    Raises:
        ValueError: If ``type`` is not a registered entity kind.

    Example:
        ``created = add_entity(session, "方源", "人物", aliases=["古月方源"], properties=[PropInput(key="境界", values=["凡人"], valid_from="ch.1")], summary="古月一族少年", novel_id=TEST_NOVEL_ID, world_id="W0")``
        Retain ``created["data"]["uid"]`` for later fact writes."""
    if type not in ENTITY_TYPES:
        raise ValueError(f"Invalid entity type: {type}. Must be one of {ENTITY_TYPES}")

    aliases = aliases or []
    properties = properties or []

    # Exact name+type check — if exists, report back to caller (LLM) for decision
    stored_world_id = storage_world_id(novel_id, world_id)
    result = session.run(
        "MATCH (n:Entity {novel_id: $novel_id, name: $name, type: $type}) "
        "OPTIONAL MATCH (n)-[:HAS_ALIAS]->(a:Alias) "
        "RETURN n, collect(a) AS alias_nodes",
        novel_id=novel_id, name=name, type=type,
    )
    record = result.single()
    if record:
        node = record["n"]
        alias_nodes = record.get("alias_nodes", [])
        return {
            "ok": True,
            "status": "exists",
            "data": {
                "uid": node.get("uid", ""),
                "name": node.get("name", ""),
                "type": node.get("type", ""),
                "summary": node.get("summary", ""),
                "aliases": [
                    {"name": a.get("name", ""),
                     "valid_from": display_chapter(a.get("valid_from", "")),
                     "valid_until": display_chapter(a.get("valid_until", ""))}
                    for a in (alias_nodes or [])
                ],
            },
            "changes": [],
        }

    # No match — create new entity
    uid = generate_uid()
    from datetime import datetime
    now = datetime.now().isoformat()

    normalized_aliases = [_normalize_alias_input(a, reveal_chapter=reveal_chapter) for a in aliases]

    op = EntityWriteOp(
        op_type="create",
        entity_data={
            "uid": uid,
            "name": name,
            "type": type,
            "aliases": normalized_aliases,
            "summary": summary or "",
            "profile_chapter": normalize_chapter(reveal_chapter),
            "novel_id": novel_id,
            "world_id": stored_world_id,
            "local_world_id": world_id,
            "story_from": story_from,
            "story_until": story_until,
            "created_at": now,
            "updated_at": now,
        },
        prop_ops=[
            {"key": p.key, "values": p.values,
             "property_uid": p.property_uid,
             "create_new": True,
             "resolution_action": p.resolution_action,
             "keep_old_as_alias": p.keep_old_as_alias,
             "valid_from": p.valid_from, "valid_until": p.valid_until,
             "world_id": storage_world_id(novel_id, p.world_id or world_id),
             "story_from": p.story_from, "temporal": p.temporal}
            for p in properties
        ],
    )
    plan = WritePlan(batch_id=f"single-{uid}")
    plan.entity_ops.append(op)
    plan.affected_entity_uids.add(uid)

    wr = session.execute_write_plan(plan)
    return {
        "ok": True, "status": "created",
        "data": {"uid": uid, "name": name, "type": type},
        "changes": wr.changes,
    }


def update_entity(
    session: Session,
    entity_uid: str = None,
    entity_name: str = None,
    updates: EntityUpdates = None,
    *,
    novel_id: str,
    world_id: str,
    story_from: int = None,
    story_until: str = None,
    reveal_chapter: str = "",
) -> dict:
    """Apply summary, alias, property, or story-bound changes to one novel-scoped entity.

    Resolution and alias reads use the requested novel. All changes are committed
    through one transaction WritePlan; an identical request reports ``skipped``.

    Args:
        session: Open graph write context supplied by ``MemoryWriter``; it
            resolves the entity and commits the assembled ``WritePlan``.
        entity_uid: Preferred stable UID when known; e.g.
            ``"uid-linye-01"``. Resolution is still scoped to ``novel_id``.
        entity_name: Canonical-name fallback used when no UID is supplied;
            e.g. ``"林弦"``.
        updates: ``EntityUpdates`` request for summary, aliases, and property
            changes; e.g. set 林弦's ``职位`` to ``组长`` at ``ch.12``.
        novel_id: Owning novel; e.g. ``"tcjbf"``.
        world_id: Default local world; e.g. ``"W0"``.
        story_from: Optional inclusive integer story rank; ``None`` leaves the
            current rank unchanged.
        story_until: Optional exclusive story bound; ``None`` leaves the
            current bound unchanged.

    Returns:
        Public write mapping with ``ok``, ``status``, ``data.uid``,
        ``data.name``, ``data.property_outcomes``, and ``changes``. A no-op
        returns ``status="skipped"`` with the explanatory ``message``.

    Example:
        ``result = update_entity(session, entity_uid="uid-linye-01", updates=EntityUpdates(set_properties=[PropInput(key="职位", values=["组长"], valid_from="ch.12")]), novel_id="tcjbf", world_id="W0")``
        For a real graph context where 林弦's current ``职位`` is not yet
        ``组长``, the result has ``ok=True``, ``status="updated"``, the
        resolved UID/name under ``data``, and the committed property change in
        ``changes``; the previous chapter value remains in history with its
        temporal end bound."""

    from graphMemory.tools.read_tools import _resolve_entity

    node = _resolve_entity(
        session, uid=entity_uid, name=entity_name, novel_id=novel_id
    )
    stored_world_id = storage_world_id(novel_id, world_id)
    _require_event_world(node, stored_world_id)
    uid = node["uid"]
    name = node["name"]
    aliases = _new_entity_update_aliases(
        session, uid, novel_id, updates.add_aliases or [], reveal_chapter=reveal_chapter,
    )
    entity_data = _entity_update_data(
        node,
        updates,
        aliases,
        novel_id=novel_id,
        world_id=world_id,
        story_from=story_from,
        story_until=story_until,
    )
    if reveal_chapter:
        entity_data["profile_chapter"] = normalize_chapter(reveal_chapter)
    op = EntityWriteOp(
        op_type="update",
        entity_data=entity_data,
        prop_ops=_entity_update_property_ops(
            updates,
            novel_id=novel_id,
            world_id=world_id,
            stored_world_id=stored_world_id,
        ),
    )
    plan = WritePlan(batch_id=f"update-{uid}")
    plan.entity_ops.append(op)
    plan.affected_entity_uids.add(uid)
    result = session.execute_write_plan(plan)
    return _entity_update_response(uid, name, result)


def add_fact(
    session: Session,
    source_uid: str = None,
    source_name: str = None,
    target_uid: str = None,
    target_name: str = None,
    relation: str = None,
    role: str = None,
    description: str = None,
    valid_from: str = "",
    valid_until: str = "",
    world_id: str = "",
    story_from: int = None,
    story_until: str = "",
    revealed_at: str = "",
    event_uid: str = "",
    *,
    novel_id: str,
    anchor_event_uid: str = "",
    anchor_position: str = "",
    placement: StoryPlacement | None = None,
    reading: InferredReading | None = None,
    atypical_reason: str | None = None,
) -> dict:
    """Create a temporally scoped relation between two entities in one novel.

    Both endpoints are resolved in ``novel_id`` before relation validation. An
    exact duplicate for the same world and role is returned as ``skipped``;
    inferred readings additionally require the same status and description.
    otherwise the edge is committed in one WritePlan.

    Args:
        session: Open graph context for novel-scoped endpoint resolution, duplicate checking, and commit; the relation write below uses ``tcjbf`` / ``W0``.
        ``Session``; the context used by ``MemoryWriter``.
        atypical_reason: Agent calls supply an empty string to request a warning
            or explicit textual evidence to acknowledge an unusual type pair.
            None preserves direct writer validation for existing clients.
        source_uid: Known source UID; e.g. ``source_uid="uid-linye-01"``.
        source_name: Source-name fallback; e.g. ``source_name="林越"``.
        target_uid: Known target UID; e.g. ``target_uid="uid-linye-01"``.
        target_name: Target-name fallback; e.g. ``target_name="林越"``.
        relation: Registered relation; e.g. ``relation="林越"``.
        role: Optional edge role; e.g. ``role="林越"``.
        description: Evidence summary; e.g. ``description="林越"``.
        valid_from: Narrative reveal chapter; e.g. ``valid_from="林越"``.
        valid_until: Exclusive narrative end, empty while current; e.g. ``valid_until="林越"``.
        e.g., ``""``.
        world_id: Local story world; e.g. ``world_id="W0"``.
        story_from: Optional inclusive story rank; e.g. ``story_from=12``.
        ``50_000_000``.
        story_until: Exclusive story-time bound; e.g. ``story_until="林越"``.
        revealed_at: Reveal-time chapter override; e.g. ``revealed_at="林越"``.
        event_uid: Related event UID; e.g. ``event_uid="林越"``.
        established the relation.
        novel_id: Novel owning both endpoints and edge; e.g. ``novel_id="tcjbf"``.
        reading: Validated inferred interpretation, or None for the usual fact identity.
        ``TEST_NOVEL_ID``.

    Returns:
        Public ``ok/status/data/changes`` mapping.
        returns ``status="created"`` with resolved endpoint UIDs and edge UID;
        an exact duplicate returns ``status="skipped"``.

    Raises:
        ValueError: If an endpoint is unresolved in the novel or the relation is
        invalid for the endpoint entity types.

    Example:
        ``result = add_fact(session, source_uid=fang_yuan_uid, target_uid=tian_ting_uid, relation="HOSTILE_TO", description="天庭持续追查方源的行踪", valid_from="ch.50", revealed_at="ch.50", world_id="W0", novel_id=TEST_NOVEL_ID)``
        Use the returned status to avoid retrying an exact duplicate edge."""
    temporal_anchor = _explicit_event_anchor(anchor_event_uid, anchor_position)
    placement_temporal = _story_placement_temporal(placement)
    if temporal_anchor and placement_temporal:
        raise ValueError(
            "placement cannot be combined with anchor_event_uid/anchor_position"
        )
    temporal_anchor = placement_temporal or temporal_anchor
    if placement is not None and story_from is not None:
        raise ValueError("story_from cannot be combined with placement")
    from graphMemory.tools.read_tools import _resolve_entity
    source_node = _resolve_entity(
        session, uid=source_uid, name=source_name, novel_id=novel_id
    )
    target_node = _resolve_entity(
        session, uid=target_uid, name=target_name, novel_id=novel_id
    )
    local_world = world_id
    world_id = storage_world_id(novel_id, local_world)

    source_uid = source_node["uid"]
    target_uid = target_node["uid"]
    source_type = source_node["type"]
    target_type = target_node["type"]

    # Validate relation type
    validation = validate_relation(source_type, target_type, relation)
    if atypical_reason is None and not validation["valid"]:
        raise ValueError(validation["reason"])
    acknowledgement = {}
    if atypical_reason is not None:
        from graphMemory.models.registry import RELATION_REGISTRY
        meta = RELATION_REGISTRY.get(relation)
        if meta is None:
            raise ValueError("未知关系类型")
        if not validation["valid"] or validation.get("warning"):
            if not atypical_reason.strip():
                return {"ok": False, "status": "needs_confirmation", "changes": [],
                        "data": {"source_type": source_type, "target_type": target_type,
                                 "relation": relation, "expected_sources": meta.source_types,
                                 "expected_targets": meta.target_types},
                        "message": "关系端点类型非常规，尚未写入。请核对方向和原文，修正关系或提供 atypical_reason 说明原文依据后写入。"}
            acknowledgement = {"atypical_reason": atypical_reason.strip()}

    # Check for exact duplicate
    duplicate = check_duplicate_edge(
        session,
        source_uid,
        target_uid,
        relation,
        role or "",
        world_id=world_id,
        novel_id=novel_id,
        reading=reading,
    )
    if duplicate:
        return {
            "ok": True, "status": "skipped",
            "data": {"reason": "exact_duplicate", "existing_uid": duplicate.uid},
            "changes": [],
        }

    # Create the edge
    op = FactWriteOp(
        op_type="create",
        source_uid=source_uid,
        target_uid=target_uid,
        relation=relation,
        role=role or "",
        description=description or "",
        valid_from=valid_from,
        valid_until=valid_until,
        source_text=description or "",
        world_id=world_id,
        novel_id=novel_id,
        local_world_id=local_world,
        story_from=story_from,
        story_until=story_until,
        revealed_at=revealed_at or valid_from,
        event_uid=event_uid,
        temporal=temporal_anchor,
    )

    plan = WritePlan(batch_id=f"fact-{generate_uid()}")
    plan.fact_ops.append(op)
    plan.affected_entity_uids.update([source_uid, target_uid])

    plan.all_ops_for_logging.append({
        "operation": "create_edge",
        "target_uid": "",
        "target_type": "edge",
        "detail": {
            "source_uid": source_uid,
            "target_uid": target_uid,
            "relation": relation,
            "role": role,
            **acknowledgement,
        },
    })

    wr = session.execute_write_plan(plan)
    created = next((change for change in wr.changes if isinstance(change, EdgeCreated)), None)
    return {
        "ok": True, "status": "created",
        "data": {
            **({"uid": created.uid, "story_from": created.story_from} if created else {}),
            "source_uid": source_uid,
            "target_uid": target_uid,
            "relation": relation,
            "role": role or "",
            **acknowledgement,
        },
        "changes": wr.changes,
    }


def invalidate_fact(
    session: Session,
    fact_uid: str,
    valid_until: str = "",
    reason: str = None,
    story_until: str = "",
    world_id: str = "",
    *,
    novel_id: str,
    placement: StoryPlacement | None = None,
) -> dict:
    """Close an edge's validity at a narrative chapter or story-time bound.

    This is a temporal invalidation: the edge remains in history with its UID and
    can be queried as invalid. Use ``delete_fact`` only when an erroneous edge
    must be physically removed.

    Args:
        session: Open graph context used to resolve the fact and commit its narrative invalidation in the requested novel/world scope.
        ``MemoryWriter`` for the novel.
        fact_uid: Existing edge UID; e.g. ``fact_uid="林越"``.
        the ``HOSTILE_TO`` edge from 方源 to 天庭.
        valid_until: Exclusive narrative end chapter; e.g. ``valid_until="林越"``.
        ``"ch.080"`` when the hostility ceases to hold after chapter 80.
        reason: Optional replacement description for the invalidation record; e.g. ``reason="林越"``.
        story_until: Optional exclusive story-order bound; e.g. ``story_until="林越"``.
        ``"80_000_000"`` when it ends at that story rank.
        novel_id: Novel owning the edge; e.g. ``novel_id="tcjbf"``.

    Returns:
        ``ok/status/data/changes`` mapping.
        ``status="invalidated"`` and ``data={"uid": fact_uid}``.

    Raises:
        ValueError: If the novel scope is invalid or the edge is not found in it.

    Example:
        ``result = invalidate_fact(session, hostility_uid, valid_until="ch.080", reason="双方于第八十章停战", novel_id=TEST_NOVEL_ID)``
        The edge remains queryable with its temporal validity closed at chapter 80."""
    validate_scope_id(novel_id, field="novel_id")
    # Find the edge
    validate_world = storage_world_id(novel_id, world_id) if world_id else ""
    world_filter = " AND r.world_id = $world_id" if validate_world else ""
    result = session.run(
        """
        MATCH (a:Entity {novel_id: $novel_id})-[r {novel_id: $novel_id}]->
              (b:Entity {novel_id: $novel_id})
        WHERE r.uid = $uid""" + world_filter + """
        RETURN a.uid AS source_uid, b.uid AS target_uid, type(r) AS relation,
               r.world_id AS world_id, r.is_valid AS is_valid,
               r.valid_until AS existing_valid_until,
               a.type AS source_type, b.type AS target_type, b.name AS target_name
        """,
        uid=fact_uid, novel_id=novel_id,
        **({"world_id": validate_world} if validate_world else {}),
    )
    record = result.single()
    if not record:
        raise ValueError(f"Edge not found: {fact_uid}")

    data = dict(record)
    if data.get("is_valid") is False or data.get("existing_valid_until") not in (None, ""):
        return {
            "ok": True,
            "status": "skipped",
            "data": {"uid": fact_uid, "reason": "already_ended"},
            "changes": [],
        }
    relation = data["relation"]

    placement_temporal = _story_placement_temporal(placement)
    if placement is not None and story_until not in (None, ""):
        raise ValueError("story_until cannot be combined with placement")

    op = FactWriteOp(
        op_type="invalidate",
        source_uid=data["source_uid"],
        target_uid=data["target_uid"],
        relation=relation,
        existing_uid=fact_uid,
        novel_id=novel_id,
        valid_until=valid_until,
        description=reason or "",
        story_until=story_until,
        world_id=data.get("world_id") or validate_world,
        temporal=placement_temporal,
    )

    plan = WritePlan(batch_id=f"invalidate-{fact_uid}")
    plan.fact_ops.append(op)
    plan.affected_entity_uids.update([data["source_uid"], data["target_uid"]])

    plan.all_ops_for_logging.append({
        "operation": "invalidate_edge",
        "target_uid": fact_uid,
        "target_type": "edge",
        "detail": {"reason": reason},
    })

    wr = session.execute_write_plan(plan)
    if not wr.facts_invalidated:
        return {
            "ok": True,
            "status": "skipped",
            "data": {"uid": fact_uid, "reason": "already_ended"},
            "changes": [],
        }
    ended = next((change for change in wr.changes if isinstance(change, EdgeInvalidated)), None)
    return {
        "ok": True, "status": "invalidated",
        "data": {"uid": fact_uid, **({"story_until": int(ended.story_until)} if ended else {})},
        "changes": wr.changes,
    }


def delete_fact(session: Session, fact_uid: str, *, novel_id: str) -> dict:
    """Physically remove an incorrectly extracted edge in one novel.

    Unlike ``invalidate_fact``, deletion leaves no historical edge residue and
    revokes labels that the edge triggered. Deleting a missing edge is an
    idempotent no-op.

    Args:
        session: Open graph context used to resolve and delete the selected fact in the requested novel scope.
        ``MemoryWriter``.
        fact_uid: Existing edge UID; e.g. ``fact_uid="林越"``.
        for an extraction that incorrectly linked 方源 to 天庭 as a member.
        novel_id: Novel owning the edge; e.g. ``novel_id="tcjbf"``.

    Returns:
        ``ok/status/data/changes`` mapping.
        returns ``status="deleted"`` and its UID; a missing edge returns
        ``status="noop"`` with ``reason="not_found"``.

    Raises:
        ValueError: If ``novel_id`` is empty or malformed.

    Example:
        ``result = delete_fact(session, wrong_belongs_to_uid, novel_id=TEST_NOVEL_ID)``
        Use this only after confirming that the extracted relation itself was wrong."""
    validate_scope_id(novel_id, field="novel_id")
    record = session.run(
        """
        MATCH (a:Entity {novel_id: $novel_id})-[r {novel_id: $novel_id}]->
              (b:Entity {novel_id: $novel_id})
        WHERE r.uid = $uid
        RETURN a.uid AS source_uid, b.uid AS target_uid, type(r) AS relation
        """,
        uid=fact_uid, novel_id=novel_id,
    ).single()
    if not record:
        return {"ok": True, "status": "noop",
                "data": {"uid": fact_uid, "reason": "not_found"}, "changes": []}

    data = dict(record)
    op = FactWriteOp(
        op_type="delete",
        source_uid=data["source_uid"],
        target_uid=data["target_uid"],
        relation=data["relation"],
        existing_uid=fact_uid,
        novel_id=novel_id,
    )
    plan = WritePlan(batch_id=f"delete-fact-{fact_uid}")
    plan.fact_ops.append(op)
    plan.affected_entity_uids.update([data["source_uid"], data["target_uid"]])
    plan.all_ops_for_logging.append({
        "operation": "delete_edge", "target_uid": fact_uid,
        "target_type": "edge", "detail": {},
    })
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "deleted",
            "data": {"uid": fact_uid}, "changes": wr.changes}


def delete_entity(session: Session, uid: str, *, novel_id: str) -> dict:
    """Physically remove a wrongly created entity and all graph structure attached to it.

    Deleting an entity also removes all incident edges, aliases, property history,
    and label effects. This is materially broader than correcting one fact; the
    caller is responsible for deciding that the whole entity is erroneous.

    Args:
        session: Open graph context used to resolve the entity and commit its invalidation/deletion under the requested novel scope.
        ``MemoryWriter``.
        uid: Entity UID to remove; e.g. ``uid="uid-linye-01"``.
        for a duplicate 林玄 node created by a mistaken extraction.
        novel_id: Novel owning the entity; e.g. ``novel_id="tcjbf"``.

    Returns:
        ``ok/status/data/changes`` mapping.
        returns ``status="deleted"`` with its UID and canonical name, while a
        missing entity returns ``status="noop"`` and ``reason="not_found"``.

    Raises:
        ValueError: If ``novel_id`` is empty or malformed.

    Example:
        ``result = delete_entity(session, duplicate_xuan_uid, novel_id=TEST_NOVEL_ID)``
        Check the reported change records because every edge attached to that
        duplicate is removed with it."""
    validate_scope_id(novel_id, field="novel_id")
    rec = session.run(
        "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) "
        "RETURN n.name AS name",
        uid=uid,
        novel_id=novel_id,
    ).single()
    if not rec:
        return {"ok": True, "status": "noop",
                "data": {"uid": uid, "reason": "not_found"}, "changes": []}

    op = EntityWriteOp(
        op_type="delete", entity_data={"uid": uid, "novel_id": novel_id}
    )
    plan = WritePlan(batch_id=f"delete-entity-{uid}")
    plan.entity_ops.append(op)
    plan.affected_entity_uids.add(uid)
    plan.all_ops_for_logging.append({
        "operation": "delete_entity", "target_uid": uid,
        "target_type": "entity", "detail": {},
    })
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "deleted",
            "data": {"uid": uid, "name": rec["name"]}, "changes": wr.changes}


def update_fact(
    session: Session,
    fact_uid: str,
    role: str | None = None,
    description: str | None = None,
    revealed_at: str = "",
    *,
    novel_id: str,
    world_id: str = "W0",
) -> dict:
    """Update supplied metadata on a novel- and world-scoped edge.

    None retains a field and an empty string clears it. The write plan owns
    the transaction and preserves the edge's UID, endpoints and time bounds.

    Returns:
        Standard write result with an EdgeUpdated change.

    Raises:
        ValueError: No field was supplied or the scoped edge does not exist.
    """
    if role is None and description is None:
        raise ValueError("update_fact requires role or description")
    stored_world = storage_world_id(novel_id, world_id)
    row = session.run(
        """
        MATCH (a:Entity {novel_id: $novel_id})-[r {uid: $uid, novel_id: $novel_id,
                                                  world_id: $world_id}]->
              (b:Entity {novel_id: $novel_id})
        RETURN a.uid AS source_uid, b.uid AS target_uid, type(r) AS relation
        """,
        uid=fact_uid, novel_id=novel_id, world_id=stored_world,
    ).single()
    if row is None:
        raise ValueError(f"Edge {fact_uid!r} not found in world {world_id!r}")
    plan = WritePlan(batch_id=f"update-fact-{fact_uid}")
    plan.fact_ops.append(FactWriteOp(
        op_type="update", source_uid=row["source_uid"], target_uid=row["target_uid"],
        relation=row["relation"], existing_uid=fact_uid, novel_id=novel_id,
        world_id=stored_world, role=role, description=description, revealed_at=revealed_at,
    ))
    result = session.execute_write_plan(plan)
    return {
        "ok": True, "status": "updated" if result.changes else "skipped", "data": {"uid": fact_uid},
        "changes": result.changes,
    }


# ── Entity direct-set ──────────────────────────────────────


def set_entity_name(session: Session, uid: str, name: str, *, novel_id: str,
                    reveal_chapter: str = "") -> dict:
    """Set the canonical name of an entity without changing its UID.

    Args:
        session: Open graph context used to resolve the entity and write the canonical rename in its novel/world scope.
        ``MemoryWriter``.
        uid: Existing entity UID; e.g. ``uid="uid-linye-01"``.
        name: Correct canonical name; e.g. ``name="林越"``.
        correcting an extraction that used the wrong spelling.
        novel_id: Novel owning the entity; e.g. ``novel_id="tcjbf"``.
        reveal_chapter: Optional chapter that reveals the replacement name.

    Returns:
        Write mapping with ``status="renamed"`` and data containing the same UID
        plus the new name.
        ``{"ok": True, "status": "renamed", "data": {"uid": fang_yuan_uid, "name": "方源"}, "changes": write_result.changes}``.

    Example:
        ``result = set_entity_name(session, fang_yuan_uid, "方源", novel_id=TEST_NOVEL_ID)``
        Existing facts continue to point to ``fang_yuan_uid``."""
    validate_scope_id(novel_id, field="novel_id")
    _assert_entity_in_novel(session, uid, novel_id)
    data = {"uid": uid, "name": name, "novel_id": novel_id}
    if reveal_chapter:
        data["profile_chapter"] = normalize_chapter(reveal_chapter)
    op = EntityWriteOp(op_type="set_name", entity_data=data)
    plan = WritePlan(batch_id=f"set-name-{uid}")
    plan.entity_ops.append(op)
    plan.affected_entity_uids.add(uid)
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "renamed", "data": {"uid": uid, "name": name}, "changes": wr.changes}


def set_entity_type(session: Session, uid: str, type: str, *, novel_id: str) -> dict:
    """Set the registered entity kind while preserving the entity UID.

    Args:
        session: Open graph context used for entity resolution and the type update in the requested novel scope.
        ``MemoryWriter``.
        uid: Existing entity UID; e.g. ``uid="uid-linye-01"``.
        type: Correct registered kind; e.g. ``type="人物"``.
        was mistakenly classified as a generic concept.
        novel_id: Novel owning the entity; e.g. ``novel_id="tcjbf"``.

    Returns:
        Write mapping with ``status="type_changed"`` and data containing UID and
        new kind.

    Example:
        ``result = set_entity_type(session, tian_ting_uid, "势力", novel_id=TEST_NOVEL_ID)``
        The transaction layer validates the type transition and updates the node."""
    validate_scope_id(novel_id, field="novel_id")
    _assert_entity_in_novel(session, uid, novel_id)
    op = EntityWriteOp(
        op_type="set_type", entity_data={"uid": uid, "type": type, "novel_id": novel_id}
    )
    plan = WritePlan(batch_id=f"set-type-{uid}")
    plan.entity_ops.append(op)
    plan.affected_entity_uids.add(uid)
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "type_changed", "data": {"uid": uid, "type": type}, "changes": wr.changes}


def set_entity_summary(session: Session, uid: str, summary: str, *, novel_id: str,
                       reveal_chapter: str = "") -> dict:
    """Replace the summary stored on one novel-scoped entity.

    Args:
        session: Open graph context used for entity resolution and the summary update; a chapter-12 summary rewrite remains a single write-plan commit.
        ``MemoryWriter``.
        uid: Existing entity UID; e.g. ``uid="uid-linye-01"``.
        summary: Updated story-grounded summary; e.g. ``summary="林越发现旧钥匙后返回旧城。"``.
        ``"方源在第五十章突破至元婴期"``.
        novel_id: Novel owning the entity; e.g. ``novel_id="tcjbf"``.
        reveal_chapter: Optional chapter that reveals the replacement summary.

    Returns:
        Write mapping with ``status="summary_changed"`` and data containing the
        entity UID.

    Example:
        ``result = set_entity_summary(session, fang_yuan_uid, "方源在第五十章突破至元婴期", novel_id=TEST_NOVEL_ID)``
        This operation replaces the summary; it does not create another entity."""
    validate_scope_id(novel_id, field="novel_id")
    _assert_entity_in_novel(session, uid, novel_id)
    data = {"uid": uid, "summary": summary, "novel_id": novel_id}
    if reveal_chapter:
        data["profile_chapter"] = normalize_chapter(reveal_chapter)
    op = EntityWriteOp(op_type="set_summary", entity_data=data)
    plan = WritePlan(batch_id=f"set-summary-{uid}")
    plan.entity_ops.append(op)
    plan.affected_entity_uids.add(uid)
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "summary_changed", "data": {"uid": uid}, "changes": wr.changes}


def set_entity_story(session: Session, uid: str, story_from: int = None,
                     story_until: str = None, *, novel_id: str) -> dict:
    """Set optional story-time bounds for an entity without changing narrative reveal time.

    Args:
        session: Open graph context used to resolve the entity and persist its story-rank bounds.
        ``MemoryWriter``.
        uid: Existing entity UID; e.g. ``uid="uid-linye-01"``.
        story_from: Optional inclusive story rank; e.g. ``story_from=12``.
        ``12_000_000`` for 方源's corrected story position.
        story_until: Optional exclusive story bound; e.g. ``story_until="林越"``.
        ``None`` to leave the entity's end bound unchanged.
        novel_id: Novel owning the entity; e.g. ``novel_id="tcjbf"``.

    Returns:
        Write mapping with ``status="story_changed"`` and ``data={"uid": uid}``.

    Example:
        ``result = set_entity_story(session, fang_yuan_uid, story_from=12_000_000, novel_id=TEST_NOVEL_ID)``
        This updates story order, not the chapter in which the fact is revealed."""
    validate_scope_id(novel_id, field="novel_id")
    _assert_entity_in_novel(session, uid, novel_id)
    data = {"uid": uid, "novel_id": novel_id}
    if story_from is not None:
        data["story_from"] = story_from
    if story_until is not None:
        data["story_until"] = story_until
    op = EntityWriteOp(op_type="set_story", entity_data=data)
    plan = WritePlan(batch_id=f"set-entity-story-{uid}")
    plan.entity_ops.append(op)
    plan.affected_entity_uids.add(uid)
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "story_changed", "data": {"uid": uid}, "changes": wr.changes}


def invalidate_entity(session: Session, uid: str, story_until: str = "", *, novel_id: str) -> dict:
    """Soft-invalidate an entity by setting its exclusive story-time end bound.

    The entity and its history remain stored. This is appropriate when an entity
    ceases to exist in the story timeline; use ``delete_entity`` only to remove a
    mistaken entity and all its attached structure.

    Args:
        session: Open graph context used to resolve the entity and commit its narrative invalidation.
        ``MemoryWriter``.
        uid: Existing entity UID; e.g. ``uid="uid-linye-01"``.
        story_until: Exclusive ending story rank; e.g. ``story_until="林越"``.
        ``"80_000_000"`` when the entity stops existing at that point.
        novel_id: Novel owning the entity; e.g. ``novel_id="tcjbf"``.

    Returns:
        Write mapping with ``status="invalidated"`` and ``data={"uid": uid}``.

    Example:
        ``result = invalidate_entity(session, retired_character_uid, story_until="80_000_000", novel_id=TEST_NOVEL_ID)``
        Historical graph reads can still inspect the retired character before its end bound."""
    validate_scope_id(novel_id, field="novel_id")
    _assert_entity_in_novel(session, uid, novel_id)
    op = EntityWriteOp(
        op_type="invalidate",
        entity_data={"uid": uid, "story_until": story_until, "novel_id": novel_id},
    )
    plan = WritePlan(batch_id=f"invalidate-entity-{uid}")
    plan.entity_ops.append(op)
    plan.affected_entity_uids.add(uid)
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "invalidated", "data": {"uid": uid}, "changes": wr.changes}


# ── Edge story ─────────────────────────────────────────────


def set_edge_story(session: Session, uid: str, story_from: int = None,
                   story_until: str = None, *, novel_id: str,
                   world_id: str = "") -> dict:
    """Set story-time bounds on an existing edge while retaining its identity.

    Args:
        session: Open graph context used to locate the relation and commit its story-rank change.
        ``Session``; the context used by ``MemoryWriter``.
        uid: Existing edge UID; e.g. ``uid="uid-linye-01"``.
        方源's relation with 天庭.
        story_from: Optional inclusive story rank; e.g. ``story_from=12``.
        ``50_000_000``.
        story_until: Optional exclusive rank; e.g. ``story_until="林越"``.
        ``None`` to keep the relation open-ended.
        novel_id: Novel owning the edge; e.g. ``novel_id="tcjbf"``.
        world_id: Optional local world used to disambiguate the edge UID.

    Returns:
        Write mapping with ``status="story_changed"`` and edge UID, or an error
        mapping with ``data=None`` when absent.

    Example:
        ``result = set_edge_story(session, hostility_uid, story_from=50_000_000, novel_id=TEST_NOVEL_ID)``
        The relation's narrative ``valid_from`` is unchanged."""
    from graphMemory.tools.read_tools import get_edge_by_uid
    stored_world = (
        world_id if "::" in world_id
        else storage_world_id(novel_id, world_id) if world_id else ""
    )
    edge = get_edge_by_uid(session, uid, novel_id=novel_id, world_id=stored_world)
    if not edge:
        return {"ok": False, "status": "error", "error": f"Edge not found: {uid}",
                "data": None, "changes": []}
    op = FactWriteOp(
        op_type="set_story",
        source_uid=edge["source_uid"], target_uid=edge["target_uid"],
        relation=edge["relation"], existing_uid=uid, novel_id=novel_id,
        world_id=edge["world_id"], story_from=story_from, story_until=story_until,
    )
    plan = WritePlan(batch_id=f"set-edge-story-{uid}")
    plan.fact_ops.append(op)
    plan.affected_entity_uids.update([edge["source_uid"], edge["target_uid"]])
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "story_changed", "data": {"uid": uid}, "changes": wr.changes}


def set_edge_time(session: Session, uid: str, valid_from: str = "",
                  story_from: int = None, revealed_at: str = "", *,
                  novel_id: str, world_id: str = "") -> dict:
    """Change an edge's narrative start and story start while retaining its UID.

    Args:
        session: Open graph context used to locate the relation and commit its narrative time bounds.
        ``Session``; the context used by ``MemoryWriter``.
        uid: Existing edge UID; e.g. ``uid="uid-linye-01"``.
        valid_from: Narrative chapter when the relation is valid; e.g. ``valid_from="林越"``.
        e.g., ``"ch.50"`` after correcting its first chapter.
        story_from: Optional inclusive story rank; e.g. ``story_from=12``.
        ``50_000_000``.
        revealed_at: Chapter that exposes the timing correction; e.g. ``revealed_at="林越"``.
        e.g., ``"ch.80"`` when the correction is learned there.
        novel_id: Novel owning the edge; e.g. ``novel_id="tcjbf"``.
        world_id: Optional local world used to disambiguate the edge UID.

    Returns:
        Write mapping with ``status="time_changed"`` and edge UID, or an error
        mapping with ``data=None`` when absent.

    Example:
        ``result = set_edge_time(session, hostility_uid, valid_from="ch.50", story_from=50_000_000, revealed_at="ch.80", novel_id=TEST_NOVEL_ID)``
        The reveal chapter records when the correction becomes known; it does not
        replace the corrected narrative start."""
    from graphMemory.tools.read_tools import get_edge_by_uid
    stored_world = (
        world_id if "::" in world_id
        else storage_world_id(novel_id, world_id) if world_id else ""
    )
    edge = get_edge_by_uid(session, uid, novel_id=novel_id, world_id=stored_world)
    if not edge:
        return {"ok": False, "status": "error", "error": f"Edge not found: {uid}",
                "data": None, "changes": []}
    op = FactWriteOp(
        op_type="set_time", source_uid=edge["source_uid"],
        target_uid=edge["target_uid"], relation=edge["relation"],
        existing_uid=uid, novel_id=novel_id, valid_from=valid_from, story_from=story_from,
        world_id=edge["world_id"], revealed_at=revealed_at,
    )
    plan = WritePlan(batch_id=f"set-edge-time-{uid}")
    plan.fact_ops.append(op)
    plan.affected_entity_uids.update([edge["source_uid"], edge["target_uid"]])
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "time_changed", "data": {"uid": uid},
            "changes": wr.changes}


# ── Alias ──────────────────────────────────────────────────


def set_alias(
    session: Session,
    entity_uid: str,
    old_name: str,
    new_name: str,
    *,
    novel_id: str,
) -> dict:
    """Rename an existing entity alias while preserving the entity UID.

    Args:
        session: Open graph context used to resolve the entity and commit the alias in its novel scope.
        ``MemoryWriter``.
        entity_uid: Entity whose alias is being corrected; e.g. ``entity_uid="uid-linye-01"``.
        ``fang_yuan_uid``.
        old_name: Current alias text; e.g. ``old_name="林越"``.
        new_name: Corrected alias text; e.g. ``new_name="林越"``.
        novel_id: Owning novel; e.g. ``novel_id="tcjbf"``.

    Returns:
        Mapping with ``status="renamed"`` and ``data={"entity_uid": entity_uid, "new_name": new_name}``.

    Example:
        ``result = set_alias(session, fang_yuan_uid, "血海老祖", "血海魔祖", novel_id=TEST_NOVEL_ID)``
        Use this when the alias record was misspelled but still belongs to 方源."""
    validate_scope_id(novel_id, field="novel_id")
    _assert_entity_in_novel(session, entity_uid, novel_id)
    op = AliasWriteOp(
        op_type="set",
        entity_uid=entity_uid,
        alias_data={
            "old_name": old_name,
            "new_name": new_name,
            "novel_id": novel_id,
        },
    )
    plan = WritePlan(batch_id=f"set-alias-{entity_uid}")
    plan.alias_ops.append(op)
    plan.affected_entity_uids.add(entity_uid)
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "renamed", "data": {"entity_uid": entity_uid, "new_name": new_name}, "changes": wr.changes}


def delete_alias(session: Session, entity_uid: str, name: str, *, novel_id: str) -> dict:
    """Remove one incorrect alias from a novel-scoped entity.

    Args:
        session: Open graph context used to resolve the entity and commit the alias removal in its novel scope.
        ``MemoryWriter``.
        entity_uid: Entity whose alias is being removed; e.g. ``entity_uid="uid-linye-01"``.
        ``fang_yuan_uid``.
        name: Alias text to remove; e.g. ``name="林越"``.
        mistakenly attached to 方源.
        novel_id: Owning novel; e.g. ``novel_id="tcjbf"``.

    Returns:
        Mapping with ``status="deleted"`` and data containing the entity UID and
        removed name.

    Example:
        ``result = delete_alias(session, fang_yuan_uid, "天庭之主", novel_id=TEST_NOVEL_ID)``
        This removes the alias association; it does not delete either entity."""
    validate_scope_id(novel_id, field="novel_id")
    _assert_entity_in_novel(session, entity_uid, novel_id)
    op = AliasWriteOp(
        op_type="delete",
        entity_uid=entity_uid,
        alias_data={"name": name, "novel_id": novel_id},
    )
    plan = WritePlan(batch_id=f"delete-alias-{entity_uid}")
    plan.alias_ops.append(op)
    plan.affected_entity_uids.add(entity_uid)
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "deleted", "data": {"entity_uid": entity_uid, "name": name}, "changes": wr.changes}


# ── Property direct ────────────────────────────────────────


def set_property(session: Session, uid: str, key: str, values: list,
                 world_id: str = "", story_from: int = 0, *, novel_id: str,
                 property_uid: str = "", version_uid: str = "") -> dict:
    """Replace values on one identified property version in a local world.

    This direct setter addresses the existing version by entity, canonical key,
    world, story rank, and optionally property UID; it is not the normal path for
    creating a new temporal version.

    Args:
        session: Open graph context used to resolve the stable property slot and commit its version change.
        ``MemoryWriter``.
        uid: Entity owning the property; e.g. ``uid="uid-linye-01"``.
        key: Canonical property key; e.g. ``key="林越"``.
        values: Replacement value list; e.g. ``values=[]``.
        world_id: Local world scope; e.g. ``world_id="W0"``.
        story_from: Version's story-rank start; e.g. ``story_from=12``.
        ``50_000_000`` for 方源's chapter-50 cultivation version.
        novel_id: Owning novel; e.g. ``novel_id="tcjbf"``.
        property_uid: Stable property-version UID when known; e.g. ``property_uid="林越"``.
        ``cultivation_version_uid`` from the prior read, or ``""`` for key-based resolution.

    Returns:
        Mapping with status ``set`` or ``unresolved``, entity/property identity,
        property outcomes, and transaction changes.

    Example:
        ``result = set_property(session, fang_yuan_uid, "境界", ["元婴期"], world_id="W0", story_from=50_000_000, novel_id=TEST_NOVEL_ID, property_uid=cultivation_version_uid)``
        The selector identifies 方源's W0 version; it does not create a second slot."""
    validate_scope_id(novel_id, field="novel_id")
    _assert_entity_in_novel(session, uid, novel_id)
    op = PropertyWriteOp(op_type="set", entity_uid=uid, key=key,
                         property_uid=property_uid,
                         version_uid=version_uid,
                         world_id=world_id, story_from=story_from, values=values,
                         novel_id=novel_id)
    plan = WritePlan(batch_id=f"set-prop-{uid}")
    plan.property_ops.append(op)
    plan.affected_entity_uids.add(uid)
    wr = session.execute_write_plan(plan)
    status = "set" if wr.changes else "unresolved"
    return {"ok": True, "status": status,
            "data": {"uid": uid, "property_uid": property_uid,
                     "requested_key": key, "property_outcomes": wr.property_outcomes},
            "changes": wr.changes}


def set_property_reveal(session: Session, uid: str, key: str, reveal_at: str,
                        world_id: str = "", story_from: int = 0, *, novel_id: str,
                        property_uid: str = "", version_uid: str = "") -> dict:
    """Move the reveal chapter of one property version without changing its identity.

    Args:
        session: Open graph context used to resolve the existing property slot and append a chapter reveal without reallocating story rank.
        ``MemoryWriter``.
        uid: Entity owning the property; e.g. ``uid="uid-linye-01"``.
        key: Canonical property key; e.g. ``key="林越"``.
        reveal_at: Correct narrative reveal chapter; e.g. ``reveal_at="林越"``.
        ``"ch.50"`` if 方源's 元婴期 breakthrough was misdated.
        world_id: Local world scope; e.g. ``world_id="W0"``.
        story_from: Version's story-rank start; e.g. ``story_from=12``.
        ``50_000_000``.
        novel_id: Owning novel; e.g. ``novel_id="tcjbf"``.
        property_uid: Stable version UID when known; e.g. ``property_uid="林越"``.
        ``cultivation_version_uid`` read from that property version.

    Returns:
        Mapping with ``status="updated"`` or ``"unresolved"``, normalized
        ``reveal_at``, property outcomes, and changes.

    Example:
        ``result = set_property_reveal(session, fang_yuan_uid, "境界", "ch.50", world_id="W0", story_from=50_000_000, novel_id=TEST_NOVEL_ID, property_uid=cultivation_version_uid)``
        The value history remains the same; only the narrative reveal timestamp moves."""
    validate_scope_id(novel_id, field="novel_id")
    _assert_entity_in_novel(session, uid, novel_id)
    op = PropertyWriteOp(
        op_type="set_reveal", entity_uid=uid, key=key,
        property_uid=property_uid, world_id=world_id,
        version_uid=version_uid, story_from=story_from, reveal_at=reveal_at,
        novel_id=novel_id,
    )
    plan = WritePlan(batch_id=f"set-property-reveal-{uid}")
    plan.property_ops.append(op)
    plan.affected_entity_uids.add(uid)
    wr = session.execute_write_plan(plan)
    status = "updated" if wr.changes else "unresolved"
    return {
        "ok": True, "status": status,
        "data": {
            "uid": uid, "property_uid": property_uid,
            "requested_key": key, "reveal_at": normalize_chapter(reveal_at),
            "property_outcomes": wr.property_outcomes,
        },
        "changes": wr.changes,
    }


def set_property_story(
    session: Session,
    uid: str,
    property_uid: str,
    version: int | None = None,
    expected_story_from: int | None = None,
    story_from: int | None = None,
    story_until: int | str | None = None,
    previous_version: int | None = None,
    version_uid: str = "",
    previous_version_uid: str = "",
    *,
    novel_id: str,
    world_id: str,
) -> dict:
    """Correct the story interval of one exact property-history version.

    The stable ``property_uid`` plus ``version`` (or an expected old start
    rank) identifies the version.  ``story_from`` and ``story_until`` are
    replacement coordinates; omitted endpoints remain unchanged.  A supplied
    ``previous_version`` explicitly requests the matching adjacent end repair
    and is applied in the same WritePlan transaction.

    Args:
        session: Open graph write context that owns the transaction.
        uid: Entity owning the stable property slot.
        property_uid: Exact property-slot UID from ``list_properties``.
        version: One-based history version selector, when known.
        expected_story_from: Compare-and-set old start rank when the version
            number is not known or when the caller wants a stale-write guard.
        story_from: Replacement inclusive story start; omitted to preserve it.
        story_until: Replacement exclusive story end; omitted to preserve it.
        previous_version: Optional immediately preceding version whose old end
            must match the selected version's old start before it is moved.
        novel_id: Owning novel tenant.
        world_id: Local world line, such as ``"W0"``.

    Returns:
        Unified write result.  A successful correction has ``status="updated"``
        and one ``PropertyStoryChanged`` record; stale or missing selectors are
        reported without modifying the graph.

    Raises:
        ValueError: If no exact selector is supplied or a rank interval is
            invalid.

    Example:
        ``set_property_story(session, "e-1", "p-realm", version=2,
        expected_story_from=3000000, story_from=4000000,
        previous_version=1, novel_id="novel-a", world_id="W0")`` moves v2 and
        its explicitly matching v1 boundary together.
    """
    validate_scope_id(novel_id, field="novel_id")
    if not property_uid:
        raise ValueError("property_uid is required")
    if not version_uid and version is None and expected_story_from is None:
        raise ValueError("version_uid, version, or expected_story_from is required")
    _assert_entity_in_novel(session, uid, novel_id)
    stored_world_id = (
        world_id
        if world_id.startswith(f"{novel_id}::")
        else storage_world_id(novel_id, world_id)
    )
    op = PropertyWriteOp(
        op_type="set_story",
        entity_uid=uid,
        property_uid=property_uid,
        world_id=stored_world_id,
        novel_id=novel_id,
        version=version,
        expected_story_from=expected_story_from,
        new_story_from=story_from,
        story_until=story_until,
        previous_version=previous_version,
        version_uid=version_uid,
        previous_version_uid=previous_version_uid,
    )
    plan = WritePlan(batch_id=f"set-property-story-{uid}-{property_uid}")
    plan.property_ops.append(op)
    plan.affected_entity_uids.add(uid)
    wr = session.execute_write_plan(plan)
    outcome = next(
        (item for item in reversed(wr.property_outcomes)
         if item.get("action") == "set_story"),
        {},
    )
    if not wr.changes and outcome.get("status") not in {"skipped"}:
        # A correction is a compare-and-set operation.  Let the enclosing
        # MemoryRepair chapter transaction roll back the complete patch rather
        # than allowing a stale/missing selector to look like success.
        raise ValueError(
            "property story correction failed: "
            f"{outcome.get('status', 'unresolved')}"
        )
    return {
        "ok": True,
        "status": "updated" if wr.changes else outcome.get("status", "unresolved"),
        "data": {
            "uid": uid,
            "property_uid": property_uid,
            "version": outcome.get("version", version or 0),
            "property_outcome": outcome,
        },
        "changes": wr.changes,
    }


def delete_property(session: Session, uid: str, key: str, world_id: str = "",
                    story_from: int = 0, *, novel_id: str,
                    property_uid: str = "", version_uid: str = "") -> dict:
    """Delete one selected property version and compact its version chain as needed.

    Args:
        session: Open graph context used to resolve the property slot and commit its invalidation.
        ``MemoryWriter``.
        uid: Entity owning the property; e.g. ``uid="uid-linye-01"``.
        key: Canonical property key; e.g. ``key="林越"``.
        world_id: Local world scope; e.g. ``world_id="W0"``.
        story_from: Version's story-rank start; e.g. ``story_from=12``.
        ``50_000_000`` for the version introduced at that rank.
        novel_id: Owning novel; e.g. ``novel_id="tcjbf"``.
        property_uid: Stable version UID when known; e.g. ``property_uid="林越"``.
        ``cultivation_version_uid`` from the property read.

    Returns:
        Mapping with status ``deleted`` or ``unresolved``, requested entity/key,
        property outcomes, and changes.

    Example:
        ``result = delete_property(session, fang_yuan_uid, "境界", world_id="W0", story_from=50_000_000, novel_id=TEST_NOVEL_ID, property_uid=cultivation_version_uid)``
        Use the exact version selector when removing a mistaken chapter-50 value."""
    validate_scope_id(novel_id, field="novel_id")
    _assert_entity_in_novel(session, uid, novel_id)
    op = PropertyWriteOp(op_type="delete", entity_uid=uid, key=key,
                         property_uid=property_uid,
                         version_uid=version_uid,
                         world_id=world_id, story_from=story_from,
                         novel_id=novel_id)
    plan = WritePlan(batch_id=f"delete-prop-{uid}")
    plan.property_ops.append(op)
    plan.affected_entity_uids.add(uid)
    wr = session.execute_write_plan(plan)
    status = "deleted" if wr.changes else "unresolved"
    return {"ok": True, "status": status,
            "data": {"uid": uid, "property_uid": property_uid,
                     "requested_key": key, "property_outcomes": wr.property_outcomes},
            "changes": wr.changes}


def add_property_alias(session: Session, uid: str, property_uid: str, alias: str,
                       world_id: str = "", *, novel_id: str) -> dict:
    """Add a confirmed alternate name to a stable property slot.

    Args:
        session: Open graph context used to resolve the slot and add an active alias within the caller-owned transaction.
        ``MemoryWriter``.
        uid: Entity owning the property; e.g. ``uid="uid-linye-01"``.
        property_uid: Stable property slot UID; e.g. ``property_uid="林越"``.
        ``cultivation_property_uid`` read for 方源's cultivation property.
        alias: Confirmed alternate key; e.g. ``alias="林越"``.
        alternate label for ``境界``.
        world_id: Local world scope; e.g. ``world_id="W0"``.
        novel_id: Owning novel; e.g. ``novel_id="tcjbf"``.

    Returns:
        Mapping with status ``updated`` or ``skipped``, entity/property IDs,
        alias, outcomes, and changes.

    Example:
        ``result = add_property_alias(session, fang_yuan_uid, cultivation_property_uid, "修为境界", world_id="W0", novel_id=TEST_NOVEL_ID)``
        Future extraction can resolve ``修为境界`` to the same stable slot."""
    validate_scope_id(novel_id, field="novel_id")
    _assert_entity_in_novel(session, uid, novel_id)
    op = PropertyWriteOp(
        op_type="alias_add", entity_uid=uid, property_uid=property_uid,
        key=alias, world_id=world_id, novel_id=novel_id,
    )
    plan = WritePlan(batch_id=f"property-alias-add-{uid}", property_ops=[op])
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "updated" if wr.changes else "skipped",
            "data": {"uid": uid, "property_uid": property_uid,
                     "alias": alias, "property_outcomes": wr.property_outcomes},
            "changes": wr.changes}


def deprecate_property_alias(session: Session, uid: str, property_uid: str,
                             alias: str, world_id: str = "", *, novel_id: str) -> dict:
    """Stop resolving a property alias automatically while retaining its audit history.

    Args:
        session: Open graph context used to resolve the slot and deprecate the selected alias within the caller-owned transaction.
        ``MemoryWriter``.
        uid: Entity owning the property; e.g. ``uid="uid-linye-01"``.
        property_uid: Stable property slot UID; e.g. ``property_uid="林越"``.
        ``cultivation_property_uid``.
        alias: Alternate key no longer accepted; e.g. ``alias="林越"``.
        ``"修为境界"`` after deciding it ambiguously refers to another field.
        world_id: Local world scope; e.g. ``world_id="W0"``.
        novel_id: Owning novel; e.g. ``novel_id="tcjbf"``.

    Returns:
        Mapping with status ``updated`` or ``skipped``, property outcomes, and
        transaction changes.

    Example:
        ``result = deprecate_property_alias(session, fang_yuan_uid, cultivation_property_uid, "修为境界", world_id="W0", novel_id=TEST_NOVEL_ID)``
        The alias record remains available for audit but is excluded from matching."""
    validate_scope_id(novel_id, field="novel_id")
    _assert_entity_in_novel(session, uid, novel_id)
    op = PropertyWriteOp(
        op_type="alias_deprecate", entity_uid=uid, property_uid=property_uid,
        key=alias, world_id=world_id, novel_id=novel_id,
    )
    plan = WritePlan(batch_id=f"property-alias-deprecate-{uid}", property_ops=[op])
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "updated" if wr.changes else "skipped",
            "data": {"uid": uid, "property_uid": property_uid,
                     "alias": alias, "property_outcomes": wr.property_outcomes},
            "changes": wr.changes}


def rename_property_canonical(session: Session, uid: str, property_uid: str,
                              key: str, world_id: str = "", *, novel_id: str,
                              keep_old_as_alias: bool = True) -> dict:
    """Rename a property's canonical key while keeping its stable slot and values.

    Args:
        session: Open graph context used to resolve the stable slot and rename its canonical key while preserving its identity.
        ``MemoryWriter``.
        uid: Entity owning the property; e.g. ``uid="uid-linye-01"``.
        property_uid: Stable property slot UID; e.g. ``property_uid="林越"``.
        ``cultivation_property_uid``.
        key: New canonical key; e.g. ``key="林越"``.
        the schema name for 方源's cultivation field.
        world_id: Local world scope; e.g. ``world_id="W0"``.
        novel_id: Owning novel; e.g. ``novel_id="tcjbf"``.
        keep_old_as_alias: Whether to keep the previous key as a lookup alias; e.g. ``keep_old_as_alias=True``.

    Returns:
        Mapping with status ``updated`` or ``skipped``, canonical key, property
        outcomes, and changes.

    Example:
        ``result = rename_property_canonical(session, fang_yuan_uid, cultivation_property_uid, "修为", world_id="W0", novel_id=TEST_NOVEL_ID, keep_old_as_alias=True)``
        Existing property versions retain their UID and values."""
    validate_scope_id(novel_id, field="novel_id")
    _assert_entity_in_novel(session, uid, novel_id)
    op = PropertyWriteOp(
        op_type="canonical_rename", entity_uid=uid, property_uid=property_uid,
        key=key, world_id=world_id, novel_id=novel_id,
        keep_old_as_alias=keep_old_as_alias,
    )
    plan = WritePlan(batch_id=f"property-canonical-rename-{uid}", property_ops=[op])
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "updated" if wr.changes else "skipped",
            "data": {"uid": uid, "property_uid": property_uid,
                     "canonical_key": key, "property_outcomes": wr.property_outcomes},
            "changes": wr.changes}


# ── World update ───────────────────────────────────────────


def set_world_label(session: Session, world_id: str, label: str, *, novel_id: str) -> dict:
    """Change the display label of one local story world.

    Args:
        session: Open graph context used to resolve the novel-scoped world and commit its label change.
        ``MemoryWriter``.
        world_id: Local world ID; e.g. ``world_id="W0"``.
        previous-life branch.
        label: New display name; e.g. ``label="林越"``.
        novel_id: Novel owning the world; e.g. ``novel_id="tcjbf"``.

    Returns:
        Mapping with ``status="updated"`` and ``data={"world_id": world_id}``.

    Example:
        ``result = set_world_label(session, "W1", "前世五百年", novel_id=TEST_NOVEL_ID)``
        The ID remains W1; only its human-readable label changes."""
    validate_scope_id(novel_id, field="novel_id")
    op = WorldWriteOp(
        op_type="update",
        world_data={"world_id": world_id, "label": label, "novel_id": novel_id},
    )
    plan = WritePlan(batch_id=f"set-world-label-{world_id}")
    plan.world_ops.append(op)
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "updated", "data": {"world_id": world_id}, "changes": wr.changes}


def set_world_description(
    session: Session, world_id: str, description: str, *, novel_id: str
) -> dict:
    """Replace the static description of one local story world.

    Args:
        session: Open graph context used to resolve the novel-scoped world and commit its description change.
        ``MemoryWriter``.
        world_id: Local world ID; e.g. ``world_id="W0"``.
        description: Stable description of the timeline; e.g. ``description="林越"``.
        ``"方源重生前经历的五百年世界线"``.
        novel_id: Novel owning the world; e.g. ``novel_id="tcjbf"``.

    Returns:
        Mapping with ``status="updated"`` and the local world ID.

    Example:
        ``result = set_world_description(session, "W1", "方源重生前经历的五百年世界线", novel_id=TEST_NOVEL_ID)``
        This updates descriptive metadata, not the world fork rank."""
    validate_scope_id(novel_id, field="novel_id")
    op = WorldWriteOp(
        op_type="update",
        world_data={"world_id": world_id, "description": description, "novel_id": novel_id},
    )
    plan = WritePlan(batch_id=f"set-world-desc-{world_id}")
    plan.world_ops.append(op)
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "updated", "data": {"world_id": world_id}, "changes": wr.changes}


def set_world_progress(
    session: Session, world_id: str, progress: str, *, novel_id: str
) -> dict:
    """Replace the current progress summary for one local story world.

    Args:
        session: Open graph context used to resolve the novel-scoped world and commit its progress update.
        ``MemoryWriter``.
        world_id: Local world ID; e.g. ``world_id="W0"``.
        progress: Current development summary; e.g. ``progress="林越"``.
        ``"方源已在第五十章突破至元婴期"``.
        novel_id: Novel owning the world; e.g. ``novel_id="tcjbf"``.

    Returns:
        Mapping with ``status="updated"`` and the local world ID.

    Example:
        ``result = set_world_progress(session, "W0", "方源已在第五十章突破至元婴期", novel_id=TEST_NOVEL_ID)``
        The progress text summarizes the current mainline state."""
    validate_scope_id(novel_id, field="novel_id")
    op = WorldWriteOp(
        op_type="update",
        world_data={"world_id": world_id, "progress": progress, "novel_id": novel_id},
    )
    plan = WritePlan(batch_id=f"set-world-progress-{world_id}")
    plan.world_ops.append(op)
    wr = session.execute_write_plan(plan)
    return {"ok": True, "status": "updated", "data": {"world_id": world_id}, "changes": wr.changes}


def create_event(
    session: Session,
    name: str,
    summary: str = None,
    properties: list[PropInput] = None,
    valid_from: str = "",
    valid_until: str = "",
    world_id: str = "",
    story_from: int = None,
    *,
    novel_id: str,
    anchor_event_uid: str = "",
    anchor_position: str = "",
    placement: StoryPlacement | None = None,
    reveal_chapter: str = "",
) -> dict:
    """Create a chapter-scoped event node, or return an existing event of the same name.

    The event is an entity with type ``事件``. Its narrative bounds are normalized
    as chapter timestamps; an omitted world defaults to this novel's ``W0``.
    Initial properties are committed with the event in one WritePlan.

    Args:
        session: Open graph context used to resolve event participants and commit the event in ``tcjbf`` / ``W0``.
        ``MemoryWriter``.
        name: Event name; e.g. ``name="林越"``.
        summary: Event description; e.g. ``summary="林越发现旧钥匙后返回旧城。"``.
        ``"方源在第五十章突破至元婴期"``.
        properties: Initial event properties; e.g. ``properties=[]``.
        ``[PropInput(key="地点", values=["青茅山"], valid_from="ch.50")]``.
        valid_from: First narrative chapter; e.g. ``valid_from="林越"``.
        valid_until: Exclusive end chapter; e.g. ``valid_until="林越"``.
        the event's temporal record is open.
        world_id: Local world; e.g. ``world_id="W0"``.
        story_from: Optional inclusive story rank; e.g. ``story_from=12``.
        ``50_000_000`` when the event's story position is known.
        novel_id: Novel owning the event; e.g. ``novel_id="tcjbf"``.

    Returns:
        ``ok/status/data/changes`` mapping.
        ``status="created"`` with generated UID and name; a same-name event
        returns ``status="exists"`` with its current summary and chapter bounds.

    Example:
        ``event = create_event(session, "方源突破元婴期", summary="方源在第五十章突破至元婴期", valid_from="ch.50", world_id="W0", novel_id=TEST_NOVEL_ID)``
        Keep ``event["data"]["uid"]`` to attach participating entities."""
    from graphMemory.config import DEFAULT_WORLD_ID

    temporal_anchor = _explicit_event_anchor(anchor_event_uid, anchor_position)
    placement_temporal = _story_placement_temporal(placement)
    if temporal_anchor and placement_temporal:
        raise ValueError(
            "placement cannot be combined with anchor_event_uid/anchor_position"
        )
    temporal_anchor = placement_temporal or temporal_anchor
    if placement is not None and story_from is not None:
        raise ValueError("story_from cannot be combined with placement")

    properties = properties or []
    if not world_id:
        world_id = DEFAULT_WORLD_ID
    local_world = world_id
    world_id = storage_world_id(novel_id, local_world)

    # Duplicate check by name
    result = session.run(
        "MATCH (n:Entity {novel_id: $novel_id, name: $name, type: '事件'}) RETURN n",
        novel_id=novel_id, name=name,
    )
    record = result.single()
    if record:
        node = record["n"]
        _require_event_world(node, world_id)
        return {
            "ok": True, "status": "exists",
            "data": {
                "uid": node.get("uid", ""),
                "name": node.get("name", ""),
                "type": node.get("type", ""),
                "summary": node.get("summary", ""),
                "valid_from": display_chapter(node.get("valid_from", "")),
                "valid_until": display_chapter(node.get("valid_until", "")),
                "story_from": node.get("story_from"),
            },
            "changes": [],
        }

    from datetime import datetime

    uid = generate_uid()
    now = datetime.now().isoformat()
    norm_valid_from = normalize_chapter(valid_from)
    norm_valid_until = normalize_chapter(valid_until)

    op = EntityWriteOp(
        op_type="create",
        entity_data={
            "uid": uid,
            "name": name,
            "type": "事件",
            "summary": summary or "",
            "profile_chapter": normalize_chapter(reveal_chapter),
            "novel_id": novel_id,
            "valid_from": norm_valid_from,
            "valid_until": norm_valid_until,
            "world_id": world_id,
            "local_world_id": local_world,
            "story_from": story_from,
            "temporal": temporal_anchor,
            "created_at": now,
            "updated_at": now,
        },
        prop_ops=[
            {"key": p.key, "values": p.values,
             "property_uid": p.property_uid,
             "create_new": True,
             "resolution_action": p.resolution_action,
             "keep_old_as_alias": p.keep_old_as_alias,
             "valid_from": p.valid_from, "valid_until": p.valid_until,
             "world_id": storage_world_id(novel_id, p.world_id) if p.world_id else world_id,
             "story_from": p.story_from, "temporal": p.temporal}
            for p in properties
        ],
    )
    plan = WritePlan(batch_id=f"event-{uid}")
    plan.entity_ops.append(op)
    plan.affected_entity_uids.add(uid)

    wr = session.execute_write_plan(plan)
    event_story_from = story_from
    for change in wr.changes:
        if getattr(change, "uid", None) == uid and hasattr(change, "story_from"):
            event_story_from = change.story_from
            break
    return {
        "ok": True, "status": "created",
        "data": {"uid": uid, "name": name, "story_from": event_story_from},
        "changes": wr.changes,
    }


def _require_event_world(node, stored_world: str) -> None:
    """Reject writes that would use an event or its rank in another world."""
    if node.get("type") == "事件" and node.get("world_id") and node["world_id"] != stored_world:
        raise ValueError(f"Event {node.get('uid')!r} belongs to another story world")


def update_event(
    session: Session,
    event_uid: str = None,
    event_name: str = None,
    updates: EventUpdates = None,
    world_id: str = "",
    *,
    novel_id: str,
    reveal_chapter: str = "",
) -> dict:
    """Update one event's name, summary, temporal range, world, or properties.

    The target must resolve to an entity of type ``事件`` in the requested novel.
    All requested event and property changes are submitted as one WritePlan.
    A name change reuses the scoped set-name operation in that same plan,
    retaining the event UID, participants and existing references.

    Args:
        session: Open graph context used to resolve the event and commit its requested changes.
        ``MemoryWriter``.
        event_uid: Existing event UID, preferred when known; e.g. ``event_uid="林越"``.
        e.g., ``breakthrough_event_uid`` from ``create_event``.
        event_name: Name fallback when no UID is supplied; e.g. ``event_name="林越"``.
        e.g., ``"方源突破元婴期"``.
        updates: Event fields and participant/property changes requested for this event; for chapter 12, include the updated summary and participant UIDs for the old-key discovery.
        ``EventUpdates(summary="方源在第五十章突破至元婴期", valid_from="ch.50")``.
        world_id: Local world for the update and default property scope; e.g. ``world_id="W0"``.
        ``str``; e.g., ``"W0"``.
        novel_id: Novel owning the event; e.g. ``novel_id="tcjbf"``.

    Returns:
        Mapping with ``status="updated"`` and data containing the resolved event
        UID/name plus transaction changes.

    Raises:
        ValueError: If the target is not an event or the supplied name is blank.

    Example:
        ``result = update_event(session, event_uid=breakthrough_event_uid, updates=EventUpdates(summary="方源在第五十章突破至元婴期", valid_from="ch.50"), world_id="W0", novel_id=TEST_NOVEL_ID)``
        The event remains the same entity; this does not create another event node."""
    from graphMemory.tools.read_tools import _resolve_entity
    node = _resolve_entity(
        session, uid=event_uid, name=event_name, novel_id=novel_id
    )
    if node.get("type") != "事件":
        raise ValueError(f"Entity '{node.get('name')}' is not an event")

    _require_event_world(node, storage_world_id(novel_id, world_id))
    uid = node["uid"]
    updates = updates or EventUpdates()
    if updates.name is not None and not updates.name.strip():
        raise ValueError("事件名称不能为空；请提供新 name，或省略 name 保留原名")

    prop_ops = []
    for prop in updates.set_properties:
        prop_ops.append({
            "key": prop.key,
            "values": prop.values,
            "property_uid": prop.property_uid,
            "create_new": prop.create_new,
            "resolution_action": prop.resolution_action,
            "keep_old_as_alias": prop.keep_old_as_alias,
            "valid_from": prop.valid_from,
            "valid_until": prop.valid_until,
            "world_id": storage_world_id(novel_id, prop.world_id or world_id),
            "story_from": prop.story_from,
            "temporal": prop.temporal,
        })
    for inv in updates.invalidate_properties:
        prop_ops.append({
            "key": inv["key"],
            "property_uid": inv.get("property_uid", ""),
            "values": [],
            "valid_until": inv.get("valid_until", ""),
            "story_until": inv.get("story_until"),
            "placement": inv.get("placement"),
            "world_id": storage_world_id(novel_id, world_id),
            "action": "invalidate",
        })

    entity_data = {
        "uid": uid,
        "name": node["name"],
        "summary": updates.summary,
        "valid_from": updates.valid_from,
        "valid_until": updates.valid_until,
        "story_from": updates.story_from,
        "story_until": updates.story_until,
        "end_placement": updates.end_placement,
        "end_story": updates.end_story,
        "novel_id": novel_id,
        "local_world_id": world_id,
    }
    if reveal_chapter:
        entity_data["profile_chapter"] = normalize_chapter(reveal_chapter)
    entity_data["world_id"] = storage_world_id(novel_id, world_id)

    op = EntityWriteOp(
        op_type="update",
        entity_data=entity_data,
        prop_ops=prop_ops,
    )

    plan = WritePlan(batch_id=f"update-event-{uid}")
    if updates.name is not None and updates.name != node["name"]:
        plan.entity_ops.append(EntityWriteOp(op_type="set_name", entity_data={
            "uid": uid, "name": updates.name, "novel_id": novel_id}))
    plan.entity_ops.append(op)
    plan.affected_entity_uids.add(uid)

    wr = session.execute_write_plan(plan)
    story = next((item for item in wr.changes if isinstance(item, EntityStoryChanged)), None)
    info = {"uid": uid, "name": node["name"]}
    if story is not None:
        info.update(story_from=story.new_story_from, story_until=story.new_story_until)
    return {
        "ok": True, "status": "updated",
        "data": {**info, "name": updates.name if updates.name is not None else node["name"]},
        "changes": wr.changes,
    }


def add_event_participant(
    session: Session,
    event_uid: str = None,
    event_name: str = None,
    entity_uid: str = None,
    entity_name: str = None,
    role: str = "",
    description: str = "",
    valid_from: str = "",
    world_id: str = "",
    story_from: int = None,
    revealed_at: str = "",
    event_uid_ref: str = "",
    *,
    novel_id: str,
    inherits_event_start: bool = False,
) -> dict:
    """Link a novel-scoped entity to an event with a ``PARTICIPATED_IN`` edge.

    The event endpoint must have type ``事件``. An exact duplicate for the same
    participant, event, world, and role is reported as ``skipped``. The graph
    transaction also applies the event-participant label behavior.

    Args:
        session: Open graph context used to resolve the event/participant endpoints and commit the new participation edge.
        context used by ``MemoryWriter``.
        event_uid: Known event UID; e.g. ``event_uid="林越"``.
        ``breakthrough_event_uid``.
        event_name: Event name fallback; e.g. ``event_name="林越"``.
        ``"方源突破元婴期"``.
        entity_uid: Known participant UID; e.g. ``entity_uid="uid-linye-01"``.
        ``fang_yuan_uid``.
        entity_name: Participant name fallback; e.g. ``entity_name="林越"``.
        ``"方源"``.
        role: Participant's role in the event; e.g. ``role="林越"``.
        description: Evidence summary for participation; e.g. ``description="林越"``.
        ``"方源在第五十章完成突破"``.
        valid_from: Narrative chapter of participation; e.g. ``valid_from="林越"``.
        ``"ch.50"``.
        world_id: Local story world; e.g. ``world_id="W0"``.
        story_from: Optional inclusive story rank; e.g. ``story_from=12``.
        ``50_000_000``.
        revealed_at: Chapter where participation is disclosed; e.g. ``revealed_at="林越"``.
        e.g., ``"ch.50"``.
        event_uid_ref: Related source-event UID recorded on the edge, if distinct; e.g. ``event_uid_ref="林越"``.
        anchored to that event, otherwise ``""``.
        novel_id: Novel owning event, participant, and edge; e.g. ``novel_id="tcjbf"``.
        ``TEST_NOVEL_ID``.

    Returns:
        Mapping with ``status="linked"`` and both resolved endpoint UIDs plus
        role; an exact duplicate returns ``status="skipped"`` and existing edge
        UID.

    Raises:
        ValueError: If the event cannot be resolved as an event entity.

    Example:
        ``link = add_event_participant(session, event_uid=breakthrough_event_uid, entity_uid=fang_yuan_uid, role="突破者", description="方源在第五十章完成突破", valid_from="ch.50", world_id="W0", revealed_at="ch.50", event_uid_ref=breakthrough_event_uid, novel_id=TEST_NOVEL_ID)``
        Store the returned edge identity if later temporal correction is needed."""
    from graphMemory.tools.read_tools import _resolve_entity
    event_node = _resolve_entity(
        session, uid=event_uid, name=event_name, novel_id=novel_id
    )
    if event_node.get("type") != "事件":
        raise ValueError(f"Entity '{event_node.get('name')}' is not an event")

    entity_node = _resolve_entity(
        session, uid=entity_uid, name=entity_name, novel_id=novel_id
    )

    resolved_event_uid = event_node["uid"]
    resolved_entity_uid = entity_node["uid"]

    # Duplicate check
    local_world = world_id
    world_id = storage_world_id(novel_id, local_world)
    _require_event_world(event_node, world_id)
    duplicate = check_duplicate_edge(
        session, resolved_entity_uid, resolved_event_uid,
        "PARTICIPATED_IN", role, world_id=world_id,
        novel_id=novel_id,
    )
    if duplicate:
        return {
            "ok": True, "status": "skipped",
            "data": {"reason": "exact_duplicate", "existing_uid": duplicate.uid},
            "changes": [],
        }

    op = FactWriteOp(
        op_type="create",
        source_uid=resolved_entity_uid,
        target_uid=resolved_event_uid,
        relation="PARTICIPATED_IN",
        role=role,
        description=description,
        valid_from=valid_from,
        valid_until="",
        source_text=description,
        world_id=world_id,
        novel_id=novel_id,
        local_world_id=local_world,
        story_from=story_from,
        revealed_at=revealed_at or valid_from,
        event_uid=event_uid_ref,
        inherits_event_start=inherits_event_start,
    )

    plan = WritePlan(batch_id=f"participant-{generate_uid()}")
    plan.fact_ops.append(op)
    plan.affected_entity_uids.update([resolved_entity_uid, resolved_event_uid])

    plan.all_ops_for_logging.append({
        "operation": "create_edge",
        "target_uid": "",
        "target_type": "edge",
        "detail": {
            "source_uid": resolved_entity_uid,
            "target_uid": resolved_event_uid,
            "relation": "PARTICIPATED_IN",
            "role": role,
        },
    })

    wr = session.execute_write_plan(plan)
    return {
        "ok": True, "status": "linked",
        "data": {
            "event_uid": resolved_event_uid,
            "entity_uid": resolved_entity_uid,
            "role": role,
        },
        "changes": wr.changes,
    }


def _batch_entity_property_ops(
    properties: list[dict],
    *,
    novel_id: str,
    world_id: str,
) -> list[dict]:
    """Translate extraction properties into create operations for a batch entity plan.

    Args:
        properties: Properties extracted for one entity; e.g. ``properties=[]``.
        e.g., ``[{"key": "境界", "values": ["凡人"], "valid_from": "ch.1", "world_id": "W0"}]`` for 方源.
        novel_id: Owning novel; e.g. ``novel_id="tcjbf"``.
        world_id: Default local world for properties without an override; e.g. ``world_id="W0"``.
        ``str``; e.g., ``"W0"``.

    Returns:
        Ordered property operation mappings with normalized chapter and
        novel-qualified world IDs.
        values ``["凡人"]`` and world ``W0``.

    Example:
        Called while converting 方源's extraction record in ``create_entities``;
        chapter bounds and per-property world overrides are normalized here."""

    return [
        {
            "key": prop.get("key", ""),
            "values": prop.get("values", []),
            "valid_from": normalize_chapter(prop.get("valid_from", "")),
            "world_id": storage_world_id(
                novel_id, prop.get("world_id") or world_id
            ),
            "story_from": prop.get("story_from"),
            "temporal": prop.get("temporal"),
        }
        for prop in properties
    ]


def _batch_entity_operation(
    entity: dict,
    *,
    novel_id: str,
    world_id: str,
    stored_world_id: str,
    now: str,
) -> tuple[EntityWriteOp, dict] | None:
    """Build a transaction operation and public projection for one extracted entity.

    Records without a name or registered type are skipped; accepted records get
    a generated UID and property operations under the batch's novel/world scope.

    Args:
        entity: One extraction result; e.g. ``entity="林越"``.
        ``{"name": "方源", "type": "人物", "aliases": ["古月方源"], "summary": "古月一族少年", "properties": [{"key": "境界", "values": ["凡人"], "valid_from": "ch.1"}]}``.
        novel_id: Owning novel; e.g. ``novel_id="tcjbf"``.
        world_id: Local world; e.g. ``world_id="W0"``.
        stored_world_id: Novel-qualified world used by storage; e.g. ``stored_world_id="林越"``.
        e.g., ``storage_world_id(TEST_NOVEL_ID, "W0")``.
        now: Shared creation timestamp for the batch; e.g. ``now="林越"``.
        ``batch_timestamp`` created once by ``create_entities``.

    Returns:
        ``(EntityWriteOp, projection)`` for a valid record, or ``None`` if name or
        type is absent.
        projection for 方源 contains name, type, generated UID, and ``created=True``.

    Example:
        ``built = _batch_entity_operation(extracted_fang_yuan, novel_id=TEST_NOVEL_ID, world_id="W0", stored_world_id=storage_world_id(TEST_NOVEL_ID, "W0"), now=batch_timestamp)``
        Append the operation and its UID to the batch plan's affected entities."""

    name = entity.get("name", "")
    entity_type = entity.get("type", "")
    if not name or not entity_type:
        return None
    uid = generate_uid()
    aliases = [
        _normalize_alias_input(alias)
        for alias in (entity.get("aliases", []) or [])
    ]
    operation = EntityWriteOp(
        op_type="create",
        entity_data={
            "uid": uid,
            "name": name,
            "type": entity_type,
            "aliases": aliases,
            "summary": entity.get("summary", ""),
            "novel_id": novel_id,
            "world_id": stored_world_id,
            "local_world_id": world_id,
            "story_from": entity.get("story_from"),
            "story_until": entity.get("story_until", ""),
            "created_at": now,
            "updated_at": now,
        },
        prop_ops=_batch_entity_property_ops(
            entity.get("properties", []) or [],
            novel_id=novel_id,
            world_id=world_id,
        ),
    )
    projection = {
        "name": name,
        "type": entity_type,
        "uid": uid,
        "created": True,
    }
    return operation, projection


def _build_batch_entity_plan(
    entities: list[dict],
    *,
    batch_id: str,
    novel_id: str,
    world_id: str,
    stored_world_id: str,
    now: str,
) -> tuple[WritePlan, list[dict]]:
    """Build one ordered WritePlan from valid extracted entity records.

    Invalid records are skipped without changing the order of valid projections.

    Args:
        entities: Extraction output batch; e.g. ``entities=({"name": "林弦", "type": "人物", "aliases": ["CC"]},)``.
        ``[{"name": "方源", "type": "人物", "properties": [{"key": "境界", "values": ["凡人"], "valid_from": "ch.1"}]}, {"name": "天庭", "type": "势力"}]``.
        batch_id: ID allocated for the single transaction; e.g. ``batch_id="林越"``.
        ``"batch-7f31a2c0"``.
        novel_id: Novel owning all accepted records; e.g. ``novel_id="tcjbf"``.
        ``TEST_NOVEL_ID``.
        world_id: Default local world; e.g. ``world_id="W0"``.
        stored_world_id: Novel-qualified default world; e.g. ``stored_world_id="林越"``.
        ``storage_world_id(TEST_NOVEL_ID, "W0")``.
        now: Shared timestamp for all created nodes; e.g. ``now="林越"``.
        ``batch_timestamp``.

    Returns:
        Pair of a ``WritePlan`` and ordered created-entity projections.
        ``tuple[WritePlan, list[dict]]``; for the example, projections list 方源
        then 天庭 in the same order as their valid input records.

    Example:
        ``plan, projections = _build_batch_entity_plan(extracted_entities, batch_id="batch-7f31a2c0", novel_id=TEST_NOVEL_ID, world_id="W0", stored_world_id=storage_world_id(TEST_NOVEL_ID, "W0"), now=batch_timestamp)``
        The caller executes the resulting plan once for the whole batch."""

    plan = WritePlan(batch_id=batch_id)
    projections: list[dict] = []
    for entity in entities:
        built = _batch_entity_operation(
            entity,
            novel_id=novel_id,
            world_id=world_id,
            stored_world_id=stored_world_id,
            now=now,
        )
        if built is None:
            continue
        operation, projection = built
        plan.entity_ops.append(operation)
        plan.affected_entity_uids.add(projection["uid"])
        projections.append(projection)
    return plan, projections


def _execute_batch_entity_plan(session: Session, plan: WritePlan) -> list:
    """Commit a prepared batch entity plan when it contains entity operations.

    Args:
        session: Caller-owned graph write context; this helper never commits it.
        plan: Plan produced by ``_build_batch_entity_plan``.
        e.g., a plan containing create operations for 方源 and 天庭.

    Returns:
        Transaction change records as ``list``; an empty plan returns ``[]`` and
        does not open a write transaction. For a non-empty plan the list contains
        the graph's entity-create change records.

    Example:
        ``changes = _execute_batch_entity_plan(session, plan)``
        ``create_entities`` places this result in its public ``changes`` field."""

    if not plan.entity_ops:
        return []
    return session.execute_write_plan(plan).changes


def create_entities(
    session: Session,
    entities: list[dict],
    world_id: str = "",
    *,
    novel_id: str,
) -> dict:
    """Create extracted entities together in one transaction.

    Each accepted mapping contains a name and registered type; optional aliases,
    properties, and summary are translated into create operations. Records without
    required name/type are omitted from the created projection.

    Args:
        session: Open graph session used for identity lookups and the single
            batch commit. Entity creations extracted from one chapter share
            this transaction.
        entities: List of extraction record mappings; for example,
            ``[{"name": "林弦", "type": "人物", "aliases": ["CC"]}]``.
        world_id: Default local world; e.g. ``world_id="W0"``.
            Records without a world use this local world.
        novel_id: Novel owning all entities; e.g. ``novel_id="tcjbf"``.

    Returns:
        ``ok/status/data/changes`` mapping; ``data.entities`` lists each created
        name, type, UID and ``created=True``.
        ``status="noop"`` with ``entities=[]`` and no changes.

    Raises:
        ValueError: If ``novel_id`` is empty or malformed.

    Example:
        ``result = create_entities(session, [{"name": "林弦", "type": "人物", "aliases": ["CC"]}], world_id="W0", novel_id="tcjbf")``
        returns one created entity mapping under ``result["data"]["entities"]``; retain its UID for later edges."""
    from graphMemory.config import DEFAULT_WORLD_ID
    from datetime import datetime

    validate_scope_id(novel_id, field="novel_id")
    if not world_id:
        world_id = DEFAULT_WORLD_ID
    storage_world = storage_world_id(novel_id, world_id)

    if not entities:
        return {"ok": True, "status": "noop", "data": {"entities": []}, "changes": []}

    batch_id = f"batch-{generate_uid()[:8]}"
    now = datetime.now().isoformat()
    plan, results = _build_batch_entity_plan(
        entities,
        batch_id=batch_id,
        novel_id=novel_id,
        world_id=world_id,
        stored_world_id=storage_world,
        now=now,
    )
    return {
        "ok": True,
        "status": "created",
        "data": {"entities": results},
        "changes": _execute_batch_entity_plan(session, plan),
    }


def ensure_default_world(session: Session, *, novel_id: str) -> dict:
    """Ensure that a novel has its default local world ``W0``.

    Args:
        session: Open graph context used to read or create ``W0`` for the requested novel.
        ``Session``; context used by ``MemoryWriter``.
        novel_id: Novel whose default world is required; e.g. ``novel_id="tcjbf"``.
        ``TEST_NOVEL_ID``.

    Returns:
        Unified world-write mapping.
        ``status="exists"``; otherwise it returns the result of creating W0 with
        label ``主线`` and description ``默认主线世界``.

    Example:
        ``world = ensure_default_world(session, novel_id=TEST_NOVEL_ID)``
        Call before writing entities when the novel's mainline world has not yet been initialized."""
    from graphMemory.config import DEFAULT_WORLD_ID
    result = session.run(
        "MATCH (w:World {novel_id: $novel_id, local_world_id: $wid}) RETURN w",
        novel_id=novel_id,
        wid=DEFAULT_WORLD_ID,
    )
    if result.single():
        return {"ok": True, "status": "exists",
                "data": {"world_id": DEFAULT_WORLD_ID}, "changes": []}
    return create_world(
        session,
        DEFAULT_WORLD_ID,
        "主线",
        "默认主线世界",
        "",
        novel_id=novel_id,
    )


def create_world(
    session: Session,
    world_id: str,
    label: str = "",
    description: str = "",
    progress: str = "",
    forked_from: str = "",
    fork_rank: str = "",
    *,
    novel_id: str,
) -> dict:
    """Create a local timeline world under one novel.

    World IDs are local (for example W0/W1) and are storage-qualified with the
    novel ID. A branch may point to a parent world and the parent's fork rank.

    Args:
        session: Open graph context used to create the requested novel-scoped world in one write-plan commit.
        ``MemoryWriter``.
        world_id: Local world identifier; e.g. ``world_id="W0"``.
        label: Human-readable timeline name; e.g. ``label="林越"``.
        description: Stable timeline description; e.g. ``description="林越"``.
        ``"方源重生前经历的五百年世界线"``.
        progress: Current development note; e.g. ``progress="林越"``.
        ``"方源已在主线重生"``.
        forked_from: Parent local world, empty for a root; e.g. ``forked_from="林越"``.
        ``"W0"`` for a branch from the mainline.
        fork_rank: Story rank in the parent at the fork; e.g. ``fork_rank="林越"``.
        ``"500000000"`` for the branch point.
        novel_id: Novel owning the world; e.g. ``novel_id="tcjbf"``.

    Returns:
        Unified mapping with status ``created`` or ``exists`` and world data.

    Example:
        ``branch = create_world(session, "W1", "前世线", "方源重生前经历的五百年世界线", novel_id=TEST_NOVEL_ID, forked_from="W0", fork_rank="500000000")``
        The returned world ID is local ``W1``; storage keeps its novel scope."""
    # Check existence
    local_world = world_id
    world_id = storage_world_id(novel_id, local_world)
    existing = session.run(
        "MATCH (w:World {novel_id: $novel_id, local_world_id: $wid}) RETURN w",
        novel_id=novel_id, wid=local_world,
    ).single()
    if existing:
        w = dict(existing["w"])
        return {
            "ok": True, "status": "exists",
            "data": {
                "world_id": local_world,
                "label": w.get("label", ""),
                "description": w.get("description", ""),
                "progress": w.get("progress", ""),
                "forked_from": w.get("forked_from", ""),
            },
            "changes": [],
        }

    op = WorldWriteOp(op_type="create", world_data={
        "world_id": world_id,
        "local_world_id": local_world,
        "novel_id": novel_id,
        "label": label,
        "description": description,
        "progress": progress,
        "forked_from": storage_world_id(novel_id, forked_from) if forked_from else "",
        "fork_rank": fork_rank,
    })
    plan = WritePlan(batch_id=f"world-{novel_id}-{local_world}")
    plan.world_ops.append(op)
    wr = session.execute_write_plan(plan)
    return {
        "ok": True, "status": "created",
        "data": {"world_id": local_world, "label": label},
        "changes": wr.changes,
    }


def get_world(session: Session, world_id: str, *, novel_id: str) -> dict:
    """Read a local world node from the requested novel.

    Args:
        session: Open graph session used to read the requested novel-scoped world record.
        ``MemoryWriter`` or a graph reader.
        world_id: Local world ID; e.g. ``world_id="W0"``.
        novel_id: Owning novel; e.g. ``novel_id="tcjbf"``.

    Returns:
        World property mapping with ``world_id`` normalized to the local ID, or
        ``None`` if that world does not exist.
        W0 mapping includes its novel, label, and local-world fields.

    Example:
        ``world = get_world(session, "W0", novel_id=TEST_NOVEL_ID)``
        The lookup cannot return another novel's W0 because the query includes ``novel_id``."""
    validate_scope_id(novel_id, field="novel_id")
    result = session.run(
        "MATCH (w:World {novel_id: $novel_id, local_world_id: $wid}) RETURN w",
        novel_id=novel_id,
        wid=world_id,
    )
    record = result.single()
    if not record:
        return None
    world = dict(record["w"])
    world["world_id"] = world.get("local_world_id", world_id)
    return world


if __name__ == "__main__":
    raise SystemExit("Use MemoryWriter through graphMemory.memory_system with an explicit novel_id.")
