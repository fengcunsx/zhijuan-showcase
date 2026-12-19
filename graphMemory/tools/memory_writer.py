"""Memory Writer — high-level write API for LLM agents.

Mirrors MemoryReader: one class that holds a session, one method per semantic action.
LLM decides what to write; the writer handles the graph operations.

All methods return unified format: {ok, status, data, changes}.
"""

import logging
from graphMemory.extraction import InferredReading

from graphMemory.models.dataclasses import (
    EntityMergeWriteOp,
    EntityUpdates,
    EventUpdates,
    PropInput,
    StoryPlacement,
    WritePlan,
)
from graphMemory.scope import storage_world_id, validate_scope_id
from graphMemory.middleware.rank_allocator import lock_world
from graphMemory.tools.write_tools import (
    add_property_alias as _add_property_alias,
    add_entity as _add_entity,
    add_event_participant as _add_event_participant,
    add_fact as _add_fact,
    create_event as _create_event_node,
    create_world as _create_world,
    delete_alias as _delete_alias,
    delete_property as _delete_property,
    deprecate_property_alias as _deprecate_property_alias,
    invalidate_entity as _invalidate_entity,
    invalidate_fact as _invalidate_fact,
    set_alias as _set_alias,
    set_edge_story as _set_edge_story,
    set_edge_time as _set_edge_time,
    set_entity_name as _set_entity_name,
    set_entity_story as _set_entity_story,
    set_entity_summary as _set_entity_summary,
    set_entity_type as _set_entity_type,
    set_property as _set_property,
    set_property_reveal as _set_property_reveal,
    set_property_story as _set_property_story,
    rename_property_canonical as _rename_property_canonical,
    set_world_description as _set_world_description,
    set_world_label as _set_world_label,
    set_world_progress as _set_world_progress,
    update_entity as _update_entity,
    update_event as _update_event,
    update_fact as _update_fact,
)

logger = logging.getLogger(__name__)


def _to_props(raw: list[dict]) -> list[PropInput]:
    """Convert extracted property mappings to PropInput values while preserving temporal and slot-resolution metadata.

    Args:
        raw: Raw property or alias mappings; for properties, entries include a canonical ``key`` and ordered ``values``; for aliases, entries may include ``alias`` and narrative bounds.

    Returns:
        A ``list[PropInput]`` preserving keys, ordered values and optional slot-resolution/temporal metadata.

    Example:
        properties = _to_props([{"key": "mood", "values": ["警觉"], "world_id": "W0", "valid_from": "ch.00012"}])"""
    if not raw:
        return []
    return [
        PropInput(key=p["key"], values=p["values"],
                  property_uid=p.get("property_uid", ""),
                  create_new=p.get("create_new", False),
                  resolution_action=p.get("resolution_action", ""),
                  keep_old_as_alias=p.get("keep_old_as_alias", True),
                  valid_from=p.get("valid_from", ""),
                  valid_until=p.get("valid_until", ""),
                  world_id=p.get("world_id", ""),
                  story_from=p.get("story_from"),
                  temporal=p.get("temporal"),
                  placement=p.get("placement"))
        for p in raw
    ]


def _to_aliases(raw: list) -> list[dict]:
    """Normalize extracted alias strings or mappings into temporal records consumed by entity writes.

    Args:
        raw: Raw property or alias mappings; for properties, entries include a canonical ``key`` and ordered ``values``; for aliases, entries may include ``alias`` and narrative bounds.

    Returns:
        A list of alias mappings with ``name``, ``valid_from``, ``valid_until``, ``story_from`` and ``story_until``.

    Example:
        aliases = _to_aliases([{"alias": "陈掌柜", "valid_from": "ch.00012"}])"""
    if not raw:
        return []
    result = []
    for a in raw:
        if isinstance(a, str):
            result.append({"name": a, "valid_from": "", "valid_until": "",
                           "story_from": 0, "story_until": ""})
        else:
            result.append({
                "name": a.get("name", a.get("alias", "")),
                "valid_from": a.get("valid_from", ""),
                "valid_until": a.get("valid_until", ""),
                "story_from": a.get("story_from", 0),
                "story_until": a.get("story_until", ""),
            })
    return result


def _changes(inner_result: dict) -> list:
    """Return the change records from a unified write result, or an empty list when the operation reported none.

    Args:
        inner_result: Unified result mapping from a MemoryWriter call; the helper reads its ``changes`` list, defaulting to ``[]``.

    Returns:
        The inner result ``changes`` list, or ``[]`` when there are no change records.

    Example:
        changes = _changes(writer.set_entity_summary("uid-linye-01", "林越在青石巷发现旧钥匙。", novel_id="tcjbf"))"""
    return inner_result.get("changes", [])


class MemoryWriter:
    """Provide deterministic, tenant-scoped graph mutation operations.

    Args:
        session: Open Neo4j session or chapter transaction scope that owns these writes; the context, not MemoryWriter, controls commit and rollback.

    Example:
        ``with memory.chapter_unit_of_work() as chapter: writer = chapter.writer; result = writer.add_fact("uid-linye-01", "uid-fangyuan-02", "KNOWS", novel_id="tcjbf", world_id="W0")`` keeps the extracted chapter-12 relation in the caller-owned chapter transaction."""

    def __init__(self, session):
        """Bind the writer facade to the graph context that owns its writes.

        Args:
            session: Graph session or chapter transaction scope supplied by the caller; the facade does not create an independent commit boundary.

        Returns:
            ``None``; the writer retains the supplied context.

        Example:
            writer = MemoryWriter(chapter_transaction_scope)"""
        self._session = session

    def extraction_store(self, novel_id: str):
        """Bind assertion reads/patches to this writer's existing chapter transaction.

        Args:
            novel_id: Required tenant for all snapshots, annotations and inverses.

        Returns:
            An ExtractionStore port; it never creates or commits a transaction.
        """
        from graphMemory.extraction_store import TransactionExtractionStore
        validate_scope_id(novel_id, field="novel_id")
        if not getattr(self._session, "extraction_atomic", False):
            raise ValueError("MemoryAgent extraction requires a chapter-atomic write context; use ChapterOrchestrator")
        return TransactionExtractionStore(self._session, novel_id)

    def update_fact_text(self, uid: str, description: str, *, novel_id: str) -> dict:
        """Replace only descriptive text, preserving edge identity and cognitive state.

        The caller's chapter assertion layer supplies evidence separately in the
        same transaction. Role, endpoints, type, reveal/validity and cognitive
        fields are never passed to the general-purpose update_fact API.

        Raises:
            ValueError: The fact does not exist within the requested tenant.
        """
        from graphMemory.models.dataclasses import AssertionPatch, WritePlan
        from graphMemory.models.change_records import EdgeUpdated
        row = self._session.run(
            "MATCH (s:Entity {novel_id: $novel_id})-[r {uid: $uid, novel_id: $novel_id}]->(t:Entity {novel_id: $novel_id}) "
            "RETURN s.uid AS source, t.uid AS target, type(r) AS relation, r.role AS role",
            novel_id=novel_id, uid=uid).single()
        if row is None:
            raise ValueError("关系不存在；请先 recall/trace 获取本小说的 fact_uid")
        plan = WritePlan(batch_id="extraction-fact-text")
        plan.assertion_ops.append(AssertionPatch("fact", uid, novel_id, {"description": description}))
        self._session.execute_write_plan(plan)
        return {"ok": True, "status": "updated", "data": {"uid": uid}, "changes": [
            EdgeUpdated(novel_id=novel_id, uid=uid, source_uid=row["source"], target_uid=row["target"],
                        relation=row["relation"], new_role=row["role"] or "", new_description=description)]}


    def _require_entity(self, uid: str, novel_id: str) -> None:
        """Require an entity UID to exist in the explicitly supplied novel before mutating it.

        Args:
            uid: Existing entity UID in the supplied novel; this method validates the tenant ownership before the write.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.

        Returns:
            ``None`` when the entity belongs to the novel; otherwise raises ``ValueError``.

        Example:
            writer._require_entity("uid-linye-01", "tcjbf")"""
        validate_scope_id(novel_id, field="novel_id")
        record = self._session.run(
            "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) RETURN n.uid AS uid",
            uid=uid,
            novel_id=novel_id,
        ).single()
        if record is None:
            raise ValueError(f"Entity {uid!r} not found in novel {novel_id!r}")

    def _require_edge(self, uid: str, novel_id: str) -> None:
        """Require an edge UID to exist in the explicitly supplied novel before mutating it.

        Args:
            uid: Existing entity UID in the supplied novel; this method validates the tenant ownership before the write.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.

        Returns:
            ``None`` when the edge belongs to the novel; otherwise raises ``ValueError``.

        Example:
            writer._require_edge("edge-linye-fangyuan-knows", "tcjbf")"""
        validate_scope_id(novel_id, field="novel_id")
        record = self._session.run(
            "MATCH ()-[r {uid: $uid, novel_id: $novel_id}]->() RETURN r.uid AS uid",
            uid=uid,
            novel_id=novel_id,
        ).single()
        if record is None:
            raise ValueError(f"Edge {uid!r} not found in novel {novel_id!r}")

    def assert_target_world(
        self, uid: str, *, kind: str, novel_id: str, world_id: str,
    ) -> None:
        """Reject an existing repair target in a different story world.

        Args:
            uid: Existing graph identity selected by the repair.
            kind: Target family, one of entity, edge, or property.
            novel_id: Novel that owns the target.
            world_id: Local world authorized for the mutation.

        Raises:
            ValueError: The target exists in this novel but in another world.
                Missing targets are handled by the selected write operation.
        """
        match = {
            "entity": "MATCH (target:Entity {uid: $uid, novel_id: $novel_id}) ",
            "edge": "MATCH ()-[target {uid: $uid, novel_id: $novel_id}]->() ",
            "property": "MATCH (target:PropHistory {property_uid: $uid, novel_id: $novel_id}) ",
        }[kind]
        expected = storage_world_id(novel_id, world_id)
        rows = self._session.run(
            match + "RETURN target.world_id AS world_id",
            uid=uid, novel_id=novel_id,
        )
        worlds = {row["world_id"] for row in rows if row["world_id"]}
        if worlds and not worlds.intersection({expected, world_id}):
            raise ValueError(
                f"{kind} {uid!r} belongs to world(s) {sorted(worlds)}, "
                f"outside requested world {world_id!r}"
            )

    # ── World ──────────────────────────────────────────────

    def create_world(
        self,
        world_id: str,
        label: str = "",
        description: str = "",
        progress: str = "",
        forked_from: str = "",
        fork_rank: str = "",
        *,
        novel_id: str,
    ) -> dict:
        """Create or update a local world line belonging to one novel.

        Args:
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.
            label: Short display label for the world line.
            description: Prose-backed description for the relationship, participant or world line.
            progress: Chapter progress marker for the world line.
            forked_from: Source local world ID for a branch; empty for an independent world.
            fork_rank: Story-order rank at which the branch diverged, represented by this API as text.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.create_world("W1", label="分支线", description="林越先在青石巷找到旧钥匙。", progress="ch.00012", forked_from="W0", fork_rank="12000000", novel_id="tcjbf")"""
        r = _create_world(
            self._session, world_id, label=label, description=description,
            progress=progress, forked_from=forked_from, fork_rank=fork_rank,
            novel_id=novel_id,
        )
        return r

    # ── Entity ─────────────────────────────────────────────

    def add_entity(
        self,
        name: str,
        type: str,
        aliases: list = None,
        properties: list[dict] = None,
        summary: str = "",
        *,
        novel_id: str,
        world_id: str,
        story_from: int = None,
        story_until: str = "",
        reveal_chapter: str = "",
    ) -> dict:
        """Create a novel-scoped entity and attach its aliases, properties and summary.

        Args:
            name: Canonical entity or event display name, depending on the operation.
            type: Entity type label, such as ``"人物"`` or ``"物品"``.
            aliases: Alias strings or temporal alias mappings; a mapping may include ``alias`` and ``valid_from``.
            properties: Extracted property mappings for the new entity, each with ``key`` and ordered ``values``.
            summary: Prose-grounded entity or event summary to store.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.
            story_from: Optional integer story-order start rank; this is independent of narrative chapter time.
            story_until: Optional exclusive story-order end rank; prior graph history is retained.
            reveal_chapter: Chapter establishing the initial entity profile and undated aliases.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.add_entity("旧钥匙", "物品", aliases=["铜钥匙"], properties=[{"key": "owner", "values": ["林越"], "world_id": "W0", "valid_from": "ch.00012"}], summary="林越在青石巷发现的旧钥匙。", novel_id="tcjbf", world_id="W0", story_from=12000000)"""
        return _add_entity(
            self._session,
            name=name,
            type=type,
            aliases=_to_aliases(aliases),
            properties=_to_props(properties),
            summary=summary,
            novel_id=novel_id,
            world_id=world_id,
            story_from=story_from,
            story_until=story_until,
            reveal_chapter=reveal_chapter,
        )

    def update_entity(
        self,
        uid: str,
        set_properties: list[dict] = None,
        invalidate_properties: list[str] = None,
        add_aliases: list = None,
        summary: str = None,
        *,
        novel_id: str,
        world_id: str,
        story_from: int = None,
        story_until: str = None,
        reveal_chapter: str = "",
    ) -> dict:
        """Apply entity property, alias, summary and story-bound changes in one write operation.

        Args:
            uid: Existing entity UID in the supplied novel; this method validates the tenant ownership before the write.
            set_properties: Property write mappings with canonical keys and ordered value lists.
            invalidate_properties: Property entries selected for invalidation by the chapter correction.
            add_aliases: Alias strings or mappings to add, optionally with a narrative reveal boundary.
            summary: Replacement entity summary grounded in committed chapter text.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.
            story_from: Optional integer story-order start rank; this is independent of narrative chapter time.
            reveal_chapter: Chapter supporting new aliases and summary evidence.
            story_until: Optional exclusive story-order end rank; prior graph history is retained.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.update_entity("uid-linye-01", set_properties=[{"key": "mood", "values": ["警觉"], "world_id": "W0"}], add_aliases=[{"alias": "陈掌柜", "valid_from": "ch.00012"}], novel_id="tcjbf", world_id="W0", story_from=12000000)"""
        updates = EntityUpdates()
        if set_properties:
            updates.set_properties = _to_props(set_properties)
        if invalidate_properties:
            updates.invalidate_properties = invalidate_properties
        if add_aliases:
            updates.add_aliases = _to_aliases(add_aliases)
        if summary is not None:
            updates.summary = summary

        return _update_entity(
            self._session, entity_uid=uid, updates=updates,
            novel_id=novel_id, world_id=world_id,
            story_from=story_from, story_until=story_until,
            reveal_chapter=reveal_chapter,
        )

    # ── Fact ───────────────────────────────────────────────

    def add_fact(
        self,
        source_uid: str,
        target_uid: str,
        relation: str,
        role: str = "",
        description: str = "",
        valid_from: str = "",
        valid_until: str = "",
        story_from: int = None,
        revealed_at: str = "",
        event_uid: str = "",
        *,
        novel_id: str,
        world_id: str,
        anchor_event_uid: str = "",
        anchor_position: str = "",
        placement: StoryPlacement | None = None,
        reading: InferredReading | None = None,
        atypical_reason: str | None = None,
    ) -> dict:
        """Create a relationship between two novel-scoped entities in one world line.

        Args:
            source_uid: UID of the relationship source entity.
            target_uid: UID of the relationship target entity.
            relation: Relationship type declared by ``RELATION_REGISTRY``, such as ``"KNOWS"``.
            role: Optional relationship role; use ``""`` when no role applies.
            description: Prose-backed description for the relationship, participant or world line.
            valid_from: Inclusive narrative validity chapter, normalized as ``"ch.00012"``.
            valid_until: Exclusive narrative end chapter; blank means no end bound.
            story_from: Optional integer story-order start rank; this is independent of narrative chapter time.
            revealed_at: Chapter where the reader learns the fact; e.g. ``"ch.00012"``.
            event_uid: UID of the event receiving this participant.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.
            reading: Inferred interpretation identity; different descriptions may coexist.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.add_fact("uid-linye-01", "uid-fangyuan-02", "KNOWS", description="林越在青石巷认出方源。", valid_from="ch.00012", story_from=12000000, revealed_at="ch.00012", novel_id="tcjbf", world_id="W0")"""
        return _add_fact(
            self._session, atypical_reason=atypical_reason,
            source_uid=source_uid,
            target_uid=target_uid,
            relation=relation,
            role=role,
            description=description,
            valid_from=valid_from,
            valid_until=valid_until,
            world_id=world_id,
            story_from=story_from,
            revealed_at=revealed_at,
            event_uid=event_uid,
            reading=reading,
            novel_id=novel_id,
            anchor_event_uid=anchor_event_uid,
            anchor_position=anchor_position,
            placement=placement,
        )

    def invalidate_fact(self, fact_uid: str, reason: str = "",
                        valid_until: str = "", story_until: str = "",
                        world_id: str = "", *, novel_id: str,
                        placement: StoryPlacement | None = None) -> dict:
        """End the validity of an existing relationship without deleting its historical record.

        Args:
            fact_uid: UID of the relationship whose validity is being ended.
            reason: Audit explanation for why the relationship is no longer valid.
            valid_until: Exclusive narrative boundary ending the edge validity.
            story_until: Optional exclusive story-order end rank; prior graph history is retained.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.invalidate_fact("edge-linye-fangyuan-knows", reason="章节修订后确认二人当时尚未相识", valid_until="ch.00012", story_until="12000000", novel_id="tcjbf")"""
        self._require_edge(fact_uid, novel_id)
        return _invalidate_fact(
            self._session,
            fact_uid=fact_uid,
            valid_until=valid_until,
            reason=reason,
            story_until=story_until,
            world_id=world_id,
            novel_id=novel_id,
            placement=placement,
        )

    def update_fact(
        self,
        uid: str,
        role: str | None = None,
        description: str | None = None,
        revealed_at: str = "",
        *,
        novel_id: str,
        world_id: str = "W0",
    ) -> dict:
        """Update descriptive metadata for one existing relationship while preserving its identity.

        Args:
            uid: Existing fact UID in the selected novel and world.
            role: Replacement role. None retains it and an empty string clears it.
            description: Replacement description with the same omission semantics.
            revealed_at: Chapter where the reader learns the fact; e.g. ``"ch.00012"``.
            novel_id: Owning novel tenant.
            world_id: Local world that owns the fact.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.update_fact("edge-linye-fangyuan-knows", role="旧识", description="林越在青石巷确认方源身份。", revealed_at="ch.00012", novel_id="tcjbf")"""
        return _update_fact(
            self._session,
            uid,
            role=role,
            description=description,
            revealed_at=revealed_at,
            novel_id=novel_id,
            world_id=world_id,
        )

    def lock_repair_world(self, *, novel_id: str, world_id: str) -> None:
        """Serialize an inventory read with a repair's writes in its open unit of work.

        Raises:
            ValueError: The requested novel/world is invalid or the world is absent.
        """
        lock_world(self._session, storage_world_id(novel_id, world_id))

    def merge_entities(
        self,
        survivor_uid: str,
        absorbed_uid: str,
        *,
        novel_id: str,
        world_id: str,
        chapter: str,
        property_merges: list[dict] | tuple[dict, ...] = (),
        edge_merges: list[dict] | tuple[dict, ...] = (),
        reason: str = "",
        authorized_world_ids: tuple[str, ...] | None = None,
    ) -> dict:
        """Merge two entity identities across the novel and retire the duplicate.

        Args:
            survivor_uid: UID whose identity remains visible in this world.
            absorbed_uid: UID whose target-world properties/facts are moved.
            novel_id: Novel tenant owning both entities.
            world_id: Focal world used to attribute the operation.
            chapter: Chapter that reveals the identity decision.
            property_merges: Explicit property groups. Each mapping has
                property_uids, keep_property_uid and a supported mode.
            edge_merges: Explicit fact groups. Each mapping has edge_uids,
                keep_edge_uid and time_mode.
            reason: Human/audit explanation for the merge.
            authorized_world_ids: Host-authorized world IDs. Omission authorizes
                only the focal world. All affected worlds must be included.

        Returns:
            Unified ok/status/data/changes mapping. The data section contains
            UID remaps and authoritative new-edge projections. The supplied
            session or ChapterTransactionScope owns commit and rollback.

        Raises:
            ValueError: If either entity is absent, the world does not exist,
                or a model-selected UID group is stale or inconsistent.
        """
        validate_scope_id(novel_id, field="novel_id")
        validate_scope_id(world_id, field="world_id")
        if not chapter:
            raise ValueError("chapter is required for entity merge")
        self._require_entity(survivor_uid, novel_id)
        self._require_entity(absorbed_uid, novel_id)
        op = EntityMergeWriteOp(
            survivor_uid=survivor_uid,
            absorbed_uid=absorbed_uid,
            novel_id=novel_id,
            world_id=storage_world_id(novel_id, world_id),
            local_world_id=world_id,
            chapter=chapter,
            property_merges=[dict(group) for group in property_merges],
            edge_merges=[dict(group) for group in edge_merges],
            reason=reason,
            authorized_world_ids=(world_id,) if authorized_world_ids is None else tuple(authorized_world_ids),
        )
        plan = WritePlan(
            batch_id=f"entity-merge-{survivor_uid}-{absorbed_uid}-{chapter}"
        )
        plan.entity_merge_ops.append(op)
        plan.affected_entity_uids.update({survivor_uid, absorbed_uid})
        plan.all_ops_for_logging.append(
            {
                "operation": "merge_entities",
                "target_uid": survivor_uid,
                "target_type": "entity",
                "detail": {
                    "absorbed_uid": absorbed_uid,
                    "novel_id": novel_id,
                    "world_id": world_id,
                    "chapter": chapter,
                    "reason": reason,
                },
            }
        )
        write_result = self._session.execute_write_plan(plan)
        data = (
            write_result.merge_results[-1]
            if write_result.merge_results
            else {
                "survivor_uid": survivor_uid,
                "absorbed_uid": absorbed_uid,
                "world_id": world_id,
            }
        )
        return {
            "ok": True,
            "status": "merged",
            "data": data,
            "changes": write_result.changes,
        }

    # ── Entity direct-set ──────────────────────────────────

    def set_entity_name(self, uid: str, name: str, *, novel_id: str,
                        reveal_chapter: str = "") -> dict:
        """Set the canonical display name of an existing entity.

        Args:
            uid: Existing entity UID in the supplied novel; this method validates the tenant ownership before the write.
            name: Canonical entity or event display name, depending on the operation.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            reveal_chapter: Chapter that reveals this name, when known.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.set_entity_name("uid-linye-01", "林掌柜", novel_id="tcjbf")"""
        self._require_entity(uid, novel_id)
        return _set_entity_name(
            self._session, uid, name, novel_id=novel_id, reveal_chapter=reveal_chapter,
        )

    def set_entity_type(self, uid: str, type: str, *, novel_id: str) -> dict:
        """Change the type label of an existing entity.

        Args:
            uid: Existing entity UID in the supplied novel; this method validates the tenant ownership before the write.
            type: Entity type label, such as ``"人物"`` or ``"物品"``.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.set_entity_type("uid-old-key", "物品", novel_id="tcjbf")"""
        self._require_entity(uid, novel_id)
        return _set_entity_type(self._session, uid, type, novel_id=novel_id)

    def set_entity_summary(self, uid: str, summary: str, *, novel_id: str,
                           reveal_chapter: str = "") -> dict:
        """Replace the summary stored on an existing entity.

        Args:
            uid: Existing entity UID in the supplied novel; this method validates the tenant ownership before the write.
            summary: Replacement entity summary grounded in committed chapter text.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            reveal_chapter: Chapter that supports this summary, when known.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.set_entity_summary("uid-linye-01", "林越在青石巷发现旧钥匙。", novel_id="tcjbf")"""
        self._require_entity(uid, novel_id)
        return _set_entity_summary(
            self._session, uid, summary, novel_id=novel_id, reveal_chapter=reveal_chapter,
        )

    def set_entity_story(self, uid: str, story_from: int = None,
                         story_until: str = None, *, novel_id: str) -> dict:
        """Set the entity story-order bounds without changing its narrative reveal time.

        Args:
            uid: Existing entity UID in the supplied novel; this method validates the tenant ownership before the write.
            story_from: Optional integer story-order start rank; this is independent of narrative chapter time.
            story_until: Optional exclusive story-order end rank; prior graph history is retained.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.set_entity_story("uid-linye-01", story_from=12000000, novel_id="tcjbf")"""
        self._require_entity(uid, novel_id)
        return _set_entity_story(
            self._session,
            uid,
            story_from=story_from,
            story_until=story_until,
            novel_id=novel_id,
        )

    def invalidate_entity(self, uid: str, story_until: str = "", *, novel_id: str) -> dict:
        """End an entity story-time interval while retaining its graph record.

        Args:
            uid: Existing entity UID in the supplied novel; this method validates the tenant ownership before the write.
            story_until: Optional exclusive story-order end rank; prior graph history is retained.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.invalidate_entity("uid-decoy-key", story_until="12000000", novel_id="tcjbf")"""
        self._require_entity(uid, novel_id)
        return _invalidate_entity(
            self._session, uid, story_until=story_until, novel_id=novel_id
        )

    # ── Edge direct-set ────────────────────────────────────

    def set_edge_story(self, uid: str, story_from: int = None,
                       story_until: str = None, *, novel_id: str,
                       world_id: str = "") -> dict:
        """Set story-order bounds on an existing relationship.

        Args:
            uid: Existing relationship UID whose time bounds are being changed.
            story_from: Optional integer story-order start rank; this is independent of narrative chapter time.
            story_until: Optional exclusive story-order end rank; prior graph history is retained.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            world_id: Local world line used to disambiguate a repeated edge UID.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.set_edge_story("edge-linye-fangyuan-knows", story_from=12000000, novel_id="tcjbf")"""
        self._require_edge(uid, novel_id)
        return _set_edge_story(
            self._session, uid, story_from=story_from,
            story_until=story_until, novel_id=novel_id,
            world_id=storage_world_id(novel_id, world_id) if world_id else "",
        )

    def set_edge_time(self, uid: str, valid_from: str = "",
                      story_from: int = None, revealed_at: str = "", *,
                      novel_id: str, world_id: str = "") -> dict:
        """Set narrative validity and reveal metadata on an existing relationship.

        Args:
            uid: Existing relationship UID whose time bounds are being changed.
            valid_from: Inclusive narrative validity chapter, normalized as ``"ch.00012"``.
            story_from: Optional integer story-order start rank; this is independent of narrative chapter time.
            revealed_at: Chapter where the reader learns the fact; e.g. ``"ch.00012"``.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            world_id: Local world line used to disambiguate a repeated edge UID.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.set_edge_time("edge-linye-fangyuan-knows", valid_from="ch.00012", story_from=12000000, revealed_at="ch.00012", novel_id="tcjbf")"""
        self._require_edge(uid, novel_id)
        return _set_edge_time(
            self._session, uid, valid_from=valid_from,
            story_from=story_from, revealed_at=revealed_at,
            novel_id=novel_id,
            world_id=storage_world_id(novel_id, world_id) if world_id else "",
        )

    # ── Alias ──────────────────────────────────────────────

    def set_alias(self, entity_uid: str, old_name: str, new_name: str, *, novel_id: str) -> dict:
        """Replace one alias name with another for an entity.

        Args:
            entity_uid: UID of the entity being edited or linked.
            old_name: Value consumed by ``set_alias`` under the graph write contract.
            new_name: Value consumed by ``set_alias`` under the graph write contract.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.set_alias("uid-linye-01", "林越", "林掌柜", novel_id="tcjbf")

        The entity UID remains stable while the alias history is updated in the same novel scope."""
        self._require_entity(entity_uid, novel_id)
        return _set_alias(
            self._session, entity_uid, old_name, new_name, novel_id=novel_id
        )

    def delete_alias(self, entity_uid: str, name: str, *, novel_id: str) -> dict:
        """Remove an incorrect alias from an entity while preserving the entity.

        Args:
            entity_uid: UID of the entity being edited or linked.
            name: Canonical entity or event display name, depending on the operation.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.delete_alias("uid-linye-01", "陈掌柜", novel_id="tcjbf")"""
        self._require_entity(entity_uid, novel_id)
        return _delete_alias(self._session, entity_uid, name, novel_id=novel_id)

    # ── Property direct ────────────────────────────────────

    def set_property(self, uid: str, key: str, values: list, *,
                     novel_id: str, world_id: str, story_from: int = 0,
                     property_uid: str = "", version_uid: str = "") -> dict:
        """Write the ordered values for one stable property slot in a world line.

        Args:
            uid: Entity UID that owns the property slot.
            key: Canonical property key used to resolve the stable property slot.
            values: Ordered values to persist for the property version.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.
            story_from: Optional integer story-order start rank; this is independent of narrative chapter time.
            property_uid: Stable property-slot UID when the operation must target a specific slot rather than resolve by key.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.set_property("uid-linye-01", "mood", ["警觉"], novel_id="tcjbf", world_id="W0", story_from=12000000)

        Property operations preserve the stable slot identity and temporal history instead of erasing prior knowledge."""
        self._require_entity(uid, novel_id)
        return _set_property(self._session, uid, key, values,
                            world_id=storage_world_id(novel_id, world_id),
                            story_from=story_from, novel_id=novel_id,
                            property_uid=property_uid, version_uid=version_uid)

    def delete_property(self, uid: str, key: str, *,
                        novel_id: str, world_id: str, story_from: int = 0,
                        property_uid: str = "", version_uid: str = "") -> dict:
        """Invalidate one property slot at the supplied story rank; the prior version remains in history.

        Args:
            uid: Entity UID that owns the property slot.
            key: Canonical property key used to resolve the stable property slot.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.
            story_from: Optional integer story-order start rank; this is independent of narrative chapter time.
            property_uid: Stable property-slot UID when the operation must target a specific slot rather than resolve by key.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.delete_property("uid-linye-01", "mood", novel_id="tcjbf", world_id="W0", story_from=12000000)

        Property operations preserve the stable slot identity and temporal history instead of erasing prior knowledge."""
        self._require_entity(uid, novel_id)
        return _delete_property(self._session, uid, key,
                               world_id=storage_world_id(novel_id, world_id),
                               story_from=story_from, novel_id=novel_id,
                               property_uid=property_uid, version_uid=version_uid)

    def set_property_reveal(self, uid: str, key: str, reveal_at: str, *,
                            novel_id: str, world_id: str, story_from: int = 0,
                            property_uid: str = "", version_uid: str = "") -> dict:
        """Set the narrative chapter at which a property version becomes visible.

        Args:
            uid: Entity UID that owns the property slot.
            key: Canonical property key used to resolve the stable property slot.
            reveal_at: Narrative chapter when the property value becomes visible; e.g. ``"ch.00012"``.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.
            story_from: Optional integer story-order start rank; this is independent of narrative chapter time.
            property_uid: Stable property-slot UID when the operation must target a specific slot rather than resolve by key.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.set_property_reveal("uid-linye-01", "mood", "ch.00012", novel_id="tcjbf", world_id="W0", story_from=12000000)

        Property operations preserve the stable slot identity and temporal history instead of erasing prior knowledge."""
        self._require_entity(uid, novel_id)
        return _set_property_reveal(
            self._session, uid, key, reveal_at,
            world_id=storage_world_id(novel_id, world_id),
            story_from=story_from, novel_id=novel_id,
            property_uid=property_uid, version_uid=version_uid,
        )

    def set_property_story(
        self,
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
        """Correct one exact property version's story interval atomically.

        Args:
            uid: Entity UID owning the property slot.
            property_uid: Stable property-slot UID from ``list_properties``.
            version: One-based history version selector, when known.
            expected_story_from: Optional compare-and-set old start rank.
            story_from: Replacement inclusive story start; omitted to preserve it.
            story_until: Replacement exclusive story end; omitted to preserve it.
            previous_version: Optional explicitly matching adjacent version whose
                end moves with the selected version.
            novel_id: Owning novel tenant.
            world_id: Local world line for the correction.

        Returns:
            Unified write-result mapping.  Successful corrections contain a
            ``PropertyStoryChanged`` record in ``changes``; stale selectors do
            not mutate the graph.

        Example:
            ``writer.set_property_story("e-1", "p-realm", version=2,
            expected_story_from=3000000, story_from=4000000,
            previous_version=1, novel_id="novel-a", world_id="W0")``"""
        self._require_entity(uid, novel_id)
        return _set_property_story(
            self._session,
            uid,
            property_uid,
            version=version,
            expected_story_from=expected_story_from,
            story_from=story_from,
            story_until=story_until,
            previous_version=previous_version,
            version_uid=version_uid,
            previous_version_uid=previous_version_uid,
            novel_id=novel_id,
            world_id=storage_world_id(novel_id, world_id),
        )

    def add_property_alias(self, uid: str, property_uid: str, alias: str, *,
                           novel_id: str, world_id: str) -> dict:
        """Add a searchable alias for an existing stable property slot.

        Args:
            uid: Entity UID that owns the property slot.
            property_uid: Stable property-slot UID when the operation must target a specific slot rather than resolve by key.
            alias: Alternate searchable name for the stable property slot.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.add_property_alias("uid-linye-01", "prop-uid-linye-mood", "情绪", novel_id="tcjbf", world_id="W0")

        Property operations preserve the stable slot identity and temporal history instead of erasing prior knowledge."""
        self._require_entity(uid, novel_id)
        return _add_property_alias(
            self._session, uid, property_uid, alias,
            world_id=storage_world_id(novel_id, world_id), novel_id=novel_id,
        )

    def deprecate_property_alias(self, uid: str, property_uid: str, alias: str, *,
                                 novel_id: str, world_id: str) -> dict:
        """Stop resolving an alias to a property slot while retaining its temporal history.

        Args:
            uid: Entity UID that owns the property slot.
            property_uid: Stable property-slot UID when the operation must target a specific slot rather than resolve by key.
            alias: Alternate searchable name for the stable property slot.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.deprecate_property_alias("uid-linye-01", "prop-uid-linye-mood", "情绪", novel_id="tcjbf", world_id="W0")

        Property operations preserve the stable slot identity and temporal history instead of erasing prior knowledge."""
        self._require_entity(uid, novel_id)
        return _deprecate_property_alias(
            self._session, uid, property_uid, alias,
            world_id=storage_world_id(novel_id, world_id), novel_id=novel_id,
        )

    def rename_property_canonical(self, uid: str, property_uid: str, key: str, *,
                                  novel_id: str, world_id: str,
                                  keep_old_as_alias: bool = True) -> dict:
        """Rename a property slot and optionally preserve its previous canonical key as an alias.

        Args:
            uid: Entity UID that owns the property slot.
            property_uid: Stable property-slot UID when the operation must target a specific slot rather than resolve by key.
            key: Canonical property key used to resolve the stable property slot.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.
            keep_old_as_alias: Whether the previous canonical key stays searchable as an alias.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.rename_property_canonical("uid-linye-01", "prop-uid-linye-mood", "temperament", novel_id="tcjbf", world_id="W0", keep_old_as_alias=True)

        Property operations preserve the stable slot identity and temporal history instead of erasing prior knowledge."""
        self._require_entity(uid, novel_id)
        return _rename_property_canonical(
            self._session, uid, property_uid, key,
            world_id=storage_world_id(novel_id, world_id), novel_id=novel_id,
            keep_old_as_alias=keep_old_as_alias,
        )

    # ── World update ───────────────────────────────────────

    def set_world_label(self, world_id: str, label: str, *, novel_id: str) -> dict:
        """Set the display label for an existing local world line.

        Args:
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.
            label: Short display label for the world line.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.set_world_label("W1", "林越先找到旧钥匙", novel_id="tcjbf")"""
        return _set_world_label(
            self._session, storage_world_id(novel_id, world_id), label,
            novel_id=novel_id,
        )

    def set_world_description(self, world_id: str, description: str, *, novel_id: str) -> dict:
        """Set descriptive text for an existing local world line.

        Args:
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.
            description: Descriptive text for this local world line.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.set_world_description("W1", "本线中林越在青石巷先找到旧钥匙。", novel_id="tcjbf")"""
        return _set_world_description(
            self._session, storage_world_id(novel_id, world_id), description,
            novel_id=novel_id,
        )

    def set_world_progress(self, world_id: str, progress: str, *, novel_id: str) -> dict:
        """Set the progress marker for an existing local world line.

        Args:
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.
            progress: Chapter progress marker for the world line.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.set_world_progress("W1", "ch.00012", novel_id="tcjbf")"""
        return _set_world_progress(
            self._session, storage_world_id(novel_id, world_id), progress,
            novel_id=novel_id,
        )

    # ── Event ──────────────────────────────────────────────

    def create_event(
        self,
        name: str,
        summary: str = "",
        participants: list[dict] = None,
        valid_from: str = "",
        valid_until: str = "",
        properties: list[dict] = None,
        story_from: int = None,
        *,
        novel_id: str,
        world_id: str,
        anchor_event_uid: str = "",
        anchor_position: str = "",
        placement: StoryPlacement | None = None,
        reveal_chapter: str = "",
    ) -> dict:
        """Create a novel-scoped event entity with its initial properties and temporal bounds.

        Args:
            name: Canonical entity or event display name, depending on the operation.
            summary: Prose-grounded entity or event summary to store.
            reveal_chapter: Chapter that reveals the event's name and initial summary.
            participants: Initial event participant mappings; ``[]`` is valid when participants will be linked afterward.
            valid_from: Inclusive narrative validity chapter, normalized as ``"ch.00012"``.
            valid_until: Exclusive narrative end chapter; blank means no end bound.
            properties: Initial event properties; ``[]`` is valid when no properties are extracted yet.
            story_from: Optional integer story-order start rank; this is independent of narrative chapter time.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.create_event("青石巷交锋", summary="林越与方源在青石巷相遇。", participants=[], valid_from="ch.00012", properties=[], story_from=12000000, novel_id="tcjbf", world_id="W0")"""
        participants = participants or []
        properties = properties or []

        r = _create_event_node(
            self._session,
            name=name,
            summary=summary,
            properties=_to_props(properties),
            valid_from=valid_from,
            valid_until=valid_until,
            world_id=world_id,
            story_from=story_from,
            novel_id=novel_id,
            anchor_event_uid=anchor_event_uid,
            anchor_position=anchor_position,
            placement=placement,
            reveal_chapter=reveal_chapter,
        )

        all_changes = list(r.get("changes", []))
        event_uid = r["data"]["uid"]
        event_story_from = r["data"].get("story_from", story_from)
        event_created = r["status"] == "created"

        linked = 0
        skipped = 0
        for p in participants:
            uid = p.get("uid", "")
            if not uid:
                continue
            result = _add_event_participant(
                self._session,
                event_uid=event_uid,
                entity_uid=uid,
                role=p.get("role", ""),
                description=p.get("description", ""),
                valid_from=p.get("valid_from", valid_from),
                world_id=world_id,
                story_from=event_story_from,
                revealed_at=p.get("valid_from", valid_from),
                novel_id=novel_id,
                inherits_event_start=event_story_from is not None,
            )
            all_changes.extend(result.get("changes", []))
            if result["status"] == "linked":
                linked += 1
            else:
                skipped += 1

        return {
            "ok": True,
            "status": "created" if event_created else "exists",
            "data": {
                "uid": event_uid,
                "name": name,
                "story_from": event_story_from,
                "participants_linked": linked,
                "duplicates_skipped": skipped,
            },
            "changes": all_changes,
        }

    def update_event(
        self,
        uid: str,
        set_properties: list[dict] = None,
        invalidate_properties: list[dict] = None,
        summary: str = None,
        valid_from: str = None,
        valid_until: str = None,
        *,
        novel_id: str,
        world_id: str,
        story_from: int = None,
        reveal_chapter: str = "",
        story_until: int | str | None = None,
        placement: StoryPlacement | None = None,
        end_story: bool = False,
        name: str | None = None,
    ) -> dict:
        """Update an event in the supplied transaction, retaining its UID and edges.

        Args:
            uid: UID of the existing event entity.
            reveal_chapter: Chapter that supports a changed event summary.
            set_properties: Event property mappings with canonical keys and ordered ``values``.
            invalidate_properties: Property entries selected for invalidation by the chapter correction.
            summary: Prose-grounded entity or event summary to store.
            valid_from: Inclusive narrative validity chapter, normalized as ``"ch.00012"``.
            valid_until: Exclusive narrative end chapter; blank means no end bound.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.
            story_from: Optional integer story-order start rank; this is independent of narrative chapter time.
            story_until: Exact exclusive story end, or an empty string to clear it in a repair.
            placement: Relative anchors for allocating the story end.
            end_story: Record the first story ending. Omit both coordinates here to allocate the next forward story rank.
            name: New canonical event name; None leaves it unchanged. Blank is rejected.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.update_event("uid-event-ch12-alley", set_properties=[{"key": "outcome", "values": ["各自离开"], "world_id": "W0"}], summary="林越与方源在青石巷短暂交锋后分开。", valid_from="ch.00012", novel_id="tcjbf", world_id="W0", story_from=12000000)"""
        updates = EventUpdates()
        updates.name = name
        if set_properties:
            updates.set_properties = _to_props(set_properties)
        if invalidate_properties:
            updates.invalidate_properties = invalidate_properties
        if summary is not None:
            updates.summary = summary
        if valid_from is not None:
            updates.valid_from = valid_from
        if valid_until is not None:
            updates.valid_until = valid_until
        elif reveal_chapter and (end_story or placement is not None):
            updates.valid_until = reveal_chapter
        if story_from is not None:
            updates.story_from = story_from
        updates.story_until = story_until
        updates.end_placement = placement
        updates.end_story = end_story

        return _update_event(
            self._session,
            event_uid=uid,
            updates=updates,
            novel_id=novel_id,
            world_id=world_id,
            reveal_chapter=reveal_chapter,
        )

    # ── Event Participant ──────────────────────────────────

    def add_event_participant(
        self,
        event_uid: str = "",
        event_name: str = "",
        entity_uid: str = "",
        entity_name: str = "",
        role: str = "",
        description: str = "",
        valid_from: str = "",
        story_from: int = None,
        *,
        novel_id: str,
        world_id: str,
    ) -> dict:
        """Create a PARTICIPATED_IN edge between an event and a novel-scoped entity.

        Args:
            event_uid: UID of the event receiving this participant.
            event_name: Event name used only when the caller has no event UID.
            entity_uid: UID of the entity being edited or linked.
            entity_name: Canonical entity name used only as fallback when no UID is available.
            role: Optional relationship role; use ``""`` when no role applies.
            description: Prose-backed description for the relationship, participant or world line.
            valid_from: Inclusive narrative validity chapter, normalized as ``"ch.00012"``.
            story_from: Optional integer story-order start rank; this is independent of narrative chapter time.
            novel_id: Owning novel tenant; the graph query and write plan are scoped to this value.
            world_id: Local world line for this write; a single-line novel uses ``"W0"``.

        Returns:
            Unified write-result mapping with ``ok``, ``status``, ``data`` and ``changes``; status reports the delegated write outcome, and transaction ownership remains with the supplied graph context.

        Example:
            result = writer.add_event_participant(event_uid="uid-event-ch12-alley", entity_uid="uid-linye-01", role="追问者", description="林越追问旧钥匙来历。", valid_from="ch.00012", story_from=12000000, novel_id="tcjbf", world_id="W0")"""
        return _add_event_participant(
            self._session,
            event_uid=event_uid,
            event_name=event_name,
            entity_uid=entity_uid,
            entity_name=entity_name,
            role=role,
            description=description,
            valid_from=valid_from,
            world_id=world_id,
            story_from=story_from,
            novel_id=novel_id,
        )
