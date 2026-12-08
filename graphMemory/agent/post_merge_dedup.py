"""Step 5.5 Post-Edge Re-Dedup — detect and merge entity splits caused by name/alias changes.

When Step 4 renames an entity or adds aliases, these changes may reveal that another
existing entity in the graph is actually the same entity (entity fragmentation).
This module detects such collisions after Step 5 (edges are created), uses LLM to
judge which candidates should be merged, and executes full entity merges.

Five phases:
  1. Collision detection — scan merge_changes for name/alias triggers
  2. LLM merge judgment — one invoke per changed entity, outputs merge set
  3. Edge merge planning — group duplicate edges by (world_id, type), LLM per group
  4. Merge execution — properties, edges, aliases, labels, summary in explicit tx
  5. Absorbed entity deletion — DETACH DELETE after all migrations are done
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import cast

from neo4j import Session

from graphMemory.agent.llm_factory import create_llm, invoke_and_parse_json
from graphMemory.agent.prompts import (
    build_post_merge_judgment_prompt,
    build_edge_merge_group_prompt,
    build_post_merge_summary_prompt,
)
from graphMemory.models.change_records import (
    EntitiesMerged,
    EntityDeleted,
    EntityUpdated,
    EdgeUpdated,
)
from graphMemory.tools.read_tools import get_entity_by_uid, list_worlds
from graphMemory.scope import validate_scope_id
from graphMemory.utils.error_context import new_api_error, log_error

logger = logging.getLogger(__name__)


# ── Public entry point ──


def post_edge_re_dedup(
    session: Session,
    llm,
    merge_changes: list,
    entity_uid_map: dict[str, str],
    world_id: str = "",
    chapter_summary: str = "",
    *,
    novel_id: str,
    embedder,
) -> dict:
    """Main entry point for Step 5.5: detect post-merge collisions and merge entities.

    Args:
        session: Open Neo4j session scoped by the caller; helpers reuse it and do not close it.
        llm: Configured model client used for merge judgments and summary generation; call semantics are supplied by the model gateway.
        merge_changes: ChangeRecord objects emitted by Step 4; collision scanning reacts to ``EntityNameChanged`` and alias-add records. For example, an ``EntityNameChanged`` for 林越 carries the UID and old/new names.
        entity_uid_map: Mapping from the changed display name to its resolved entity UID; e.g. ``{"林掌柜": "uid-linye-01"}`` after chapter 12 renames 林越.
        world_id: Active world for this chapter; e.g. ``world_id="W0"``.
        chapter_summary: Current chapter summary for context; e.g. ``chapter_summary="林越在雨夜找到旧钥匙，决定返回旧城。"``.
        novel_id: Novel scope containing all changed entities and edges; e.g. ``novel_id="tcjbf"``.
        embedder: Explicit embedding service used to refresh the surviving entity projection after its summary changes.

    Returns:

        {"ok": bool, "data": {"merged": int, "uid_remaps": []}, "changes": []}

    Example:
        from graphMemory.models.change_records import EntityNameChanged; result = post_edge_re_dedup(graph_session, judgment_llm, [EntityNameChanged(uid="uid-linye-01", old_name="林越", new_name="林掌柜", novel_id="tcjbf")], {"林掌柜": "uid-linye-01"}, world_id="W0", chapter_summary="第12章林越在青石巷追问旧钥匙来历。", novel_id="tcjbf", embedder=graph_embedder)
        The change record comes from the chapter-12 merge result; the function keeps all candidate reads and writes inside the supplied novel scope."""
    if not merge_changes:
        logger.info("  Post-edge re-dedup: no merge_changes, skipping")
        return {"ok": True, "data": {"merged": 0, "uid_remaps": []}, "changes": []}

    validate_scope_id(novel_id, field="novel_id")

    # ── Phase 1: Collision detection ──
    collisions = _collect_collisions(session, merge_changes, novel_id=novel_id)
    if not collisions:
        logger.info("  Post-edge re-dedup: no collisions found")
        return {"ok": True, "data": {"merged": 0, "uid_remaps": []}, "changes": []}

    logger.info(
        "  Post-edge re-dedup: %d collisions found for %d changed entities",
        sum(len(c["candidates"]) for c in collisions),
        len(collisions),
    )

    # ── Phase 2: LLM merge judgment (parallel per collision) ──
    merge_sets = _judge_merge_sets(
        session, llm, collisions, chapter_summary, novel_id=novel_id
    )
    if not merge_sets:
        logger.info("  Post-edge re-dedup: LLM judged no merges needed")
        return {"ok": True, "data": {"merged": 0, "uid_remaps": []}, "changes": []}

    logger.info(
        "  Post-edge re-dedup: %d merge sets to execute (%d entities to absorb)",
        len(merge_sets),
        sum(len(ms["absorbed_uids"]) for ms in merge_sets),
    )

    # ── Phase 3: Edge merge planning ──
    edge_plans = _plan_edge_merges(session, llm, merge_sets, novel_id=novel_id)

    # ── Phase 4: Execute merges (each in its own explicit transaction) ──
    all_changes = []
    uid_remaps = []
    absorbed_uids_to_delete = []
    all_absorbed_set: set = set()  # Track absorbed uids across all merge_sets

    for ms in merge_sets:
        survivor_uid = ms["survivor_uid"]

        # Guard: skip if survivor was absorbed by a prior merge_set (transitive chain)
        if survivor_uid in all_absorbed_set:
            logger.warning(
                "  Re-dedup: skipping merge_set — survivor %s was already absorbed",
                survivor_uid[:8],
            )
            continue

        # Filter absorbed uids that were already claimed
        valid_absorbed = [
            uid for uid in ms["absorbed_uids"]
            if uid not in all_absorbed_set
        ]
        if not valid_absorbed:
            continue
        ms_filtered = {**ms, "absorbed_uids": valid_absorbed}

        result = _execute_merge(
            session, ms_filtered, edge_plans.get(survivor_uid, {}),
            llm, world_id, chapter_summary, novel_id=novel_id,
            embedder=embedder,
        )
        all_changes.extend(result.get("changes", []))
        uid_remaps.extend(result.get("uid_remaps", []))
        absorbed_uids_to_delete.extend(result.get("absorbed_uids", []))
        all_absorbed_set.update(result.get("absorbed_uids", []))

    # ── Phase 5: Delete absorbed entities ──
    _delete_absorbed(
        session, absorbed_uids_to_delete, all_changes, novel_id=novel_id
    )

    logger.info(
        "  Post-edge re-dedup complete: %d entities merged, %d absorbed deleted",
        len(merge_sets),
        len(absorbed_uids_to_delete),
    )

    return {
        "ok": True,
        "data": {
            "merged": len(merge_sets),
            "uid_remaps": uid_remaps,
        },
        "changes": all_changes,
    }


# ── Phase 1: Collision detection ──


def _collect_collisions(
    session: Session,
    merge_changes: list,
    *,
    novel_id: str,
) -> list[dict]:
    """Scan merge_changes for name/alias changes that may collide with existing entities.

    Args:
        session: Open Neo4j session scoped by ``novel_id``; helper reads use this session without taking ownership of its lifetime.
        merge_changes: Entity change records produced by the merge step; e.g. ``merge_changes=[EntityNameChanged(uid="uid-linye-01", old_name="林越", new_name="林掌柜", novel_id="tcjbf")]``.
        novel_id: Novel that owns the changed entities and candidates; e.g. ``novel_id="tcjbf"``.

    Returns:

        Collision dictionaries containing each changed entity and its candidates.

    Example:
        from graphMemory.models.change_records import EntityNameChanged; collisions = _collect_collisions(graph_session, [EntityNameChanged(uid="uid-linye-01", old_name="林越", new_name="林掌柜", novel_id="tcjbf")], novel_id="tcjbf")
        The change record comes from the chapter-12 merge result; the function keeps all candidate reads and writes inside the supplied novel scope."""
    collisions_by_uid: dict[str, dict] = {}
    seen_candidate_uids: dict[str, set] = {}  # changed_uid → set of candidate uids

    for change in merge_changes:
        tname = type(change).__name__

        if tname == "EntityNameChanged":
            changed_uid = change.uid
            new_name = change.new_name
            if not changed_uid or not new_name:
                continue
            candidates = _find_candidates(
                session, name=new_name, exclude_uid=changed_uid, novel_id=novel_id
            )
            if candidates:
                _add_collision(collisions_by_uid, seen_candidate_uids,
                               session, changed_uid, candidates, novel_id=novel_id)

        elif tname == "EntityUpdated":
            changed_uid = change.uid
            added_aliases = getattr(change, "added_aliases", []) or []
            if not changed_uid or not added_aliases:
                continue
            # Extract alias name strings
            alias_names = []
            for a in added_aliases:
                if isinstance(a, dict):
                    alias_names.append(a.get("alias", a.get("name", "")))
                elif isinstance(a, str):
                    alias_names.append(a)
            alias_names = [a for a in alias_names if a]

            for alias_name in alias_names:
                candidates = _find_candidates(
                    session, name=alias_name, exclude_uid=changed_uid,
                    novel_id=novel_id,
                )
                if candidates:
                    _add_collision(collisions_by_uid, seen_candidate_uids,
                                   session, changed_uid, candidates,
                                   novel_id=novel_id)

    return list(collisions_by_uid.values())


def _add_collision(
    collisions_by_uid: dict,
    seen_candidate_uids: dict,
    session: Session,
    changed_uid: str,
    new_candidates: list[dict],
    *,
    novel_id: str,
):
    """Add candidates for one changed entity, deduplicating by candidate UID.

    Args:
        collisions_by_uid: Mutable collision records keyed by changed UID; e.g. ``collisions_by_uid={}``.
        seen_candidate_uids: Mutable per-entity candidate UID sets; e.g. ``seen_candidate_uids={}``.
        session: Open Neo4j session scoped by ``novel_id``; helper reads use this session without taking ownership of its lifetime.
        changed_uid: UID of the changed entity; e.g. ``changed_uid="林越"``.
        new_candidates: Candidate entity dictionaries to merge into the record; e.g. ``new_candidates=[]``.
        novel_id: Novel that owns the changed entity and candidates; e.g. ``novel_id="tcjbf"``.

    Returns:

        ``None`` value

    Example:
        _add_collision({}, {}, graph_session, "uid-linye-01", [{"uid": "uid-fangyuan-02", "name": "方源", "type": "人物", "aliases": [], "summary": "第12章在青石巷与林越相遇。"}], novel_id="tcjbf")"""
    if changed_uid not in seen_candidate_uids:
        seen_candidate_uids[changed_uid] = set()

    if changed_uid not in collisions_by_uid:
        # Lazy-init: read changed entity info from Neo4j
        try:
            ent = get_entity_by_uid(session, changed_uid, novel_id=novel_id)
        except Exception:
            return
        collisions_by_uid[changed_uid] = {
            "changed_uid": changed_uid,
            "changed_name": ent.name,
            "changed_type": ent.type,
            "changed_aliases": [a.name for a in (ent.aliases or [])],
            "changed_summary": ent.summary,
            "changed_prop_keys": list(ent.current_properties.keys()),
            "candidates": [],
        }

    existing = collisions_by_uid[changed_uid]
    for c in new_candidates:
        if c["uid"] not in seen_candidate_uids[changed_uid]:
            seen_candidate_uids[changed_uid].add(c["uid"])
            existing["candidates"].append(c)


def _find_candidates(
    session: Session,
    name: str,
    exclude_uid: str,
    *,
    novel_id: str,
) -> list[dict]:
    """Find entities whose name or alias matches `name`, excluding `exclude_uid`.

    Args:
        session: Open Neo4j session scoped by ``novel_id``; helper reads use this session without taking ownership of its lifetime.
        name: Exact canonical or alias name to search; e.g. ``name="林越"``.
        exclude_uid: UID of the changed entity to exclude; e.g. ``exclude_uid="林越"``.
        novel_id: Novel in which the candidate search is scoped; e.g. ``novel_id="tcjbf"``.

    Returns:

        Candidate dictionaries with identity, aliases, summary, and property keys.

    Example:
        candidates = _find_candidates(graph_session, name="林掌柜", exclude_uid="uid-linye-01", novel_id="tcjbf")"""
    candidates_by_uid: dict[str, dict] = {}

    # 1. Exact name match on Entity.name
    result = session.run(
        "MATCH (n:Entity {novel_id: $novel_id}) "
        "WHERE n.name = $name AND n.uid <> $exclude "
        "RETURN n.uid AS uid, n.name AS name, n.type AS type, n.summary AS summary",
        name=name, exclude=exclude_uid, novel_id=novel_id,
    )
    for record in result:
        uid = record["uid"]
        if uid not in candidates_by_uid:
            candidates_by_uid[uid] = {
                "uid": uid,
                "name": record["name"],
                "type": record["type"] or "",
                "summary": record["summary"] or "",
                "aliases": [],
                "prop_keys": [],
            }

    # 2. Alias match via HAS_ALIAS
    result = session.run(
        "MATCH (n:Entity {novel_id: $novel_id})-[:HAS_ALIAS]->"
        "(a:Alias {novel_id: $novel_id}) "
        "WHERE a.name = $name AND n.uid <> $exclude "
        "RETURN n.uid AS uid, n.name AS name, n.type AS type, n.summary AS summary",
        name=name, exclude=exclude_uid, novel_id=novel_id,
    )
    for record in result:
        uid = record["uid"]
        if uid not in candidates_by_uid:
            candidates_by_uid[uid] = {
                "uid": uid,
                "name": record["name"],
                "type": record["type"] or "",
                "summary": record["summary"] or "",
                "aliases": [],
                "prop_keys": [],
            }

    # Enrich candidates with aliases and prop_keys
    for uid, c in list(candidates_by_uid.items()):
        # Aliases
        alias_result = session.run(
            "MATCH (:Entity {uid: $uid, novel_id: $novel_id})-[:HAS_ALIAS]->"
            "(a:Alias {novel_id: $novel_id}) RETURN a.name AS name",
            uid=uid,
            novel_id=novel_id,
        )
        c["aliases"] = [r["name"] for r in alias_result if r["name"]]

        # Property canonical names come from stable PropHistory slots.
        prop_result = session.run(
            "MATCH (:Entity {uid: $uid, novel_id: $novel_id})-[:HAS_HISTORY]->"
            "(h:PropHistory) WHERE h.novel_id = $novel_id "
            "RETURN h.canonical_key AS key ORDER BY key",
            uid=uid,
            novel_id=novel_id,
        )
        c["prop_keys"] = [rec["key"] for rec in prop_result if rec["key"]]

    return list(candidates_by_uid.values())


# ── Phase 2: LLM merge judgment ──


def _judge_merge_sets(
    session: Session,
    llm,
    collisions: list[dict],
    chapter_summary: str,
    *,
    novel_id: str,
) -> list[dict]:
    """For each collision, invoke LLM (Sonnet) to judge which candidates to merge.

    Args:
        session: Open Neo4j session scoped by ``novel_id``; helper reads use this session without taking ownership of its lifetime.
        llm: Configured model client used to judge whether same-named entities refer to one character.
        collisions: Collision records produced by ``_collect_collisions``.
        chapter_summary: Current chapter summary supplied as model context; e.g. ``chapter_summary="林越在雨夜找到旧钥匙，决定返回旧城。"``.
        novel_id: Novel that owns all collision records; e.g. ``novel_id="tcjbf"``.

    Returns:

        Merge-set dictionaries naming the survivor, absorbed UIDs, and confidence.

    Example:
        merge_sets = _judge_merge_sets(graph_session, judgment_llm, collision_records, "第12章林越在青石巷追问旧钥匙来历。", novel_id="tcjbf")"""
    merge_sets: list[dict] = []

    if not collisions:
        return merge_sets

    with ThreadPoolExecutor(max_workers=min(len(collisions), 4)) as executor:
        futures = {}
        for col in collisions:
            # Gather shared edge summaries for each candidate
            shared_text_parts = []
            for cand in col["candidates"]:
                shared = _get_shared_edges_summary(
                    session, col["changed_uid"], cand["uid"],
                    novel_id=novel_id,
                )
                if shared:
                    shared_text_parts.append(shared)
            shared_edges_text = "\n\n".join(shared_text_parts) if shared_text_parts else ""

            prompt = build_post_merge_judgment_prompt(
                changed_uid=col["changed_uid"],
                changed_name=col["changed_name"],
                changed_type=col["changed_type"],
                changed_aliases=col["changed_aliases"],
                changed_summary=col["changed_summary"],
                changed_prop_keys=col["changed_prop_keys"],
                candidates=col["candidates"],
                chapter_summary=chapter_summary,
                shared_edges_text=shared_edges_text,
            )
            futures[executor.submit(_judge_one, llm, prompt)] = col

        for future in as_completed(futures):
            col = futures[future]
            try:
                result = future.result()
            except Exception as e:
                ctx = new_api_error(
                    "post_merge_judge",
                    f"judge {col['changed_name']}",
                    str(e),
                )
                log_error(ctx)
                continue

            if result and result.get("merge_uids"):
                merge_sets.append({
                    "survivor_uid": col["changed_uid"],
                    "survivor_name": col["changed_name"],
                    "absorbed_uids": result["merge_uids"],
                    "confidence": result.get("confidence", "medium"),
                })
                logger.info(
                    "  Re-dedup: %s absorbs %s (confidence=%s)",
                    col["changed_name"],
                    result["merge_uids"],
                    result.get("confidence", "medium"),
                )

    return merge_sets


def _judge_one(llm, prompt: str) -> dict | None:
    """Invoke LLM for one collision judgment. Returns parsed dict or None.

    Args:
        llm: Configured model client used to produce one collision judgment from the supplied prompt.
        prompt: ``str``

    Returns:

        ``dict | None`` value

    Example:
        judgment = _judge_one(judgment_llm, "Return JSON deciding whether these two chapter-12 林越 candidates are the same entity.")"""
    try:
        return invoke_and_parse_json(llm, prompt)
    except Exception:
        return None


def _get_shared_edges_summary(
    session: Session,
    uid_a: str,
    uid_b: str,
    *,
    novel_id: str,
) -> str:
    """Build a text summary of shared connection targets between two entities.

    Shared targets = external entities that both A and B have edges to (same type or not).
    We report per-target with the relation types and worlds involved.

    Args:
        session: Open Neo4j session scoped by ``novel_id``; helper reads use this session without taking ownership of its lifetime.
        uid_a: UID of the first candidate entity; e.g. ``uid_a="林越"``.
        uid_b: UID of the second candidate entity; e.g. ``uid_b="林越"``.
        novel_id: Novel in which both entities and their edges must be found; e.g. ``novel_id="tcjbf"``.

    Returns:

        A compact textual summary, or an empty string when no shared targets exist.

    Example:
        summary = _get_shared_edges_summary(graph_session, "uid-linye-01", "uid-fangyuan-02", novel_id="tcjbf")"""
    result = session.run(
        """
        MATCH (a:Entity {uid: $uid_a, novel_id: $novel_id})-[r1]->
              (t:Entity {novel_id: $novel_id})
        WHERE type(r1) <> 'HAS_HISTORY' AND type(r1) <> 'HAS_ALIAS' AND type(r1) <> 'HAS_LABEL'
          AND r1.is_valid = true AND r1.novel_id = $novel_id
        MATCH (b:Entity {uid: $uid_b, novel_id: $novel_id})-[r2]->
              (t:Entity {novel_id: $novel_id})
        WHERE type(r2) <> 'HAS_HISTORY' AND type(r2) <> 'HAS_ALIAS' AND type(r2) <> 'HAS_LABEL'
          AND r2.is_valid = true AND r2.novel_id = $novel_id
        RETURN t.name AS target_name, t.type AS target_type,
               collect(DISTINCT {rel: type(r1), world: r1.world_id}) AS a_edges,
               collect(DISTINCT {rel: type(r2), world: r2.world_id}) AS b_edges
        """,
        uid_a=uid_a, uid_b=uid_b, novel_id=novel_id,
    )
    records = list(result)
    # Also check reverse direction (t → a and t → b)
    rev_result = session.run(
        """
        MATCH (t:Entity {novel_id: $novel_id})-[r1]->
              (a:Entity {uid: $uid_a, novel_id: $novel_id})
        WHERE type(r1) <> 'HAS_HISTORY' AND type(r1) <> 'HAS_ALIAS' AND type(r1) <> 'HAS_LABEL'
          AND r1.is_valid = true AND r1.novel_id = $novel_id
        MATCH (t:Entity {novel_id: $novel_id})-[r2]->
              (b:Entity {uid: $uid_b, novel_id: $novel_id})
        WHERE type(r2) <> 'HAS_HISTORY' AND type(r2) <> 'HAS_ALIAS' AND type(r2) <> 'HAS_LABEL'
          AND r2.is_valid = true AND r2.novel_id = $novel_id
        RETURN t.name AS target_name, t.type AS target_type,
               collect(DISTINCT {rel: type(r1), world: r1.world_id}) AS a_edges,
               collect(DISTINCT {rel: type(r2), world: r2.world_id}) AS b_edges
        """,
        uid_a=uid_a, uid_b=uid_b, novel_id=novel_id,
    )
    records.extend(list(rev_result))

    if not records:
        return ""

    lines = [f"【候选 {uid_b[:8]} 与变更实体的共享连接】"]
    for rec in records[:15]:  # Cap at 15 targets for context budget
        target = rec["target_name"]
        a_rels = ", ".join(f"{e['rel']}[{e['world']}]" for e in (rec["a_edges"] or []))
        b_rels = ", ".join(f"{e['rel']}[{e['world']}]" for e in (rec["b_edges"] or []))
        lines.append(f"  → {target}({rec['target_type']}): A=[{a_rels}], B=[{b_rels}]")

    return "\n".join(lines)


# ── Phase 3: Edge merge planning ──


def _plan_edge_merges(
    session: Session,
    llm,
    merge_sets: list[dict],
    *,
    novel_id: str,
) -> dict[str, dict]:
    """For each merge_set, plan how to merge duplicate edges per (world_id, relation_type).

    Args:
        session: Open Neo4j session scoped by ``novel_id``; helper reads use this session without taking ownership of its lifetime.
        llm: Configured model client used to choose which duplicate relation edges to keep or merge.
        merge_sets: Candidate survivor/absorbed entity groups; e.g. ``merge_sets=[]``.
        novel_id: Novel that owns all entities and edges; e.g. ``novel_id="tcjbf"``.

    Returns:

        Merge decisions grouped by survivor UID and edge group key.

    Example:
        edge_plans = _plan_edge_merges(graph_session, judgment_llm, [{"survivor_uid": "uid-linye-01", "absorbed_uids": ["uid-linye-duplicate"], "confidence": 0.98}], novel_id="tcjbf")"""
    tasks = _collect_edge_merge_tasks(session, merge_sets, novel_id=novel_id)
    return _judge_edge_merge_tasks(llm, tasks)


def _collect_edge_merge_tasks(
    session: Session,
    merge_sets: list[dict],
    *,
    novel_id: str,
) -> list[tuple]:
    """Collect duplicate external-edge groups that need model judgment.

    Args:
        session: Open Neo4j session scoped by ``novel_id``; helper reads use this session without taking ownership of its lifetime.
        merge_sets: Candidate survivor/absorbed entity groups; e.g. ``merge_sets=[]``.
        novel_id: Novel that owns the entities and edges; e.g. ``novel_id="tcjbf"``.

    Returns:

        Task tuples containing merge-group context and its edge records.

    Example:
        tasks = _collect_edge_merge_tasks(graph_session, [{"survivor_uid": "uid-linye-01", "absorbed_uids": ["uid-linye-duplicate"]}], novel_id="tcjbf")"""
    tasks = []
    for merge_set in merge_sets:
        survivor_uid = merge_set["survivor_uid"]
        absorbed_uids = merge_set["absorbed_uids"]
        all_merge_uids = {survivor_uid} | set(absorbed_uids)
        try:
            survivor_ent = get_entity_by_uid(
                session, survivor_uid, novel_id=novel_id
            )
        except Exception:
            continue

        all_edges = _get_all_edges_for_entities(
            session, list(all_merge_uids), novel_id=novel_id
        )
        absorbed_infos = _load_absorbed_infos(
            session, absorbed_uids, novel_id=novel_id
        )
        groups = _group_external_edges(all_edges, all_merge_uids)
        for group_key, edges in groups.items():
            if len(edges) <= 1:
                continue
            parts = group_key.split("@", 2)
            external_uid = parts[0]
            edge_world_id = parts[1] if len(parts) > 1 else ""
            edge_relation = parts[2] if len(parts) > 2 else "RELATED_TO"
            try:
                external_ent = get_entity_by_uid(
                    session, external_uid, novel_id=novel_id
                )
            except Exception:
                continue
            tasks.append((
                survivor_uid,
                group_key,
                {
                    "name": survivor_ent.name,
                    "type": survivor_ent.type,
                    "uid": survivor_uid,
                    "summary": survivor_ent.summary,
                },
                absorbed_infos,
                {
                    "name": external_ent.name,
                    "type": external_ent.type,
                    "uid": external_uid,
                },
                edges,
                edge_world_id,
                edge_relation,
            ))
    return tasks


def _load_absorbed_infos(
    session: Session,
    absorbed_uids: list[str],
    *,
    novel_id: str,
) -> list[dict]:
    """Load compact absorbed-entity context for an edge merge prompt.

    Args:
        session: Open Neo4j session scoped by ``novel_id``; helper reads use this session without taking ownership of its lifetime.
        absorbed_uids: UIDs selected for absorption; e.g. ``absorbed_uids="林越"``.
        novel_id: Novel that owns the absorbed entities; e.g. ``novel_id="tcjbf"``.

    Returns:

        Entity context dictionaries, including a short UID fallback when a
        selected entity can no longer be read.

    Example:
        absorbed = _load_absorbed_infos(graph_session, ["uid-linye-duplicate"], novel_id="tcjbf")"""
    infos = []
    for uid in absorbed_uids:
        try:
            entity = get_entity_by_uid(session, uid, novel_id=novel_id)
            infos.append({
                "uid": uid,
                "name": entity.name,
                "type": entity.type,
                "summary": entity.summary,
            })
        except Exception:
            infos.append({"uid": uid, "name": uid[:8], "type": "", "summary": ""})
    return infos


def _group_external_edges(
    edges: list[dict], merge_uids: set[str]
) -> dict[str, list[dict]]:
    """Group incident edges by external endpoint, world, and relation type.

    Args:
        edges: Incident edge dictionaries for all merge-set members; e.g. ``edges=[]``.
        merge_uids: Entity UIDs whose internal edges must be excluded; e.g. ``merge_uids="林越"``.

    Returns:

        Mapping from the existing planner group key to external edge lists.

    Example:
        groups = _group_external_edges([{"direction": "out", "relation": "OWNS", "other_uid": "uid-old-key", "world_id": "W0"}], {"uid-linye-01", "uid-linye-duplicate"})"""
    groups: dict[str, list[dict]] = {}
    for edge in edges:
        if edge["other_uid"] in merge_uids:
            continue
        group_key = (
            f"{edge['other_uid']}@{edge['world_id']}@{edge['relation']}"
        )
        groups.setdefault(group_key, []).append(edge)
    return groups


def _judge_edge_merge_tasks(llm, tasks: list[tuple]) -> dict[str, dict]:
    """Invoke the model for each collected duplicate-edge group.

    Args:
        llm: Configured model client used to choose which duplicate relation edges to keep or merge.
        tasks: Edge-merge prompt context tuples from; e.g. ``tasks=[]``.
        ``_collect_edge_merge_tasks``.

    Returns:

        Merge decisions grouped by survivor UID and group key.

    Example:
        decisions = _judge_edge_merge_tasks(judgment_llm, edge_merge_tasks)"""
    all_edge_plans: dict[str, dict] = {}
    if not tasks:
        return all_edge_plans

    with ThreadPoolExecutor(max_workers=min(len(tasks), 6)) as executor:
        futures = {}
        for task in tasks:
            survivor_uid, group_key, survivor_info, absorbed_infos, external_info, edges, world_id, relation_type = task
            prompt = build_edge_merge_group_prompt(
                survivor_name=survivor_info["name"],
                survivor_type=survivor_info["type"],
                survivor_uid=survivor_info["uid"],
                survivor_summary=survivor_info["summary"],
                absorbed_entities=absorbed_infos,
                external_name=external_info["name"],
                external_type=external_info["type"],
                external_uid=external_info["uid"],
                edges=edges,
                world_id=world_id,
                relation_type=relation_type,
            )
            futures[executor.submit(_judge_one, llm, prompt)] = (
                survivor_uid,
                group_key,
                edges,
            )

        for future in as_completed(futures):
            survivor_uid, group_key, edges = futures[future]
            try:
                plan = future.result()
            except Exception as exc:
                ctx = new_api_error(
                    "post_merge_edge_plan",
                    f"edge merge plan for {group_key}",
                    str(exc),
                )
                log_error(ctx)
                continue
            all_edge_plans.setdefault(survivor_uid, {})[group_key] = {
                "plan": plan,
                "edges": edges,
            }
    return all_edge_plans


def _get_all_edges_for_entities(
    session: Session,
    uids: list[str],
    *,
    novel_id: str,
) -> list[dict]:
    """Get all edges for a set of entities (both directions), excluding meta edges.

    Args:
        session: Open Neo4j session scoped by ``novel_id``; helper reads use this session without taking ownership of its lifetime.
        uids: Entity UIDs whose incident edges should be collected; e.g. ``uids="林越"``.
        novel_id: Novel in which the edge query is scoped; e.g. ``novel_id="tcjbf"``.

    Returns:

        Edge dictionaries augmented with the opposite endpoint UID and name.

    Example:
        edges = _get_all_edges_for_entities(graph_session, ["uid-linye-01", "uid-linye-duplicate"], novel_id="tcjbf")"""
    if not uids:
        return []

    result = session.run(
        """
        MATCH (n:Entity)-[r]->(other:Entity)
        WHERE n.uid IN $uids AND n.novel_id = $novel_id
          AND other.novel_id = $novel_id AND other.uid IS NOT NULL
          AND r.novel_id = $novel_id
          AND type(r) <> 'HAS_HISTORY' AND type(r) <> 'HAS_ALIAS' AND type(r) <> 'HAS_LABEL'
        RETURN n.uid AS from_uid, n.name AS source_name,
               other.uid AS other_uid, other.name AS target_name,
               r.uid AS uid, type(r) AS relation,
               r.role AS role, r.description AS description,
               r.world_id AS world_id, r.story_from AS story_from,
               r.story_until AS story_until, r.is_valid AS is_valid,
               r.valid_from AS valid_from
        """,
        uids=uids,
        novel_id=novel_id,
    )
    edges = []
    for record in result:
        data = dict(record)
        edges.append({
            "uid": data["uid"],
            "from_uid": data["from_uid"],
            "source_name": data["source_name"],
            "other_uid": data["other_uid"],
            "target_name": data["target_name"],
            "relation": data["relation"],
            "role": data["role"] or "",
            "description": data["description"] or "",
            "world_id": data.get("world_id") or "",
            "story_from": data.get("story_from") or 0,
            "story_until": data.get("story_until") or "",
            "is_valid": data.get("is_valid", True),
            "valid_from": data.get("valid_from") or "",
            "direction": "out",
        })

    # Also reverse direction (external entity → our entity)
    rev_result = session.run(
        """
        MATCH (other:Entity)-[r]->(n:Entity)
        WHERE n.uid IN $uids AND n.novel_id = $novel_id
          AND other.novel_id = $novel_id AND other.uid IS NOT NULL
          AND r.novel_id = $novel_id
          AND type(r) <> 'HAS_HISTORY' AND type(r) <> 'HAS_ALIAS' AND type(r) <> 'HAS_LABEL'
        RETURN n.uid AS from_uid, n.name AS target_name,
               other.uid AS other_uid, other.name AS source_name,
               r.uid AS uid, type(r) AS relation,
               r.role AS role, r.description AS description,
               r.world_id AS world_id, r.story_from AS story_from,
               r.story_until AS story_until, r.is_valid AS is_valid,
               r.valid_from AS valid_from
        """,
        uids=uids,
        novel_id=novel_id,
    )
    for record in rev_result:
        data = dict(record)
        edges.append({
            "uid": data["uid"],
            "from_uid": data["from_uid"],
            "source_name": data["source_name"],
            "other_uid": data["other_uid"],
            "target_name": data["target_name"],
            "relation": data["relation"],
            "role": data["role"] or "",
            "description": data["description"] or "",
            "world_id": data.get("world_id") or "",
            "story_from": data.get("story_from") or 0,
            "story_until": data.get("story_until") or "",
            "is_valid": data.get("is_valid", True),
            "valid_from": data.get("valid_from") or "",
            "direction": "in",
        })

    return edges


# ── Phase 4: Merge execution ──


def _execute_merge(
    session: Session,
    merge_set: dict,
    edge_plans: dict,
    llm,
    world_id: str,
    chapter_summary: str,
    *,
    novel_id: str,
    embedder,
) -> dict:
    """Execute one entity merge in an explicit Neo4j transaction.

    Args:
        session: Open Neo4j session scoped by ``novel_id``; helper reads use this session without taking ownership of its lifetime.
        merge_set: Survivor and absorbed UID selection; e.g. ``merge_set={}``.
        edge_plans: Per-survivor edge merge decisions; e.g. ``edge_plans={}``.
        llm: Configured model client used to summarize the surviving entity after merge.
        world_id: Active world used for label and summary context; e.g. ``world_id="W0"``.
        chapter_summary: Current chapter summary for model context; e.g. ``chapter_summary="林越在雨夜找到旧钥匙，决定返回旧城。"``.
        novel_id: Novel that owns the entities being merged; e.g. ``novel_id="tcjbf"``.
        embedder: Explicit embedding service used to refresh the survivor projection after summary regeneration.

    Returns:

        Emitted changes, UID remaps, and absorbed entity UIDs.

    Example:
        merge_result = _execute_merge(graph_session, merge_sets[0], edge_plans.get("uid-linye-01", {}), judgment_llm, "W0", "第12章林越在青石巷追问旧钥匙来历。", novel_id="tcjbf", embedder=graph_embedder)"""
    survivor_uid = merge_set["survivor_uid"]
    survivor, absorbed_entities = _load_merge_entities(
        session,
        survivor_uid,
        merge_set["absorbed_uids"],
        novel_id=novel_id,
    )
    if survivor is None or not absorbed_entities:
        return {"changes": [], "uid_remaps": [], "absorbed_uids": []}

    changes = []

    # Execute in explicit transaction
    with session.begin_transaction() as tx:
        # ── 1. Property migration ──
        props_migrated, aliases_migrated, edges_migrated = _apply_merge_transaction(
            tx,
            survivor_uid,
            survivor,
            absorbed_entities,
            edge_plans,
        )

        # ── 2. Alias migration ──
        # ── 5. Summary regeneration (outside tx — LLM call) ──
        # We defer this to after the transaction for cleaner separation
        # For now, mark that summary needs regeneration

        # ── 6. Update entity-level story_from / story_until ──
        # The helper commits only after every migration and interval update has
        # succeeded, preserving the explicit merge transaction boundary.

    # ── 7. Summary regeneration (LLM — after transaction) ──
    _regenerate_summary_for_merge(
        session, llm, survivor, absorbed_entities, chapter_summary, changes,
        novel_id=novel_id, embedder=embedder,
    )

    # ── 8. Build change records ──
    return _build_merge_result(
        changes,
        merge_set,
        survivor,
        absorbed_entities,
        survivor_uid=survivor_uid,
        props_migrated=props_migrated,
        edges_migrated=edges_migrated,
        aliases_migrated=aliases_migrated,
        novel_id=novel_id,
    )

# Phase 4 helpers


def _load_merge_entities(
    session: Session,
    survivor_uid: str,
    absorbed_uids: list[str],
    *,
    novel_id: str,
) -> tuple[object | None, list]:
    """Load the survivor and readable absorbed entities before a merge.

    Args:
        session: Open Neo4j session scoped by ``novel_id``; helper reads use this session without taking ownership of its lifetime.
        survivor_uid: UID that will remain after the merge; e.g. ``survivor_uid="林越"``.
        absorbed_uids: UIDs proposed for absorption; e.g. ``absorbed_uids="林越"``.
        novel_id: Novel that owns all selected entities; e.g. ``novel_id="tcjbf"``.

    Returns:

        A ``(survivor, absorbed_entities)`` pair.  A missing survivor is
        represented by ``None`` and an unreadable absorbed UID is skipped.

    Example:
        survivor, absorbed = _load_merge_entities(graph_session, "uid-linye-01", ["uid-linye-duplicate"], novel_id="tcjbf")"""
    try:
        survivor = get_entity_by_uid(session, survivor_uid, novel_id=novel_id)
    except Exception as exc:
        logger.error("  Re-dedup merge: survivor %s not found: %s", survivor_uid, exc)
        return None, []

    absorbed_entities = []
    for uid in absorbed_uids:
        try:
            absorbed_entities.append(
                get_entity_by_uid(session, uid, novel_id=novel_id)
            )
        except Exception:
            logger.warning("  Re-dedup merge: absorbed %s not found, skipping", uid)
    return survivor, absorbed_entities


def _apply_merge_transaction(
    tx,
    survivor_uid: str,
    survivor,
    absorbed_entities: list,
    edge_plans: dict,
) -> tuple[int, list[str], int]:
    """Apply property, alias, label, edge, and interval merge phases.

    Args:
        tx: Neo4j transaction that owns the merge mutations; e.g. ``tx=merge_tx``.
        survivor_uid: UID that remains after the merge; e.g. ``survivor_uid="林越"``.
        survivor: Projected survivor entity used for interval comparison; e.g. ``survivor=survivor``.
        absorbed_entities: Projected entities whose data is migrated; e.g. ``absorbed_entities=[]``.
        edge_plans: Planned edge decisions keyed by edge group; e.g. ``edge_plans={}``.

    Returns:

        Counts of migrated properties, migrated aliases, and migrated edges.

    Example:
        _apply_merge_transaction(merge_tx, "uid-linye-01", survivor, absorbed, edge_plans)"""
    props_migrated = sum(
        _migrate_properties(tx, entity.uid, survivor_uid)
        for entity in absorbed_entities
    )

    aliases_migrated: list[str] = []
    survivor_aliases = _get_existing_aliases(tx, survivor_uid)
    for entity in absorbed_entities:
        new_aliases = _migrate_aliases(
            tx, entity.uid, survivor_uid, survivor_aliases
        )
        aliases_migrated.extend(new_aliases)
        survivor_aliases.update(alias.lower() for alias in new_aliases)

    _migrate_labels(tx, absorbed_entities, survivor_uid)
    edges_migrated = sum(
        _execute_edge_merge(tx, survivor_uid, edge_plan["plan"], edge_plan["edges"])
        for edge_plan in edge_plans.values()
    )

    min_story_from, max_story_until = _merged_story_interval(
        survivor, absorbed_entities
    )
    if (
        min_story_from != survivor.story_from
        or max_story_until != survivor.story_until
    ):
        tx.run(
            "MATCH (n:Entity {uid: $uid}) SET n.story_from = $sf, n.story_until = $su",
            uid=survivor_uid,
            sf=min_story_from,
            su=max_story_until,
        )
    tx.commit()
    return props_migrated, aliases_migrated, edges_migrated


def _merged_story_interval(survivor, absorbed_entities: list) -> tuple[int, str]:
    """Compute the broadest story interval across entities being merged.

    Args:
        survivor: Projected entity whose interval is the initial bound; e.g. ``survivor=survivor``.
        absorbed_entities: Projected entities contributing interval bounds; e.g. ``absorbed_entities=[]``.

    Returns:

        Minimum story start and maximum finite story end, where an empty end
        remains the open-ended value.

    Example:
        interval = _merged_story_interval(survivor, absorbed)"""
    min_story_from = survivor.story_from
    max_story_until = survivor.story_until or ""
    for entity in absorbed_entities:
        if entity.story_from and (
            min_story_from == 0 or entity.story_from < min_story_from
        ):
            min_story_from = entity.story_from
        if entity.story_until:
            if max_story_until and entity.story_until > max_story_until:
                max_story_until = entity.story_until
            # An empty end denotes infinity and is never replaced by a finite end.
    return min_story_from, max_story_until


def _build_merge_result(
    changes: list,
    merge_set: dict,
    survivor,
    absorbed_entities: list,
    *,
    survivor_uid: str,
    props_migrated: int,
    edges_migrated: int,
    aliases_migrated: list[str],
    novel_id: str,
) -> dict:
    """Build change records and UID remaps after a committed entity merge.

    Args:
        changes: Mutable list containing any summary change record; e.g. ``changes=[]``.
        merge_set: Original survivor/confidence decision; e.g. ``merge_set={}``.
        survivor: Projected surviving entity; e.g. ``survivor=survivor``.
        absorbed_entities: Projected entities that were migrated; e.g. ``absorbed_entities=[]``.
        survivor_uid: UID that remains after the merge; e.g. ``survivor_uid="林越"``.
        props_migrated: Total migrated property slots; e.g. ``props_migrated=12``.
        edges_migrated: Total migrated edges; e.g. ``edges_migrated=12``.
        aliases_migrated: Alias names copied to the survivor; e.g. ``aliases_migrated="林越"``.
        novel_id: Novel that owns the merge; e.g. ``novel_id="tcjbf"``.

    Returns:

        Result dictionary containing changes, UID remaps, and absorbed UIDs.

    Example:
        result = _build_merge_result(changes, merge_set, survivor, absorbed, survivor_uid="uid-linye-01", props_migrated=1, edges_migrated=1, aliases_migrated=["林掌柜"], novel_id="tcjbf")"""
    for entity in absorbed_entities:
        changes.append(EntitiesMerged(
            survivor_uid=survivor_uid,
            survivor_name=survivor.name,
            absorbed_uid=entity.uid,
            absorbed_name=entity.name,
            merge_reason="alias_collision",
            confidence=merge_set.get("confidence", "medium"),
            properties_migrated=props_migrated // len(absorbed_entities),
            edges_migrated=edges_migrated // max(len(absorbed_entities), 1),
            aliases_migrated=aliases_migrated,
            novel_id=novel_id,
        ))
    return {
        "changes": changes,
        "uid_remaps": [
            {"old_uid": entity.uid, "new_uid": survivor_uid}
            for entity in absorbed_entities
        ],
        "absorbed_uids": [entity.uid for entity in absorbed_entities],
    }


def _get_existing_aliases(tx, uid: str) -> set:
    """Get set of lowercase alias names for an entity.

    Args:
        tx: Active Neo4j transaction owned by the surrounding merge operation; helpers do not commit independently.
        uid: Novel-scoped entity UID whose aliases or properties are read.

    Returns:

        ``set`` value

    Example:
        aliases = _get_existing_aliases(merge_tx, "uid-linye-01")"""
    result = tx.run(
        "MATCH (:Entity {uid: $uid})-[:HAS_ALIAS]->(a:Alias) RETURN a.name AS name",
        uid=uid,
    )
    return {r["name"].lower() for r in result if r["name"]}


def _migrate_properties(tx, from_uid: str, to_uid: str) -> int:
    """Move stable slots, merging histories only on one exact name candidate.

    Args:
        tx: Active Neo4j transaction owned by the surrounding merge operation; helpers do not commit independently.
        from_uid: Novel-scoped entity UID whose aliases or properties are read.
        to_uid: Novel-scoped entity UID whose aliases or properties are read.

    Returns:

        ``int`` value

    Example:
        _migrate_properties(merge_tx, "uid-linye-duplicate", "uid-linye-01")"""
    migrated = 0
    result = tx.run(
        "MATCH (:Entity {uid: $from_uid})-[:HAS_HISTORY]->(h:PropHistory) RETURN h",
        from_uid=from_uid,
    )
    for record in result:
        incoming = dict(record["h"])
        incoming_uid = incoming.get("property_uid", "")
        world_id = incoming.get("world_id", "")
        versions = _collect_versions(incoming)
        if not versions:
            continue
        active_names = list(dict.fromkeys([
            incoming.get("canonical_key", ""),
            *(incoming.get("active_aliases") or []),
        ]))
        candidates = list(tx.run(
            """
            MATCH (:Entity {uid: $to_uid})-[:HAS_HISTORY]->(h:PropHistory)
            WHERE h.world_id = $world_id AND (
                h.canonical_key IN $names OR
                any(alias IN coalesce(h.active_aliases, []) WHERE alias IN $names)
            )
            RETURN h ORDER BY h.canonical_key, h.property_uid
            """,
            to_uid=to_uid,
            world_id=world_id,
            names=active_names,
        ))
        if len(candidates) == 1:
            existing = dict(candidates[0]["h"])
            existing_versions = _collect_versions(existing)
            merged = _merge_version_chains(existing_versions, versions)
            aliases = cast(list[str], list(dict.fromkeys([
                *(existing.get("active_aliases") or []),
                *active_names,
            ])))
            aliases = [name for name in aliases if name != existing.get("canonical_key")]
            deprecated = cast(list[str], list(dict.fromkeys([
                *(existing.get("deprecated_aliases") or []),
                *(incoming.get("deprecated_aliases") or []),
            ])))
            _write_merged_versions(
                tx,
                existing["property_uid"],
                merged,
                active_aliases=aliases,
                deprecated_aliases=deprecated,
            )
            tx.run(
                "MATCH (h:PropHistory {property_uid: $property_uid}) DETACH DELETE h",
                property_uid=incoming_uid,
            )
        else:
            _reconnect_has_history(tx, from_uid, to_uid, incoming_uid)
        migrated += 1
    return migrated


def _collect_versions(record) -> list[list]:
    """Collect all version arrays from a PropHistory record.

    Args:
        record: Neo4j property-history record returned by the scoped ``HAS_HISTORY`` query; it contains ``ver`` and the version arrays named ``v1``, ``v2``, and so on.

    Returns:

        ``list[list]`` value

    Example:
        versions = _collect_versions(property_history_record)"""
    versions = []
    ver_count = record.get("ver", 0) or 0
    for i in range(1, ver_count + 1):
        key = f"v{i}"
        arr = record.get(key)
        if arr:
            versions.append(arr)
    return versions


def _reconnect_has_history(tx, from_uid: str, to_uid: str, property_uid: str):
    """Reconnect one stable slot and update its entity scope metadata.

    Args:
        tx: Active Neo4j transaction owned by the surrounding merge operation; helpers do not commit independently.
        from_uid: Novel-scoped entity UID whose aliases or properties are read.
        to_uid: Novel-scoped entity UID whose aliases or properties are read.
        property_uid: Novel-scoped entity UID whose aliases or properties are read.

    Returns:

        ``None`` value

    Example:
        _reconnect_has_history(merge_tx, "uid-linye-duplicate", "uid-linye-01", "prop-uid-linye-mood")"""
    tx.run(
        """
        MATCH (to:Entity {uid: $to_uid})
        MATCH (from:Entity {uid: $from_uid})-[r:HAS_HISTORY]->
              (h:PropHistory {property_uid: $property_uid})
        CREATE (to)-[:HAS_HISTORY]->(h)
        SET h.entity_uid = $to_uid, h.updated_at = datetime()
        DELETE r
        """,
        from_uid=from_uid,
        to_uid=to_uid,
        property_uid=property_uid,
    )


def _merge_version_chains(
    existing: list[list],
    incoming: list[list],
) -> list[list]:
    """Merge two version chains, sort by story_from, dedup adjacent same values.

    Each version is K=4 array: [reveal_at, story_from, story_until, world_id, value].

    Returns merged list sorted by story_from ascending.

    Args:
        existing: ``list[list]``
        incoming: ``list[list]``

    Returns:

        ``list[list]`` value

    Example:
        versions = _merge_version_chains([["ch.00012", 12000000, "", "W0", "警觉"]], [["ch.00008", 8000000, "", "W0", "疑惑"]])"""
    all_versions = existing + incoming
    # Sort by story_from (index 1), then by story_until (empty = ongoing, sorts last)
    def sort_key(arr):
        """Return the story-start rank and end-bound ordering key for one K4 property version.

Args:
    arr: Version list ordered as reveal chapter, story start, story end, world ID, then one or more property values.

Returns:
    tuple[Any, int]: ``(story_from, 0)`` for an open-ended version and ``(story_from, 1)`` for a bounded version, matching the current key implementation.

Example:
    A current row ``["ch.00012", 12_000_000, "", "W0", "警觉"]`` produces ``(12_000_000, 0)``; sorting uses this tuple to order version chains by story rank."""
        sf = arr[1] if len(arr) > 1 else 0
        su = arr[2] if len(arr) > 2 else ""
        return (sf, 0 if su == "" else 1)

    all_versions.sort(key=sort_key)

    # Dedup adjacent versions with same values
    deduped = []
    for v in all_versions:
        if deduped and _version_values_equal(deduped[-1], v):
            # Same values: keep the one with earlier story_from (already first due to sort)
            # Update story_until to the later one's story_until if it ends later
            if v[2] != "" and (deduped[-1][2] == "" or v[2] > deduped[-1][2]):
                deduped[-1][2] = v[2]
            continue
        deduped.append(list(v))  # Copy to avoid mutation

    return deduped


def _version_values_equal(a: list, b: list) -> bool:
    """Compare value portions (after K-prefix) of two version arrays.

    Args:
        a: ``list``
        b: ``list``

    Returns:

        ``bool`` value

    Example:
        same_values = _version_values_equal(["警觉", "怀疑"], ["警觉", "怀疑"])"""
    K = 4
    if len(a) < K or len(b) < K:
        return False
    # story_until might differ; compare only the value portion
    vals_a = a[K:] if len(a) > K else a[3:]
    vals_b = b[K:] if len(b) > K else b[3:]
    return vals_a == vals_b


def _write_merged_versions(
    tx,
    property_uid: str,
    versions: list[list],
    *,
    active_aliases: list[str],
    deprecated_aliases: list[str],
):
    """Rewrite a surviving slot's chain without changing its identity.

    Args:
        tx: Active Neo4j transaction owned by the surrounding merge operation; helpers do not commit independently.
        property_uid: Novel-scoped entity UID whose aliases or properties are read.
        versions: ``list[list]``
        active_aliases: ``list[str]``
        deprecated_aliases: ``list[str]``

    Returns:

        ``None`` value

    Example:
        _write_merged_versions(merge_tx, "prop-uid-linye-mood", versions, active_aliases=["情绪"], deprecated_aliases=[])"""
    if not versions:
        return
    ver = len(versions)
    current = tx.run(
        "MATCH (h:PropHistory {property_uid: $property_uid}) RETURN h.ver AS ver",
        property_uid=property_uid,
    ).single()
    old_ver = current["ver"] if current else 0
    set_parts = [
        f"h.ver = {ver}",
        "h.active_aliases = $active_aliases",
        "h.deprecated_aliases = $deprecated_aliases",
        "h.updated_at = datetime()",
    ]
    params = {
        "property_uid": property_uid,
        "active_aliases": active_aliases,
        "deprecated_aliases": deprecated_aliases,
    }

    for i, v in enumerate(versions):
        set_parts.append(f"h.v{i+1} = $v{i+1}")
        params[f"v{i+1}"] = v
    for i in range(ver + 1, old_ver + 1):
        set_parts.append(f"h.v{i} = null")
    tx.run(
        f"MATCH (h:PropHistory {{property_uid: $property_uid}}) "
        f"SET {', '.join(set_parts)}",
        **params,
    )


def _migrate_aliases(tx, from_uid: str, to_uid: str, survivor_aliases: set) -> list[str]:
    """Copy non-duplicate aliases from `from_uid` to `to_uid`.

    Returns:

        Alias names migrated to the surviving entity.

    Args:
        tx: Active Neo4j transaction owned by the surrounding merge operation; helpers do not commit independently.
        from_uid: Novel-scoped entity UID whose aliases or properties are read.
        to_uid: Novel-scoped entity UID whose aliases or properties are read.
        survivor_aliases: Case-normalized set of aliases already attached to the survivor; matching names are not copied twice.

    Example:
        migrated_aliases = _migrate_aliases(merge_tx, "uid-linye-duplicate", "uid-linye-01", {"林掌柜"})"""
    result = tx.run(
        "MATCH (:Entity {uid: $uid})-[:HAS_ALIAS]->(a:Alias) "
        "RETURN a.name AS name, a.uid AS alias_uid, a.valid_from AS valid_from",
        uid=from_uid,
    )
    migrated = []
    for record in result:
        alias_name = record["name"]
        if alias_name and alias_name.lower() not in survivor_aliases:
            # Create new Alias node + HAS_ALIAS edge for survivor
            tx.run(
                """
                MATCH (n:Entity {uid: $uid})
                CREATE (n)-[:HAS_ALIAS]->(:Alias {
                    uid: randomUUID(),
                    name: $name,
                    valid_from: $valid_from
                })
                """,
                uid=to_uid,
                name=alias_name,
                valid_from=record.get("valid_from", "") or "",
            )
            migrated.append(alias_name)
    return migrated


def _migrate_labels(tx, absorbed_entities, to_uid: str):
    """Copy non-duplicate active labels from absorbed entities to survivor.

    Labels are connected via HAS_LABEL edges with world_id context.
    We only migrate labels with different names (case-insensitive).

    Args:
        tx: Active Neo4j transaction owned by the surrounding merge operation; helpers do not commit independently.
        absorbed_entities: Projected entity records selected for absorption; only their active labels are considered for migration.
        to_uid: Novel-scoped entity UID whose aliases or properties are read.

    Returns:

        ``None`` value

    Example:
        _migrate_labels(merge_tx, absorbed_entities, "uid-linye-01")"""
    # Get survivor's existing label names
    existing = tx.run(
        "MATCH (:Entity {uid: $uid})-[r:HAS_LABEL]->(l:Label) "
        "RETURN DISTINCT lower(l.name) AS name",
        uid=to_uid,
    )
    existing_names = {r["name"] for r in existing}

    for aent in absorbed_entities:
        result = tx.run(
            """
            MATCH (from:Entity {uid: $uid})-[r:HAS_LABEL]->(l:Label)
            RETURN l.name AS name, l.uid AS label_uid, r.world_id AS world_id,
                   l.story_from AS story_from
            """,
            uid=aent.uid,
        )
        for record in result:
            label_name = record["name"]
            if label_name and label_name.lower() not in existing_names:
                tx.run(
                    """
                    MATCH (n:Entity {uid: $uid})
                    CREATE (n)-[:HAS_LABEL {world_id: $world_id, story_from: $sf}]->(:Label {
                        uid: randomUUID(),
                        name: $name,
                        entity_uid: $uid,
                        story_from: $sf
                    })
                    """,
                    uid=to_uid,
                    name=label_name,
                    world_id=record.get("world_id", "") or "",
                    sf=record.get("story_from", 0),
                )
                existing_names.add(label_name.lower())


def _execute_edge_merge(tx, survivor_uid: str, plan: dict, edges: list[dict]) -> int:
    """Apply LLM edge merge decisions within the transaction.

    Returns number of edges migrated/merged.

    Args:
        tx: Active Neo4j transaction owned by the surrounding merge operation; helpers do not commit independently.
        survivor_uid: Novel-scoped entity UID whose aliases or properties are read.
        plan: ``dict``
        edges: ``list[dict]``

    Returns:

        ``int`` value

    Example:
        migrated_count = _execute_edge_merge(merge_tx, "uid-linye-01", {"groups": []}, [])"""
    if not plan:
        return 0

    groups = plan.get("groups", []) or []
    migrated = 0

    for group in groups:
        action = group.get("action", "keep")
        indices = group.get("edge_indices", [])

        if action == "merge" and len(indices) >= 2:
            # Take the survivor's edge direction as the canonical direction
            merged_role = group.get("role", "")
            merged_desc = group.get("description", "")
            merged_sf = group.get("story_from", 0)
            merged_su = group.get("story_until", "")

            # Keep the first edge as survivor, update it with merged info
            primary_edge = edges[indices[0]]
            # Update the primary edge's role/description
            tx.run(
                """
                MATCH ()-[r]->() WHERE r.uid = $uid
                SET r.role = $role, r.description = $desc,
                    r.story_from = $sf, r.story_until = $su
                """,
                uid=primary_edge["uid"],
                role=merged_role,
                desc=merged_desc,
                sf=merged_sf,
                su=merged_su,
            )
            # Invalidate the other edges (they're being merged into primary)
            for idx in indices[1:]:
                other = edges[idx]
                tx.run(
                    "MATCH ()-[r]->() WHERE r.uid = $uid SET r.is_valid = false, r.story_until = $su",
                    uid=other["uid"], su=merged_su or "merged",
                )

            # If any of the absorbed edges are from absorbed entities, reconnect them
            for idx in indices:
                e = edges[idx]
                if e["from_uid"] != survivor_uid:
                    # This edge is from an absorbed entity → redirect to survivor
                    _redirect_edge_to_survivor(tx, e, survivor_uid)

            migrated += 1

        elif action == "keep":
            # Just redirect any edges from absorbed entities to survivor
            for idx in indices:
                e = edges[idx]
                if e["from_uid"] != survivor_uid:
                    _redirect_edge_to_survivor(tx, e, survivor_uid)
                    migrated += 1

    return migrated


def _validate_relation_type(rel: str) -> str:
    """Ensure relation type is one of the 17 registered types. Falls back to RELATED_TO.

    Args:
        rel: ``str``

    Returns:

        ``str`` value

    Example:
        _validate_relation_type("OWNS")"""
    VALID_TYPES = {
        "BELONGS_TO", "LEADS", "ALLY_OF", "HOSTILE_TO", "APPRENTICE_OF",
        "PARENT_OF", "SIBLING_OF", "FRIEND_OF", "ENEMY_OF", "LOVES",
        "SERVES", "KNOWS", "OWNS", "CREATED_BY", "LEARNS", "LOCATED_IN",
        "RELATED_TO",
    }
    if rel.upper().replace("-", "_") in VALID_TYPES:
        return rel.upper().replace("-", "_")
    return "RELATED_TO"


def _redirect_edge_to_survivor(tx, edge: dict, survivor_uid: str):
    """Redirect an edge from an absorbed entity to the survivor.

    For "out" edges (our entity → external): create survivor → external
    For "in" edges (external → our entity): create external → survivor
    Then invalidates the old edge.

    Args:
        tx: Active Neo4j transaction owned by the surrounding merge operation; helpers do not commit independently.
        edge: ``dict``
        survivor_uid: Novel-scoped entity UID whose aliases or properties are read.

    Returns:

        ``None`` value

    Example:
        _redirect_edge_to_survivor(merge_tx, {"direction": "out", "from_uid": "uid-linye-duplicate", "other_uid": "uid-old-key", "relation": "OWNS", "role": "持有", "description": "林越保管旧钥匙", "world_id": "W0"}, "uid-linye-01")"""
    direction = edge.get("direction", "out")
    old_from = edge["from_uid"]
    old_to = edge["other_uid"]

    # Determine correct source/target based on direction
    if direction == "out":
        new_from = survivor_uid
        new_to = edge["other_uid"]
    else:  # "in" — external entity → our entity
        new_from = edge["other_uid"]
        new_to = survivor_uid

    # Check if a similar edge already exists from survivor (in the correct direction)
    existing = tx.run(
        """
        MATCH (n:Entity {uid: $from_uid})-[r]->(m:Entity {uid: $to_uid})
        WHERE type(r) = $rel AND r.world_id = $world_id AND r.is_valid = true
        RETURN r.uid AS uid
        """,
        from_uid=new_from, to_uid=new_to,
        rel=edge["relation"], world_id=edge.get("world_id", ""),
    )
    if existing.single():
        # Already exists, just invalidate old edge
        tx.run(
            "MATCH ()-[r]->() WHERE r.uid = $uid SET r.is_valid = false, r.story_until = 'merged'",
            uid=edge["uid"],
        )
        return

    # Validate relation type before using in f-string
    safe_rel = _validate_relation_type(edge.get("relation", "RELATED_TO"))

    # Create new edge with correct direction
    tx.run(
        f"""
        MATCH (a:Entity {{uid: $from_uid}}), (b:Entity {{uid: $to_uid}})
        CREATE (a)-[r:{safe_rel} {{
            uid: randomUUID(),
            role: $role,
            description: $desc,
            world_id: $world_id,
            story_from: $sf,
            story_until: $su,
            valid_from: $valid_from,
            is_valid: true,
            revealed_at: []
        }}]->(b)
        """,
        from_uid=new_from,
        to_uid=new_to,
        role=edge.get("role", ""),
        desc=edge.get("description", ""),
        world_id=edge.get("world_id", ""),
        sf=edge.get("story_from", 0),
        su=edge.get("story_until", ""),
        valid_from=edge.get("valid_from", ""),
    )
    # Invalidate old edge
    tx.run(
        "MATCH ()-[r]->() WHERE r.uid = $uid SET r.is_valid = false, r.story_until = 'merged'",
        uid=edge["uid"],
    )


def _regenerate_summary_for_merge(
    session: Session,
    llm,
    survivor,
    absorbed_entities: list,
    chapter_summary: str,
    changes: list,
    *,
    novel_id: str,
    embedder,
):
    """Generate and persist a merged entity summary via the model.

    Args:
        session: Open Neo4j session scoped by ``novel_id``; helper reads use this session without taking ownership of its lifetime.
        llm: Configured model client used to produce the merged survivor summary.
        survivor: Projected survivor entity; e.g. ``survivor=survivor``.
        absorbed_entities: Projected entities absorbed into the survivor; e.g. ``absorbed_entities=[]``.
        chapter_summary: Current chapter summary for context; e.g. ``chapter_summary="林越在雨夜找到旧钥匙，决定返回旧城。"``.
        changes: Mutable change-record collection; e.g. ``changes=[]``.
        novel_id: Novel that owns the survivor and absorbed entities; e.g. ``novel_id="tcjbf"``.
        embedder: Explicit embedding service used to refresh the survivor projection after summary regeneration.

    Returns:

        ``None`` value

    Example:
        _regenerate_summary_for_merge(graph_session, judgment_llm, survivor, absorbed_entities, "第12章林越在青石巷追问旧钥匙来历。", changes, novel_id="tcjbf", embedder=graph_embedder)"""
    from graphMemory.tools.read_tools import list_worlds as _list_worlds

    absorbed_summaries = [a.summary for a in absorbed_entities if a.summary]

    # Build world context
    try:
        worlds = _list_worlds(session, novel_id=novel_id)
        world_lines = []
        for w in worlds[:5]:
            world_lines.append(
                f"  {w['world_id']}({w.get('label','')}): {w.get('description','')[:100]}"
            )
        world_context = "\n".join(world_lines) if world_lines else ""
    except Exception:
        world_context = ""

    prompt = build_post_merge_summary_prompt(
        name=survivor.name,
        entity_type=survivor.type,
        survivor_summary=survivor.summary,
        absorbed_summaries=absorbed_summaries,
        world_context=world_context,
        chapter_summary=chapter_summary,
    )

    try:
        data = invoke_and_parse_json(llm, prompt)
        new_summary = (data.get("summary", "") or "").strip()
    except Exception as e:
        logger.warning("  Re-dedup summary generation failed: %s", e)
        # Fallback: concatenate summaries
        parts = [survivor.summary] if survivor.summary else []
        for a in absorbed_entities:
            if a.summary:
                parts.append(a.summary)
        new_summary = " | ".join(parts)

    if new_summary and new_summary != survivor.summary:
        try:
            session.run(
                "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) "
                "SET n.summary = $summary, n.updated_at = datetime()",
                uid=survivor.uid, novel_id=novel_id, summary=new_summary,
            )
            from graphMemory.models.change_records import EntitySummaryChanged
            changes.append(EntitySummaryChanged(
                uid=survivor.uid,
                name=survivor.name,
                old_summary=survivor.summary,
                new_summary=new_summary,
                novel_id=novel_id,
            ))
        except Exception as e:
            logger.warning("  Re-dedup summary write failed: %s", e)

    # Also update embedding
    try:
        new_embedding = embedder.embed(new_summary or survivor.summary)
        session.run(
            "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) SET n.embedding = $emb",
            uid=survivor.uid, novel_id=novel_id, emb=new_embedding,
        )
    except Exception as e:
        logger.debug("  Re-dedup embedding update skipped: %s", e)


# ── Phase 5: Delete absorbed entities ──


def _delete_absorbed(
    session: Session,
    absorbed_uids: list[str],
    changes: list,
    *,
    novel_id: str,
):
    """Delete absorbed entities after all migrations are complete.

    Args:
        session: Open Neo4j session scoped by ``novel_id``; helper reads use this session without taking ownership of its lifetime.
        absorbed_uids: Entity UIDs scheduled for deletion; e.g. ``absorbed_uids="林越"``.
        changes: Mutable change-record collection to append to; e.g. ``changes=[]``.
        novel_id: Novel that owns the entities; e.g. ``novel_id="tcjbf"``.

    Returns:

        ``None`` value

    Example:
        _delete_absorbed(graph_session, ["uid-linye-duplicate"], changes, novel_id="tcjbf")"""
    for uid in absorbed_uids:
        # Check if entity still exists (may have been deleted by a prior merge)
        exists = session.run(
            "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) "
            "RETURN n.name AS name",
            uid=uid,
            novel_id=novel_id,
        ).single()
        if not exists:
            continue

        name = exists["name"] or uid[:8]

        # Get surviving entity info for change record (any remaining edge)
        # DETACH DELETE removes the entity and all its remaining edges
        session.run(
            "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) DETACH DELETE n",
            uid=uid,
            novel_id=novel_id,
        )

        changes.append(EntityDeleted(
            uid=uid,
            name=name,
            merged_into_uid="",  # Filled by caller context
            novel_id=novel_id,
        ))
        logger.info("  Re-dedup: deleted absorbed entity %s (%s)", name, uid[:8])
