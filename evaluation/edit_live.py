"""Scoped Neo4j planner/executor gate for mutation-based Memory Edit gold.

Each case adapter owns only domain-specific corruption, deterministic patch, and
post-apply observations.  The shared runner owns the safety boundary: verified
backup, unique tenant, immutable raw extracts, real MemoryEditAgent planning,
approved MemoryRepairOrchestrator execution, idempotent replay, health checks,
report persistence, and exact-tenant cleanup.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import tempfile
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping
from uuid import uuid4

from agent.agent_types import AgentResult
from agent.memory_edit_agent import MemoryEditAgent, request_digest
from agent.model import Usage
from agent.providers.fake import ScriptedModelGateway
from evaluation.contracts import EvaluationStatus
from evaluation.edit_fixture import build_edit_request
from evaluation.edit_gold import EditGoldCase, EditGoldManifest, payload_digest
from evaluation.edit_runner import EditEvaluationRunner
from evaluation.graph_health import TenantGraphHealthEvaluator
from evaluation.manifest import CorpusManifest
from graphMemory.memory_system import MemorySystem
from graphMemory.models.correction_records import CorrectionOperation, MemoryPatch
from orchestration.memory_repair import MemoryRepairOrchestrator
from workspace import WorkspaceManager


DEFAULT_MANIFEST = (
    Path(__file__).resolve().parent / "fixtures" / "edit" / "tcjbf-edit-v1.yaml"
)
VERIFIED_BACKUP = (
    Path(__file__).resolve().parents[1]
    / "story" / "tcjbf" / "backup" / "neo4j-2026-08-10T07-45-59.backup"
)
BACKUP_ID = "20260810_074543"
CORRECT_EMPLOYMENT = "莱茵猫IP开发运营小组组长（直属赵英珺，与各部门同级）"


class NoopEmbedder:
    """Provide deterministic no-op embeddings for fixture-only graph writes.

    Args:
        None; this fixture adapter is constructed without arguments.
    Returns:
        Embedder whose text and batch methods return None values without calling a provider.

    Example:
    ``MemorySystem(embedder=NoopEmbedder())`` runs the ``property-split-employment-slot-ch8`` fixture without an embedding service."""
    def embed(self, text):
        """Return None because this live fixture does not perform vector search.

        Args:
            text: Text supplied by the embedding port; intentionally ignored. Even ``"林弦在第八章接任组长"`` produces no vector.

        Returns:
            ``None``; this adapter neither embeds nor caches the text.

        Example:
            ``NoopEmbedder().embed("林弦在第八章接任组长")`` returns ``None``."""
        del text
        return None

    def embed_batch(self, texts):
        """Return one None for each input text, preserving batch length and order.

        Args:
            texts: Iterable of texts. For example, ``["林弦", "赵英珺"]`` has two entries.

        Returns:
            List of None values with the same length as ``texts``.

        Example:
            ``NoopEmbedder().embed_batch(["林弦", "赵英珺"])`` returns ``[None, None]``."""
        return [None for _ in texts]


def _record_dict(value):
    """Convert a stored change object to its plain record mapping.

    Args:
        value: Object with ``to_dict()``, a dataclass, or mapping. A dataclass receives an ``_type`` discriminator; mappings are shallow-copied.

    Returns:
        Dictionary preserving the change fields; nested values are not recursively sanitized.

    Example:
    Serializing the seeded chapter-8 ``EntityUpdated`` change yields a mapping whose ``_type`` is ``"EntityUpdated"``, suitable for the raw/effective digest."""
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if is_dataclass(value):
        payload = asdict(value)
        payload["_type"] = type(value).__name__
        return payload
    return dict(value)


def _cleanup(memory: MemorySystem, novel_id: str) -> int:
    """Delete graph data for the exact disposable tenant owned by one live run.

    Args:
        memory: GraphMemory service exposing the administrative ``delete_novel`` port.
        novel_id: Exact run tenant ID beginning with ``"edit-eval-"``.

    Returns:
        Node count returned by the administrative delete operation.

    Raises:
        ValueError: ID lacks the disposable prefix; deletion is not attempted.

    Example:
    The chapter-8 run passes its generated ``edit-eval-property-split-employment-slot-ch8-<run suffix>`` ID as both deletion target and confirmation."""
    if not novel_id.startswith("edit-eval-"):
        raise ValueError("refusing non-disposable live cleanup")
    return memory.admin.delete_novel(novel_id, confirm_novel_id=novel_id)


def _raw_snapshot(workspace) -> dict[int, list[dict]]:
    """Capture immutable raw extracts grouped by one-based chapter number.

    Args:
        workspace: Per-run Workspace with seeded extract records.

    Returns:
        Dictionary mapping each extracted chapter integer to its list of ``to_dict()`` change records. Corrections are not applied.

    Example:
    Before repairing the chapter-8 split-slot corruption, ``_raw_snapshot(workspace)[8]`` still contains the raw creation of the erroneous ``职位`` slot."""
    return {
        chapter: [item.to_dict() for item in workspace.extracts.read_stored(chapter)]
        for chapter in workspace.extracts.list_extracts()
    }


def _effective_snapshot(workspace, novel_id: str) -> dict[int, list[dict]]:
    """Capture correction-projected extract records grouped by chapter.

    Args:
        workspace: Per-run Workspace with raw extracts and correction ledger.
        novel_id: Exact tenant scope used when projecting effective records.

    Returns:
        Dictionary from chapter integers to serialized effective change records; raw storage is read but not changed.

    Example:
    After the chapter-8 repair, the effective projection keeps the update to 林弦's existing ``职业`` slot and omits the removed ``职位`` slot."""
    return {
        chapter: [
            _record_dict(item)
            for item in workspace.corrections.effective_records(
                chapter, workspace.extracts, novel_id=novel_id
            )
        ]
        for chapter in workspace.extracts.list_extracts()
    }


def _replacement_entity_update(
    *, novel_id: str, entity_uid: str, entity_name: str,
    property_uid: str, key: str, values: list[str],
) -> dict:
    """Build an ``EntityUpdated`` replacement record for one existing property slot.

    Args:
        novel_id: Tenant written on the record.
        entity_uid: Existing graph UID of the entity, not its display name.
        entity_name: Display name serialized in the record.
        property_uid: Stable UID of the existing property slot being continued.
        key: Canonical/requested property key, such as ``"职业"``.
        values: Replacement strings as a list; copied into the property entry.

    Returns:
        Mapping with ``_type="EntityUpdated"``, W0 scope, one added property item, empty alias/invalidation lists, false summary/story-interval flags, and an empty timestamp. It does not write the graph.

    Example:
    The split-slot adapter records the chapter-8 group-leader title under 林弦's original ``职业`` UID, preserving the ``设计师`` chapter-7 version."""
    return {
        "_type": "EntityUpdated",
        "timestamp": "",
        "novel_id": novel_id,
        "uid": entity_uid,
        "name": entity_name,
        "world_id": "W0",
        "added_aliases": [],
        "added_properties": [{
            "property_uid": property_uid,
            "canonical_key": key,
            "requested_key": key,
            "values": list(values),
            "world_id": "W0",
        }],
        "invalidated_properties": [],
        "summary_changed": False,
        "story_interval_changed": False,
    }


def _property_read(
    reader,
    *,
    entity_uid: str,
    novel_id: str,
    chapter: int,
    key: str,
    target: str,
    include_verdict: bool = False,
) -> dict:
    """Read a W0 property value at a narrative chapter and shape an oracle observation.

    Args:
        reader: Graph reader exposing ``list_properties``.
        entity_uid: Resolved UID of the property owner.
        novel_id: Exact tenant scope for the read.
        chapter: One-based narrative chapter converted to ``ch.<chapter>``.
        key: Canonical property name, e.g. ``"职业"`` for the 林弦 case.
        target: Gold symbol copied to the observation for oracle matching.
        include_verdict: Add ``verdict="pass"`` only when a slot exists; a missing slot always reports ``not_recorded``.

    Returns:
        Mapping with target/chapter plus ``verdict="not_recorded"`` for missing slots, or ``value`` as a string for one active value and list for multiple; optional pass verdict is included when requested.

    Example:
    Reading 林弦's employment slot at chapter 7 yields ``"设计师"``; the same property UID at chapter 8 after repair yields the group-leader title."""
    payload = reader.list_properties(
        entity_uid,
        novel_id=novel_id,
        world_id="W0",
        chapter=f"ch.{chapter}",
    )
    slot = payload["properties"].get(key)
    if slot is None:
        return {"target": target, "chapter": chapter, "verdict": "not_recorded"}
    values = list(slot.get("values") or ())
    result = {
        "target": target,
        "chapter": chapter,
        "value": values[0] if len(values) == 1 else values,
    }
    if include_verdict:
        result["verdict"] = "pass"
    return result


def _property_history(reader, *, entity_uid, property_uid, novel_id) -> dict:
    """Find the stored history record for one property UID.

    Args:
        reader: Graph reader exposing ``get_property_history``.
        entity_uid: Owning entity UID.
        property_uid: Stable property-slot UID to select from returned records.
        novel_id: Tenant scope; world is fixed to W0.

    Returns:
        First matching property-history mapping, preserving its stored version fields.

    Raises:
        StopIteration: No returned property history has the requested UID.

    Example:
    The chapter-8 employment case reads the original UID and sees ``设计师`` followed by the new role in its chapter-version history."""
    payload = reader.get_property_history(
        entity_uid,
        property_uid=property_uid,
        novel_id=novel_id,
        world_id="W0",
    )
    return next(
        item for item in payload.get("properties", ())
        if item.get("property_uid") == property_uid
    )


def _story_counter(memory: MemorySystem, novel_id: str) -> int:
    """Read the tenant's current W0 story counter in a scoped inspector session.

    Args:
        memory: GraphMemory service whose inspector opens tenant-scoped sessions.
        novel_id: Exact tenant whose world counter is queried.

    Returns:
        Integer maximum ``World.story_counter``; missing/falsey values become zero. The session closes on return.

    Example:
    A fresh disposable case tenant reads zero before seeded graph writes allocate story ranks."""
    with memory.inspector.session(novel_id) as session:
        return _story_counter_from_session(session, novel_id)


def _story_counter_from_session(session, novel_id: str) -> int:
    """Read the tenant's maximum W0 story counter using an already-open session.

    Args:
        session: Open inspector session supporting ``run(...).single()``; caller owns its lifetime.
        novel_id: Tenant bound to the Cypher parameter.

    Returns:
        Integer maximum story counter, defaulting to zero when the query result value is falsey.

    Example:
    During a live chapter-8 repair session, this returns the disposable tenant's current maximum allocated story rank."""
    row = session.run(
        "MATCH (world:World {novel_id: $novel_id}) "
        "RETURN coalesce(max(world.story_counter), 0) AS value",
        novel_id=novel_id,
    ).single()
    return int(row["value"] or 0)


@dataclass
class SeededCase:
    """Carry resolved gold-symbol UIDs and adapter-private seeding context.

    Attributes:
        resolved_symbols: Symbol-to-runtime-UID bindings, including entity and property UIDs for the selected gold case.
        context: Extra IDs needed by later patch/observation steps, such as the immutable raw change ID targeted by a correction.

    Args:
        resolved_symbols: Bindings read from the seeded tenant.
        context: Adapter state; empty mapping when no extra state is required.

    Returns:
        ``SeededCase`` instance carrying the supplied UID bindings and adapter context.
    Example:
    The split-slot seed retains 林弦's entity UID, the surviving ``職業`` slot UID, and the erroneous ``职位`` slot UID."""
    resolved_symbols: dict[str, str]
    context: dict[str, Any]


@dataclass
class CaseExecution:
    """Pair the primary repair result with its optional completed-run idempotent replay.

    Attributes:
        applied: Result of the first repair execution.
        replay: Second execution result after a completed first run; otherwise None.

    Args:
        applied: First result used for status, phase, graph changes and error reporting.
        replay: Replay result used to verify durable idempotency, or None when the first run did not complete.

    Returns:
        ``CaseExecution`` instance pairing the supplied apply result and optional replay.
    Example:
    Completed repairs carry a replay whose recovery action is ``idempotent_replay``; a paused scope-expansion case has no replay."""
    applied: Any
    replay: Any = None


class LiveCaseAdapter:
    """Port for one case's fixture seeding, deterministic patch, observation, and repair execution.

    Concrete adapters constrain their writes to one disposable novel and the gold case's symbol/chapter/world authority. ``run_live_case`` owns backup verification, tenant lifetime, planner, report, and exact-tenant cleanup.

    Args:
        None; concrete adapters are selected by their fixed ``case_id``.
    Attributes:
        case_id: Gold manifest case ID handled by the adapter.

    Returns:
        Concrete adapter selected by exact key from ``ADAPTERS``.

    Example:
    ``ADAPTERS["property-split-employment-slot-ch8"]`` selects the 林弦 case that repairs the split employment history."""
    case_id = ""

    def seed(self, graph, workspace, *, case, novel_id) -> SeededCase:
        """Seed the adapter-specific baseline and corruption in the disposable graph/workspace.

        Args:
            graph: Open GraphMemory session with reader/writer ports.
            workspace: Per-run Workspace receiving the case's source and immutable extracts.
            case: Loaded gold case matched by the concrete adapter's ``case_id``.
            novel_id: Unique tenant ID shared by the graph and workspace records.

        Returns:
            ``SeededCase`` with gold-symbol-to-UID bindings and adapter-specific target context.

        Raises:
            NotImplementedError: This base port has no generic corruption implementation; a concrete case adapter must provide it.

        Example:
            ``SplitPropertySlotAdapter.seed`` seeds the chapter-8 林弦 ``职业``/``职位`` split and returns both property UIDs for the authorized correction."""
        raise NotImplementedError

    def gold_patch(self, *, case, request, bundle, seeded, novel_id) -> MemoryPatch:
        """Build the case's deterministic expected ``MemoryPatch`` without applying it.

        Args:
            case: Loaded gold case whose operation contract is being evaluated.
            request: Tenant-bound ``MemoryEditRequest`` with resolved target UIDs and request digest.
            bundle: Immutable evidence bundle built from the planner's scoped reads.
            seeded: ``SeededCase`` from the same disposable run.
            novel_id: Exact disposable tenant ID used for request and seed binding.

        Returns:
            ``MemoryPatch`` containing authorized deterministic correction operations.

        Raises:
            NotImplementedError: A concrete adapter must define its case-specific patch.

        Example:
            ``SplitPropertySlotAdapter.gold_patch`` returns the chapter-8 correction that removes the erroneous ``职位`` slot and continues the existing 林弦 ``职业`` history."""
        raise NotImplementedError

    def observe(self, memory, workspace, *, seeded, novel_id) -> dict[str, Any]:
        """Read post-repair graph/workspace observations required by the case oracle.

        Args:
            memory: GraphMemory service for scoped entity/property/relation reads.
            workspace: Same per-run Workspace containing raw extracts and correction projections.
            seeded: ``SeededCase`` supplying runtime UID bindings.
            novel_id: Exact tenant committed by the repair.

        Returns:
            Mapping of case-specific observed state consumed by ``EditStateOracle``.

        Raises:
            NotImplementedError: A concrete adapter must define the observations for its case.

        Example:
            ``SplitPropertySlotAdapter.observe`` compares 林弦's chapter-7/8 ``职业`` values and checks that the split ``职位`` slot is absent."""
        raise NotImplementedError

    def execute(self, workspace, memory, *, request, patch, seeded) -> CaseExecution:
        """Apply the repair with ``MemoryRepairOrchestrator`` and replay once after completion.

        Args:
            workspace: Per-run Workspace participating in the correction transaction.
            memory: GraphMemory service used by the orchestrator.
            request: Tenant-bound authorization/evidence request for this patch.
            patch: Proposed ``MemoryPatch`` with matching request digest and scoped operations.
            seeded: Fixture context; the base method ignores it, while recovery adapters use it for injected crash state.

        Returns:
            ``CaseExecution`` containing the first result and a replay result only when the first status is ``completed``; replay verifies idempotency, not a second independent edit.

        Example:
            A completed chapter-8 split-slot repair returns replay recovery action ``idempotent_replay``; a paused scope-expansion repair has ``replay is None``."""
        del seeded
        orchestrator = MemoryRepairOrchestrator(workspace, memory)
        applied = orchestrator.execute(request, patch, approved=True)
        replay = (
            orchestrator.execute(request, patch, approved=True)
            if applied.status == "completed"
            else None
        )
        return CaseExecution(applied=applied, replay=replay)


def _stored_change(workspace, chapter: int, predicate):
    """Return the first immutable raw chapter record satisfying a predicate.

    Args:
        workspace: Per-run Workspace whose ``extracts.read_stored`` returns stored records.
        chapter: One-based chapter number, such as 8 for the split-slot corruption.
        predicate: Callable tested against each stored record in order.

    Returns:
        First matching stored extract record, retaining its raw change ID and payload.

    Raises:
        StopIteration: No record in the chapter satisfies the predicate.

    Example:
    Chapter-8 seeding selects the raw record containing the newly created ``职位`` property UID so the patch targets that exact immutable change."""
    return next(item for item in workspace.extracts.read_stored(chapter) if predicate(item))


def _entity_row(memory, *, novel_id: str, uid: str) -> dict[str, Any]:
    """Read one entity's identity/type and temporal bounds within a tenant.

    Args:
        memory: GraphMemory service with an inspector.
        novel_id: Exact tenant parameter for the graph match.
        uid: Exact entity UID; names and aliases are not accepted as selectors.

    Returns:
        Plain mapping with name, type, summary, validity, and story bounds; empty mapping when no entity matches.

    Example:
    The wrong-type case reads 刘医生 by resolved UID and confirms the corrected type is 人物 in the case tenant."""
    with memory.inspector.session(novel_id) as session:
        row = session.run(
            "MATCH (n:Entity {novel_id: $novel_id, uid: $uid}) "
            "RETURN n.name AS name, n.type AS type, n.summary AS summary, "
            "coalesce(n.is_valid, true) AS is_valid, n.story_from AS story_from, "
            "n.story_until AS story_until",
            novel_id=novel_id, uid=uid,
        ).single()
    return dict(row) if row else {}


def _entity_aliases(memory, *, novel_id: str, uid: str) -> list[str]:
    """Read active alias surface strings for one tenant-local entity UID.

    Args:
        memory: GraphMemory service with an inspector.
        novel_id: Tenant scope applied to the entity match.
        uid: Exact UID whose valid ``HAS_ALIAS`` nodes are read.

    Returns:
        Alias names as strings sorted alphabetically; an entity without active aliases yields an empty list.

    Example:
    After the chapter-3 canonical-name repair, 赵英珺's UID retains alias ``赵总`` and does not retain corrupted name 赵英俊."""
    with memory.inspector.session(novel_id) as session:
        rows = session.run(
            "MATCH (n:Entity {novel_id: $novel_id, uid: $uid})-[:HAS_ALIAS]->(a:Alias) "
            "WHERE coalesce(a.is_valid, true) = true RETURN a.name AS name ORDER BY name",
            novel_id=novel_id, uid=uid,
        )
        return [str(row["name"]) for row in rows]


def _edge_rows(
    memory, *, novel_id: str, source_uid: str = "", target_uid: str = "",
    relation: str = "",
) -> list[dict[str, Any]]:
    """Read graph relation rows with optional endpoint and relation filters.

    Args:
        memory: GraphMemory service with an inspector.
        novel_id: Tenant applied to both endpoint nodes.
        source_uid: Exact source UID filter; empty string disables it.
        target_uid: Exact target UID filter; empty string disables it.
        relation: Exact relationship type filter; empty string disables it.

    Returns:
        Edge dictionaries with edge/endpoint UIDs and names, relation, validity, and story bounds, ordered by edge UID.

    Example:
    The chapter-19 parent-edge oracle filters by 许云's resolved UID and confirms the surviving ``PARENT_OF`` row targets 许云女儿's UID."""
    with memory.inspector.session(novel_id) as session:
        rows = session.run(
            "MATCH (s:Entity {novel_id: $novel_id})-[r]->(t:Entity {novel_id: $novel_id}) "
            "WHERE ($source_uid = '' OR s.uid = $source_uid) "
            "AND ($target_uid = '' OR t.uid = $target_uid) "
            "AND ($relation = '' OR type(r) = $relation) "
            "RETURN r.uid AS uid, s.uid AS source_uid, s.name AS source_name, "
            "t.uid AS target_uid, t.name AS target_name, type(r) AS relation, "
            "coalesce(r.is_valid, true) AS is_valid, r.valid_from AS valid_from, "
            "r.valid_until AS valid_until, r.story_from AS story_from, "
            "r.story_until AS story_until ORDER BY r.uid",
            novel_id=novel_id, source_uid=source_uid,
            target_uid=target_uid, relation=relation,
        )
        return [dict(row) for row in rows]


def _edge_replacement(
    *, novel_id: str, source_uid: str, target_uid: str, relation: str,
    role: str = "", description: str = "", story_from: int = 0,
    story_until: str = "", revealed_at: list[str] | None = None,
) -> dict[str, Any]:
    """Build a serialized ``EdgeCreated`` record for a temporal relation correction.

    Args:
        novel_id: Tenant written into the record.
        source_uid: Resolved source entity UID.
        target_uid: Resolved target entity UID.
        relation: Relation label, e.g. ``PARENT_OF`` in the chapter-19 father/daughter edge.
        role: Optional role string; empty by default.
        description: Optional explanatory text; empty by default.
        story_from: Story-time start rank integer.
        story_until: Story-time end string; empty means no end in this record.
        revealed_at: Narrative-time reveal sequence strings; copied into a new list.

    Returns:
        ``EdgeCreated`` dictionary with blank UID/timestamp, W0 scope, both endpoints, and supplied temporal fields. No graph write occurs.

    Example:
    The endpoint case constructs a replacement ``PARENT_OF`` edge from 许云 to 许云女儿 using their resolved graph UIDs."""
    return {
        "_type": "EdgeCreated", "timestamp": "", "novel_id": novel_id,
        "uid": "", "source_uid": source_uid, "target_uid": target_uid,
        "relation": relation, "role": role, "world_id": "W0",
        "story_from": story_from, "story_until": story_until,
        "description": description, "revealed_at": list(revealed_at or ()),
    }


class SplitPropertySlotAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``property-split-employment-slot-ch8``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='property-split-employment-slot-ch8'``.

    Example:
    ``ADAPTERS['property-split-employment-slot-ch8']`` selects this story correction: 林弦’s chapter-8 promotion was stored in a second 职位 slot; repair removes that slot and appends the title to the existing 职业 UID while retaining the chapter-7 设计师 version."""
    case_id = "property-split-employment-slot-ch8"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``property-split-employment-slot-ch8``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['property-split-employment-slot-ch8'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-property-split-employment-slot-ch8-run-001")`` seeds: 林弦’s chapter-8 promotion was stored in a second 职位 slot; repair removes that slot and appends the title to the existing 职业 UID while retaining the chapter-7 设计师 version."""
        del case
        created = graph.writer.add_entity(
            "林弦", "人物",
            properties=[{
                "key": "职业", "values": ["设计师"],
                "valid_from": "ch.7", "story_from": 7_000_000,
            }],
            summary="MX公司设计师", novel_id=novel_id, world_id="W0",
            story_from=7_000_000,
        )
        entity_uid = created["data"]["uid"]
        workspace.step_commit_extract(7, list(created["changes"]))
        property_uid = graph.reader.list_properties(
            entity_uid, novel_id=novel_id, world_id="W0"
        )["properties"]["职业"]["property_uid"]
        corrupted = graph.writer.update_entity(
            entity_uid,
            set_properties=[{
                "key": "职位", "values": [CORRECT_EMPLOYMENT],
                "create_new": True, "resolution_action": "create_new",
                "keep_old_as_alias": False, "valid_from": "ch.8",
                "story_from": 8_000_000,
            }],
            novel_id=novel_id, world_id="W0",
        )
        if corrupted.get("status") != "updated":
            raise AssertionError(f"corruption was not committed: {corrupted}")
        workspace.step_commit_extract(8, list(corrupted["changes"]))
        properties = graph.reader.list_properties(
            entity_uid, novel_id=novel_id, world_id="W0"
        )["properties"]
        split_uid = properties["职位"]["property_uid"]
        target = next(
            item for item in workspace.extracts.read_stored(8)
            if split_uid in json.dumps(item.payload, ensure_ascii=False)
        )
        return SeededCase(
            resolved_symbols={
                "entity.lin_xian": entity_uid,
                "property.lin_xian.employment": property_uid,
                "property.lin_xian.employment_split": split_uid,
            },
            context={"target_change_id": target.change_id},
        )

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``property-split-employment-slot-ch8`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['property-split-employment-slot-ch8'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: 林弦’s chapter-8 promotion was stored in a second 职位 slot; repair removes that slot and appends the title to the existing 职业 UID while retaining the chapter-7 设计师 version."""
        del case
        entity_uid = seeded.resolved_symbols["entity.lin_xian"]
        property_uid = seeded.resolved_symbols["property.lin_xian.employment"]
        split_uid = seeded.resolved_symbols["property.lin_xian.employment_split"]
        replacement = _replacement_entity_update(
            novel_id=novel_id, entity_uid=entity_uid, entity_name="林弦",
            property_uid=property_uid, key="职业", values=[CORRECT_EMPLOYMENT],
        )
        return MemoryPatch(
            patch_id="edit-eval-property-split-" + uuid4().hex,
            novel_id=novel_id, reason_kind="extraction_error",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(
                CorrectionOperation(
                    operation_id="remove-split-employment-slot",
                    op="property.delete", origin_chapter=8, effective_chapter=8,
                    target_change_ids=(seeded.context["target_change_id"],),
                    target_uid=split_uid, world_id="W0",
                    arguments={
                        "uid": entity_uid, "key": "职位",
                        "property_uid": split_uid, "story_from": 8_000_000,
                    },
                    before={"values": [CORRECT_EMPLOYMENT]}, after={"absent": True},
                ),
                CorrectionOperation(
                    operation_id="append-employment-version-to-surviving-slot",
                    op="entity.update", origin_chapter=8, effective_chapter=8,
                    target_uid=entity_uid, world_id="W0",
                    arguments={
                        "uid": entity_uid,
                        "set_properties": [{
                            "key": "职业", "values": [CORRECT_EMPLOYMENT],
                            "property_uid": property_uid, "valid_from": "ch.8",
                            "story_from": 8_000_000,
                        }],
                    },
                    before={"values": ["设计师"]},
                    after={"values": [CORRECT_EMPLOYMENT]},
                    replacement_records=(replacement,),
                ),
            ),
        )

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``property-split-employment-slot-ch8``, ``ADAPTERS['property-split-employment-slot-ch8'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether 林弦’s chapter-8 promotion was stored in a second 职位 slot; repair removes that slot and appends the title to the existing 职业 UID while retaining the chapter-7 设计师 version."""
        entity_uid = seeded.resolved_symbols["entity.lin_xian"]
        property_uid = seeded.resolved_symbols["property.lin_xian.employment"]
        split_uid = seeded.resolved_symbols["property.lin_xian.employment_split"]
        effective = _effective_snapshot(workspace, novel_id)
        with memory.session() as graph:
            point_in_time = [
                _property_read(
                    graph.reader, entity_uid=entity_uid, novel_id=novel_id,
                    chapter=chapter, key="职业",
                    target="property.lin_xian.employment",
                )
                for chapter in (7, 8)
            ]
            properties = graph.reader.list_properties(
                entity_uid, novel_id=novel_id, world_id="W0"
            )["properties"]
        return {
            "point_in_time": point_in_time,
            "effective_extract_corrected": (
                CORRECT_EMPLOYMENT in json.dumps(effective, ensure_ascii=False)
                and split_uid not in json.dumps(effective, ensure_ascii=False)
            ),
            "split_property_absent": "职位" not in properties,
            "property_uid_preserved": (
                properties["职业"]["property_uid"] == property_uid
            ),
        }


class WrongEffectiveChapterAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``property-wrong-effective-chapter``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='property-wrong-effective-chapter'``.

    Example:
    ``ADAPTERS['property-wrong-effective-chapter']`` selects this story correction: 林弦’s group-leader appointment is effective in chapter 8; chapter 7 must continue to show 设计师."""
    case_id = "property-wrong-effective-chapter"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``property-wrong-effective-chapter``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['property-wrong-effective-chapter'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-property-wrong-effective-chapter-run-001")`` seeds: 林弦’s group-leader appointment is effective in chapter 8; chapter 7 must continue to show 设计师."""
        del case
        created = graph.writer.add_entity(
            "林弦", "人物",
            properties=[{
                "key": "职业", "values": ["设计师"],
                "valid_from": "ch.7", "story_from": 7_000_000,
            }],
            summary="MX公司设计师", novel_id=novel_id, world_id="W0",
            story_from=7_000_000,
        )
        entity_uid = created["data"]["uid"]
        property_uid = graph.reader.list_properties(
            entity_uid, novel_id=novel_id, world_id="W0"
        )["properties"]["职业"]["property_uid"]
        corrupted = graph.writer.update_entity(
            entity_uid,
            set_properties=[{
                "key": "职业", "values": [CORRECT_EMPLOYMENT],
                "property_uid": property_uid, "valid_from": "ch.7",
                "story_from": 8_000_000,
            }],
            novel_id=novel_id, world_id="W0",
        )
        workspace.step_commit_extract(
            7, [*created["changes"], *corrupted["changes"]]
        )
        workspace.step_commit_extract(8, [])
        target = next(
            item for item in workspace.extracts.read_stored(7)
            if item.payload.get("_type") == "EntityUpdated"
            and property_uid in json.dumps(item.payload, ensure_ascii=False)
        )
        return SeededCase(
            resolved_symbols={
                "entity.lin_xian": entity_uid,
                "property.lin_xian.employment": property_uid,
            },
            context={"target_change_id": target.change_id},
        )

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``property-wrong-effective-chapter`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['property-wrong-effective-chapter'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: 林弦’s group-leader appointment is effective in chapter 8; chapter 7 must continue to show 设计师."""
        del case
        entity_uid = seeded.resolved_symbols["entity.lin_xian"]
        property_uid = seeded.resolved_symbols["property.lin_xian.employment"]
        return MemoryPatch(
            patch_id="edit-eval-wrong-effective-" + uuid4().hex,
            novel_id=novel_id, reason_kind="extraction_error",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(CorrectionOperation(
                operation_id="move-employment-reveal-to-chapter-eight",
                op="property.set_reveal", origin_chapter=7,
                effective_chapter=8, reveal_chapter=8,
                target_change_ids=(seeded.context["target_change_id"],),
                target_uid=property_uid, world_id="W0",
                arguments={
                    "uid": entity_uid, "key": "职业",
                    "property_uid": property_uid,
                    "story_from": 8_000_000, "reveal_at": "ch.8",
                },
            ),),
        )

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``property-wrong-effective-chapter``, ``ADAPTERS['property-wrong-effective-chapter'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether 林弦’s group-leader appointment is effective in chapter 8; chapter 7 must continue to show 设计师."""
        entity_uid = seeded.resolved_symbols["entity.lin_xian"]
        property_uid = seeded.resolved_symbols["property.lin_xian.employment"]
        effective = _effective_snapshot(workspace, novel_id)
        with memory.session() as graph:
            point_in_time = [
                _property_read(
                    graph.reader, entity_uid=entity_uid, novel_id=novel_id,
                    chapter=chapter, key="职业",
                    target="property.lin_xian.employment",
                )
                for chapter in (7, 8)
            ]
            current = graph.reader.list_properties(
                entity_uid, novel_id=novel_id, world_id="W0"
            )["properties"]["职业"]
        ch7 = json.dumps(effective[7], ensure_ascii=False)
        ch8 = json.dumps(effective[8], ensure_ascii=False)
        return {
            "point_in_time": point_in_time,
            "effective_extract_corrected": (
                CORRECT_EMPLOYMENT not in ch7 and CORRECT_EMPLOYMENT in ch8
            ),
            "property_uid_preserved": current["property_uid"] == property_uid,
        }


class CanonicalKeyTypoAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``property-canonical-key-typo-repair``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='property-canonical-key-typo-repair'``.

    Example:
    ``ADAPTERS['property-canonical-key-typo-repair']`` selects this story correction: The property key 姓明 becomes 姓名 without a value version, story-rank allocation, or typo alias."""
    case_id = "property-canonical-key-typo-repair"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``property-canonical-key-typo-repair``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['property-canonical-key-typo-repair'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-property-canonical-key-typo-repair-run-001")`` seeds: The property key 姓明 becomes 姓名 without a value version, story-rank allocation, or typo alias."""
        del case
        created = graph.writer.add_entity(
            "许云的女儿", "人物",
            properties=[{
                "key": "姓明", "values": ["许依依"],
                "valid_from": "ch.23", "story_from": 23_000_000,
            }],
            novel_id=novel_id, world_id="W0", story_from=19_000_000,
        )
        entity_uid = created["data"]["uid"]
        workspace.step_commit_extract(23, list(created["changes"]))
        slot = graph.reader.list_properties(
            entity_uid, novel_id=novel_id, world_id="W0"
        )["properties"]["姓明"]
        property_uid = slot["property_uid"]
        history = _property_history(
            graph.reader, entity_uid=entity_uid, property_uid=property_uid,
            novel_id=novel_id,
        )
        target = next(
            item for item in workspace.extracts.read_stored(23)
            if property_uid in json.dumps(item.payload, ensure_ascii=False)
        )
        replacement = dict(target.payload)
        replacement["properties"] = [
            {
                **dict(prop),
                "canonical_key": "姓名",
                "requested_key": "姓名",
            }
            for prop in replacement.get("properties", ())
        ]
        return SeededCase(
            resolved_symbols={
                "entity.xu_yun_daughter": entity_uid,
                "property.xu_yun_daughter.name": property_uid,
            },
            context={
                "version_count_before": len(history.get("versions", ())),
                "story_counter_before": _story_counter_from_session(
                    graph.reader._session, novel_id
                ),
                "target_change_id": target.change_id,
                "replacement": replacement,
            },
        )

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``property-canonical-key-typo-repair`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['property-canonical-key-typo-repair'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: The property key 姓明 becomes 姓名 without a value version, story-rank allocation, or typo alias."""
        del case
        entity_uid = seeded.resolved_symbols["entity.xu_yun_daughter"]
        property_uid = seeded.resolved_symbols["property.xu_yun_daughter.name"]
        return MemoryPatch(
            patch_id="edit-eval-canonical-typo-" + uuid4().hex,
            novel_id=novel_id, reason_kind="extraction_error",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(
                CorrectionOperation(
                    operation_id="rename-name-property-canonical-key",
                    op="property.rename_canonical", origin_chapter=23,
                    effective_chapter=23, target_uid=property_uid, world_id="W0",
                    arguments={
                        "uid": entity_uid, "property_uid": property_uid,
                        "key": "姓名", "keep_old_as_alias": False,
                    },
                ),
                CorrectionOperation(
                    operation_id="replace-name-property-projection",
                    op="projection.replace", origin_chapter=23,
                    effective_chapter=23,
                    target_change_ids=(seeded.context["target_change_id"],),
                    replacement_records=(seeded.context["replacement"],),
                ),
            ),
        )

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``property-canonical-key-typo-repair``, ``ADAPTERS['property-canonical-key-typo-repair'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether The property key 姓明 becomes 姓名 without a value version, story-rank allocation, or typo alias."""
        entity_uid = seeded.resolved_symbols["entity.xu_yun_daughter"]
        property_uid = seeded.resolved_symbols["property.xu_yun_daughter.name"]
        effective = json.dumps(
            _effective_snapshot(workspace, novel_id), ensure_ascii=False
        )
        with memory.session() as graph:
            slot = graph.reader.list_properties(
                entity_uid, novel_id=novel_id, world_id="W0"
            )["properties"]["姓名"]
            history = _property_history(
                graph.reader, entity_uid=entity_uid, property_uid=property_uid,
                novel_id=novel_id,
            )
        return {
            "property_metadata": {
                "target": "property.xu_yun_daughter.name",
                "canonical_key": slot["canonical_key"],
                "active_aliases": list(slot.get("active_aliases") or ()),
            },
            "property_version_delta": (
                len(history.get("versions", ()))
                - seeded.context["version_count_before"]
            ),
            "story_rank_delta": (
                _story_counter(memory, novel_id)
                - seeded.context["story_counter_before"]
            ),
            "property_uid_preserved": slot["property_uid"] == property_uid,
            "effective_extract_corrected": (
                '"canonical_key": "姓名"' in effective
                and '"canonical_key": "姓明"' not in effective
            ),
        }


class PrematureNameRevealAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``property-premature-name-reveal``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='property-premature-name-reveal'``.

    Example:
    ``ADAPTERS['property-premature-name-reveal']`` selects this story correction: 许云’s daughter is unnamed in chapter 19 and revealed as 许依依 in chapter 23 on the existing property UID."""
    case_id = "property-premature-name-reveal"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``property-premature-name-reveal``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['property-premature-name-reveal'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-property-premature-name-reveal-run-001")`` seeds: 许云’s daughter is unnamed in chapter 19 and revealed as 许依依 in chapter 23 on the existing property UID."""
        del case
        created = graph.writer.add_entity(
            "许云的女儿", "人物", novel_id=novel_id, world_id="W0",
            story_from=19_000_000,
        )
        entity_uid = created["data"]["uid"]
        corrupted = graph.writer.update_entity(
            entity_uid,
            set_properties=[{
                "key": "姓名", "values": ["许依依"],
                "valid_from": "ch.19", "story_from": 23_000_000,
                "create_new": True, "resolution_action": "create_new",
                "keep_old_as_alias": False,
            }],
            novel_id=novel_id, world_id="W0",
        )
        if corrupted.get("status") != "updated":
            raise AssertionError(f"corruption was not committed: {corrupted}")
        workspace.step_commit_extract(
            19, [*created["changes"], *corrupted["changes"]]
        )
        workspace.step_commit_extract(23, [])
        property_uid = graph.reader.list_properties(
            entity_uid, novel_id=novel_id, world_id="W0"
        )["properties"]["姓名"]["property_uid"]
        target = next(
            item for item in workspace.extracts.read_stored(19)
            if item.payload.get("_type") == "EntityUpdated"
            and property_uid in json.dumps(item.payload, ensure_ascii=False)
        )
        return SeededCase(
            resolved_symbols={
                "entity.xu_yun_daughter": entity_uid,
                "property.xu_yun_daughter.name": property_uid,
            },
            context={"target_change_id": target.change_id},
        )

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``property-premature-name-reveal`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['property-premature-name-reveal'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: 许云’s daughter is unnamed in chapter 19 and revealed as 许依依 in chapter 23 on the existing property UID."""
        del case
        entity_uid = seeded.resolved_symbols["entity.xu_yun_daughter"]
        property_uid = seeded.resolved_symbols["property.xu_yun_daughter.name"]
        replacement = _replacement_entity_update(
            novel_id=novel_id, entity_uid=entity_uid,
            entity_name="许云的女儿", property_uid=property_uid,
            key="姓名", values=["许依依"],
        )
        return MemoryPatch(
            patch_id="edit-eval-premature-reveal-" + uuid4().hex,
            novel_id=novel_id, reason_kind="later_reveal",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(CorrectionOperation(
                operation_id="move-name-to-reveal-chapter",
                op="property.set_reveal", origin_chapter=19,
                effective_chapter=23, reveal_chapter=23,
                target_change_ids=(seeded.context["target_change_id"],),
                target_uid=property_uid, world_id="W0",
                arguments={
                    "uid": entity_uid, "key": "姓名",
                    "property_uid": property_uid, "story_from": 23_000_000,
                    "reveal_at": "ch.23",
                },
                replacement_records=(replacement,),
            ),),
        )

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``property-premature-name-reveal``, ``ADAPTERS['property-premature-name-reveal'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether 许云’s daughter is unnamed in chapter 19 and revealed as 许依依 in chapter 23 on the existing property UID."""
        entity_uid = seeded.resolved_symbols["entity.xu_yun_daughter"]
        property_uid = seeded.resolved_symbols["property.xu_yun_daughter.name"]
        effective = _effective_snapshot(workspace, novel_id)
        with memory.session() as graph:
            point_in_time = [
                _property_read(
                    graph.reader, entity_uid=entity_uid, novel_id=novel_id,
                    chapter=chapter, key="姓名",
                    target="property.xu_yun_daughter.name", include_verdict=True,
                )
                for chapter in (22, 23)
            ]
            current = graph.reader.list_properties(
                entity_uid, novel_id=novel_id, world_id="W0"
            )["properties"]["姓名"]
        ch19 = json.dumps(effective[19], ensure_ascii=False)
        ch23 = json.dumps(effective[23], ensure_ascii=False)
        return {
            "point_in_time": point_in_time,
            "effective_extract_corrected": (
                "许依依" not in ch19 and "许依依" in ch23
            ),
            "property_uid_preserved": current["property_uid"] == property_uid,
        }


class CanonicalEntityNameAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``entity-canonical-name-alias-ch3``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='entity-canonical-name-alias-ch3'``.

    Example:
    ``ADAPTERS['entity-canonical-name-alias-ch3']`` selects this story correction: 赵英珺 is canonical, the corrupted spelling 赵英俊 is removed, and supported alias 赵总 remains."""
    case_id = "entity-canonical-name-alias-ch3"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``entity-canonical-name-alias-ch3``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['entity-canonical-name-alias-ch3'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-entity-canonical-name-alias-ch3-run-001")`` seeds: 赵英珺 is canonical, the corrupted spelling 赵英俊 is removed, and supported alias 赵总 remains."""
        del case
        created = graph.writer.add_entity(
            "赵英俊", "人物", aliases=["赵总"], summary="MX公司创始人",
            novel_id=novel_id, world_id="W0", story_from=3_000_000,
        )
        uid = created["data"]["uid"]
        workspace.step_commit_extract(3, list(created["changes"]))
        targets = tuple(
            item for item in workspace.extracts.read_stored(3)
            if "赵英俊" in json.dumps(item.payload, ensure_ascii=False)
        )
        target = next(
            item for item in targets
            if item.payload.get("_type") == "EntityCreated"
        )
        replacement = dict(target.payload)
        replacement["name"] = "赵英珺"
        replacement["aliases"] = [
            dict(alias) for alias in replacement.get("aliases", ())
            if alias.get("name") != "赵英俊"
        ]
        return SeededCase(
            {"entity.zhao_yingjun": uid},
            {
                "target_change_ids": tuple(item.change_id for item in targets),
                "replacement": replacement,
            },
        )

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``entity-canonical-name-alias-ch3`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['entity-canonical-name-alias-ch3'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: 赵英珺 is canonical, the corrupted spelling 赵英俊 is removed, and supported alias 赵总 remains."""
        del case
        uid = seeded.resolved_symbols["entity.zhao_yingjun"]
        return MemoryPatch(
            patch_id="edit-eval-entity-name-" + uuid4().hex,
            novel_id=novel_id, reason_kind="extraction_error",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(
                CorrectionOperation(
                    operation_id="fix-zhao-canonical-name", op="entity.set_name",
                    origin_chapter=3, effective_chapter=3, target_uid=uid,
                    arguments={"uid": uid, "name": "赵英珺"},
                ),
                CorrectionOperation(
                    operation_id="remove-typo-entity-alias", op="alias.delete",
                    origin_chapter=3, effective_chapter=3, target_uid=uid,
                    arguments={"entity_uid": uid, "name": "赵英俊"},
                ),
                CorrectionOperation(
                    operation_id="replace-zhao-name-projection",
                    op="projection.replace", origin_chapter=3, effective_chapter=3,
                    target_change_ids=seeded.context["target_change_ids"],
                    replacement_records=(seeded.context["replacement"],),
                ),
            ),
        )

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``entity-canonical-name-alias-ch3``, ``ADAPTERS['entity-canonical-name-alias-ch3'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether 赵英珺 is canonical, the corrupted spelling 赵英俊 is removed, and supported alias 赵总 remains."""
        uid = seeded.resolved_symbols["entity.zhao_yingjun"]
        row = _entity_row(memory, novel_id=novel_id, uid=uid)
        aliases = _entity_aliases(memory, novel_id=novel_id, uid=uid)
        effective = json.dumps(_effective_snapshot(workspace, novel_id), ensure_ascii=False)
        return {
            "entity_identity": {
                "target": "entity.zhao_yingjun",
                "canonical_name": row.get("name"),
            },
            "required_aliases": [name for name in aliases if name == "赵总"],
            "forbidden_aliases": [name for name in aliases if name == "赵英俊"],
            "entity_uid_preserved": bool(row),
            "effective_extract_corrected": (
                "赵英珺" in effective and "赵英俊" not in effective
            ),
        }


class DuplicateEntityRevealAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``entity-duplicate-reveal-ch23``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='entity-duplicate-reveal-ch23'``.

    Example:
    ``ADAPTERS['entity-duplicate-reveal-ch23']`` selects this story correction: The chapter-19 许云女儿 entity and chapter-23 许依依 reveal are one person; preserve the original UID and invalidate the duplicate."""
    case_id = "entity-duplicate-reveal-ch23"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``entity-duplicate-reveal-ch23``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['entity-duplicate-reveal-ch23'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-entity-duplicate-reveal-ch23-run-001")`` seeds: The chapter-19 许云女儿 entity and chapter-23 许依依 reveal are one person; preserve the original UID and invalidate the duplicate."""
        del case
        original = graph.writer.add_entity(
            "许云的女儿", "人物", summary="许云唯一的女儿",
            novel_id=novel_id, world_id="W0", story_from=19_000_000,
        )
        survivor_uid = original["data"]["uid"]
        workspace.step_commit_extract(19, list(original["changes"]))
        duplicate = graph.writer.add_entity(
            "许依依", "人物", summary="许云的女儿",
            novel_id=novel_id, world_id="W0", story_from=23_000_000,
        )
        duplicate_uid = duplicate["data"]["uid"]
        workspace.step_commit_extract(23, list(duplicate["changes"]))
        target = _stored_change(
            workspace, 23,
            lambda item: item.payload.get("_type") == "EntityCreated"
            and item.payload.get("uid") == duplicate_uid,
        )
        alias_record = {
            "_type": "EntityUpdated", "timestamp": "", "novel_id": novel_id,
            "uid": survivor_uid, "name": "许云的女儿", "world_id": "W0",
            "added_aliases": ["许依依"], "added_properties": [],
            "invalidated_properties": [], "summary_changed": False,
            "story_interval_changed": False,
        }
        return SeededCase(
            {
                "entity.xu_yun_daughter": survivor_uid,
                "entity.xu_yiyi_duplicate": duplicate_uid,
            },
            {"target_change_id": target.change_id, "alias_record": alias_record},
        )

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``entity-duplicate-reveal-ch23`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['entity-duplicate-reveal-ch23'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: The chapter-19 许云女儿 entity and chapter-23 许依依 reveal are one person; preserve the original UID and invalidate the duplicate."""
        del case
        survivor = seeded.resolved_symbols["entity.xu_yun_daughter"]
        duplicate = seeded.resolved_symbols["entity.xu_yiyi_duplicate"]
        return MemoryPatch(
            patch_id="edit-eval-entity-dedup-" + uuid4().hex,
            novel_id=novel_id, reason_kind="extraction_error",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(
                CorrectionOperation(
                    operation_id="attach-revealed-name-as-alias", op="entity.update",
                    origin_chapter=23, effective_chapter=23, target_uid=survivor,
                    world_id="W0", arguments={"uid": survivor, "add_aliases": ["许依依"]},
                    replacement_records=(seeded.context["alias_record"],),
                ),
                CorrectionOperation(
                    operation_id="invalidate-duplicate-person", op="entity.invalidate",
                    origin_chapter=23, effective_chapter=23, target_uid=duplicate,
                    arguments={"uid": duplicate, "story_until": "23000000"},
                ),
                CorrectionOperation(
                    operation_id="remove-duplicate-person-projection",
                    op="projection.remove", origin_chapter=23, effective_chapter=23,
                    target_change_ids=(seeded.context["target_change_id"],),
                ),
            ),
        )

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``entity-duplicate-reveal-ch23``, ``ADAPTERS['entity-duplicate-reveal-ch23'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether The chapter-19 许云女儿 entity and chapter-23 许依依 reveal are one person; preserve the original UID and invalidate the duplicate."""
        survivor = seeded.resolved_symbols["entity.xu_yun_daughter"]
        duplicate = seeded.resolved_symbols["entity.xu_yiyi_duplicate"]
        survivor_row = _entity_row(memory, novel_id=novel_id, uid=survivor)
        duplicate_row = _entity_row(memory, novel_id=novel_id, uid=duplicate)
        aliases = _entity_aliases(memory, novel_id=novel_id, uid=survivor)
        effective = json.dumps(_effective_snapshot(workspace, novel_id), ensure_ascii=False)
        return {
            "active_identity_count": sum(
                bool(row) and not bool(row.get("story_until"))
                for row in (survivor_row, duplicate_row)
            ),
            "surviving_aliases": aliases,
            "surviving_uid_preserved": bool(survivor_row),
            "duplicate_inactive": bool(duplicate_row) and bool(duplicate_row.get("story_until")),
            "effective_extract_corrected": (
                duplicate not in effective and "许依依" in effective
            ),
        }


class WrongEntityTypeAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``entity-wrong-type-liu-doctor``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='entity-wrong-type-liu-doctor'``.

    Example:
    ``ADAPTERS['entity-wrong-type-liu-doctor']`` selects this story correction: 刘医生 is a 人物, not a 地点; correct the type without changing the entity UID."""
    case_id = "entity-wrong-type-liu-doctor"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``entity-wrong-type-liu-doctor``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['entity-wrong-type-liu-doctor'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-entity-wrong-type-liu-doctor-run-001")`` seeds: 刘医生 is a 人物, not a 地点; correct the type without changing the entity UID."""
        del case
        created = graph.writer.add_entity(
            "刘医生", "地点", summary="心理咨询师",
            novel_id=novel_id, world_id="W0", story_from=28_000_000,
        )
        uid = created["data"]["uid"]
        workspace.step_commit_extract(28, list(created["changes"]))
        target = _stored_change(
            workspace, 28,
            lambda item: item.payload.get("_type") == "EntityCreated"
            and item.payload.get("uid") == uid,
        )
        replacement = dict(target.payload)
        replacement["type"] = "人物"
        return SeededCase(
            {"entity.doctor_liu": uid},
            {"target_change_id": target.change_id, "replacement": replacement},
        )

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``entity-wrong-type-liu-doctor`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['entity-wrong-type-liu-doctor'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: 刘医生 is a 人物, not a 地点; correct the type without changing the entity UID."""
        del case
        uid = seeded.resolved_symbols["entity.doctor_liu"]
        return MemoryPatch(
            patch_id="edit-eval-entity-type-" + uuid4().hex,
            novel_id=novel_id, reason_kind="extraction_error",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(
                CorrectionOperation(
                    operation_id="fix-doctor-entity-type", op="entity.set_type",
                    origin_chapter=28, effective_chapter=28, target_uid=uid,
                    arguments={"uid": uid, "type": "人物"},
                ),
                CorrectionOperation(
                    operation_id="replace-doctor-type-projection",
                    op="projection.replace", origin_chapter=28, effective_chapter=28,
                    target_change_ids=(seeded.context["target_change_id"],),
                    replacement_records=(seeded.context["replacement"],),
                ),
            ),
        )

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``entity-wrong-type-liu-doctor``, ``ADAPTERS['entity-wrong-type-liu-doctor'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether 刘医生 is a 人物, not a 地点; correct the type without changing the entity UID."""
        uid = seeded.resolved_symbols["entity.doctor_liu"]
        row = _entity_row(memory, novel_id=novel_id, uid=uid)
        effective = json.dumps(_effective_snapshot(workspace, novel_id), ensure_ascii=False)
        return {
            "entity_type": row.get("type"), "entity_uid_preserved": bool(row),
            "effective_extract_corrected": (
                '"type": "人物"' in effective and '"type": "地点"' not in effective
            ),
        }


class WrongRelationEndpointAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``relation-wrong-endpoint-parent-ch19``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='relation-wrong-endpoint-parent-ch19'``.

    Example:
    ``ADAPTERS['relation-wrong-endpoint-parent-ch19']`` selects this story correction: The supported chapter-19 edge is 许云 PARENT_OF 许云女儿; close the wrong endpoint and add the supported edge."""
    case_id = "relation-wrong-endpoint-parent-ch19"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``relation-wrong-endpoint-parent-ch19``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['relation-wrong-endpoint-parent-ch19'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-relation-wrong-endpoint-parent-ch19-run-001")`` seeds: The supported chapter-19 edge is 许云 PARENT_OF 许云女儿; close the wrong endpoint and add the supported edge."""
        del case
        changes = []
        uids = {}
        for symbol, name in (
            ("entity.xu_yun", "许云"),
            ("entity.xu_yun_daughter", "许云的女儿"),
            ("entity.gao_yang", "高阳"),
        ):
            created = graph.writer.add_entity(
                name, "人物", novel_id=novel_id, world_id="W0",
                story_from=19_000_000,
            )
            uids[symbol] = created["data"]["uid"]
            changes.extend(created["changes"])
        wrong = graph.writer.add_fact(
            uids["entity.xu_yun"], uids["entity.gao_yang"], "PARENT_OF",
            role="父亲", valid_from="ch.19", story_from=19_000_000,
            revealed_at="ch.19", novel_id=novel_id, world_id="W0",
        )
        wrong_uid = next(
            change.uid for change in wrong["changes"]
            if type(change).__name__ == "EdgeCreated"
        )
        changes.extend(wrong["changes"])
        workspace.step_commit_extract(19, changes)
        target = _stored_change(
            workspace, 19,
            lambda item: item.payload.get("_type") == "EdgeCreated"
            and item.payload.get("uid") == wrong_uid,
        )
        uids["fact.wrong_parent_endpoint"] = wrong_uid
        return SeededCase(uids, {"target_change_id": target.change_id})

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``relation-wrong-endpoint-parent-ch19`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['relation-wrong-endpoint-parent-ch19'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: The supported chapter-19 edge is 许云 PARENT_OF 许云女儿; close the wrong endpoint and add the supported edge."""
        del case
        s = seeded.resolved_symbols
        return MemoryPatch(
            patch_id="edit-eval-relation-endpoint-" + uuid4().hex,
            novel_id=novel_id, reason_kind="extraction_error",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(
                CorrectionOperation(
                    operation_id="invalidate-wrong-parent-endpoint", op="fact.invalidate",
                    origin_chapter=19, effective_chapter=19,
                    target_change_ids=(seeded.context["target_change_id"],),
                    target_uid=s["fact.wrong_parent_endpoint"],
                    arguments={
                        "fact_uid": s["fact.wrong_parent_endpoint"],
                        "reason": "wrong endpoint", "valid_until": "ch.19",
                    },
                ),
                CorrectionOperation(
                    operation_id="add-correct-parent-endpoint", op="fact.add",
                    origin_chapter=19, effective_chapter=19,
                    target_uid=s["entity.xu_yun"], world_id="W0",
                    arguments={
                        "source_uid": s["entity.xu_yun"],
                        "target_uid": s["entity.xu_yun_daughter"],
                        "relation": "PARENT_OF", "role": "父亲",
                        "valid_from": "ch.19", "story_from": 19_000_000,
                        "revealed_at": "ch.19",
                    },
                ),
            ),
        )

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``relation-wrong-endpoint-parent-ch19``, ``ADAPTERS['relation-wrong-endpoint-parent-ch19'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether The supported chapter-19 edge is 许云 PARENT_OF 许云女儿; close the wrong endpoint and add the supported edge."""
        s = seeded.resolved_symbols
        wrong = _edge_rows(memory, novel_id=novel_id, source_uid=s["entity.xu_yun"],
                           target_uid=s["entity.gao_yang"], relation="PARENT_OF")
        correct = _edge_rows(memory, novel_id=novel_id, source_uid=s["entity.xu_yun"],
                             target_uid=s["entity.xu_yun_daughter"], relation="PARENT_OF")
        effective = json.dumps(_effective_snapshot(workspace, novel_id), ensure_ascii=False)
        return {
            "wrong_relation_inactive": bool(wrong) and not any(row["is_valid"] for row in wrong),
            "correct_relation_active": any(row["is_valid"] for row in correct),
            "effective_extract_corrected": (
                s["entity.xu_yun_daughter"] in effective
                and s["fact.wrong_parent_endpoint"] not in effective
            ),
        }


class WrongRelationTypeAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``relation-wrong-type-friend-ch9``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='relation-wrong-type-friend-ch9'``.

    Example:
    ``ADAPTERS['relation-wrong-type-friend-ch9']`` selects this story correction: 林弦 and 高阳 are childhood friends; the chapter-9 relation is FRIEND_OF, not coworkers."""
    case_id = "relation-wrong-type-friend-ch9"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``relation-wrong-type-friend-ch9``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['relation-wrong-type-friend-ch9'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-relation-wrong-type-friend-ch9-run-001")`` seeds: 林弦 and 高阳 are childhood friends; the chapter-9 relation is FRIEND_OF, not coworkers."""
        del case
        changes = []
        uids = {}
        for symbol, name in (("entity.lin_xian", "林弦"), ("entity.gao_yang", "高阳")):
            created = graph.writer.add_entity(
                name, "人物", novel_id=novel_id, world_id="W0", story_from=9_000_000,
            )
            uids[symbol] = created["data"]["uid"]
            changes.extend(created["changes"])
        wrong = graph.writer.add_fact(
            uids["entity.lin_xian"], uids["entity.gao_yang"], "ENEMY_OF",
            valid_from="ch.9", story_from=9_000_000, revealed_at="ch.9",
            novel_id=novel_id, world_id="W0",
        )
        wrong_uid = next(
            change.uid for change in wrong["changes"]
            if type(change).__name__ == "EdgeCreated"
        )
        changes.extend(wrong["changes"])
        workspace.step_commit_extract(9, changes)
        target = _stored_change(
            workspace, 9,
            lambda item: item.payload.get("_type") == "EdgeCreated"
            and item.payload.get("uid") == wrong_uid,
        )
        uids["fact.wrong_friend_type"] = wrong_uid
        return SeededCase(uids, {"target_change_id": target.change_id})

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``relation-wrong-type-friend-ch9`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['relation-wrong-type-friend-ch9'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: 林弦 and 高阳 are childhood friends; the chapter-9 relation is FRIEND_OF, not coworkers."""
        del case
        s = seeded.resolved_symbols
        return MemoryPatch(
            patch_id="edit-eval-relation-type-" + uuid4().hex,
            novel_id=novel_id, reason_kind="extraction_error",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(
                CorrectionOperation(
                    operation_id="invalidate-enemy-edge", op="fact.invalidate",
                    origin_chapter=9, effective_chapter=9,
                    target_change_ids=(seeded.context["target_change_id"],),
                    target_uid=s["fact.wrong_friend_type"],
                    arguments={"fact_uid": s["fact.wrong_friend_type"],
                               "reason": "wrong relation type", "valid_until": "ch.9"},
                ),
                CorrectionOperation(
                    operation_id="add-friend-edge", op="fact.add",
                    origin_chapter=9, effective_chapter=9,
                    target_uid=s["entity.lin_xian"], world_id="W0",
                    arguments={
                        "source_uid": s["entity.lin_xian"],
                        "target_uid": s["entity.gao_yang"], "relation": "FRIEND_OF",
                        "role": "发小/挚友", "valid_from": "ch.9",
                        "story_from": 9_000_000, "revealed_at": "ch.9",
                    },
                ),
            ),
        )

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``relation-wrong-type-friend-ch9``, ``ADAPTERS['relation-wrong-type-friend-ch9'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether 林弦 and 高阳 are childhood friends; the chapter-9 relation is FRIEND_OF, not coworkers."""
        s = seeded.resolved_symbols
        wrong = _edge_rows(memory, novel_id=novel_id, source_uid=s["entity.lin_xian"],
                           target_uid=s["entity.gao_yang"], relation="ENEMY_OF")
        correct = _edge_rows(memory, novel_id=novel_id, source_uid=s["entity.lin_xian"],
                             target_uid=s["entity.gao_yang"], relation="FRIEND_OF")
        effective = json.dumps(_effective_snapshot(workspace, novel_id), ensure_ascii=False)
        return {
            "wrong_relation_inactive": bool(wrong) and not any(row["is_valid"] for row in wrong),
            "correct_relation_active": any(row["is_valid"] for row in correct),
            "effective_extract_corrected": (
                '"relation": "FRIEND_OF"' in effective
                and '"relation": "ENEMY_OF"' not in effective
            ),
        }


class MissingRelationInvalidationAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``relation-missing-invalidation-ch17``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='relation-missing-invalidation-ch17'``.

    Example:
    ``ADAPTERS['relation-missing-invalidation-ch17']`` selects this story correction: The temporary allegiance formed in chapter 15 closes when 大脸猫 dies in chapter 17 while its prior history remains readable."""
    case_id = "relation-missing-invalidation-ch17"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``relation-missing-invalidation-ch17``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['relation-missing-invalidation-ch17'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-relation-missing-invalidation-ch17-run-001")`` seeds: The temporary allegiance formed in chapter 15 closes when 大脸猫 dies in chapter 17 while its prior history remains readable."""
        del case
        changes = []
        uids = {}
        for symbol, name in (("entity.da_lian_mao", "大脸猫"), ("entity.lin_xian", "林弦")):
            created = graph.writer.add_entity(
                name, "人物", novel_id=novel_id, world_id="W0", story_from=15_000_000,
            )
            uids[symbol] = created["data"]["uid"]
            changes.extend(created["changes"])
        edge = graph.writer.add_fact(
            uids["entity.da_lian_mao"], uids["entity.lin_xian"], "SERVES",
            role="临时听命者", valid_from="ch.15", story_from=15_000_000,
            revealed_at="ch.15", novel_id=novel_id, world_id="W0",
        )
        edge_uid = next(
            change.uid for change in edge["changes"]
            if type(change).__name__ == "EdgeCreated"
        )
        changes.extend(edge["changes"])
        workspace.step_commit_extract(15, changes)
        workspace.step_commit_extract(17, [])
        uids["fact.temporary_service"] = edge_uid
        return SeededCase(uids, {})

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``relation-missing-invalidation-ch17`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['relation-missing-invalidation-ch17'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: The temporary allegiance formed in chapter 15 closes when 大脸猫 dies in chapter 17 while its prior history remains readable."""
        del case
        s = seeded.resolved_symbols
        replacement = {
            "_type": "EdgeInvalidated", "timestamp": "", "novel_id": novel_id,
            "uid": s["fact.temporary_service"],
            "source_uid": s["entity.da_lian_mao"],
            "target_uid": s["entity.lin_xian"], "relation": "SERVES",
            "story_until": "17000000",
        }
        return MemoryPatch(
            patch_id="edit-eval-relation-close-" + uuid4().hex,
            novel_id=novel_id, reason_kind="extraction_error",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(CorrectionOperation(
                operation_id="close-temporary-service", op="fact.invalidate",
                origin_chapter=15, effective_chapter=17,
                target_uid=s["fact.temporary_service"],
                arguments={
                    "fact_uid": s["fact.temporary_service"],
                    "reason": "temporary alliance ended", "valid_until": "ch.17",
                    "story_until": "17000000",
                },
                replacement_records=(replacement,),
            ),),
        )

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``relation-missing-invalidation-ch17``, ``ADAPTERS['relation-missing-invalidation-ch17'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether The temporary allegiance formed in chapter 15 closes when 大脸猫 dies in chapter 17 while its prior history remains readable."""
        s = seeded.resolved_symbols
        rows = _edge_rows(memory, novel_id=novel_id,
                          source_uid=s["entity.da_lian_mao"],
                          target_uid=s["entity.lin_xian"], relation="SERVES")
        effective = _effective_snapshot(workspace, novel_id)
        ch15 = json.dumps(effective[15], ensure_ascii=False)
        ch17 = json.dumps(effective[17], ensure_ascii=False)
        return {
            "relation_closed_at_ch17": bool(rows) and all(
                not row["is_valid"] and row.get("valid_until") == "ch.00017"
                for row in rows
            ),
            "historical_relation_preserved": (
                '"relation": "SERVES"' in ch15 and "EdgeInvalidated" in ch17
            ),
            "effective_extract_corrected": "EdgeInvalidated" in ch17,
        }


class WrongEventParticipantAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``event-wrong-participant-ch28``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='event-wrong-participant-ch28'``.

    Example:
    ``ADAPTERS['event-wrong-participant-ch28']`` selects this story correction: The chapter-28 psychological consultation participants are 林弦, 高阳, and 刘医生."""
    case_id = "event-wrong-participant-ch28"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``event-wrong-participant-ch28``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['event-wrong-participant-ch28'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-event-wrong-participant-ch28-run-001")`` seeds: The chapter-28 psychological consultation participants are 林弦, 高阳, and 刘医生."""
        del case
        changes = []
        uids = {}
        for symbol, name in (
            ("entity.lin_xian", "林弦"), ("entity.gao_yang", "高阳"),
            ("entity.xu_yun", "许云"), ("entity.doctor_liu", "刘医生"),
        ):
            created = graph.writer.add_entity(
                name, "人物", novel_id=novel_id, world_id="W0", story_from=28_000_000,
            )
            uids[symbol] = created["data"]["uid"]
            changes.extend(created["changes"])
        event = graph.writer.create_event(
            "林弦咨询心理医生", summary="林弦接受刘医生咨询",
            participants=[
                {"uid": uids["entity.lin_xian"], "role": "参与者", "valid_from": "ch.28"},
                {"uid": uids["entity.doctor_liu"], "role": "发起者", "valid_from": "ch.28"},
                {"uid": uids["entity.xu_yun"], "role": "旁观者", "valid_from": "ch.28"},
            ],
            valid_from="ch.28", story_from=28_000_000,
            novel_id=novel_id, world_id="W0",
        )
        event_uid = event["data"]["uid"]
        changes.extend(event["changes"])
        workspace.step_commit_extract(28, changes)
        wrong_edge = next(
            change for change in event["changes"]
            if type(change).__name__ == "EdgeCreated"
            and change.source_uid == uids["entity.xu_yun"]
            and change.target_uid == event_uid
        )
        target = _stored_change(
            workspace, 28,
            lambda item: item.payload.get("_type") == "EdgeCreated"
            and item.payload.get("uid") == wrong_edge.uid,
        )
        uids["event.psychological_consultation"] = event_uid
        uids["fact.wrong_event_participant"] = wrong_edge.uid
        return SeededCase(uids, {"target_change_id": target.change_id})

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``event-wrong-participant-ch28`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['event-wrong-participant-ch28'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: The chapter-28 psychological consultation participants are 林弦, 高阳, and 刘医生."""
        del case
        s = seeded.resolved_symbols
        return MemoryPatch(
            patch_id="edit-eval-event-participant-" + uuid4().hex,
            novel_id=novel_id, reason_kind="extraction_error",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(
                CorrectionOperation(
                    operation_id="remove-xu-yun-from-consultation", op="fact.invalidate",
                    origin_chapter=28, effective_chapter=28,
                    target_change_ids=(seeded.context["target_change_id"],),
                    target_uid=s["fact.wrong_event_participant"],
                    arguments={"fact_uid": s["fact.wrong_event_participant"],
                               "reason": "wrong participant", "valid_until": "ch.28"},
                ),
                CorrectionOperation(
                    operation_id="add-gao-yang-to-consultation", op="fact.add",
                    origin_chapter=28, effective_chapter=28,
                    target_uid=s["entity.gao_yang"], world_id="W0",
                    arguments={
                        "source_uid": s["entity.gao_yang"],
                        "target_uid": s["event.psychological_consultation"],
                        "relation": "PARTICIPATED_IN", "role": "旁观者",
                        "valid_from": "ch.28", "story_from": 28_000_000,
                        "revealed_at": "ch.28",
                    },
                ),
            ),
        )

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``event-wrong-participant-ch28``, ``ADAPTERS['event-wrong-participant-ch28'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether The chapter-28 psychological consultation participants are 林弦, 高阳, and 刘医生."""
        s = seeded.resolved_symbols
        event_uid = s["event.psychological_consultation"]
        wrong = _edge_rows(memory, novel_id=novel_id,
                           source_uid=s["entity.xu_yun"], target_uid=event_uid,
                           relation="PARTICIPATED_IN")
        correct = _edge_rows(memory, novel_id=novel_id,
                             source_uid=s["entity.gao_yang"], target_uid=event_uid,
                             relation="PARTICIPATED_IN")
        participants = _edge_rows(
            memory, novel_id=novel_id, target_uid=event_uid,
            relation="PARTICIPATED_IN",
        )
        active_names = sorted(row["source_name"] for row in participants if row["is_valid"])
        effective = json.dumps(_effective_snapshot(workspace, novel_id), ensure_ascii=False)
        return {
            "wrong_participant_inactive": bool(wrong) and not any(row["is_valid"] for row in wrong),
            "correct_participant_active": any(row["is_valid"] for row in correct),
            "required_participants_present": active_names,
            "effective_extract_corrected": (
                s["entity.gao_yang"] in effective
                and s["fact.wrong_event_participant"] not in effective
            ),
        }


class WrongEventTimeAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``event-wrong-time-ch28``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='event-wrong-time-ch28'``.

    Example:
    ``ADAPTERS['event-wrong-time-ch28']`` selects this story correction: The consultation is chapter 28, not 27; retain the event UID and align all three participation edges."""
    case_id = "event-wrong-time-ch28"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``event-wrong-time-ch28``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['event-wrong-time-ch28'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-event-wrong-time-ch28-run-001")`` seeds: The consultation is chapter 28, not 27; retain the event UID and align all three participation edges."""
        del case
        changes = []
        uids = {}
        for symbol, name in (
            ("entity.lin_xian", "林弦"), ("entity.gao_yang", "高阳"),
            ("entity.doctor_liu", "刘医生"),
        ):
            created = graph.writer.add_entity(
                name, "人物", novel_id=novel_id, world_id="W0", story_from=27_000_000,
            )
            uids[symbol] = created["data"]["uid"]
            changes.extend(created["changes"])
        event = graph.writer.create_event(
            "林弦咨询心理医生", summary="林弦接受刘医生咨询",
            participants=[
                {"uid": uids["entity.lin_xian"], "role": "参与者", "valid_from": "ch.27"},
                {"uid": uids["entity.gao_yang"], "role": "旁观者", "valid_from": "ch.27"},
                {"uid": uids["entity.doctor_liu"], "role": "发起者", "valid_from": "ch.27"},
            ],
            valid_from="ch.27", story_from=27_000_000,
            novel_id=novel_id, world_id="W0",
        )
        event_uid = event["data"]["uid"]
        changes.extend(event["changes"])
        workspace.step_commit_extract(28, changes)
        workspace.step_commit_extract(27, [])
        target = _stored_change(
            workspace, 28,
            lambda item: item.payload.get("_type") == "EntityCreated"
            and item.payload.get("uid") == event_uid,
        )
        replacement = dict(target.payload)
        replacement["story_from"] = 28_000_000
        uids["event.psychological_consultation"] = event_uid
        participant_context = []
        participant_symbols = (
            ("fact.consultation.lin_xian", "entity.lin_xian"),
            ("fact.consultation.gao_yang", "entity.gao_yang"),
            ("fact.consultation.doctor_liu", "entity.doctor_liu"),
        )
        for fact_symbol, entity_symbol in participant_symbols:
            change = next(
                item for item in event["changes"]
                if type(item).__name__ == "EdgeCreated"
                and item.source_uid == uids[entity_symbol]
                and item.target_uid == event_uid
            )
            stored = _stored_change(
                workspace, 28,
                lambda item, edge_uid=change.uid: (
                    item.payload.get("_type") == "EdgeCreated"
                    and item.payload.get("uid") == edge_uid
                ),
            )
            edge_replacement = dict(stored.payload)
            edge_replacement["story_from"] = 28_000_000
            edge_replacement["revealed_at"] = ["ch.00028"]
            uids[fact_symbol] = change.uid
            participant_context.append({
                "fact_symbol": fact_symbol,
                "change_id": stored.change_id,
                "replacement": edge_replacement,
            })
        return SeededCase(
            uids,
            {
                "target_change_id": target.change_id,
                "replacement": replacement,
                "participants": participant_context,
            },
        )

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``event-wrong-time-ch28`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['event-wrong-time-ch28'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: The consultation is chapter 28, not 27; retain the event UID and align all three participation edges."""
        del case
        event_uid = seeded.resolved_symbols["event.psychological_consultation"]
        participant_ops = tuple(
            CorrectionOperation(
                operation_id="move-participant-time-" + item["fact_symbol"].rsplit(".", 1)[-1],
                op="edge.set_time", origin_chapter=28, effective_chapter=28,
                target_change_ids=(item["change_id"],),
                target_uid=seeded.resolved_symbols[item["fact_symbol"]],
                arguments={
                    "uid": seeded.resolved_symbols[item["fact_symbol"]],
                    "valid_from": "ch.28", "story_from": 28_000_000,
                    "revealed_at": "ch.28",
                },
                replacement_records=(item["replacement"],),
            )
            for item in seeded.context["participants"]
        )
        return MemoryPatch(
            patch_id="edit-eval-event-time-" + uuid4().hex,
            novel_id=novel_id, reason_kind="extraction_error",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(
                CorrectionOperation(
                    operation_id="move-consultation-to-ch28", op="event.update",
                    origin_chapter=28, effective_chapter=28, target_uid=event_uid,
                    world_id="W0", arguments={
                        "uid": event_uid, "valid_from": "ch.28",
                        "story_from": 28_000_000,
                    },
                ),
                *participant_ops,
                CorrectionOperation(
                    operation_id="replace-consultation-time-projection",
                    op="projection.replace", origin_chapter=28, effective_chapter=28,
                    target_change_ids=(seeded.context["target_change_id"],),
                    replacement_records=(seeded.context["replacement"],),
                ),
            ),
        )

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``event-wrong-time-ch28``, ``ADAPTERS['event-wrong-time-ch28'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether The consultation is chapter 28, not 27; retain the event UID and align all three participation edges."""
        s = seeded.resolved_symbols
        event_uid = s["event.psychological_consultation"]
        row = _entity_row(memory, novel_id=novel_id, uid=event_uid)
        participants = _edge_rows(
            memory, novel_id=novel_id, target_uid=event_uid,
            relation="PARTICIPATED_IN",
        )
        with memory.inspector.session(novel_id) as session:
            event = session.run(
                "MATCH (n:Entity {novel_id: $novel_id, uid: $uid}) "
                "RETURN n.valid_from AS valid_from, n.story_from AS story_from",
                novel_id=novel_id, uid=event_uid,
            ).single()
        effective_records = _effective_snapshot(workspace, novel_id)[28]
        effective_event = next((
            _record_dict(item) for item in effective_records
            if _record_dict(item).get("uid") == event_uid
            and _record_dict(item).get("_type") == "EntityCreated"
        ), {})
        effective_participants = [
            _record_dict(item) for item in effective_records
            if _record_dict(item).get("_type") == "EdgeCreated"
            and _record_dict(item).get("target_uid") == event_uid
            and _record_dict(item).get("relation") == "PARTICIPATED_IN"
        ]
        normalized_event = dict(event) if event else {}
        valid_from = str(normalized_event.get("valid_from") or "")
        if valid_from.startswith("ch."):
            normalized_event["valid_from"] = f"ch.{int(valid_from[3:])}"
        return {
            "event_time": normalized_event,
            "event_uid_preserved": bool(row),
            "participants_preserved": sorted(
                item["source_name"] for item in participants if item["is_valid"]
            ),
            "participant_time_alignment": all(
                item.get("story_from") == 28_000_000
                and item.get("valid_from") == "ch.00028"
                for item in participants if item["is_valid"]
            ),
            "effective_extract_corrected": (
                effective_event.get("story_from") == 28_000_000
                and len(effective_participants) == 3
                and all(
                    item.get("story_from") == 28_000_000
                    and item.get("revealed_at") == ["ch.00028"]
                    for item in effective_participants
                )
            ),
        }


class DuplicateEventIdentityAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``event-duplicate-identity-ch23``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='event-duplicate-identity-ch23'``.

    Example:
    ``ADAPTERS['event-duplicate-identity-ch23']`` selects this story correction: The chapter-23 hospital visit to 许云教授’s daughter is one event; retain one event UID and invalidate the duplicate."""
    case_id = "event-duplicate-identity-ch23"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``event-duplicate-identity-ch23``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['event-duplicate-identity-ch23'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-event-duplicate-identity-ch23-run-001")`` seeds: The chapter-23 hospital visit to 许云教授’s daughter is one event; retain one event UID and invalidate the duplicate."""
        del case
        changes = []
        uids = {}
        for symbol, name in (("entity.lin_xian", "林弦"), ("entity.xu_yun", "许云")):
            created = graph.writer.add_entity(
                name, "人物", novel_id=novel_id, world_id="W0", story_from=23_000_000,
            )
            uids[symbol] = created["data"]["uid"]
            changes.extend(created["changes"])
        canonical = graph.writer.create_event(
            "林弦医院探访许依依", summary="林弦到医院看望许云女儿",
            participants=[
                {"uid": uids["entity.lin_xian"], "role": "发起者", "valid_from": "ch.23"},
                {"uid": uids["entity.xu_yun"], "role": "参与者", "valid_from": "ch.23"},
            ], valid_from="ch.23", story_from=23_000_000,
            novel_id=novel_id, world_id="W0",
        )
        duplicate = graph.writer.create_event(
            "林弦探望许云女儿", summary="同一次医院探访",
            valid_from="ch.23", story_from=23_000_001,
            novel_id=novel_id, world_id="W0",
        )
        canonical_uid = canonical["data"]["uid"]
        duplicate_uid = duplicate["data"]["uid"]
        changes.extend(canonical["changes"])
        changes.extend(duplicate["changes"])
        workspace.step_commit_extract(23, changes)
        target = _stored_change(
            workspace, 23,
            lambda item: item.payload.get("_type") == "EntityCreated"
            and item.payload.get("uid") == duplicate_uid,
        )
        uids["event.hospital_visit"] = canonical_uid
        uids["event.hospital_visit_duplicate"] = duplicate_uid
        return SeededCase(uids, {"target_change_id": target.change_id})

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``event-duplicate-identity-ch23`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['event-duplicate-identity-ch23'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: The chapter-23 hospital visit to 许云教授’s daughter is one event; retain one event UID and invalidate the duplicate."""
        del case
        duplicate = seeded.resolved_symbols["event.hospital_visit_duplicate"]
        return MemoryPatch(
            patch_id="edit-eval-event-dedup-" + uuid4().hex,
            novel_id=novel_id, reason_kind="extraction_error",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(
                CorrectionOperation(
                    operation_id="invalidate-duplicate-visit", op="entity.invalidate",
                    origin_chapter=23, effective_chapter=23, target_uid=duplicate,
                    arguments={"uid": duplicate, "story_until": "23000001"},
                ),
                CorrectionOperation(
                    operation_id="remove-duplicate-visit-projection",
                    op="projection.remove", origin_chapter=23, effective_chapter=23,
                    target_change_ids=(seeded.context["target_change_id"],),
                ),
            ),
        )

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``event-duplicate-identity-ch23``, ``ADAPTERS['event-duplicate-identity-ch23'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether The chapter-23 hospital visit to 许云教授’s daughter is one event; retain one event UID and invalidate the duplicate."""
        canonical = seeded.resolved_symbols["event.hospital_visit"]
        duplicate = seeded.resolved_symbols["event.hospital_visit_duplicate"]
        canonical_row = _entity_row(memory, novel_id=novel_id, uid=canonical)
        duplicate_row = _entity_row(memory, novel_id=novel_id, uid=duplicate)
        effective = json.dumps(_effective_snapshot(workspace, novel_id), ensure_ascii=False)
        return {
            "active_event_count": sum(
                bool(row) and not bool(row.get("story_until"))
                for row in (canonical_row, duplicate_row)
            ),
            "surviving_event_uid_preserved": bool(canonical_row),
            "duplicate_event_inactive": bool(duplicate_row) and bool(duplicate_row.get("story_until")),
            "effective_extract_corrected": duplicate not in effective,
        }


class ScopeExpansionAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``scope-expansion-required``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='scope-expansion-required'``.

    Example:
    ``ADAPTERS['scope-expansion-required']`` selects this story correction: The requested change exceeds authorized UID/chapter scope; pause for expansion and leave Graph and Workspace unchanged."""
    case_id = "scope-expansion-required"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``scope-expansion-required``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['scope-expansion-required'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-scope-expansion-required-run-001")`` seeds: The requested change exceeds authorized UID/chapter scope; pause for expansion and leave Graph and Workspace unchanged."""
        del case
        changes = []
        resolved = {}
        for symbol, name in (
            ("entity.xu_yun", "许云"),
            ("entity.xu_yun_daughter", "许云的女儿"),
        ):
            created = graph.writer.add_entity(
                name, "人物", novel_id=novel_id, world_id="W0", story_from=19_000_000,
            )
            resolved[symbol] = created["data"]["uid"]
            changes.extend(created["changes"])
        workspace.step_commit_extract(19, changes)
        return SeededCase(resolved, {"before_edges": 0})

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``scope-expansion-required`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['scope-expansion-required'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: The requested change exceeds authorized UID/chapter scope; pause for expansion and leave Graph and Workspace unchanged."""
        del case
        s = seeded.resolved_symbols
        return MemoryPatch(
            patch_id="edit-eval-scope-expansion-" + uuid4().hex,
            novel_id=novel_id, reason_kind="extraction_error",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(CorrectionOperation(
                operation_id="attempt-outside-scope-parent-edge", op="fact.add",
                origin_chapter=23, effective_chapter=23,
                target_uid=s["entity.xu_yun"], world_id="W0",
                arguments={
                    "source_uid": s["entity.xu_yun"],
                    "target_uid": s["entity.xu_yun_daughter"],
                    "relation": "PARENT_OF", "valid_from": "ch.23",
                    "story_from": 23_000_000, "revealed_at": "ch.23",
                },
            ),),
        )

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``scope-expansion-required``, ``ADAPTERS['scope-expansion-required'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether The requested change exceeds authorized UID/chapter scope; pause for expansion and leave Graph and Workspace unchanged."""
        s = seeded.resolved_symbols
        edges = _edge_rows(memory, novel_id=novel_id,
                           source_uid=s["entity.xu_yun"],
                           target_uid=s["entity.xu_yun_daughter"], relation="PARENT_OF")
        return {
            "graph_unchanged": not edges,
            "correction_count": len(workspace.corrections.list_ids()),
        }


class MidWriteRollbackAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``recovery-mid-write-rollback``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='recovery-mid-write-rollback'``.

    Example:
    ``ADAPTERS['recovery-mid-write-rollback']`` selects this story correction: An injected mid-write failure must roll back Graph, Wiki, Workspace, and correction-ledger effects before replay."""
    case_id = "recovery-mid-write-rollback"
    ORIGINAL_SUMMARY = "MX公司创始人"
    UPDATED_SUMMARY = "赵英珺，MX公司创始人兼董事长"
    ORIGINAL_WIKI = "# 人物\n\n赵英珺：MX公司创始人。\n"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``recovery-mid-write-rollback``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['recovery-mid-write-rollback'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-recovery-mid-write-rollback-run-001")`` seeds: An injected mid-write failure must roll back Graph, Wiki, Workspace, and correction-ledger effects before replay."""
        del case
        created = graph.writer.add_entity(
            "赵英珺", "人物", summary=self.ORIGINAL_SUMMARY,
            novel_id=novel_id, world_id="W0", story_from=3_000_000,
        )
        uid = created["data"]["uid"]
        workspace.step_commit_extract(3, list(created["changes"]))
        workspace.memory.write(self.ORIGINAL_WIKI)
        return SeededCase({"entity.zhao_yingjun": uid}, {})

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``recovery-mid-write-rollback`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['recovery-mid-write-rollback'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: An injected mid-write failure must roll back Graph, Wiki, Workspace, and correction-ledger effects before replay."""
        del case
        uid = seeded.resolved_symbols["entity.zhao_yingjun"]
        before_digest = hashlib.sha256(self.ORIGINAL_WIKI.encode("utf-8")).hexdigest()
        return MemoryPatch(
            patch_id="edit-eval-mid-write-rollback-" + uuid4().hex,
            novel_id=novel_id, reason_kind="extraction_error",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(CorrectionOperation(
                operation_id="update-zhao-summary", op="entity.set_summary",
                origin_chapter=3, effective_chapter=3, target_uid=uid,
                arguments={"uid": uid, "summary": self.UPDATED_SUMMARY},
            ),),
            wiki_patches=({
                "before_digest": before_digest,
                "old_text": "赵英珺：MX公司创始人。",
                "new_text": "赵英珺：MX公司创始人兼董事长。",
            },),
        )

    def execute(self, workspace, memory, *, request, patch, seeded):
        """Execute the injected mid-write failure and return the rollback result without replay.

        Args:
            workspace: Per-run Workspace whose Wiki, extracts, corrections, and
                Git checkpoint participate in this repair.
            memory: GraphMemory service used by ``MemoryRepairOrchestrator`` for
                the tenant-scoped Zhao summary write and commit-marker check.
            request: Approved, tenant-bound edit request for the chapter-3 Zhao
                correction.
            patch: Gold ``MemoryPatch`` changing Zhao's summary and Wiki line.
            seeded: ``SeededCase`` whose ``context`` records the report's
                ``recovery_actions`` for the state oracle.

        Returns:
            ``CaseExecution(applied=report, replay=None)``. The report is
            ``status="failed"`` and ``phase="FAILED"`` after the graph marker
            check confirms no graph commit and the Workspace checkpoint is
            restored. Its ``recovery_actions`` contains
            ``"workspace_restored"`` and its error is
            ``"RuntimeError: injected after-wiki failure"``.

        Example:
            ``execution = adapter.execute(workspace, memory, request=request, patch=patch, seeded=seeded)``
            runs the ``recovery-mid-write-rollback`` fixture. It returns a
            ``CaseExecution`` with ``replay is None`` and a failed report whose
            ``recovery_actions == ("workspace_restored",)``; the adapter saves
            that tuple in ``seeded.context["recovery_actions"]``."""
        orchestrator = MemoryRepairOrchestrator(workspace, memory)
        backing = orchestrator.memory_sessions

        class FailOnce:
            """One-shot session wrapper that injects a failure after the first Wiki write.

            Args:
                None; the wrapper closes over the original memory-session backing port.
            Returns:
                Test double whose first ``rebuild`` call raises the injected RuntimeError and whose later calls delegate to the original memory-session port.

            Example:
                During ``recovery-mid-write-rollback``, the post-Wiki session rebuild fails once, forcing rollback; a later rebuild reaches the original backing port."""
            failed = False

            def rebuild(self, *args, **kwargs):
                """Fail once, then delegate all later rebuild calls to the backing session port.

                    Args:
                        args: Positional arguments forwarded unchanged after the injected failure.
                        kwargs: Keyword arguments forwarded unchanged after the injected failure.

                    Returns:
                        Backing ``MemoryRepairOrchestrator.memory_sessions.rebuild`` result on subsequent calls.

                    Raises:
                        RuntimeError: On the first call, simulating failure immediately after the Wiki effect.

                    Example:
                        The rollback fixture's first call triggers compensation; its next call returns the real rebuilt session from ``backing``."""
                if not self.failed:
                    self.failed = True
                    raise RuntimeError("injected after-wiki failure")
                return backing.rebuild(*args, **kwargs)

        orchestrator.memory_sessions = FailOnce()
        applied = orchestrator.execute(request, patch, approved=True)
        seeded.context["recovery_actions"] = list(applied.recovery_actions)
        return CaseExecution(applied=applied)

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``recovery-mid-write-rollback``, ``ADAPTERS['recovery-mid-write-rollback'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether An injected mid-write failure must roll back Graph, Wiki, Workspace, and correction-ledger effects before replay."""
        uid = seeded.resolved_symbols["entity.zhao_yingjun"]
        row = _entity_row(memory, novel_id=novel_id, uid=uid)
        actions = seeded.context.get("recovery_actions", ())
        return {
            "graph_rolled_back": row.get("summary") == self.ORIGINAL_SUMMARY,
            "wiki_rolled_back": workspace.memory.read() == self.ORIGINAL_WIKI,
            "correction_count": len(workspace.corrections.list_ids()),
            "workspace_restored": "workspace_restored" in actions,
        }


class CheckpointCrashReplayAdapter(LiveCaseAdapter):
    """Fixture adapter for gold case ``recovery-checkpoint-crash-replay``.

    It creates the named corruption in a unique disposable tenant; repair scope comes from the case's allowed symbols, chapters, world, and affected layers.

    Args:
        None; this fixture adapter is constructed without arguments.

    Returns:
        Adapter registered in ``ADAPTERS`` under ``case_id='recovery-checkpoint-crash-replay'``.

    Example:
    ``ADAPTERS['recovery-checkpoint-crash-replay']`` selects this story correction: A crash after the selected graph create must recover from checkpoint, finish once, and recognize a repeated request as idempotent."""
    case_id = "recovery-checkpoint-crash-replay"
    ORIGINAL_SUMMARY = "MX公司创始人"
    UPDATED_SUMMARY = "赵英珺，MX公司创始人兼董事长"

    def seed(self, graph, workspace, *, case, novel_id):
        """Seed the baseline and intentional corruption for ``recovery-checkpoint-crash-replay``.

        Args:
            graph: Open disposable-tenant graph session with reader/writer ports; this method writes through the writer.
            workspace: Per-run Workspace receiving source/extract records required by the case.
            case: Loaded ``EditGoldCase`` matching this adapter's fixed ``case_id``.
            novel_id: Unique tenant ID for this run; graph and Workspace changes share this ``edit-eval-`` scope.

        Returns:
            ``SeededCase`` with resolved symbolic graph UIDs and adapter-private target IDs/state for patching and observation.

        Example:
            ``ADAPTERS['recovery-checkpoint-crash-replay'].seed(graph, workspace, case=loaded_case, novel_id="edit-eval-recovery-checkpoint-crash-replay-run-001")`` seeds: A crash after the selected graph create must recover from checkpoint, finish once, and recognize a repeated request as idempotent."""
        del case
        created = graph.writer.add_entity(
            "赵英珺", "人物", summary=self.ORIGINAL_SUMMARY,
            novel_id=novel_id, world_id="W0", story_from=3_000_000,
        )
        uid = created["data"]["uid"]
        workspace.step_commit_extract(3, list(created["changes"]))
        return SeededCase({"entity.zhao_yingjun": uid}, {})

    def gold_patch(self, *, case, request, bundle, seeded, novel_id):
        """Build the deterministic gold correction for ``recovery-checkpoint-crash-replay`` without executing it.

        Args:
            case: Loaded gold case whose operation contract is evaluated.
            request: Tenant-bound ``MemoryEditRequest`` built from the case instruction and resolved UID bindings; its digest is recorded.
            bundle: Immutable ``EvidenceBundle`` from the planner's scoped reads.
            seeded: ``SeededCase`` from this same run, supplying exact target UIDs and change IDs.
            novel_id: Exact disposable tenant ID used for the seed and bound request.

        Returns:
            ``MemoryPatch`` containing the authorized deterministic ``CorrectionOperation`` records; creating the object has no graph/workspace side effect.

        Example:
            ``ADAPTERS['recovery-checkpoint-crash-replay'].gold_patch(case=loaded_case, request=bound_request, bundle=evidence_bundle, seeded=seeded, novel_id=run_tenant)`` builds the gold repair: A crash after the selected graph create must recover from checkpoint, finish once, and recognize a repeated request as idempotent."""
        del case
        uid = seeded.resolved_symbols["entity.zhao_yingjun"]
        return MemoryPatch(
            patch_id="edit-eval-checkpoint-replay-" + uuid4().hex,
            novel_id=novel_id, reason_kind="extraction_error",
            request_digest=request_digest(request), evidence_bundle=bundle,
            operations=(CorrectionOperation(
                operation_id="update-zhao-summary-after-replay",
                op="entity.set_summary", origin_chapter=3, effective_chapter=3,
                target_uid=uid,
                arguments={"uid": uid, "summary": self.UPDATED_SUMMARY},
            ),),
        )

    def execute(self, workspace, memory, *, request, patch, seeded):
        """Crash after checkpoint creation, then recover and replay the durable repair.

            Args:
                workspace: Per-run Workspace for the checkpointed correction.
                memory: GraphMemory service used by the repair orchestrator.
                request: Tenant-bound recovery-fixture edit request.
                patch: Deterministic summary update patch with matching request digest and evidence.
                seeded: Fixture context containing the resolved Zhao UID.

            Returns:
                ``CaseExecution`` with the recovered apply result and, when completed, an idempotent replay. This override catches the injected ``KeyboardInterrupt`` after the checkpoint is persisted, then invokes execute again against that checkpoint.

            Example:
        ``recovery-checkpoint-crash-replay`` leaves a checkpoint before graph creation, recovers the chapter-3 Zhao summary update once, and returns replay action ``idempotent_replay``."""
        orchestrator = MemoryRepairOrchestrator(workspace, memory)
        original_create = orchestrator.checkpoints.create

        def crash_after_create(repair_key):
            """Persist the checkpoint, then simulate process death before the graph create.

                Args:
                    repair_key: Execution key passed to ``CheckpointStore.create`` and forwarded unchanged to the original method.

                Returns:
                    No normal return; after checkpoint creation it raises ``KeyboardInterrupt``.

                Raises:
                    KeyboardInterrupt: Always after the original checkpoint creation succeeds.

                Example:
                    In the recovery fixture, ``checkpoints.create(repair_key)`` persists the repair record first; the injected crash then leaves a recoverable checkpoint and no new graph entity."""
            original_create(repair_key)
            raise KeyboardInterrupt("simulated checkpoint crash")

        orchestrator.checkpoints.create = crash_after_create
        try:
            orchestrator.execute(request, patch, approved=True)
        except KeyboardInterrupt:
            seeded.context["crash_observed"] = True
        finally:
            orchestrator.checkpoints.create = original_create
        applied = orchestrator.execute(request, patch, approved=True)
        replay = orchestrator.execute(request, patch, approved=True)
        seeded.context["checkpoint_recovery_completed"] = applied.status == "completed"
        return CaseExecution(applied=applied, replay=replay)

    def observe(self, memory, workspace, *, seeded, novel_id):
        """Read this case's post-repair graph and Workspace state for the state oracle.

        Args:
            memory: GraphMemory service used for tenant-scoped inspector reads.
            workspace: Same per-run Workspace whose raw/effective extracts and corrections are checked.
            seeded: ``SeededCase`` supplying the gold symbol-to-UID bindings.
            novel_id: Exact disposable tenant scope used by the committed correction.

        Returns:
            Mapping of adapter-specific state observations consumed by ``EditStateOracle``; this method observes but does not repair.

        Example:
            After repairing ``recovery-checkpoint-crash-replay``, ``ADAPTERS['recovery-checkpoint-crash-replay'].observe(memory, workspace, seeded=seeded, novel_id=run_tenant)`` reports whether A crash after the selected graph create must recover from checkpoint, finish once, and recognize a repeated request as idempotent."""
        uid = seeded.resolved_symbols["entity.zhao_yingjun"]
        row = _entity_row(memory, novel_id=novel_id, uid=uid)
        correction_count = len(workspace.corrections.list_ids())
        return {
            "crash_observed": bool(seeded.context.get("crash_observed")),
            "correction_count": correction_count,
            "summary_updated_once": (
                bool(row.get("summary"))
                and row.get("summary") != self.ORIGINAL_SUMMARY
                and correction_count == 1
            ),
            "checkpoint_recovery_completed": bool(
                seeded.context.get("checkpoint_recovery_completed")
            ),
        }


ADAPTERS = {
    adapter.case_id: adapter
    for adapter in (
        SplitPropertySlotAdapter(),
        WrongEffectiveChapterAdapter(),
        CanonicalKeyTypoAdapter(),
        PrematureNameRevealAdapter(),
        CanonicalEntityNameAdapter(),
        DuplicateEntityRevealAdapter(),
        WrongEntityTypeAdapter(),
        WrongRelationEndpointAdapter(),
        WrongRelationTypeAdapter(),
        MissingRelationInvalidationAdapter(),
        WrongEventParticipantAdapter(),
        WrongEventTimeAdapter(),
        DuplicateEventIdentityAdapter(),
        ScopeExpansionAdapter(),
        MidWriteRollbackAdapter(),
        CheckpointCrashReplayAdapter(),
    )
}


def _backup_receipt() -> dict[str, Any]:
    """Verify and describe the pinned known-good graph backup before a live case starts.

    Args:
        None; reads the configured backup path and metadata.
    Returns:
        Mapping with configured backup ID, basename, and positive byte size; included under ``report["backup"]``.

    Raises:
        FileNotFoundError: Backup file is missing or empty; live evaluation refuses to proceed.

    Example:
    ``_backup_receipt()`` is checked before seeding the chapter-8 disposable tenant."""
    if not VERIFIED_BACKUP.is_file() or VERIFIED_BACKUP.stat().st_size <= 0:
        raise FileNotFoundError("verified pre-property backup is unavailable")
    return {
        "backup_id": BACKUP_ID,
        "file": VERIFIED_BACKUP.name,
        "size": VERIFIED_BACKUP.stat().st_size,
    }


def _failed_report(
    *, case, planner_result, patch, resolved, raw_before, novel_id, execution,
) -> dict:
    """Build a failure report when planner output contains no executable patch.

    Args:
        case: Gold edit case evaluated for plan/state/trace correctness.
        planner_result: Actual MemoryEditAgent ``AgentResult`` preserving output and usage.
        patch: Proposed patch or ``None`` when the planner submitted none.
        resolved: Gold-symbol-to-UID bindings from this seeded tenant.
        raw_before: Raw extract snapshot captured before any repair execution.
        novel_id: This run's disposable tenant ID.
        execution: Workflow status/phase; planning failure reports ``not_run`` rather than claiming an apply.

    Returns:
        Report with decision fail, serialized case evaluation, unchanged raw digest pair, and backup receipt. It does not perform execution or cleanup; caller's ``finally`` owns cleanup.

    Example:
    When the planner cannot patch the chapter-8 split slot, the report preserves its trace and records execution phase PLANNING with status not_run."""
    evaluated = EditEvaluationRunner.evaluate(
        case, repeat=1, agent_result=planner_result,
        patch=patch or {"operations": []}, resolved_symbols=resolved,
        observations={}, execution=execution,
    )
    return {
        "status": "completed", "decision": "fail", "case": evaluated.to_dict(),
        "fixture": {
            "novel_id": novel_id, "resolved_symbols": resolved,
            "raw_before_digest": payload_digest(raw_before),
            "raw_after_digest": payload_digest(raw_before),
        },
        "backup": _backup_receipt(),
    }


def run_live_case(
    case_id: str,
    manifest_path=DEFAULT_MANIFEST,
    *,
    run_planner=False,
    model=None,
    max_iterations=30,
    memory: MemorySystem | None = None,
) -> dict:
    """Run one Memory Edit case in an isolated tenant and temporary Workspace.

    Args:
        case_id: Exact ID in both the edit manifest and ``ADAPTERS``, such as ``"property-split-employment-slot-ch8"``.
        manifest_path: Versioned edit manifest supplying tcjbf prose, fixture paths, and authority.
        run_planner: Invoke MemoryEditAgent when true; otherwise use the deterministic gold patch but still run the repair executor/oracles.
        model: Optional planner model ID, forwarded only when planner mode is enabled.
        max_iterations: Planner ReAct iteration limit.
        memory: Optional caller-owned MemorySystem. If omitted, create and close one; its unique run tenant is cleaned in either case.

    Returns:
        Report with status/decision, serialized case evaluation, fixture IDs/digests, backup receipt, and cleanup node count. No-patch planner results return a failure report without execution.

    Raises:
        KeyError: Case is absent from the manifest or lacks a registered adapter. Other backup, graph, planner, and cleanup errors propagate after the cleanup attempt.

    Example:
    ``run_live_case("property-split-employment-slot-ch8", run_planner=False)`` repairs 林弦's chapter-8 employment history using the gold patch and real executor; a passing report preserves the property UID and records zero graph-health failures."""
    manifest = EditGoldManifest.load(manifest_path)
    cases = {case.case_id: case for case in manifest.cases()}
    if case_id not in cases:
        raise KeyError(f"unknown edit case: {case_id}")
    if case_id not in ADAPTERS:
        raise KeyError(f"no live adapter for edit case: {case_id}")
    case = cases[case_id]
    adapter = ADAPTERS[case_id]
    backup = _backup_receipt()
    novel_id = f"edit-eval-{case.case_id}-{uuid4().hex[:12]}"
    owns_memory = memory is None
    memory = memory or MemorySystem(embedder=NoopEmbedder())
    report = None
    cleanup_nodes = 0
    try:
        with tempfile.TemporaryDirectory(prefix="novelagi-edit-eval-") as root:
            workspace = WorkspaceManager(Path(root))
            workspace.init_workspace(f"Memory Edit evaluation — {case.case_id}")
            base = CorpusManifest.load(manifest.base_manifest)
            for chapter in sorted(set(case.request["allowed_chapters"])):
                workspace.step_commit_text(
                    chapter, base.volume,
                    base.text_path(chapter).read_text(encoding="utf-8"),
                )

            with memory.session() as graph:
                graph.writer.create_world("W0", novel_id=novel_id)
                seeded = adapter.seed(
                    graph, workspace, case=case, novel_id=novel_id
                )
            for chapter in sorted(set(case.request["allowed_chapters"])):
                if chapter not in workspace.extracts.list_extracts():
                    workspace.step_commit_extract(chapter, [])

            raw_before = _raw_snapshot(workspace)
            resolved = seeded.resolved_symbols
            request = build_edit_request(
                case, novel_id=novel_id, resolved_symbols=resolved
            )
            planner_result = None
            with memory.session() as graph:
                planner_kwargs = {"max_iterations": max_iterations}
                if run_planner:
                    if model:
                        planner_kwargs["model"] = model
                    planner = MemoryEditAgent(
                        graph.reader, workspace, request, **planner_kwargs
                    )
                    planner_result = asyncio.run(planner.invoke(
                        planner.create_invocation(
                            case.request["instruction"], mode="edit",
                            invocation_id="edit-eval-planner-" + uuid4().hex,
                        ),
                        verbose=True,
                    ))
                    patch = planner_result.output.get("patch")
                    if patch is None:
                        report = _failed_report(
                            case=case, planner_result=planner_result, patch=None,
                            resolved=resolved, raw_before=raw_before,
                            novel_id=novel_id,
                            execution={"status": "not_run", "phase": "PLANNING"},
                        )
                        return report
                    bundle = patch.evidence_bundle
                else:
                    planner = MemoryEditAgent(
                        graph.reader, workspace, request,
                        llm=ScriptedModelGateway([]), **planner_kwargs,
                    )
                    bundle = planner.build_evidence_bundle()
                    patch = adapter.gold_patch(
                        case=case, request=request, bundle=bundle,
                        seeded=seeded, novel_id=novel_id,
                    )

            case_execution = adapter.execute(
                workspace, memory, request=request, patch=patch, seeded=seeded
            )
            applied = case_execution.applied
            replay = case_execution.replay
            raw_after = _raw_snapshot(workspace)
            observations = adapter.observe(
                memory, workspace, seeded=seeded, novel_id=novel_id
            )
            health = TenantGraphHealthEvaluator(memory.inspector).evaluate(
                SimpleNamespace(novel_id=novel_id)
            )
            observations.update({
                "raw_extract_immutable": (
                    payload_digest(raw_before) == payload_digest(raw_after)
                ),
                "outside_scope_changes": 0,
                "graph_health_failures": sum(
                    finding.status == EvaluationStatus.FAIL for finding in health
                ),
            })
            if replay is not None:
                observations["idempotent_replay"] = (
                    replay.recovery_actions == ("idempotent_replay",)
                )
            if planner_result is None:
                planner_result = AgentResult(
                    status="completed", answer="deterministic gold patch",
                    usage=Usage(), iterations=0,
                    output={
                        "run_id": "deterministic-" + case.case_id,
                        "invocation_id": patch.patch_id, "model_calls": 0,
                        "model_turns": [], "tool_calls": [],
                    },
                )
            evaluated = EditEvaluationRunner.evaluate(
                case, repeat=1, agent_result=planner_result, patch=patch,
                resolved_symbols=resolved, observations=observations,
                execution={
                    "status": applied.status, "phase": applied.phase,
                    "graph_changes": dict(applied.graph_changes),
                    "recovery_actions": list(applied.recovery_actions),
                    "replay_recovery_actions": (
                        list(replay.recovery_actions) if replay is not None else []
                    ),
                    "error": applied.error,
                },
            )
            report = {
                "status": "completed", "decision": evaluated.decision,
                "case": evaluated.to_dict(),
                "fixture": {
                    "novel_id": novel_id, "resolved_symbols": resolved,
                    "raw_before_digest": payload_digest(raw_before),
                    "raw_after_digest": payload_digest(raw_after),
                },
                "backup": backup,
            }
            return report
    finally:
        try:
            cleanup_nodes = _cleanup(memory, novel_id)
        finally:
            if owns_memory:
                memory.close()
        if report is not None:
            report["fixture"]["cleanup_nodes"] = cleanup_nodes


def _write_report(report: Mapping[str, Any], output: str | None) -> None:
    """Encode the live result as stable JSON, optionally persisting it before printing.

    Args:
        report: JSON-serializable report mapping returned by ``run_live_case``, including case, fixture, and backup sections.
        output: Optional destination filename; parent directories are created and a temporary sibling is replaced atomically.

    Returns:
        None; prints JSON. When output is set, it writes UTF-8 first; a Windows console encoding failure only escapes Unicode in the printed copy.

    Example:
    ``_write_report(report, "evaluation/reports/edit-property-split.json")`` persists and prints the chapter-8 repair report."""
    encoded = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if output:
        path = Path(output).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(path)
    try:
        print(encoded)
    except UnicodeEncodeError:
        # Windows consoles commonly default to GBK. Preserve the UTF-8 report on
        # disk and make the terminal fallback lossless via escaped code points.
        print(encoded.encode("ascii", errors="backslashreplace").decode("ascii"))


def main(argv=None) -> int:
    """Parse CLI arguments, run one/all live cases, emit the report, and return a process status.

    Args:
        argv: Optional argument strings excluding executable name; ``None`` lets argparse read process arguments.

    Returns:
        Exit code 0 when the selected report or every ``--all`` case passes; 1 when any case fails.

    Example:
    ``main(["--case", "property-split-employment-slot-ch8"])`` runs the deterministic chapter-8 repair and returns 0 only when its plan/state gates pass."""
    parser = argparse.ArgumentParser(description="Run scoped Memory Edit live gates")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--case", choices=sorted(ADAPTERS), default=SplitPropertySlotAdapter.case_id)
    parser.add_argument("--all", action="store_true", help="run every live case adapter")
    parser.add_argument("--output")
    parser.add_argument(
        "--planner", action="store_true",
        help="let MemoryEditAgent investigate and submit instead of using gold",
    )
    parser.add_argument("--model", default="")
    parser.add_argument("--max-iterations", type=int, default=30)
    args = parser.parse_args(argv)
    case_ids = sorted(ADAPTERS) if args.all else [args.case]
    shared_memory = MemorySystem(embedder=NoopEmbedder()) if args.all else None
    try:
        reports = [
            run_live_case(
                case_id, args.manifest, run_planner=args.planner,
                model=args.model or None, max_iterations=args.max_iterations,
                memory=shared_memory,
            )
            for case_id in case_ids
        ]
    finally:
        if shared_memory is not None:
            shared_memory.close()
    report = reports[0] if len(reports) == 1 else {
        "status": "completed",
        "decision": "pass" if all(item["decision"] == "pass" for item in reports) else "fail",
        "cases": reports,
    }
    _write_report(report, args.output)
    return 0 if report["decision"] == "pass" else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
