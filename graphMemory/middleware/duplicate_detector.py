from neo4j import Session

from graphMemory.models.dataclasses import FactInfo
from graphMemory.models.registry import RELATION_REGISTRY
from graphMemory.extraction import InferredReading


def check_duplicate_edge(
    session: Session,
    source_uid: str,
    target_uid: str,
    relation: str,
    role: str = "",
    world_id: str = "",
    *,
    novel_id: str,
    reading: InferredReading | None = None,
) -> FactInfo | None:
    """Check for an exact duplicate within one novel tenant.

    Args:
        session: Open Neo4j session supplied by the caller; this lookup does not commit or close it.
        source_uid: UID of the relationship source entity; e.g. ``source_uid="uid-linye-01"``.
        target_uid: UID of the relationship target entity; for a chapter-12 林越-to-方源 relation use ``target_uid="uid-fangyuan-02"``.
        relation: Exact relationship type accepted by ``RELATION_REGISTRY``; e.g. ``relation="KNOWS"`` for a known-person relation.
        role: Exact role string stored on the edge; pass ``""`` when the relation has no role.
        world_id: If set, only match edges in the same world. If empty, matches any world; e.g. ``world_id="W0"``.
        novel_id: Novel tenant that owns both endpoints and the relationship; e.g. ``novel_id="tcjbf"``.
        reading: Inferred assertion identity. Only an inferred edge with the same
            description can duplicate this reading; other interpretations coexist.

    Returns:

        Existing fact information, or ``None`` when no exact duplicate exists.

    Example:
        ``result = check_duplicate_edge(session=graph_read_session, source_uid="uid-linye-01", target_uid="uid-fangyuan-02", relation="KNOWS", role="", world_id="W0", novel_id="tcjbf")``"""

    if relation not in RELATION_REGISTRY:
        return None

    world_filter = "AND r.world_id = $world_id" if world_id else ""
    reading_filter = (
        "AND coalesce(r.status, CASE WHEN $compare_description THEN '' ELSE 'narrated' END) = $status "
        "AND coalesce(r.speaker, '') = $speaker AND coalesce(r.addressee, '') = $addressee "
        "AND (NOT $compare_description OR coalesce(r.description, '') = $reading)"
    )

    # Relationship type cannot be parameterized in Cypher — safe because validated against REGISTRY
    result = session.run(
        f"""
        MATCH (a:Entity {{uid: $source_uid, novel_id: $novel_id}})
              -[r:`{relation}`]->
              (b:Entity {{uid: $target_uid, novel_id: $novel_id}})
        WHERE r.novel_id = $novel_id
          AND r.is_valid = true AND r.role = $role {world_filter} {reading_filter}
        RETURN r.uid AS uid, r.role AS role, r.description AS description,
               r.valid_from AS valid_from, r.valid_until AS valid_until, r.is_valid AS is_valid,
               r.world_id AS world_id,
               a.uid AS source_uid, a.name AS source_name,
               b.uid AS target_uid, b.name AS target_name
        """,
        source_uid=source_uid,
        target_uid=target_uid,
        role=role,
        world_id=world_id,
        novel_id=novel_id,
        reading=reading.description if reading is not None else "",
        compare_description=reading is not None,
        status=reading.status if reading is not None else "narrated",
        speaker=reading.speaker if reading is not None else "",
        addressee=reading.addressee if reading is not None else "",
    )
    record = result.single()
    if record is None:
        return None

    data = dict(record)
    return FactInfo(
        uid=data["uid"],
        direction="outgoing",
        relation=relation,
        role=data["role"] or "",
        description=data["description"] or "",
        source={"uid": data["source_uid"], "name": data["source_name"]},
        target={"uid": data["target_uid"], "name": data["target_name"]},
        valid_from=data["valid_from"] or "",
        valid_until=data["valid_until"] or "",
        is_valid=data["is_valid"] if data["is_valid"] is not None else True,
    )
