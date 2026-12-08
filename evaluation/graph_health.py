"""Tenant-scoped graph health checks for the ADR-0008 production schema."""

from __future__ import annotations

from evaluation.contracts import (
    EvaluationFinding,
    EvaluationPhase,
    EvaluationStatus,
    EvaluatorSpec,
)


_CHECKS = (
    (
        "entity_uid_duplicates",
        True,
        """
        MATCH (e:Entity {novel_id: $novel_id})
        WITH e.uid AS uid, count(*) AS count WHERE count > 1
        RETURN uid, count ORDER BY count DESC LIMIT 20
        """,
    ),
    (
        "cross_novel_entity_edges",
        True,
        """
        MATCH (a:Entity {novel_id: $novel_id})-[r]->(b:Entity)
        WHERE b.novel_id <> $novel_id OR b.novel_id IS NULL
        RETURN a.uid AS source_uid, type(r) AS relation, b.uid AS target_uid,
               b.novel_id AS target_novel LIMIT 20
        """,
    ),
    (
        "semantic_edge_scope_mismatch",
        True,
        """
        MATCH (a:Entity {novel_id: $novel_id})-[r]->(b:Entity {novel_id: $novel_id})
        WHERE r.novel_id IS NULL OR r.novel_id <> $novel_id
        RETURN r.uid AS uid, type(r) AS relation, r.novel_id AS edge_novel LIMIT 20
        """,
    ),
    (
        "semantic_edge_world_missing",
        True,
        """
        MATCH (a:Entity {novel_id: $novel_id})-[r]->(b:Entity {novel_id: $novel_id})
        WHERE r.world_id IS NULL OR trim(toString(r.world_id)) = ''
        RETURN r.uid AS uid, type(r) AS relation LIMIT 20
        """,
    ),
    (
        "dangling_aliases",
        True,
        """
        MATCH (a:Alias {novel_id: $novel_id})
        WHERE NOT (a)<-[:HAS_ALIAS]-(:Entity {novel_id: $novel_id})
        RETURN a.uid AS uid, a.name AS name LIMIT 20
        """,
    ),
    (
        "dangling_property_history",
        True,
        """
        MATCH (h:PropHistory {novel_id: $novel_id})
        WHERE NOT (h)<-[:HAS_HISTORY]-(:Entity {novel_id: $novel_id})
        RETURN h.property_uid AS property_uid, h.entity_uid AS entity_uid LIMIT 20
        """,
    ),
    (
        "property_slot_identity_missing",
        True,
        """
        MATCH (h:PropHistory {novel_id: $novel_id})
        WHERE h.property_uid IS NULL OR trim(toString(h.property_uid)) = ''
           OR h.entity_uid IS NULL OR trim(toString(h.entity_uid)) = ''
           OR h.world_id IS NULL OR trim(toString(h.world_id)) = ''
           OR h.canonical_key IS NULL OR trim(toString(h.canonical_key)) = ''
        RETURN h.property_uid AS property_uid, h.entity_uid AS entity_uid,
               h.world_id AS world_id, h.canonical_key AS canonical_key LIMIT 20
        """,
    ),
    (
        "property_slot_scope_mismatch",
        True,
        """
        MATCH (e:Entity {novel_id: $novel_id})-[:HAS_HISTORY]->(h:PropHistory)
        WHERE h.novel_id <> $novel_id OR h.entity_uid <> e.uid
        RETURN e.uid AS entity_uid, h.property_uid AS property_uid,
               h.novel_id AS property_novel, h.entity_uid AS property_entity LIMIT 20
        """,
    ),
    (
        "property_uid_duplicates",
        True,
        """
        MATCH (h:PropHistory {novel_id: $novel_id})
        WITH h.property_uid AS property_uid, count(*) AS count WHERE count > 1
        RETURN property_uid, count ORDER BY count DESC LIMIT 20
        """,
    ),
    (
        "property_active_name_collisions",
        True,
        """
        MATCH (h:PropHistory {novel_id: $novel_id})
        UNWIND [h.canonical_key] + coalesce(h.active_aliases, []) AS active_name
        WITH h.entity_uid AS entity_uid, h.world_id AS world_id, active_name,
             collect(DISTINCT h.property_uid) AS property_uids
        WHERE active_name IS NOT NULL AND trim(toString(active_name)) <> ''
          AND size(property_uids) > 1
        RETURN entity_uid, world_id, active_name, property_uids LIMIT 20
        """,
    ),
    (
        "property_alias_state_invalid",
        True,
        """
        MATCH (h:PropHistory {novel_id: $novel_id})
        WITH h, coalesce(h.active_aliases, []) AS active,
             coalesce(h.deprecated_aliases, []) AS deprecated
        WHERE h.canonical_key IN active OR h.canonical_key IN deprecated
           OR any(name IN active WHERE name IN deprecated)
        RETURN h.property_uid AS property_uid, h.canonical_key AS canonical_key,
               active, deprecated LIMIT 20
        """,
    ),
    (
        "property_legacy_edge_metadata",
        True,
        """
        MATCH (:Entity {novel_id: $novel_id})-[r:HAS_HISTORY]->(h:PropHistory)
        WHERE r.prop_key IS NOT NULL OR r.world_id IS NOT NULL OR h.prop_key IS NOT NULL
        RETURN h.property_uid AS property_uid, r.prop_key AS edge_prop_key,
               r.world_id AS edge_world_id, h.prop_key AS node_prop_key LIMIT 20
        """,
    ),
    (
        "surface_collisions",
        False,
        """
        MATCH (e:Entity {novel_id: $novel_id})
        OPTIONAL MATCH (e)-[:HAS_ALIAS]->(a:Alias {novel_id: $novel_id})
        WITH e, [e.name] + collect(a.name) AS surfaces
        UNWIND surfaces AS surface
        WITH surface, collect(DISTINCT e.uid) AS uids
        WHERE surface IS NOT NULL AND size(uids) > 1
        RETURN surface, uids LIMIT 20
        """,
    ),
)


class TenantGraphHealthEvaluator:
    """Evaluate tenant-local graph invariants through a scoped read port.

    Each query is constrained by the committed chapter's ``novel_id``. Required
    identity, alias, edge-scope, and property-history checks produce FAIL when
    rows are found; surface collisions are advisory and produce WARN. The read
    session is closed before findings are returned.

    Args:
        inspector: GraphMemory inspection port whose ``session(novel_id)``
            context manager provides ``run(query).data()``. Pass the
            novel-scoped ``memory.inspector`` used by evaluation runtime.

    Returns:
        Evaluator instance with a required POST_FINALIZE spec and a 30-second
        timeout; it opens no session until ``evaluate`` runs.

    Example:
        ``TenantGraphHealthEvaluator(memory.inspector)`` registers the
        POST_FINALIZE graph check for a committed ``tcjbf`` chapter; its
        evaluator spec is required with a 30-second timeout."""

    spec = EvaluatorSpec(
        "core.tenant_graph_health",
        EvaluationPhase.POST_FINALIZE,
        required=True,
        timeout_seconds=30.0,
    )

    def __init__(self, inspector):
        """Create a graph-health evaluator over a scoped inspection port.

        Args:
            inspector: GraphMemory inspection port bound to the application's
                database access, exposing ``session(novel_id)`` as a context
                manager. For the production ``tcjbf`` run, pass
                ``memory.inspector`` so each query opens a session scoped to
                ``"tcjbf"``.

        Returns:
            None. Stores the read port as ``self.inspector``; it does not open a
            database session until ``evaluate`` is called.

        Example:
            ``evaluator = TenantGraphHealthEvaluator(memory.inspector)`` keeps
            the same scoped inspector for each POST_FINALIZE bundle."""

        self.inspector = inspector

    def evaluate(self, bundle):
        """Return one finding per tenant-scoped graph health check.

        Args:
            bundle: POST_FINALIZE evaluation bundle whose non-empty ``novel_id``
                scopes every query. For chapter 12 of ``tcjbf``, the caller
                passes ``EvaluationBundle(EvaluationPhase.POST_FINALIZE,
                "run-tcjbf-ch12", novel_id="tcjbf", chapter_id="ch.12",
                primary_world_id="W0", active_world_ids=("W0",))``.

        Returns:
            Thirteen ``EvaluationFinding`` records, one for each registered graph invariant. A clean ``tcjbf`` graph yields thirteen PASS findings with ``metrics={"sample_count": 0}``; a duplicate UID yields a FAIL finding in ``entity_uid_duplicates`` and includes the conflicting rows as evidence.

        Raises:
            ValueError: If the bundle has no novel scope; the evaluator must never run an unscoped health query.

        Example:
            In the POST_FINALIZE evaluator run for ``tcjbf`` chapter 12,
            ``evaluator.evaluate(bundle)`` returns thirteen findings. A clean
            graph gives PASS with ``{"sample_count": 0}`` for each dimension;
            duplicate entity UIDs produce a blocking FAIL with sampled rows in
            ``evidence``. The inspection session closes before return."""

        if not bundle.novel_id:
            raise ValueError("tenant graph health requires novel_id")
        findings = []
        with self.inspector.session(bundle.novel_id) as session:
            for dimension, blocking, query in _CHECKS:
                rows = session.run(query).data()
                if rows:
                    status = EvaluationStatus.FAIL if blocking else EvaluationStatus.WARN
                    message = f"{len(rows)} issue sample(s) found"
                else:
                    status = EvaluationStatus.PASS
                    message = "no issues found"
                findings.append(EvaluationFinding(
                    evaluator_id=self.spec.evaluator_id,
                    dimension=dimension,
                    status=status,
                    message=message,
                    metrics={"sample_count": len(rows)},
                    evidence=tuple(_safe_row(row) for row in rows),
                ))
        return findings


def _safe_row(row):
    """Keep scalar and sequence evidence fields from a database result row.

    Args:
        row: Mapping-like record returned by ``session.run(query).data()``;
            for example, the duplicate-UID query returns rows with ``uid`` and
            ``count``, while the cross-novel-edge query returns source/target
            UIDs, relation, and target novel ID.

    Returns:

        New dictionary containing only values that are JSON-friendly scalars or
        lists/tuples; unsupported object-valued fields are omitted. The helper
        does not recursively sanitize nested objects.

    Example:
        Given a duplicate UID record ``{"uid": "E-chen", "count": 2}``,
        ``_safe_row(record)`` returns the same two fields for finding evidence;
        a driver-specific node value is omitted."""
    return {
        str(key): value
        for key, value in dict(row).items()
        if value is None or isinstance(value, (str, int, float, bool, list, tuple))
    }
