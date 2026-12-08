"""One-off migration for ADR-0011: give existing `:Label` nodes a `novel_id`.

Label nodes used to be keyed by name alone, so every novel that produced a given
label converged on one node.  After ADR-0011 the key is `(name, novel_id)`.  Existing
nodes therefore need to be split — one per owning novel — and their `HAS_LABEL` edges
rewired, or new writes would silently create a second, parallel node and leave the old
one behind as unreachable-but-present debris.

This is deliberately an explicit, callable step rather than something that happens on
import: it rewrites data, and the project's rule is that discarding or reshaping data
must be announced rather than arrive as a side effect.

Ownership is derived from the entities that point at a label, which is authoritative —
an entity always carries its own `novel_id`.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def audit_unscoped_labels(session) -> dict:
    """Audit database-wide for legacy label nodes without a ``novel_id``; this is a read-only report and does not scope to one novel.

    Args:
        session: Open Neo4j session used for the database-wide label audit; this function does not close it.

    Returns:

        Mapping with ``unscoped_labels`` count, orphan and shared-across-novel lists, plus ``details`` entries containing label name, owning novel IDs and holder count.

    Example:
        ``with driver.session() as migration_session: report = audit_unscoped_labels(migration_session)`` reports legacy labels before running the ADR-0011 migration."""

    rows = session.run(
        """
        MATCH (l:Label)
        WHERE l.novel_id IS NULL
        OPTIONAL MATCH (n:Entity)-[:HAS_LABEL]->(l)
        RETURN l.name AS name,
               collect(DISTINCT n.novel_id) AS novels,
               count(n) AS holders
        ORDER BY name
        """
    ).data()
    unscoped = [
        {
            "name": row["name"],
            "novels": sorted(item for item in row["novels"] if item),
            "holders": int(row["holders"]),
        }
        for row in rows
    ]
    return {
        "unscoped_labels": len(unscoped),
        "orphans": [item for item in unscoped if item["holders"] == 0],
        "shared_across_novels": [item for item in unscoped if len(item["novels"]) > 1],
        "details": unscoped,
    }


def migrate_labels(session, *, delete_orphans: bool = False, dry_run: bool = True) -> dict:
    """Migrate database-wide legacy label nodes by assigning their owning ``novel_id`` or splitting shared labels and rewiring each owning entity edge.

    `dry_run=True` (the default) reports what would change and writes nothing.
    `delete_orphans` additionally removes legacy label nodes that no entity points at;
    they are unreachable, but they are still someone's leftovers, so removing them is
    opt-in.

    Args:
        session: Open Neo4j session used for the database-wide label audit; this function does not close it.
        delete_orphans: Whether to delete legacy labels with no entity holders; defaults false because orphan deletion discards stored nodes.
        dry_run: Whether to return the proposed counts without writing; defaults true and must be disabled to apply the migration.

    Returns:

        With ``dry_run=True``, a mapping with ``dry_run``, ``before``, ``would_scope``, ``would_split`` and optional ``would_delete_orphans`` counts. An applied run also reports ``scoped``, ``split``, ``orphans_deleted`` and ``after``.

    Example:
        ``with driver.session() as migration_session: plan = migrate_labels(migration_session, delete_orphans=False, dry_run=True)`` previews label scoping/splitting and leaves every graph node untouched."""

    report = audit_unscoped_labels(session)
    plan = {
        "scoped": 0, "split": 0, "orphans_deleted": 0,
        "dry_run": dry_run, "before": report["unscoped_labels"],
    }
    if dry_run:
        plan["would_scope"] = sum(1 for item in report["details"] if len(item["novels"]) == 1)
        plan["would_split"] = len(report["shared_across_novels"])
        plan["would_delete_orphans"] = len(report["orphans"]) if delete_orphans else 0
        return plan

    for item in report["details"]:
        name, novels = item["name"], item["novels"]
        if not novels:
            if delete_orphans:
                session.run(
                    "MATCH (l:Label {name: $name}) WHERE l.novel_id IS NULL DETACH DELETE l",
                    name=name,
                )
                plan["orphans_deleted"] += 1
            continue

        # The common case: one owner, so the node can simply be labelled in place.
        if len(novels) == 1:
            session.run(
                """
                MATCH (l:Label {name: $name}) WHERE l.novel_id IS NULL
                SET l.novel_id = $novel_id
                """,
                name=name, novel_id=novels[0],
            )
            plan["scoped"] += 1
            continue

        # Genuinely shared: create one node per novel and move that novel's edges onto it.
        for novel_id in novels:
            session.run(
                """
                MATCH (legacy:Label {name: $name}) WHERE legacy.novel_id IS NULL
                MERGE (scoped:Label {name: $name, novel_id: $novel_id})
                WITH legacy, scoped
                MATCH (n:Entity {novel_id: $novel_id})-[r:HAS_LABEL]->(legacy)
                CREATE (n)-[copy:HAS_LABEL]->(scoped)
                SET copy = properties(r)
                DELETE r
                """,
                name=name, novel_id=novel_id,
            )
        session.run(
            """
            MATCH (l:Label {name: $name})
            WHERE l.novel_id IS NULL AND NOT (l)<-[:HAS_LABEL]-()
            DETACH DELETE l
            """,
            name=name,
        )
        plan["split"] += 1

    plan["after"] = audit_unscoped_labels(session)["unscoped_labels"]
    logger.info("label migration: %s", plan)
    return plan
