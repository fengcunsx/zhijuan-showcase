import logging
from neo4j import Session

import graphMemory.config as config

logger = logging.getLogger(__name__)

INDEX_CYPHERS = [
    # Unique constraint
    "CREATE CONSTRAINT entity_uid IF NOT EXISTS FOR (n:Entity) REQUIRE n.uid IS UNIQUE",
    "CREATE CONSTRAINT novel_id IF NOT EXISTS FOR (n:Novel) REQUIRE n.novel_id IS UNIQUE",
    "CREATE CONSTRAINT world_scope IF NOT EXISTS FOR (w:World) REQUIRE (w.novel_id, w.local_world_id) IS UNIQUE",
    "CREATE CONSTRAINT world_storage_id IF NOT EXISTS FOR (w:World) REQUIRE w.world_id IS UNIQUE",
    "CREATE CONSTRAINT orchestration_commit_key IF NOT EXISTS FOR (c:OrchestrationCommit) REQUIRE c.idempotency_key IS UNIQUE",
    "CREATE CONSTRAINT property_uid IF NOT EXISTS FOR (h:PropHistory) REQUIRE h.property_uid IS UNIQUE",
    "CREATE CONSTRAINT entity_merge_scope IF NOT EXISTS FOR (m:EntityMergeRedirect) REQUIRE (m.novel_id, m.world_id, m.absorbed_uid) IS UNIQUE",
    # Regular indexes
    "CREATE INDEX entity_name IF NOT EXISTS FOR (n:Entity) ON (n.name)",
    "CREATE INDEX entity_type IF NOT EXISTS FOR (n:Entity) ON (n.type)",
    "CREATE INDEX entity_novel IF NOT EXISTS FOR (n:Entity) ON (n.novel_id)",
    "CREATE INDEX alias_name IF NOT EXISTS FOR (n:Alias) ON (n.name)",
    "CREATE INDEX alias_novel IF NOT EXISTS FOR (n:Alias) ON (n.novel_id)",
    # Fulltext indexes
    "CREATE FULLTEXT INDEX entity_search IF NOT EXISTS FOR (n:Entity) ON EACH [n.name, n.summary] OPTIONS {indexConfig: {`fulltext.analyzer`: 'cjk'}}",
    "CREATE FULLTEXT INDEX alias_name_search IF NOT EXISTS FOR (n:Alias) ON EACH [n.name] OPTIONS {indexConfig: {`fulltext.analyzer`: 'cjk'}}",
    # PropHistory lookup
    "CREATE INDEX prophistory_entity_uid IF NOT EXISTS FOR (h:PropHistory) ON (h.entity_uid)",
    "CREATE INDEX prophistory_scope_key IF NOT EXISTS FOR (h:PropHistory) ON (h.novel_id, h.entity_uid, h.world_id, h.canonical_key)",
]


def ensure_indexes(session: Session) -> None:
    """Ensure required graph schema and best-effort vector search support.

    Required constraints and indexes fail closed: an unexpected Neo4j error is
    raised with the failing Cypher statement instead of being logged and
    ignored. The vector index remains optional because Neo4j Community Edition
    may not support it.

    Args:
        session: Neo4j session used for schema setup when MemorySystem initializes its graph driver; the helper does not close the session.

    Returns:

        None after all required statements have succeeded.

    Raises:
        RuntimeError: If a required constraint or index cannot be created or
        verified.

    Example:
        ``with driver.session() as schema_session: ensure_indexes(schema_session)`` ensures required entity/world indexes before chapter reads and writes begin."""
    for cypher in INDEX_CYPHERS:
        try:
            session.run(cypher).consume()
            logger.info(f"Index ensured: {cypher[:60]}...")
        except Exception as exc:
            if "already exists" in str(exc).lower() or "equivalent" in str(exc).lower():
                logger.debug(f"Index already exists, skipping: {cypher[:60]}...")
            else:
                raise RuntimeError(
                    f"required graph schema setup failed for {cypher!r}: {exc}"
                ) from exc

    # Vector index — may fail on Community Edition
    try:
        session.run(f"""
            CREATE VECTOR INDEX entity_vector IF NOT EXISTS
            FOR (n:Entity) ON n.embedding
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {config.EMBEDDING_DIMENSIONS},
                `vector.similarity_function`: 'cosine'
            }}}}
        """).consume()
        logger.info("Vector index ensured.")
    except Exception as exc:
        msg = str(exc).lower()
        if "enterprise" in msg or "vector" in msg:
            logger.warning(
                "Vector index requires Neo4j Enterprise. Semantic search (tier 4) will be unavailable."
            )
        else:
            logger.warning(f"Vector index creation note: {exc}")
