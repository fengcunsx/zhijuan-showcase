"""Unified entry point for the scoped graph-memory APIs.

Example:

    from graphMemory.memory_system import MemorySystem

    memory = MemorySystem()
    novel_id = "demo-novel"
    with memory.session() as session:
        match = session.reader.search("方源", novel_id=novel_id)
        uid = match["match"]["uid"]
        session.reader.recall(uid, novel_id=novel_id, world_id="W0")
        session.writer.add_entity(
            "新角色", "人物", novel_id=novel_id, world_id="W0"
        )
    memory.close()
"""

from graphMemory.db.connection import create_driver, get_connection
from graphMemory.db.indexes import ensure_indexes
from graphMemory.embedding.embedder import get_embedder
from graphMemory.inspection import MemoryAdmin, MemoryInspector
from graphMemory.maintenance import GraphMaintenance
from graphMemory.middleware.transaction import (
    ChapterTransactionScope,
    DirectWriteContext,
    DirectWritePlanExecutor,
)
from graphMemory.tools.memory_reader import MemoryReader
from graphMemory.tools.memory_writer import MemoryWriter


class _MemorySession:
    """Reader, writer, and maintenance facades sharing one Neo4j session.

    Args:
        session: Neo4j session created by ``MemorySystem.session()``; the facade closes it when its context exits.
        driver: Neo4j driver used for direct write execution; it remains owned by ``MemorySystem``.
        embedder: Embedder shared by the reader and maintenance facades for this session.

    Example:
        ``with memory.session() as graph: facts = graph.reader.get_facts("uid-linye-01", novel_id="tcjbf", world_id="W0")``"""

    def __init__(self, session, driver, embedder):
        """Build facades over one read session and an explicit write executor.

        Args:
            session: Open Neo4j session for scoped reads and write preflight; the facade uses it until context exit.
            driver: Neo4j driver used to execute direct write plans; session cleanup does not close the MemorySystem-owned driver.
            embedder: Embedder used by semantic graph reads; it may be ``None`` when semantic search is disabled.

        Returns:

            ``None`` value

        Example:
            ``with memory.session() as graph: entity = graph.reader.get_entity("uid-linye-01", novel_id="tcjbf")``"""

        context = DirectWriteContext(
            session,
            DirectWritePlanExecutor(driver, embedder),
        )
        self.reader = MemoryReader(context, embedder)
        self.writer = MemoryWriter(context)
        self.maintenance = GraphMaintenance(context, embedder)
        self._session = session

    def __enter__(self):
        """Return the active graph-memory session facade.

        Returns:

            The same session facade, so callers can access its ``reader``, ``writer`` and ``maintenance`` attributes.

        Example:
            ``with memory.session() as graph: facts = graph.reader.get_facts("uid-linye-01", novel_id="tcjbf", world_id="W0")``"""

        return self

    def __exit__(self, *args):
        """Close the owned Neo4j read session.

        Args:
            *args: Context-manager exception information, when present.

        Returns:

            ``None`` value

        Example:
            ``result = __exit__()``
            ``__exit__()``"""

        self._session.close()


class _ChapterMemoryUnit:
    """Reader and writer facades backed by one explicit chapter transaction.

    Args:
        driver: Neo4j driver used for direct write execution; it remains owned by ``MemorySystem``.
        embedder: Embedder shared by the reader and maintenance facades for this session.

    Example:
        ``with memory.chapter_unit_of_work() as chapter: warnings = chapter.commit()`` commits the chapter transaction through its context-managed unit of work."""

    def __init__(self, driver, embedder):
        """Open one explicit transaction for a chapter saga.

        Args:
            driver: Neo4j driver used to create the transaction session; e.g. ``driver=driver``.
            embedder: Embedder used by semantic graph reads; it may be ``None`` when semantic search is disabled.

        Returns:

            ``None`` value

        Example:
            ``with memory.chapter_unit_of_work() as chapter: chapter.writer.set_property("uid-linye-01", "mood", "警觉", novel_id="tcjbf", world_id="W0", chapter="ch.00012")``"""

        self._session = driver.session()
        self._scope = ChapterTransactionScope(self._session, embedder)
        self.reader = MemoryReader(self._scope, embedder)
        self.writer = MemoryWriter(self._scope)

    def __enter__(self):
        """Return the open chapter unit of work.

        Returns:

            The same session facade, so callers can access its ``reader``, ``writer`` and ``maintenance`` attributes.

        Example:
            ``with memory.session() as graph: facts = graph.reader.get_facts("uid-linye-01", novel_id="tcjbf", world_id="W0")``"""

        return self

    def mark_commit(self, **metadata) -> None:
        """Record the metadata required before committing the chapter unit.

        Args:
            metadata: Required orchestration marker fields accepted by ``ChapterTransactionScope.mark_commit``: ``idempotency_key``, ``run_id``, ``chapter_id``, ``novel_id``, ``primary_world_id``, ``active_world_ids``, ``workspace_base``, ``workspace_commit`` and ``change_digest``; these are persisted with the graph commit.

        Returns:

            ``None`` value

        Example:
            ``chapter.mark_commit(idempotency_key="op1", run_id="run-tcjbf-ch12", chapter_id="ch.00012", novel_id="tcjbf", primary_world_id="W0", active_world_ids=("W0",), workspace_base="7f3b6a12d0ec7a572f71a941e48e74c3159a3cf2", workspace_commit="bf2e8b75e3e9c342bd42b27f2cfe202805f2d4d2", change_digest="0" * 64)``"""
        self._scope.mark_commit(**metadata)

    def commit(self) -> list[dict]:
        """Commit the chapter transaction and return its change records.

        Returns:

            ``list[dict]`` value

        Example:
            ``warnings = chapter.commit()`` returns deferred audit/embedding warning mappings after graph truth commits."""
        return self._scope.commit()

    def rollback(self) -> None:
        """Roll back the chapter transaction.

        Returns:

            ``None`` value

        Example:
            ``chapter.rollback()`` rolls back the still-open chapter transaction; it is a no-op after the unit is closed."""
        self._scope.rollback()

    @property
    def committed(self) -> bool:
        """Whether the chapter unit has already committed.

        Returns:

            ``bool`` value

        Example:
            ``if chapter.committed: print("chapter graph transaction committed")``"""
        return self._scope.committed

    def __exit__(self, exc_type, exc, traceback):
        """Roll back uncommitted work and close the owned session.

        Args:
            exc_type: Exception class from the context body, or ``None`` when it exited normally.
            exc: Exception instance from the context body, or ``None`` when it exited normally.
            traceback: Traceback associated with ``exc``, if any.

        Returns:

            ``None`` value

        Example:
            ``with memory.chapter_unit_of_work() as chapter: chapter.writer.set_property("uid-linye-01", "mood", "警觉", novel_id="tcjbf", world_id="W0", chapter="ch.00012")`` rolls back automatically if the body exits before ``commit()``."""

        try:
            if not self._scope.committed:
                self._scope.rollback()
        finally:
            self._session.close()


class MemorySystem:
    """Top-level scoped Graph Memory entry point.

    Args:
        embedder: Optional embedder shared with readers; omit it to use the configured default.
        driver: Optional caller-owned Neo4j driver; when supplied, ``close()`` leaves it open.

    Example:
        ``memory = MemorySystem(); with memory.session() as graph: entity = graph.reader.get_entity("uid-linye-01", novel_id="tcjbf")``"""

    def __init__(self, *, embedder=None, driver=None):
        """Open the configured GraphMemory driver and initialize its schema.

        Args:
            embedder: Optional embedder for graph read projections; omit it to use the configured embedder.
            driver: Optional caller-owned Neo4j driver. When omitted, this instance creates and owns its driver; only an owned driver is closed by ``close()``.

        Returns:

            ``None`` value

        Example:
            ``memory = MemorySystem(driver=neo4j_driver); with memory.session() as graph: graph.reader.get_entity("uid-linye-01", novel_id="tcjbf")``"""

        self._owns_driver = driver is None
        self._driver = driver or create_driver()
        self._bind_graph_ports()
        self.embedder = embedder if embedder is not None else get_embedder()
        with self._driver.session() as session:
            ensure_indexes(session)

    def session(self) -> _MemorySession:
        """Open a read/write session as a context manager.

        Returns:

            A session exposing scoped reader, writer, and maintenance facades.

        Example:
            ``with memory.session() as graph: facts = graph.reader.get_facts("uid-linye-01", novel_id="tcjbf", world_id="W0")``"""
        return _MemorySession(self._driver.session(), self._driver, self.embedder)

    def chapter_unit_of_work(self) -> _ChapterMemoryUnit:
        """Open a caller-controlled transaction for a complete chapter saga.

        Returns:

            A chapter unit whose ``commit`` and ``rollback`` methods control the
            transaction boundary.

        Example:
            ``with memory.chapter_unit_of_work() as chapter: changes = chapter.writer.set_property("uid-linye-01", "mood", "警觉", novel_id="tcjbf", world_id="W0", chapter="ch.00012"); warnings = chapter.commit()``"""
        return _ChapterMemoryUnit(self._driver, self.embedder)

    def get_orchestration_commit(
        self,
        novel_id: str,
        idempotency_key: str,
    ) -> dict | None:
        """Return the durable commit marker for an idempotency key, if present.

        Args:
            novel_id: Novel tenant that owns the orchestration marker; e.g. ``novel_id="tcjbf"``.
            idempotency_key: Key assigned by the chapter orchestrator; e.g. ``idempotency_key="op1"``.

        Returns:

            Marker properties, or ``None`` when no commit has been recorded.

        Example:
            ``marker = memory.get_orchestration_commit(novel_id="tcjbf", idempotency_key="op1")`` returns the durable chapter marker or ``None`` before the idempotent commit exists."""
        with self._driver.session() as session:
            record = session.run(
                """
                MATCH (c:OrchestrationCommit {
                    novel_id: $novel_id,
                    idempotency_key: $idempotency_key
                })
                RETURN properties(c) AS marker
                """,
                novel_id=novel_id,
                idempotency_key=idempotency_key,
            ).single()
        return dict(record["marker"]) if record else None

    def create_backup(self, label="") -> dict:
        """Create an online database backup.

        Args:
            label: Optional operator-facing label stored with the online backup; e.g. ``label="before-tcjbf-ch12-repair"``.

        Returns:

            Backup metadata returned by the database backup helper.

        Example:
            ``backup = memory.create_backup(label="before-tcjbf-ch12-repair")`` returns backup metadata from the configured backup helper."""
        from graphMemory.db.backup import create_backup as _create

        return _create(label=label)

    def restore_backup(self, backup_id_or_path, dry_run=False) -> dict:
        """Restore the database from a backup.

        Args:
            backup_id_or_path: Identifier returned by ``list_backups()`` or a path accepted by the backup helper; e.g. ``backups[0]["id"]`` from that listing.
            dry_run: Validate the selected backup without restoring its graph contents; e.g. ``dry_run=True``. The owned driver is still closed and recreated around the operation.

        Returns:

            Restore status returned by the backup helper.

        Example:
            ``backups = memory.list_backups(); check = memory.restore_backup(backups[0]["id"], dry_run=True)`` validates the first listed backup."""
        if not self._owns_driver:
            raise RuntimeError("backup restore requires a MemorySystem-owned driver")
        self._driver.close()
        self._driver = None
        get_connection().close()
        try:
            from graphMemory.db.backup import restore_backup as _restore

            return _restore(backup_id_or_path, dry_run=dry_run)
        finally:
            self._driver = create_driver()
            self._bind_graph_ports()

    def list_backups(self) -> list[dict]:
        """Return available database backups.

        Returns:

            ``list[dict]`` value

        Example:
            ``backups = memory.list_backups(); selected_backup_id = backups[0]["id"] if backups else None``"""
        from graphMemory.db.backup import list_backups as _list

        return _list()

    def close(self) -> None:
        """Close the Neo4j driver when this instance owns it.

        Returns:

            ``None`` value

        Example:
            ``memory.close()`` closes the Neo4j driver only when MemorySystem created and owns it."""

        if self._owns_driver and self._driver is not None:
            self._driver.close()
            self._driver = None

    def _bind_graph_ports(self) -> None:
        """Bind public inspection capabilities to the active driver.

        Returns:

            ``None`` value

        Example:
            ``memory._bind_graph_ports()`` rebinds the graph reader/writer/maintenance ports after the owned driver is recreated by restore."""

        self.inspector = MemoryInspector(self._driver)
        self.admin = MemoryAdmin(self._driver)
