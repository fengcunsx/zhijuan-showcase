import datetime
import logging
from dataclasses import dataclass
from typing import Protocol, Any

from neo4j import GraphDatabase

from graphMemory.middleware.fact_timeline import amend_fact_metadata, fact_metadata_at
from graphMemory.middleware.file_logger import log_write_operation
from graphMemory.middleware.label_sync import (
    delete_label,
    sync_label_on_edge_create,
    sync_label_on_edge_delete,
    sync_label_on_edge_invalidate,
    sync_label_story_correction,
)
from graphMemory.middleware.property_manager import (
    add_property_alias,
    deprecate_property_alias,
    invalidate_property,
    rename_property_canonical,
    resolve_property_slot,
    update_property,
)
from graphMemory.middleware.property_timeline import project_property_history
from graphMemory.models.dataclasses import (
    AliasDeleted,
    AliasSet,
    AliasWriteOp,
    ChangeRecord,
    EdgeCreated,
    EdgeDeleted,
    EdgeInvalidated,
    EdgeStoryChanged,
    EdgeTimeChanged,
    EdgeUpdated,
    EmbeddingTarget,
    EntityCreated,
    EntityDeleted,
    EntitiesMerged,
    EntityInvalidated,
    EntityNameChanged,
    EntityStoryChanged,
    EntitySummaryChanged,
    EntityTypeChanged,
    EntityUpdated,
    EntityMergeWriteOp,
    FactWriteOp,
    PropertyDeleted,
    PropertyAliasAdded,
    PropertyAliasDeprecated,
    PropertyCanonicalRenamed,
    PropertySet,
    PropertyRevealChanged,
    PropertyStoryChanged,
    PropertyWriteOp,
    StoryPlacement,
    WorldCreated,
    WorldUpdated,
    WorldWriteOp,
    WritePlan,
    WriteResult,
)
from graphMemory.scope import local_world_id
from graphMemory.utils.helpers import chapter_profile_revision, generate_uid, normalize_chapter, normalize_rank
from graphMemory.config import DEFAULT_WORLD_ID, PROP_ARRAY_PREFIX_K
from graphMemory.middleware.rank_allocator import (
    assign_rank,
    lock_world,
    next_rank,
    observe_rank,
    rank_for_event_anchor,
    rank_for_placement,
)
from graphMemory.middleware.entity_merge import execute_entity_merge
from graphMemory.models.registry import LABEL_TRIGGER_RELATIONS

logger = logging.getLogger(__name__)

@dataclass
class CommittedWriteResult(WriteResult):
    """Describe a committed batch whose deferred side effects may have warnings.

``WriteResult`` remains the result shape used by write helpers.  Direct
batches additionally return ``committed=True`` and the warnings collected
after Neo4j has committed, so callers cannot mistake a logging or embedding
warning for a rollback-safe write failure.

    Example:
        A committed chapter-12 batch may return an ``embedding_refresh_failed`` warning while ``committed`` stays true."""

    committed: bool = True
    warnings: tuple[dict, ...] = ()


def execute_write_batch(driver, write_plan: WritePlan, *, embedder) -> WriteResult:
    """Execute a WritePlan and report post-commit side-effect warnings.

The graph mutations commit before audit logging and embedding refresh run.
Failures in those deferred side effects are returned in a
:class:`CommittedWriteResult` instead of escaping as an ordinary exception;
failures before the Neo4j commit still propagate as rollback-safe errors.

    Args:
        driver: Neo4j driver used to open the write session.
        write_plan: Graph operations and deferred side effects to execute.
        embedder: Explicit embedding service used after a successful commit.

    Returns:
        A ``CommittedWriteResult`` with ``committed`` and ``warnings`` fields.

    Raises:
        Exception: The original exception when plan execution or commit fails
            before the transaction is known to be committed.

    Example:
        Submitting the ``tcjbf`` chapter-12 extraction plan commits its entity/fact writes first; a vector timeout is returned in ``warnings`` instead of implying rollback."""
    result = WriteResult(batch_id=write_plan.batch_id)

    session = driver.session()
    committed = False
    post_commit_warnings: list[dict] = []
    try:
        try:
            with session.begin_transaction() as tx:
                _execute_write_plan(tx, write_plan, result)

                tx.commit()
                committed = True

        except Exception as exc:
            if not committed:
                logger.error(
                    "Write batch %s failed before commit; transaction rolled back: %s",
                    write_plan.batch_id,
                    exc,
                )
                raise
            post_commit_warnings.append(
                _post_commit_warning("transaction_close_failed", exc)
            )
            logger.warning(
                "Write batch %s committed but transaction close reported an error: %s",
                write_plan.batch_id,
                exc,
            )

        post_commit_warnings.extend(
            _run_post_commit_side_effects(session, write_plan, embedder)
        )
    except Exception:
        _close_failed_batch_session(session, write_plan.batch_id)
        raise

    try:
        session.close()
    except Exception as exc:
        post_commit_warnings.append(
            _post_commit_warning("session_close_failed", exc)
        )
        logger.warning(
            "Write batch %s committed but session close reported an error: %s",
            write_plan.batch_id,
            exc,
        )

    return CommittedWriteResult(
        **vars(result),
        committed=True,
        warnings=tuple(post_commit_warnings),
    )


class WritePlanExecutor(Protocol):
    """Execute graph write plans through an explicit transaction boundary.

    Example:
        ``DirectWritePlanExecutor`` implements this port by running a plan in its own Neo4j transaction."""

    def execute_write_plan(self, write_plan: WritePlan) -> WriteResult:
        """Execute one graph write plan.

        Args:
            write_plan: Ordered graph operations and deferred side effects.

        Returns:
            The collected graph changes and property outcomes.

        Example:
            The writer passes a prepared ``tcjbf`` chapter-12 plan and receives its ``EntityCreated`` and ``EdgeCreated`` changes before the caller commits."""

        ...


class GraphWriteContext(WritePlanExecutor, Protocol):
    """Expose the query and plan-execution operations required by writers.

    Example:
        ``DirectWriteContext`` implements this contract for writers that need scoped reads plus direct plan execution."""

    def run(self, *args, **kwargs) -> Any:
        """Run a scoped graph query.

        Args:
            *args: Positional query arguments.
            **kwargs: Named query parameters.

        Returns:
            The graph driver's query result.

        Example:
            The protocol caller reads ``uid-linye-01`` through ``run(cypher, uid="uid-linye-01")`` before it builds the mutation plan."""

        ...


class DirectWritePlanExecutor:
    """Execute each write plan in a dedicated Neo4j transaction.

    Args:
        driver: Neo4j driver used to open an isolated write session.
        embedder: Embedding service used for committed entity refreshes.

    Example:
        Application composition binds the production Neo4j driver and embedder once, then reuses the executor for chapter write plans."""

    def __init__(self, driver, embedder) -> None:
        """Bind the executor to its explicit driver dependency.

        Args:
            driver: Neo4j driver used for direct writes.
            embedder: Embedding service used after successful commits.

        Returns:
            None. The executor retains the injected driver and embedder for plan execution.

        Example:
            Application composition supplies the production Neo4j driver and configured embedder once so each submitted chapter plan can use them."""

        self._driver = driver
        self._embedder = embedder

    def execute_write_plan(self, write_plan: WritePlan) -> WriteResult:
        """Execute a plan and commit it before returning.

        Args:
            write_plan: Ordered graph operations and deferred side effects.

        Returns:
            A committed result with any post-commit warnings.

        Example:
            Submitting the chapter-12 extraction plan returns the committed graph result; an embedding timeout is reported in ``warnings`` without undoing the write."""

        return execute_write_batch(
            self._driver,
            write_plan,
            embedder=self._embedder,
        )


class DirectWriteContext:
    """Combine scoped reads with an explicit direct-write executor.

    Args:
        session: Neo4j session used by validation and lookup queries.
        executor: Boundary that owns direct write-plan transactions.

    Example:
        A graph writer uses the context session for entity lookup and delegates its prepared chapter plan to the injected executor."""

    extraction_atomic = False

    def __init__(self, session, executor: WritePlanExecutor) -> None:
        """Store the read session and write executor.

        Args:
            session: Neo4j session used for direct queries.
            executor: Explicit write-plan execution boundary.

        Returns:
            None. The context retains the read session and plan executor.

        Example:
            The writer binds a session for resolving ``uid-linye-01`` and the executor responsible for the resulting write transaction."""

        self._session = session
        self._executor = executor

    def run(self, *args, **kwargs):
        """Run a scoped query through the bound Neo4j session.

        Args:
            *args: Positional arguments accepted by ``Session.run``.
            **kwargs: Query parameters accepted by ``Session.run``.

        Returns:
            The Neo4j query result.

        Example:
            A chapter update queries the bound session for ``uid-linye-01`` before preparing the mutation plan."""

        return self._session.run(*args, **kwargs)

    def begin_transaction(self):
        """Open an explicit transaction on the bound query session.

        Returns:
            A Neo4j transaction context owned by the caller.

        Example:
            A caller needing consistent scoped reads uses ``with context.begin_transaction() as tx`` and owns the resulting transaction context."""

        return self._session.begin_transaction()

    def execute_write_plan(self, write_plan: WritePlan) -> WriteResult:
        """Delegate a mutation plan to the explicit executor.

        Args:
            write_plan: Ordered graph operations and deferred side effects.

        Returns:
            The write executor's result.

        Example:
            After scoped resolution, the writer delegates the ``tcjbf`` chapter plan and receives the executor's committed result."""

        return self._executor.execute_write_plan(write_plan)

    def close(self) -> None:
        """Close the owned Neo4j query session.

        Returns:
            None after delegating closure to the bound session.

        Example:
            After the direct writer has finished its lookup and plan submission, it closes the context-owned Neo4j session."""

        self._session.close()


def _post_commit_warning(kind: str, exc: Exception) -> dict:
    """Build a stable warning record for a known committed write.

    Args:
        kind: Machine-readable side-effect or cleanup failure category.
        exc: Exception raised after the graph transaction committed.

    Returns:
        A serializable warning dictionary.

    Example:
        An embedding timeout after a chapter commit is represented as ``{"kind": "embedding_refresh_failed", "error": "TimeoutError: provider timeout"}``."""
    return {"kind": kind, "error": f"{type(exc).__name__}: {exc}"}


def _close_failed_batch_session(session, batch_id: str) -> None:
    """Close a pre-commit failure session without masking its primary error.

    Args:
        session: Neo4j session opened for the failed batch.
        batch_id: Batch identifier used only for diagnostic logging.

    Returns:
        None. A cleanup exception is logged so it cannot replace the pre-commit failure.

    Example:
        A failed entity write closes its session and preserves the original transaction exception even if session cleanup also fails."""
    try:
        session.close()
    except Exception:
        logger.warning(
            "Write batch %s also failed while closing its session",
            batch_id,
            exc_info=True,
        )


def _run_post_commit_side_effects(
    session,
    write_plan: WritePlan,
    embedder,
) -> list[dict]:
    """Run deferred audit and embedding work without hiding commit status.

    Args:
        session: Neo4j session in which committed graph data is visible.
        write_plan: Plan containing audit entries and changed entity UIDs.
        embedder: Explicit embedding service for changed entity projections.

    Returns:
        Warning dictionaries for side effects that failed after commit.

    Example:
        A post-commit timeout refreshing ``uid-linye-01`` returns a warning while the already committed graph change remains durable."""
    warnings: list[dict] = []
    for log_entry in write_plan.all_ops_for_logging:
        try:
            log_write_operation(
                write_plan.batch_id,
                log_entry["operation"],
                log_entry["target_uid"],
                log_entry["target_type"],
                log_entry.get("detail", {}),
            )
        except Exception as exc:
            warnings.append(_post_commit_warning("write_audit_failed", exc))
            logger.warning(
                "Write batch %s committed but audit logging failed: %s",
                write_plan.batch_id,
                exc,
            )

    if write_plan.embed_targets:
        try:
            _batch_update_embeddings(session, write_plan.embed_targets, embedder)
        except Exception as exc:
            warnings.append(_post_commit_warning("embedding_refresh_failed", exc))
            logger.warning(
                "Write batch %s committed but embedding refresh failed: %s",
                write_plan.batch_id,
                exc,
            )
    return warnings


def _execute_write_plan(tx, write_plan: WritePlan, result: WriteResult) -> None:
    """Dispatch each WritePlan operation family within one open transaction.

    Args:
        tx: Neo4j transaction that owns the uncommitted mutations.
        write_plan: Ordered operation groups to apply.
        result: Mutable result object that receives changes and outcomes.

    Returns:
        None. The operation groups are applied in order and append their results to ``result``.

    Example:
        The ``tcjbf`` chapter plan stages its world, entity, fact, alias, and property operations here before the caller commits once."""
    _execute_world_operations(tx, write_plan.world_ops, result)
    _execute_entity_operations(tx, write_plan, result)
    _execute_fact_operations(tx, write_plan.fact_ops, result)
    _execute_alias_operations(tx, write_plan.alias_ops, result)
    _execute_property_operations(tx, write_plan.property_ops, result)
    if write_plan.assertion_ops:
        from graphMemory.extraction_store import execute_assertion_patch
        for operation in write_plan.assertion_ops:
            execute_assertion_patch(tx, operation)
    _execute_entity_merge_operations(tx, write_plan.entity_merge_ops, result)


def _execute_entity_merge_operations(
    tx, operations: list[EntityMergeWriteOp], result: WriteResult
) -> None:
    """Apply world-scoped entity merges in the current transaction.

    Args:
        tx: Neo4j transaction owned by the enclosing chapter/direct write scope.
        operations: Explicit merge requests from the write plan.
        result: Mutable batch result receiving merge change records/remaps.

    Returns:
        None. Each merge is delegated to the implementation module without
        opening or committing a nested transaction.

    Raises:
        ValueError: If a requested entity, record group, or world scope is
        invalid. The enclosing transaction then rolls back all staged writes.
    """
    for op in operations:
        execute_entity_merge(tx, op, result)


def _execute_world_operations(tx, operations: list[WorldWriteOp], result: WriteResult) -> None:
    """Dispatch world create and update operations in their original order.

    Args:
        tx: Neo4j transaction that owns the uncommitted mutations.
        operations: World operation descriptors from a WritePlan.
        result: Mutable result object that receives change records.

    Returns:
        None. Created or updated worlds append their change records to ``result``.

    Example:
        Updating world ``W1`` label to ``前世五百年`` appends a ``WorldUpdated`` record for the chapter result."""
    for op in operations:
        if op.op_type == "create":
            _execute_world_create(tx, op, result)
        elif op.op_type == "update":
            _execute_world_update(tx, op, result)


def _execute_entity_operations(
    tx, write_plan: WritePlan, result: WriteResult
) -> None:
    """Dispatch entity operations and register embedding candidates.

    Args:
        tx: Neo4j transaction that owns the uncommitted mutations.
        write_plan: Plan containing entity operations and the embedding set.
        result: Mutable result object that receives change records.

    Returns:
        None. Entity writes append changes and register affected entities for embedding refresh.

    Example:
        Renaming ``uid-linye-01`` in the chapter plan stages the entity change and registers its embedding target for post-commit refresh."""
    for op in write_plan.entity_ops:
        if op.op_type == "create":
            uid = _execute_entity_create(tx, op, result)
            write_plan.embed_targets.add(_embedding_target(op, uid=uid))
        elif op.op_type == "update":
            _execute_entity_update(tx, op, result)
            if op.entity_data.get("summary") is not None:
                write_plan.embed_targets.add(_embedding_target(op))
        elif op.op_type == "set_name":
            _execute_entity_set_name(tx, op, result)
            write_plan.embed_targets.add(_embedding_target(op))
        elif op.op_type == "set_type":
            _execute_entity_set_type(tx, op, result)
        elif op.op_type == "set_summary":
            _execute_entity_set_summary(tx, op, result)
            write_plan.embed_targets.add(_embedding_target(op))
        elif op.op_type == "set_story":
            _execute_entity_set_story(tx, op, result)
        elif op.op_type == "invalidate":
            _execute_entity_invalidate(tx, op, result)
        elif op.op_type == "delete":
            _execute_entity_delete(tx, op, result)


def _embedding_target(op, *, uid: str | None = None) -> EmbeddingTarget:
    """Build a tenant-scoped embedding target from an entity operation.

    Args:
        op: Entity write operation containing tenant and entity identity.
        uid: Optional generated UID for a create operation.

    Returns:
        Validated embedding target for deferred projection.

    Example:
        A chapter-12 create for ``uid-linye-01`` in ``tcjbf`` / ``W0`` produces the scoped target used by the embedder after commit."""

    return EmbeddingTarget(
        novel_id=str(op.entity_data.get("novel_id", "")),
        uid=str(uid or op.entity_data.get("uid", "")),
    )


def _execute_fact_operations(tx, operations: list, result: WriteResult) -> None:
    """Dispatch fact operations without changing their list order.

    Args:
        tx: Neo4j transaction that owns the uncommitted mutations.
        operations: Fact operation descriptors from a WritePlan.
        result: Mutable result object that receives change records.

    Returns:
        None. Each fact mutation appends its outcome and any change record to ``result``.

    Example:
        The chapter plan dispatches its ``KNOWS`` relation from ``uid-linye-01`` to ``uid-wudao-02`` here and records an ``EdgeCreated`` outcome."""
    for op in operations:
        if op.op_type == "create":
            _execute_fact_create(tx, op, result)
        elif op.op_type == "invalidate":
            _execute_fact_invalidate(tx, op, result)
        elif op.op_type == "update":
            _execute_fact_update(tx, op, result)
        elif op.op_type == "set_story":
            _execute_fact_set_story(tx, op, result)
        elif op.op_type == "set_time":
            _execute_fact_set_time(tx, op, result)
        elif op.op_type == "delete":
            _execute_fact_delete(tx, op, result)


def _execute_alias_operations(tx, operations: list[AliasWriteOp], result: WriteResult) -> None:
    """Dispatch alias mutations in their original order.

    Args:
        tx: Neo4j transaction that owns the uncommitted mutations.
        operations: Alias operation descriptors from a WritePlan.
        result: Mutable result object that receives change records.

    Returns:
        None. Alias mutations append their change records to ``result``.

    Example:
        The chapter-12 extraction registers alias ``CC`` for ``uid-linye-01`` through this ordered alias dispatcher."""
    for op in operations:
        if op.op_type == "set":
            _execute_alias_set(tx, op, result)
        elif op.op_type == "delete":
            _execute_alias_delete(tx, op, result)


def _execute_property_operations(
    tx, operations: list[PropertyWriteOp], result: WriteResult
) -> None:
    """Dispatch stable property mutations in their original order.

    Args:
        tx: Neo4j transaction that owns the uncommitted mutations.
        operations: Property operation descriptors from a WritePlan.
        result: Mutable result object that receives changes and outcomes.

    Returns:
        None. Property mutations append their outcomes and any change records to ``result``.

    Example:
        Setting ``境界=["凡人"]`` in the chapter plan is staged here; an unresolved slot is recorded in ``property_outcomes`` rather than guessed."""
    for op in operations:
        if op.op_type == "set":
            _execute_property_set(tx, op, result)
        elif op.op_type == "set_reveal":
            _execute_property_set_reveal(tx, op, result)
        elif op.op_type == "set_story":
            _execute_property_set_story(tx, op, result)
        elif op.op_type == "delete":
            _execute_property_delete(tx, op, result)
        elif op.op_type == "alias_add":
            _execute_property_alias_add(tx, op, result)
        elif op.op_type == "alias_deprecate":
            _execute_property_alias_deprecate(tx, op, result)
        elif op.op_type == "canonical_rename":
            _execute_property_canonical_rename(tx, op, result)


class ChapterTransactionScope:
    """Keep all chapter WritePlans inside one caller-controlled transaction.

    Example:
        One ``ChapterTransactionScope`` stages all graph plans and the chapter marker, then commits the chapter as one transaction."""

    extraction_atomic = True

    def __init__(self, session, embedder):
        """Open the transaction that owns every chapter write plan.

        Args:
            session: Neo4j session whose transaction spans the chapter saga.
            embedder: Embedding service used after the transaction commits.

        Returns:
            ``None``; Begins the Neo4j transaction and initializes an open, uncommitted chapter context with empty write and embedding collections.

        Example:
            ``scope = ChapterTransactionScope(session, embedder)`` opens the chapter write scope; ``scope.committed is False`` and ``scope.closed is False`` before a plan is applied."""

        self._session = session
        self._embedder = embedder
        self._tx = session.begin_transaction()
        self._log_entries: list[tuple[str, dict]] = []
        self._embed_targets: set[EmbeddingTarget] = set()
        self.committed = False
        self.closed = False

    def run(self, *args, **kwargs):
        """Run a query inside the open chapter transaction.

        Args:
            *args: Positional arguments accepted by ``Transaction.run``.
            **kwargs: Query parameters accepted by ``Transaction.run``.

        Returns:
            The Neo4j query result.

        Example:
            The writer reads ``uid-linye-01`` with ``context.run(cypher, uid="uid-linye-01")`` before constructing the chapter mutation plan."""

        return self._tx.run(*args, **kwargs)

    def execute_write_plan(self, write_plan: WritePlan) -> WriteResult:
        """Apply a write plan without committing the chapter transaction.

        Args:
            write_plan: Ordered graph mutations to append to this unit of work.

        Returns:
            Changes collected while applying the plan.

        Raises:
            RuntimeError: If the chapter transaction is already closed.

        Example:
            The writer applies a prepared ``tcjbf`` chapter-12 extraction plan and receives that plan's entity/fact changes before its transaction is committed."""

        if self.closed:
            raise RuntimeError("chapter graph transaction is closed")
        result = WriteResult(batch_id=write_plan.batch_id)
        _execute_write_plan(self._tx, write_plan, result)
        self._embed_targets.update(write_plan.embed_targets)
        self._log_entries.extend(
            (write_plan.batch_id, entry)
            for entry in write_plan.all_ops_for_logging
        )
        return result

    def mark_commit(
        self,
        *,
        idempotency_key: str,
        run_id: str,
        chapter_id: str,
        novel_id: str,
        primary_world_id: str,
        active_world_ids: tuple[str, ...],
        workspace_base: str,
        workspace_commit: str,
        change_digest: str,
    ) -> None:
        """Write the durable chapter commit marker in the open transaction.

        Args:
            idempotency_key: Stable chapter idempotency identity.
            run_id: Orchestration run identifier.
            chapter_id: Canonical chapter identifier.
            novel_id: Novel tenant identifier.
            primary_world_id: Primary local world for the chapter.
            active_world_ids: Ordered local worlds active in the chapter.
            workspace_base: Workspace Git commit before the chapter.
            workspace_commit: Workspace Git commit containing the chapter.
                change_digest: Digest of graph changes bound to the marker.

        Returns:
            None after staging the commit marker in this scope's open transaction.

        Raises:
            RuntimeError: If the chapter transaction is already closed.

        Example:
            After the workspace contains ``ch.00012``, orchestration stages its commit marker with the Git base/commit SHAs and digest of graph changes."""

        if self.closed:
            raise RuntimeError("chapter graph transaction is closed")
        self._tx.run(
            """
            CREATE (c:OrchestrationCommit {
                idempotency_key: $idempotency_key,
                run_id: $run_id,
                chapter_id: $chapter_id,
                novel_id: $novel_id,
                primary_world_id: $primary_world_id,
                active_world_ids: $active_world_ids,
                workspace_base: $workspace_base,
                workspace_commit: $workspace_commit,
                change_digest: $change_digest,
                committed_at: datetime()
            })
            """,
            idempotency_key=idempotency_key,
            run_id=run_id,
            chapter_id=chapter_id,
            novel_id=novel_id,
            primary_world_id=primary_world_id,
            active_world_ids=list(active_world_ids),
            workspace_base=workspace_base,
            workspace_commit=workspace_commit,
            change_digest=change_digest,
        ).consume()

    def commit(self) -> list[dict]:
        """Commit graph truth and run deferred side effects.

        Returns:
            Structured warnings from audit or embedding refresh failures.

        Raises:
            RuntimeError: If the chapter transaction is already closed.

        Example:
            After staging the chapter plans and marker, commit returns ``[]`` on success or warning mappings for post-commit audit/embedding failures; graph truth stays committed."""

        if self.closed:
            raise RuntimeError("chapter graph transaction is closed")
        self._tx.commit()
        self.committed = True
        self.closed = True
        warnings = []
        for batch_id, entry in self._log_entries:
            try:
                log_write_operation(
                    batch_id,
                    entry["operation"],
                    entry["target_uid"],
                    entry["target_type"],
                    entry.get("detail", {}),
                )
            except Exception as exc:
                warnings.append({
                    "kind": "write_audit_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                })
        if self._embed_targets:
            try:
                _batch_update_embeddings(
                    self._session,
                    self._embed_targets,
                    self._embedder,
                )
            except Exception as exc:
                warnings.append({
                    "kind": "embedding_refresh_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                })
        return warnings

    def rollback(self) -> None:
        """Roll back the chapter transaction when it remains open.

        Returns:
            None. If the scope is open, the transaction is rolled back and the scope is marked closed.

        Example:
            If chapter extraction fails before commit, rollback discards staged entity and fact changes; a later rollback after closure does nothing."""

        if self.closed:
            return
        self._tx.rollback()
        self.closed = True


def _novel_of(tx, entity_uid: str) -> str:
    """Read an entity's owning novel from the graph.

Label writes are novel-scoped (ADR-0011), but the invalidate/delete write ops were
built without a novel_id. Reading it from the node is authoritative and avoids
threading the value through every caller of a soft-delete path.

    Args:
        tx: Open Neo4j transaction that can read the entity node.
        entity_uid: Stable entity UID, such as ``"uid-linye-01"`` for 林弦.

    Returns:
        Stored ``novel_id`` string, or ``""`` when the entity is absent or its
        tenant value is empty.

    Example:
        During cleanup of 林弦's ``uid-linye-01`` label in ``tcjbf``,
        ``_novel_of(tx, "uid-linye-01")`` returns ``"tcjbf"`` from the node in
        the same transaction."""

    record = tx.run(
        "MATCH (n:Entity {uid: $uid}) RETURN n.novel_id AS novel_id", uid=entity_uid
    ).single()
    return (record["novel_id"] or "") if record else ""


def _normalize_alias(alias) -> dict:
    """Normalize alias input to {name, valid_from, valid_until, story_from, story_until} dict.

    Args:
        alias: Either a name string or a mapping with ``name``/``alias``, chapter
            bounds, and story-rank bounds. For example,
            ``{"name": "CC", "valid_from": "ch.12", "story_from": 3_000_000}``.

    Returns:
        Mapping with exactly ``name``, normalized ``valid_from`` and ``valid_until``
        chapter strings, integer-or-string ``story_from``, and ``story_until``.

    Example:
        ``_normalize_alias({"name": "CC", "valid_from": "ch.12", "story_from": 3_000_000})``
        returns ``{"name": "CC", "valid_from": "ch.00012", "valid_until": "", "story_from": 3000000, "story_until": ""}``."""
    if isinstance(alias, str):
        return {"name": alias, "valid_from": "", "valid_until": "",
                "story_from": 0, "story_until": ""}
    return {
        "name": alias.get("name", alias.get("alias", "")),
        "valid_from": normalize_chapter(alias.get("valid_from", "")),
        "valid_until": normalize_chapter(alias.get("valid_until", "")),
        "story_from": alias.get("story_from", alias.get("story_rank", 0)),
        "story_until": alias.get("story_until", ""),
    }


def _batch_update_embeddings(
    session,
    targets: set[EmbeddingTarget],
    embedder,
) -> None:
    """Generate embeddings for entities whose name or summary changed.

    Args:
        session: Session where committed entities are visible.
        targets: Tenant-scoped entities whose embedding projections are stale.
        embedder: Explicit embedding service used for batch projection.

    Returns:
        None after updating the target entities' embedding projections.

    Example:
        After chapter 12 commits a summary change for ``uid-linye-01``, the configured embedder refreshes its ``tcjbf`` / ``W0`` vectors."""
    if not targets:
        return

    # Read current text to embed
    records = []
    for target in sorted(targets, key=lambda item: (item.novel_id, item.uid)):
        result = session.run(
            "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) "
            "RETURN n.uid AS uid, n.novel_id AS novel_id, "
            "n.name AS name, n.summary AS summary",
            uid=target.uid,
            novel_id=target.novel_id,
        )
        rec = result.single()
        if rec:
            name = rec.get("name", "") or ""
            summary = rec.get("summary", "") or ""
            text = f"{name}: {summary}" if summary else name
            records.append((rec["novel_id"], rec["uid"], text))

    if not records:
        return

    try:
        texts = [record[2] for record in records]
        embeddings = embedder.embed_batch(texts)
        for (novel_id, uid, _text), emb in zip(records, embeddings):
            session.run(
                "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) "
                "SET n.embedding = $emb",
                uid=uid,
                novel_id=novel_id,
                emb=emb,
            )
        logger.debug("Embeddings updated for %d entities", len(records))
    except Exception as e:
        logger.warning("Embedding batch update failed for %d entities: %s", len(records), e)


def _create_alias_nodes(tx, entity_uid: str, aliases: list, *, novel_id: str):
    """Create tenant-owned Alias nodes for one scoped entity.

    Args:
        tx: Neo4j transaction that owns the entity mutation.
        entity_uid: UID of the entity receiving aliases.
        aliases: Alias strings or mappings to normalize and create.
        novel_id: Novel that owns both the entity and Alias nodes.

    Returns:
        None.

    Example:
        Creating ``uid-linye-01`` from chapter 12 stores its extracted alias ``CC`` under ``tcjbf`` in the same graph transaction."""
    for alias in aliases:
        a = _normalize_alias(alias)
        if not a["name"]:
            continue
        alias_uid = generate_uid()
        tx.run(
            """
            MATCH (n:Entity {uid: $entity_uid, novel_id: $novel_id})
            CREATE (n)-[:HAS_ALIAS]->(:Alias {
                uid: $uid,
                name: $name,
                novel_id: $novel_id,
                valid_from: $valid_from,
                valid_until: $valid_until,
                story_from: $story_from,
                story_until: $story_until
            })
            """,
            entity_uid=entity_uid,
            uid=alias_uid,
            name=a["name"],
            novel_id=novel_id,
            valid_from=a["valid_from"],
            valid_until=a["valid_until"],
            story_from=a["story_from"],
            story_until=a["story_until"],
        )


def _execute_world_create(tx, op: WorldWriteOp, result: WriteResult):
    """Create a novel-scoped World node and append its change record.

    Args:
        tx: Active transaction owned by the outer graph write boundary.
        op: ``WorldWriteOp`` carrying local world ID and optional label, description, progress, and fork metadata.
        result: Mutable batch result receiving a ``WorldCreated`` record.

    Returns:
        ``None``; creates and links the world node inside ``tx``.

    Example:
        Creating branch ``W1`` for ``tcjbf`` with label ``前世五百年`` stages a ``WorldCreated`` record before the enclosing chapter transaction commits.
    """
    data = op.world_data
    tx.run(
        "MERGE (n:Novel {novel_id: $novel_id}) "
        "ON CREATE SET n.created_at = datetime()",
        novel_id=data.get("novel_id", ""),
    )
    tx.run(
        """
        CREATE (w:World {
            world_id: $world_id,
            novel_id: $novel_id,
            local_world_id: $local_world_id,
            label: $label,
            description: $description,
            progress: $progress,
            forked_from: $forked_from,
            fork_rank: $fork_rank,
            story_counter: 0
        })
        """,
        world_id=data["world_id"],
        novel_id=data.get("novel_id", ""),
        local_world_id=data.get("local_world_id", data["world_id"]),
        label=data.get("label", ""),
        description=data.get("description", ""),
        progress=data.get("progress", ""),
        forked_from=data.get("forked_from", ""),
        fork_rank=data.get("fork_rank", ""),
    )
    tx.run(
        "MATCH (n:Novel {novel_id: $novel_id}), "
        "(w:World {novel_id: $novel_id, local_world_id: $local_world_id}) "
        "MERGE (n)-[:HAS_WORLD]->(w)",
        novel_id=data.get("novel_id", ""),
        local_world_id=data.get("local_world_id", data["world_id"]),
    )
    result.changes.append(WorldCreated(
        timestamp=datetime.datetime.now().isoformat(),
        novel_id=data.get("novel_id", ""),
        world_id=data.get("local_world_id", data["world_id"]),
        label=data.get("label", ""),
        description=data.get("description", ""),
        progress=data.get("progress", ""),
        forked_from=data.get("forked_from", ""),
        fork_rank=data.get("fork_rank", ""),
    ))


def _entity_create_props(tx, data: dict, uid: str) -> dict:
    """Build persisted entity properties and allocate a rank when requested.

    Args:
        tx: Neo4j transaction used for story-rank allocation.
        data: Entity creation payload from the write operation.
        uid: Stable UID selected for the new entity.

    Returns:
        Property mapping passed to the entity ``CREATE`` query.

    Example:
        Creating ``林越`` in ``tcjbf`` / ``W0`` without an explicit story rank allocates the next rank before node creation."""

    props = {
        "uid": uid,
        "name": data["name"],
        "type": data["type"],
        "valid_from": data.get("valid_from", ""),
        "valid_until": data.get("valid_until", ""),
        "summary": data.get("summary", ""),
        "created_at": data.get("created_at", ""),
        "updated_at": data.get("updated_at", ""),
        "novel_id": data.get("novel_id", ""),
        "origin_world_id": data.get("local_world_id", ""),
    }
    if chapter := data.get("profile_chapter"):
        props["profile_names"] = [chapter_profile_revision(chapter, props["name"])]
        props["profile_summaries"] = [chapter_profile_revision(chapter, props["summary"])]

    # Temporal fields: all entity types get story_from/story_until interval
    if "world_id" in data and data["world_id"]:
        props["world_id"] = data["world_id"]
    if "story_from" in data:
        sf = data["story_from"]
        temporal = data.get("temporal") or {}
        anchor_uid = temporal.get("anchor_event_uid", "")
        anchor_position = temporal.get("anchor_position", "")
        if anchor_uid or anchor_position:
            if sf is not None:
                raise ValueError(
                    "story_from cannot be combined with an explicit event anchor"
                )
            sf = rank_for_event_anchor(
                tx,
                props["world_id"],
                anchor_uid,
                anchor_position,
            )
        elif temporal.get("placement") is not None:
            if sf is not None:
                raise ValueError("story_from cannot be combined with placement")
            sf = rank_for_placement(
                tx,
                props["world_id"],
                temporal["placement"],
                novel_id=data.get("novel_id", ""),
            )
        elif sf is None:
            props["world_id"] = props.get("world_id") or data.get("world_id") or "W0"
            sf = next_rank(tx, props["world_id"])
        else:
            observe_rank(tx, props["world_id"], sf)
        if sf is not None:
            props["story_from"] = sf
    if "story_until" in data and data["story_until"]:
        props["story_until"] = data["story_until"]
    else:
        props["story_until"] = ""
    return props


def _create_entity_node(tx, data: dict, props: dict) -> None:
    """Create the typed entity node inside the caller-owned transaction.

    Args:
        tx: Neo4j transaction that owns the chapter or direct write.
        data: Entity creation payload containing the dynamic type label.
        props: Fully prepared entity properties.

    Returns:
        None.

    Example:
        The entity-create path creates ``林越`` using the prepared tenant, world, type, and story-rank properties before writing aliases."""

    type_label = data["type"]
    tx.run(
        f"CREATE (n:Entity:`{type_label}`) SET n = $props",
        props=props,
    )


def _entity_create_aliases(data: dict) -> list:
    """Return explicit aliases plus the automatically registered entity name.

    Args:
        data: Entity creation payload containing aliases and canonical name.

    Returns:
        Alias inputs in their original order with the canonical name appended
        only when it was not already supplied.

    Example:
        For extraction payload ``{"name": "林越", "aliases": ["CC"]}``, the canonical name is appended once after the explicit alias."""

    aliases = list(data.get("aliases", []))
    alias_names = {a if isinstance(a, str) else a.get("name", "") for a in aliases}
    if data["name"] and data["name"] not in alias_names:
        aliases.append({"name": data["name"], "valid_from": data.get("profile_chapter", "")})
    return aliases


def _initial_property_outcome(
    data: dict,
    prop_op: dict,
    mutation: dict,
) -> dict:
    """Project one initial property mutation into its public outcome.

    Args:
        data: Parent entity creation payload.
        prop_op: Requested initial property operation.
        mutation: Property-manager result for the operation.

    Returns:
        Stable property outcome appended to ``WriteResult``.

    Example:
        The successful initial ``境界=["凡人"]`` property write is projected into the entity-created outcome with its stable slot."""

    return {
        "action": "set",
        "requested_key": prop_op["key"],
        "property_uid": mutation.get("property_uid", ""),
        "canonical_key": mutation.get("canonical_key", prop_op["key"]),
        "resolution_action": mutation.get("resolution_action", ""),
        "status": mutation["status"],
        "values": list(prop_op.get("values") or []),
        "world_id": local_world_id(
            data.get("novel_id", ""),
            prop_op.get("world_id", data.get("world_id", "")),
        ),
    }


def _created_property_projection(
    prop_op: dict,
    mutation: dict,
    outcome: dict,
) -> dict:
    """Build the property payload embedded in ``EntityCreated``.

    Args:
        prop_op: Requested initial property operation.
        mutation: Property-manager result for the operation.
        outcome: Public property outcome derived from the mutation.

    Returns:
        Compact created-property projection for the change record.

    Example:
        A successful ``境界`` property operation for ``uid-linye-01`` becomes the compact property projection embedded in ``EntityCreated``."""

    return {
        "property_uid": mutation.get("property_uid", ""),
        "canonical_key": mutation.get("canonical_key", prop_op["key"]),
        "requested_key": prop_op["key"],
        "values": prop_op["values"],
        "world_id": outcome["world_id"],
        **_property_temporal_projection(mutation),
    }


def _property_temporal_projection(mutation: dict) -> dict:
    """Copy persisted version selectors and bounds into a chapter change record."""
    fields = (
        "version", "version_uid", "story_from", "story_until", "valid_from",
        "valid_until", "end_revealed_at", "end_reveal_mode",
        "end_reveal_source_uid", "predecessor_version_uid",
        "successor_version_uid", "explicit_end_reveal_at",
        "explicit_end_story_until", "predecessor_story_until",
        "predecessor_end_revealed_at", "predecessor_end_reveal_mode",
        "predecessor_end_reveal_source_uid",
        "predecessor_explicit_end_reveal_at",
        "predecessor_explicit_end_story_until",
    )
    return {key: mutation[key] for key in fields if key in mutation}


def _create_initial_entity_properties(
    tx,
    uid: str,
    data: dict,
    prop_ops: list[dict],
    result: WriteResult,
) -> list[dict]:
    """Create initial property slots in order and collect change projections.

    Args:
        tx: Neo4j transaction that owns the entity creation.
        uid: UID of the newly created entity.
        data: Parent entity creation payload.
        prop_ops: Ordered initial property operations.
        result: Mutable write result receiving every property outcome.

    Returns:
        Successfully created or updated properties for ``EntityCreated``.

    Example:
        Creating ``uid-linye-01`` with initial ``境界=["凡人"]`` returns its successful property projection for the entity-created record."""

    created_props = []
    for prop_op in prop_ops:
        mutation = update_property(
            tx, uid, prop_op["key"], prop_op["values"],
            reveal_at=prop_op.get("valid_from", ""),
            story_from=prop_op.get("story_from", prop_op.get("story_rank")),
            world_id=prop_op.get("world_id", data.get("world_id", "")),
            temporal=prop_op.get("temporal"),
            placement=prop_op.get("placement"),
            novel_id=data.get("novel_id", ""),
            property_uid=prop_op.get("property_uid", ""),
            create_new=True,
            resolution_action=prop_op.get("resolution_action", ""),
            keep_old_as_alias=prop_op.get("keep_old_as_alias", True),
        )
        outcome = _initial_property_outcome(data, prop_op, mutation)
        result.property_outcomes.append(outcome)
        if mutation["status"] in {
            "created", "updated", "split", "inserted_into_gap",
        }:
            created_props.append(
                _created_property_projection(prop_op, mutation, outcome)
            )
    return created_props


def _append_entity_created_result(
    result: WriteResult,
    data: dict,
    uid: str,
    props: dict,
    aliases: list,
    created_props: list[dict],
) -> None:
    """Record entity indexes and the canonical ``EntityCreated`` change.

    Args:
        result: Mutable write result for the enclosing batch.
        data: Entity creation payload.
        uid: UID of the new entity.
        props: Persisted entity properties including allocated story fields.
        aliases: Final alias inputs written for the entity.
        created_props: Initial property projections included in the change.

    Returns:
        None.

    Example:
        After ``林越`` and alias ``CC`` are staged, this appends their UID and initial property projection to the chapter result."""

    result.entities_created.append(data["name"])
    result.entities_updated.append(data["name"])
    result.changes.append(EntityCreated(
        timestamp=datetime.datetime.now().isoformat(),
        novel_id=data.get("novel_id", ""),
        uid=uid,
        name=data["name"],
        type=data["type"],
        world_id=data.get("local_world_id", data.get("world_id", "")),
        story_from=props.get("story_from", 0) or 0,
        story_until=props.get("story_until", ""),
        aliases=[_normalize_alias(a) for a in aliases],
        properties=created_props,
        summary=data.get("summary", ""),
        valid_from=props.get("valid_from", ""),
        valid_until=props.get("valid_until", ""),
    ))


def _execute_entity_create(tx, op, result: WriteResult):
    """Create one entity and its aliases/properties in the active transaction.

    Args:
        tx: Neo4j transaction that owns the complete entity mutation.
        op: Entity write operation containing scalar, alias, and property data.
        result: Mutable batch result receiving outcomes and change records.

    Returns:
        UID of the newly created entity.

    Example:
        The chapter-12 extraction creates ``林越`` with alias ``CC`` and initial ``境界=["凡人"]``; this returns and records the generated UID."""

    data = op.entity_data
    uid = data.get("uid") or generate_uid()
    props = _entity_create_props(tx, data, uid)
    _create_entity_node(tx, data, props)
    aliases = _entity_create_aliases(data)
    _create_alias_nodes(tx, uid, aliases, novel_id=data.get("novel_id", ""))
    created_props = _create_initial_entity_properties(
        tx, uid, data, op.prop_ops, result
    )
    _append_entity_created_result(
        result, data, uid, props, aliases, created_props
    )

    return uid


def _execute_entity_update(tx, op, result: WriteResult):
    """Apply one entity update and emit a record only for real mutations.

    Args:
        tx: Neo4j transaction that owns the uncommitted mutation.
        op: Entity update descriptor, including property sub-operations.
        result: Mutable result object that receives outcomes and changes.

    Returns:
        ``None``; Mutates ``result`` in place and returns no value; a no-op update appends no entity update record.

    Example:
        For a changed ``uid-linye-01`` update named ``林越``, the helper returns ``None``, appends ``林越`` to ``result.entities_updated`` and an ``EntityUpdated`` record to ``result.changes``; a no-op appends no change record."""
    data = dict(op.entity_data)
    uid = data["uid"]
    name = data.get("name", "")
    story_changed = _retime_entity_story(tx, data, result)
    added_props, invalidated_props = _apply_entity_property_operations(
        tx, op, data, result
    )
    story_changed = _apply_entity_scalar_updates(tx, data) or story_changed
    has_changes = _entity_update_has_changes(
        data,
        uid=uid,
        added_props=added_props,
        invalidated_props=invalidated_props,
        result=result,
        story_changed=story_changed,
    )
    if not has_changes:
        return

    result.entities_updated.append(name)
    _append_entity_update_change(
        result,
        data,
        uid=uid,
        name=name,
        added_props=added_props,
        invalidated_props=invalidated_props,
        story_changed=story_changed,
    )


def _apply_entity_property_operations(
    tx, op, data: dict, result: WriteResult
) -> tuple[list[dict], list[dict]]:
    """Apply an entity's property mutations and collect their projections.

    Args:
        tx: Neo4j transaction that owns the uncommitted mutations.
        op: Entity update descriptor containing property operations.
        data: Entity fields associated with ``op``.
        result: Mutable result object that receives property outcomes.

    Returns:
        Two lists containing added-property and invalidated-property summaries.

    Example:
        A chapter correction changing ``境界`` from ``凡人`` to ``筑基`` returns the property projection while retaining the result outcome."""
    uid = data["uid"]
    added_props: list[dict] = []
    invalidated_props: list[dict] = []
    for prop_op in op.prop_ops:
        if prop_op.get("action") == "invalidate":
            mutation = invalidate_property(
                tx,
                uid,
                prop_op["key"],
                prop_op.get("valid_until", ""),
                story_until=(
                    prop_op.get("story_until")
                    if prop_op.get("story_until") is not None
                    else prop_op.get("story_from", prop_op.get("story_rank"))
                ),
                world_id=prop_op.get("world_id", data.get("world_id", "")),
                novel_id=data.get("novel_id", ""),
                property_uid=prop_op.get("property_uid", ""),
                placement=prop_op.get("placement"),
                version_uid=prop_op.get("version_uid", ""),
            )
            action = "invalidate"
            if mutation["status"] == "invalidated":
                invalidated_props.append({
                    "property_uid": mutation.get("property_uid", ""),
                    "canonical_key": mutation.get("canonical_key", prop_op["key"]),
                    "requested_key": prop_op["key"],
                    "world_id": local_world_id(
                        data.get("novel_id", ""),
                        prop_op.get("world_id", data.get("world_id", "")),
                    ),
                    **_property_temporal_projection(mutation),
                })
        else:
            mutation = update_property(
                tx,
                uid,
                prop_op["key"],
                prop_op["values"],
                reveal_at=prop_op.get("valid_from", ""),
                story_from=prop_op.get("story_from", prop_op.get("story_rank")),
                world_id=prop_op.get("world_id", ""),
                temporal=prop_op.get("temporal"),
                placement=prop_op.get("placement"),
                novel_id=data.get("novel_id", ""),
                property_uid=prop_op.get("property_uid", ""),
                create_new=prop_op.get("create_new", False),
                resolution_action=prop_op.get("resolution_action", ""),
                keep_old_as_alias=prop_op.get("keep_old_as_alias", True),
            )
            action = "set"
            if mutation["status"] in {
                "created", "updated", "split", "inserted_into_gap",
            }:
                added_props.append({
                    "property_uid": mutation.get("property_uid", ""),
                    "canonical_key": mutation.get("canonical_key", prop_op["key"]),
                    "requested_key": prop_op["key"],
                    "values": prop_op.get("values", []),
                    "world_id": local_world_id(
                        data.get("novel_id", ""),
                        prop_op.get("world_id", data.get("world_id", "")),
                    ),
                    **_property_temporal_projection(mutation),
                })

        _append_entity_property_outcome(
            result,
            mutation,
            action=action,
            prop_op=prop_op,
            data=data,
        )
        _record_property_metadata_change(
            result,
            mutation,
            uid=uid,
            novel_id=data.get("novel_id", ""),
            world_id=local_world_id(
                data.get("novel_id", ""),
                prop_op.get("world_id", data.get("world_id", "")),
            ),
        )
    return added_props, invalidated_props


def _append_entity_property_outcome(
    result: WriteResult,
    mutation: dict,
    *,
    action: str,
    prop_op: dict,
    data: dict,
) -> None:
    """Record the externally visible outcome of one entity property operation.

    Args:
        result: Mutable result object receiving the property outcome.
        mutation: Property-manager result for the operation.
        action: Public operation label, either ``set`` or ``invalidate``.
        prop_op: Original property operation descriptor.
        data: Entity fields containing novel and world scope.

    Returns:
        None. The normalized mutation outcome is appended to ``result.property_outcomes``.

    Example:
        If ``境界`` resolves ambiguously while updating ``uid-linye-01``, this appends candidate details instead of selecting a slot."""
    outcome = {
        "action": action,
        "requested_key": prop_op["key"],
        "property_uid": mutation.get("property_uid", ""),
        "canonical_key": mutation.get("canonical_key", prop_op["key"]),
        "resolution_action": mutation.get("resolution_action", ""),
        "status": mutation["status"],
        "world_id": local_world_id(
            data.get("novel_id", ""),
            prop_op.get("world_id", data.get("world_id", "")),
        ),
    }
    if action == "set":
        outcome["values"] = list(prop_op.get("values") or [])
    outcome.update(_property_temporal_projection(mutation))
    if mutation.get("candidates"):
        outcome["candidates"] = mutation["candidates"]
    result.property_outcomes.append(outcome)


def _apply_entity_scalar_updates(tx, data: dict) -> bool:
    """Apply summary, temporal fields, and aliases for an entity update.

    Args:
        tx: Neo4j transaction that owns the uncommitted mutation.
        data: Entity fields describing scalar and alias changes.

    Returns:
        True when at least one entity temporal interval field was supplied.

    Example:
        Supplying ``story_until=3000000`` for ``uid-linye-01`` reports a story change; changing only its summary does not."""
    uid = data["uid"]
    if data.get("summary") is not None:
        _set_entity_summary_value(tx, uid, data["summary"], data.get("profile_chapter", ""))

    if "valid_from" in data and data["valid_from"] is not None:
        tx.run(
            "MATCH (n:Entity {uid: $uid}) SET n.valid_from = $valid_from",
            uid=uid,
            valid_from=normalize_chapter(data["valid_from"]),
        )
    if "valid_until" in data and data["valid_until"] is not None:
        tx.run(
            "MATCH (n:Entity {uid: $uid}) SET n.valid_until = $valid_until",
            uid=uid,
            valid_until=normalize_chapter(data["valid_until"]),
        )
    if data.get("add_aliases"):
        _create_alias_nodes(
            tx,
            uid,
            data["add_aliases"],
            novel_id=data.get("novel_id", ""),
        )
    return any(data.get(key) is not None for key in ("valid_from", "valid_until"))


def _entity_update_has_changes(
    data: dict,
    *,
    uid: str,
    added_props: list[dict],
    invalidated_props: list[dict],
    result: WriteResult,
    story_changed: bool,
) -> bool:
    """Determine whether an entity update emitted any durable change.

    Args:
        data: Entity fields describing the requested update.
        uid: Entity UID whose metadata changes are being checked.
        added_props: Property versions created or updated by the operation.
        invalidated_props: Property versions invalidated by the operation.
        result: Mutable result containing metadata change records.
        story_changed: Whether an entity interval field was supplied.

    Returns:
        True when the update should emit an ``EntityUpdated`` record.

    Example:
        Repeating the current summary with no property operations returns false, while creating a new ``境界`` version makes it true."""
    return bool(
        added_props
        or invalidated_props
        or data.get("add_aliases")
        or any(
            isinstance(change, (PropertyAliasAdded, PropertyCanonicalRenamed))
            and change.entity_uid == uid
            for change in result.changes
        )
        or data.get("summary") is not None
        or story_changed
    )


def _append_entity_update_change(
    result: WriteResult,
    data: dict,
    *,
    uid: str,
    name: str,
    added_props: list[dict],
    invalidated_props: list[dict],
    story_changed: bool,
) -> None:
    """Append the aggregate ``EntityUpdated`` record for one entity mutation.

    Args:
        result: Mutable result object receiving the aggregate change.
        data: Entity fields associated with the update.
        uid: Updated entity UID.
        name: Entity name captured for the change record.
        added_props: Property versions created or updated by the operation.
        invalidated_props: Property versions invalidated by the operation.
        story_changed: Whether an entity interval field was supplied.

    Returns:
        None. One ``EntityUpdated`` change record is appended to ``result.changes``.

    Example:
        Changing ``uid-linye-01`` summary and one property in chapter 12 is summarized by one aggregate update record."""
    result.changes.append(EntityUpdated(
        timestamp=datetime.datetime.now().isoformat(),
        novel_id=data.get("novel_id", ""),
        uid=uid,
        name=name,
        world_id=data.get("local_world_id", ""),
        added_aliases=[_normalize_alias(a) for a in data.get("add_aliases", [])],
        added_properties=added_props,
        invalidated_properties=invalidated_props,
        summary_changed=data.get("summary") is not None,
        story_interval_changed=story_changed,
    ))


def _execute_fact_create(tx, op, result: WriteResult):
    """Create a fact edge, assign its story position, and synchronize derived labels.

    Args:
        tx: Active Neo4j transaction owning the edge, label, and result writes.
        op: Fact-create operation with endpoint UIDs, relation, tenant/world, reveal chapter, and optional temporal anchor.
        result: Mutable batch result receiving the edge UID and ``EdgeCreated`` record.

    Returns:
        ``None``; generated edge identity and change metadata are appended to ``result``.

    Example:
        A chapter-12 extraction creates ``KNOWS(uid-linye-01, uid-wudao-02)`` in ``tcjbf`` / ``W0``; absent an explicit rank, the transaction allocates the next rank and records reveal ``ch.00012``.
    """
    edge_uid = generate_uid()
    relation = op.relation

    world_id = op.world_id or DEFAULT_WORLD_ID
    # Cross-world reference: temporal.world overrides even without mode="past"
    if op.temporal and op.temporal.get("world"):
        world_id = op.temporal.get("world")
    revealed_at = normalize_chapter(op.revealed_at or op.valid_from)

    # Rank assignment: explicit event anchor > explicit trusted coordinate >
    # extraction-time temporal placement > automatic forward allocation.
    story_from = op.story_from
    temporal = op.temporal or {}
    anchor_uid = temporal.get("anchor_event_uid", "")
    anchor_position = temporal.get("anchor_position", "")
    if anchor_uid or anchor_position:
        if story_from is not None:
            raise ValueError(
                "story_from cannot be combined with an explicit event anchor"
            )
        story_from = rank_for_event_anchor(
            tx, world_id, anchor_uid, anchor_position
        )
    elif temporal.get("placement") is not None:
        if story_from is not None:
            raise ValueError("story_from cannot be combined with placement")
        story_from = rank_for_placement(
            tx,
            world_id,
            temporal["placement"],
            novel_id=op.novel_id,
        )
    elif story_from is not None:
        observe_rank(tx, world_id, story_from)
    elif temporal.get("mode") == "past":
        story_from = assign_rank(tx, world_id, temporal)
    else:
        story_from = next_rank(tx, world_id)

    tx.run(
        f"""
        MATCH (a:Entity {{uid: $source_uid}})
        MATCH (b:Entity {{uid: $target_uid}})
        CREATE (a)-[r:`{relation}` {{
            uid: $uid,
            role: $role,
            description: $description,
            valid_from: $valid_from,
            valid_until: '',
            is_valid: true,
            source_text: $source_text,
            world_id: $world_id,
            novel_id: $novel_id,
            story_from: $story_from,
            story_until: '',
            revealed_at: $revealed_at,
            event_uid: $event_uid,
            inherits_event_start: $inherits_event_start,
            created_at: datetime()
        }}]->(b)
        """,
        source_uid=op.source_uid,
        target_uid=op.target_uid,
        uid=edge_uid,
        role=op.role,
        description=op.description,
        valid_from=normalize_chapter(op.valid_from),
        source_text=op.source_text,
        world_id=world_id,
        novel_id=op.novel_id,
        story_from=story_from,
        revealed_at=[revealed_at],
        event_uid=op.event_uid,
        inherits_event_start=op.inherits_event_start,
    )

    # Label sync
    target_type_record = tx.run(
        "MATCH (n:Entity {uid: $uid}) RETURN n.type AS type", uid=op.target_uid
    ).single()
    target_type = target_type_record["type"] if target_type_record else ""
    target_name_record = tx.run(
        "MATCH (n:Entity {uid: $uid}) RETURN n.name AS name", uid=op.target_uid
    ).single()
    target_name = target_name_record["name"] if target_name_record else ""

    sync_label_on_edge_create(
        tx, relation, op.source_uid, target_type, target_name,
        novel_id=op.novel_id or _novel_of(tx, op.source_uid),
        valid_from=op.valid_from, story_from=story_from,
        world_id=world_id, revealed_at=revealed_at,
        source_fact_uid=edge_uid,
    )

    result.facts_created.append({
        "uid": edge_uid,
        "source": op.source_uid,
        "target": op.target_uid,
        "relation": relation,
    })

    result.changes.append(EdgeCreated(
        timestamp=datetime.datetime.now().isoformat(),
        novel_id=op.novel_id,
        uid=edge_uid,
        source_uid=op.source_uid,
        target_uid=op.target_uid,
        relation=relation,
        role=op.role,
        world_id=op.local_world_id or world_id,
        story_from=story_from or 0,
        story_until="",
        description=op.description,
        revealed_at=[revealed_at],
        valid_from=normalize_chapter(op.valid_from),
    ))


def _execute_fact_invalidate(tx, op, result: WriteResult):
    """Soft-invalidate an existing fact by closing its validity and story intervals.

    Args:
        tx: Active transaction owning the edge and derived-label update.
        op: Fact operation identifying edge UID, relation, endpoints, and requested end coordinates.
        result: Mutable batch result receiving the invalidated UID and ``EdgeInvalidated`` record.

    Returns:
        ``None``; the edge is retained with ``is_valid=False`` so its history remains queryable.

    Example:
        If the ``KNOWS`` fact between ``uid-linye-01`` and ``uid-wudao-02`` stops being true after chapter 12, this operation closes it without deleting its UID.
    """
    relation = op.relation
    if op.world_id:
        lock_world(tx, op.world_id)
    record = tx.run(
        f"""
        MATCH (a:Entity {{uid: $source_uid}})-[r:`{relation}` {{uid: $existing_uid}}]->
              (b:Entity {{uid: $target_uid}})
        RETURN r.is_valid AS is_valid, r.valid_from AS valid_from,
               r.valid_until AS valid_until, r.story_from AS story_from,
               r.story_until AS story_until, r.world_id AS world_id,
               r.novel_id AS novel_id,
               b.type AS target_type, b.name AS target_name
        """,
        source_uid=op.source_uid,
        target_uid=op.target_uid,
        existing_uid=op.existing_uid,
    ).single()
    if record is None:
        raise ValueError(f"Edge not found: {op.existing_uid}")
    if record.get("is_valid") is False or record.get("valid_until") not in (None, ""):
        return

    world_id = record.get("world_id") or op.world_id or DEFAULT_WORLD_ID
    novel_id = record.get("novel_id") or op.novel_id or _novel_of(tx, op.source_uid)
    old_story = record.get("story_from") or 0
    story_until = op.story_until
    placement = (op.temporal or {}).get("placement")
    if placement is not None and story_until not in (None, ""):
        raise ValueError("story_until cannot be combined with placement")
    if placement is not None:
        for bound in (placement.after, placement.before):
            if bound and bound.uid.strip() == op.existing_uid:
                raise ValueError("fact cannot use itself as a story placement anchor")
        try:
            old_story = int(old_story)
        except (TypeError, ValueError) as exc:
            raise ValueError("fact has an invalid story_from rank") from exc
        story_until = rank_for_placement(
            tx,
            world_id,
            placement,
            novel_id=op.novel_id,
            lower_bound=old_story,
        )
        if story_until <= old_story:
            raise ValueError(
                f"story_until {story_until} must be greater than story_from {old_story}"
            )
    elif story_until in (None, ""):
        try:
            old_story = int(old_story)
        except (TypeError, ValueError) as exc:
            raise ValueError("fact has an invalid story_from rank") from exc
        observe_rank(tx, world_id, old_story)
        story_until = next_rank(tx, world_id)
    else:
        try:
            story_until = int(story_until)
        except (TypeError, ValueError) as exc:
            raise ValueError("story_until must be an integer rank") from exc
        if story_until < 0:
            raise ValueError("story_until must be non-negative")
        try:
            old_story = int(old_story)
        except (TypeError, ValueError) as exc:
            raise ValueError("fact has an invalid story_from rank") from exc
        if story_until <= old_story:
            raise ValueError(
                f"story_until {story_until} must be greater than story_from {old_story}"
            )
        observe_rank(tx, world_id, story_until)

    valid_until = normalize_chapter(op.valid_until)
    tx.run(
        f"""
        MATCH (a:Entity {{uid: $source_uid}})-[r:`{relation}` {{uid: $existing_uid}}]->
              (b:Entity {{uid: $target_uid}})
        SET r.is_valid = false, r.valid_until = $valid_until, r.story_until = $story_until
        """,
        source_uid=op.source_uid,
        target_uid=op.target_uid,
        existing_uid=op.existing_uid,
        valid_until=valid_until,
        story_until=normalize_rank(story_until),
    )

    target_type = record.get("target_type") or ""
    target_name = record.get("target_name") or ""

    sync_label_on_edge_invalidate(
        tx, relation, op.source_uid, target_type, target_name,
        novel_id=novel_id,
        world_id=world_id,
        valid_until=valid_until, story_until=normalize_rank(story_until),
        source_fact_uid=op.existing_uid,
    )

    result.facts_invalidated.append(op.existing_uid)

    result.changes.append(EdgeInvalidated(
        timestamp=datetime.datetime.now().isoformat(), novel_id=novel_id,
        uid=op.existing_uid,
        source_uid=op.source_uid,
        target_uid=op.target_uid,
        relation=op.relation,
        story_until=normalize_rank(story_until),
        story_from=old_story,
        valid_until=valid_until,
        world_id=local_world_id(novel_id, world_id),
    ))


def _execute_fact_update(tx, op: FactWriteOp, result: WriteResult) -> None:
    """Amend one locked edge and record the exact fields changed in this chapter.

    Raises:
        ValueError: The edge disappeared or the update precedes its first reveal.
    """
    lock_world(tx, op.world_id)
    params = {"uid": op.existing_uid, "novel": op.novel_id, "world": op.world_id}
    match = "MATCH ()-[r {uid: $uid, novel_id: $novel, world_id: $world}]->() "
    row = tx.run(
        match + "RETURN r.role AS role, r.description AS description, r.valid_from AS valid_from, "
        "r.revealed_at AS reveals, r.fact_metadata_history AS history",
        **params,
    ).single()
    if row is None:
        raise ValueError(f"Fact {op.existing_uid!r} no longer exists in the requested world")
    initial_reveal = min((value for value in (row["reveals"] or []) if value), default=row["valid_from"] or "")
    chapter = normalize_chapter(op.revealed_at or initial_reveal)
    if initial_reveal and chapter < initial_reveal:
        raise ValueError("fact metadata cannot be revealed before the fact exists")
    requested = {"role": op.role, "description": op.description}
    previous_role, previous_description = fact_metadata_at(
        row["history"], chapter=chapter, role=row["role"], description=row["description"],
    )
    previous = {"role": previous_role, "description": previous_description}
    fields = {field: value for field, value in requested.items()
              if value is not None and value != previous[field]}
    if not fields:
        return
    history, role, description = amend_fact_metadata(row, chapter=chapter, fields=fields)
    tx.run(
        match + "SET r.role = $role, r.description = $description, r.fact_metadata_history = $history",
        **params, role=role, description=description, history=history,
    ).consume()
    role, description = fact_metadata_at(history, chapter=chapter)
    result.changes.append(EdgeUpdated(
        timestamp=datetime.datetime.now().isoformat(), novel_id=op.novel_id,
        uid=op.existing_uid, source_uid=op.source_uid, target_uid=op.target_uid,
        relation=op.relation, new_role=role, new_description=description,
        revealed_at=chapter, world_id=local_world_id(op.novel_id, op.world_id),
        updated_fields=tuple(fields),
    ))


def _execute_fact_delete(tx, op, result: WriteResult):
    """Physically delete an edge and revoke any label it triggered (hard delete).

Unlike _execute_fact_invalidate (soft, sets is_valid=false), this removes the
edge outright and physically revokes the triggered label, leaving no residue.

    Args:
        tx: Open Neo4j transaction for the write batch.
        op: ``FactWriteOp`` for a hard delete, including relation, source/target
            UIDs, existing edge UID, and optional novel scope. For example, it can
            identify a false ``KNOWS`` edge from ``uid-linye-01`` to
            ``uid-wudao-02``.
        result: Mutable ``WriteResult`` receiving the invalidated edge UID and an
            ``EdgeDeleted`` record.

    Returns:
        ``None``; mutates the transaction and ``result``.

    Example:
        Applying ``_execute_fact_delete(tx, op, result)`` removes that false edge;
        the result records its UID in ``facts_invalidated`` and appends
        ``EdgeDeleted`` while historical closure uses soft invalidation."""
    relation = op.relation

    # Read target type/name and the edge's storage world for label revocation
    # before deleting the edge. The world must come from the actual edge, not
    # from the caller's local/default scope, because one UID can hold the same
    # trigger relation in multiple worlds.
    target_rec = tx.run(
        f"""
        MATCH (a:Entity {{uid: $source_uid}})-[r:`{relation}` {{uid: $existing_uid}}]->
              (b:Entity {{uid: $target_uid}})
        RETURN b.type AS type, b.name AS name,
               r.world_id AS world_id, r.novel_id AS novel_id
        """,
        source_uid=op.source_uid,
        target_uid=op.target_uid,
        existing_uid=op.existing_uid,
    ).single()
    target_type = target_rec["type"] if target_rec else ""
    target_name = target_rec["name"] if target_rec else ""
    edge_world_id = (target_rec.get("world_id") or "") if target_rec else ""
    edge_novel_id = (
        (target_rec.get("novel_id") or "") if target_rec else ""
    ) or op.novel_id or _novel_of(tx, op.source_uid)

    # Physically delete the edge
    tx.run(
        f"""
        MATCH (a:Entity {{uid: $source_uid}})-[r:`{relation}` {{uid: $existing_uid}}]->(b:Entity {{uid: $target_uid}})
        DELETE r
        """,
        source_uid=op.source_uid,
        target_uid=op.target_uid,
        existing_uid=op.existing_uid,
    )

    # Revoke triggered label (physical)
    if edge_world_id:
        sync_label_on_edge_delete(
            tx, relation, op.source_uid, target_type, target_name,
            novel_id=edge_novel_id,
            world_id=edge_world_id, source_fact_uid=op.existing_uid,
        )

    result.facts_invalidated.append(op.existing_uid)
    result.changes.append(EdgeDeleted(
        timestamp=datetime.datetime.now().isoformat(),
        uid=op.existing_uid,
        source_uid=op.source_uid,
        target_uid=op.target_uid,
        relation=relation,
    ))


def _execute_entity_delete(tx, op, result: WriteResult):
    """Physically delete an entity and ALL of its attached structure — Alias nodes,
PropHistory nodes, every edge — plus the label ripple. Hard delete, no residue.

Label ripple: if the entity is a 势力/事件, every member pointing to it via a
label-triggering edge has a node-label revoked. The entity's own labels are
cleaned too.

NOTE: removes ALL edges touching the entity, including correct ones from other
chapters. Whether the deletion is appropriate is the caller's / permission
layer's responsibility — this tool only deletes cleanly and reports impact on
the EntityDeleted change record.

    Args:
        tx: Open Neo4j transaction for the write batch.
        op: ``EntityWriteOp`` whose ``entity_data`` names the target ``uid``; the
            delete operation also carries its ``novel_id`` scope.
        result: Mutable ``WriteResult`` receiving one ``EntityDeleted`` record with
            incident edge, alias, property-history, and label counts.

    Returns:
        ``None``; an absent entity is a no-op, while a present entity and attached
        structure are deleted in the transaction.

    Example:
        Applying ``_execute_entity_delete(tx, op, result)`` to the accidental
        duplicate ``uid-errant-01`` removes its aliases, property history, and all
        incident chapter facts; ``result.changes[-1]`` reports those counts for
        review before the surrounding batch commits."""
    uid = op.entity_data["uid"]

    info = tx.run(
        "MATCH (n:Entity {uid: $uid}) RETURN n.name AS name, "
        "n.novel_id AS novel_id",
        uid=uid,
    ).single()
    if not info:
        return  # already gone — noop
    name = info["name"] or ""
    novel_id = info["novel_id"] or ""

    labels_revoked = 0

    # 1. Revoke the supports owned by incoming facts, even after a rename or reclassification.
    incoming = tx.run(
        """
        MATCH (a:Entity)-[r]->(n:Entity {uid: $uid})
        WHERE a.novel_id = $novel_id AND r.novel_id = $novel_id
          AND type(r) IN $rels AND r.uid <> ''
        RETURN a.uid AS src, r.uid AS fact_uid, r.world_id AS world_id
        ORDER BY src, fact_uid
        """,
        uid=uid, novel_id=novel_id, rels=list(LABEL_TRIGGER_RELATIONS),
    )
    for rec in incoming:
        delete_label(
            tx, rec["src"], name, novel_id=novel_id,
            world_id=rec["world_id"] or "", source_fact_uid=rec["fact_uid"],
        )
        labels_revoked += 1

    # 2. Entity's OWN labels (it as source of HAS_LABEL) — physically clean
    own_labels = [
        r["name"] for r in tx.run(
            "MATCH (n:Entity {uid: $uid, novel_id: $novel_id})-[:HAS_LABEL]->"
            "(l:Label {novel_id: $novel_id}) RETURN DISTINCT l.name AS name",
            uid=uid, novel_id=novel_id,
        )
    ]
    for lname in own_labels:
        delete_label(tx, uid, lname, novel_id=novel_id)

    # 3. Count + delete Alias and PropHistory nodes (else they orphan in the graph)
    n_alias = tx.run(
        "MATCH (n:Entity {uid: $uid})-[:HAS_ALIAS]->(a:Alias) RETURN count(a) AS c", uid=uid
    ).single()["c"]
    tx.run("MATCH (n:Entity {uid: $uid})-[:HAS_ALIAS]->(a:Alias) DETACH DELETE a", uid=uid)

    n_prop = tx.run(
        "MATCH (n:Entity {uid: $uid})-[:HAS_HISTORY]->(h:PropHistory) RETURN count(h) AS c", uid=uid
    ).single()["c"]
    tx.run("MATCH (n:Entity {uid: $uid})-[:HAS_HISTORY]->(h:PropHistory) DETACH DELETE h", uid=uid)

    # 4. Count relationship edges (excluding structural ones), then delete entity
    n_edges = tx.run(
        """
        MATCH (n:Entity {uid: $uid})-[r]-(m)
        WHERE NOT type(r) IN ['HAS_ALIAS', 'HAS_HISTORY', 'HAS_LABEL']
        RETURN count(r) AS c
        """,
        uid=uid,
    ).single()["c"]
    tx.run("MATCH (n:Entity {uid: $uid}) DETACH DELETE n", uid=uid)

    result.changes.append(EntityDeleted(
        timestamp=datetime.datetime.now().isoformat(),
        uid=uid, name=name,
        edges_deleted=n_edges, aliases_deleted=n_alias,
        props_deleted=n_prop, labels_revoked=labels_revoked,
    ))


# ── World update ───────────────────────────────────────────


def _execute_world_update(tx, op: WorldWriteOp, result: WriteResult):
    """Update non-empty world metadata fields and append ``WorldUpdated``.

    Args:
        tx: Active Neo4j transaction owned by the outer write boundary.
        op: ``WorldWriteOp`` whose payload identifies the world and supplies label, description, or progress to replace.
        result: Mutable batch result receiving a change record when a field is written.

    Returns:
        ``None``; empty or omitted fields are not written.

    Example:
        Updating ``tcjbf`` world ``W1`` description to ``方源重生前经历的五百年世界线`` changes that field and records the update.
    """
    data = op.world_data
    wid = data["world_id"]
    sets = []
    params = {"wid": wid}
    r = WorldUpdated(timestamp=datetime.datetime.now().isoformat(), world_id=wid)

    if "label" in data and data["label"]:
        sets.append("w.label = $label")
        params["label"] = data["label"]
        r.label = data["label"]
    if "description" in data and data["description"]:
        sets.append("w.description = $desc")
        params["desc"] = data["description"]
        r.description = data["description"]
    if "progress" in data and data["progress"]:
        sets.append("w.progress = $prog")
        params["prog"] = data["progress"]
        r.progress = data["progress"]

    if sets:
        tx.run(
            f"MATCH (w:World {{world_id: $wid}}) SET {', '.join(sets)}",
            **params,
        )
        result.changes.append(r)


# ── Entity direct-set operations ───────────────────────────


def _execute_entity_set_name(tx, op, result: WriteResult):
    """Rename one scoped entity and retain both names as scoped aliases.

    Args:
        tx: Neo4j transaction that owns the rename.
        op: Entity write operation containing UID, new name, and ``novel_id``.
        result: Mutable batch result receiving the rename change record.

    Raises:
        ValueError: If the target entity is absent from the requested novel.

    Returns:
        ``None``; Returns no value; renames within the caller-owned transaction and appends an ``EntityNameChanged`` record to ``result.changes``.

    Example:
        When chapter 12 renames ``uid-linye-01`` from ``林越`` to ``CC`` in ``tcjbf``, the helper returns ``None``, adds an ``EntityNameChanged`` record to ``result.changes``, and retains both names as scoped aliases."""
    data = op.entity_data
    uid = data["uid"]
    novel_id = data["novel_id"]
    old_name_rec = tx.run(
        "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) RETURN n.name AS name",
        uid=uid,
        novel_id=novel_id,
    ).single()
    if old_name_rec is None:
        raise ValueError(f"Entity {uid!r} not found in novel {novel_id!r}")
    old_name = old_name_rec["name"] or ""
    new_name = data["name"]
    chapter = data.get("profile_chapter", "")
    revision = chapter_profile_revision(chapter, new_name) if chapter else None

    tx.run(
        "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) "
        "SET n.name = $name, n.updated_at = datetime(), "
        "n.profile_names = CASE WHEN $revision IS NULL THEN n.profile_names "
        "ELSE coalesce(n.profile_names, []) + [$revision] END",
        uid=uid,
        name=new_name,
        novel_id=novel_id,
        revision=revision,
    )

    # Auto-register old name and new name as aliases
    if old_name:
        _create_alias_nodes(tx, uid, [{"name": old_name}], novel_id=novel_id)
    if new_name:
        _create_alias_nodes(tx, uid, [{"name": new_name, "valid_from": chapter}], novel_id=novel_id)

    result.changes.append(EntityNameChanged(
        timestamp=datetime.datetime.now().isoformat(),
        novel_id=novel_id,
        uid=uid,
        old_name=old_name,
        new_name=new_name,
    ))


def _execute_entity_set_type(tx, op, result: WriteResult):
    """Change an entity's type label and append ``EntityTypeChanged``.

    Args:
        tx: Active transaction owning the node-label and type-property update.
        op: Entity write operation carrying the entity UID and new type label.
        result: Mutable batch result receiving old and new type values.

    Returns:
        ``None``; updates the entity in the caller's transaction.

    Example:
        A reviewed correction changes ``uid-linye-01`` from ``人物`` to ``组织`` and records both type values in the chapter result.
    """
    data = op.entity_data
    uid = data["uid"]
    old_rec = tx.run(
        "MATCH (n:Entity {uid: $uid}) RETURN n.name AS name, n.type AS type", uid=uid
    ).single()
    old_type = old_rec["type"] if old_rec else ""
    name = old_rec["name"] if old_rec else ""
    new_type = data["type"]

    tx.run(
        f"MATCH (n:Entity {{uid: $uid}}) REMOVE n:`{old_type}` SET n.type = $type, n.updated_at = datetime()",
        uid=uid, type=new_type,
    )

    result.changes.append(EntityTypeChanged(
        timestamp=datetime.datetime.now().isoformat(),
        uid=uid, name=name, old_type=old_type, new_type=new_type,
    ))


def _set_entity_summary_value(tx, uid: str, summary: str, chapter: str) -> None:
    """Write the current summary and append its reveal evidence when dated.

    Args:
        tx: Caller-owned graph transaction.
        uid: Resolved globally unique entity UID.
        summary: Replacement current summary.
        chapter: Normalized reveal chapter, or empty for an undated update.
    """
    revision = chapter_profile_revision(chapter, summary) if chapter else None
    tx.run(
        "MATCH (n:Entity {uid: $uid}) "
        "SET n.summary = $summary, n.updated_at = datetime(), "
        "n.profile_summaries = CASE WHEN $revision IS NULL THEN n.profile_summaries "
        "ELSE coalesce(n.profile_summaries, []) + [$revision] END",
        uid=uid, summary=summary, revision=revision,
    )


def _execute_entity_set_summary(tx, op, result: WriteResult):
    """Replace an entity summary and append ``EntitySummaryChanged``.

    Args:
        tx: Active transaction owning the summary update.
        op: Entity write operation with UID and replacement summary.
        result: Mutable batch result receiving the old and new summaries.

    Returns:
        ``None``; the operation also makes the entity eligible for deferred summary-embedding refresh.

    Example:
        Chapter 12 updates ``uid-linye-01`` summary to ``协助林越调查旧城密室``; the result is included in the chapter write and its embedding target is refreshed after commit.
    """
    data = op.entity_data
    uid = data["uid"]
    old_rec = tx.run(
        "MATCH (n:Entity {uid: $uid}) RETURN n.name AS name, n.summary AS summary", uid=uid
    ).single()
    old_summary = (old_rec["summary"] or "") if old_rec else ""
    name = old_rec["name"] if old_rec else ""
    new_summary = data.get("summary", "")

    _set_entity_summary_value(tx, uid, new_summary, data.get("profile_chapter", ""))

    result.changes.append(EntitySummaryChanged(
        timestamp=datetime.datetime.now().isoformat(),
        uid=uid, name=name, old_summary=old_summary, new_summary=new_summary,
    ))


def _rank_coordinate(value) -> int:
    """Validate one persisted or requested story coordinate."""
    if isinstance(value, str) and value.strip().isdecimal():
        value = int(value)
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("story rank must be a non-negative integer")
    return value


def _updated_story_bounds(old, story_from, story_until) -> tuple[int, str]:
    """Resolve supplied coordinates against the stored half-open interval."""
    start = _rank_coordinate((old.get("sf") or 0) if story_from is None else story_from)
    end = (old.get("su") or "") if story_until is None else story_until
    if end != "":
        end_rank = _rank_coordinate(end)
        if end_rank <= start:
            raise ValueError(f"story_until {end_rank} must be greater than story_from {start}")
        end = str(end_rank) if story_until is not None else end
    return start, end


def _observe_story_bounds(tx, world_id: str, start: int, end: str) -> None:
    """Include the highest new endpoint in this world's allocator frontier."""
    if world_id:
        observe_rank(tx, world_id, int(end) if end else start)


def _execute_entity_set_story(tx, op, result: WriteResult):
    """Correct an entity interval and update its explicitly inherited edges."""
    _retime_entity_story(tx, op.entity_data, result)


def _retime_entity_story(tx, data: dict, result: WriteResult) -> bool:
    """Validate and write an entity's story interval inside its caller's transaction.

    Event-start corrections update participation edges recorded as inheriting
    that start. The same fact-original write path keeps each label source in sync.
    """
    start, end = data.get("story_from"), data.get("story_until")
    placement, allocate_end = data.get("end_placement"), data.get("end_story", False)
    if start is None and end is None and placement is None and not allocate_end:
        return False
    if placement is not None and end is not None:
        raise ValueError("story_until cannot be combined with placement")
    if placement is not None and not isinstance(placement, StoryPlacement):
        raise TypeError("placement must be a StoryPlacement")
    uid, novel_id = data["uid"], data["novel_id"]
    parameters = {"uid": uid, "novel_id": novel_id}
    world_query = (
        "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) "
        "RETURN n.world_id AS world_id"
    )
    scope = tx.run(world_query, **parameters).single()
    if scope is None:
        raise ValueError(f"Entity not found: {uid}")
    world = scope.get("world_id") or ""
    if data.get("world_id") and world != data["world_id"]:
        raise ValueError(f"Entity {uid} is outside the requested world")
    if world:
        lock_world(tx, world)
    old = tx.run(
        "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) "
        "RETURN n.type AS type, n.name AS name, n.story_from AS sf, n.story_until AS su",
        **parameters,
    ).single()
    if old is None:
        raise ValueError(f"Entity not found: {uid}")
    old_start, old_end = old.get("sf") or 0, old.get("su") or ""
    if allocate_end and old_end:
        data.pop("valid_until", None)
        end, placement, allocate_end = None, None, False
    new_start = _rank_coordinate(old_start if start is None else start)
    participant_moves = []
    if old.get("type") == "事件" and new_start != old_start and world:
        participant_moves = _plan_inherited_participant_moves(tx, uid, novel_id, world, new_start)
    if end is None and (placement is not None or allocate_end) and not old_end:
        if placement is not None:
            end = rank_for_placement(tx, world, placement, novel_id=novel_id, lower_bound=new_start)
        else:
            observe_rank(tx, world, new_start)
            end = next_rank(tx, world)
    new_start, new_end = _updated_story_bounds(old, new_start, end)
    if new_start == old_start and new_end == old_end:
        return False
    _observe_story_bounds(tx, world, new_start, new_end)
    tx.run(
        "MATCH (n:Entity {uid: $uid, novel_id: $novel_id}) "
        "SET n.story_from = $sf, n.story_until = $su, n.updated_at = datetime()",
        **parameters, sf=new_start, su=new_end,
    )
    result.changes.append(EntityStoryChanged(
        timestamp=datetime.datetime.now().isoformat(), novel_id=novel_id,
        uid=uid, name=old.get("name") or "",
        old_story_from=old_start, new_story_from=new_start,
        old_story_until=old_end, new_story_until=new_end,
        world_id=local_world_id(novel_id, world),
    ))
    for op, row in participant_moves:
        _execute_fact_set_story(tx, op, result, inherited_move=True, old=row)
    return True


def _plan_inherited_participant_moves(
    tx, event_uid: str, novel_id: str, world_id: str, story_from: int,
) -> list[tuple[FactWriteOp, object]]:
    """Read and validate inherited participation starts before moving the event."""
    participants = list(tx.run(
        """
        MATCH (participant:Entity {novel_id: $novel_id})
              -[r:PARTICIPATED_IN {novel_id: $novel_id, world_id: $world_id}]->
              (:Entity {uid: $event_uid, novel_id: $novel_id})
        WHERE r.inherits_event_start = true
        RETURN participant.uid AS participant_uid, r.uid AS fact_uid
        ORDER BY fact_uid
        """,
        event_uid=event_uid, novel_id=novel_id, world_id=world_id,
    ))
    moves = []
    for participant in participants:
        op = FactWriteOp(
            "set_story", source_uid=participant["participant_uid"], target_uid=event_uid,
            relation="PARTICIPATED_IN", existing_uid=participant["fact_uid"],
            world_id=world_id, novel_id=novel_id, story_from=story_from, story_until=None,
        )
        old = _read_fact_time(tx, op)
        _updated_story_bounds(old, story_from, None)
        moves.append((op, old))
    return moves


def _execute_entity_invalidate(tx, op, result: WriteResult):
    """Close an entity's story interval without physically deleting its history.

    Args:
        tx: Active transaction owning the entity update.
        op: Entity invalidation operation with target UID and ``story_until`` boundary.
        result: Mutable batch result receiving ``EntityInvalidated``.

    Returns:
        ``None``; the node and attached historical records remain in the graph.

    Example:
        When ``uid-linye-01`` ceases to exist in the story after rank 4000000, this operation sets that endpoint and records invalidation rather than deleting the entity.
    """
    data = op.entity_data
    uid = data["uid"]
    old_rec = tx.run(
        "MATCH (n:Entity {uid: $uid}) RETURN n.name AS name", uid=uid
    ).single()
    name = old_rec["name"] if old_rec else ""

    story_until = data.get("story_until", "")
    tx.run(
        "MATCH (n:Entity {uid: $uid}) SET n.story_until = $su, n.updated_at = datetime()",
        uid=uid, su=story_until,
    )

    result.changes.append(EntityInvalidated(
        timestamp=datetime.datetime.now().isoformat(),
        uid=uid, name=name, story_until=story_until,
    ))


# ── Edge set_story ─────────────────────────────────────────


_FACT_TIME_MATCH = """
    MATCH (:Entity {uid: $source_uid, novel_id: $novel_id})
          -[r {uid: $uid, novel_id: $novel_id, world_id: $world_id}]->
          (:Entity {uid: $target_uid, novel_id: $novel_id})
    WHERE type(r) = $relation
"""


def _fact_time_parameters(op: FactWriteOp) -> dict:
    """Build exact novel and storage-world scoping for a temporal fact repair."""
    return {
        "uid": op.existing_uid,
        "source_uid": op.source_uid,
        "target_uid": op.target_uid,
        "relation": op.relation,
        "novel_id": op.novel_id,
        "world_id": op.world_id,
    }


def _read_fact_time(tx, op: FactWriteOp):
    """Read the fact's current temporal fields while holding its world lock."""
    lock_world(tx, op.world_id)
    row = tx.run(
        _FACT_TIME_MATCH
        + " RETURN r.story_from AS sf, r.story_until AS su, r.valid_from AS valid_from,"
          " r.revealed_at AS revealed_at, r.inherits_event_start AS inherits_event_start",
        **_fact_time_parameters(op),
    ).single()
    if row is None:
        raise ValueError(f"Edge not found: {op.existing_uid}")
    return row


def _write_fact_time(tx, op: FactWriteOp, changes: dict, start: int, end: str) -> None:
    """Write a fact and its source label together in the caller's transaction."""
    tx.run(_FACT_TIME_MATCH + " SET r += $changes", **_fact_time_parameters(op), changes=changes)
    if op.relation in LABEL_TRIGGER_RELATIONS:
        reveals = changes.get("revealed_at")
        sync_label_story_correction(
            tx, source_uid=op.source_uid, fact_uid=op.existing_uid, novel_id=op.novel_id,
            world_id=op.world_id, story_from=start, story_until=end,
            valid_from=changes.get("valid_from"), revealed_at=reveals[0] if reveals else None,
        )


def _execute_fact_set_story(tx, op, result: WriteResult, *, inherited_move: bool = False, old=None):
    """Correct a story interval and its label without changing fact identity."""
    if old is None:
        old = _read_fact_time(tx, op)
    old_start, old_end = old.get("sf") or 0, old.get("su") or ""
    start, end = _updated_story_bounds(old, op.story_from, op.story_until)
    detach = op.story_from is not None and old.get("inherits_event_start") and not inherited_move
    if start == old_start and end == old_end and not detach:
        return
    _observe_story_bounds(tx, op.world_id, start, end)
    changes = {"story_from": start, "story_until": end}
    if detach:
        changes["inherits_event_start"] = False
    _write_fact_time(tx, op, changes, start, end)
    result.changes.append(EdgeStoryChanged(
        timestamp=datetime.datetime.now().isoformat(), novel_id=op.novel_id,
        uid=op.existing_uid, source_uid=op.source_uid, target_uid=op.target_uid,
        relation=op.relation, old_story_from=old_start, new_story_from=start,
        old_story_until=old_end, new_story_until=end,
        world_id=local_world_id(op.novel_id, op.world_id),
    ))


def _execute_fact_set_time(tx, op, result: WriteResult):
    """Correct a fact's reveal/start coordinates and the linked label source."""
    old = _read_fact_time(tx, op)
    old_valid = old.get("valid_from") or ""
    old_story = old.get("sf") or 0
    old_revealed = list(old.get("revealed_at") or ())
    new_valid = normalize_chapter(op.valid_from) if op.valid_from else old_valid
    new_revealed = [normalize_chapter(op.revealed_at)] if op.revealed_at else old_revealed
    new_story, end = _updated_story_bounds(old, op.story_from, None)
    detach = op.story_from is not None and old.get("inherits_event_start")
    if (new_valid, new_story, new_revealed) == (old_valid, old_story, old_revealed) and not detach:
        return
    if op.story_from is not None:
        _observe_story_bounds(tx, op.world_id, new_story, end)
    changes = {"valid_from": new_valid, "story_from": new_story, "revealed_at": new_revealed}
    if detach:
        changes["inherits_event_start"] = False
    _write_fact_time(tx, op, changes, new_story, end)
    result.changes.append(EdgeTimeChanged(
        timestamp=datetime.datetime.now().isoformat(), novel_id=op.novel_id,
        uid=op.existing_uid, source_uid=op.source_uid, target_uid=op.target_uid,
        relation=op.relation, old_valid_from=old_valid, new_valid_from=new_valid,
        old_story_from=old_story, new_story_from=new_story,
        old_revealed_at=old_revealed, new_revealed_at=new_revealed,
        world_id=local_world_id(op.novel_id, op.world_id),
    ))


# ── Alias operations ───────────────────────────────────────


def _execute_alias_set(tx, op: AliasWriteOp, result: WriteResult):
    """Rename one Alias inside its entity and novel scope.

    Args:
        tx: Neo4j transaction that owns the alias mutation.
        op: Alias operation containing entity, names, and ``novel_id``.
        result: Mutable batch result receiving the alias change record.

    Returns:
        ``None``; Returns no value; renames the alias in the caller-owned transaction and appends an ``AliasSet`` record to ``result.changes``.

    Example:
        A reviewed correction renames alias ``CC`` to ``小越`` for ``uid-linye-01`` in ``tcjbf``; the helper returns ``None`` and ``result.changes`` gains an ``AliasSet`` record."""
    data = op.alias_data
    entity_uid = op.entity_uid
    old_name = data["old_name"]
    new_name = data["new_name"]
    novel_id = data["novel_id"]

    # Find Alias node by (entity_uid, old_name) and rename
    tx.run(
        """
        MATCH (n:Entity {uid: $entity_uid, novel_id: $novel_id})
              -[:HAS_ALIAS]->(a:Alias {name: $old_name, novel_id: $novel_id})
        SET a.name = $new_name
        """,
        entity_uid=entity_uid,
        old_name=old_name,
        new_name=new_name,
        novel_id=novel_id,
    )

    result.changes.append(AliasSet(
        timestamp=datetime.datetime.now().isoformat(),
        novel_id=novel_id,
        entity_uid=entity_uid,
        old_name=old_name,
        new_name=new_name,
    ))


def _execute_alias_delete(tx, op: AliasWriteOp, result: WriteResult):
    """Delete one Alias inside its entity and novel scope.

    Args:
        tx: Neo4j transaction that owns the alias mutation.
        op: Alias operation containing entity, name, and ``novel_id``.
        result: Mutable batch result receiving the deletion record.

    Returns:
        ``None``; Returns no value; deletes the alias in the caller-owned transaction and appends an ``AliasDeleted`` record to ``result.changes``.

    Example:
        Removing obsolete alias ``CC`` from ``uid-linye-01`` in ``tcjbf`` returns ``None`` and adds an ``AliasDeleted`` record to ``result.changes``; aliases in other novels are untouched."""
    data = op.alias_data
    entity_uid = op.entity_uid
    name = data["name"]
    novel_id = data["novel_id"]

    tx.run(
        """
        MATCH (n:Entity {uid: $entity_uid, novel_id: $novel_id})
              -[r:HAS_ALIAS]->(a:Alias {name: $name, novel_id: $novel_id})
        DETACH DELETE a
        """,
        entity_uid=entity_uid,
        name=name,
        novel_id=novel_id,
    )

    result.changes.append(AliasDeleted(
        timestamp=datetime.datetime.now().isoformat(),
        novel_id=novel_id,
        entity_uid=entity_uid,
        name=name,
    ))


# ── Property direct operations ─────────────────────────────


def _record_property_metadata_change(
    result: WriteResult,
    mutation: dict,
    *,
    uid: str,
    novel_id: str,
    world_id: str,
) -> None:
    """Append auditable name-metadata changes without inventing value versions.

    Args:
        result: Mutable ``WriteResult`` receiving a property metadata change record.
        mutation: Resolved metadata mutation mapping. ``resolution_action`` selects
            ``alias_added`` or ``canonical_renamed``; ``metadata_details`` carries
            the corresponding alias or old/new canonical keys.
        uid: Entity UID whose property name metadata changed.
        novel_id: Owning novel ID used to scope the audit change.
        world_id: Resolved world ID written onto the audit change.

    Returns:
        ``None``; appends a metadata change only for the two recognized actions and
        never appends a property value-history version.

    Example:
        With ``mutation={"resolution_action": "canonical_renamed", "property_uid": "prop-linye-cultivation", "canonical_key": "修为", "metadata_details": {"old_canonical_key": "境界", "new_canonical_key": "修为", "old_name_kept_as_alias": True}}``,
        ``_record_property_metadata_change(result, mutation, uid="uid-linye-01", novel_id="tcjbf", world_id="W0")``
        appends ``PropertyCanonicalRenamed`` and leaves value history unchanged."""
    action = mutation.get("resolution_action")
    details = mutation.get("metadata_details") or {}
    common = {
        "timestamp": datetime.datetime.now().isoformat(),
        "novel_id": novel_id,
        "entity_uid": uid,
        "property_uid": mutation.get("property_uid", ""),
        "world_id": world_id,
    }
    if action == "alias_added":
        result.changes.append(PropertyAliasAdded(
            **common,
            canonical_key=mutation.get("canonical_key", ""),
            alias=details.get("alias", mutation.get("requested_key", "")),
        ))
    elif action == "canonical_renamed":
        result.changes.append(PropertyCanonicalRenamed(
            **common,
            old_canonical_key=details.get("old_canonical_key", ""),
            new_canonical_key=details.get(
                "new_canonical_key", mutation.get("canonical_key", "")
            ),
            old_name_kept_as_alias=details.get("old_name_kept_as_alias", True),
        ))


def _resolve_direct_property(tx, op: PropertyWriteOp) -> dict:
    """Resolve the property slot targeted by one direct property operation.

    Args:
        tx: Active transaction used for tenant- and world-scoped slot resolution.
        op: ``PropertyWriteOp`` carrying entity UID, novel/world scope, and stable property UID or requested key.

    Returns:
        Property-manager resolution mapping with status and, on success, the exact slot. Ambiguous results include candidates and are not guessed.

    Example:
        A correction targeting ``uid-linye-01``'s ``境界`` property in ``tcjbf`` / ``W0`` resolves its exact stable slot before changing a version.
    """
    return resolve_property_slot(
        tx,
        op.entity_uid,
        novel_id=op.novel_id,
        world_id=op.world_id or DEFAULT_WORLD_ID,
        property_uid=op.property_uid,
        key=op.key,
    )


def _select_property_history_record(slot: dict, op: PropertyWriteOp) -> dict | None:
    """Select one projected property version without treating ``vN`` as identity.

    ``version_uid`` is the durable selector.  The story start remains a useful
    compatibility fallback for old callers and old histories, but it is never
    used when a UID was supplied.  Physical slots that were tombstoned by a
    delete are absent from the projection and therefore cannot be selected.
    """
    records = project_property_history(slot.get("history", {}))
    if op.version_uid:
        return next(
            (record for record in records
             if record.get("version_uid") == op.version_uid),
            None,
        )
    if op.version is not None:
        return next(
            (record for record in records
             if int(record.get("version", 0)) == int(op.version)),
            None,
        )
    return next(
        (
            record for record in records
            if int(record.get("story_from", -1)) == int(op.story_from)
        ),
        None,
    )


def _execute_property_set(tx, op: PropertyWriteOp, result: WriteResult):
    """Correct one property version, resolved fail-closed to a stable slot UID.

    Args:
        tx: Open Neo4j transaction containing the property history.
        op: ``PropertyWriteOp`` identifying the entity, property slot/key, world,
            story rank, and replacement value(s).
        result: Mutable ``WriteResult`` receiving the set outcome and, when a
            matching version exists, a ``PropertySet`` change record.

    Returns:
        ``None``; unresolved or absent versions are left unchanged and recorded as
        outcomes where applicable.

    Example:
        With ``op`` targeting 林弦's ``境界`` version at rank ``3000000`` and
        ``values=["筑基"]``, ``_execute_property_set(tx, op, result)`` updates that
        exact version; an ambiguous slot resolution records candidates and does
        not alter the history."""
    resolved = _resolve_direct_property(tx, op)
    if resolved["status"] != "resolved":
        result.property_outcomes.append({
            "action": "set_version",
            "status": resolved["status"],
            "property_uid": op.property_uid,
            "requested_key": op.key,
            "candidates": resolved.get("candidates", []),
            "world_id": local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
        })
        return

    slot = resolved["slot"]
    property_uid = slot["property_uid"]
    new_values = op.values if isinstance(op.values, list) else [op.values]
    from graphMemory.middleware.property_timeline import project_property_history

    records = project_property_history(slot.get("history", {}))
    current = next(
        (
            record for record in records
            if (op.version_uid and record.get("version_uid") == op.version_uid)
            or (
                not op.version_uid
                and int(record.get("story_from", -1)) == int(op.story_from)
            )
        ),
        None,
    )
    if current is None:
        result.property_outcomes.append({
            "action": "set_version",
            "status": "version_not_found",
            "property_uid": property_uid,
            "version_uid": op.version_uid,
            "requested_key": op.key,
            "world_id": local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
        })
        return
    storage_index = int(current["version"])
    old_arr = list(slot["history"].get(f"v{storage_index}") or ())
    new_arr = old_arr[:4] + new_values
    tx.run(
        f"MATCH (h:PropHistory {{property_uid: $property_uid}}) "
        f"SET h.v{storage_index} = $arr, h.updated_at = datetime()",
        property_uid=property_uid,
        arr=new_arr,
    )
    position = records.index(current)
    previous_record = records[position - 1] if position else None
    next_record = records[position + 1] if position + 1 < len(records) else None
    result.changes.append(PropertySet(
        timestamp=datetime.datetime.now().isoformat(),
        novel_id=op.novel_id,
        entity_uid=op.entity_uid,
        property_uid=property_uid,
        canonical_key=slot["canonical_key"],
        requested_key=op.key,
        values=new_values,
        world_id=local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
        story_from=current["story_from"],
        version_uid=current.get("version_uid", ""),
        story_until=current.get("story_until", ""),
        end_revealed_at=current.get("end_revealed_at", ""),
        end_reveal_mode=current.get("end_reveal_mode", ""),
        end_reveal_source_uid=current.get("end_reveal_source_uid", ""),
        predecessor_version_uid=(
            previous_record.get("version_uid", "") if previous_record else ""
        ),
        successor_version_uid=(
            next_record.get("version_uid", "") if next_record else ""
        ),
    ))


def _property_story_version(slot: dict, op: PropertyWriteOp) -> tuple[int, list, dict]:
    """Resolve a version by stable UID, with physical index as an internal fallback."""
    from graphMemory.middleware.property_timeline import project_property_history

    records = project_property_history(slot.get("history", {}))
    expected = (
        _rank_coordinate(op.expected_story_from)
        if op.expected_story_from is not None
        else None
    )
    current_record = None
    if op.version_uid:
        current_record = next(
            (record for record in records if record.get("version_uid") == op.version_uid),
            None,
        )
    elif op.version is not None:
        if type(op.version) is not int or op.version < 1:
            raise ValueError("property version must be a positive integer")
        current_record = next(
            (record for record in records if int(record["version"]) == op.version),
            None,
        )
    elif expected is not None:
        matches = [
            record for record in records
            if _rank_coordinate(record["story_from"]) == expected
        ]
        if len(matches) > 1:
            raise ValueError("property story correction failed: ambiguous_version")
        current_record = matches[0] if matches else None
    else:
        raise ValueError("version_uid, version, or expected_story_from is required")
    if current_record is None:
        raise ValueError("property story correction failed: version_not_found")
    if expected is not None and _rank_coordinate(current_record["story_from"]) != expected:
        raise ValueError("property story correction failed: conflict")
    storage_index = int(current_record["version"])
    current = slot["history"].get(f"v{storage_index}")
    if not current:
        raise ValueError("property story correction failed: version_not_found")
    return storage_index, current, current_record


def _previous_property_story_version(
    history: dict,
    previous: int | None,
    previous_uid: str,
    version: int,
    old_start: int,
    new_start: int,
) -> tuple[list | None, dict | None]:
    """Require an explicitly adjacent interval ending at the old version start."""
    if not previous_uid and previous is None:
        return None, None
    records = project_property_history(history)
    previous_record = None
    if previous_uid:
        previous_record = next(
            (record for record in records if record.get("version_uid") == previous_uid),
            None,
        )
    elif previous is not None:
        if type(previous) is not int or previous < 1:
            raise ValueError("previous_version must be a positive integer")
        previous_record = next(
            (record for record in records if int(record["version"]) == previous),
            None,
        )
    if previous_record is None or int(previous_record["version"]) == version:
        raise ValueError("previous_version must identify an existing version")
    row = history.get(f"v{int(previous_record['version'])}")
    if not row or not row[2] or _rank_coordinate(row[2]) != old_start:
        raise ValueError("previous_version end must match the moved version's old story_from")
    if _rank_coordinate(row[1]) >= new_start:
        raise ValueError("new story_from must be after previous_version start")
    return row, previous_record


def _write_property_story_version(
    tx, slot: dict, version: int, row: list, *, start: int, end: str,
    keep_linked_end: bool = False,
) -> None:
    """Update one version in the caller's transaction and preserve its reveal data."""
    stored_end = normalize_rank(int(end)) if end else ""
    end_reveal = slot["history"].get(f"v{version}_end_reveal", "") if end else ""
    end_reveal_mode = (
        slot["history"].get(f"v{version}_end_reveal_mode", "")
        if end else "open"
    ) or ("explicit_end" if end else "open")
    end_reveal_source_uid = (
        slot["history"].get(f"v{version}_end_reveal_source_uid", "") if end else ""
    )
    explicit_end_reveal = slot["history"].get(
        f"v{version}_explicit_end_reveal", ""
    ) or ""
    explicit_end_rank = slot["history"].get(
        f"v{version}_explicit_end_rank", ""
    ) or ""
    if not end:
        explicit_end_reveal = explicit_end_rank = ""
    elif stored_end != row[2] and end_reveal_mode == "auto_from_successor" and not keep_linked_end:
        end_reveal_mode = "explicit_end"
        end_reveal_source_uid = ""
        explicit_end_reveal = end_reveal
    if end_reveal_mode == "explicit_end":
        explicit_end_reveal = explicit_end_reveal or end_reveal
        explicit_end_rank = stored_end
    tx.run(
        f"MATCH (h:PropHistory {{property_uid: $property_uid}}) "
        f"SET h.v{version} = $arr, h.v{version}_end_reveal = $end_reveal, "
        f"h.v{version}_end_reveal_mode = $end_reveal_mode, "
        f"h.v{version}_end_reveal_source_uid = $end_reveal_source_uid, "
        f"h.v{version}_explicit_end_reveal = $explicit_end_reveal, "
        f"h.v{version}_explicit_end_rank = $explicit_end_rank, "
        "h.updated_at = datetime()",
        property_uid=slot["property_uid"],
        arr=[row[0], normalize_rank(start), stored_end, *row[3:]],
        end_reveal=end_reveal,
        end_reveal_mode=end_reveal_mode,
        end_reveal_source_uid=end_reveal_source_uid,
        explicit_end_reveal=explicit_end_reveal,
        explicit_end_rank=explicit_end_rank,
    )


def _execute_property_set_story(tx, op: PropertyWriteOp, result: WriteResult):
    """Correct an exact property interval inside the caller's transaction.

    Args:
        tx: Open Neo4j transaction that owns the slot changes and world lock.
        op: Scoped selector, replacement story bounds and optional adjacent version.
        result: Receives a skipped or updated outcome and the corresponding change.

    Raises:
        ValueError: The slot or exact version cannot be resolved, the expected
            start is stale, or the requested intervals are invalid.
    """
    stored_world = op.world_id or DEFAULT_WORLD_ID
    lock_world(tx, stored_world)
    resolved = _resolve_direct_property(tx, op)
    if resolved["status"] != "resolved":
        raise ValueError(f"property story correction failed: {resolved['status']}")

    slot = resolved["slot"]
    version, row, current_record = _property_story_version(slot, op)
    start, end = _updated_story_bounds(
        {"sf": _rank_coordinate(row[1]), "su": row[2]}, op.new_story_from, op.story_until,
    )
    old_start, old_end = _rank_coordinate(row[1]), row[2] or ""
    previous = op.previous_version
    previous_row, previous_record = _previous_property_story_version(
        slot["history"], previous, op.previous_version_uid, version, old_start, start,
    )
    ordered = project_property_history(slot.get("history", {}))
    if any(
        record["version_uid"] != current_record["version_uid"]
        and record["story_from"] == start
        for record in ordered
    ):
        raise ValueError("property story correction shares another version's start")
    prior_records = [
        record for record in ordered
        if record.get("version_uid") != current_record.get("version_uid")
        and int(record["story_from"]) < start
    ]
    next_records = [
        record for record in ordered
        if record.get("version_uid") != current_record.get("version_uid")
        and int(record["story_from"]) > start
    ]
    nearest_prior = max(prior_records, key=lambda item: int(item["story_from"]), default=None)
    nearest_next = min(next_records, key=lambda item: int(item["story_from"]), default=None)
    if nearest_prior:
        prior_end = nearest_prior.get("story_until", "")
        if (prior_end == "" or int(prior_end) > start) and (
            previous_record is None
            or nearest_prior["version_uid"] != previous_record["version_uid"]
        ):
            raise ValueError("property story correction overlaps the previous version")
    if nearest_next:
        next_start = int(nearest_next["story_from"])
        if end == "" or int(end) > next_start:
            raise ValueError("property story correction overlaps the next version")
    moved = start != old_start or (int(end) if end else None) != (int(old_end) if old_end else None)
    world_id = local_world_id(op.novel_id, stored_world)
    outcome = {
        "action": "set_story",
        "status": "updated" if moved else "skipped",
        "property_uid": slot["property_uid"],
        "requested_key": op.key,
        "version": version,
        "version_uid": current_record.get("version_uid", ""),
        "story_from": start,
        "story_until": int(end) if end else "",
        "previous_version": (
            int(previous_record["version"]) if previous_record else (previous or 0)
        ),
        "previous_version_uid": (
            previous_record.get("version_uid", "") if previous_record else ""
        ),
        "world_id": world_id,
    }
    result.property_outcomes.append(outcome)
    if not moved:
        return

    _observe_story_bounds(tx, stored_world, start, end)
    _write_property_story_version(
        tx, slot, version, row, start=start, end=end,
        keep_linked_end=bool(nearest_next and end and int(end) == nearest_next["story_from"]),
    )
    if previous_row and previous_record is not None and start != old_start:
        _write_property_story_version(
            tx, slot, int(previous_record["version"]), previous_row,
            start=_rank_coordinate(previous_row[1]), end=str(start), keep_linked_end=True,
        )
    result.changes.append(PropertyStoryChanged(
        timestamp=datetime.datetime.now().isoformat(),
        novel_id=op.novel_id,
        entity_uid=op.entity_uid,
        property_uid=slot["property_uid"],
        canonical_key=slot["canonical_key"],
        requested_key=op.key,
        world_id=world_id,
        version=version,
        version_uid=current_record["version_uid"],
        old_story_from=old_start,
        new_story_from=start,
        old_story_until=old_end,
        new_story_until=normalize_rank(int(end)) if end else "",
        previous_version=(
            int(previous_record["version"]) if previous_record else (previous or 0)
        ),
        previous_version_uid=(
            previous_record.get("version_uid", "") if previous_record else ""
        ),
        previous_old_story_until=previous_row[2] if previous_row else "",
        previous_new_story_until=normalize_rank(start) if previous_row else "",
    ))


def _execute_property_set_reveal(tx, op: PropertyWriteOp, result: WriteResult):
    """Move one version's narrative reveal without changing UID, rank, or value.

    Args:
        tx: Open Neo4j transaction containing the property history.
        op: ``PropertyWriteOp`` identifying the stable property slot and story rank,
            with ``reveal_at`` set to the replacement chapter timestamp.
        result: Mutable ``WriteResult`` receiving a reveal outcome and, on change,
            a ``PropertyRevealChanged`` record.

    Returns:
        ``None``; a missing version records ``version_not_found`` and an unchanged
        reveal records ``skipped`` without creating a change record.

    Example:
        With ``op.reveal_at="ch.12"`` for 林弦's existing ``境界`` version,
        ``_execute_property_set_reveal(tx, op, result)`` stores ``"ch.00012"``;
        the slot UID, story rank, and value remain unchanged."""
    lock_world(tx, op.world_id or DEFAULT_WORLD_ID)
    resolved = _resolve_direct_property(tx, op)
    if resolved["status"] != "resolved":
        result.property_outcomes.append({
            "action": "set_reveal",
            "status": resolved["status"],
            "property_uid": op.property_uid,
            "requested_key": op.key,
            "candidates": resolved.get("candidates", []),
            "world_id": local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
        })
        return
    slot = resolved["slot"]
    property_uid = slot["property_uid"]
    current_record = _select_property_history_record(slot, op)
    if current_record is None:
        result.property_outcomes.append({
            "action": "set_reveal", "status": "version_not_found",
            "property_uid": property_uid, "requested_key": op.key,
            "version_uid": op.version_uid,
            "world_id": local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
        })
        return
    storage_index = int(current_record["version"])
    old_arr = list(slot["history"][f"v{storage_index}"])
    if not old_arr:
        result.property_outcomes.append({
            "action": "set_reveal", "status": "version_not_found",
            "property_uid": property_uid,
            "version_uid": current_record.get("version_uid", ""),
            "requested_key": op.key,
            "world_id": local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
        })
        return
    new_reveal = normalize_chapter(op.reveal_at)
    if old_arr[0] == new_reveal:
        result.property_outcomes.append({
            "action": "set_reveal", "status": "skipped",
            "property_uid": property_uid, "requested_key": op.key,
            "version_uid": current_record.get("version_uid", ""),
            "world_id": local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
        })
        return
    new_arr = [new_reveal, *old_arr[1:]]
    tx.run(
        "MATCH (h:PropHistory {property_uid: $property_uid}) "
        f"SET h.v{storage_index} = $arr, h.updated_at = datetime()",
        property_uid=property_uid,
        arr=new_arr,
    )

    # A predecessor may have received its end chapter automatically from this
    # version's reveal.  A correction must update that derived endpoint too;
    # otherwise an earlier snapshot can resurrect the predecessor with stale
    # provenance even though the successor's reveal moved.
    linked_previous = next(
        (
            record for record in project_property_history(slot["history"])
            if record.get("end_reveal_mode") == "auto_from_successor"
            and record.get("end_reveal_source_uid") == current_record.get("version_uid", "")
        ),
        None,
    )
    old_previous_end_reveal = ""
    if linked_previous is not None:
        old_previous_end_reveal = linked_previous.get("end_revealed_at", "")
        previous_index = int(linked_previous["version"])
        tx.run(
            f"MATCH (h:PropHistory {{property_uid: $property_uid}}) "
            f"SET h.v{previous_index}_end_reveal = $end_reveal, "
            f"h.v{previous_index}_end_reveal_mode = 'auto_from_successor', "
            f"h.v{previous_index}_end_reveal_source_uid = $source_uid, "
            "h.updated_at = datetime()",
            property_uid=property_uid,
            end_reveal=new_reveal,
            source_uid=current_record.get("version_uid", ""),
        )

    result.property_outcomes.append({
        "action": "set_reveal", "status": "updated",
        "property_uid": property_uid, "requested_key": op.key,
        "version_uid": current_record.get("version_uid", ""),
        "linked_previous_version_uid": (
            linked_previous.get("version_uid", "") if linked_previous else ""
        ),
        "world_id": local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
    })
    result.changes.append(PropertyRevealChanged(
        timestamp=datetime.datetime.now().isoformat(),
        novel_id=op.novel_id,
        entity_uid=op.entity_uid,
        property_uid=property_uid,
        canonical_key=slot["canonical_key"],
        requested_key=op.key,
        world_id=local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
        story_from=current_record["story_from"],
        old_reveal_at=old_arr[0],
        new_reveal_at=new_reveal,
        version_uid=current_record.get("version_uid", ""),
        linked_previous_version_uid=(
            linked_previous.get("version_uid", "") if linked_previous else ""
        ),
        old_previous_end_reveal=old_previous_end_reveal,
        new_previous_end_reveal=new_reveal if linked_previous else "",
    ))


def _execute_property_delete(tx, op: PropertyWriteOp, result: WriteResult):
    """Delete one erroneous version while retaining other version identities.

    Args:
        tx: Open Neo4j transaction containing the property history.
        op: ``PropertyWriteOp`` identifying the entity, stable property slot/key,
            world, and story rank of the version to remove.
        result: Mutable ``WriteResult`` receiving the delete outcome and, when a
            version is removed, its ``PropertyDeleted`` change record.

    Returns:
        ``None``; unresolved or missing versions are skipped.

    Example:
        For 林弦's erroneous ``境界`` version at rank ``3000000``,
        ``_execute_property_delete(tx, op, result)`` removes that entry and compacts
        later history while retaining the stable slot UID."""
    lock_world(tx, op.world_id or DEFAULT_WORLD_ID)
    resolved = _resolve_direct_property(tx, op)
    if resolved["status"] != "resolved":
        result.property_outcomes.append({
            "action": "delete_version",
            "status": resolved["status"],
            "property_uid": op.property_uid,
            "requested_key": op.key,
            "candidates": resolved.get("candidates", []),
            "world_id": local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
        })
        return

    slot = resolved["slot"]
    property_uid = slot["property_uid"]
    records = project_property_history(slot.get("history", {}))
    target = _select_property_history_record(slot, op)
    if target is None:
        result.property_outcomes.append({
            "action": "delete_version",
            "status": "version_not_found",
            "property_uid": property_uid,
            "version_uid": op.version_uid,
            "requested_key": op.key,
            "world_id": local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
        })
        return

    target_uid = target.get("version_uid", "")
    target_index = int(target["version"])
    remaining = [
        record for record in records
        if record.get("version_uid") != target_uid
    ]
    predecessor = max(
        (
            record for record in remaining
            if int(record["story_from"]) < int(target["story_from"])
        ),
        key=lambda record: int(record["story_from"]),
        default=None,
    )
    successor = min(
        (
            record for record in remaining
            if int(record["story_from"]) > int(target["story_from"])
        ),
        key=lambda record: int(record["story_from"]),
        default=None,
    )

    # A one-version slot has no surviving property history.  Keep the old
    # metadata semantics for that case; multi-version histories use tombstones
    # below so physical indices are never reused or shifted.
    if not remaining:
        tx.run(
            "MATCH (h:PropHistory {property_uid: $property_uid}) DETACH DELETE h",
            property_uid=property_uid,
        ).consume()
    else:
        tx.run(
            f"MATCH (h:PropHistory {{property_uid: $property_uid}}) "
            f"SET h.v{target_index} = null, h.v{target_index}_uid = null, "
            f"h.v{target_index}_end_reveal = null, "
            f"h.v{target_index}_end_reveal_mode = null, "
            f"h.v{target_index}_end_reveal_source_uid = null, "
            f"h.v{target_index}_explicit_end_reveal = null, "
            f"h.v{target_index}_explicit_end_rank = null, "
            "h.updated_at = datetime()",
            property_uid=property_uid,
        ).consume()

        # If the deleted version was the successor that supplied the
        # predecessor's automatic end, carry that boundary to the next version
        # (or reopen the predecessor when no successor remains).  Explicit end
        # evidence is never overwritten.
        if (
            predecessor
            and predecessor.get("story_until", "")
            and int(predecessor["story_until"]) == int(target["story_from"])
            and predecessor.get("end_reveal_mode") == "auto_from_successor"
            and predecessor.get("end_reveal_source_uid") == target_uid
        ):
            predecessor_index = int(predecessor["version"])
            if successor is not None:
                replacement_end = successor["story_from"]
                replacement_reveal = successor.get("reveal_at", "")
                replacement_mode = "auto_from_successor"
                replacement_source_uid = successor.get("version_uid", "")
            else:
                replacement_end = ""
                replacement_reveal = ""
                replacement_mode = "open"
                replacement_source_uid = ""
            explicit_end = predecessor.get("explicit_end_story_until", "")
            if explicit_end != "" and (
                replacement_end == "" or explicit_end <= replacement_end
            ):
                replacement_end = explicit_end
                replacement_reveal = predecessor["explicit_end_reveal_at"]
                replacement_mode = "explicit_end"
                replacement_source_uid = ""
            predecessor_arr = list(
                slot["history"].get(f"v{predecessor_index}") or ()
            )
            if predecessor_arr:
                predecessor_arr = [
                    predecessor_arr[0], predecessor_arr[1],
                    normalize_rank(int(replacement_end)) if replacement_end != "" else "",
                    predecessor_arr[3],
                    *predecessor_arr[PROP_ARRAY_PREFIX_K:],
                ]
                tx.run(
                    f"MATCH (h:PropHistory {{property_uid: $property_uid}}) "
                    f"SET h.v{predecessor_index} = $arr, "
                    f"h.v{predecessor_index}_end_reveal = $end_reveal, "
                    f"h.v{predecessor_index}_end_reveal_mode = $end_mode, "
                    f"h.v{predecessor_index}_end_reveal_source_uid = $source_uid, "
                    "h.updated_at = datetime()",
                    property_uid=property_uid,
                    arr=predecessor_arr,
                    end_reveal=replacement_reveal,
                    end_mode=replacement_mode,
                    source_uid=replacement_source_uid,
                ).consume()

    result.property_outcomes.append({
        "action": "delete_version",
        "status": "deleted",
        "property_uid": property_uid,
        "version_uid": target_uid,
        "story_from": target["story_from"],
        "world_id": local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
    })

    result.changes.append(PropertyDeleted(
        timestamp=datetime.datetime.now().isoformat(),
        novel_id=op.novel_id,
        entity_uid=op.entity_uid,
        property_uid=property_uid,
        canonical_key=slot["canonical_key"],
        requested_key=op.key,
        world_id=local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
        story_from=target["story_from"],
        version_uid=target_uid,
        story_until=target.get("story_until", ""),
        end_revealed_at=target.get("end_revealed_at", ""),
    ))


def _property_metadata_outcome(op, mutation, action):
    """Build the public outcome mapping for a property metadata mutation.

    Args:
        op: Property operation carrying entity, tenant/world, slot UID, and requested key.
        mutation: Property-manager result with status and optional slot or candidates.
        action: Public label such as ``alias_add``, ``alias_deprecate``, or ``canonical_rename``.

    Returns:
        JSON-compatible mapping with action, status, property UID, requested/canonical keys, candidates, and local world ID.

    Example:
        Adding ``修为`` as an alias for ``境界`` on ``uid-linye-01`` yields an ``alias_add`` outcome with the canonical key and ``W0`` scope.
    """
    return {
        "action": action,
        "status": mutation["status"],
        "property_uid": op.property_uid,
        "requested_key": op.key,
        "canonical_key": (mutation.get("slot") or {}).get("canonical_key", ""),
        "candidates": mutation.get("candidates", []),
        "world_id": local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
    }


def _execute_property_alias_add(tx, op: PropertyWriteOp, result: WriteResult):
    """Add an alias to an existing stable property slot.

    Args:
        tx: Active transaction owning the property metadata update.
        op: ``PropertyWriteOp`` identifying entity, slot UID, alias, and tenant/world scope.
        result: Mutable batch result receiving an outcome and change record on success.

    Returns:
        ``None``; unsuccessful manager statuses are recorded without a change record.

    Example:
        Adding ``修为`` as an alternate name for ``境界`` on ``uid-linye-01`` records ``PropertyAliasAdded`` only when the manager returns ``alias_added``.
    """
    mutation = add_property_alias(
        tx,
        op.entity_uid,
        op.property_uid,
        op.key,
        novel_id=op.novel_id,
        world_id=op.world_id or DEFAULT_WORLD_ID,
    )
    result.property_outcomes.append(_property_metadata_outcome(op, mutation, "alias_add"))
    if mutation["status"] != "alias_added":
        return
    slot = mutation["slot"]
    result.changes.append(PropertyAliasAdded(
        timestamp=datetime.datetime.now().isoformat(),
        novel_id=op.novel_id,
        entity_uid=op.entity_uid,
        property_uid=op.property_uid,
        canonical_key=slot["canonical_key"],
        alias=op.key,
        world_id=local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
    ))


def _execute_property_alias_deprecate(tx, op: PropertyWriteOp, result: WriteResult):
    """Deprecate an alias while retaining its property slot and value history.

    Args:
        tx: Active transaction owning the property metadata update.
        op: ``PropertyWriteOp`` with entity, slot UID, alias key, and tenant/world scope.
        result: Mutable batch result receiving the outcome and successful deprecation record.

    Returns:
        ``None``; only a successful ``alias_deprecated`` result appends ``PropertyAliasDeprecated``.

    Example:
        Deprecating old alias ``修为`` for ``uid-linye-01`` records the metadata change while preserving the canonical ``境界`` slot and its historical values.
    """
    mutation = deprecate_property_alias(
        tx,
        op.entity_uid,
        op.property_uid,
        op.key,
        novel_id=op.novel_id,
        world_id=op.world_id or DEFAULT_WORLD_ID,
    )
    result.property_outcomes.append(
        _property_metadata_outcome(op, mutation, "alias_deprecate")
    )
    if mutation["status"] != "alias_deprecated":
        return
    slot = mutation["slot"]
    result.changes.append(PropertyAliasDeprecated(
        timestamp=datetime.datetime.now().isoformat(),
        novel_id=op.novel_id,
        entity_uid=op.entity_uid,
        property_uid=op.property_uid,
        canonical_key=slot["canonical_key"],
        alias=op.key,
        world_id=local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
    ))


def _execute_property_canonical_rename(tx, op: PropertyWriteOp, result: WriteResult):
    """Rename a property's canonical key and optionally retain the former name as an alias.

    Args:
        tx: Active transaction owning the property metadata mutation.
        op: ``PropertyWriteOp`` with entity, slot UID, new key, tenant/world, and ``keep_old_as_alias`` policy.
        result: Mutable batch result receiving the outcome and successful rename record.

    Returns:
        ``None``; failed resolution is recorded as an outcome without a rename change record.

    Example:
        Renaming canonical property ``境界`` to ``修为`` for ``uid-linye-01`` with ``keep_old_as_alias=True`` records the new key and preserves lookup by the prior name.
    """
    mutation = rename_property_canonical(
        tx,
        op.entity_uid,
        op.property_uid,
        op.key,
        novel_id=op.novel_id,
        world_id=op.world_id or DEFAULT_WORLD_ID,
        keep_old_as_alias=op.keep_old_as_alias,
    )
    result.property_outcomes.append(
        _property_metadata_outcome(op, mutation, "canonical_rename")
    )
    if mutation["status"] != "canonical_renamed":
        return
    result.changes.append(PropertyCanonicalRenamed(
        timestamp=datetime.datetime.now().isoformat(),
        novel_id=op.novel_id,
        entity_uid=op.entity_uid,
        property_uid=op.property_uid,
        old_canonical_key=mutation.get("old_key", ""),
        new_canonical_key=op.key,
        old_name_kept_as_alias=op.keep_old_as_alias,
        world_id=local_world_id(op.novel_id, op.world_id or DEFAULT_WORLD_ID),
    ))
