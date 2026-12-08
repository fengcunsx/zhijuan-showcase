"""Expose tenant-scoped graph inspection and explicit administration ports.

Diagnostic reads always bind ``novel_id`` to the requested novel, such as
``tcjbf``. Destructive and database-wide operations live on the separate
``MemoryAdmin`` capability and require explicit confirmation for tenant deletion.
"""

from __future__ import annotations

from collections.abc import Mapping

from neo4j import READ_ACCESS


def _require_novel_id(novel_id: str) -> str:
    """Require a nonblank tenant ID and return its whitespace-trimmed value.

    Args:
        novel_id: Novel tenant supplied by a graph-memory caller; e.g. ``novel_id="tcjbf"``.
        ``str``
        ``" tcjbf "`` normalizes to the same scope.

    Returns:
        Normalized tenant ID.

    Raises:
        ValueError: If the identifier is empty or is not a string.

    Example:
        ``novel_id = _require_novel_id(" tcjbf ")``"""

    if not isinstance(novel_id, str) or not novel_id.strip():
        raise ValueError("novel_id must be a non-empty string")
    return novel_id.strip()


class ScopedReadSession:
    """Wrap a Neo4j read session so every query stays within one novel.

    ``run`` requires the Cypher text to reference ``$novel_id`` and injects the
    bound ID into query parameters. A caller may repeat that exact ID in its
    parameters, but cannot override the wrapper's tenant. The raw session is
    closed when the wrapper exits its context manager.

    Args:
        session: Neo4j session opened with ``READ_ACCESS``; the wrapper owns and closes it when its context exits.
        novel_id: Tenant ID applied to each query; e.g. ``novel_id="tcjbf"``.
        ``"tcjbf"`` for the ``tcjbf`` novel graph.

    Example:
        ``with inspector.session("tcjbf") as graph:``
        ``    result = graph.run("MATCH (e:Entity {novel_id: $novel_id}) RETURN count(e) AS count")``"""

    def __init__(self, session, novel_id: str):
        """Bind one read-mode Neo4j session to a normalized novel ID.

        Args:
            session: Raw session opened with ``READ_ACCESS`` for the ``tcjbf`` graph-health inspection; ownership transfers to this wrapper.
            novel_id: Tenant ID inserted into each read query; e.g. ``novel_id="tcjbf"``.

        Returns:
            ``None``. The wrapper stores the session and normalized tenant ID;
            ownership of the raw session transfers to this context wrapper.

        Example:
            ``with ScopedReadSession(driver.session(default_access_mode=READ_ACCESS), "tcjbf") as graph: count = graph.run("MATCH (e:Entity {novel_id: $novel_id}) RETURN count(e) AS count").single()["count"]``"""

        self._session = session
        self.novel_id = _require_novel_id(novel_id)

    def __enter__(self) -> "ScopedReadSession":
        """Return the wrapper for use in a ``with`` statement.

        Returns:
            This same ``ScopedReadSession`` instance, preserving its bound
            ``novel_id``. For example, ``with inspector.session("tcjbf") as
            graph`` binds ``graph`` to the ``tcjbf`` read scope.

        Example:
            ``graph = scoped_read.__enter__()``"""

        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        """Close the wrapped Neo4j session when leaving the context.

        Args:
            exc_type: Exception class from the context body, or ``None``.
            ``RuntimeError`` when a diagnostic Cypher query fails.
            exc: Exception raised by the context body, or ``None``.
            ``BaseException | None``
            for a query attempting to override the tenant.
            traceback: Traceback for ``exc``, or ``None``.
            ``TracebackType | None``
            that query failure.

        Returns:
            ``None``. The original exception, if any, is not suppressed.

        Example:
            A ``with inspector.session("tcjbf")`` block closes its underlying
            Neo4j session whether the count query succeeds or raises."""

        self.close()

    def run(self, query: str, parameters: Mapping | None = None, **kwargs):
        """Run tenant-filtered Cypher with the wrapper's novel ID bound.

        The query must contain ``$novel_id``. Parameters supplied through the
        mapping and keyword arguments are combined; a conflicting
        ``novel_id`` raises before reaching Neo4j. The driver result cursor is
        returned unchanged so callers can consume records or call ``single``.

        Args:
            query: Read Cypher that filters or otherwise scopes data with; e.g. ``query="旧钥匙"``.
            ``$novel_id``.
            ``"MATCH (e:Entity {novel_id: $novel_id}) RETURN count(e) AS count"``.
            parameters: Optional Cypher parameter mapping; e.g. ``parameters={}``.
            ``Mapping[str, Any] | None``
            ``{"label": "Character"}`` for a label filter.
            **kwargs: Additional named Cypher parameters merged with
            ``parameters``.
            example: ``label="Character"``; ``novel_id`` may only equal
            this wrapper's ``"tcjbf"`` scope.

        Returns:
            Neo4j result cursor.
            consuming its single record yields ``{"count": 18}`` for a graph
            with 18 entities in ``tcjbf``.

        Raises:
            ValueError: If the query omits or attempts to override tenant scope.

        Example:
            ``result = graph.run(
            "MATCH (e:Entity {novel_id: $novel_id}) "
            "RETURN count(e) AS count",
            parameters={"novel_id": "tcjbf"},
            )``"""

        if "$novel_id" not in query:
            raise ValueError("scoped read query must reference $novel_id")
        bound = dict(parameters or {})
        bound.update(kwargs)
        requested = bound.get("novel_id", self.novel_id)
        if requested != self.novel_id:
            raise ValueError("scoped read session cannot change novel_id")
        bound["novel_id"] = self.novel_id
        return self._session.run(query, **bound)

    def close(self) -> None:
        """Close the owned raw Neo4j session immediately.

        Returns:
            ``None``. Subsequent use follows the Neo4j driver's closed-session
            behavior.

        Example:
            ``graph.close()`` ends the read scope for ``tcjbf``."""

        self._session.close()


class MemoryInspector:
    """Open read-only graph sessions permanently scoped to a novel.

    This port is intended for inspection and health checks. Its session method
    requests Neo4j ``READ_ACCESS`` and wraps the raw session so each query
    receives the same tenant ID.

    Args:
        driver: Neo4j driver used to open read-only sessions; e.g. ``driver=driver``.
        ``Driver``
        inspect ``tcjbf``.

    Example:
        ``inspector = MemoryInspector(memory_system._driver)``"""

    def __init__(self, driver):
        """Bind the inspector to the configured Neo4j driver.

        Args:
            driver: Driver used only to open read-mode sessions; e.g. ``driver=driver``.
            ``Driver``
            tenant.

        Returns:
            ``None``. The inspector retains the driver for later
            ``READ_ACCESS`` session creation.

        Example:
            ``inspector = MemoryInspector(memory_system._driver)``"""

        self._driver = driver

    def session(self, novel_id: str) -> ScopedReadSession:
        """Open a context-managed read session for exactly one novel.

        Args:
            novel_id: Tenant ID applied to every query; e.g. ``novel_id="tcjbf"``.
            example: ``"tcjbf"`` for a health check of that novel's graph.

        Returns:
            ``ScopedReadSession`` context manager bound to the normalized
            tenant ID; its ``run`` method rejects Cypher without ``$novel_id``.

        Example:
            ``with inspector.session("tcjbf") as graph:``
            ``    count = graph.run("MATCH (n {novel_id: $novel_id}) RETURN count(n) AS count").single()["count"]``"""

        session = self._driver.session(default_access_mode=READ_ACCESS)
        return ScopedReadSession(session, novel_id)


class MemoryAdmin:
    """Explicit capability for destructive or database-wide graph operations.

    Args:
        driver: Neo4j driver used for explicit administration; e.g. ``driver=driver``.
        ``Driver``
        maintenance operation after an isolated ``tcjbf`` cleanup.

    Example:
        ``admin = MemoryAdmin(memory_system._driver)``"""

    def __init__(self, driver):
        """Bind the administration capability to a Neo4j driver.

        Args:
            driver: Driver used for tenant deletion and database-wide counts; e.g. ``driver=driver``.
            driver during an explicit ``tcjbf`` maintenance operation.

        Returns:
            ``None``. The admin port retains the driver; it does not open a
            session until an administrative method is called.

        Example:
            ``admin = MemoryAdmin(memory_system._driver)``"""

        self._driver = driver

    def delete_novel(self, novel_id: str, *, confirm_novel_id: str) -> int:
        """Delete all graph nodes for one novel after exact confirmation.

        This capability is database-wide, but its Cypher targets only the
        normalized ``novel_id``: the method counts, deletes, then verifies that
        no nodes remain for the same tenant. Exact confirmation is checked
        before opening a database session.

        Args:
            novel_id: Tenant scope to remove; e.g. ``novel_id="tcjbf"``.
            ``"tcjbf-test-run"`` for cleanup of an isolated graph-health
            fixture.
            confirm_novel_id: Exact repeat of the normalized scope; e.g. ``confirm_novel_id="林越"``.
            ``str``
            ``novel_id`` exactly before any delete query runs.

        Returns:
            Number of nodes that existed in the tenant before deletion.
            ``int``
            and no tenant nodes remain afterward.

        Raises:
            ValueError: If the confirmation does not exactly match the scope.
            RuntimeError: If nodes remain after the delete operation.

        Example:
            ``deleted = admin.delete_novel(
            "tcjbf-test-run",
            confirm_novel_id="tcjbf-test-run",
            )``"""

        scope = _require_novel_id(novel_id)
        if confirm_novel_id != scope:
            raise ValueError("confirm_novel_id must exactly match novel_id")
        with self._driver.session() as session:
            count = session.run(
                "MATCH (node {novel_id: $novel_id}) RETURN count(node) AS count",
                novel_id=scope,
            ).single()["count"]
            session.run(
                "MATCH (node {novel_id: $novel_id}) DETACH DELETE node",
                novel_id=scope,
            ).consume()
            remaining = session.run(
                "MATCH (node {novel_id: $novel_id}) RETURN count(node) AS count",
                novel_id=scope,
            ).single()["count"]
        if remaining:
            raise RuntimeError(f"tenant cleanup left {remaining} nodes")
        return int(count)

    def database_node_count(self) -> int:
        """Count every node in the connected database for isolation checks.

        Unlike ``ScopedReadSession``, this query deliberately has no tenant
        filter. It is an administrative diagnostic for checking whether a
        scoped fixture cleanup changed the total database population.

        Returns:
            Total node count.
            temporary ``tcjbf-test-run`` fixture is removed while other novel
            graphs remain in the shared database.

        Example:
            ``nodes_after_cleanup = admin.database_node_count()``"""

        with self._driver.session(default_access_mode=READ_ACCESS) as session:
            return int(
                session.run("MATCH (node) RETURN count(node) AS count").single()[
                    "count"
                ]
            )
