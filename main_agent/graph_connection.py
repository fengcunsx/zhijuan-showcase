"""Local Neo4j assembly from graphMemory's single configuration source."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, TYPE_CHECKING
from urllib.parse import urlparse

from neo4j import GraphDatabase, Query, READ_ACCESS
from graphMemory.embedding.embedder import Embedder
from graphMemory.embedding.service_client import ServiceEmbedder

if TYPE_CHECKING:
    from graphMemory.memory_system import MemorySystem
    from graphMemory.tools.memory_reader import MemoryReader


def _open_memory(*, driver, embedder: Embedder):
    # Schema, maintenance and embedding imports belong to a graph operation,
    # never to the bounded Worker manifest-reconstruction/READY handshake.
    from graphMemory.memory_system import MemorySystem
    return MemorySystem(driver=driver, embedder=embedder)


@dataclass(frozen=True)
class _DatabaseDriver:
    """Bind all GraphMemory sessions to the configured database, not the home DB."""

    driver: Any = field(repr=False)
    database: str

    def session(self, **settings):
        return self.driver.session(**{**settings, "database": self.database})


@dataclass(frozen=True)
class GraphConnection:
    """Snapshot local connection settings without exposing auth through repr."""

    uri: str
    user: str = field(repr=False)
    password: str = field(repr=False)
    database: str = "neo4j"
    embedding_url: str | None = None

    @classmethod
    def from_config(cls, *, embedding_url: str | None = None) -> "GraphConnection":
        """Snapshot graph and embedding settings and validate local Neo4j scope.

        Args:
            embedding_url: Nonsecret service URL reconstructed from the provider
                manifest; absent means use graphMemory's dedicated setting.

        Returns:
            Connection factory for the configured local database. No connection opens.

        Raises:
            ValueError: Endpoint is not local or settings are empty.
                Errors never interpolate credentials or the supplied URL.
        """
        from graphMemory import config

        result = cls(config.NEO4J_URI, config.NEO4J_USER, config.NEO4J_PASSWORD, config.NEO4J_DATABASE,
                     embedding_url or config.EMBEDDING_SERVICE_URL)
        result._validate()
        return result

    def _validate(self) -> None:
        try:
            parsed = urlparse(self.uri)
            valid = (parsed.scheme in {"bolt", "neo4j"} and parsed.hostname in {"127.0.0.1", "localhost"}
                     and (parsed.port is None or 1 <= parsed.port <= 65535)
                     and not parsed.username and not parsed.password and not parsed.query and not parsed.fragment)
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("graph endpoint must be local Neo4j without URL credentials")
        if not self.user or not self.password or not self.database:
            raise ValueError("graphMemory connection settings must be nonempty")

    def check_readonly(self) -> None:
        """Probe connectivity with RETURN 1, without constructing graph storage.

        Args:
            None; uses this immutable local connection configuration.

        Returns:
            None after a successful read-only query.

        Raises:
            Exception: Authentication, connection, acquisition or query fails.
                The admission probe normalizes this without exposing its text.

        Transactions:
            Owns a driver/session and one read query, with one-second connection,
            acquisition and query limits and no transaction retries. No schema,
            MemorySystem or application write transaction is opened.
        """
        with GraphDatabase.driver(self.uri, auth=(self.user, self.password), connection_timeout=1.0,
                connection_acquisition_timeout=1.0, max_transaction_retry_time=0.0) as driver:
            with driver.session(database=self.database, default_access_mode=READ_ACCESS) as session:
                session.run(Query("RETURN 1", timeout=1.0)).consume()

    @contextmanager
    def reader(self) -> Iterator["MemoryReader"]:
        """Yield the query facade for a bounded read without initializing schema.

        The caller uses novel/world-scoped reader methods while this context
        owns and closes both the session and its driver.
        """
        from graphMemory import config
        from graphMemory.tools.memory_reader import MemoryReader

        with GraphDatabase.driver(self.uri, auth=(self.user, self.password),
                                  connection_timeout=3.0, connection_acquisition_timeout=3.0,
                                  max_transaction_retry_time=0.0) as driver:
            with driver.session(database=self.database, default_access_mode=READ_ACCESS) as session:
                yield MemoryReader(session, ServiceEmbedder(self.embedding_url or config.EMBEDDING_SERVICE_URL))

    @contextmanager
    def memory(self) -> Iterator["MemorySystem"]:
        """Own the driver for one bounded graph operation, including failed opens.

        Yields:
            MemorySystem with an explicitly injected service client and graph schema.
            Graph mutations still belong to its scoped writer/orchestrator.

        Raises:
            Exception: Existing connection/schema/embedder failures propagate to the
                caller's redacted diagnostic boundary. The driver always closes.
        """
        driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password),
                                      connection_timeout=15)
        try:
            from graphMemory import config
            memory = _open_memory(driver=_DatabaseDriver(driver, self.database),
                                  embedder=ServiceEmbedder(self.embedding_url or config.EMBEDDING_SERVICE_URL))
            yield memory
        finally:
            driver.close()
