import graphMemory.config as config
from neo4j import GraphDatabase


def create_driver():
    """Create an independently owned Neo4j driver from repository settings.

    Returns:

        A new Neo4j driver configured for the GraphMemory database.

    Example:
        ``result = create_driver()``"""

    return GraphDatabase.driver(
        config.NEO4J_URI,
        auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
    )


class Neo4jConnection:
    """Lazily owned singleton wrapper for a Neo4j driver and sessions.

    The wrapper retains one driver for the process and creates caller-owned
    sessions from it; ``close`` closes and clears only the driver.

    Example:
        ``session = Neo4jConnection.get_instance().get_session()``"""
    _instance = None

    def __init__(self):
        """Initialize the wrapper without opening a driver connection.

        Returns:

            ``None``. Driver creation remains lazy until ``get_driver``.

        Example:
            ``connection = Neo4jConnection()``"""
        self._driver = None

    @classmethod
    def get_instance(cls):
        """Return or create the process-wide wrapper singleton.

        Args:
            cls: Connection wrapper class.

        Returns:

            Shared ``Neo4jConnection`` instance.

        Example:
            ``connection = Neo4jConnection.get_instance()``"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def get_driver(self):
        """Return the cached driver, creating it on first access.

        Returns:

            Neo4j driver configured from GraphMemory settings.

        Example:
            ``driver = connection.get_driver()``"""
        if self._driver is None:
            self._driver = create_driver()
        return self._driver

    def get_session(self):
        """Open a new session against the configured Neo4j database.

        Returns:

            New caller-owned Neo4j session.

        Example:
            ``session = connection.get_session()``"""
        return self.get_driver().session(database=config.NEO4J_DATABASE)

    def close(self):
        """Close the cached driver and clear it so it may be recreated.

        Returns:

            ``None``. The call is a no-op when the driver was never created.

        Example:
            ``connection.close()``"""
        if self._driver is not None:
            self._driver.close()
            self._driver = None


_connection: Neo4jConnection = None


def get_connection() -> Neo4jConnection:
    """Return the module-level connection wrapper singleton.

    Returns:

        Shared ``Neo4jConnection`` instance.

    Example:
        ``connection = get_connection()``"""
    global _connection
    if _connection is None:
        _connection = Neo4jConnection.get_instance()
    return _connection


def get_session():
    """Open a new Neo4j session through the module-level connection singleton.

    Returns:

        New caller-owned Neo4j session.

    Example:
        ``session = get_session()``"""
    return get_connection().get_session()
