"""SQLite connection and transaction policy shared by control-plane domains."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Protocol


class TransactionParticipant(Protocol):
    """Join a caller-owned transaction before commit; never commit or open one."""

    def before_commit(self, connection: sqlite3.Connection) -> None:
        """Apply dependent writes on this connection; errors roll back the unit."""
        ...


class ControlDatabase:
    """Own the SQLite file path and connection policy for control-plane records.

    Each new connection uses autocommit mode, foreign keys, a 30-second lock wait,
    and ``sqlite3.Row`` access. ``transaction`` is the explicit unit-of-work
    boundary: it owns its connection and commits or rolls back before closing.

    Args:
        path: Database file path as a string or ``Path``; a test can pass
            ``Path(tmp_path) / "control.sqlite3"``.

    Example:
        ``database = ControlDatabase(Path(tmp_path) / "control.sqlite3")`` creates
        the parent directory before schema initialization.
    """

    def __init__(self, path: str | Path) -> None:
        """Resolve the database path and ensure its parent directory exists.

        Args:
            path: Database filename as ``str`` or ``Path``; for an isolated store use
                ``Path(tmp_path) / "control.sqlite3"``.

        Returns:
            ``None``; ``self.path`` is the resolved absolute path and its parent has
            been created.

        Raises:
            OSError: The parent directory cannot be created.

        Example:
            ``database = ControlDatabase(Path(tmp_path) / "state" / "control.sqlite3")``
        """
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._participants: list[TransactionParticipant] = []

    def add_transaction_participant(self, participant: TransactionParticipant) -> None:
        """Install an application participant during assembly, before concurrent use.

        Equal participants are installed once. Participants run in registration
        order inside every transaction; any failure rolls back all its writes.

        Args:
            participant: Trusted observer; installation itself performs no SQL.

        Returns:
            None. Registration has no transaction and raises no domain errors.
        """
        if participant not in self._participants:
            self._participants.append(participant)

    def connect(self) -> sqlite3.Connection:
        """Open a new autocommit SQLite connection with control-plane defaults.

        The connection has row-name access, foreign-key enforcement, a 30-second
        SQLite timeout, and an explicit 30,000 millisecond busy timeout. The caller
        owns and must close the returned connection; use ``transaction`` when multiple
        statements need a shared commit/rollback boundary.

        Returns:
            An open ``sqlite3.Connection``. ``row_factory`` is ``sqlite3.Row`` and
            ``PRAGMA foreign_keys`` reports ``1``.

        Raises:
            sqlite3.Error: SQLite cannot open or configure the database.

        Example:
            ``connection = database.connect()`` for a read query, followed by
            ``connection.close()`` when finished.
        """
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def initialize(self, schema: str, *, write_ahead_log: bool = False) -> None:
        """Execute schema SQL on a temporary configured connection.

        If requested, WAL mode is enabled before the DDL. The context closes the
        connection afterward; schema execution uses autocommit connection settings and
        is not wrapped in ``transaction``.

        Args:
            schema: SQL DDL/script for this database, such as
                ``"CREATE TABLE run (run_id TEXT PRIMARY KEY);"``.
            write_ahead_log: When true, execute ``PRAGMA journal_mode = WAL`` before
                the schema; primarily useful for a file-backed database.

        Returns:
            ``None``. After the schema creates ``run``, later connections can query
            ``run.run_id``.

        Raises:
            sqlite3.Error: The WAL pragma or schema script fails; earlier autocommit
                schema statements may already have taken effect.

        Example:
            ``database.initialize("CREATE TABLE run (run_id TEXT PRIMARY KEY);", write_ahead_log=True)``
        """
        with self.connect() as connection:
            if write_ahead_log:
                connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(schema)

    @contextmanager
    def transaction(self, *, immediate: bool = True) -> Iterator[sqlite3.Connection]:
        """Own one connection and commit or roll back a group of SQL statements.

        The manager begins with ``BEGIN IMMEDIATE`` by default, acquiring the write
        reservation before yielding. With ``immediate=False`` it begins a deferred
        transaction. It commits on normal exit, rolls back and re-raises on an
        exception, and always closes the connection.

        Args:
            immediate: Begin with ``BEGIN IMMEDIATE`` when true, or deferred ``BEGIN``
                when false for a read-first transaction.

        Yields:
            The active ``sqlite3.Connection``. Successful exit commits; an exception
            from the body rolls back and propagates.

        Raises:
            sqlite3.Error: Beginning, committing, or rolling back the transaction
                fails; body exceptions are also re-raised after rollback.

        Example:
            ``with database.transaction() as connection: connection.execute("INSERT INTO run VALUES (?)", ("run-qin-001",))`` commits the run row when the block exits normally.
        """
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            yield connection
            for participant in self._participants:
                participant.before_commit(connection)
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
