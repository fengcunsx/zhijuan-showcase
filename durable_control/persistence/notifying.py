"""A control database that announces its commits, and never lies about them.

Every unit-of-work command commits through :meth:`ControlDatabase.transaction`,
so hooking the moment *after* a successful commit covers all eighteen commands
without touching any of them. That is the only thing this module does.

The hard rule is about failure. By the time a listener runs, the commit has
happened: the caller's operation is durable. A listener that raises must
therefore never turn into an exception from the command — a caller that saw one
would reasonably conclude its operation failed and retry an operation that had
in fact succeeded. Listener failures are isolated, recorded, and otherwise
ignored. The one thing a failed notification can cost is latency, and the
Driver's bounded recheck is what caps that cost.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Protocol, runtime_checkable

from control_plane.database import ControlDatabase

_LOGGER = logging.getLogger(__name__)

#: A commit listener. It receives nothing: the committed state is in SQLite, and
#: a listener that wants a version reads it rather than trusting a payload.
CommitListener = Callable[[], None]


@runtime_checkable
class NotificationFailureSink(Protocol):
    """Port that records failures from post-commit listeners.

    The database has already committed before this sink is called. The sink should
    therefore record the listener exception and return normally; if ``record``
    itself raises, that exception propagates after the durable command has committed.

    Example:
        A host's wake listener may fail after a chapter Run claim commits; the sink
        records that failure while the bounded activity-version recheck still lets
        the Driver discover the committed claim."""

    def record(self, listener: CommitListener, error: BaseException) -> None:
        """Record a listener exception that occurred after the database commit.

        Args:
            listener: Zero-argument callback whose notification raised.
            error: Exception raised by that callback.

        Returns:
            ``None``; recording is a side effect of the sink implementation.

        Example:
            When the Driver wake callback raises ``OSError`` after a chapter export
            claim commits, this method receives that callback and exception; the
            Run remains committed; a sink that raises while recording its failure
            causes the transaction context to raise after that commit."""
        ...


class LoggingFailureSink:
    """Default failure sink that logs and continues after a listener raises.

    This implementation provides diagnostics without changing command semantics:
    it logs listener exceptions and returns normally, so they do not propagate back
    across the completed commit.

    Example:
        If a chapter-12 commit listener raises ``RuntimeError``, this sink emits a
        warning containing the listener and error, then allows the command to return."""

    def record(self, listener: CommitListener, error: BaseException) -> None:
        """Record a listener exception that occurred after the database commit.

        Args:
            listener: Zero-argument callback whose notification raised.
            error: Exception raised by that callback.

        Returns:
            ``None``; recording is a side effect of the sink implementation.

        Example:
            When the Driver wake callback raises ``OSError`` after a chapter export
            claim commits, this method receives that callback and exception; the
            Run remains committed; the logging sink returns normally after recording
            it, so the command context also returns normally."""
        _LOGGER.warning(
            "commit listener %r failed after a successful commit: %s", listener, error
        )


class NotifyingDatabase(ControlDatabase):
    """Control database that notifies subscribers after successful commits.

    Each transaction delegates to ``ControlDatabase`` and only announces after it
    exits successfully. Rollbacks do not notify. Listener failures go to the
    configured sink; they are swallowed if it returns normally, while an exception
    from the sink itself propagates after the commit.

    Args:
        path: SQLite control-database file used by the host and its command layer.
        failures: Optional sink for listener exceptions; ``None`` selects the
            logging sink.

    Example:
        The durable host can subscribe its ActivityWakeSource to a
        ``NotifyingDatabase``; committing a chapter Run claim wakes a waiter in this
        process, while another process is covered by bounded rechecks."""

    def __init__(
        self,
        path: str | Path,
        *,
        failures: NotificationFailureSink | None = None,
    ) -> None:
        """Open the control database and prepare commit-listener state.

        Args:
            path: SQLite control-database path shared by durable commands and host.
            failures: Optional sink for callback exceptions; defaults to logging.

        Returns:
            ``None`` after initializing the inherited database and empty listener list.

        Example:
            Host composition opens the same control database path used by worker
            commands and supplies a test failure sink when asserting listener errors."""
        super().__init__(path)
        self._listeners: list[CommitListener] = []
        self._listeners_lock = threading.Lock()
        self._failures = failures or LoggingFailureSink()

    def subscribe(self, listener: CommitListener) -> None:
        """Register a callback to run after each future successful commit.

        Args:
            listener: Zero-argument callback, commonly ``ActivityWakeSource.publish``.

        Returns:
            ``None``; the callback remains registered for this database instance.

        Example:
            The host subscribes ``wake_source.publish`` before serving; a later
            chapter-export claim commit invokes it and wakes the engine's condition."""
        with self._listeners_lock:
            self._listeners.append(listener)

    @contextmanager
    def transaction(self, *, immediate: bool = True) -> Iterator[sqlite3.Connection]:
        """Run the inherited SQLite transaction, then notify listeners after commit.

        Args:
            immediate: Whether SQLite takes its write reservation at BEGIN.

        Yields:
            The connection owned by the active transaction; participants use it for
            all reads and writes that must commit atomically.

        Raises:
            Exception: Propagates a transaction-body exception after the base class
                rolls back. After commit, listener exceptions are passed to the
                configured sink; they are swallowed if it returns normally, while an
                exception from the sink itself propagates after the commit.

        Example:
            ``with database.transaction() as connection`` lets a chapter command
            insert its Run and event; after the block commits, subscribers are called.
            Raising while writing rolls back and sends no notification."""
        with super().transaction(immediate=immediate) as connection:
            yield connection
        self._announce()

    def _announce(self) -> None:
        """Invoke a stable snapshot of subscribers and send callback failures to the sink.

        The listener lock is held only while taking the snapshot, so callbacks can
        subscribe or perform database work without the list lock being held. An
        ordinary callback exception is recorded and dispatch continues if the sink
        returns normally; an exception from the sink escapes and stops this pass.

        Returns:
            ``None`` after every listener has been attempted.

        Example:
            If the first callback fails while the host announces a chapter Run
            commit, the logging sink records it and the second callback still gets
            the wake. A raising custom sink stops the pass after the commit."""
        with self._listeners_lock:
            listeners = tuple(self._listeners)
        for listener in listeners:
            try:
                listener()
            except Exception as error:  # noqa: BLE001 - the commit already happened
                self._failures.record(listener, error)
