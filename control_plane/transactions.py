"""Typed participants in a caller-owned control-plane transaction."""

from __future__ import annotations

import sqlite3
from typing import Protocol


class TransactionParticipant(Protocol):
    """Describe a write operation enlisted in a caller-owned SQLite transaction.

    Implementations apply prepared writes through the supplied connection; they do
    not open connections, commit, or roll back. The durable suspension publication
    path implements this protocol so a checkpoint/suspension can commit atomically
    with the host session's other writes.

    Example:
        The run coordinator's caller supplies its ``ControlDatabase``,
        ``AgentContinuationStore``, and versioned ``RunCheckpoint`` record. It creates
        ``publication = continuations.suspension_publication(checkpoint)`` and applies
        it inside ``database.transaction()``; normal exit commits the checkpoint and
        open suspension with the caller's other writes, while rollback publishes none.
    """

    def apply(self, connection: sqlite3.Connection) -> None:
        """Apply this participant's prepared write on the caller's transaction connection.

        Implementations must not commit, roll back, or replace the supplied connection.
        Any exception propagates to the transaction owner, which decides whether to
        roll back the wider command.

        Args:
            connection: Existing ``sqlite3.Connection`` yielded by the caller's active
                control-plane transaction; for example, the run coordinator's
                connection that will also persist the chapter-12 host projection.

        Returns:
            ``None``. Writes remain pending on this connection and become durable only
            if the outer transaction exits successfully.

        Raises:
            Exception: The participant's persistence operation can raise; the outer
                transaction owner must handle rollback.

        Example:
            Given the caller-bound ``continuations`` store and RunCoordinator-produced
            ``checkpoint`` record, ``publication = continuations.suspension_publication(checkpoint)``
            prepares the participant. The caller's ``database.transaction()`` then
            supplies ``connection`` to ``publication.apply(connection)``; successful
            outer commit makes the checkpoint/suspension rows visible together.
        """

        ...


__all__ = ["TransactionParticipant"]
