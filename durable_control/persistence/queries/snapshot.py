"""One database instant for a projection made of several reads.

Control connections are opened in autocommit mode, so every ``SELECT`` on its
own takes a fresh snapshot. A projection that reads a version, eight counters
and three blocker lists that way describes up to a dozen different instants, and
a commit landing between two of them yields a report no database state ever
matched. :func:`consistent_read` puts all of them in one read transaction.

Under WAL a deferred ``BEGIN`` fixes the snapshot at the first read and blocks
no writer. The transaction always ends with ``ROLLBACK``: it wrote nothing, and
ending it through :meth:`ControlDatabase.transaction` would announce a "commit"
to every waiter on a :class:`NotifyingDatabase` for no reason.

Nothing in this module writes.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def consistent_read(connection: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Run every read in the block against one database snapshot.

        Nesting is allowed: inside an already open transaction the caller's
        snapshot is the one that applies, and this neither begins nor ends anything.

    Args:
        connection: SQLite connection used by the projection. If it is in
            autocommit mode, this context opens a deferred read transaction; if
            the caller already owns a transaction, its snapshot is reused.

    Yields:
        The same connection.

    Example:
        ``read_progress`` reads the activity version and all obligation counters
        inside this context; if another connection commits between those SELECTs,
        the projection still describes the snapshot fixed by its first read.
    """
    if connection.in_transaction:
        yield connection
        return
    connection.execute("BEGIN")
    try:
        yield connection
    finally:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
