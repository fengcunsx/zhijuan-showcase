"""P6: one consistent read-only projection of what the system currently owes.

Every projection is stamped with the activity version it was taken at and with
whether it can be trusted. A read that fails reports ``trusted=False``; it never
reports IDLE, because "I could not look" and "there is nothing to do" must not be
the same answer.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from durable_control.errors import DurableControlError
from durable_control.model.enums import (
    AttemptStage,
    CancellationState,
    GroupStage,
    NotificationState,
    ReconciliationState,
    RunStage,
    WaitState,
)
from durable_control.persistence import internals
from durable_control.persistence.queries.snapshot import consistent_read


@dataclass(frozen=True, slots=True)
class ProgressSnapshot:
    """What the control plane owes, as of one activity version.

    Attributes:
        activity_version: Committed activity version read with the counters; for
            example, ``120`` after a Wait settlement commits version 120.
        trusted: True only when every SELECT succeeded. On a read failure this is
            false and ``failure`` contains the diagnostic.
        claimable_runs: READY Runs visible before the claim transaction rechecks
            policy; one READY chapter Run contributes ``1``.
        running_attempts: CLAIMED or RUNNING Attempts holding slots; one active
            extraction Worker contributes ``1``.
        unreaped_groups: Groups whose containment is not proven REAPED; one live
            chapter Worker contributes ``1``.
        open_waits: OPEN Wait members awaiting an answer or deadline; an author
            approval Wait contributes ``1`` until settlement.
        pending_notifications: Undelivered background completions; one completed
            extraction awaiting its parent contributes ``1``.
        active_cancellations: Cancellation operations still draining; one active
            cancellation tree contributes ``1``.
        open_reconciliations: OPEN uncertain effects without a waiver; one
            unresolved extraction write contributes ``1`` and remains owed.
        waived_unknown_effects: OPEN effects with a persisted human waiver; one
            waived but unresolved write contributes ``1`` for reporting.
        runs_owing_terminal: FINALIZING or CANCELLING Runs not yet terminal; one
            chapter Run awaiting final publication contributes ``1``.
        next_wakeup_at_us: Earliest persisted deadline, or None if no tracked
            work is time-bound; a Wait deadline is an exact Unix-microsecond
            instant such as ``1_800_000_000_000_000``.
        failure: Diagnostic from an untrusted projection; None when trusted.

    Example:
        A host reading parallel chapter work can see ``claimable_runs=1`` for a
        READY Run and ``running_attempts=1`` for an extraction Worker. An open
        author Wait adds ``open_waits=1``; the counters let the Driver distinguish
        owed work from an idle system.
    """

    activity_version: int
    trusted: bool
    claimable_runs: int = 0
    running_attempts: int = 0
    unreaped_groups: int = 0
    open_waits: int = 0
    pending_notifications: int = 0
    active_cancellations: int = 0
    open_reconciliations: int = 0
    waived_unknown_effects: int = 0
    runs_owing_terminal: int = 0
    next_wakeup_at_us: int | None = None
    failure: str | None = None

    @property
    def has_obligations(self) -> bool:
        """Report whether anything is still owed.

        Every counter participates, including ``open_reconciliations``. An
        external reconciliation is BLOCKED work that requires outside input,
        not an idle system. Check ``trusted`` before interpreting zero counts.

        Returns:
            True when any owed-work counter is non-zero. An untrusted snapshot
            must not be read as "no obligations".

        Example:
            If a chapter Run has one open human alias-review Wait,
            ``open_waits=1`` makes this property true; the report classifies the
            Run as BLOCKED until the author answers.
        """
        return bool(
            self.claimable_runs
            or self.running_attempts
            or self.unreaped_groups
            or self.open_waits
            or self.pending_notifications
            or self.active_cancellations
            or self.open_reconciliations
            or self.runs_owing_terminal
        )


def read_progress(connection: sqlite3.Connection) -> ProgressSnapshot:
    """Take one consistent progress projection.

    Every counter, the version and the earliest deadline are read inside one
    :func:`consistent_read`, so they describe a single database instant. A
    caller that adds reads to the same projection opens the read transaction
    around both; this function joins it.

    Args:
        connection: Open SQLite connection to the durable-control database. If
            the caller already opened a read transaction, this query joins it so
            the returned version and counters share that snapshot.

    Returns:
        Snapshot with the version, work counters and earliest due instant. If a
        SQLite or durable-control read fails, returns ``trusted=False`` with the
        error text in ``failure`` instead of raising, so callers can report
        DEGRADED rather than infer IDLE.

    Example:
        If a chapter Run is READY and no other work is owed, a successful read
        returns ``trusted=True``, ``claimable_runs=1`` and zero for the other
        counters; a SQLite read failure instead returns ``trusted=False`` and
        the error text in ``failure``.
    """
    try:
        with consistent_read(connection):
            return _collect(connection)
    except (sqlite3.Error, DurableControlError) as error:
        return ProgressSnapshot(activity_version=-1, trusted=False, failure=str(error))


def _collect(connection: sqlite3.Connection) -> ProgressSnapshot:
    """Read every counter and the earliest persisted deadline.

    Args:
        connection: Connection inside the consistent read transaction opened by
            :func:`read_progress` or joined by its caller.

    Returns:
        Trusted snapshot whose activity version and counters share that read
        snapshot. Query errors are caught and projected by :func:`read_progress`.

    Example:
        With one READY chapter Run and no other obligations, the snapshot records
        ``claimable_runs=1`` and ``trusted=True``; an open author Wait contributes
        to ``open_waits`` instead of being mistaken for idle.
    """
    return ProgressSnapshot(
        activity_version=internals.read_activity_version(connection),
        trusted=True,
        claimable_runs=_count(
            connection, "durable_runs", "stage = ?", (str(RunStage.READY),)
        ),
        running_attempts=_count(
            connection,
            "durable_attempts",
            "stage IN (?, ?)",
            (str(AttemptStage.CLAIMED), str(AttemptStage.RUNNING)),
        ),
        unreaped_groups=_count(
            connection, "durable_execution_groups", "stage <> ?", (str(GroupStage.REAPED),)
        ),
        open_waits=_count(connection, "durable_waits", "state = ?", (str(WaitState.OPEN),)),
        pending_notifications=_count(
            connection,
            "durable_notifications",
            "state = ?",
            (str(NotificationState.PENDING),),
        ),
        active_cancellations=_count(
            connection,
            "durable_cancellations",
            "state = ?",
            (str(CancellationState.ACTIVE),),
        ),
        open_reconciliations=_count(
            connection,
            "durable_reconciliations",
            "state = ? AND reconciliation_id NOT IN "
            "(SELECT reconciliation_id FROM durable_reconciliation_waivers)",
            (str(ReconciliationState.OPEN),),
        ),
        waived_unknown_effects=_count(
            connection,
            "durable_reconciliations",
            "state = ? AND reconciliation_id IN "
            "(SELECT reconciliation_id FROM durable_reconciliation_waivers)",
            (str(ReconciliationState.OPEN),),
        ),
        runs_owing_terminal=_count(
            connection,
            "durable_runs",
            "stage IN (?, ?)",
            (str(RunStage.FINALIZING), str(RunStage.CANCELLING)),
        ),
        next_wakeup_at_us=_next_wakeup(connection),
    )


def _count(
    connection: sqlite3.Connection, table: str, predicate: str, params: tuple[object, ...]
) -> int:
    """Count rows of one authoritative table matching a predicate.

    Args:
        connection: Open connection participating in the projection read.
        table: Internal table identifier selected by this module, never request
            text; interpolated as SQL because SQLite does not bind identifiers.
        predicate: Internal WHERE fragment containing only ``?`` value slots.
        params: Bound values in predicate order, such as ``(str(RunStage.READY),)``.

    Returns:
        Number of rows satisfying the internal predicate.

    Example:
        The READY Run count is obtained with table ``durable_runs``, predicate
        ``stage = ?`` and ``(str(RunStage.READY),)``; if two chapter Runs are
        READY the result is ``2``.
    """
    row = connection.execute(
        f"SELECT COUNT(*) FROM {table} WHERE {predicate}", params
    ).fetchone()
    return int(row[0])


def _next_wakeup(connection: sqlite3.Connection) -> int | None:
    """Return the earliest persisted instant at which something becomes due.

    Args:
        connection: Open connection used for the projection's deadline queries.

    Returns:
        Minimum persisted due instant in Unix microseconds, or None when there
        are no tracked due times. The minimum includes startup deadlines, lease expiries, Wait deadlines,
        pending retry instants, recovery deadlines of Runs holding an
        arrangement, Group grace deadlines, Group retry instants and member retry
        instants, or ``None`` when nothing is time-bound.

    Example:
        If an open human Wait times out at ``1_800_000_000_000_000`` and all
        other deadlines are later, that instant is returned so the Driver wakes
        to cancel/settle the chapter's Wait.
    """
    candidates = [
        connection.execute(
            "SELECT MIN(startup_deadline_at_us) FROM durable_attempts WHERE stage = ?",
            (str(AttemptStage.CLAIMED),),
        ).fetchone()[0],
        connection.execute(
            "SELECT MIN(lease_expires_at_us) FROM durable_attempts WHERE stage IN (?, ?)",
            (str(AttemptStage.CLAIMED), str(AttemptStage.RUNNING)),
        ).fetchone()[0],
        connection.execute(
            """
            SELECT MIN(deadline_at_us) FROM durable_waits
             WHERE state = ? AND deadline_at_us IS NOT NULL
            """,
            (str(WaitState.OPEN),),
        ).fetchone()[0],
        connection.execute(
            """
            SELECT MIN(retry_not_before_at_us) FROM durable_runs
             WHERE retry_source_attempt_id IS NOT NULL
            """
        ).fetchone()[0],
        # The predicate is deliberately identical to ``expiring_retry_arrangements``.
        # A Run without an arrangement has nothing due at its recovery deadline, so
        # counting its deadline here would invent a wakeup with no obligation behind
        # it; omitting the deadline of a Run that *does* hold one leaves the
        # arrangement dangling past the point where it can still be claimed.
        connection.execute(
            """
            SELECT MIN(recovery_deadline_at_us) FROM durable_runs
             WHERE retry_source_attempt_id IS NOT NULL
               AND recovery_deadline_at_us IS NOT NULL
            """
        ).fetchone()[0],
        connection.execute(
            """
            SELECT MIN(grace_deadline_at_us) FROM durable_execution_groups
             WHERE stage <> ? AND grace_deadline_at_us IS NOT NULL
            """,
            (str(GroupStage.REAPED),),
        ).fetchone()[0],
        # A Group that could not be stopped or observed carries the instant at
        # which it may be tried again. Without it a backend failure has no wakeup
        # point of its own, and the retry happens only when something unrelated
        # wakes the Driver — which is the same defect as a dangling arrangement,
        # one table over.
        connection.execute(
            """
            SELECT MIN(retry_at_us) FROM durable_execution_groups
             WHERE stage <> ? AND retry_at_us IS NOT NULL
            """,
            (str(GroupStage.REAPED),),
        ).fetchone()[0],
        connection.execute(
            """
            SELECT MIN(retry_at_us) FROM durable_cancellation_members
             WHERE state = ? AND retry_at_us IS NOT NULL
            """,
            (str(CancellationState.ACTIVE),),
        ).fetchone()[0],
    ]
    instants = [int(value) for value in candidates if value is not None]
    return min(instants) if instants else None
