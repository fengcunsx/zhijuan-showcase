"""``heartbeat_attempt``: renew a live execution's lease. Monotonic, not a submission.

Write set: the Attempt's ``heartbeat_at_us`` and ``lease_expires_at_us``, and the
activity version *only* when something actually moved. No event is ever appended,
so a healthy Worker cannot grow the audit log without bound.

This command is a monotonic refresh, not an idempotent submission: there is no
receipt and no content conflict. Its partial order is narrow and stated here so
nobody has to infer it:

* ``lease_expires_at_us`` takes the later of stored and requested;
* ``heartbeat_at_us`` takes the later of stored and ``now_us``, so a late
  heartbeat cannot drag the sample instant backwards;
* either moving forward is ``APPLIED``; neither moving is ``NO_CHANGE``.

**A lapsed lease is never renewed.** Once ``now >= lease_expires_at_us`` the
execution has lost its authorisation and the expiry scan may already have
classified it; letting the old Worker post a larger expiry would resurrect it.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from control_plane.database import ControlDatabase
from durable_control.errors import FenceRejected
from durable_control.model.enums import AttemptStage
from durable_control.persistence import internals
from durable_control.persistence.commands.base import CommandOutcome
from durable_control.persistence.internals import WorkerFence
from durable_control.ports import FaultPoints

COMMAND = "heartbeat_attempt"

_HEARTBEAT_STAGES = frozenset({AttemptStage.CLAIMED, AttemptStage.RUNNING})


@dataclass(frozen=True, slots=True)
class HeartbeatResult:
    """Result of the Worker heartbeat and lease renewal.

    Attributes:
        attempt_id: Attempt identified by the Worker fence.
        lease_expires_at_us: Persisted lease expiry after taking the later of old and requested values.
        heartbeat_at_us: Persisted heartbeat sample instant after taking its monotonic maximum.
        lease_extended: Whether this call actually moved the lease expiry later.
        outcome: APPLIED/NO_CHANGE command envelope and current activity version.

    Example:
        The chapter export Worker's first heartbeat records its first-heartbeat instant
        even if expiry stays unchanged; a later heartbeat extending the lease returns
        ``lease_extended=True`` and an APPLIED outcome."""

    attempt_id: str
    lease_expires_at_us: int
    heartbeat_at_us: int
    lease_extended: bool
    outcome: CommandOutcome


def open_heartbeat_attempt(
    database: ControlDatabase,
    fence: WorkerFence,
    *,
    now_us: int,
    lease_expires_at_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> HeartbeatResult:
    """Run the fenced heartbeat participant in its own short transaction.

    Args:
        database: Control database whose connection policy owns the heartbeat transaction.
        fence: Current Run/Attempt/Worker/lease identity presented by the Worker.
        now_us: Worker response instant from the caller's injected clock.
        lease_expires_at_us: Requested absolute expiry; the persisted value never moves earlier.
        faults: Fault injector for heartbeat and activity-version writes.

    Returns:
        ``HeartbeatResult`` with final heartbeat/lease values and APPLIED or NO_CHANGE outcome.

    Raises:
        FenceRejected: If the fence is stale, the Attempt is outside CLAIMED/RUNNING,
            or the lease has reached its expiry at ``now_us``.

    Example:
        A chapter export Worker calls this with its current fence and a lease expiry
        10 seconds after the cycle instant; the transaction commits the first heartbeat
        before P5 is allowed to commit T2."""
    return internals.commit(
        database,
        lambda connection: heartbeat_attempt_participant(
            connection,
            fence,
            now_us=now_us,
            lease_expires_at_us=lease_expires_at_us,
            faults=faults,
        ),
    )


def heartbeat_attempt_participant(
    connection: sqlite3.Connection,
    fence: WorkerFence,
    *,
    now_us: int,
    lease_expires_at_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> HeartbeatResult:
    """Renew a current execution's lease without creating an audit event or receipt.

    The caller owns the transaction. Heartbeat and expiry values only move forward;
    the first heartbeat marker is persisted even at the same instant as the claim.
    A lapsed lease is never revived. Activity version changes only for first
    heartbeat or actual lease extension, not for a heartbeat-only timestamp advance.

    Args:
        connection: Caller-owned worker command transaction.
        fence: Exact current Worker execution fence.
        now_us: Supplied Worker response/sample instant.
        lease_expires_at_us: Requested absolute expiry, applied as a maximum with stored expiry.
        faults: Fault injector for the conditional write and optional version bump.

    Returns:
        ``HeartbeatResult``; repeated unchanged heartbeats return NO_CHANGE, while
        first-heartbeat/expiry movement returns APPLIED.

    Raises:
        FenceRejected: If the fence/stage is stale or ``now_us`` is at/after the stored expiry.

    Example:
        A Worker with a 10-second lease responding before expiry can extend it to
        20 seconds; if it reports at the old expiry boundary, the participant rejects
        it even when the requested new expiry is later."""
    _, attempt_row = internals.require_worker_fence(
        connection, fence, allowed_stages=_HEARTBEAT_STAGES
    )
    stored_expiry = int(attempt_row["lease_expires_at_us"])
    stored_heartbeat = int(attempt_row["heartbeat_at_us"])
    first_heartbeat = attempt_row["first_heartbeat_at_us"] is None
    _refuse_expired_lease(fence, stored_expiry=stored_expiry, now_us=now_us)

    expiry = max(stored_expiry, lease_expires_at_us)
    heartbeat = max(stored_heartbeat, now_us)
    extended = expiry > stored_expiry
    moved = first_heartbeat or extended or heartbeat > stored_heartbeat
    if not moved:
        return HeartbeatResult(
            attempt_id=fence.attempt_id,
            lease_expires_at_us=stored_expiry,
            heartbeat_at_us=stored_heartbeat,
            lease_extended=False,
            outcome=CommandOutcome.no_change(
                internals.read_activity_version(connection)
            ),
        )
    _renew_lease(
        connection,
        faults,
        fence,
        heartbeat_at_us=heartbeat,
        first_heartbeat_at_us=now_us,
        lease_expires_at_us=expiry,
        extended=extended,
    )
    activity = (
        internals.bump_activity_version(connection, faults, command=COMMAND, now_us=now_us)
        if extended or first_heartbeat
        else internals.read_activity_version(connection)
    )
    return HeartbeatResult(
        attempt_id=fence.attempt_id,
        lease_expires_at_us=expiry,
        heartbeat_at_us=heartbeat,
        lease_extended=extended,
        outcome=CommandOutcome.applied(activity),
    )


def _refuse_expired_lease(
    fence: WorkerFence, *, stored_expiry: int, now_us: int
) -> None:
    """Reject a heartbeat when the stored lease deadline has been reached.

    Args:
        fence: Worker fence used to identify the expired Attempt in the refusal.
        stored_expiry: Existing absolute lease expiry in Unix microseconds.
        now_us: Current heartbeat instant to compare against the deadline.

    Raises:
        FenceRejected: When ``now_us >= stored_expiry``; equality is expired, matching
            the Engine's expiration scan boundary.

    Returns:
        ``None`` when the lease is still live.

    Example:
        An Attempt expiring at 20,000,000 accepts a heartbeat at 19,999,999 but the
        same fence is rejected at exactly 20,000,000 and cannot extend itself."""
    if now_us >= stored_expiry:
        raise FenceRejected(
            f"lease of attempt {fence.attempt_id!r} expired at {stored_expiry}; "
            "an expired execution is not renewed"
        )


def _renew_lease(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    fence: WorkerFence,
    *,
    heartbeat_at_us: int,
    first_heartbeat_at_us: int,
    lease_expires_at_us: int,
    extended: bool,
) -> None:
    """Conditionally persist monotonic heartbeat and lease values under the fence.

    Args:
        connection: Caller-owned transaction for the Attempt update.
        faults: Fault injector checked at ``heartbeat_attempt.renew_lease``.
        fence: Attempt ID, Worker ID and lease epoch that must remain current.
        heartbeat_at_us: Monotonic sample value computed by the participant.
        first_heartbeat_at_us: Current submission instant, stored only when the first marker is absent.
        lease_expires_at_us: Monotonic expiry value computed by the participant.
        extended: Whether expiry moved forward; only then is candidacy version stamped.

    Returns:
        ``None`` after the one matching CLAIMED/RUNNING Attempt row is updated.

    Raises:
        FenceRejected: If the Attempt changed stage or no longer matches the Worker/lease fence.

    Example:
        If a concurrent heartbeat already extended the same Attempt farther, SQL
        MAX preserves that later expiry; this slower update cannot shorten it or stamp
        a candidacy version for a heartbeat-only change."""
    faults.check(f"{COMMAND}.renew_lease")
    cursor = connection.execute(
        """
        UPDATE durable_attempts
           SET candidacy_version = COALESCE(?, candidacy_version),
               heartbeat_at_us = MAX(heartbeat_at_us, ?),
               first_heartbeat_at_us = COALESCE(first_heartbeat_at_us, ?),
               lease_expires_at_us = MAX(lease_expires_at_us, ?)
         WHERE attempt_id = ? AND worker_id = ? AND lease_epoch = ?
           AND stage IN (?, ?)
        """,
        (
            internals.candidacy_stamp(connection) if extended else None,
            heartbeat_at_us,
            first_heartbeat_at_us,
            lease_expires_at_us,
            fence.attempt_id,
            fence.worker_id,
            fence.lease_epoch,
            str(AttemptStage.CLAIMED),
            str(AttemptStage.RUNNING),
        ),
    )
    if cursor.rowcount != 1:
        raise FenceRejected("attempt no longer accepts heartbeats")
