"""``claim_reaper``: take or renew the fence that authorises physical cleanup.

Write set: the Group's Reaper owner, epoch and lease expiry. Nothing business
facing changes, so this command deliberately does not bump the activity version:
acquiring a fence creates no new obligation for a Driver to wake up for.

This is a monotonic command, not a submission. Its rule branches on **whether the
lease has lapsed**, never on whether the owner string happens to match:

* lease still valid, same owner — renewal; the epoch is unchanged and the expiry
  takes the later of stored and requested. Moving it forward is ``APPLIED``;
  not moving it is ``NO_CHANGE``.
* lease still valid, different owner — ``FenceRejected``. A live fence is not
  stealable.
* lease lapsed — *re-acquisition*, whatever the owner string is, and the epoch
  increments.

That last rule is what closes the ABA window (ADR-0029). If a Reaper that
crashed and restarted under the same identity could renew at its old epoch, its
in-flight writes from before the crash would still be accepted.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from control_plane.database import ControlDatabase
from durable_control.errors import FenceRejected, PreconditionFailed
from durable_control.model.enums import GroupStage
from durable_control.model.execution_group import ReaperFence
from durable_control.persistence import rows
from durable_control.persistence import internals
from durable_control.persistence.commands.base import CommandOutcome
from durable_control.ports import FaultPoints

COMMAND = "claim_reaper"


@dataclass(frozen=True, slots=True)
class ReaperLease:
    """The lease receipt returned after a Reaper acquires or renews a Group fence.

    The owner and epoch identify the write authority; callers must carry both into
    later fenced commands. ``outcome`` distinguishes a persisted acquisition or
    extension (``APPLIED``) from a same-owner renewal that did not move the expiry
    (``NO_CHANGE``). Re-acquiring after expiry increments the epoch, including when
    the restarted process reuses the same owner string.

    Attributes:
        execution_group_id: Durable Group whose physical cleanup is fenced, such as
            ``"run-novel7-ch12-export-group-1"``.
        reaper_owner: Identity of the process that owns this lease, such as
            ``"reaper-host-novel7"``.
        reaper_epoch: Monotonic fencing generation persisted on the Group; the first
            claim can produce ``1`` and reacquisition after expiry can produce ``2``.
        lease_expires_at_us: Absolute expiry in the durable clock's microsecond
            domain, for example ``20_000_000``.
        outcome: Command outcome at the current activity version; an expiry extension
            is ``APPLIED`` while a request no later than the stored expiry is
            ``NO_CHANGE``.

    Example:
        A P3 physical-cleanup cycle claiming the chapter export Group at time
        ``5_000_000`` with expiry ``20_000_000`` receives a lease for owner
        ``"reaper-host-novel7"`` at epoch ``1``. That owner and epoch must accompany
        the subsequent observation/reap write."""

    execution_group_id: str
    reaper_owner: str
    reaper_epoch: int
    lease_expires_at_us: int
    outcome: CommandOutcome


def open_claim_reaper(
    database: ControlDatabase,
    *,
    execution_group_id: str,
    reaper_owner: str,
    now_us: int,
    lease_expires_at_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ReaperLease:
    """Acquire or renew a Group's Reaper fence in a short command-owned transaction.

    The command commits the fence update atomically. It does not bump the activity
    version because fence ownership creates no new Driver obligation. A different
    owner cannot take an unexpired lease; after expiry, acquisition advances the
    epoch even if the process restarted under the same owner identity.

    Args:
        database: ControlDatabase that owns the durable execution tables and
            transaction boundary.
        execution_group_id: Existing Group being physically cleaned, for example
            ``"run-novel7-ch12-export-group-1"``.
        reaper_owner: Stable identity for the cleanup process, for example
            ``"reaper-host-novel7"``.
        now_us: Current instant from the caller's injected durable clock, such as
            ``5_000_000``.
        lease_expires_at_us: Requested absolute expiry in the caller's microsecond
            clock domain, such as ``20_000_000``. The participant stores the supplied
            value; P3 normally supplies a future instant relative to ``now_us``.
        faults: Optional fault points checked at the fence write; leave the default
            ``internals.NO_FAULTS`` in normal P3 processing.

    Returns:
        ReaperLease containing the Group id, persisted owner and epoch, effective
        expiry, and CommandOutcome. A first claim at the example time has epoch 1
        and an ``APPLIED`` outcome at the unchanged activity version.

    Raises:
        PreconditionFailed: If the Group is already REAPED or the epoch compare-and-set
            loses a race.
        FenceRejected: If a different owner still has an unexpired lease.

    Example:
        ``lease = open_claim_reaper(database, execution_group_id="run-novel7-ch12-export-group-1", reaper_owner="reaper-host-novel7", now_us=5_000_000, lease_expires_at_us=20_000_000)``
        The returned lease has epoch 1 on a never-claimed Group; P3 passes that epoch
        and owner to its later fenced physical observation."""
    return internals.commit(
        database,
        lambda connection: claim_reaper_participant(
            connection,
            execution_group_id=execution_group_id,
            reaper_owner=reaper_owner,
            now_us=now_us,
            lease_expires_at_us=lease_expires_at_us,
            faults=faults,
        ),
    )


def claim_reaper_participant(
    connection: sqlite3.Connection,
    *,
    execution_group_id: str,
    reaper_owner: str,
    now_us: int,
    lease_expires_at_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ReaperLease:
    """Acquire or renew the Reaper fence using the caller's existing transaction.

    This participant does not begin, commit, or roll back a transaction. It loads the
    Group and uses an epoch compare-and-set for the write. A live lease owned by a
    different Reaper is rejected; a same-owner renewal preserves the epoch and only
    moves expiry forward. An expired or absent lease is a new acquisition and
    increments the epoch, preventing an old process's writes from surviving an ABA
    restart.

    Args:
        connection: SQLite connection participating in the caller-owned command
            transaction; the Group read and fence update must share this transaction.
        execution_group_id: Existing Group whose cleanup authority is being claimed,
            such as ``"run-novel7-ch12-export-group-1"``.
        reaper_owner: Cleanup process identity, such as ``"reaper-host-novel7"``.
        now_us: Caller-supplied durable clock instant, such as ``5_000_000``.
        lease_expires_at_us: Requested absolute expiry in the caller's microsecond
            clock domain, such as ``20_000_000``. P3 normally supplies a future instant;
            this participant does not reject an already elapsed value.
        faults: Optional write fault injector; normal callers use
            ``internals.NO_FAULTS``.

    Returns:
        ReaperLease describing the effective owner, epoch and expiry. From a blank
        fence, the example values produce epoch 1 and an ``APPLIED`` outcome. A
        same-owner renewal whose requested expiry is already covered returns
        ``NO_CHANGE`` at the current activity version.

    Raises:
        PreconditionFailed: If the Group is REAPED or another writer changes the
            fence epoch before the update.
        FenceRejected: If a different owner holds a lease whose expiry is after
            ``now_us``.

    Example:
        The transaction participant invoked by ``open_claim_reaper`` can be called
        with ``connection=transaction_connection``, Group
        ``"run-novel7-ch12-export-group-1"``, owner ``"reaper-host-novel7"``,
        ``now_us=5_000_000`` and expiry ``20_000_000``; it returns epoch 1 for an
        unclaimed Group. The wrapper owns commit/rollback around this call."""
    row = internals.load_group_row(connection, execution_group_id)
    if GroupStage(str(row["stage"])) is GroupStage.REAPED:
        raise PreconditionFailed(f"execution group {execution_group_id!r} is already reaped")
    current = rows.to_execution_group(row).reaper
    current_epoch = int(row["reaper_epoch"])

    if current is not None and not current.is_expired_at(now_us):
        if current.owner != reaper_owner:
            raise FenceRejected(
                f"execution group {execution_group_id!r} is held by "
                f"{current.owner!r} until {current.lease_expires_at_us}"
            )
        return _renew(
            connection,
            faults,
            execution_group_id=execution_group_id,
            held=current,
            lease_expires_at_us=lease_expires_at_us,
            now_us=now_us,
        )

    # No fence, or a lapsed one: this is an acquisition and the epoch must move,
    # even when the incoming owner string equals the lapsed holder's.
    epoch = current_epoch + 1
    _take_fence(
        connection,
        faults,
        execution_group_id=execution_group_id,
        reaper_owner=reaper_owner,
        epoch=epoch,
        current_epoch=current_epoch,
        lease_expires_at_us=lease_expires_at_us,
        now_us=now_us,
    )
    return ReaperLease(
        execution_group_id=execution_group_id,
        reaper_owner=reaper_owner,
        reaper_epoch=epoch,
        lease_expires_at_us=lease_expires_at_us,
        outcome=CommandOutcome.applied(internals.read_activity_version(connection)),
    )


def _renew(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    execution_group_id: str,
    held: ReaperFence,
    lease_expires_at_us: int,
    now_us: int,
) -> ReaperLease:
    """Keep the existing Reaper owner and epoch while extending its lease if needed.

    A request at or before the persisted expiry is a no-op and returns ``NO_CHANGE``.
    A later requested expiry is written with the same epoch and returns ``APPLIED``.
    The caller's transaction owns both the read and any update.

    Args:
        connection: SQLite connection in the command transaction that read the held
            fence.
        faults: Fault injector checked only when an expiry update is required; the
            command write point is ``claim_reaper.take_fence``.
        execution_group_id: Group whose current lease is being renewed, such as
            ``"run-novel7-ch12-export-group-1"``.
        held: Persisted ReaperFence for owner ``"reaper-host-novel7"``, epoch 1,
            with its current absolute expiry.
        lease_expires_at_us: Requested absolute expiry; ``25_000_000`` extends a
            lease expiring at ``20_000_000``.
        now_us: Caller-supplied durable clock instant, such as ``5_000_000``.

    Returns:
        ReaperLease with the held owner and epoch plus the maximum of the stored and
        requested expiry. Extending the example lease to ``25_000_000`` yields
        ``APPLIED``; requesting ``18_000_000`` when it already expires at
        ``20_000_000`` yields ``NO_CHANGE``.

    Raises:
        PreconditionFailed: If the epoch compare-and-set fails during extension.

    Example:
        P3 renews owner ``"reaper-host-novel7"`` at epoch 1 from expiry
        ``20_000_000`` to ``25_000_000``; the returned ReaperLease still carries
        epoch 1, so the renewal does not invalidate this process's current fence."""
    expiry = max(held.lease_expires_at_us, lease_expires_at_us)
    if expiry == held.lease_expires_at_us:
        return ReaperLease(
            execution_group_id=execution_group_id,
            reaper_owner=held.owner,
            reaper_epoch=held.epoch,
            lease_expires_at_us=held.lease_expires_at_us,
            outcome=CommandOutcome.no_change(
                internals.read_activity_version(connection)
            ),
        )
    _take_fence(
        connection,
        faults,
        execution_group_id=execution_group_id,
        reaper_owner=held.owner,
        epoch=held.epoch,
        current_epoch=held.epoch,
        lease_expires_at_us=expiry,
        now_us=now_us,
    )
    return ReaperLease(
        execution_group_id=execution_group_id,
        reaper_owner=held.owner,
        reaper_epoch=held.epoch,
        lease_expires_at_us=expiry,
        outcome=CommandOutcome.applied(internals.read_activity_version(connection)),
    )


def _take_fence(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    execution_group_id: str,
    reaper_owner: str,
    epoch: int,
    current_epoch: int,
    lease_expires_at_us: int,
    now_us: int,
) -> None:
    """Persist the new fence owner, epoch and expiry with an epoch compare-and-set.

    This low-level participant is called by initial acquisition and renewal. The
    caller owns the surrounding transaction. The update excludes REAPED Groups and
    succeeds only if the stored epoch still equals the one observed by the caller;
    it never changes the activity version.

    Args:
        connection: SQLite connection in the caller's open command transaction.
        faults: Fault injector checked immediately before the write at
            ``claim_reaper.take_fence``.
        execution_group_id: Group whose fence is being persisted, for example
            ``"run-novel7-ch12-export-group-1"``.
        reaper_owner: New or continuing cleanup owner, for example
            ``"reaper-host-novel7"``.
        epoch: Epoch to store; initial claim from epoch 0 stores 1, while a renewal
            reuses the held epoch.
        current_epoch: Epoch read before the update; the SQL predicate requires this
            exact value to prevent a stale claimant from overwriting a newer fence.
        lease_expires_at_us: Absolute lease expiry to store, for example
            ``20_000_000``.
        now_us: Timestamp written to the Group's ``updated_at_us`` column, for
            example ``5_000_000``.

    Returns:
        None. Success is represented by the single-row update completing in the
        caller's transaction; the public participant constructs the ReaperLease.

    Raises:
        PreconditionFailed: If the Group was reaped or its epoch changed before this
            compare-and-set updated exactly one row.

    Example:
        During a first claim, P3 writes owner ``"reaper-host-novel7"``, epoch 1,
        expected epoch 0, and expiry ``20_000_000`` at time ``5_000_000``. A stale
        claimant still expecting epoch 0 updates no row and receives
        ``PreconditionFailed``."""
    faults.check(f"{COMMAND}.take_fence")
    cursor = connection.execute(
        """
        UPDATE durable_execution_groups
           SET reaper_owner = ?, reaper_epoch = ?, reaper_lease_expires_at_us = ?,
               updated_at_us = ?
         WHERE execution_group_id = ? AND reaper_epoch = ? AND stage <> ?
        """,
        (
            reaper_owner,
            epoch,
            lease_expires_at_us,
            now_us,
            execution_group_id,
            current_epoch,
            str(GroupStage.REAPED),
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("reaper fence was taken by another connection")
