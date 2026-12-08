"""``request_group_stop``: persist a stop intent before anything is stopped.

Write set: the Group's ``desired_stop``, grace deadline and stop reason, its
diagnostic columns, one event, and the activity version.

Intent is separated from fact: this command records what should happen, and no
amount of intent ever makes a containment empty.

This is a monotonic command, not a submission. Its order is
``FORCE > GRACEFUL > NONE`` for strength and *earlier is stronger* for the grace
deadline. A request that strengthens either is ``APPLIED``; a request that is
equal or weaker is ``NO_CHANGE`` and writes nothing. A weaker request is absorbed
rather than refused, so the result of two requests does not depend on the order
they arrived in.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from control_plane.database import ControlDatabase
from durable_control.errors import PreconditionFailed
from durable_control.model.enums import DesiredStop, EventType, GroupStage, StopReason
from durable_control.model.execution_group import stop_strengthens
from durable_control.persistence import internals
from durable_control.persistence.commands.base import CommandOutcome
from durable_control.ports import FaultPoints

COMMAND = "request_group_stop"


@dataclass(frozen=True, slots=True)
class GroupStopResult:
    """Receipt describing the stop intent persisted for one Execution Group.

    Intent records a requested action, not proof that the Worker stopped or that
    its containment is empty. The Group may later be probed and reaped only from
    physical evidence.

    Attributes:
        execution_group_id: Group whose stop intent is stored, such as
            ``"run-novel7-ch12-export-group-1"``.
        desired_stop: Strongest persisted intent: NONE, GRACEFUL, or FORCE. Requests
            can strengthen it but never weaken it.
        grace_deadline_at_us: Earliest persisted grace boundary, or None when no
            deadline was requested.
        outcome: ``APPLIED`` with the new activity version when state changed, or
            ``NO_CHANGE`` when the request was equal/weaker and supplied no new
            diagnostics.

    Example:
        Startup timeout for ``run-novel7-ch12-export-group-1`` stores GRACEFUL
        with deadline ``10_000_000``; repeating that same intent returns the same
        deadline with ``outcome.disposition is NO_CHANGE`` and emits no second event."""

    execution_group_id: str
    desired_stop: DesiredStop
    grace_deadline_at_us: int | None
    outcome: CommandOutcome


def open_request_group_stop(
    database: ControlDatabase,
    *,
    execution_group_id: str,
    desired_stop: DesiredStop,
    stop_reason: StopReason,
    now_us: int,
    grace_deadline_at_us: int | None = None,
    last_error_json: str | None = None,
    retry_at_us: int | None = None,
    faults: FaultPoints = internals.NO_FAULTS,
) -> GroupStopResult:
    """Persist a monotonic stop intent in a command-owned transaction.

    The command writes the Group intent and diagnostics, appends one audit event,
    and bumps activity only when the request adds information. FORCE is stronger
    than GRACEFUL, earlier deadlines are stronger, and weaker/equal requests are
    absorbed as NO_CHANGE. The transaction records intent only; it does not call a
    physical backend or prove termination.

    Args:
        database: ControlDatabase that owns the Group rows and transaction.
        execution_group_id: Existing execution position to stop, for example
            ``"run-novel7-ch12-export-group-1"``.
        desired_stop: Requested intent, such as ``DesiredStop.GRACEFUL`` during a
            cancellation grace period or ``DesiredStop.FORCE`` after escalation.
        stop_reason: Persisted cause, such as ``StopReason.STARTUP_TIMEOUT`` when
            the Worker misses its T2 deadline.
        now_us: Injected durable-clock instant for the event/update, e.g.
            ``5_000_000``.
        grace_deadline_at_us: Optional absolute escalation boundary; e.g.
            ``10_000_000`` means stop must be escalated by that instant. Existing
            deadlines can only move earlier.
        last_error_json: Optional diagnostic from a previous physical stop attempt;
            None preserves the stored diagnostic.
        retry_at_us: Optional next bounded physical-stop retry instant; None clears
            a previously stored retry instant when a write occurs.
        faults: Optional write fault points; the default performs normal command
            processing without injected failures.

    Returns:
        GroupStopResult with the strongest persisted stop mode, effective earliest
        grace deadline and command outcome. A change appends GROUP_STOP_REQUESTED
        and advances activity in the same commit; a no-op does neither.

    Raises:
        PreconditionFailed: If the Group is already REAPED and cannot accept new
        stop intent.

    Example:
        When startup for the chapter export misses T2, P2 requests
        ``DesiredStop.GRACEFUL`` with reason ``StopReason.STARTUP_TIMEOUT`` and
        deadline ``10_000_000`` at ``5_000_000``. The Group stores that intent and
        emits an event; a later FORCE request can strengthen it, while a weaker
        GRACEFUL retry creates no extra event."""
    return internals.commit(
        database,
        lambda connection: request_group_stop_participant(
            connection,
            execution_group_id=execution_group_id,
            desired_stop=desired_stop,
            stop_reason=stop_reason,
            now_us=now_us,
            grace_deadline_at_us=grace_deadline_at_us,
            last_error_json=last_error_json,
            retry_at_us=retry_at_us,
            faults=faults,
        ),
    )


def request_group_stop_participant(
    connection: sqlite3.Connection,
    *,
    execution_group_id: str,
    desired_stop: DesiredStop,
    stop_reason: StopReason,
    now_us: int,
    grace_deadline_at_us: int | None = None,
    last_error_json: str | None = None,
    retry_at_us: int | None = None,
    faults: FaultPoints = internals.NO_FAULTS,
) -> GroupStopResult:
    """Strengthen a Group's stop intent inside the caller's transaction.

    The participant owns no transaction boundary. It rejects REAPED Groups,
    combines incoming intent with persisted intent using the stronger stop mode and
    earlier grace deadline, then writes diagnostics and an audit event only if
    something changes. All writes and the activity-version bump commit or roll back
    together. A same/weaker request with no diagnostic change is NO_CHANGE.

    Args:
        connection: SQLite connection in the transaction owned by the calling phase.
        execution_group_id: Group being stopped, such as
            ``"run-novel7-ch12-export-group-1"``.
        desired_stop: Proposed stop mode; GRACEFUL can strengthen NONE and FORCE
            can strengthen either mode, but no request weakens the stored mode.
        stop_reason: Closed reason enum recorded with a strengthening request, such
            as STARTUP_TIMEOUT.
        now_us: Caller-supplied durable-clock timestamp for the event and row update.
        grace_deadline_at_us: Proposed absolute deadline; only the earliest non-None
            value is retained.
        last_error_json: Optional last backend error; None leaves the stored error
            unchanged.
        retry_at_us: Optional next physical stop retry instant; a write stores this
            value, including clearing it with None.
        faults: Optional injected failures checked at each command write point.

    Returns:
        GroupStopResult reflecting the effective persisted mode and deadline. A
        changed request returns APPLIED at the bumped activity version; an unchanged
        request returns NO_CHANGE at the existing version and emits no event.

    Raises:
        PreconditionFailed: If the Group is already REAPED.

    Example:
        In the startup-timeout path, propose GRACEFUL with deadline
        ``10_000_000`` for the chapter export Group. If FORCE is already stored, the
        returned result remains FORCE; if the Group is REAPED, the participant
        raises before writing."""
    row = internals.load_group_row(connection, execution_group_id)
    if GroupStage(str(row["stage"])) is GroupStage.REAPED:
        raise PreconditionFailed(f"execution group {execution_group_id!r} is already reaped")
    current = DesiredStop(str(row["desired_stop"]))
    stored_deadline = (
        None if row["grace_deadline_at_us"] is None
        else int(row["grace_deadline_at_us"])
    )
    # A weaker proposal is absorbed, not refused: the persisted intent simply
    # stays where it is, so the pair of requests commutes.
    strongest = desired_stop if stop_strengthens(current, desired_stop) else current
    deadline = _tighten_deadline(row["grace_deadline_at_us"], grace_deadline_at_us)
    unchanged = (
        strongest is current
        and deadline == stored_deadline
        and last_error_json is None
        and retry_at_us is None
    )
    if unchanged:
        return GroupStopResult(
            execution_group_id=execution_group_id,
            desired_stop=current,
            grace_deadline_at_us=deadline,
            outcome=CommandOutcome.no_change(
                internals.read_activity_version(connection)
            ),
        )
    _write_intent(
        connection,
        faults,
        row=row,
        desired_stop=strongest,
        stop_reason=stop_reason,
        deadline=deadline,
        last_error_json=last_error_json,
        retry_at_us=retry_at_us,
        now_us=now_us,
    )
    run_row = internals.load_run_row(connection, str(row["run_id"]))
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        # The deadline is part of the identity because a tightening that only
        # brings the deadline forward leaves the intent unchanged: without it,
        # two legitimate tightenings at one instant would collide on the audit
        # record and surface as a raw unique-constraint error.
        event_id=f"{execution_group_id}:stop:{strongest}:{deadline}:{now_us}",
        event_type=EventType.GROUP_STOP_REQUESTED,
        run_id=str(row["run_id"]),
        attempt_id=str(row["attempt_id"]),
        execution_group_id=execution_group_id,
        aggregate_version=int(run_row["version"]),
        occurred_at_us=now_us,
        payload={"desired_stop": str(strongest), "stop_reason": str(stop_reason)},
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    return GroupStopResult(
        execution_group_id=execution_group_id,
        desired_stop=strongest,
        grace_deadline_at_us=deadline,
        outcome=CommandOutcome.applied(activity),
    )


def _tighten_deadline(current: object, proposed: int | None) -> int | None:
    """Combine two optional grace deadlines without ever extending the window.

    Args:
        current: Persisted deadline value read from the Group row, either None or
            an integer microsecond instant such as ``12_000_000``.
        proposed: New absolute deadline, or None when the request adds no boundary.

    Returns:
        The earlier concrete deadline, or None when both inputs are None. Thus the
        resulting grace period can stay the same or shorten, never lengthen.

    Example:
        A persisted deadline of ``12_000_000`` tightened to ``10_000_000`` returns
        ``10_000_000``; a later proposal of ``15_000_000`` still returns
        ``12_000_000``."""
    stored = None if current is None else int(current)  # type: ignore[arg-type]
    if stored is None:
        return proposed
    if proposed is None:
        return stored
    return min(stored, proposed)


def _write_intent(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    row: sqlite3.Row,
    desired_stop: DesiredStop,
    stop_reason: StopReason,
    deadline: int | None,
    last_error_json: str | None,
    retry_at_us: int | None,
    now_us: int,
) -> None:
    """Persist the already-combined stop mode, deadline and diagnostics.

    The caller owns the transaction and has checked that the Group is not REAPED.
    This write is conditional on the Group remaining un-reaped. A missing new error
    preserves the old diagnostic through COALESCE; retry_at_us is stored directly,
    so None clears a prior retry schedule.

    Args:
        connection: SQLite connection in the caller's command transaction.
        faults: Fault injector checked immediately before the
            ``request_group_stop.write_intent`` write.
        row: Group row loaded at the start of this transaction; supplies its id.
        desired_stop: Effective monotonic stop mode selected by the caller.
        stop_reason: Reason to persist alongside that mode.
        deadline: Effective earliest grace deadline, or None.
        last_error_json: New diagnostic text, or None to preserve the prior value.
        retry_at_us: Next bounded retry instant, or None to clear the retry time.
        now_us: Durable-clock instant stored as ``updated_at_us``.

    Returns:
        None after exactly one Group row is updated.

    Raises:
        PreconditionFailed: If the Group became REAPED before the conditional write.

    Example:
        The startup-timeout path stores GRACEFUL, STARTUP_TIMEOUT and deadline
        ``10_000_000`` on the chapter export Group. If a concurrent reap already
        changed its stage to REAPED, the update affects no row and this transaction
        cannot commit a stop-intent event."""
    faults.check(f"{COMMAND}.write_intent")
    cursor = connection.execute(
        """
        UPDATE durable_execution_groups
           SET candidacy_version = ?, desired_stop = ?, stop_reason_code = ?, grace_deadline_at_us = ?,
               last_error_json = COALESCE(?, last_error_json),
               retry_at_us = ?, updated_at_us = ?
         WHERE execution_group_id = ? AND stage <> ?
        """,
        (
            internals.candidacy_stamp(connection),
            str(desired_stop),
            str(stop_reason),
            deadline,
            last_error_json,
            retry_at_us,
            now_us,
            str(row["execution_group_id"]),
            str(GroupStage.REAPED),
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("execution group was reaped before the intent committed")
