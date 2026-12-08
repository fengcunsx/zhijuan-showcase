"""Write-set fragments and gate checks shared by the unit-of-work commands.

Everything here is a *participant*: it runs inside the caller's transaction and
never commits, rolls back, or opens a nested transaction. Each function that
writes calls :meth:`FaultPoints.check` with a stable dotted name first, so a test
can fail one write of a command and assert the whole write set rolled back.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Callable, Mapping, TypeVar

from control_plane.database import ControlDatabase
from durable_control.errors import (
    FenceRejected,
    IdempotencyConflict,
    PreconditionFailed,
)
from durable_control.model.enums import (
    AttemptStage,
    EventType,
    GroupStage,
    NotificationState,
    OwnershipState,
    ResultKind,
    RunStage,
    StorageKind,
    WaitState,
)
from durable_control.model.evidence import canonical_json, digest_of
from durable_control.persistence import rows
from durable_control.ports import FaultPoints, NullFaultPoints

T = TypeVar("T")

NO_FAULTS: FaultPoints = NullFaultPoints()


def commit(
    database: ControlDatabase,
    participant: Callable[[sqlite3.Connection], T],
) -> T:
    """Run a command participant in one short transaction owned by the database wrapper.

    Args:
        database: Control database whose transaction policy opens the connection.
            Shape: ``ControlDatabase``.
        participant: Callable receiving that open SQLite connection and returning
            the command result. Shape: ``Callable[[sqlite3.Connection], T]``.

    Returns:
        The participant's result after the transaction commits successfully.

    Raises:
        Any exception from the participant propagates after the database wrapper
        rolls the transaction back; this function does not translate command errors.
        A database wrapper may also raise from a post-commit notification after the
        participant's writes are already durable.

    Example:
        ``open_create_run`` uses this boundary to insert the chapter Run and its
        receipt atomically; a participant failure rolls both back. With a notifying
        database, a failing custom post-commit sink can raise after both are durable.
    """
    with database.transaction() as connection:
        return participant(connection)


@dataclass(frozen=True, slots=True)
class ResultBody:
    """Describe one immutable body that a terminal record may publish and cite.

    The reference is immutable by digest: repeating a reference with equal content
    is idempotent; reusing it for different content is an idempotency conflict.

    Args:
        result_ref: Stable citation stored by the Run, e.g.
            ``"result:run-novel7-ch12-export"``. Shape: ``str``.
        result_kind: Body role; chapter output uses ``ResultKind.RUN_OUTPUT``. Shape:
            ``ResultKind``.
        storage_kind: Location; small chapter receipts use ``StorageKind.INLINE``.
            Shape: ``StorageKind``.
        payload_json: Inline JSON payload, such as chapter id and export URI; absent
            for external bodies. Shape: ``str | None``.
        external_ref: External object URI when bytes live outside the DB; absent for
            inline bodies. Shape: ``str | None``.

    Example:
        A chapter-12 export uses reference ``result:run-novel7-ch12-export``,
        RUN_OUTPUT/INLINE and payload ``{"chapter_id":"ch.00012","uri":"exports/ch.00012.md"}``.
    """

    result_ref: str
    result_kind: ResultKind
    storage_kind: StorageKind
    payload_json: str | None = None
    external_ref: str | None = None

    def digest(self) -> str:
        """Return the SHA-256 digest of the content represented by this body.

    Returns:
        Lowercase digest of ``payload_json`` for inline storage or ``external_ref``
        for external storage. Shape: 64-character ``str``.

    Example:
        The inline chapter receipt hashes its JSON payload; changing the exported
        URI changes the digest even when ``result_ref`` stays the same.
    """
        source = self.payload_json if self.payload_json is not None else self.external_ref
        return digest_of(source or "")

    def byte_count(self) -> int:
        """Return the UTF-8 byte length stored inline for this body.

    Returns:
        Number of UTF-8 bytes in ``payload_json``; external bodies return zero
        because this database does not own their byte size. Shape: ``int``.

    Example:
        The chapter-12 inline JSON receipt reports the encoded byte length of its
        payload; the corresponding external URI body reports ``0``.
    """
        return len(self.payload_json.encode("utf-8")) if self.payload_json is not None else 0


# --------------------------------------------------------------------------- #
# Meta: activity version and event log
# --------------------------------------------------------------------------- #


def read_activity_version(connection: sqlite3.Connection) -> int:
    """Read the singleton activity version used by the Driver's wakeup check.

    Args:
        connection: Caller-owned SQLite connection, normally within the command or
            Driver transaction. Shape: ``sqlite3.Connection``.

    Returns:
        Current monotonically increasing activity counter. Shape: ``int``.

    Raises:
        PreconditionFailed when the durable runtime meta row is missing.

    Example:
        A Driver captures version 41 before waiting; a committed chapter export seal
        bumps it to 42 so the post-wait double-check detects the new activity.
    """
    row = connection.execute(
        "SELECT activity_version FROM durable_runtime_meta WHERE singleton_id = 1"
    ).fetchone()
    if row is None:
        raise PreconditionFailed("control database has no meta row")
    return int(row[0])


def candidacy_stamp(connection: sqlite3.Connection) -> int:
    """Compute the candidate generation stamp for rows written before this transaction's version bump.

    Args:
        connection: Caller-owned write transaction serialized by BEGIN IMMEDIATE.
            Shape: ``sqlite3.Connection``.

    Returns:
        Current activity version plus one, the version this command will commit
        after it writes candidacy rows. Shape: ``int``.

    Raises:
        PreconditionFailed when the runtime meta row is absent.

    Example:
        With activity version 41, a claim transaction stamps its newly READY Run at
        42, then bumps the meta row to 42; a scan fixed at generation 41 cannot see
        that newly committed candidate.
    """
    return read_activity_version(connection) + 1


def bump_activity_version(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    now_us: int,
) -> int:
    """Increment the activity counter inside the caller's transaction.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Named write-point injector. Shape: ``FaultPoints``.
        command: Command name used to form ``<command>.bump_activity``. Shape: ``str``.
        now_us: Injected update instant. Shape: integer microseconds.

    Returns:
        New activity version after the increment. Shape: ``int``.

    Raises:
        PreconditionFailed when the singleton meta row is missing; write faults
        propagate so the enclosing command rolls back.

    Example:
        A successful ``seal_attempt`` commit increments activity version 41 to 42
        and records the supplied seal instant in the same transaction.
    """
    faults.check(f"{command}.bump_activity")
    cursor = connection.execute(
        """
        UPDATE durable_runtime_meta
           SET activity_version = activity_version + 1, updated_at_us = ?
         WHERE singleton_id = 1
        """,
        (now_us,),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("control database has no meta row")
    return read_activity_version(connection)


def append_event(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    event_id: str,
    event_type: EventType,
    run_id: str,
    aggregate_version: int,
    occurred_at_us: int,
    attempt_id: str | None = None,
    execution_group_id: str | None = None,
    cancellation_id: str | None = None,
    payload: Mapping[str, Any] | None = None,
) -> None:
    """Append an audit event in the same transaction as the transition it describes.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Named ``<command>.append_event`` write-point injector. Shape:
            ``FaultPoints``.
        command: Owning command name. Shape: ``str``.
        event_id: Stable unique event identity; command replay bypasses insertion of
            the existing row. Shape: ``str``.
        event_type: Typed transition event. Shape: ``EventType``.
        run_id: Aggregate Run identity. Shape: ``str``.
        aggregate_version: Run version after the transition. Shape: ``int``.
        occurred_at_us: Transition instant from the injected clock. Shape: ``int``.
        attempt_id: Optional related Attempt id. Shape: ``str | None``.
        execution_group_id: Optional related Group id. Shape: ``str | None``.
        cancellation_id: Optional cancellation operation id. Shape: ``str | None``.
        payload: Additional canonical JSON event details. Shape:
            ``Mapping[str, Any] | None``.

    Returns:
        ``None`` after insert. A constraint or injected error propagates, allowing
        the caller to roll back the transition with its event.

    Example:
        ``seal_attempt`` appends its event for ``run-novel7-ch12-export`` and
        ``attempt-novel7-ch12-export-1`` at the post-seal Run version in the same
        transaction; it cannot commit separately from the seal.
    """
    faults.check(f"{command}.append_event")
    body = canonical_json(dict(payload or {}))
    connection.execute(
        """
        INSERT INTO durable_control_events(
            event_id, event_type, run_id, attempt_id, execution_group_id,
            cancellation_id, aggregate_version, payload_json, payload_digest,
            occurred_at_us
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            event_id,
            str(event_type),
            run_id,
            attempt_id,
            execution_group_id,
            cancellation_id,
            aggregate_version,
            body,
            digest_of(body),
            occurred_at_us,
        ),
    )


# --------------------------------------------------------------------------- #
# Immutable bodies
# --------------------------------------------------------------------------- #


def publish_result(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    body: ResultBody,
    now_us: int,
) -> str:
    """Bind an immutable result body or reuse its existing content-addressed row.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Named ``<command>.publish_result`` write-point injector. Shape:
            ``FaultPoints``.
        command: Owning command name. Shape: ``str``.
        body: Result reference, role, storage and payload/URI to publish. Shape:
            ``ResultBody``.
        now_us: Creation instant used only if a new row is inserted. Shape: ``int``.

    Returns:
        Result reference to cite; content already stored under the same role/digest
        reuses its existing reference instead of storing a duplicate.

    Raises:
        IdempotencyConflict when the requested reference exists with another digest;
        any write/fault error propagates to roll back the caller's unit of work.

    Example:
        Publishing the chapter-12 inline export body returns
        ``result:run-novel7-ch12-export``; publishing the same content under another
        requested ref reuses its existing content address, while changed content at
        the original ref conflicts.
    """
    digest = body.digest()
    by_ref = connection.execute(
        "SELECT result_digest FROM durable_results WHERE result_ref = ?",
        (body.result_ref,),
    ).fetchone()
    if by_ref is not None:
        stored = str(by_ref[0])
        if stored != digest:
            raise IdempotencyConflict(
                body.result_ref, stored_digest=stored, submitted_digest=digest
            )
        return body.result_ref
    by_content = connection.execute(
        "SELECT result_ref FROM durable_results WHERE result_kind = ? AND result_digest = ?",
        (str(body.result_kind), digest),
    ).fetchone()
    if by_content is not None:
        return str(by_content[0])
    faults.check(f"{command}.publish_result")
    connection.execute(
        """
        INSERT INTO durable_results(
            result_ref, result_kind, storage_kind, result_digest, byte_count,
            payload_json, external_ref, created_at_us
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            body.result_ref,
            str(body.result_kind),
            str(body.storage_kind),
            digest,
            body.byte_count(),
            body.payload_json,
            body.external_ref,
            now_us,
        ),
    )
    return body.result_ref


# --------------------------------------------------------------------------- #
# Loading authoritative rows
# --------------------------------------------------------------------------- #


def _require(row: sqlite3.Row | None, description: str) -> sqlite3.Row:
    """Return a selected row or raise the command's missing-resource precondition.

    Args:
        row: Result of a single-row query, possibly absent. Shape:
            ``sqlite3.Row | None``.
        description: Human-readable resource description included in the error.
            Shape: ``str``.

    Returns:
        The same non-null SQLite row, without copying it.

    Raises:
        PreconditionFailed when ``row`` is ``None``.

    Example:
        A command loading ``run-novel7-ch12-export`` passes its selected Run row;
        a missing id is reported as a precondition refusal before any write.
    """
    if row is None:
        raise PreconditionFailed(f"{description} does not exist")
    return row


def load_run_row(connection: sqlite3.Connection, run_id: str) -> sqlite3.Row:
    """Read the Run row within the caller's transaction.

    Args:
        connection: Caller-owned transaction/connection. Shape:
            ``sqlite3.Connection``.
        run_id: Durable Run identity, such as ``"run-novel7-ch12-export"``. Shape:
            ``str``.

    Returns:
        Existing ``durable_runs`` row for that id.

    Raises:
        PreconditionFailed when the Run does not exist.

    Example:
        ``terminalize_run`` reads the chapter export Run row under its write
        transaction before checking its terminal version and blockers.
    """
    row = connection.execute(
        "SELECT * FROM durable_runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    return _require(row, f"run {run_id!r}")


def load_attempt_row(connection: sqlite3.Connection, attempt_id: str) -> sqlite3.Row:
    """Read one Attempt row by its durable Attempt id.

    Args:
        connection: Caller-owned connection. Shape: ``sqlite3.Connection``.
        attempt_id: Attempt identity, such as
            ``"attempt-novel7-ch12-export-1"``. Shape: ``str``.

    Returns:
        Selected ``durable_attempts`` row.

    Raises:
        PreconditionFailed when the Attempt does not exist.

    Example:
        The chapter Worker seal loads ``attempt-novel7-ch12-export-1`` in the same
        transaction used to verify its lease fence and CLAIMED/RUNNING stage.
    """
    row = connection.execute(
        "SELECT * FROM durable_attempts WHERE attempt_id = ?", (attempt_id,)
    ).fetchone()
    return _require(row, f"attempt {attempt_id!r}")


def load_group_row(connection: sqlite3.Connection, group_id: str) -> sqlite3.Row:
    """Read one Execution Group row by its durable id.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        group_id: Group identity, such as
            ``"group-novel7-ch12-export-1"``. Shape: ``str``.

    Returns:
        Selected ``durable_execution_groups`` row.

    Raises:
        PreconditionFailed when the Group does not exist.

    Example:
        P4 loads ``group-novel7-ch12-export-1`` under its transaction to validate
        the reaper fence and ensure it is not already reaped before writing outcome.
    """
    row = connection.execute(
        "SELECT * FROM durable_execution_groups WHERE execution_group_id = ?",
        (group_id,),
    ).fetchone()
    return _require(row, f"execution group {group_id!r}")


def load_group_row_for_attempt(
    connection: sqlite3.Connection, attempt_id: str
) -> sqlite3.Row:
    """Read the unique Execution Group bound to one Attempt.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        attempt_id: Attempt whose execution Group is required. Shape: ``str``.

    Returns:
        The Group row belonging to ``attempt_id``.

    Raises:
        PreconditionFailed when no Group exists for that Attempt; the schema's unique
        binding ensures there is at most one.

    Example:
        WorkerReady for ``attempt-novel7-ch12-export-1`` loads its bound
        ``group-novel7-ch12-export-1`` and updates both records within T2.
    """
    row = connection.execute(
        "SELECT * FROM durable_execution_groups WHERE attempt_id = ?", (attempt_id,)
    ).fetchone()
    return _require(row, f"execution group of attempt {attempt_id!r}")


def load_round_waits(
    connection: sqlite3.Connection, waiter_run_id: str, generation: int
) -> tuple[sqlite3.Row, ...]:
    """Read all members of one Wait round in stable member order.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        waiter_run_id: Run that owns the Wait round. Shape: ``str``.
        generation: Generation number selected for the round. Shape: ``int``.

    Returns:
        ``list[sqlite3.Row]`` for every Wait member in that generation, including
        settled members needed to reconstruct its immutable round result. An empty
        generation returns ``[]``.

    Raises:
        ``sqlite3.Error`` if the query cannot be read; an empty generation is not an
        error.

    Example:
        Settling chapter Run ``run-novel7-ch12-export`` generation 1 loads its
        ``wait-novel7-ch12-index-child`` member so that child's terminal result can
        answer the exact Wait round.
    """
    return tuple(
        connection.execute(
            """
            SELECT * FROM durable_waits
             WHERE waiter_run_id = ? AND generation = ?
             ORDER BY wait_id
            """,
            (waiter_run_id, generation),
        ).fetchall()
    )


# --------------------------------------------------------------------------- #
# Fences and cross-table gates
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class WorkerFence:
    """Carry the exact Worker identity required to mutate its current Attempt.

    Args:
        run_id: Run that owns the Attempt. Shape: ``str``.
        attempt_id: Current execution Attempt. Shape: ``str``.
        worker_id: Worker identity persisted at claim time. Shape: ``str``.
        run_execution_epoch: Run execution generation. Shape: positive ``int``.
        lease_epoch: Current Worker lease generation. Shape: positive ``int``.

    Example:
        The first claim of ``run-novel7-ch12-export`` carries Attempt
        ``attempt-novel7-ch12-export-1``, Worker ``worker-novel7-1`` and epochs 1/1;
        replacement or lease renewal makes that prior fence stale.
    """

    run_id: str
    attempt_id: str
    run_execution_epoch: int
    worker_id: str
    lease_epoch: int


def require_worker_fence(
    connection: sqlite3.Connection,
    fence: WorkerFence,
    *,
    allowed_stages: frozenset[AttemptStage],
) -> tuple[sqlite3.Row, sqlite3.Row]:
    """Verify the Worker still owns the Run's current execution position.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        fence: Submitted Run/Attempt/Worker and epoch identity. Shape: ``WorkerFence``.
        allowed_stages: Attempt stages permitted for this command. Shape:
            ``frozenset[AttemptStage]``.

    Returns:
        ``(run_row, attempt_row)`` after verifying current Attempt, execution epoch,
        Worker id, lease epoch and allowed Attempt stage.

    Raises:
        FenceRejected when any fence component is stale or stage disallowed;
        PreconditionFailed when Run or Attempt is absent.

    Example:
        A heartbeat for ``attempt-novel7-ch12-export-1`` succeeds with lease epoch 1;
        after renewal advances the epoch to 2, the old fence is rejected.
    """
    run_row = load_run_row(connection, fence.run_id)
    attempt_row = load_attempt_row(connection, fence.attempt_id)
    if str(attempt_row["run_id"]) != fence.run_id:
        raise FenceRejected(f"attempt {fence.attempt_id!r} belongs to another run")
    if run_row["current_attempt_id"] != fence.attempt_id:
        raise FenceRejected(f"attempt {fence.attempt_id!r} is not the current attempt")
    if int(run_row["execution_epoch"]) != fence.run_execution_epoch:
        raise FenceRejected("run execution epoch has moved on")
    if int(attempt_row["run_execution_epoch"]) != fence.run_execution_epoch:
        raise FenceRejected("attempt was created at a different execution epoch")
    if str(attempt_row["worker_id"]) != fence.worker_id:
        raise FenceRejected("worker identity does not match")
    if int(attempt_row["lease_epoch"]) != fence.lease_epoch:
        raise FenceRejected("lease epoch does not match")
    stage = AttemptStage(str(attempt_row["stage"]))
    if stage not in allowed_stages:
        raise FenceRejected(f"attempt stage {stage} does not accept this write")
    return run_row, attempt_row


def require_reaper_fence(
    connection: sqlite3.Connection,
    *,
    group_id: str,
    reaper_owner: str,
    reaper_epoch: int,
) -> sqlite3.Row:
    """Verify the supplied Reaper owner and epoch still fence the Group.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        group_id: Group whose cleanup is being written. Shape: ``str``.
        reaper_owner: Host identity that acquired the fence. Shape: ``str``.
        reaper_epoch: Monotonic fence epoch. Shape: ``int``.

    Returns:
        Selected Group row after exact owner/epoch validation.

    Raises:
        FenceRejected when another Reaper owns a newer epoch; PreconditionFailed
        when the Group is missing or has no active fence.

    Example:
        P3's cleanup of ``group-novel7-ch12-export-1`` may record EMPTY only with
        the owner and epoch returned by ``open_claim_reaper``; a stale host cannot
        reap it.
    """
    row = load_group_row(connection, group_id)
    if GroupStage(str(row["stage"])) is GroupStage.REAPED:
        raise FenceRejected(f"execution group {group_id!r} is already reaped")
    if row["reaper_owner"] != reaper_owner or int(row["reaper_epoch"]) != reaper_epoch:
        raise FenceRejected(f"reaper fence of {group_id!r} has been taken over")
    return row


def count_unreaped_groups(connection: sqlite3.Connection, run_id: str) -> int:
    """Count the Run's execution Groups whose physical cleanup is incomplete.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        run_id: Run to inspect. Shape: ``str``.

    Returns:
        Number of Groups whose stage is not REAPED. Shape: ``int``.

    Example:
        Before P4 reaps ``run-novel7-ch12-export``'s execution Group, the count is 1;
        after that Group is REAPED it is 0, allowing terminal gates to proceed.
    """
    row = connection.execute(
        """
        SELECT COUNT(*) FROM durable_execution_groups
         WHERE run_id = ? AND stage <> ?
        """,
        (run_id, str(GroupStage.REAPED)),
    ).fetchone()
    return int(row[0])


def count_unfinalized_attempts(connection: sqlite3.Connection, run_id: str) -> int:
    """Count Attempts for the Run that have not reached FINALIZED.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        run_id: Run to inspect. Shape: ``str``.

    Returns:
        Number of non-finalized Attempts. Shape: ``int``.

    Example:
        After ``attempt-novel7-ch12-export-1`` is SEALED but before P4 finalizes it,
        ``run-novel7-ch12-export`` has one unfinalized Attempt; after finalization
        the count becomes zero.
    """
    row = connection.execute(
        "SELECT COUNT(*) FROM durable_attempts WHERE run_id = ? AND stage <> ?",
        (run_id, str(AttemptStage.FINALIZED)),
    ).fetchone()
    return int(row[0])


def count_live_outgoing_ownership(connection: sqlite3.Connection, run_id: str) -> int:
    """Count child ownership edges this Run has not released.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        run_id: Parent/owner Run to inspect. Shape: ``str``.

    Returns:
        Number of outgoing Ownership edges still LIVE. Shape: ``int``.

    Example:
        While Agent Run ``run-novel7-main`` still owns chapter Run
        ``run-novel7-ch12-export``, terminal publication is blocked and the count is
        one; child terminalization releases that edge.
    """
    row = connection.execute(
        "SELECT COUNT(*) FROM durable_run_ownership WHERE owner_run_id = ? AND state = ?",
        (run_id, str(OwnershipState.LIVE)),
    ).fetchone()
    return int(row[0])


def count_open_waits(connection: sqlite3.Connection, run_id: str) -> int:
    """Count all Wait rows owned by the Run that are still OPEN across generations.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        run_id: Waiter Run to inspect. Shape: ``str``.

    Returns:
        Number of OPEN Wait rows across the Run's generations. Shape: ``int``.

    Example:
        Chapter Run ``run-novel7-ch12-export`` waiting on
        ``wait-novel7-ch12-index-child`` has count one until that Wait is resolved
        or withdrawn; terminalization must wait for zero.
    """
    row = connection.execute(
        "SELECT COUNT(*) FROM durable_waits WHERE waiter_run_id = ? AND state = ?",
        (run_id, str(WaitState.OPEN)),
    ).fetchone()
    return int(row[0])


def next_created_order(connection: sqlite3.Connection) -> int:
    """Allocate the next stable created-order value for notification ordering.

    Args:
        connection: Caller-owned transaction serialized with the notification write.
            Shape: ``sqlite3.Connection``.

    Returns:
        Integer greater than every existing notification created-order value. Shape:
            ``int``.

    Example:
        If notifications currently end at order 12, a chapter completion notification
        receives order 13 in the transaction that inserts it.
    """
    row = connection.execute(
        "SELECT COALESCE(MAX(created_order), 0) FROM durable_notifications"
    ).fetchone()
    return int(row[0]) + 1


def pending_notification_ids(
    connection: sqlite3.Connection, recipient_run_id: str
) -> tuple[str, ...]:
    """List a recipient's PENDING notifications in deterministic creation order.

    Args:
        connection: Caller-owned transaction/connection. Shape:
            ``sqlite3.Connection``.
        recipient_run_id: Run that may consume these records. Shape: ``str``.

    Returns:
        Tuple of notification ids ordered by created order, with settled/suppressed
        rows excluded. Shape: tuple of ``str``.

    Example:
        Before ``run-novel7-ch12-export`` consumes its two pending completion notices,
        the ids are returned in publication order regardless of insertion query order.
    """
    return tuple(
        str(row[0])
        for row in connection.execute(
            """
            SELECT notification_id FROM durable_notifications
             WHERE recipient_run_id = ? AND state = ?
             ORDER BY created_order, notification_id
            """,
            (recipient_run_id, str(NotificationState.PENDING)),
        ).fetchall()
    )


def run_is_admitting(run_row: sqlite3.Row) -> bool:
    """Report whether the Run stage still admits executions or owned children.

    Args:
        run_row: Current durable Run row. Shape: ``sqlite3.Row``.

    Returns:
        ``True`` for any stage other than CANCELLING, FINALIZING or TERMINAL;
        ``False`` for those three closed stages. The predicate reads ``stage`` only.

    Example:
        READY ``run-novel7-ch12-export`` returns ``True`` while chapter work may be
        claimed; after its stage becomes FINALIZING, this helper returns ``False``
        so P5 cannot create a replacement execution or child.
    """
    stage = RunStage(str(run_row["stage"]))
    return stage not in {RunStage.CANCELLING, RunStage.FINALIZING, RunStage.TERMINAL}


def ownership_would_cycle(
    connection: sqlite3.Connection, *, owner_run_id: str, owned_run_id: str
) -> bool:
    """Check whether adding owner-to-child would create a directed ownership cycle.

    Args:
        connection: Caller-owned transaction for a consistent closure read. Shape:
            ``sqlite3.Connection``.
        owner_run_id: Proposed parent/owner. Shape: ``str``.
        owned_run_id: Proposed child. Shape: ``str``.

    Returns:
        ``True`` if the child already reaches the proposed owner through LIVE edges;
        ``False`` if the edge preserves a DAG. Shape: ``bool``.

    Example:
        If ``run-novel7-main`` already owns ``run-novel7-ch12-export``, proposing
        the chapter Run as owner of ``run-novel7-main`` returns ``True`` and the
        command refuses the cycle.
    """
    if owner_run_id == owned_run_id:
        return True
    row = connection.execute(
        """
        WITH RECURSIVE descendants(run_id) AS (
            SELECT ?
            UNION
            SELECT o.owned_run_id
              FROM durable_run_ownership AS o
              JOIN descendants AS d ON o.owner_run_id = d.run_id
             WHERE o.state = ?
        )
        SELECT COUNT(*) FROM descendants WHERE run_id = ?
        """,
        (owned_run_id, str(OwnershipState.LIVE), owner_run_id),
    ).fetchone()
    return int(row[0]) > 0


def live_ownership_closure(
    connection: sqlite3.Connection, root_run_id: str
) -> tuple[tuple[str, int], ...]:
    """Return the transitive LIVE ownership scope and each member's depth from its root.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        root_run_id: Run whose owned subtree is being materialized. Shape: ``str``.

    Returns:
        Ordered tuple of ``(run_id, depth)`` pairs including the root at depth 0 and
        reachable LIVE-owned descendants at increasing depth.

    Example:
        With ``run-novel7-main`` owning ``run-novel7-ch12-export`` and that Run
        owning its index child, the closure returns those Runs at depths 0, 1 and 2;
        released ownership edges are omitted.
    """
    rowset = connection.execute(
        """
        WITH RECURSIVE scope(run_id, depth) AS (
            SELECT ?, 0
            UNION
            SELECT o.owned_run_id, s.depth + 1
              FROM durable_run_ownership AS o
              JOIN scope AS s ON o.owner_run_id = s.run_id
             WHERE o.state = ?
        )
        SELECT run_id, MIN(depth) AS depth FROM scope
         GROUP BY run_id
         ORDER BY depth, run_id
        """,
        (root_run_id, str(OwnershipState.LIVE)),
    ).fetchall()
    return tuple((str(row["run_id"]), int(row["depth"])) for row in rowset)


def snapshot_run(connection: sqlite3.Connection, run_id: str):
    """Read and validate the current Run model projection by durable id.

    Args:
        connection: Caller-owned connection. Shape: ``sqlite3.Connection``.
        run_id: Run identity to project. Shape: ``str``.

    Returns:
        Validated ``Run`` value reconstructed from the persisted row and its typed
        enum/JSON fields.

    Raises:
        PreconditionFailed when no such Run exists; row/model invariant failures
        propagate rather than returning a partial projection.

    Example:
        After the chapter export reaches READY, ``snapshot_run(connection,
        "run-novel7-ch12-export")`` returns a Run projection with that id, stage and
        current Attempt fields from the same transaction snapshot.
    """
    return rows.to_run(load_run_row(connection, run_id))
