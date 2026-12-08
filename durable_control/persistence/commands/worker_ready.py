"""``worker_ready``: the T2 transaction that authorises the Handler gate.

READY is a handshake, not a persisted state. The Worker has started, entered its
containment and sent a fenced first heartbeat; this command re-verifies the whole
fence and, only if it commits, may the supervisor open the Handler gate.

Write set: the Attempt's RUNNING stage and start instant, the Group's TRACKING
stage and first LIVE observation, one event, and the activity version.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Mapping

from control_plane.database import ControlDatabase
from durable_control.errors import FenceRejected, PreconditionFailed
from durable_control.model.enums import (
    AttemptStage,
    DesiredStop,
    EventType,
    GroupStage,
    Observation,
    RunStage,
)
from durable_control.model.evidence import ObservationEvidence
from durable_control.persistence import canonical, internals
from durable_control.persistence.commands.base import (
    CommandOutcome,
    record_submission,
    replayed_envelope,
)
from durable_control.persistence.submission import (
    ContentDigest,
    Replay,
    SubmissionIdentity,
    classify_submission,
    require_exact_keys,
    require_int,
    require_str,
)
from durable_control.persistence.internals import WorkerFence
from durable_control.ports import FaultPoints

COMMAND = "worker_ready"


@dataclass(frozen=True, slots=True)
class WorkerReadyResult:
    """Receipt returned when a Worker's first heartbeat is accepted and T2 commits.

    The supervisor can open the Handler gate only after receiving this result. It
    identifies the Attempt and Group whose state changed and records the instant
    used for the Attempt start, event and LIVE observation.

    Attributes:
        attempt_id: Started Attempt, for example ``"attempt-run-novel7-ch12-export-1"``.
        execution_group_id: Group moved to TRACKING, for example
            ``"run-novel7-ch12-export-group-1"``.
        started_at_us: Durable-clock instant committed as the start time, such as
            ``5_000_000``.
        outcome: ``APPLIED`` command receipt with the new activity version; a
            duplicate submission instead returns the replay envelope.

    Example:
        After the chapter export Worker has committed its first heartbeat,
        ``open_worker_ready`` at ``5_000_000`` returns a receipt with
        ``attempt_id="attempt-run-novel7-ch12-export-1"``,
        ``execution_group_id="run-novel7-ch12-export-group-1"`` and
        ``started_at_us=5_000_000``. The supervisor may open the Handler gate only
        after receiving that committed ``APPLIED`` receipt."""

    attempt_id: str
    execution_group_id: str
    started_at_us: int
    outcome: CommandOutcome


def open_worker_ready(
    database: ControlDatabase,
    fence: WorkerFence,
    evidence: ObservationEvidence,
    *,
    now_us: int,
    lease_expires_at_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> WorkerReadyResult:
    """Commit the Worker's T2 startup handshake in its own short transaction.

    The command atomically moves the Attempt from CLAIMED to RUNNING, moves its
    Group from ALLOCATING to TRACKING, stores the first LIVE observation, appends
    ATTEMPT_STARTED, bumps activity, and records the idempotency receipt. The
    supervisor must open the Handler gate only after this call commits. The first
    heartbeat must already be persisted; a startup-timeout winner makes this late
    handshake fail.

    Args:
        database: ControlDatabase that owns the command transaction.
        fence: Exact Run, Attempt, Worker and execution/lease epochs returned for
            this claimed chapter export; its values must still match persisted rows.
        evidence: ObservationEvidence proving that the Worker is inside the
            identified containment, such as ``live_evidence("containment-run-novel7-ch12-export-group-1")``.
        now_us: Injected durable-clock instant for the handshake, for example
            ``5_000_000``.
        lease_expires_at_us: New Attempt lease expiry, later than ``now_us``; for
            example ``35_000_000`` for a 30-second lease.
        faults: Optional fault points checked at each write; normal production flow
            leaves the default ``internals.NO_FAULTS``.

    Returns:
        WorkerReadyResult naming the started Attempt and tracking Group, with
        ``started_at_us=now_us`` and an ``APPLIED`` outcome. The receipt is committed
        with the state changes, so an exact retry decodes the original result and
        does not append a second start event.

    Raises:
        FenceRejected: If the Worker fence is stale, the lease or startup deadline
            has expired, or the Attempt no longer accepts this write.
        PreconditionFailed: If there was no first heartbeat, the Run no longer
            admits execution, or the Group is not an untouched ALLOCATING Group.
        IdempotencyConflict: If the same Attempt/lease identity is resubmitted with
            different fence, evidence, or expiry content.
        ReceiptCorrupted: If an exact retry's stored startup result is malformed.

    Example:
        The test helper ``scenario.ready("run-novel7-ch12-export")`` commits the first
        heartbeat, then calls this command for T2. At ``now_us=5_000_000`` with
        expiry ``35_000_000``, the Attempt becomes RUNNING, its Group TRACKING, and
        the returned receipt names both persisted ids."""
    return internals.commit(
        database,
        lambda connection: worker_ready_participant(
            connection,
            fence,
            evidence,
            now_us=now_us,
            lease_expires_at_us=lease_expires_at_us,
            faults=faults,
        ),
    )


def worker_ready_participant(
    connection: sqlite3.Connection,
    fence: WorkerFence,
    evidence: ObservationEvidence,
    *,
    now_us: int,
    lease_expires_at_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> WorkerReadyResult:
    """Apply the T2 startup handshake in the caller's transaction.

    This participant owns no transaction boundary. It first classifies the
    submission receipt, then validates the complete Worker fence, startup window,
    first heartbeat, Run stage and Group state. On success the Attempt, Group,
    event, activity version and receipt commit or roll back together. READY and the
    startup timeout race for the same CLAIMED Attempt; the loser cannot authorize
    the Handler gate.

    Args:
        connection: SQLite connection in the command's existing transaction.
        fence: Exact WorkerFence returned for the current chapter export Attempt,
            including both execution and lease epochs.
        evidence: Containment evidence for that Worker, such as the LIVE evidence
            for ``"containment-run-novel7-ch12-export-group-1"``.
        now_us: Injected durable-clock instant used for deadline checks and all
            start/event/observation timestamps, for example ``5_000_000``.
        lease_expires_at_us: Absolute renewed lease deadline, for example
            ``35_000_000``.
        faults: Optional write-point fault injector; default is no injected faults.

    Returns:
        WorkerReadyResult identifying the Attempt and Group and carrying the
        committed start instant. An identical receipt replay returns the original
        business result with a replay outcome and performs no writes.

    Raises:
        FenceRejected: If the fence is stale, lease/startup deadline has elapsed,
        or the Attempt ceased to be CLAIMED.
        PreconditionFailed: If first heartbeat is absent, Run is not RUNNING, or
            Group is not ALLOCATING / already has a stop intent.
        IdempotencyConflict: If the same Attempt/lease identity has different
            fence, evidence, or expiry content.
        ReceiptCorrupted: If an exact retry's stored startup result is malformed.

    Example:
        Inside ``open_worker_ready``'s transaction, the chapter export fence and
        LIVE containment evidence pass T2 at ``5_000_000``; the participant returns
        a receipt with ``started_at_us=5_000_000``. If the startup timeout commits
        first, the same call raises ``FenceRejected`` instead."""
    identity = _identity(fence)
    content = ContentDigest.of(_content(fence, evidence, lease_expires_at_us))
    decision = classify_submission(connection, identity, content)
    if isinstance(decision, Replay):
        return _decode_result(
            decision.result_payload, outcome=replayed_envelope(connection, decision)
        )
    run_row, attempt_row = internals.require_worker_fence(
        connection, fence, allowed_stages=frozenset({AttemptStage.CLAIMED})
    )
    _check_startup_window(attempt_row, now_us=now_us)
    if attempt_row["first_heartbeat_at_us"] is None:
        raise PreconditionFailed("READY requires a persisted first Worker heartbeat")
    _check_run_admits_running(run_row)
    group_row = _check_group_ready(connection, fence)
    _mark_attempt_running(
        connection, faults, fence, now_us=now_us, lease_expires_at_us=lease_expires_at_us
    )
    _mark_group_tracking(connection, faults, group_row, evidence, now_us=now_us)
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=f"{fence.attempt_id}:started",
        event_type=EventType.ATTEMPT_STARTED,
        run_id=fence.run_id,
        attempt_id=fence.attempt_id,
        execution_group_id=str(group_row["execution_group_id"]),
        aggregate_version=int(run_row["version"]),
        occurred_at_us=now_us,
        payload={"containment_ref": evidence.containment_ref},
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = WorkerReadyResult(
        attempt_id=fence.attempt_id,
        execution_group_id=str(group_row["execution_group_id"]),
        started_at_us=now_us,
        outcome=CommandOutcome.applied(activity),
    )
    record_submission(
        connection,
        faults,
        identity=identity,
        content=content,
        result_payload=_encode_result(result),
        outcome=result.outcome,
        now_us=now_us,
    )
    return result


@dataclass(frozen=True, slots=True)
class ReadySubmission:
    """Semantic request facts for one Worker startup handshake and its receipt digest.

    The stable idempotency identity is the fence's Attempt id and lease epoch. The
    full fence, evidence and requested lease expiry remain content leaves, so a
    retry with different startup evidence or expiry conflicts instead of silently
    reusing the prior handshake receipt.

    Attributes:
        fence: WorkerFence for the chapter export Attempt, including its Run id,
            worker id and execution/lease epochs.
        evidence: Typed containment observation submitted with the handshake.
        lease_expires_at_us: Absolute durable-clock expiry to store when T2 commits.

    Example:
        The request for ``run-novel7-ch12-export`` includes its current fence, LIVE
        evidence referencing ``containment-run-novel7-ch12-export-group-1``, and
        expiry ``35_000_000``. Changing only the expiry changes content while the
        Attempt id and lease epoch keep the same receipt identity."""

    fence: WorkerFence
    evidence: ObservationEvidence
    lease_expires_at_us: int


#: What a handshake is addressed by, and what makes it *this* handshake.
CONTRACT = canonical.SubmissionContract.of(
    command_kind=COMMAND,
    request_type=ReadySubmission,
    identity_paths=("fence.attempt_id", "fence.lease_epoch"),
    exclusions={},
)


def _identity(fence: WorkerFence) -> SubmissionIdentity:
    """Return the stable idempotency identity for a startup handshake.

    It is keyed by command kind, Attempt id and lease epoch. Therefore retrying the
    same handshake after it committed finds its receipt, while a new Worker lease
    epoch is a distinct submission.

    Args:
        fence: Current WorkerFence; for the example chapter it carries Attempt
            ``"attempt-run-novel7-ch12-export-1"`` and lease epoch 1.

    Returns:
        SubmissionIdentity for ``worker_ready`` and that Attempt/lease pair.

    Example:
        Calling ``_identity(fence)`` for that fence creates the same receipt key on
        every retry in epoch 1; a replacement Worker at epoch 2 gets another key."""
    return SubmissionIdentity.of(COMMAND, fence.attempt_id, fence.lease_epoch)


def _content(
    fence: WorkerFence, evidence: ObservationEvidence, lease_expires_at_us: int
) -> dict[str, object]:
    """Render all startup-handshake facts compared by the receipt digest.

    CONTRACT includes the complete fence, observation evidence and requested
    lease expiry. The receipt identity is checked before fence validation on retry,
    so content must include the submitter identity to prevent a different fence
    from replaying the original business result.

    Args:
        fence: Exact WorkerFence used by the chapter export Worker.
        evidence: The containment evidence submitted with that fence.
        lease_expires_at_us: Requested absolute lease expiry, such as
            ``35_000_000``.

    Returns:
        Canonical JSON-compatible nested mapping with leaves for the fence fields,
        evidence fields and lease expiry. For a retry, every included leaf must
        match the original submission.

    Example:
        T2 at ``5_000_000`` renders the chapter export's fence, its LIVE
        containment evidence, and expiry ``35_000_000``; changing the containment
        reference changes the digest content even though the identity is unchanged."""
    return CONTRACT.content(
        ReadySubmission(
            fence=fence, evidence=evidence, lease_expires_at_us=lease_expires_at_us
        )
    )


def _encode_result(result: WorkerReadyResult) -> dict[str, object]:
    """Encode the accepted business result for durable receipt storage.

    The receipt stores only fields that reconstruct the public result; the outcome
    envelope is rebuilt from receipt metadata during replay.

    Args:
        result: WorkerReadyResult produced by the committed T2 command.

    Returns:
        JSON-compatible mapping with exactly ``attempt_id``,
        ``execution_group_id`` and ``started_at_us``. For the chapter export, the
        mapping records its Attempt id, Group id and ``5_000_000`` start instant.

    Example:
        Encoding the successful chapter export result stores those three fields;
        it does not store evidence that a later containment sample could change."""
    return {
        "attempt_id": result.attempt_id,
        "execution_group_id": result.execution_group_id,
        "started_at_us": result.started_at_us,
    }


def _decode_result(
    payload: Mapping[str, Any], *, outcome: CommandOutcome
) -> WorkerReadyResult:
    """Rebuild the public T2 result from a stored command receipt.

    The observation is intentionally not reconstructed from current Group state:
    the receipt preserves the original handshake result even if later observations
    differ.

    Args:
        payload: Stored result mapping with exactly ``attempt_id``,
            ``execution_group_id`` and integer ``started_at_us``.
        outcome: Envelope for this receipt lookup; on a retry it marks the result as
            replayed at the current activity version.

    Returns:
        WorkerReadyResult with the original Attempt id, Group id and start instant,
        paired with the supplied outcome envelope.

    Raises:
        ReceiptCorrupted: If keys or field values do not match the stored result
            contract.

    Example:
        A receipt payload for the chapter export's Attempt and Group with
        ``started_at_us=5_000_000`` decodes to that same result on retry, while the
        supplied outcome reports replay rather than another applied write."""
    context = f"{COMMAND} receipt"
    require_exact_keys(
        payload,
        expected=frozenset({"attempt_id", "execution_group_id", "started_at_us"}),
        context=context,
    )
    return WorkerReadyResult(
        attempt_id=require_str(payload, "attempt_id", context=context),
        execution_group_id=require_str(payload, "execution_group_id", context=context),
        started_at_us=require_int(payload, "started_at_us", context=context),
        outcome=outcome,
    )


def _check_startup_window(attempt_row: sqlite3.Row, *, now_us: int) -> None:
    """Reject a T2 handshake whose Worker lease or startup window has elapsed.

    The startup deadline bounds time to establish the Handler gate. It is separate
    from the longer execution lease; either expired boundary rejects the handshake.

    Args:
        attempt_row: Persisted CLAIMED Attempt row already checked against the
            Worker fence.
        now_us: Current durable-clock instant, such as ``5_000_000``.

    Returns:
        None when both ``lease_expires_at_us`` and ``startup_deadline_at_us`` are
        strictly later than ``now_us``.

    Raises:
        FenceRejected: If ``now_us`` is at or after either deadline.

    Example:
        A chapter Attempt with lease expiry ``35_000_000`` and startup deadline
        ``15_000_000`` passes at ``10_000_000`` but is rejected at the exact startup
        deadline ``15_000_000``."""
    if now_us >= int(attempt_row["lease_expires_at_us"]):
        raise FenceRejected("lease expired before the ready handshake")
    if now_us >= int(attempt_row["startup_deadline_at_us"]):
        raise FenceRejected("startup deadline reached before the ready handshake")


def _check_run_admits_running(run_row: sqlite3.Row) -> None:
    """Require the owning Run to remain RUNNING before opening the Handler gate.

    This prevents a Worker from starting after accepted cancellation or a terminal
    verdict changed the Run's stage.

    Args:
        run_row: Persisted Run row associated with the fenced Attempt.

    Returns:
        None when the row stage is RUNNING.

    Raises:
        PreconditionFailed: If the Run has left RUNNING, including cancellation or
            accepted-verdict transitions.

    Example:
        If ``run-novel7-ch12-export`` is still RUNNING, its startup proceeds to the
        Group check; if cancellation moved it to CANCELLING first, this check rejects
        the handshake before any T2 write."""
    if RunStage(str(run_row["stage"])) is not RunStage.RUNNING:
        raise PreconditionFailed("run no longer permits an execution to start")


def _check_group_ready(connection: sqlite3.Connection, fence: WorkerFence) -> sqlite3.Row:
    """Require the Attempt's Group to be untouched and ready for first tracking.

    Args:
        connection: SQLite connection in the caller's command transaction.
        fence: WorkerFence whose Attempt determines the owning Group.

    Returns:
        Verified durable Group row in ALLOCATING with no desired-stop intent; the
        caller uses it to write the first TRACKING observation and event.

    Raises:
        PreconditionFailed: If the Group is no longer ALLOCATING or already has a
            stop intent.

    Example:
        For the chapter export Attempt, an ALLOCATING Group with desired_stop NONE
        is returned for the subsequent TRACKING write; a Group already marked to
        stop is rejected without changing it."""
    row = internals.load_group_row_for_attempt(connection, fence.attempt_id)
    if GroupStage(str(row["stage"])) is not GroupStage.ALLOCATING:
        raise PreconditionFailed("execution group is no longer allocating")
    if DesiredStop(str(row["desired_stop"])) is not DesiredStop.NONE:
        raise PreconditionFailed("execution group already carries a stop intent")
    return row


def _mark_attempt_running(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    fence: WorkerFence,
    *,
    now_us: int,
    lease_expires_at_us: int,
) -> None:
    """Persist the Attempt's CLAIMED-to-RUNNING transition under its exact Worker fence.

    The update stores the start instant, first heartbeat instant and renewed lease
    expiry. The conditional update requires the same Attempt id, worker id, lease
    epoch and CLAIMED stage observed earlier in the transaction.

    Args:
        connection: SQLite connection in the caller's transaction.
        faults: Fault injector checked at ``worker_ready.mark_attempt_running``.
        fence: Current WorkerFence for the Attempt being started.
        now_us: Start and heartbeat instant, for example ``5_000_000``.
        lease_expires_at_us: New absolute expiry, for example ``35_000_000``.

    Returns:
        None after exactly one Attempt row is updated.

    Raises:
        FenceRejected: If the fenced conditional update affects no row because the
            Attempt left CLAIMED or its worker/lease identity changed.

    Example:
        T2 changes the chapter export Attempt at epoch 1 to RUNNING with start and
        heartbeat time ``5_000_000`` and expiry ``35_000_000``. If another command
        already moved it out of CLAIMED, this update raises ``FenceRejected``."""
    faults.check(f"{COMMAND}.mark_attempt_running")
    cursor = connection.execute(
        """
        UPDATE durable_attempts
           SET candidacy_version = ?, stage = ?, started_at_us = ?, heartbeat_at_us = ?, lease_expires_at_us = ?
         WHERE attempt_id = ? AND stage = ? AND worker_id = ? AND lease_epoch = ?
        """,
        (
            internals.candidacy_stamp(connection),
            str(AttemptStage.RUNNING),
            now_us,
            now_us,
            lease_expires_at_us,
            fence.attempt_id,
            str(AttemptStage.CLAIMED),
            fence.worker_id,
            fence.lease_epoch,
        ),
    )
    if cursor.rowcount != 1:
        raise FenceRejected("attempt left CLAIMED before the ready handshake committed")


def _mark_group_tracking(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    group_row: sqlite3.Row,
    evidence: ObservationEvidence,
    *,
    now_us: int,
) -> None:
    """Persist the Group's first TRACKING state and LIVE containment observation.

    The Group update, Attempt transition, ATTEMPT_STARTED event, activity bump and
    receipt share one transaction, so no partial handshake can open the Handler
    gate.

    Args:
        connection: SQLite connection in the caller's transaction.
        faults: Fault injector checked at ``worker_ready.mark_group_tracking``.
        group_row: Group row previously verified as ALLOCATING with no stop intent.
        evidence: LIVE observation evidence for the Worker's containment.
        now_us: Tracking and observation timestamp, for example ``5_000_000``.

    Returns:
        None after the Group row has been moved to TRACKING and its evidence/digest
        persisted.

    Raises:
        PreconditionFailed: If the Group is no longer ALLOCATING when the
            conditional update executes.

    Example:
        The chapter export Group stores TRACKING, LIVE, and the supplied evidence
        digest at ``5_000_000``. If a stop command changed its stage first, the
        conditional update affects no row and the T2 transaction rolls back."""
    faults.check(f"{COMMAND}.mark_group_tracking")
    cursor = connection.execute(
        """
        UPDATE durable_execution_groups
           SET candidacy_version = ?, stage = ?, tracking_at_us = ?, observation = ?,
               observation_evidence_json = ?, observation_digest = ?, observed_at_us = ?,
               updated_at_us = ?
         WHERE execution_group_id = ? AND stage = ?
        """,
        (
            internals.candidacy_stamp(connection),
            str(GroupStage.TRACKING),
            now_us,
            str(Observation.LIVE),
            evidence.canonical(),
            evidence.digest(),
            now_us,
            now_us,
            str(group_row["execution_group_id"]),
            str(GroupStage.ALLOCATING),
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("execution group left ALLOCATING before tracking")
