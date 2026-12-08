"""``expire_retry_arrangement``: end a Run whose recovery window has closed.

Write set: the Run's cleared retry arrangement, its accepted FAILURE verdict and
FINALIZING stage, one event, and the activity version.

An arrangement that can never be claimed must not leave the Run permanently
claimable-looking. The recovery deadline is the last instant a *new* recovery
claim is admitted, so ``now >= deadline`` means the window is closed — and an
arrangement whose earliest claim instant is not before the deadline never had a
window at all.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Mapping

from control_plane.database import ControlDatabase
from durable_control.errors import FenceRejected, PreconditionFailed
from durable_control.model.enums import EventType, RunStage, TerminalReason, Verdict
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
    require_enum,
    require_exact_keys,
    require_str,
)
from durable_control.ports import FaultPoints

COMMAND = "expire_retry_arrangement"


@dataclass(frozen=True, slots=True)
class ExpireRetryResult:
    """Result after a Run's unclaimable retry arrangement expires.

    Attributes:
        run_id: Run whose recovery arrangement was closed.
        verdict: Accepted failure verdict, always ``FAILURE`` for this command.
        run_stage: ``FINALIZING`` until remaining cleanup completes.
        outcome: Applied or replayed receipt metadata and activity version.

    Example:
        Expiring the chapter export's final recovery window returns its Run ID,
        FAILURE, FINALIZING and an applied command outcome; it does not claim the
        Run is already terminal."""

    run_id: str
    verdict: Verdict
    run_stage: RunStage
    outcome: CommandOutcome


def open_expire_retry_arrangement(
    database: ControlDatabase,
    *,
    run_id: str,
    source_attempt_id: str,
    now_us: int,
    result_ref: str | None = None,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ExpireRetryResult:
    """End an unclaimable retry arrangement in a command-owned transaction.

    At the inclusive recovery deadline, this command clears the pending arrangement,
    accepts FAILURE with RETRY_WINDOW_EXPIRED, records the event, activity change
    and receipt atomically. The Run remains FINALIZING until the physical cleanup
    and terminalization gates complete; the retry budget is not incremented for an
    Attempt that was never claimed.

    Args:
        database: ControlDatabase owning the Run and its idempotency receipt.
        run_id: Run whose recovery arrangement reached its terminal deadline.
        source_attempt_id: Exact sealed Attempt that installed the arrangement.
        now_us: Injected durable-clock instant; equality with the recovery deadline
            means the window has closed.
        result_ref: Optional immutable failure result retained on the Run.
        faults: Optional fault injector for the Run update, event, activity and receipt.

    Returns:
        ExpireRetryResult with FAILURE and FINALIZING after first expiry, or the
        original result with REPLAYED outcome on an exact retry.

    Raises:
        PreconditionFailed: If there is no pending arrangement or its deadline is
            still in the future.
        FenceRejected: If a newer source Attempt installed a replacement arrangement.
        IdempotencyConflict: If this Run/source identity is resubmitted with a
            different result reference.
        ReceiptCorrupted: If an exact retry's stored result cannot be decoded.

    Example:
        ``result = open_expire_retry_arrangement(database, run_id="run-novel7-ch12-export", source_attempt_id="attempt-novel7-ch12-export-1", now_us=50_000_000)``
        At a deadline of ``50_000_000`` this returns FAILURE/FINALIZING and clears
        the arrangement; the same request later replays that receipt without another
        version bump."""
    return internals.commit(
        database,
        lambda connection: expire_retry_arrangement_participant(
            connection,
            run_id=run_id,
            source_attempt_id=source_attempt_id,
            now_us=now_us,
            result_ref=result_ref,
            faults=faults,
        ),
    )


@dataclass(frozen=True, slots=True)
class ExpirySubmission:
    """Identity and content used to replay a retry-window expiry safely.

    The Run and source Attempt identify the expiry operation. A changed result
    reference under that identity is different content and cannot reuse the old receipt.

    Attributes:
        run_id: Run carrying the retry arrangement.
        source_attempt_id: Failed Attempt that installed this exact arrangement.
        result_ref: Optional structured failure body bound into the submission content.

    Example:
        Expiring the same source Attempt on ``run-novel7-ch12-export`` replays only
        when the optional failure result reference also matches the first request."""

    run_id: str
    source_attempt_id: str
    result_ref: str | None


#: What an expiry is addressed by, and what makes it *this* expiry.
CONTRACT = canonical.SubmissionContract.of(
    command_kind=COMMAND,
    request_type=ExpirySubmission,
    identity_paths=("run_id", "source_attempt_id"),
    exclusions={},
)


def expire_retry_arrangement_participant(
    connection: sqlite3.Connection,
    *,
    run_id: str,
    source_attempt_id: str,
    now_us: int,
    result_ref: str | None = None,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ExpireRetryResult:
    """Accept FAILURE and close the expired retry arrangement in the caller's transaction.

    It verifies the window and named source Attempt, clears retry fields, moves the
    Run to FINALIZING, appends RUN_RETRY_EXPIRED, bumps activity and writes the
    receipt atomically. The caller owns commit/rollback. The Run's historical retry
    budget is unchanged because no retry Attempt was claimed.

    Args:
        connection: SQLite connection in the caller-owned write transaction.
        run_id: Run whose recovery arrangement is being ended.
        source_attempt_id: Exact source Attempt that installed the arrangement.
        now_us: Current durable-clock instant, which must be at or after the
            recovery deadline.
        result_ref: Optional immutable failure result reference retained on the Run.
        faults: Optional injector for transactional write points.

    Returns:
        ExpireRetryResult with FAILURE/FINALIZING and APPLIED outcome, or the stored
        result with REPLAYED outcome for exact receipt replay.

    Raises:
        PreconditionFailed: If the arrangement is missing, the deadline has not
            arrived, or the Run compare-and-set fails.
        FenceRejected: If a later failure replaced the named source arrangement.
        IdempotencyConflict: If the same Run/source identity carries changed result
            content.
        ReceiptCorrupted: If the matching receipt body is malformed.

    Example:
        At the chapter export Run's deadline, P4 closes the arrangement for source
        Attempt ``attempt-novel7-ch12-export-1``. It records FAILURE and leaves the
        Run FINALIZING; an exact replay returns the original event outcome without
        incrementing the Run version again."""
    submission = ExpirySubmission(
        run_id=run_id, source_attempt_id=source_attempt_id, result_ref=result_ref
    )
    identity = SubmissionIdentity.of(COMMAND, *CONTRACT.identity_components(submission))
    content = ContentDigest.of(CONTRACT.content(submission))
    decision = classify_submission(connection, identity, content)
    if isinstance(decision, Replay):
        return _decode_result(
            decision.result_payload, outcome=replayed_envelope(connection, decision)
        )
    run_row = internals.load_run_row(connection, run_id)
    _check_window_closed(run_row, now_us=now_us)
    _check_named_source(run_row, source_attempt_id)
    version = _accept_failure(
        connection, faults, run_row=run_row, result_ref=result_ref, now_us=now_us
    )
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=f"{run_id}:retry_expired:{version}",
        event_type=EventType.RUN_RETRY_EXPIRED,
        run_id=run_id,
        aggregate_version=version,
        occurred_at_us=now_us,
        payload={"source_attempt_id": str(run_row["retry_source_attempt_id"])},
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = ExpireRetryResult(
        run_id=run_id,
        verdict=Verdict.FAILURE,
        run_stage=RunStage.FINALIZING,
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


def _check_named_source(run_row: sqlite3.Row, source_attempt_id: str) -> None:
    """Ensure the stored arrangement still belongs to the named failed Attempt.

    Args:
        run_row: Current Run row read in the expiry transaction.
        source_attempt_id: Attempt ID the caller observed when scheduling expiry.

    Raises:
        FenceRejected: If a later failure replaced the arrangement with another source.

    Returns:
        ``None`` when the named Attempt still owns the stored retry arrangement.

    Example:
        If ``attempt-ch12-2`` installed a newer arrangement after P4 scanned
        ``attempt-ch12-1``, the stale expiry is fenced out and cannot close the newer window."""
    stored = str(run_row["retry_source_attempt_id"])
    if stored != source_attempt_id:
        raise FenceRejected(
            f"run {run_row['run_id']!r} now holds an arrangement from {stored!r}, "
            f"not {source_attempt_id!r}"
        )


def _encode_result(result: ExpireRetryResult) -> dict[str, object]:
    """Encode the stable business result fields stored in an expiry receipt.

    Args:
        result: Accepted expiry result whose command envelope is stored separately.

    Returns:
        JSON-compatible mapping with ``run_id``, verdict string and Run-stage string.

    Example:
        The receipt for an expired chapter export stores its identity and
        FAILURE/FINALIZING result, not a copy of the activity-version envelope."""
    return {
        "run_id": result.run_id,
        "verdict": str(result.verdict),
        "run_stage": str(result.run_stage),
    }


def _decode_result(
    payload: Mapping[str, Any], *, outcome: CommandOutcome
) -> ExpireRetryResult:
    """Rebuild the original expiry result from a previously stored receipt.

    Args:
        payload: Stored business-result mapping from the first accepted expiry.
        outcome: Current replay envelope with present activity version metadata.

    Returns:
        ``ExpireRetryResult`` restored from the receipt and paired with ``outcome``.

    Raises:
        ReceiptCorrupted: If keys or enum values do not match this command's receipt schema.

    Example:
        Replaying the deadline expiry for ``run-novel7-ch12-export`` restores its
        original FAILURE/FINALIZING values and reports REPLAYED in the new outcome."""
    context = f"{COMMAND} receipt"
    require_exact_keys(
        payload,
        expected=frozenset({"run_id", "verdict", "run_stage"}),
        context=context,
    )
    return ExpireRetryResult(
        run_id=require_str(payload, "run_id", context=context),
        verdict=require_enum(payload, "verdict", enum_type=Verdict, context=context),
        run_stage=require_enum(
            payload, "run_stage", enum_type=RunStage, context=context
        ),
        outcome=outcome,
    )


def _check_window_closed(run_row: sqlite3.Row, *, now_us: int) -> None:
    """Verify an arrangement exists and its recovery deadline has been reached.

    Args:
        run_row: Current Run row containing retry source and recovery deadline.
        now_us: Instant used to evaluate the inclusive expiration boundary.

    Raises:
        PreconditionFailed: If there is no arrangement/deadline or ``now_us`` is before it.

    Returns:
        ``None`` when ``now_us >= recovery_deadline_at_us``.

    Example:
        A deadline of 50,000,000 is still open at 49,999,999; exactly 50,000,000
        closes the window, matching the claim gate's inclusive deadline rule."""
    run_id = str(run_row["run_id"])
    if run_row["retry_source_attempt_id"] is None:
        raise PreconditionFailed(f"run {run_id!r} holds no retry arrangement")
    deadline = run_row["recovery_deadline_at_us"]
    if deadline is None:
        raise PreconditionFailed(
            f"run {run_id!r} has no recovery deadline, so its arrangement cannot expire"
        )
    if now_us < int(deadline):
        raise PreconditionFailed(f"run {run_id!r} is still inside its recovery window")


def _accept_failure(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    run_row: sqlite3.Row,
    result_ref: str | None,
    now_us: int,
) -> int:
    """Clear retry fields and accept the Run's failure verdict using a version CAS.

    The retry allowance remains as historical budget state; expiration does not
    increment retries as if another execution had occurred.

    Args:
        connection: Caller-owned transaction for the Run update.
        faults: Fault injector checked at ``expire_retry_arrangement.accept_failure``.
        run_row: Versioned Run row whose arrangement has just been validated.
        result_ref: Optional result reference, preserving the old one when absent.
        now_us: Failure verdict and update instant.

    Returns:
        Incremented Run version used by the RUN_RETRY_EXPIRED event.

    Raises:
        PreconditionFailed: If the Run version or active-arrangement predicate changed before update.

    Example:
        The chapter export row moves from its current version to the next version,
        records RETRY_WINDOW_EXPIRED and FINALIZING, and clears retry source/deadline;
        the caller uses the returned version in the event."""
    faults.check(f"{COMMAND}.accept_failure")
    version = int(run_row["version"]) + 1
    cursor = connection.execute(
        """
        UPDATE durable_runs
           SET candidacy_version = ?, stage = ?, version = ?, updated_at_us = ?,
               verdict = ?, verdict_at_us = ?, terminal_reason_code = ?,
               result_ref = COALESCE(?, result_ref),
               retry_source_attempt_id = NULL, retry_not_before_at_us = NULL,
               retry_reason_code = NULL, retry_reason_ref = NULL
         WHERE run_id = ? AND version = ? AND verdict IS NULL
           AND retry_source_attempt_id IS NOT NULL
        """,
        (
            internals.candidacy_stamp(connection),
            str(RunStage.FINALIZING),
            version,
            now_us,
            str(Verdict.FAILURE),
            now_us,
            str(TerminalReason.RETRY_WINDOW_EXPIRED),
            result_ref,
            str(run_row["run_id"]),
            int(run_row["version"]),
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("run changed before its arrangement could be ended")
    return version
