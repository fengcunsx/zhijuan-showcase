"""``cancel_wait_generation``: stop waiting, without cancelling any target.

Write set: every still-OPEN member of the current round, the round's CANCELLED
conclusion and bound result on the waiter Run, one event, and the activity
version.

Only an authorised control path calls this — the owner's cancellation, or the
waiter closing its own round. Withdrawing a Wait says "I am no longer waiting";
it does not touch the target Run, and it never rewrites a member that already
received an answer.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Mapping

from control_plane.database import ControlDatabase
from durable_control.errors import FenceRejected, PreconditionFailed
from durable_control.model.barrier import BarrierConclusion
from durable_control.model.enums import EventType, WaitCancelReason, WaitConclusion
from durable_control.persistence import canonical, internals, wait_mechanics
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
)
from durable_control.persistence.wait_mechanics import RoundOutcome
from durable_control.ports import FaultPoints

COMMAND = "cancel_wait_generation"


@dataclass(frozen=True, slots=True)
class CancelRoundResult:
    """Result of withdrawing one Wait generation.

    ``round_outcome`` describes which OPEN Wait members changed and the resulting
    waiter Run version; ``outcome`` is the command receipt envelope. The receipt's
    disposition is separate from RoundOutcome.already_answered.

    Attributes:
        round_outcome: The generation's CANCELLED conclusion, run version and
            ordered tuple of members withdrawn by this transaction.
        outcome: APPLIED/REPLAYED receipt envelope and activity version.

    Example:
        Withdrawing generation 3 of the chapter approval round returns a CANCELLED
        RoundOutcome; an identical retry returns that same stored round outcome with
        a REPLAYED command envelope."""

    round_outcome: RoundOutcome
    outcome: CommandOutcome


def open_cancel_wait_generation(
    database: ControlDatabase,
    *,
    waiter_run_id: str,
    expected_generation: int,
    reason: WaitCancelReason,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> CancelRoundResult:
    """Withdraw a named Wait generation in a command-owned transaction.

    The receipt, closure of still-OPEN members, Run round conclusion, event and
    activity bump commit atomically. This closes only the wait relationship; it
    does not cancel child target Runs and does not rewrite members already answered.

    Args:
        database: ControlDatabase that owns the wait round and transaction.
        waiter_run_id: Run owning the round, such as
            ``"run-novel7-ch12-export"``.
        expected_generation: Exact generation prepared by the cancellation path;
            for the example chapter round, ``3``.
        reason: Why the round is withdrawn, for example
            ``WaitCancelReason.PARENT_CANCELLED``.
        now_us: Injected persisted-clock instant used for member/Run writes and the
            cancellation event, such as ``5_000_000``.
        faults: Optional named write fault injector; production callers use the
            no-fault default.

    Returns:
        CancelRoundResult with a CANCELLED RoundOutcome listing changed members and
        an APPLIED outcome. Exact replay returns the stored round outcome with a
        REPLAYED receipt and no additional writes.

    Raises:
        FenceRejected: If a newer generation is current than the submitted one.
        PreconditionFailed: If the Run has no round or that round is no longer
            pending.
        IdempotencyConflict: If this Run/generation identity was already submitted
            with a different cancellation reason.
        ReceiptCorrupted: If an exact retry's stored round result is malformed.

    Example:
        ``result = open_cancel_wait_generation(database, waiter_run_id="run-novel7-ch12-export", expected_generation=3, reason=WaitCancelReason.PARENT_CANCELLED, now_us=5_000_000)``
        If generation 3 is pending, it returns its CANCELLED conclusion; if the Run
        has advanced to generation 4, the call refuses to close generation 4."""
    return internals.commit(
        database,
        lambda connection: cancel_wait_generation_participant(
            connection,
            waiter_run_id=waiter_run_id,
            expected_generation=expected_generation,
            reason=reason,
            now_us=now_us,
            faults=faults,
        ),
    )


@dataclass(frozen=True, slots=True)
class WithdrawalSubmission:
    """Semantic request for withdrawing a particular Wait generation.

    Receipt identity is the waiter Run and expected generation; the cancellation
    reason is content. Reusing the same identity with a different reason is an
    idempotency conflict rather than a second withdrawal.

    Attributes:
        waiter_run_id: Run owning the round, e.g. ``"run-novel7-ch12-export"``.
        expected_generation: Exact pending round to close, e.g. ``3``.
        reason: Closed WaitCancelReason describing the withdrawal, such as
            PARENT_CANCELLED.

    Example:
        ``WithdrawalSubmission("run-novel7-ch12-export", 3, WaitCancelReason.PARENT_CANCELLED)``
        identifies this cancellation; a generation-4 withdrawal has a different
        receipt identity."""

    waiter_run_id: str
    expected_generation: int
    reason: WaitCancelReason


#: What a withdrawal is addressed by, and what makes it *this* withdrawal.
CONTRACT = canonical.SubmissionContract.of(
    command_kind=COMMAND,
    request_type=WithdrawalSubmission,
    identity_paths=("waiter_run_id", "expected_generation"),
    exclusions={},
)


def cancel_wait_generation_participant(
    connection: sqlite3.Connection,
    *,
    waiter_run_id: str,
    expected_generation: int,
    reason: WaitCancelReason,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> CancelRoundResult:
    """Withdraw one named Wait round within the caller's transaction.

    The caller owns transaction begin/commit/rollback. The submission receipt is
    checked first; otherwise the participant requires the exact current pending
    generation, closes its still-OPEN members, stores CANCELLED on the waiter Run,
    appends RUN_WAIT_CANCELLED, bumps activity and records the receipt. All changes
    roll back together on a fault. Already answered members remain unchanged and
    target Runs are not cancelled.

    Args:
        connection: SQLite connection in the transaction owned by the caller.
        waiter_run_id: Run owning the Wait round, e.g.
            ``"run-novel7-ch12-export"``.
        expected_generation: Exact submitted pending generation, e.g. ``3``.
        reason: Cancellation reason recorded for open members and the event.
        now_us: Durable-clock instant shared by the updates and event.
        faults: Optional injector for each transactional write point.

    Returns:
        CancelRoundResult containing the CANCELLED round's member ids and updated
        Run version, plus an APPLIED activity envelope. A matching receipt replay
        returns the original round outcome and a REPLAYED envelope without writes.

    Raises:
        FenceRejected: If the current Run generation differs from
            ``expected_generation``.
        PreconditionFailed: If no Wait round exists or its conclusion is already
            settled and immutable.
        IdempotencyConflict: If this Run/generation submission has different
            cancellation-reason content than its receipt.
        ReceiptCorrupted: If the matching receipt does not contain a valid round result.

    Example:
        In the parent's cancellation transaction, call this for
        ``run-novel7-ch12-export`` generation 3 with reason PARENT_CANCELLED. It
        returns the ids of only the still-open approval members; if the parent has
        already suspended into generation 4, it raises FenceRejected instead."""
    submission = WithdrawalSubmission(
        waiter_run_id=waiter_run_id,
        expected_generation=expected_generation,
        reason=reason,
    )
    identity = SubmissionIdentity.of(COMMAND, *CONTRACT.identity_components(submission))
    content = ContentDigest.of(CONTRACT.content(submission))
    decision = classify_submission(connection, identity, content)
    if isinstance(decision, Replay):
        return _decode_result(
            decision.result_payload, outcome=replayed_envelope(connection, decision)
        )
    run_row = internals.load_run_row(connection, waiter_run_id)
    generation = int(run_row["wait_generation"])
    if generation == 0:
        raise PreconditionFailed(f"run {waiter_run_id!r} has no wait round")
    if generation != expected_generation:
        raise FenceRejected(
            f"run {waiter_run_id!r} is on wait generation {generation}, "
            f"not the {expected_generation} this withdrawal names"
        )
    if WaitConclusion(str(run_row["wait_conclusion"])) is not WaitConclusion.PENDING:
        raise PreconditionFailed("a settled round's conclusion is immutable")
    round_outcome = wait_mechanics.close_round(
        connection,
        faults,
        command=COMMAND,
        run_row=run_row,
        generation=generation,
        conclusion=BarrierConclusion(WaitConclusion.CANCELLED, None, ()),
        cancel_reason=reason,
        now_us=now_us,
    )
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=f"{waiter_run_id}:round:{generation}:cancelled",
        event_type=EventType.RUN_WAIT_CANCELLED,
        run_id=waiter_run_id,
        aggregate_version=round_outcome.run_version,
        occurred_at_us=now_us,
        payload={"generation": generation, "reason": str(reason)},
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = CancelRoundResult(
        round_outcome=round_outcome,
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


def _encode_result(result: CancelRoundResult) -> dict[str, object]:
    """Encode the round result fields stored in the cancellation receipt.

    The command envelope is receipt metadata and is rebuilt on replay, so only the
    original RoundOutcome is serialized.

    Args:
        result: CancelRoundResult returned after closing or replaying the round.

    Returns:
        JSON mapping with exactly ``waiter_run_id``, ``generation``,
        ``conclusion``, ``winner_wait_id``, ``result_ref``, ``withdrawn_wait_ids``,
        ``run_version`` and ``already_answered``. The generation-3 chapter
        cancellation stores conclusion CANCELLED, the withdrawn wait id list, and
        its updated Run version.

    Example:
        Encoding a cancelled chapter approval round preserves its member ids and
        CANCELLED conclusion; it does not duplicate the APPLIED/REPLAYED envelope."""
    return wait_mechanics.encode_round_outcome(result.round_outcome)


def _decode_result(
    payload: Mapping[str, Any], *, outcome: CommandOutcome
) -> CancelRoundResult:
    """Rebuild the original round result from a cancellation receipt.

    Args:
        payload: Stored JSON mapping emitted by ``_encode_result`` with all eight
            round-outcome fields.
        outcome: Receipt envelope rebuilt for this invocation, which marks a retry
            as REPLAYED while preserving the applied activity version.

    Returns:
        CancelRoundResult with the original CANCELLED round state and supplied
        command outcome.

    Raises:
        ReceiptCorrupted: If the stored round outcome is missing keys, contains
            unknown keys, or has invalid field types.

    Example:
        A retry of generation 3 decodes the original withdrawn member ids and
        CANCELLED Run version, but attaches a REPLAYED envelope; a receipt lacking
        ``withdrawn_wait_ids`` is rejected as corrupted."""
    return CancelRoundResult(
        round_outcome=wait_mechanics.decode_round_outcome(
            payload, context=f"{COMMAND} receipt"
        ),
        outcome=outcome,
    )
