"""``settle_wait``: accept one authenticated answer and re-aggregate the round.

Write set: the member's compare-and-set to RESOLVED, its published result body,
the Barrier re-evaluation, the round's conclusion / winner / result on the waiter
Run, the withdrawal of any members left open by a closed round, one event, and
the activity version.

``settle_wait`` never allocates an Attempt. A settled Barrier is one of several
conditions a later ``claim_run`` re-checks; it is not permission to run.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Mapping

from control_plane.database import ControlDatabase
from durable_control.model.enums import EventType, WaitConclusion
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
from durable_control.persistence.wait_mechanics import RoundOutcome, WaitSubmission
from durable_control.ports import FaultPoints

COMMAND = "settle_wait"


@dataclass(frozen=True, slots=True)
class SettleWaitResult:
    """The round's state after this answer.

    Attributes:
        round_outcome: Barrier state after accepting the answer, including the
            winning Wait, withdrawn siblings, and updated waiter Run version.
        outcome: Applied or replayed receipt envelope with the original activity
            version.

    Example:
        When a HUMAN_APPROVED answer satisfies an ANY Barrier, the result names
        that Wait as winner and lists still-open sibling Waits as withdrawn.
        Replaying the same accepted submission returns the stored outcome while
        the receipt envelope reports replay.
    """

    round_outcome: RoundOutcome
    outcome: CommandOutcome


def open_settle_wait(
    database: ControlDatabase,
    submission: WaitSubmission,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> SettleWaitResult:
    """Run :func:`settle_wait_participant` in its own short transaction.

    Args:
        database: Control database whose transaction owns the entire answer,
            Barrier, Run, event, activity-version, and receipt write set.
        submission: Authenticated answer naming one Wait, legal resolution,
            source, accepted submission id, canonical resolution body, and
            published result body.
        now_us: Caller-supplied persisted-clock instant for all writes.
        faults: Named write-fault port passed to the participant and mechanics.

    Returns:
        ``SettleWaitResult`` containing the resulting round and receipt
        disposition. No Attempt is allocated; later ``claim_run`` still checks
        the settled barrier and other admission predicates.

    Raises:
        PreconditionFailed: If the submitter is unauthorized, the answer is not
            legal for the Wait, or the member is not in the current pending round.
        IdempotencyConflict: If an accepted submission identity is reused with
            different resolution or result content.
        ReceiptCorrupted: If an exact retry's stored settlement result is malformed.

    Example:
        In the chapter-12 alias-approval flow, an accepted HUMAN_APPROVED answer
        changes its Wait to RESOLVED. For an ANY round it can choose the winner
        and withdraw open siblings; the whole state change commits atomically.
    """
    return internals.commit(
        database,
        lambda connection: settle_wait_participant(
            connection, submission, now_us=now_us, faults=faults
        ),
    )


def settle_wait_participant(
    connection: sqlite3.Connection,
    submission: WaitSubmission,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> SettleWaitResult:
    """Accept one answer inside the caller's transaction.

    A child's terminal transaction calls this participant directly, so the
    child's verdict and the parent's Barrier progress commit together.

    Args:
        connection: Caller-owned open transaction. A child terminal command
            calls this participant so child verdict and parent Barrier update
            share one commit.
        submission: Authenticated answer whose source and resolution kind must
            be allowed for the named Wait's kind.
        now_us: Persisted-clock instant for the member, round, event, and receipt.
        faults: Fault port propagated through the answer, aggregation, event,
            activity version, and receipt writes.

    Returns:
        Resulting round outcome and applied/replayed receipt envelope.

    Raises:
        PreconditionFailed: If the submitter is not authorized, the answer is
            illegal for the Wait kind, or the member is not in the current
            pending round.
        IdempotencyConflict: If an accepted submission identity is reused
            with different resolution/result content.
        ReceiptCorrupted: If an exact retry's stored settlement result is malformed.

    Example:
        A child-success submission can settle the parent's CHILD_RUN Wait in
        the same transaction that makes the child terminal. If the parent is in
        an ALL round, it remains pending until the other members also settle.
    """
    identity = _identity(submission)
    content = ContentDigest.of(_content(submission))
    decision = classify_submission(connection, identity, content)
    if isinstance(decision, Replay):
        return _decode_result(
            decision.result_payload, outcome=replayed_envelope(connection, decision)
        )
    round_outcome = wait_mechanics.settle_member(
        connection, faults, command=COMMAND, submission=submission, now_us=now_us
    )
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=f"{submission.wait_id}:settled:{submission.accepted_submission_id}",
        event_type=EventType.RUN_WAIT_SETTLED,
        run_id=round_outcome.waiter_run_id,
        aggregate_version=round_outcome.run_version,
        occurred_at_us=now_us,
        payload={
            "wait_id": submission.wait_id,
            "generation": round_outcome.generation,
            "conclusion": str(round_outcome.conclusion),
        },
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = SettleWaitResult(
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


def _identity(submission: WaitSubmission) -> SubmissionIdentity:
    """Return the stable key this answer was submitted under.

    Args:
        submission: Accepted Wait answer; identity is the Wait id plus accepted
            submission id.

    Returns:
        Stable command identity formed from ``wait_id`` and
        ``accepted_submission_id``; replaying that pair replays one answer to
        one member.

    Example:
        Submitting accepted id ``human:wait-approval-ch12`` for the chapter's
        ``wait-approval-ch12`` member resolves to the same receipt identity on
        every retry.
    """
    return SubmissionIdentity.of(
        COMMAND, submission.wait_id, submission.accepted_submission_id
    )


#: What an answer is addressed by, and what makes it *this* answer.
CONTRACT = canonical.SubmissionContract.of(
    command_kind=COMMAND,
    request_type=WaitSubmission,
    identity_paths=("wait_id", "accepted_submission_id"),
    exclusions={},
)


def _content(submission: WaitSubmission) -> dict[str, object]:
    """Return everything that makes this *this* answer.

    Args:
        submission: Accepted answer whose resolution body, source, and
            published ``ResultBody`` all contribute to content identity.

    Returns:
        Canonical mapping of the contract's semantic content leaves, including
        the full decision body and published result-body kind, storage mode and
        reference. An approval and rejection for the same wait/submission identity
        therefore cannot replay each other even if they concern the same request.

    Example:
        If ``human:wait-approval-ch12`` first submits HUMAN_APPROVED, retrying that
        identity with HUMAN_REJECTED or a different published result ref is an
        idempotency conflict, not a replay.
    """
    return CONTRACT.content(submission)


def _encode_result(result: SettleWaitResult) -> dict[str, object]:
    """Render the business result for storage in the receipt.

    Args:
        result: Result containing the first accepted round outcome; its command
            envelope is stored separately by the receipt machinery.

    Returns:
        Round-outcome JSON mapping with the conclusion, winner, result
        reference, withdrawn Wait ids, Run version, and original
        ``already_answered`` flag.

    Example:
        The receipt encoder stores a winner id for a completed ANY round and a
        null winner for a still-pending ALL round.
    """
    return wait_mechanics.encode_round_outcome(result.round_outcome)


def _decode_result(
    payload: Mapping[str, Any], *, outcome: CommandOutcome
) -> SettleWaitResult:
    """Rebuild the original business result from a receipt.

    Args:
        payload: Previously stored round-outcome mapping, checked by the shared
            strict decoder.
        outcome: Receipt envelope for this invocation, which distinguishes a
            fresh apply from replay and preserves the applied activity version.

    Returns:
        ``SettleWaitResult`` with the first accepted round state and supplied
        receipt envelope. Withdrawn Wait identities are preserved from the
        receipt rather than inferred from the current round.

    Raises:
        ReceiptCorrupted: If the stored body is not exactly this result.

    Example:
        Replaying a successful ANY answer returns the recorded winner and
        withdrawn sibling ids even if the waiter has since opened another round.
    """
    return SettleWaitResult(
        round_outcome=wait_mechanics.decode_round_outcome(
            payload, context=f"{COMMAND} receipt"
        ),
        outcome=outcome,
    )


def round_is_settled(outcome: RoundOutcome) -> bool:
    """Report whether a round reached a definite conclusion.

    Args:
        outcome: Round result returned by the shared settle/withdrawal mechanics.

    Returns:
        ``True`` once the conclusion is anything other than PENDING.
        ``UNSATISFIED`` counts as
        settled: it is a definite outcome handed back for continuation, not a
        failure of the waiter.

    Example:
        A Barrier that cannot meet its acceptance rule returns an UNSATISFIED
        outcome, so this function returns true and the waiter may continue with
        its failure policy.
    """
    return outcome.conclusion is not WaitConclusion.PENDING
