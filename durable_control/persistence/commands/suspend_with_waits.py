"""``suspend_with_waits``: the transaction participant of ``seal(SUSPEND)``.

This is not a second way to pause a Run: a suspension *is* a seal, and the seal
and everything the suspension depends on commit together.

Write set: the Attempt sealed with ``SUSPEND``, the accepted checkpoint body and
its reference on both Attempt and Run, the Run's new Wait generation with its
rule and PENDING conclusion, every member of that generation, any child Runs and
their LIVE Ownership edges, the immediate settlement of a member whose child is
already terminal, one event, and the activity version.

A second connection can never observe a half-created child: it either sees the
whole suspension or none of it.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

from control_plane.database import ControlDatabase
from durable_control.errors import PreconditionFailed, ReceiptCorrupted
from durable_control.model.enums import (
    Acceptance,
    EventType,
    JoinMode,
    OutcomeKind,
    RunStage,
    SealReason,
    WaitConclusion,
    Verdict,
    WaitKind,
    WaitResolutionKind,
    WaitSubmissionSource,
)
from durable_control.model.evidence import canonical_json
from durable_control.persistence import canonical, internals, wait_mechanics
from durable_control.persistence.commands import create_run as create_run_command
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
    require_optional_str,
    require_str,
    require_str_tuple,
)
from durable_control.persistence.commands import seal_attempt as commands_seal
from durable_control.persistence.commands.seal_attempt import (
    SealAuthority,
    SealFacts,
    apply_attempt_seal,
    resolve_seal_target,
)
from durable_control.persistence.internals import ResultBody
from durable_control.persistence.terminal_records import terminal_record_body
from durable_control.persistence.wait_mechanics import (
    RoundOutcome,
    WaitSpec,
    WaitSubmission,
)
from durable_control.ports import CheckpointPublisher, FaultPoints

COMMAND = "suspend_with_waits"

_CHILD_RESOLUTION = {
    Verdict.SUCCESS: WaitResolutionKind.CHILD_SUCCESS,
    Verdict.FAILURE: WaitResolutionKind.CHILD_FAILURE,
    Verdict.CANCELLED: WaitResolutionKind.CHILD_CANCELLED,
}


@dataclass(frozen=True, slots=True)
class SuspendRequest:
    """One SUSPEND seal: checkpoint, new Wait generation and any owned children.

    Args:
        authority: SealAuthority proving the executing Attempt may suspend this Run.
        join_mode: ALL or ANY rule stored on the waiter Run for this generation.
        acceptance: Barrier success rule used when child Waits settle.
        waits: Complete immutable member set for the new generation, including
            stable Wait ids, conditions and any child Run targets.
        checkpoint_body: Optional continuation body accepted with the seal and
            published into the application's checkpoint store in the same transaction.
        children: Child Run creation requests for the CHILD_RUN members; each target
            must be unique in this round.
        event_id: Optional stable suspension event id used for replay-safe event writes.

    Example:
        A chapter Agent suspends at turn 12 with an ALL round containing two
        extraction-child Waits and a checkpoint holding its outline/continuation; the
        Wait ids and child Run requests are fixed before commit."""

    authority: SealAuthority
    join_mode: JoinMode
    acceptance: Acceptance
    waits: tuple[WaitSpec, ...]
    checkpoint_body: ResultBody | None = None
    children: tuple[create_run_command.CreateRunRequest, ...] = field(default_factory=tuple)
    event_id: str | None = None


@dataclass(frozen=True, slots=True)
class SuspendResult:
    """The accepted suspension identity, installed round and eager child answer.

    Args:
        attempt_id: Attempt sealed with SUSPEND; it is the submission identity.
        generation: Newly installed Wait generation on the waiter Run.
        checkpoint_ref: Published continuation reference, or None when no checkpoint
            body was submitted.
        created_child_run_ids: Child identities created in request order.
        round_outcome: Immediate round result when a child was already terminal at
            suspension time, otherwise None while members remain open.
        outcome: Applied or replayed command receipt envelope.

    Example:
        If one requested extraction child is already TERMINAL when its Wait is
        installed, the result includes that child id and a round outcome reflecting
        its typed terminal answer; replay returns the stored result without publishing
        the checkpoint again."""

    attempt_id: str
    generation: int
    checkpoint_ref: str | None
    created_child_run_ids: tuple[str, ...]
    round_outcome: RoundOutcome | None
    outcome: CommandOutcome


def open_suspend_with_waits(
    database: ControlDatabase,
    request: SuspendRequest,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
    checkpoint_publisher: CheckpointPublisher | None = None,
) -> SuspendResult:
    """Commit one suspension through the command-owned short transaction.

    Args:
        database: Control database that owns Run, Attempt, Wait, child and receipt rows.
        request: Complete suspension seal, checkpoint, member set and child requests.
        now_us: Injected persisted-clock instant in Unix microseconds.
        faults: Fault injector for named transactional write points.
        checkpoint_publisher: Optional application continuation writer invoked inside
            the command transaction so the checkpoint and its durable reference commit
            together.

    Returns:
        SuspendResult with the installed generation, optional checkpoint reference,
        child Run ids and immediate round outcome if a child was already terminal.

    Raises:
        PreconditionFailed: If the Run/Attempt cannot suspend or the round definition
            is invalid.
        IdempotencyConflict: If the Attempt receipt exists with different suspension
            content.
        ReceiptCorrupted: If an exact retry's stored suspension result is malformed.

    Example:
        The chapter orchestrator submits its SUSPEND seal and two extraction Waits;
        the transaction either commits checkpoint, child Runs, Waits and event together
        or leaves none of them visible."""
    return internals.commit(
        database,
        lambda connection: suspend_with_waits_participant(
            connection,
            request,
            now_us=now_us,
            faults=faults,
            checkpoint_publisher=checkpoint_publisher,
        ),
    )


def suspend_with_waits_participant(
    connection: sqlite3.Connection,
    request: SuspendRequest,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
    checkpoint_publisher: CheckpointPublisher | None = None,
) -> SuspendResult:
    """Apply the suspension write set in a caller-owned transaction.

    No child becomes schedulable and no external/human request becomes visible until
    this transaction commits. A replay returns the original receipt before invoking
    the checkpoint publisher or child-create path again.

    Args:
        connection: Caller-owned write transaction; this participant never commits it.
        request: Complete suspension seal and new generation specification.
        now_us: Injected persisted-clock instant for state, child and event writes.
        faults: Fault injector checked at each named suspension write point.
        checkpoint_publisher: Optional application-store writer participating in the
            same transaction for the continuation reference recorded on Run/Attempt.

    Returns:
        SuspendResult with generation, child ids, checkpoint reference, and any
        eager settlement of a child already terminal at creation time.

    Raises:
        PreconditionFailed: If there are no Waits, child targets repeat, or the
            authority no longer owns the execution position.
        IdempotencyConflict: If the Attempt's stable receipt identity was reused for
            different member/checkpoint/child content.
        ReceiptCorrupted: If an exact retry's stored suspension result is malformed.

    Example:
        If a requested extraction child finished before its parent suspension starts,
        this transaction creates the Wait and settles it from the child's terminal
        record before commit, preventing a lost wakeup."""
    if not request.waits:
        raise PreconditionFailed("a suspension must wait on at least one condition")
    child_targets: set[str] = set()
    for spec in request.waits:
        if spec.kind is not WaitKind.CHILD_RUN or spec.target_run_id is None:
            continue
        if spec.target_run_id in child_targets:
            raise PreconditionFailed(
                f"duplicate CHILD_RUN target in one wait round: {spec.target_run_id!r}"
            )
        child_targets.add(spec.target_run_id)
    identity = _identity(request)
    content = ContentDigest.of(_content(request))
    decision = classify_submission(connection, identity, content)
    if isinstance(decision, Replay):
        return _decode_result(
            decision.result_payload, outcome=replayed_envelope(connection, decision)
        )
    run_row, attempt_row = resolve_seal_target(connection, request.authority)
    child_ids = _create_children(connection, request, now_us=now_us, faults=faults)
    checkpoint_ref = _publish_checkpoint(connection, faults, request, now_us=now_us)
    if checkpoint_publisher is not None and checkpoint_ref is not None:
        _publish_to_application(
            connection, faults, checkpoint_publisher, request, run_row, checkpoint_ref, now_us
        )
    apply_attempt_seal(
        connection,
        faults,
        command=COMMAND,
        attempt_id=str(attempt_row["attempt_id"]),
        facts=SealFacts(
            outcome_kind=OutcomeKind.SUSPEND,
            seal_reason=SealReason.HANDLER_RETURNED,
            checkpoint_ref=checkpoint_ref,
        ),
        now_us=now_us,
    )
    generation = int(run_row["wait_generation"]) + 1
    version = wait_mechanics.open_round(
        connection,
        faults,
        command=COMMAND,
        run_row=run_row,
        generation=generation,
        join_mode=request.join_mode,
        acceptance=request.acceptance,
        now_us=now_us,
        checkpoint_ref=checkpoint_ref,
    )
    for spec in request.waits:
        wait_mechanics.insert_wait(
            connection,
            faults,
            command=COMMAND,
            spec=spec,
            waiter_run_id=str(run_row["run_id"]),
            generation=generation,
            now_us=now_us,
        )
    round_outcome = _settle_already_terminal_children(
        connection, faults, request, now_us=now_us
    )
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=request.event_id or f"{run_row['run_id']}:suspended:{generation}",
        event_type=EventType.RUN_SUSPENDED,
        run_id=str(run_row["run_id"]),
        attempt_id=str(attempt_row["attempt_id"]),
        aggregate_version=version,
        occurred_at_us=now_us,
        payload={
            "generation": generation,
            "join_mode": str(request.join_mode),
            "acceptance": str(request.acceptance),
            "participants": [spec.participant_key for spec in request.waits],
        },
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = SuspendResult(
        attempt_id=str(attempt_row["attempt_id"]),
        generation=generation,
        checkpoint_ref=checkpoint_ref,
        created_child_run_ids=child_ids,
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


CONTRACT = canonical.SubmissionContract.of(
    command_kind=COMMAND,
    request_type=SuspendRequest,
    identity_paths=(("authority.fence.attempt_id", "authority.attempt_id"),),
    exclusions={
        "event_id": "audit identifier; names the record, not the fact",
        "children.*.event_id": "audit identifier of the nested creation",
    },
    omitted_when_default={
        "children.*.policy.remote_stop_window_us": canonical.OmittedDefault(
            default=None,
            reason=(
                "added by schema 7 (Q24 S5); absent for every child that is not "
                "REMOTE_CONFIRMABLE, so a suspension replayed across the upgrade keeps "
                "its version-6 digest"
            ),
        ),
    },
)


def _identity(request: SuspendRequest) -> SubmissionIdentity:
    """Build the stable submission key for this suspension.

    The Attempt id is sufficient because an Attempt seals at most once. Generation is
    excluded because it is derived from mutable Run state and would make an uncertain
    retry point at a different round.

    Args:
        request: Suspension whose SealAuthority identifies the Attempt.

    Returns:
        SubmissionIdentity in the ``suspend_with_waits`` command namespace, keyed by
        the stable Attempt id.

    Example:
        Retrying the SUSPEND seal for ``attempt-novel7-ch12-1`` finds the same receipt
        even if the waiter Run has since advanced beyond its first Wait generation."""
    return SubmissionIdentity.of(COMMAND, *CONTRACT.identity_components(request))


def _content(request: SuspendRequest) -> dict[str, object]:
    """Return every semantic field that makes this suspension submission unique.

    Child requests are included in full, not only by child Run id, because receipt
    classification occurs before nested child creation; changing a prompt or binding
    must conflict instead of replaying the first child silently.

    Args:
        request: Complete suspension command body.

    Returns:
        Canonical digest input containing the seal authority, round rule, Wait specs,
        checkpoint body, child creation content and event identity.

    Example:
        Reusing an Attempt id with the same two Wait ids but a different extraction
        child prompt produces a different digest and raises IdempotencyConflict."""
    return CONTRACT.content(request)


def _encode_result(result: SuspendResult) -> dict[str, object]:
    """Encode the accepted suspension result for immutable receipt replay.

    Args:
        result: First accepted suspension result, including child identities and any
            eager round outcome.

    Returns:
        JSON-compatible mapping containing Attempt id, generation, checkpoint ref,
        created child Run ids, optional RoundOutcome and applied activity version data.

    Example:
        A suspension that creates ``run-extract-12-a`` and ``run-extract-12-b`` stores
        those ids in request order so replay can return them without re-creating children."""
    round_outcome = result.round_outcome
    return {
        "attempt_id": result.attempt_id,
        "generation": result.generation,
        "checkpoint_ref": result.checkpoint_ref,
        "created_child_run_ids": list(result.created_child_run_ids),
        "round_outcome": (
            None
            if round_outcome is None
            else wait_mechanics.encode_round_outcome(round_outcome)
        ),
    }


def _decode_result(
    payload: Mapping[str, Any], *, outcome: CommandOutcome
) -> SuspendResult:
    """Rebuild the accepted suspension result from a stored receipt.

    Args:
        payload: Previously stored JSON result body.
        outcome: Envelope for this call, marked applied or replayed independently of
            whether the round had been answered before.

    Returns:
        Original SuspendResult including the first generation, child ids, checkpoint
        reference and optional immediate RoundOutcome.

    Raises:
        ReceiptCorrupted: If the receipt has missing, unknown or malformed fields.

    Example:
        Replaying after a requested child has since completed still returns the
        original stored suspension result, not a new eager-settlement result."""
    context = f"{COMMAND} receipt"
    require_exact_keys(
        payload,
        expected=frozenset(
            {
                "attempt_id",
                "generation",
                "checkpoint_ref",
                "created_child_run_ids",
                "round_outcome",
            }
        ),
        context=context,
    )
    raw_round = payload["round_outcome"]
    if raw_round is not None and not isinstance(raw_round, dict):
        raise ReceiptCorrupted(
            f"{context} field 'round_outcome' is "
            f"{type(raw_round).__name__}, expected an object or null"
        )
    return SuspendResult(
        attempt_id=require_str(payload, "attempt_id", context=context),
        generation=require_int(payload, "generation", context=context),
        checkpoint_ref=require_optional_str(payload, "checkpoint_ref", context=context),
        created_child_run_ids=require_str_tuple(
            payload, "created_child_run_ids", context=context
        ),
        round_outcome=(
            None
            if raw_round is None
            else wait_mechanics.decode_round_outcome(raw_round, context=context)
        ),
        outcome=outcome,
    )


def _create_children(
    connection: sqlite3.Connection,
    request: SuspendRequest,
    *,
    now_us: int,
    faults: FaultPoints,
) -> tuple[str, ...]:
    """Create child Runs and LIVE ownership edges before their Wait references.

    Args:
        connection: Same transaction that seals the parent and opens its Wait round.
        request: Suspension containing child Run creation requests.
        now_us: Persisted-clock creation instant shared with the parent suspension.
        faults: Fault injector passed to each nested create-run participant.

    Returns:
        Created child Run ids in request order, including a child whose request
        replays an existing identical creation receipt.

    Example:
        The chapter's two extraction-child Runs and LIVE owner edges are inserted
        before CHILD_RUN Wait rows, satisfying their target foreign keys atomically."""
    return tuple(
        create_run_command.create_run_participant(
            connection, child, now_us=now_us, faults=faults
        ).run_id
        for child in request.children
    )


def _publish_checkpoint(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: SuspendRequest,
    *,
    now_us: int,
) -> str | None:
    """Publish the accepted checkpoint body and return its durable reference.

    Args:
        connection: Suspension transaction used by the checkpoint publisher.
        faults: Fault injector checked at ``suspend_with_waits.publish_result``.
        request: Suspension whose optional checkpoint body is being stored.
        now_us: Persisted-clock publication instant.

    Returns:
        New immutable checkpoint/result reference, or None when no body was supplied.

    Example:
        A chapter continuation body is canonicalized and stored before Run/Attempt
        rows are updated to cite the returned reference; a missing body returns None."""
    if request.checkpoint_body is None:
        return None
    return internals.publish_result(
        connection, faults, command=COMMAND, body=request.checkpoint_body, now_us=now_us
    )


def _publish_to_application(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    publisher: CheckpointPublisher,
    request: SuspendRequest,
    run_row: sqlite3.Row,
    checkpoint_ref: str,
    now_us: int,
) -> None:
    """Write the accepted checkpoint into the application's continuation store.

    Args:
        connection: Same transaction as the durable suspension rows.
        faults: Fault injector checked at ``suspend_with_waits.publish_checkpoint``.
        publisher: Application-layer checkpoint writer; it receives ownership and
            session metadata for the suspended Run.
        request: Suspension carrying the checkpoint body.
        run_row: Parent Run row supplying session, root and owner identities.
        checkpoint_ref: Reference already allocated for this immutable checkpoint.

    Returns:
        None after the publisher records the continuation in the caller transaction.

    Example:
        The checkpoint reference for ``run-novel7-ch12`` is associated with its
        session/root/parent identity; a transaction failure rolls back the durable
        suspension rather than leaving a pointer to an uncommitted checkpoint."""
    body = request.checkpoint_body
    assert body is not None
    faults.check(f"{COMMAND}.publish_checkpoint")
    from durable_control.ports import WorkerCheckpointPublisher
    import functools
    publish = publisher.publish_checkpoint
    if isinstance(publisher, WorkerCheckpointPublisher) and isinstance(request.authority, commands_seal.WorkerAuthority):
        publish = functools.partial(publisher.publish_worker_checkpoint,
            fence_json=canonical_json(asdict(request.authority.fence)), now_us=now_us)
    publish(
        connection,
        session_id=str(run_row["session_id"]),
        run_id=str(run_row["run_id"]),
        root_run_id=str(run_row["root_run_id"]),
        parent_run_id=run_row["created_by_run_id"],
        checkpoint_ref=checkpoint_ref,
        checkpoint_json=body.payload_json or "{}",
    )


def _settle_already_terminal_children(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: SuspendRequest,
    *,
    now_us: int,
) -> RoundOutcome | None:
    """Settle child Waits whose target Run was already terminal at suspension time.

    The child can finish before the Wait is created. Reading its terminal verdict and
    settling the new member in this same transaction makes both commit orders
    converge and prevents a parent from waiting forever for a notification that was
    already published.

    Args:
        connection: Caller-owned suspension transaction containing the new round.
        faults: Fault injector passed to the shared member-settlement mechanics.
        request: Suspension with child Wait specs to inspect.
        now_us: Persisted-clock instant for any immediate settlement.

    Returns:
        RoundOutcome for the last already-terminal child settled, or None if all
        child targets remain non-terminal (or the round has no child Waits).

    Example:
        If ``run-extract-12-a`` is already TERMINAL/SUCCESS when its parent Wait is
        inserted, the helper stores CHILD_SUCCESS before commit; if the sibling is
        still running, the ALL round remains pending."""
    outcome: RoundOutcome | None = None
    for spec in request.waits:
        if spec.kind is not WaitKind.CHILD_RUN or spec.target_run_id is None:
            continue
        target = internals.load_run_row(connection, spec.target_run_id)
        if RunStage(str(target["stage"])) is not RunStage.TERMINAL:
            continue
        verdict = Verdict(str(target["verdict"]))
        outcome = wait_mechanics.settle_member(
            connection,
            faults,
            command=COMMAND,
            submission=WaitSubmission(
                wait_id=spec.wait_id,
                resolution_kind=_CHILD_RESOLUTION[verdict],
                resolution_json=canonical_json({"verdict": str(verdict)}),
                submission_source=WaitSubmissionSource.CHILD_TERMINAL,
                accepted_submission_id=f"{spec.target_run_id}:terminal:{spec.wait_id}",
                result_body=terminal_record_body(target),
            ),
            now_us=now_us,
        )
    return outcome
