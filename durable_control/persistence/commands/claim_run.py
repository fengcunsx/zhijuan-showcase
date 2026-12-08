"""``claim_run``: the only way any execution of any Run is ever created.

Initial execution, ordinary continuation, startup recovery, failure retry and
orphan replacement all enter here. No error path may construct a replacement
Attempt directly, which is what keeps "one execution position per Run" true.

Write set: the Run's execution epoch, current Attempt pointer and stage; the new
Attempt; its Execution Group; the consumed retry budget and cleared arrangement
for a recovery retry; two events; and the activity version.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Mapping

from control_plane.database import ControlDatabase
from durable_control.errors import PreconditionFailed
from durable_control.model.enums import (
    AttemptStage,
    BackendKind,
    CancellationState,
    DesiredStop,
    EventType,
    ExecutionReason,
    GroupStage,
    Observation,
    OutcomeKind,
    ReconciliationReason,
    ReconciliationState,
    RunStage,
    SealReason,
)
from durable_control.model.evidence import digest_of
from durable_control.model.recovery import RetryPermitted, RetryRefused, decide_recovery
from durable_control.persistence import canonical, internals, rows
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
from durable_control.ports import FaultPoints

COMMAND = "claim_run"


@dataclass(frozen=True, slots=True)
class ClaimRunRequest:
    """Everything the claim transaction fixes about one new execution.

    Attributes:
        run_id: READY durable Run being claimed, such as the persisted chapter
            extraction Run ``run-novel7-ch12``.
        attempt_id: Stable identity for this claim submission; reused only when
            retrying the identical command after an uncertain caller outcome.
        execution_group_id: New containment group that owns the physical worker
            process launched for this attempt.
        execution_reason: Why this execution starts, e.g. ``ExecutionReason.INITIAL``
            for a chapter's first attempt or a recovery reason for its retry.
        execution_basis_json: Canonical evidence/decision body explaining the
            claim; its digest is persisted with the attempt.
        worker_id: Worker identity assigned to execute the attempt.
        lease_expires_at_us: Persisted lease expiry, in Unix microseconds.
        startup_deadline_at_us: Persisted deadline for the worker to report ready.
        host_instance_id: Host process instance that owns this claim.
        backend_kind: Physical containment backend selected for the worker.
        containment_ref: Backend-specific identity used to inspect/stop the group.
        lease_epoch: Fencing epoch for the worker lease; defaults to the initial
            epoch 1.
        slot_id: Optional host slot identity; None for an unbounded/test worker.
        slot_generation: Generation of the selected slot, used to reject stale
            releases; defaults to 0 when no slot is bound.
        event_id_prefix: Optional stable prefix for the claim's event identities.

    Example:
        In the chapter extraction flow, claiming ``run-novel7-ch12`` binds its
        first Attempt to a new execution Group and Worker. If the caller retries
        after losing the response, it resubmits the same ``attempt_id`` and
        execution basis so the receipt is replayed rather than creating a second
        execution.
    """

    run_id: str
    attempt_id: str
    execution_group_id: str
    execution_reason: ExecutionReason
    execution_basis_json: str
    worker_id: str
    lease_expires_at_us: int
    startup_deadline_at_us: int
    host_instance_id: str
    backend_kind: BackendKind
    containment_ref: str
    lease_epoch: int = 1
    slot_id: str | None = None
    slot_generation: int = 0
    event_id_prefix: str | None = None


@dataclass(frozen=True, slots=True)
class ClaimRunResult:
    """Identity and ordering of the execution this claim created.

    Attributes:
        attempt_id: Attempt identity created by this accepted claim.
        execution_group_id: Containment group identity created alongside it.
        run_execution_epoch: Run fencing epoch after the claim's compare-and-set.
        attempt_number: One-based attempt number for this Run.
        retry_ordinal: Recovery retry ordinal, or None when this is not a retry.
        outcome: Applied or replayed receipt envelope for the claim submission.

    Example:
        The first accepted claim for ``run-novel7-ch12`` returns
        ``attempt_number=1``, ``run_execution_epoch=1`` and
        ``retry_ordinal=None``. Replaying that request preserves its Attempt and
        Group ids and changes only the outcome envelope to REPLAYED.
    """

    attempt_id: str
    execution_group_id: str
    run_execution_epoch: int
    attempt_number: int
    retry_ordinal: int | None
    outcome: CommandOutcome


def open_claim_run(
    database: ControlDatabase,
    request: ClaimRunRequest,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ClaimRunResult:
    """Run :func:`claim_run_participant` in its own short transaction.

    Args:
        database: Durable-control database whose transaction will own the claim.
        request: Complete execution identity, worker lease, containment and
            evidence request; all are committed together.
        now_us: Caller-supplied persisted-clock instant in Unix microseconds.
        faults: Fault-point injector for deterministic transaction-boundary
            failure tests; production uses the no-fault implementation.

    Returns:
        ClaimRunResult with the request's Attempt and Group ids, assigned execution
        epoch and attempt number, optional retry ordinal, and APPLIED or REPLAYED
        outcome.

    Raises:
        IdempotencyConflict: If the same attempt id was accepted with different
            execution content.
        PreconditionFailed: If the Run is not claimable or its recovery gate refuses
            the attempt.
        ReceiptCorrupted: If an exact retry's stored result cannot be decoded.

    Example:
        P5 admission submits the chapter Run's ClaimRunRequest here. On its first
        accepted claim the receipt reports attempt number 1 and epoch 1, while the
        transaction commits the CLAIMED Attempt, ALLOCATING Group, Run pointer,
        and creation events before the host starts physical allocation.
    """
    return internals.commit(
        database,
        lambda connection: claim_run_participant(
            connection, request, now_us=now_us, faults=faults
        ),
    )


def claim_run_participant(
    connection: sqlite3.Connection,
    request: ClaimRunRequest,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ClaimRunResult:
    """Create one execution inside the caller's transaction.

    Two connections may race here; at most one wins, because the winner moves the
    Run out of READY and takes the current-Attempt pointer in the same transaction.
    The loser writes nothing at all: no Attempt, no Group, no consumed budget, no
    event.

    Args:
        connection: Caller-owned write transaction; this participant never
            commits or rolls back it.
        request: Claim identity and execution metadata to persist, including the
            stable attempt ID used for idempotency.
        now_us: Persisted-clock instant. A retry is refused once its recovery
            deadline is reached; its retry-not-before instant must already be due.
        faults: Fault-point injector used at each named write boundary.

    Returns:
        New execution identity, or the previously recorded identity and replay
        envelope for an identical ``attempt_id`` submission.

    Raises:
        IdempotencyConflict: If the attempt id was accepted with different
            content.
        PreconditionFailed: If the Run is not claimable, an old execution has not
            been released, or the recovery gate does not admit this claim.
        ReceiptCorrupted: If an exact retry's stored claim result is malformed.

    Example:
        If two P5 admission transactions race for READY ``run-novel7-ch12``, the
        winner creates one CLAIMED Attempt and ALLOCATING Group and changes the Run
        to RUNNING. The loser gets PreconditionFailed and adds no rows or events.
    """
    identity = _identity(request)
    content = ContentDigest.of(_content(request))
    decision = classify_submission(connection, identity, content)
    if isinstance(decision, Replay):
        return _decode_result(
            decision.result_payload, outcome=replayed_envelope(connection, decision)
        )
    run_row = internals.load_run_row(connection, request.run_id)
    _check_execution_position(connection, run_row)
    retry_ordinal = _check_recovery_gate(connection, run_row, request, now_us=now_us)
    epoch = int(run_row["execution_epoch"]) + 1
    attempt_number = _next_attempt_number(connection, request.run_id)
    _insert_attempt(
        connection,
        faults,
        request,
        epoch=epoch,
        attempt_number=attempt_number,
        retry_ordinal=retry_ordinal,
        source_attempt_id=(
            None if retry_ordinal is None else str(run_row["retry_source_attempt_id"])
        ),
        now_us=now_us,
    )
    _insert_group(connection, faults, request, now_us=now_us)
    version = _bind_run_to_attempt(
        connection,
        faults,
        request,
        run_row=run_row,
        epoch=epoch,
        consumes_budget=retry_ordinal is not None,
        now_us=now_us,
    )
    _append_claim_events(connection, faults, request, version=version, now_us=now_us)
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = ClaimRunResult(
        attempt_id=request.attempt_id,
        execution_group_id=request.execution_group_id,
        run_execution_epoch=epoch,
        attempt_number=attempt_number,
        retry_ordinal=retry_ordinal,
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


def _identity(request: ClaimRunRequest) -> SubmissionIdentity:
    """Return the stable key this claim was submitted under.

    The Attempt id is supplied by the caller and never derived from current
    state, so the same claim can be retried after the execution it created has
    been sealed, finalized and replaced.

    Args:
        request: Claim payload whose caller-supplied attempt identity is the
            idempotency key.

    Returns:
        Submission identity in the ``claim_run`` command namespace, keyed by
        ``request.attempt_id``.

    Example:
        A repeated request with ``attempt_id="attempt-run-novel7-ch12-1"`` is
        classified against the same stored claim receipt even after that Run
        has advanced to a later attempt.
    """
    return SubmissionIdentity.of(COMMAND, request.attempt_id)


#: What a claim is addressed by, and what makes it *this* claim.
CONTRACT = canonical.SubmissionContract.of(
    command_kind=COMMAND,
    request_type=ClaimRunRequest,
    identity_paths=("attempt_id",),
    exclusions={
        "event_id_prefix": "audit identifiers; name the records, not the facts"
    },
)


def _content(request: ClaimRunRequest) -> dict[str, object]:
    """Return everything that makes this *this* claim.

    Args:
        request: All immutable claim fields whose digest must match when the
            same attempt id is resubmitted.

    Returns:
        Canonical mapping of the request's content fields, including its execution
        basis, worker, host, Group, containment, lease and slot identity. The
        audit-only ``event_id_prefix`` is excluded by CONTRACT.

    Example:
        Reusing an attempt id with a different ``worker_id`` changes the digest
        and is rejected as an idempotency conflict instead of rebinding the
        existing Attempt.
    """
    return CONTRACT.content(request)


def _encode_result(result: ClaimRunResult) -> dict[str, object]:
    """Render the business result for storage in the receipt.

    Args:
        result: Accepted claim result whose exact identity and retry ordinal must
            survive a later receipt replay.

    Returns:
        JSON-compatible mapping with exactly ``attempt_id``,
        ``execution_group_id``, ``run_execution_epoch``, ``attempt_number`` and
        ``retry_ordinal``. The outcome envelope is stored separately.

    Example:
        The chapter Run's first retry stores
        ``{"attempt_id": "attempt-run-novel7-ch12-2", "execution_group_id": "group-run-novel7-ch12-2", "run_execution_epoch": 2, "attempt_number": 2, "retry_ordinal": 1}``.
        A replay keeps ordinal 1 even after another retry arrangement is recorded.
    """
    return {
        "attempt_id": result.attempt_id,
        "execution_group_id": result.execution_group_id,
        "run_execution_epoch": result.run_execution_epoch,
        "attempt_number": result.attempt_number,
        "retry_ordinal": result.retry_ordinal,
    }


def _decode_result(
    payload: Mapping[str, Any], *, outcome: CommandOutcome
) -> ClaimRunResult:
    """Rebuild the original business result from a receipt.

    Args:
        payload: Receipt mapping with exactly the five fields written by
            :func:`_encode_result`, including a nullable ``retry_ordinal``.
        outcome: Applied/replayed envelope built for the current call.

    Returns:
        Original ClaimRunResult identity, including the retry ordinal
        it consumed, which the Attempt row may no longer carry once the Run has
        moved on.

    Raises:
        ReceiptCorrupted: If the stored body is not exactly this result.

    Example:
        Replaying the first-retry receipt above rebuilds attempt number 2,
        execution epoch 2 and retry ordinal 1 even if the Run has since recorded
        another retry.
    """
    context = f"{COMMAND} receipt"
    require_exact_keys(
        payload,
        expected=frozenset(
            {
                "attempt_id",
                "execution_group_id",
                "run_execution_epoch",
                "attempt_number",
                "retry_ordinal",
            }
        ),
        context=context,
    )
    ordinal = payload["retry_ordinal"]
    return ClaimRunResult(
        attempt_id=require_str(payload, "attempt_id", context=context),
        execution_group_id=require_str(payload, "execution_group_id", context=context),
        run_execution_epoch=require_int(payload, "run_execution_epoch", context=context),
        attempt_number=require_int(payload, "attempt_number", context=context),
        retry_ordinal=(
            None
            if ordinal is None
            else require_int(payload, "retry_ordinal", context=context)
        ),
        outcome=outcome,
    )


def _check_execution_position(connection: sqlite3.Connection, run_row: sqlite3.Row) -> None:
    """Verify the Run is READY with every previous execution fully released.

    Args:
        connection: Caller-owned write transaction used to inspect the Run's
            current execution position and cancellation membership.
        run_row: Run snapshot loaded inside that transaction for the claim CAS.

    Raises:
        PreconditionFailed: If the Run is not READY, still holds a current
        Attempt, has an unfinalized Attempt or an unreaped Group, or is
        controlled by an active cancellation.

    Returns:
        None when the Run is READY and no current, unfinalized, unreaped, or
        actively cancelled execution still owns its position.

    Example:
        A READY chapter Run whose prior Attempt is sealed but whose Execution
        Group is not REAPED is refused; a new Attempt cannot overlap that group.
    """
    run_id = str(run_row["run_id"])
    if RunStage(str(run_row["stage"])) is not RunStage.READY:
        raise PreconditionFailed(f"run {run_id!r} is not READY")
    if run_row["current_attempt_id"] is not None:
        raise PreconditionFailed(f"run {run_id!r} still holds an execution position")
    if internals.count_unfinalized_attempts(connection, run_id):
        raise PreconditionFailed(f"run {run_id!r} has an unfinalized attempt")
    if internals.count_unreaped_groups(connection, run_id):
        raise PreconditionFailed(f"run {run_id!r} has an unreaped execution group")
    active = connection.execute(
        """
        SELECT COUNT(*) FROM durable_cancellation_members
         WHERE run_id = ? AND state = ?
        """,
        (run_id, str(CancellationState.ACTIVE)),
    ).fetchone()
    if int(active[0]):
        raise PreconditionFailed(f"run {run_id!r} is under an active cancellation")


def _check_recovery_gate(
    connection: sqlite3.Connection,
    run_row: sqlite3.Row,
    request: ClaimRunRequest,
    *,
    now_us: int,
) -> int | None:
    """Verify the recovery conditions and return the retry ordinal to record.

    Boundary semantics are exact: ``now >= retry_not_before`` may claim, because
    not-before is an earliest instant and not an expiry; ``now >= recovery
    deadline`` may not, because the deadline is the last instant a *new* recovery
    claim is admitted.

    Args:
        connection: Caller-owned claim transaction for reading the recovery
            arrangement, source Attempt and reconciliation rows.
        run_row: Persisted Run row carrying retry source, not-before, deadline,
            budget and immutable recovery policy.
        request: Claim request whose execution reason must match the presence of
            a pending recovery arrangement.
        now_us: Injected persisted-clock instant in Unix microseconds.

    Returns:
        Next retry ordinal to persist, or None for an initial execution or
        an ordinary continuation.

    Raises:
        PreconditionFailed: If a pending arrangement is bypassed, is not yet
            claimable, or has passed its recovery deadline; if the source Attempt's
            re-evaluated decision refuses retry (including exhausted budget); or if
            an open reconciliation blocks automatic recovery.

    Example:
        A retry with ``retry_not_before_at_us=40`` is admitted at ``now_us=40``;
        one with ``recovery_deadline_at_us=90`` is refused at ``now_us=90``.
    """
    run_id = str(run_row["run_id"])
    has_arrangement = run_row["retry_source_attempt_id"] is not None
    if request.execution_reason is not ExecutionReason.RECOVERY_RETRY:
        if has_arrangement:
            raise PreconditionFailed(
                f"run {run_id!r} holds a pending retry; only a recovery claim may take it"
            )
        return None
    if not has_arrangement:
        raise PreconditionFailed(f"run {run_id!r} has no pending retry arrangement")
    if now_us < int(run_row["retry_not_before_at_us"]):
        raise PreconditionFailed(f"run {run_id!r} is still backing off")
    deadline = run_row["recovery_deadline_at_us"]
    if deadline is not None and now_us >= int(deadline):
        raise PreconditionFailed(f"run {run_id!r} is past its recovery deadline")
    _redecide_from_source(connection, run_row)
    used = int(run_row["retry_budget_used"])
    open_effects = connection.execute(
        "SELECT COUNT(*) FROM durable_reconciliations WHERE run_id = ? AND state = ?",
        (run_id, str(ReconciliationState.OPEN)),
    ).fetchone()
    if int(open_effects[0]):
        raise PreconditionFailed(
            f"run {run_id!r} has an open reconciliation; automatic recovery is blocked"
        )
    return used + 1


def _redecide_from_source(connection: sqlite3.Connection, run_row: sqlite3.Row) -> None:
    """Re-make the recovery decision the arrangement was recorded under.

    Core model 13.4 requires a recovery claim to find the safety constraint
    "still holding". The contract snapshot and policy are immutable, so this
    re-decision agrees with the seal's unless durable state was corrupted or the
    retry budget has since been spent. It uses the same recovery function over the
    same persisted fields as the seal decision.

    Args:
        connection: Caller-owned claim transaction used to reload the source
            Attempt and its reconciliation evidence.
        run_row: Run row holding the pending retry arrangement and immutable
            recovery-policy snapshot.

    Raises:
        PreconditionFailed: If the source Attempt is missing or not sealed, or the
            decision no longer permits a retry.

    Returns:
        None when the original source outcome still permits a retry under the
        recorded policy; raises instead if the source is absent, unsealed or
        now refuses recovery.

    Example:
        Before claiming retry ordinal 2, the command replays the recovery
        decision from the sealed source Attempt rather than trusting only the
        Run's pending-retry columns.
    """
    source_id = str(run_row["retry_source_attempt_id"])
    source = internals.load_attempt_row(connection, source_id)
    if source["seal_reason"] is None or source["outcome_kind"] is None:
        raise PreconditionFailed(f"retry source {source_id!r} carries no sealed outcome")
    decision = decide_recovery(
        rows.recovery_inputs(
            run_row,
            outcome_kind=OutcomeKind(str(source["outcome_kind"])),
            seal_reason=SealReason(str(source["seal_reason"])),
            handler_reported_uncertain_effect=_handler_reported_uncertain_effect(
                connection, source
            ),
            attempt_started_at_us=source["started_at_us"],
            not_before_at_us=int(run_row["retry_not_before_at_us"]),
        )
    )
    if isinstance(decision, RetryRefused):
        raise PreconditionFailed(
            f"run {run_row['run_id']!r} may no longer be retried: {decision.refusal}"
        )
    if not isinstance(decision, RetryPermitted):
        raise PreconditionFailed(f"run {run_row['run_id']!r} holds an arrangement for a non-retry")


def _handler_reported_uncertain_effect(
    connection: sqlite3.Connection, source: sqlite3.Row
) -> bool:
    """Rebuild, from persisted rows only, whether the source seal reported an uncertain effect.

    The seal that recorded the arrangement decided with the Handler's report in
    hand; a claim has only the database. The report is the source Attempt's own
    ``UNSAFE_EFFECT_UNKNOWN`` obligation on a Handler-returned FAILURE in any
    reconciliation state: resolving that fact later does not undo the report
    (Q23 design R16/R23). A lost-execution source never carries a Handler report.

    Args:
        connection: Caller-owned claim transaction used to inspect the source
            Attempt's durable reconciliation record.
        source: Sealed Attempt row whose outcome and seal reason determine
            whether a Handler reported an uncertain side effect.

    Returns:
        True only for a Handler-returned FAILURE with an
        ``UNSAFE_EFFECT_UNKNOWN`` reconciliation on that source Attempt.

    Example:
        A lost-worker Attempt with the same outcome label returns False because
        no Handler report was received; a Handler-returned failure carrying the
        reconciliation returns True even after that obligation was resolved.
    """
    if OutcomeKind(str(source["outcome_kind"])) is not OutcomeKind.FAILURE:
        return False
    if SealReason(str(source["seal_reason"])) is not SealReason.HANDLER_RETURNED:
        return False
    row = connection.execute(
        """
        SELECT 1 FROM durable_reconciliations
         WHERE source_attempt_id = ? AND reason_code = ?
         LIMIT 1
        """,
        (str(source["attempt_id"]), str(ReconciliationReason.UNSAFE_EFFECT_UNKNOWN)),
    ).fetchone()
    return row is not None


def _next_attempt_number(connection: sqlite3.Connection, run_id: str) -> int:
    """Return the next monotonic attempt number for a Run.

    Args:
        connection: Transaction in which the new Attempt will be inserted.
        run_id: Logical Run whose previous Attempt numbers are being inspected.

    Returns:
        Next one-based Attempt number for this Run.

    Example:
        After a chapter Run has Attempts numbered 1 and 2, the next claim is
        assigned attempt number 3 even if the earlier attempts are terminal.
    """
    row = connection.execute(
        "SELECT COALESCE(MAX(attempt_number), 0) FROM durable_attempts WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    return int(row[0]) + 1


def _insert_attempt(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: ClaimRunRequest,
    *,
    epoch: int,
    attempt_number: int,
    retry_ordinal: int | None,
    source_attempt_id: str | None,
    now_us: int,
) -> None:
    """Write the CLAIMED Attempt with its immutable execution basis and fence.

    Args:
        connection: Caller-owned transaction receiving the Attempt row.
        faults: Fault injector checked at ``claim_run.insert_attempt``.
        request: Immutable claim basis, worker/lease identity and containment
            reference copied into the Attempt.
        epoch: Run execution fence assigned to this Attempt.
        attempt_number: Monotonic per-Run Attempt ordinal.
        retry_ordinal: Recovery retry budget ordinal, or None for non-recovery.
        source_attempt_id: Sealed Attempt that authorized this retry, or None.
        now_us: Persisted claim instant in Unix microseconds.

    Returns:
        None after the CLAIMED Attempt and immutable execution evidence have
        been inserted in the caller's transaction.

    Example:
        An initial chapter claim records no source Attempt or retry ordinal; a
        recovery claim records the sealed source id and the exact retry ordinal.
    """
    faults.check(f"{COMMAND}.insert_attempt")
    connection.execute(
        """
        INSERT INTO durable_attempts(
            candidacy_version, attempt_id, run_id, attempt_number, run_execution_epoch,
            execution_reason, source_attempt_id, retry_ordinal,
            execution_basis_json, execution_basis_digest,
            stage, claimed_at_us, started_at_us, sealed_at_us, finalized_at_us,
            startup_deadline_at_us, worker_id, lease_epoch, lease_expires_at_us,
            heartbeat_at_us,
            outcome_kind, seal_reason, result_ref, checkpoint_ref, error_json,
            reconciliation_id
        ) VALUES (?,
            ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, NULL, NULL, NULL,
            ?, ?, ?, ?, ?,
            NULL, NULL, NULL, NULL, '{}', NULL
        )
        """,
        (
            internals.candidacy_stamp(connection),
            request.attempt_id,
            request.run_id,
            attempt_number,
            epoch,
            str(request.execution_reason),
            source_attempt_id,
            retry_ordinal,
            request.execution_basis_json,
            digest_of(request.execution_basis_json),
            str(AttemptStage.CLAIMED),
            now_us,
            request.startup_deadline_at_us,
            request.worker_id,
            request.lease_epoch,
            request.lease_expires_at_us,
            now_us,
        ),
    )


def _insert_group(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: ClaimRunRequest,
    *,
    now_us: int,
) -> None:
    """Write the ALLOCATING Execution Group with its stable containment identity.

    The identity is persisted before any container exists, so a crash between
    this commit and physical allocation still leaves something a restart can
    re-observe and clean up.

    Args:
        connection: Caller-owned transaction receiving the Execution Group row.
        faults: Fault injector checked at ``claim_run.insert_group``.
        request: Claim identity, backend and stable containment reference used
            for the group's recovery record.
        now_us: Persisted claim instant in Unix microseconds.

    Returns:
        None after the ALLOCATING group is stored; physical allocation happens
        only after this database transaction commits.

    Example:
        If the host crashes after claim commit but before creating the OS job,
        the ALLOCATING group still identifies the containment to inspect/reap.
    """
    faults.check(f"{COMMAND}.insert_group")
    connection.execute(
        """
        INSERT INTO durable_execution_groups(
            candidacy_version, execution_group_id, attempt_id, run_id,
            host_instance_id, backend_kind, containment_ref, slot_id, slot_generation,
            stage, created_at_us, tracking_at_us, reaped_at_us,
            desired_stop, grace_deadline_at_us, stop_reason_code,
            observation, observation_evidence_json, observation_digest, observed_at_us,
            reaper_owner, reaper_epoch, reaper_lease_expires_at_us,
            root_exit_code, root_exited_at_us, last_error_json, retry_at_us, updated_at_us
        ) VALUES (?,
            ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, NULL, NULL,
            ?, NULL, NULL,
            ?, NULL, NULL, NULL,
            NULL, 0, NULL,
            NULL, NULL, '{}', NULL, ?
        )
        """,
        (
            internals.candidacy_stamp(connection),
            request.execution_group_id,
            request.attempt_id,
            request.run_id,
            request.host_instance_id,
            str(request.backend_kind),
            request.containment_ref,
            request.slot_id,
            request.slot_generation,
            str(GroupStage.ALLOCATING),
            now_us,
            str(DesiredStop.NONE),
            str(Observation.UNKNOWN),
            now_us,
        ),
    )


def _bind_run_to_attempt(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: ClaimRunRequest,
    *,
    run_row: sqlite3.Row,
    epoch: int,
    consumes_budget: bool,
    now_us: int,
) -> int:
    """Move the Run to RUNNING and take its execution position.

    The compare-and-set repeats every gate in the ``WHERE`` clause, so a second
    connection that read the same READY Run cannot also bind it.

    Args:
        connection: Caller-owned write transaction holding the Run state change.
        faults: Fault injector checked at ``claim_run.bind_run``.
        request: Attempt, group and slot identities that the Run will reference.
        run_row: Run snapshot used for the version/stage compare-and-set.
        epoch: New execution epoch that fences stale workers.
        consumes_budget: True for a recovery retry whose ordinal must increment
            the Run's consumed retry budget.
        now_us: Persisted claim instant in Unix microseconds.

    Returns:
        New Run version used by the claim events and receipt.

    Raises:
        PreconditionFailed: If another connection won the race.

    Example:
        When version 8 is still READY, this CAS sets RUNNING, current Attempt,
        and epoch 3 at version 9; a competing version-8 claim updates zero rows
        and raises PreconditionFailed.
    """
    faults.check(f"{COMMAND}.bind_run")
    version = int(run_row["version"]) + 1
    cursor = connection.execute(
        """
        UPDATE durable_runs
           SET candidacy_version = ?, stage = ?,
               current_attempt_id = ?,
               execution_epoch = ?,
               version = ?,
               updated_at_us = ?,
               retry_budget_used = retry_budget_used + ?,
               retry_source_attempt_id = NULL,
               retry_not_before_at_us = NULL,
               retry_reason_code = NULL,
               retry_reason_ref = NULL
         WHERE run_id = ?
           AND version = ?
           AND stage = ?
           AND current_attempt_id IS NULL
        """,
        (
            internals.candidacy_stamp(connection),
            str(RunStage.RUNNING),
            request.attempt_id,
            epoch,
            version,
            now_us,
            1 if consumes_budget else 0,
            request.run_id,
            int(run_row["version"]),
            str(RunStage.READY),
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed(
            f"run {request.run_id!r} was claimed by another connection"
        )
    return version


def _append_claim_events(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: ClaimRunRequest,
    *,
    version: int,
    now_us: int,
) -> None:
    """Append the Attempt and Group creation records.

    Args:
        connection: Caller-owned transaction in which both events are appended.
        faults: Fault injector checked at ``claim_run.append_event`` before the
            claim's event writes.
        request: Claim identities used as the Attempt/Group event subjects.
        version: Run version produced by the successful bind CAS.
        now_us: Persisted event instant in Unix microseconds.

    Returns:
        None after the Attempt and Group creation events are appended to the same
        transaction as the claim rows.

    Example:
        Both creation events carry the bound Run version; a failure before
        commit rolls back those events with the Attempt, Group and Run CAS.
    """
    prefix = request.event_id_prefix or request.attempt_id
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=f"{prefix}:claimed",
        event_type=EventType.ATTEMPT_CLAIMED,
        run_id=request.run_id,
        attempt_id=request.attempt_id,
        aggregate_version=version,
        occurred_at_us=now_us,
        payload={"execution_reason": str(request.execution_reason)},
    )
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=f"{prefix}:group_intended",
        event_type=EventType.GROUP_ALLOCATION_INTENDED,
        run_id=request.run_id,
        attempt_id=request.attempt_id,
        execution_group_id=request.execution_group_id,
        aggregate_version=version,
        occurred_at_us=now_us,
        payload={"containment_ref": request.containment_ref},
    )
