"""``terminalize_run``: the single publication and release entry point.

Ordinary success, final failure and cancellation all end here. There is no
cancellation-only release path and no success-only delivery path, which is what
makes "a TERMINAL Run owes nothing" checkable in one place.

Write set: the Run's TERMINAL stage and terminal metadata (accepting the
``CANCELLED`` verdict when the Run was still CANCELLING), the settlement of every
parent ``CHILD_RUN`` Wait that targets this Run, the background completion
Notification this Run promised at creation, the suppression of this Run's own
remaining PENDING notifications, the release of its incoming Ownership edge, the
completion of its cancellation Member and possibly of the whole operation, one
event, and the activity version.

Nothing here is published before the physical gate: the command re-proves in the
transaction that no execution position is held and that every Execution Group is
REAPED.
"""

from __future__ import annotations

import sqlite3
import enum
import json
from dataclasses import dataclass
from typing import Any, Mapping

from control_plane.database import ControlDatabase
from durable_control.errors import PreconditionFailed, ReceiptCorrupted
from durable_control.model.enums import (
    CompletionDelivery,
    EventType,
    GroupStage,
    NotificationState,
    NotificationType,
    OwnershipState,
    ResultKind,
    RunStage,
    StorageKind,
    SuppressionReason,
    TerminalReason,
    Verdict,
    WaitResolutionKind,
    WaitState,
    WaitSubmissionSource,
)
from durable_control.model.evidence import (
    CompletionEvidence,
    ReleaseEvidence,
    canonical_json,
)
from durable_control.persistence import (
    canonical,
    cancellation_mechanics,
    internals,
    wait_mechanics,
)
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
    require_int,
    require_optional_str,
    require_str,
    require_str_tuple,
)
from durable_control.persistence.internals import ResultBody
from durable_control.persistence.terminal_records import require_business_result, terminal_record_body
from durable_control.persistence.wait_mechanics import WaitSubmission
from durable_control.ports import FaultPoints

COMMAND = "terminalize_run"


class TerminalExit(enum.StrEnum):
    """The exceptional route for a Run whose remote stop could not be confirmed.

    This value authorizes only the terminalizer's explicit
    REMOTE_STOP_UNCONFIRMED branch. The terminal result records unresolved remote
    uncertainty; it does not claim the remote process stopped.

    Example:
        After the frozen confirmation window expires for the chapter export Run,
        the P4 joined terminalization passes ``TerminalExit.REMOTE_STOP_UNCONFIRMED``;
        a Run without that expired remote-stop obligation must use ordinary
        terminalization."""

    REMOTE_STOP_UNCONFIRMED = "REMOTE_STOP_UNCONFIRMED"

_CHILD_RESOLUTION = {
    Verdict.SUCCESS: WaitResolutionKind.CHILD_SUCCESS,
    Verdict.FAILURE: WaitResolutionKind.CHILD_FAILURE,
    Verdict.CANCELLED: WaitResolutionKind.CHILD_CANCELLED,
}

_SUPPRESSING_STAGES = frozenset({RunStage.CANCELLING, RunStage.TERMINAL})


@dataclass(frozen=True, slots=True)
class TerminalizeRequest:
    """Describe the terminal publication requested for one durable Run.

    Args:
        run_id: Run whose final state is being published. Shape: ``str``.
        cancelled_terminal_reason: Required when cancellation has no accepted
            verdict; for an operator FORCE request the test uses
            ``TerminalReason.CANCELLED_BY_REQUEST``. Shape: ``TerminalReason | None``.
        cancelled_result_body: Optional immutable body for a system cancellation
            result. Shape: ``ResultBody | None``.
        event_id: Optional stable event id for caller audit/replay context. Shape:
            ``str | None``.

    Example:
        ``TerminalizeRequest(run_id="run-1",
        cancelled_terminal_reason=TerminalReason.CANCELLED_BY_REQUEST)`` asks the
        terminalizer to create the cancellation verdict only if ``run-1`` has none.
    """

    run_id: str
    cancelled_terminal_reason: TerminalReason = TerminalReason.CANCELLED_BY_REQUEST
    cancelled_result_body: ResultBody | None = None
    event_id: str | None = None


@dataclass(frozen=True, slots=True)
class TerminalizeResult:
    """Describe the terminal publication and the rows settled by its transaction.

    Args:
        run_id: Terminal Run identity. Shape: ``str``.
        verdict: Accepted terminal verdict. Shape: ``Verdict``.
        terminal_version: Run version written at terminalization. Shape: ``int``.
        settled_wait_ids: Ordered Wait ids this publication answered. Shape: tuple
            of strings.
        published_notification_id: Created completion notification id, or ``None``.
        released_owner_run_id: Owner whose incoming ownership edge was released, or
            ``None`` for a root Run.
        completed_cancellation_id: Cancellation operation completed by this member,
            or ``None`` when not in an operation.
        outcome: Whether this command applied or replayed. Shape: ``CommandOutcome``.

    Example:
        Terminalizing child ``run-1`` with a SUCCESS verdict returns its terminal
        version and the exact parent Wait ids answered; a root with no delivery or
        cancellation has ``None`` for the three optional ids.
    """

    run_id: str
    verdict: Verdict
    terminal_version: int
    settled_wait_ids: tuple[str, ...]
    published_notification_id: str | None
    released_owner_run_id: str | None
    completed_cancellation_id: str | None
    outcome: CommandOutcome


def open_terminalize_run(
    database: ControlDatabase,
    request: TerminalizeRequest,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> TerminalizeResult:
    """Run the terminalization participant in its own short transaction.

    Args:
        database: Control database owning the terminal rows and receipt. Shape:
            ``ControlDatabase``.
        request: Run and optional system-cancellation result being published. Shape:
            ``TerminalizeRequest``.
        now_us: Caller-injected publication instant in microseconds. Shape: ``int``.
        faults: Named fault points for atomicity checks. Shape: ``FaultPoints``.

    Returns:
        ``TerminalizeResult`` describing the original terminal publication, including
        its settled Wait ids and notification/ownership/cancellation effects.

    Raises:
        PreconditionFailed when any terminal gate remains open; command or storage
            failures roll back this wrapper's transaction.
        IdempotencyConflict when the same Run identity is submitted with different
            terminalization content.
        ReceiptCorrupted when an exact retry's stored terminal result is malformed.

    Example:
        After P4 reaps ``run-1``'s last Group, ``open_terminalize_run`` commits its
        terminal verdict and Wait/notification/ownership effects together; if any
        participant write faults, no subset of those effects commits.
    """
    return internals.commit(
        database,
        lambda connection: terminalize_run_participant(
            connection, request, now_us=now_us, faults=faults
        ),
    )


def terminalize_run_participant(
    connection: sqlite3.Connection,
    request: TerminalizeRequest,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
    exit: TerminalExit | None = None,
) -> TerminalizeResult:
    """Publish one Run's terminal state and all dependent terminal effects in the caller transaction.

    Reap-and-finalize calls this participant so an EMPTY proof and resulting terminal
    publication can commit atomically. This function does not open or commit its own
    transaction.

    Args:
        connection: Caller-owned transaction connection. Shape:
            ``sqlite3.Connection``.
        request: Run and optional cancellation fallback result. Shape:
            ``TerminalizeRequest``.
        now_us: One supplied publication instant. Shape: integer microseconds.
        faults: Named write-point injector for each terminal participant. Shape:
            ``FaultPoints``.
        exit: Exceptional remote-stop terminal route, or ``None`` for ordinary
            terminalization. Shape: ``TerminalExit | None``.

    Returns:
        ``TerminalizeResult`` with the terminal version and exact Wait,
        notification, ownership and cancellation effects written in this transaction.

    Raises:
        PreconditionFailed if verdict/cancellation rules fail, the execution position
        or Group remains live, ownership remains LIVE, or an OPEN Wait blocks exit.
        IdempotencyConflict if the same Run identity is submitted with different
            terminalization content.
        ReceiptCorrupted if an exact retry's stored terminal result is malformed.

    Example:
        P4 passes the reaped ``run-1`` state in its open transaction; successful
        terminalization settles its parent Wait and marks the Run TERMINAL before
        that same transaction commits.
    """
    identity = _identity(request)
    content = ContentDigest.of(_content(request))
    decision = classify_submission(connection, identity, content)
    if isinstance(decision, Replay):
        return decode_terminalize_result(
            decision.result_payload, outcome=replayed_envelope(connection, decision)
        )
    run_row = internals.load_run_row(connection, request.run_id)
    if exit is TerminalExit.REMOTE_STOP_UNCONFIRMED:
        require_remote_stop_expiry(connection, request.run_id, now_us=now_us)
    _check_terminal_gate(connection, run_row, exit=exit)
    verdict, version = _accept_terminal_state(
        connection, faults, request, run_row=run_row, now_us=now_us, exit=exit
    )
    terminal_row = internals.load_run_row(connection, request.run_id)
    terminal_body = terminal_record_body(terminal_row)
    terminal_ref = internals.publish_result(
        connection, faults, command=COMMAND, body=terminal_body, now_us=now_us
    )
    settled = _settle_parent_waits(
        connection, faults, run_row=terminal_row, verdict=verdict,
        terminal_body=terminal_body, now_us=now_us
    )
    notification_id = _publish_notification(
        connection, faults, run_row=terminal_row, verdict=verdict,
        version=version, terminal_ref=terminal_ref, now_us=now_us
    )
    _suppress_own_pending(connection, faults, run_id=request.run_id, now_us=now_us)
    owner_run_id = _release_incoming_ownership(
        connection,
        faults,
        run_row=terminal_row,
        verdict=verdict,
        version=version,
        now_us=now_us,
    )
    completed = _complete_cancellation_member(
        connection,
        faults,
        run_row=terminal_row,
        verdict=verdict,
        version=version,
        now_us=now_us,
    )
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=request.event_id or f"{request.run_id}:terminal",
        event_type=EventType.RUN_TERMINAL,
        run_id=request.run_id,
        cancellation_id=completed,
        aggregate_version=version,
        occurred_at_us=now_us,
        payload={"verdict": str(verdict), "terminal_reason": str(terminal_row["terminal_reason_code"])},
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = TerminalizeResult(
        run_id=request.run_id,
        verdict=verdict,
        terminal_version=version,
        settled_wait_ids=settled,
        published_notification_id=notification_id,
        released_owner_run_id=owner_run_id,
        completed_cancellation_id=completed,
        outcome=CommandOutcome.applied(activity),
    )
    record_submission(
        connection,
        faults,
        identity=identity,
        content=content,
        result_payload=encode_terminalize_result(result),
        outcome=result.outcome,
        now_us=now_us,
    )
    return result


def _identity(request: TerminalizeRequest) -> SubmissionIdentity:
    """Build the receipt key for the Run's single terminal publication.

    Args:
        request: Terminalization request. Shape: ``TerminalizeRequest``.

    Returns:
        ``SubmissionIdentity`` keyed by command and ``run_id``; a Run is published
        only once.

    Example:
        Requests to terminalize ``run-1`` share its terminal receipt identity, so
        replay returns the original settled Wait ids rather than recalculating them.
    """
    return SubmissionIdentity.of(COMMAND, request.run_id)


#: What a terminal publication is addressed by, and what makes it *this* one.
CONTRACT = canonical.SubmissionContract.of(
    command_kind=COMMAND,
    request_type=TerminalizeRequest,
    identity_paths=("run_id",),
    exclusions={"event_id": "audit identifier; names the record, not the fact"},
)


def _content(request: TerminalizeRequest) -> dict[str, object]:
    """Canonicalize every request fact that can change terminal publication.

    Args:
        request: Terminalization request, including optional cancellation body.
            Shape: ``TerminalizeRequest``.

    Returns:
        Canonical mapping of the Run id and cancellation fields, including body kind,
        storage and reference where supplied; those semantic details participate in
        conflict detection.

    Example:
        Reusing ``run-1``'s terminal identity with a different cancelled result-body
        reference produces different content and cannot replace the first receipt.
    """
    return CONTRACT.content(request)


def encode_terminalize_result(result: TerminalizeResult) -> dict[str, object]:
    """Encode the terminal publication result into JSON-compatible receipt fields.

    Args:
        result: Result from the first successful terminalization. Shape:
            ``TerminalizeResult``.

    Returns:
        Mapping containing Run id, verdict, terminal version, settled Wait ids,
        notification id, released owner id and completed cancellation id.

    Example:
        A child publication for ``run-1`` encodes its terminal version and the Wait
        ids actually answered, preserving what the first transaction did.
    """
    return {
        "run_id": result.run_id,
        "verdict": str(result.verdict),
        "terminal_version": result.terminal_version,
        "settled_wait_ids": list(result.settled_wait_ids),
        "published_notification_id": result.published_notification_id,
        "released_owner_run_id": result.released_owner_run_id,
        "completed_cancellation_id": result.completed_cancellation_id,
    }


def decode_terminalize_result(
    payload: Mapping[str, Any], *, outcome: CommandOutcome
) -> TerminalizeResult:
    """Rebuild the first terminal publication from its command receipt.

    Args:
        payload: Stored JSON mapping for the terminal result. Shape:
            ``Mapping[str, Any]``.
        outcome: Current receipt envelope outcome. Shape: ``CommandOutcome``.

    Returns:
        ``TerminalizeResult`` with the original settled Wait ids and other effects;
        it does not query current Wait rows, which may include later-created Waits.

    Raises:
        ReceiptCorrupted when payload keys or values do not match the receipt schema.

    Example:
        Replaying ``run-1``'s terminal receipt returns only the Wait ids settled in
        its original publication, even if a later Wait targeting ``run-1`` settled
        immediately when created.
    """
    context = f"{COMMAND} receipt"
    require_exact_keys(
        payload,
        expected=frozenset(
            {
                "run_id",
                "verdict",
                "terminal_version",
                "settled_wait_ids",
                "published_notification_id",
                "released_owner_run_id",
                "completed_cancellation_id",
            }
        ),
        context=context,
    )
    return TerminalizeResult(
        run_id=require_str(payload, "run_id", context=context),
        verdict=require_enum(payload, "verdict", enum_type=Verdict, context=context),
        terminal_version=require_int(payload, "terminal_version", context=context),
        settled_wait_ids=require_str_tuple(
            payload, "settled_wait_ids", context=context
        ),
        published_notification_id=require_optional_str(
            payload, "published_notification_id", context=context
        ),
        released_owner_run_id=require_optional_str(
            payload, "released_owner_run_id", context=context
        ),
        completed_cancellation_id=require_optional_str(
            payload, "completed_cancellation_id", context=context
        ),
        outcome=outcome,
    )


def require_remote_stop_expiry(
    connection: sqlite3.Connection, run_id: str, *, now_us: int,
) -> tuple[tuple[str, int], ...]:
    """Revalidate whether an unconfirmed remote stop has reached its terminal deadline.

    Args:
        connection: Caller-owned terminalization transaction. Shape:
            ``sqlite3.Connection``.
        run_id: Cancelling Run being examined. Shape: ``str``.
        now_us: Single caller-supplied clock instant. Shape: integer microseconds.

    Returns:
        Ordered open remote-stop obligations and their persisted expiry instants; the
        exceptional terminal path uses these facts to record unresolved cancellation.

    Raises:
        PreconditionFailed unless the Run is verdict-free REMOTE_CONFIRMABLE
        cancellation and every outstanding remote-stop deadline has expired without
        confirmation.

    Example:
        At ``now_us`` later than the frozen remote-stop window for ``run-1``, this
        returns its unresolved remote obligation; before that deadline, terminalizing
        by the exceptional route is refused.
    """
    run = internals.load_run_row(connection, run_id)
    if (
        str(run["stage"]) != str(RunStage.CANCELLING)
        or run["verdict"] is not None
        or str(run["cap_cancellation"]) != "REMOTE_CONFIRMABLE"
    ):
        raise PreconditionFailed("remote-stop expiry requires a confirmable cancelling Run")
    deadlines = cancellation_mechanics.remote_stop_deadlines(connection, run_id)
    if not deadlines or any(deadline > now_us for _, deadline in deadlines):
        raise PreconditionFailed("remote-stop confirmation window has not expired")
    return deadlines


def _remote_stop_result_body(
    connection: sqlite3.Connection, run_id: str,
) -> ResultBody:
    """Build the immutable failure result from unresolved remote-stop obligations.

    Args:
        connection: Caller-owned transaction containing the obligation reads. Shape:
            ``sqlite3.Connection``.
        run_id: Cancelling Run whose remote stop remains unconfirmed. Shape: ``str``.

    Returns:
        ResultBody describing the unresolved remote targets and deadlines; it records
        uncertainty and does not claim the remote process stopped.

    Example:
        After ``run-1``'s remote confirmation window expires, the result body records
        the still-open remote-stop obligation so its terminal cancellation remains
        explicit about uncertainty.
    """
    rows = connection.execute(
        """
        SELECT r.reconciliation_id, r.remote_stop_deadline_at_us, a.error_json
          FROM durable_reconciliations AS r
          JOIN durable_attempts AS a ON a.attempt_id = r.source_attempt_id
         WHERE r.run_id = ? AND r.state = 'OPEN'
           AND r.reason_code = 'REMOTE_UNCONFIRMED'
         ORDER BY r.reconciliation_id
        """,
        (run_id,),
    ).fetchall()
    answers = []
    for row in rows:
        try:
            answers.append(json.loads(str(row["error_json"])).get("remote_cancel"))
        except (ValueError, AttributeError):
            answers.append(None)
    return ResultBody(
        result_ref=f"remote-stop-unconfirmed:{run_id}",
        result_kind=ResultKind.RUN_OUTPUT,
        storage_kind=StorageKind.INLINE,
        payload_json=canonical_json({
            "kind": "remote_stop_unconfirmed",
            "reconciliation_ids": [str(row["reconciliation_id"]) for row in rows],
            "remote_cancel": answers[0] if len(answers) == 1 else answers,
            "deadline_at_us": max(int(row["remote_stop_deadline_at_us"]) for row in rows),
        }),
    )


def terminal_blockers(
    connection: sqlite3.Connection, run_row: sqlite3.Row,
    *, exit: TerminalExit | None = None,
) -> tuple[str, ...]:
    """Read the outstanding obligations that still prevent a Run from becoming terminal.

    Args:
        connection: Caller-owned read/write transaction used to inspect the Run's
            current terminal gates.
        run_row: Persisted Run row whose execution, Groups, Ownership and Waits
            are checked.
        exit: Optional exceptional remote-stop result already proved by the
            caller; ``None`` requires no unconfirmed remote cancellation.

    Returns:
        Ordered blocker descriptions for current execution, unreaped Groups, LIVE
        Ownership and OPEN Wait state; an empty result means these queried gates pass.

    Example:
        Before ``run-1``'s Group is reaped, its live containment appears as a blocker;
        after P4 reaps it and resolves the final Wait, that blocker is absent.
    """
    run_id = str(run_row["run_id"])
    stage = RunStage(str(run_row["stage"]))
    blockers: list[str] = []
    if run_row["verdict"] is None and stage is not RunStage.CANCELLING:
        blockers.append("no accepted verdict to publish")
    if run_row["current_attempt_id"] is not None:
        blockers.append("an execution position is still held")
    if internals.count_unreaped_groups(connection, run_id):
        blockers.append("an execution group is not reaped")
    if internals.count_live_outgoing_ownership(connection, run_id):
        blockers.append("a live ownership edge remains")
    if internals.count_open_waits(connection, run_id):
        blockers.append("an open wait remains")
    if exit is None and stage is RunStage.CANCELLING and cancellation_mechanics.unconfirmed_remote_cancellations(
        connection, run_id
    ):
        # A CANCELLED verdict would claim the remote side stopped; its Adapter
        # promised to confirm that and did not (C17 second half, ruling Q14).
        blockers.append("remote cancellation is unconfirmed")
    return tuple(blockers)


def _check_terminal_gate(
    connection: sqlite3.Connection, run_row: sqlite3.Row,
    *, exit: TerminalExit | None = None,
) -> None:
    """Re-prove all persisted exit conditions before the terminal writes begin.

    Args:
        connection: Caller-owned terminalization transaction used for a consistent
            set of gate reads.
        run_row: Persisted Run row requested for terminal publication.
        exit: Optional exceptional remote-stop result whose proof is supplied by
            the terminalization caller.

    Returns:
        ``None`` only when no execution position, unreaped Group, LIVE outgoing
        ownership or OPEN Wait blocks terminal state.

    Raises:
        PreconditionFailed when any required terminal condition is still outstanding.

    Example:
        Calling the gate for ``run-1`` while ``group-1`` is not REAPED refuses; P4
        retries terminalization only after its empty proof and reap have committed.
    """
    blockers = terminal_blockers(connection, run_row, exit=exit)
    if blockers:
        raise PreconditionFailed(
            f"run {run_row['run_id']!r} cannot be published: {'; '.join(blockers)}"
        )


def _accept_terminal_state(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: TerminalizeRequest,
    *,
    run_row: sqlite3.Row,
    now_us: int,
    exit: TerminalExit | None = None,
) -> tuple[Verdict, int]:
    """Write the terminal stage, accepted verdict and terminal version for the Run.

    Args:
        connection: Caller-owned terminal transaction. Shape:
            ``sqlite3.Connection``.
        faults: Injector for ``terminalize_run.accept_terminal``. Shape:
            ``FaultPoints``.
        request: Terminal publication request. Shape: ``TerminalizeRequest``.
        run_row: Current locked Run row. Shape: ``sqlite3.Row``.
        now_us: Terminal instant. Shape: integer microseconds.
        exit: Exceptional remote-stop route or ``None``. Shape:
            ``TerminalExit | None``.

    Returns:
        ``(verdict, terminal_version)`` persisted for this Run.

    Raises:
        PreconditionFailed if the row's version or cancellation/verdict state changed
        before the update.

    Example:
        For undecided ``run-1`` cancelled after its remote-stop window, the
        exceptional route accepts the cancellation verdict and records the current
        terminal version in the same transaction.
    """
    existing = run_row["verdict"]
    result_ref = None
    body = (
        _remote_stop_result_body(connection, str(run_row["run_id"]))
        if exit is TerminalExit.REMOTE_STOP_UNCONFIRMED
        else request.cancelled_result_body
    )
    if existing is None and body is not None:
        require_business_result(body)
        result_ref = internals.publish_result(
            connection,
            faults,
            command=COMMAND,
            body=body,
            now_us=now_us,
        )
    verdict = Verdict(str(existing)) if existing is not None else (
        Verdict.FAILURE if exit is TerminalExit.REMOTE_STOP_UNCONFIRMED else Verdict.CANCELLED
    )
    faults.check(f"{COMMAND}.accept_terminal")
    version = int(run_row["version"]) + 1
    cursor = connection.execute(
        """
        UPDATE durable_runs
           SET candidacy_version = ?, stage = ?, terminal_at_us = ?, version = ?, updated_at_us = ?,
               verdict = COALESCE(verdict, ?),
               verdict_at_us = COALESCE(verdict_at_us, ?),
               terminal_reason_code = COALESCE(terminal_reason_code, ?),
               result_ref = COALESCE(result_ref, ?)
         WHERE run_id = ? AND version = ? AND stage <> ?
        """,
        (
            internals.candidacy_stamp(connection),
            str(RunStage.TERMINAL),
            now_us,
            version,
            now_us,
            str(verdict),
            now_us,
            str(TerminalReason.REMOTE_STOP_UNCONFIRMED if exit is TerminalExit.REMOTE_STOP_UNCONFIRMED else request.cancelled_terminal_reason),
            result_ref,
            str(run_row["run_id"]),
            int(run_row["version"]),
            str(RunStage.TERMINAL),
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("run changed before it could be published as terminal")
    return verdict, version


def _settle_parent_waits(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    run_row: sqlite3.Row,
    verdict: Verdict,
    terminal_body: ResultBody,
    now_us: int,
) -> tuple[str, ...]:
    """Answer every still-open CHILD_RUN Wait whose target is this Run.

    Args:
        connection: Caller-owned terminal transaction. Shape:
            ``sqlite3.Connection``.
        faults: Wait-settlement fault injector. Shape: ``FaultPoints``.
        run_row: Child Run being published. Shape: ``sqlite3.Row``.
        verdict: Authoritative terminal verdict. Shape: ``Verdict``.
        terminal_body: Immutable terminal result used to answer Waits. Shape:
            ``ResultBody``.
        now_us: Publication instant. Shape: integer microseconds.

    Returns:
        Ordered tuple of the Wait ids this publication actually settled.

    Example:
        When child ``run-1`` becomes terminal, parent Wait ``wait-child-a`` receives
        its terminal answer; a cancelled child uses CHILD_CANCELLED rather than
        withdrawing the parent's Wait.
    """
    run_id = str(run_row["run_id"])
    targets = connection.execute(
        """
        SELECT wait_id
          FROM durable_waits
         WHERE target_run_id = ? AND state = ?
         ORDER BY wait_id
        """,
        (run_id, str(WaitState.OPEN)),
    ).fetchall()
    settled: list[str] = []
    for row in targets:
        wait_id = str(row["wait_id"])
        submission = WaitSubmission(
            wait_id=wait_id,
            resolution_kind=_CHILD_RESOLUTION[verdict],
            resolution_json=canonical_json({
                "verdict": str(verdict),
                "terminal_reason": str(run_row["terminal_reason_code"]),
            }),
            submission_source=WaitSubmissionSource.CHILD_TERMINAL,
            accepted_submission_id=f"{run_id}:terminal:{wait_id}",
            result_body=terminal_body,
        )
        wait_mechanics.settle_member(
            connection, faults, command=COMMAND,
            submission=submission, now_us=now_us,
        )
        settled.append(wait_id)
    return tuple(settled)


def _publish_notification(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    run_row: sqlite3.Row,
    verdict: Verdict,
    version: int,
    terminal_ref: str,
    now_us: int,
) -> str | None:
    """Create the completion notification promised by this Run's creation policy.

    The recipient is fixed in durable Run state. A recipient already cancelling or
    terminal receives a SUPPRESSED record rather than a permanently pending one.

    Args:
        connection: Caller-owned terminal transaction. Shape:
            ``sqlite3.Connection``.
        faults: Injector for ``terminalize_run.publish_notification``. Shape:
            ``FaultPoints``.
        run_row: Source Run being published. Shape: ``sqlite3.Row``.
        verdict: Final source verdict. Shape: ``Verdict``.
        version: Terminal Run version. Shape: ``int``.
        terminal_ref: Immutable terminal result reference. Shape: ``str``.
        now_us: Publication instant. Shape: integer microseconds.

    Returns:
        Notification id when delivery is enabled, otherwise ``None``.

    Example:
        A successful child Run configured with NOTIFY to its parent creates a
        completion notification against the stored recipient; if that parent is
        already terminal, the row is SUPPRESSED and this function still returns its id.
    """
    if CompletionDelivery(str(run_row["completion_delivery"])) is CompletionDelivery.NONE:
        return None
    run_id = str(run_row["run_id"])
    recipient_id = str(run_row["completion_recipient_run_id"])
    recipient = internals.load_run_row(connection, recipient_id)
    suppressed = RunStage(str(recipient["stage"])) in _SUPPRESSING_STAGES
    notification_id = f"{run_id}->{recipient_id}:{NotificationType.BACKGROUND_RUN_COMPLETED}"
    faults.check(f"{COMMAND}.publish_notification")
    connection.execute(
        """
        INSERT INTO durable_notifications(
            notification_id, source_run_id, recipient_run_id, notification_type,
            source_terminal_version, verdict, result_ref, state, created_order,
            created_at_us, consumed_at_us, suppressed_at_us, suppression_reason_code,
            context_commit_ref
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, NULL)
        """,
        (
            notification_id,
            run_id,
            recipient_id,
            str(NotificationType.BACKGROUND_RUN_COMPLETED),
            version,
            str(verdict),
            terminal_ref,
            str(NotificationState.SUPPRESSED if suppressed else NotificationState.PENDING),
            internals.next_created_order(connection),
            now_us,
            now_us if suppressed else None,
            str(SuppressionReason.RECIPIENT_TERMINAL) if suppressed else None,
        ),
    )
    return notification_id


def _suppress_own_pending(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    run_id: str,
    now_us: int,
) -> None:
    """Mark this terminal Run's remaining pending notifications as suppressed.

    Args:
        connection: Caller-owned terminal transaction. Shape:
            ``sqlite3.Connection``.
        faults: Injector for ``terminalize_run.suppress_pending``. Shape:
            ``FaultPoints``.
        run_id: Terminal recipient whose pending notifications cannot be consumed.
            Shape: ``str``.
        now_us: Suppression instant. Shape: integer microseconds.

    Returns:
        ``None`` after closing all of this Run's PENDING notification rows as
        SUPPRESSED; no consumption receipt is forged.

    Example:
        When ``run-1`` is terminal before consuming a notification sent to it, the
        terminal transaction marks that pending row SUPPRESSED so no undrainable
        backlog remains.
    """
    faults.check(f"{COMMAND}.suppress_pending")
    connection.execute(
        """
        UPDATE durable_notifications
           SET state = ?, suppressed_at_us = ?, suppression_reason_code = ?
         WHERE recipient_run_id = ? AND state = ?
        """,
        (
            str(NotificationState.SUPPRESSED),
            now_us,
            str(SuppressionReason.RECIPIENT_TERMINAL),
            run_id,
            str(NotificationState.PENDING),
        ),
    )


def _release_incoming_ownership(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    run_row: sqlite3.Row,
    verdict: Verdict,
    version: int,
    now_us: int,
) -> str | None:
    """Record release of the LIVE ownership edge by which a parent owned this Run.

    Args:
        connection: Caller-owned terminal transaction. Shape:
            ``sqlite3.Connection``.
        faults: Ownership-release fault injector. Shape: ``FaultPoints``.
        run_row: Terminal child Run row. Shape: ``sqlite3.Row``.
        verdict: Accepted terminal verdict. Shape: ``Verdict``.
        version: Terminal child version. Shape: ``int``.
        now_us: Release instant. Shape: integer microseconds.

    Returns:
        Owner Run id when an incoming ownership edge exists, otherwise ``None`` for a
        root; the edge is retained with release evidence rather than deleted.

    Example:
        Terminal child ``run-1`` returns ``"owner-1"`` and records release evidence
        on that edge; a root chapter extraction returns ``None``.
    """
    run_id = str(run_row["run_id"])
    row = connection.execute(
        "SELECT * FROM durable_run_ownership WHERE owned_run_id = ? AND state = ?",
        (run_id, str(OwnershipState.LIVE)),
    ).fetchone()
    if row is None:
        return None
    member = cancellation_mechanics.active_member_for(connection, run_id)
    evidence = ReleaseEvidence(
        child_run_id=run_id,
        terminal_version=version,
        verdict=verdict,
        cancellation_id=None if member is None else str(member["cancellation_id"]),
    )
    faults.check(f"{COMMAND}.release_ownership")
    connection.execute(
        """
        UPDATE durable_run_ownership
           SET state = ?, released_at_us = ?, release_evidence_json = ?,
               release_evidence_digest = ?
         WHERE owned_run_id = ? AND state = ?
        """,
        (
            str(OwnershipState.RELEASED),
            now_us,
            evidence.canonical(),
            evidence.digest(),
            run_id,
            str(OwnershipState.LIVE),
        ),
    )
    return str(row["owner_run_id"])


def _complete_cancellation_member(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    run_row: sqlite3.Row,
    verdict: Verdict,
    version: int,
    now_us: int,
) -> str | None:
    """Complete this Run's cancellation membership and close the operation if it drains.

    Args:
        connection: Caller-owned terminal transaction. Shape:
            ``sqlite3.Connection``.
        faults: Cancellation-mechanics fault injector. Shape: ``FaultPoints``.
        run_row: Run whose terminal publication is being written. Shape:
            ``sqlite3.Row``.
        verdict: Authoritative terminal verdict. Shape: ``Verdict``.
        version: Terminal Run version. Shape: ``int``.
        now_us: Completion instant. Shape: integer microseconds.

    Returns:
        Cancellation id for a member of an operation, or ``None`` when this Run was
        not being cancelled.

    Example:
        If ``run-1`` is the final unfinished member of ``cancel-run-1``, its terminal
        transaction marks the member complete and returns that operation id so the
        operation can be closed atomically.
    """
    run_id = str(run_row["run_id"])
    member = cancellation_mechanics.active_member_for(connection, run_id)
    if member is None:
        return None
    cancellation_id = str(member["cancellation_id"])
    reaped = connection.execute(
        """
        SELECT execution_group_id FROM durable_execution_groups
         WHERE run_id = ? AND stage = ? ORDER BY execution_group_id
        """,
        (run_id, str(GroupStage.REAPED)),
    ).fetchall()
    cancellation_mechanics.complete_member(
        connection,
        faults,
        command=COMMAND,
        cancellation_id=cancellation_id,
        run_id=run_id,
        evidence=CompletionEvidence(
            run_id=run_id,
            terminal_version=version,
            verdict=verdict,
            reaped_group_ids=tuple(str(row[0]) for row in reaped),
        ),
        now_us=now_us,
    )
    cancellation_mechanics.complete_operation_if_drained(
        connection, faults, command=COMMAND, cancellation_id=cancellation_id, now_us=now_us
    )
    return cancellation_id


def encode_folded_terminal(
    terminal: TerminalizeResult | None,
) -> dict[str, object] | None:
    """Encode the terminal result nested inside a folded command receipt.

    Args:
        terminal: Accepted terminal publication to include in the folded receipt,
            or ``None`` when the parent command did not terminalize a child.

    Returns:
        JSON-compatible mapping of the terminal result's actual business fields.

    Example:
        When the chapter Agent settles its final child Wait and terminalizes
        ``run-novel7-ch12-export`` in the same command, passing that
        ``TerminalizeResult`` produces a folded mapping whose ``result`` keeps
        the child's terminal version and settled Wait ids; passing ``None``
        returns ``None`` for a parent-only settlement.
    """
    if terminal is None:
        return None
    return {
        "result": encode_terminalize_result(terminal),
        "applied_activity_version": terminal.outcome.applied_activity_version,
    }


def decode_folded_terminal(
    payload: object, *, current_version: int, context: str
) -> TerminalizeResult | None:
    """Decode a nested terminal publication from a folded receipt.

    Args:
        payload: Stored value; ``None`` means the folded operation published no
            terminal result, otherwise it is the exact two-key terminal wrapper.
            Shape: JSON-compatible ``object``.
        current_version: Activity version observed at replay time. Shape: ``int``.
        context: Command/identity label used in corruption diagnostics. Shape:
            ``str``.

    Returns:
        ``None`` when no nested terminal publication was recorded, otherwise the
        original ``TerminalizeResult`` rebuilt with the receipt outcome/version.

    Raises:
        ReceiptCorrupted when the wrapper has another shape or invalid terminal data.

    Example:
        Replaying a folded operation with a null terminal field returns ``None``;
        the wrapper written for ``run-1`` rebuilds its original terminal result.
    """
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ReceiptCorrupted(
            f"{context} field 'terminal' is {type(payload).__name__}, "
            "expected an object or null"
        )
    nested = f"{context} terminal"
    require_exact_keys(
        payload,
        expected=frozenset({"result", "applied_activity_version"}),
        context=nested,
    )
    applied = require_int(payload, "applied_activity_version", context=nested)
    if applied < 1:
        raise ReceiptCorrupted(
            f"{nested} has an impossible applied activity version: {applied!r}"
        )
    inner = payload["result"]
    if not isinstance(inner, dict):
        raise ReceiptCorrupted(
            f"{nested} field 'result' is {type(inner).__name__}, expected an object"
        )
    return decode_terminalize_result(
        inner,
        outcome=CommandOutcome.replayed(
            activity_version=current_version, applied_activity_version=applied
        ),
    )
