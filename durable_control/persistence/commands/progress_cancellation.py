"""``progress_cancellation``: advance one member of a cancellation scope.

One public command, two protocols. The request is a closed union and the branch
is taken from the *declared* kind, never from what the blockers happen to be at
the moment of execution: a caller's intent must not be rewritten by mutable
state it cannot see.

``RecordBlocked`` is a monotonic refresh. The same ``(cancellation, run)`` pair
legitimately goes ``blocked -> blocked -> blocked -> completed``, so this branch
holds no receipt; a single-shot receipt on the first blockage would make every
later diagnostic a content conflict and the member could never complete.
Write set when something actually changed: the Member's diagnostics, retry
instant and intervention flag, a typed event, and the activity version. The retry
instant and intervention flag both move the next wakeup and the BLOCKED
projection, so this is not a diagnostic-only write and must not be treated as one.

``CompleteMember`` is a single-shot transition and does hold a receipt. It checks
that receipt **before** it checks whether the Member is still ACTIVE, so a caller
that lost the response still replays successfully long after the Run reached
TERMINAL. It publishes through the shared ``terminalize_run`` participant rather
than reimplementing publication and release.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Mapping

from control_plane.database import ControlDatabase
from durable_control.errors import PreconditionFailed
from durable_control.model.enums import (
    CancellationState,
    EventType,
    GroupStage,
    RunStage,
    Verdict,
)
from durable_control.model.evidence import CompletionEvidence
from durable_control.persistence import (
    canonical,
    cancellation_mechanics,
    internals,
)
from durable_control.persistence.commands import terminalize_run as terminal_command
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
    require_bool,
    require_exact_keys,
    require_str,
    require_str_tuple,
)
from durable_control.ports import FaultPoints

COMMAND = "progress_cancellation"


@dataclass(frozen=True, slots=True)
class RecordBlocked:
    """Request a diagnostics refresh for one cancellation member that still has blockers.

    Attributes:
        last_error_json: Optional serialized failure from a stop/reap attempt; None preserves the stored error.
        last_evidence_json: Optional serialized evidence explaining the blockage; None preserves stored evidence.
        retry_at_us: Next retry instant in Unix microseconds, or None when the caller has no timed retry.
        intervention_required: Whether a human/operator must intervene.

    Example:
        When run-novel7-ch12's process group is still populated, P4 submits the observed containment error and a bounded retry_at_us; this request updates blockage diagnostics but never completes the member even if blockers clear before execution."""

    last_error_json: str | None = None
    last_evidence_json: str | None = None
    retry_at_us: int | None = None
    intervention_required: bool = False


@dataclass(frozen=True, slots=True)
class CompleteMember:
    """Request completion only when the member Run has no remaining duties.

    Example:
        P4 submits this after the Worker is reaped, obligations are resolved, and terminal publication can complete; if blockers remain, the command raises PreconditionFailed rather than converting the request into a blocked refresh."""


@dataclass(frozen=True, slots=True)
class ExpireRemoteStop:
    """Request the special completion path for a confirmable remote-stop member whose persisted deadline has expired.

    Example:
        The host probe loop submits this after the run-novel7-ch12 remote-stop deadline; the command rechecks deadline eligibility and publishes the dedicated REMOTE_STOP_UNCONFIRMED terminal exit."""


ProgressRequest = RecordBlocked | CompleteMember | ExpireRemoteStop


@dataclass(frozen=True, slots=True)
class ProgressResult:
    """Report one member's progress and any terminal result folded into the completion transaction.

    Attributes:
        cancellation_id: Cancellation operation containing the member.
        run_id: Member Run identity.
        completed_member: True only when the completion protocol transitioned the member.
        completed_cancellation: True when this transition left no active members in the operation.
        blockers: Current blocker strings; empty when none remain or completion succeeds.
        outcome: APPLIED/NO_CHANGE or REPLAYED command envelope.
        terminal: Full terminal publication folded into this call, including settled Wait IDs; None when no new terminal publication occurred.

    Example:
        Recording a still-populated process-group blockage returns completed_member=False with a blocker string; completing the last run-novel7-ch12 member may return completed_cancellation=True and the terminal result."""

    cancellation_id: str
    run_id: str
    completed_member: bool
    completed_cancellation: bool
    blockers: tuple[str, ...]
    outcome: CommandOutcome
    terminal: terminal_command.TerminalizeResult | None = None


def open_progress_cancellation(
    database: ControlDatabase,
    request: ProgressRequest,
    *,
    cancellation_id: str,
    run_id: str,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ProgressResult:
    """Run a cancellation-member progress request in a command-owned transaction.

    Args:
        database: Durable control database.
        request: ``RecordBlocked``, ``CompleteMember``, or ``ExpireRemoteStop`` intent.
        cancellation_id: Cancellation operation containing the member.
        run_id: Member Run being advanced.
        now_us: Caller-supplied instant for events, terminal publication, and deadlines.
        faults: Optional named write fault injector.

    Returns:
        ``ProgressResult`` from the committed request. Record-blocked requests can return NO_CHANGE; identical single-shot completion replays its receipt.

    Raises:
        PreconditionFailed: The member is absent/completed, blockers remain for ordinary completion, or remote-stop expiry is not yet eligible.
        ReceiptCorrupted: An exact completion retry has a malformed stored result.

    Example:
        The Engine's P4 settlement phase submits ``RecordBlocked`` when EMPTY proof is unavailable, then submits ``CompleteMember`` once the Run has no outstanding duties."""
    return internals.commit(
        database,
        lambda connection: progress_cancellation_participant(
            connection,
            request,
            cancellation_id=cancellation_id,
            run_id=run_id,
            now_us=now_us,
            faults=faults,
        ),
    )


def progress_cancellation_participant(
    connection: sqlite3.Connection,
    request: ProgressRequest,
    *,
    cancellation_id: str,
    run_id: str,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ProgressResult:
    """Advance one cancellation member inside the caller-owned transaction.

    Args:
        connection: Caller-owned write transaction; this participant does not commit or roll back.
        request: Closed protocol intent: diagnostics refresh, ordinary completion, or remote-stop expiry.
        cancellation_id: Operation identity.
        run_id: Member Run identity.
        now_us: Caller-supplied event and terminal instant.
        faults: Optional named write fault injector.

    Returns:
        ``ProgressResult`` with blockers and completion flags; exact completion replay returns the stored result with a replay envelope.

    Raises:
        PreconditionFailed: The member is absent/already complete, ordinary completion still has blockers, or remote-stop deadline/capability checks fail.
        ReceiptCorrupted: An exact completion retry has a malformed stored result.

    Example:
        ``RecordBlocked`` can return NO_CHANGE with no blockers after cleanup; the caller then explicitly issues ``CompleteMember`` to preserve its declared intent."""
    if isinstance(request, RecordBlocked):
        return _record_blocked(
            connection,
            faults,
            request,
            cancellation_id=cancellation_id,
            run_id=run_id,
            now_us=now_us,
        )
    return _complete_member_request(
        connection, faults, cancellation_id=cancellation_id, run_id=run_id, now_us=now_us,
        expire_remote_stop=isinstance(request, ExpireRemoteStop),
    )


# --------------------------------------------------------------------------- #
# RecordBlocked: monotonic refresh, no receipt
# --------------------------------------------------------------------------- #


def _record_blocked(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: RecordBlocked,
    *,
    cancellation_id: str,
    run_id: str,
    now_us: int,
) -> ProgressResult:
    """Persist changed blocker diagnostics while leaving member completion to a separate request.

    Args:
        connection: Caller-owned transaction.
        faults: Named write injector.
        request: New retry instant, intervention flag, and optional error/evidence JSON.
        cancellation_id: Cancellation operation identity.
        run_id: Active member Run.
        now_us: Event timestamp.

    Returns:
        ProgressResult with completed flags false and the current blocker tuple; returns NO_CHANGE when blockers cleared or diagnostics are identical.

    Raises:
        PreconditionFailed: Member does not exist or is already completed.

    Example:
        A blocked chapter Worker reap stores its populated-containment evidence and next retry instant; if P4 has already removed the blocker, the result tells it to submit CompleteMember explicitly."""
    member_row = _load_active_member(connection, cancellation_id, run_id)
    blockers = cancellation_mechanics.member_completion_blockers(
        connection, cancellation_id=cancellation_id, run_id=run_id
    )
    if not blockers:
        return ProgressResult(
            cancellation_id=cancellation_id,
            run_id=run_id,
            completed_member=False,
            completed_cancellation=False,
            blockers=(),
            outcome=CommandOutcome.no_change(
                internals.read_activity_version(connection)
            ),
        )
    if not _diagnostics_change(member_row, request):
        return ProgressResult(
            cancellation_id=cancellation_id,
            run_id=run_id,
            completed_member=False,
            completed_cancellation=False,
            blockers=blockers,
            outcome=CommandOutcome.no_change(
                internals.read_activity_version(connection)
            ),
        )
    _write_diagnostics(connection, faults, member_row=member_row, request=request)
    run_row = internals.load_run_row(connection, run_id)
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=f"{cancellation_id}:{run_id}:blocked:{now_us}",
        event_type=EventType.CANCELLATION_BLOCKED,
        run_id=run_id,
        cancellation_id=cancellation_id,
        aggregate_version=int(run_row["version"]),
        occurred_at_us=now_us,
        payload={
            "blockers": list(blockers),
            "retry_at_us": request.retry_at_us,
            "intervention_required": request.intervention_required,
        },
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    return ProgressResult(
        cancellation_id=cancellation_id,
        run_id=run_id,
        completed_member=False,
        completed_cancellation=False,
        blockers=blockers,
        outcome=CommandOutcome.applied(activity),
    )


def _diagnostics_change(member_row: sqlite3.Row, request: RecordBlocked) -> bool:
    """Check whether the proposed blockage values would change persisted member state.

    Args:
        member_row: Current cancellation-member row.
        request: Proposed retry time/intervention flag and optional error/evidence JSON.

    Returns:
        True if retry_at_us, intervention_required, or a supplied non-None error/evidence value differs; false when the request would preserve current diagnostics.

    Example:
        Changing retry_at_us from 10,000,000 to 12,000,000 is a real projection/wakeup change even if last_error_json is unchanged; a None error field preserves the stored error."""
    stored_retry = member_row["retry_at_us"]
    stored_retry = None if stored_retry is None else int(stored_retry)
    if stored_retry != request.retry_at_us:
        return True
    if bool(int(member_row["intervention_required"])) != request.intervention_required:
        return True
    if request.last_error_json is not None and (
        str(member_row["last_error_json"]) != request.last_error_json
    ):
        return True
    if request.last_evidence_json is not None and (
        str(member_row["last_evidence_json"]) != request.last_evidence_json
    ):
        return True
    return False


def _write_diagnostics(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    member_row: sqlite3.Row,
    request: RecordBlocked,
) -> None:
    """Write blocker evidence, retry scheduling, and intervention status for an active member.

    Args:
        connection: Caller-owned transaction.
        faults: FaultPoints checked at progress_cancellation.record_diagnostics.
        member_row: Previously loaded active cancellation-member row.
        request: Values to persist; None error/evidence preserve prior JSON via COALESCE.

    Returns:
        None after updating candidacy_version and the member diagnostics.

    Example:
        When the chapter process group still has a live PID, P4 persists its latest evidence and bounded retry instant so the next host cycle can resume from database state."""
    faults.check(f"{COMMAND}.record_diagnostics")
    connection.execute(
        """
        UPDATE durable_cancellation_members
           SET candidacy_version = ?, last_error_json = COALESCE(?, last_error_json),
               last_evidence_json = COALESCE(?, last_evidence_json),
               retry_at_us = ?, intervention_required = ?
         WHERE cancellation_id = ? AND run_id = ? AND state = ?
        """,
        (
            internals.candidacy_stamp(connection),
            request.last_error_json,
            request.last_evidence_json,
            request.retry_at_us,
            1 if request.intervention_required else 0,
            str(member_row["cancellation_id"]),
            str(member_row["run_id"]),
            str(CancellationState.ACTIVE),
        ),
    )


# --------------------------------------------------------------------------- #
# CompleteMember: single-shot transition, receipt-backed
# --------------------------------------------------------------------------- #


def _complete_member_request(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    cancellation_id: str,
    run_id: str,
    now_us: int,
    expire_remote_stop: bool = False,
) -> ProgressResult:
    """Classify the completion submission before checking current member state, then complete or replay it.

    Args:
        connection: Caller-owned transaction.
        faults: Named write injector for terminal/member/event/receipt writes.
        cancellation_id: Cancellation operation identity.
        run_id: Active member Run identity.
        now_us: Completion timestamp.
        expire_remote_stop: True only for the deadline-expiry protocol; it uses a distinct receipt identity and dedicated terminal exit.

    Returns:
        ProgressResult with completed flags and optional folded terminal publication; same completion identity/content replays after the member is already complete.

    Raises:
        PreconditionFailed: Member is absent, normal completion has blockers, or remote-stop expiry is not eligible. It does not downgrade a completion request to RecordBlocked.

    Example:
        After the first CompleteMember commit terminalizes run-novel7-ch12, a retry with the same cancellation/run IDs replays its original settled Wait IDs even though the member is no longer ACTIVE."""
    submission = CompletionSubmission(cancellation_id=cancellation_id, run_id=run_id)
    identity = SubmissionIdentity.of(
        COMMAND, *CONTRACT.identity_components(submission),
        "remote-stop-expiry" if expire_remote_stop else "completion"
    )
    content = ContentDigest.of(CONTRACT.content(submission))
    decision = classify_submission(connection, identity, content)
    if isinstance(decision, Replay):
        return _decode_result(
            decision.result_payload, outcome=replayed_envelope(connection, decision)
        )

    _load_active_member(connection, cancellation_id, run_id)
    blockers = cancellation_mechanics.member_completion_blockers(
        connection, cancellation_id=cancellation_id, run_id=run_id
    )
    if blockers:
        remote_only = (
            expire_remote_stop and len(blockers) == 1
            and blockers[0].startswith("remote cancellation is unconfirmed")
        )
        if not remote_only:
            raise PreconditionFailed(
            f"member ({cancellation_id!r}, {run_id!r}) cannot complete: "
            f"{'; '.join(blockers)}"
            )
    if expire_remote_stop:
        terminal_command.require_remote_stop_expiry(connection, run_id, now_us=now_us)
    completed_operation, terminal = _complete(
        connection, faults, cancellation_id=cancellation_id, run_id=run_id, now_us=now_us,
        expire_remote_stop=expire_remote_stop,
    )
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=f"{cancellation_id}:{run_id}:completed",
        event_type=EventType.CANCELLATION_PROGRESSED,
        run_id=run_id,
        cancellation_id=cancellation_id,
        aggregate_version=int(internals.load_run_row(connection, run_id)["version"]),
        occurred_at_us=now_us,
        payload={"completed_cancellation": completed_operation},
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = ProgressResult(
        cancellation_id=cancellation_id,
        run_id=run_id,
        completed_member=True,
        completed_cancellation=completed_operation,
        blockers=(),
        outcome=CommandOutcome.applied(activity),
        terminal=terminal,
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


def _encode_result(result: ProgressResult) -> dict[str, object]:
    """Serialize every business field needed to replay member completion.

    Args:
        result: ProgressResult produced by the accepted completion.

    Returns:
        JSON-compatible mapping of cancellation/run IDs, both completion flags, blocker tuple as a list, and full optional folded terminal result.

    Example:
        The receipt for completing a chapter member stores its terminal verdict and settled approval Wait IDs so a lost reply can be reconstructed without querying current Wait rows."""
    return {
        "cancellation_id": result.cancellation_id,
        "run_id": result.run_id,
        "completed_member": result.completed_member,
        "completed_cancellation": result.completed_cancellation,
        "blockers": list(result.blockers),
        "terminal": terminal_command.encode_folded_terminal(result.terminal),
    }


@dataclass(frozen=True, slots=True)
class CompletionSubmission:
    """Semantic identity/content for one member completion receipt.

    Attributes:
        cancellation_id: Cancellation operation being progressed.
        run_id: Member Run being completed.

    Example:
        Completing run-novel7-ch12 under cancellation cancel-ch12 uses the same CompletionSubmission on retry, so its original completion result is replayed."""

    cancellation_id: str
    run_id: str


#: What a completion is addressed by, and what makes it *this* completion.
#:
#: The ``"completion"`` suffix on the key separates this branch from the
#: diagnostics branch, which writes no receipt at all.
CONTRACT = canonical.SubmissionContract.of(
    command_kind=COMMAND,
    request_type=CompletionSubmission,
    identity_paths=("cancellation_id", "run_id"),
    exclusions={},
)


def _decode_result(
    payload: Mapping[str, Any], *, outcome: CommandOutcome
) -> ProgressResult:
    """Reconstruct a ProgressResult from the stored completion receipt.

    Args:
        payload: Decoded mapping stored by _encode_result.
        outcome: Current command envelope, marked REPLAYED by receipt classification.

    Returns:
        ProgressResult with stored completion flags, blockers, and complete optional terminal publication.

    Raises:
        ReceiptCorrupted: Keys or values do not match the receipt schema or nested terminal result.

    Example:
        Retrying a completed chapter member returns the terminal publication captured by the first completion, not a later query of operation state."""
    context = f"{COMMAND} receipt"
    require_exact_keys(
        payload,
        expected=frozenset(
            {
                "cancellation_id",
                "run_id",
                "completed_member",
                "completed_cancellation",
                "blockers",
                "terminal",
            }
        ),
        context=context,
    )
    return ProgressResult(
        cancellation_id=require_str(payload, "cancellation_id", context=context),
        run_id=require_str(payload, "run_id", context=context),
        completed_member=require_bool(payload, "completed_member", context=context),
        completed_cancellation=require_bool(
            payload, "completed_cancellation", context=context
        ),
        blockers=require_str_tuple(payload, "blockers", context=context),
        outcome=outcome,
        terminal=terminal_command.decode_folded_terminal(
            payload["terminal"],
            current_version=outcome.activity_version,
            context=context,
        ),
    )


def _load_active_member(
    connection: sqlite3.Connection, cancellation_id: str, run_id: str
) -> sqlite3.Row:
    """Load a cancellation member and require it is still ACTIVE for a first completion/diagnostic write.

    Args:
        connection: Caller-owned transaction.
        cancellation_id: Operation identity.
        run_id: Member Run identity.

    Returns:
        Persisted ACTIVE member sqlite3.Row.

    Raises:
        PreconditionFailed: No matching member exists or it has already reached COMPLETED.

    Example:
        A new completion checks ACTIVE here; an identical accepted retry is classified by its receipt before this helper is called."""
    row = connection.execute(
        """
        SELECT * FROM durable_cancellation_members
         WHERE cancellation_id = ? AND run_id = ?
        """,
        (cancellation_id, run_id),
    ).fetchone()
    if row is None:
        raise PreconditionFailed(f"member ({cancellation_id!r}, {run_id!r}) does not exist")
    if CancellationState(str(row["state"])) is CancellationState.COMPLETED:
        raise PreconditionFailed("member has already completed")
    return row


def _complete(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    cancellation_id: str,
    run_id: str,
    now_us: int,
    expire_remote_stop: bool = False,
) -> tuple[bool, terminal_command.TerminalizeResult | None]:
    """Complete an unblocked member and publish its Run through the shared terminal command when needed.

    Args:
        connection: Caller-owned transaction.
        faults: Shared fault injector.
        cancellation_id: Operation identity.
        run_id: Member Run.
        now_us: Timestamp for terminalization and membership writes.
        expire_remote_stop: Selects the REMOTE_STOP_UNCONFIRMED terminal exit for an eligible deadline-expired confirmable stop.

    Returns:
        Pair of operation-complete bool and optional TerminalizeResult; already-terminal Runs close membership only after checking their reaped groups.

    Raises:
        PreconditionFailed: Terminalization or completion evidence is not valid for the current Run/member state.

    Example:
        If the chapter Run is not terminal, the shared terminalize participant publishes it and completes the member atomically; if it is already terminal, the helper closes membership using persisted reaped-group evidence."""
    run_row = internals.load_run_row(connection, run_id)
    terminal: terminal_command.TerminalizeResult | None = None
    if RunStage(str(run_row["stage"])) is not RunStage.TERMINAL:
        terminal = terminal_command.terminalize_run_participant(
            connection,
            terminal_command.TerminalizeRequest(run_id=run_id),
            now_us=now_us,
            faults=faults,
            exit=(terminal_command.TerminalExit.REMOTE_STOP_UNCONFIRMED
                  if expire_remote_stop else None),
        )
    else:
        _close_member_of_terminal_run(
            connection, faults, run_row=run_row, cancellation_id=cancellation_id, now_us=now_us
        )
    cancellation_mechanics.complete_operation_if_drained(
        connection, faults, command=COMMAND, cancellation_id=cancellation_id, now_us=now_us
    )
    return _operation_is_complete(connection, cancellation_id), terminal


def _operation_is_complete(
    connection: sqlite3.Connection, cancellation_id: str
) -> bool:
    """Check whether a cancellation operation's persisted state is COMPLETED.

    Args:
        connection: Caller-owned transaction.
        cancellation_id: Operation identity.

    Returns:
        True when a row exists and its state is COMPLETED; false for missing or still-active operations.

    Example:
        After the final chapter member is completed, this check supplies completed_cancellation=True in the ProgressResult."""
    row = connection.execute(
        "SELECT state FROM durable_cancellations WHERE cancellation_id = ?",
        (cancellation_id,),
    ).fetchone()
    return (
        row is not None
        and CancellationState(str(row["state"])) is CancellationState.COMPLETED
    )


def _close_member_of_terminal_run(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    run_row: sqlite3.Row,
    cancellation_id: str,
    now_us: int,
) -> None:
    """Close cancellation membership when the Run became terminal before the scope drained.

    Args:
        connection: Caller-owned transaction.
        faults: Fault injector passed to cancellation membership mechanics.
        run_row: Already terminal Run row.
        cancellation_id: Operation containing its member.
        now_us: Completion evidence timestamp.

    Returns:
        None after member completion is supported by the Run's terminal version and persisted REAPED execution groups.

    Example:
        A chapter Handler may publish success before another cancellation member drains; later P4 uses the reaped-group evidence to close the already-terminal chapter member without republishing its verdict."""
    run_id = str(run_row["run_id"])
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
            terminal_version=int(run_row["version"]),
            verdict=Verdict(str(run_row["verdict"])),
            reaped_group_ids=tuple(str(row[0]) for row in reaped),
        ),
        now_us=now_us,
    )
