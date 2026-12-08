"""``request_cancel``: accept one cancellation request in a single write transaction.

There is no volatile in-memory signal waiting for a tick: the request, the
operation, the whole scope snapshot and the admission closure all commit
together, so a restart immediately after this commit discovers every stop
obligation from the database alone.

Write set: the immutable Request receipt, a new Cancellation or a tightening of
the existing one, the complete Member scope materialised from the LIVE Ownership
closure, each non-terminal member's closed admission (CANCELLING stage, withdrawn
Wait round, stop intent on its Group), the fixed cutoff identities, one event,
and the activity version.

The Member set this transaction materialises *is* the scope. A child whose
creation commits first is included; a child whose creation commits later is
rejected because its owner's admission is already closed. No global transaction
sequence number is needed to decide which happened.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Mapping

from control_plane.database import ControlDatabase
from durable_control.errors import PreconditionFailed
from durable_control.model.enums import (
    CancellationMode,
    CancellationState,
    DesiredStop,
    EventType,
    GroupStage,
    RequestDisposition,
    RunStage,
    StopReason,
    WaitCancelReason,
    WaitConclusion,
)
from durable_control.model.evidence import digest_of
from durable_control.persistence import (
    canonical,
    cancellation_mechanics,
    internals,
)
from durable_control.persistence.cancellation_mechanics import MemberSpec
from durable_control.persistence.commands import cancel_wait_generation as cancel_round
from durable_control.persistence.commands import request_group_stop as stop_command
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
    require_optional_str,
    require_str,
    require_str_tuple,
)
from durable_control.ports import FaultPoints

COMMAND = "request_cancel"

_DESIRED_STOP_FOR_MODE = {
    CancellationMode.GRACEFUL: DesiredStop.GRACEFUL,
    CancellationMode.FORCE: DesiredStop.FORCE,
}


@dataclass(frozen=True, slots=True)
class CancelRequest:
    """One caller's cancellation request.

    Attributes:
        request_id: Caller-stable idempotency key. Reusing it with changed
            semantic content raises ``IdempotencyConflict``.
        requested_by: Principal whose request is recorded in the receipt.
        target_run_id: Root Run whose live ownership closure is frozen as the
            cancellation scope.
        requested_mode: Stop strength; a later request may strengthen but never
            weaken the active operation.
        cause_json: Canonical JSON text explaining why the caller requested stop.
        cancellation_id: Stable id for a newly accepted operation; an active
            operation may instead be joined.
        requested_deadline_at_us: Absolute grace deadline in Unix microseconds,
            or ``None`` when the request has no grace deadline.
        event_id: Optional audit-event id supplied by the caller.

    Example:
        The chapter-export flow submits ``CancelRequest`` with request id
        ``cancel-request-novel7-ch12-1``, requester ``principal-novel7``, target
        ``run-novel7-ch12-export``, GRACEFUL mode, and deadline ``4_000_000``.
        Reusing that request id with the same target, mode, cause and deadline
        returns its original receipt without writing again.
    """

    request_id: str
    requested_by: str
    target_run_id: str
    requested_mode: CancellationMode
    cause_json: str
    cancellation_id: str
    requested_deadline_at_us: int | None = None
    event_id: str | None = None

    def digest(self) -> str:
        """Digest the cancellation facts stored in the request row.

    Returns:
        Lowercase 64-character SHA-256 digest of ``requested_by``,
        ``target_run_id``, ``requested_mode``, ``requested_deadline_at_us`` and
        ``cause_json``. It excludes ``request_id``, ``cancellation_id`` and
        ``event_id``; the submission receipt's separate content digest compares
        all CONTRACT fields, including the proposed cancellation id.

    Example:
        For ``run-novel7-ch12-export``, retrying the same requester, mode, deadline
        and cause preserves this request-row digest. Changing GRACEFUL to FORCE
        changes it; changing only the cancellation id leaves this helper's digest
        unchanged but conflicts with the separate submission content digest.
    """
        return digest_of(
            "|".join(
                [
                    self.requested_by,
                    self.target_run_id,
                    str(self.requested_mode),
                    str(self.requested_deadline_at_us),
                    self.cause_json,
                ]
            )
        )


@dataclass(frozen=True, slots=True)
class CancelRequestResult:
    """The stable receipt returned to the requester.

    Attributes:
        request_id: Stable id from the submitted request.
        disposition: Whether this request created an operation, joined one,
            replayed its receipt, or found the target already terminal.
        cancellation_id: Operation id, or ``None`` when no operation was needed.
        member_run_ids: Frozen scope membership ordered as persisted by the command.
        outcome: Commit envelope, including replay status and activity version.

    Example:
        The first chapter-export request has
        ``request_id="cancel-request-novel7-ch12-1"``,
        disposition ``ACCEPTED_NEW`` and cancellation id
        ``cancel-run-novel7-ch12-export-1``. Its member IDs freeze the target's
        live ownership closure; replay keeps those fields and reports a REPLAYED
        command outcome.
    """

    request_id: str
    disposition: RequestDisposition
    cancellation_id: str | None
    member_run_ids: tuple[str, ...]
    outcome: CommandOutcome


def open_request_cancel(
    database: ControlDatabase,
    request: CancelRequest,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> CancelRequestResult:
    """Run :func:`request_cancel_participant` in its own short transaction.

    Args:
        database: Control database whose transaction owns the request receipt,
            operation, scope snapshot, event and activity-version increment.
        request: Request to accept, join, replay or classify as already terminal.
        now_us: One caller-provided UTC instant in Unix microseconds, reused for
            deadline decisions in this transaction.
        faults: Optional test seam checked immediately before each distinct write.

    Returns:
        Stable receipt containing disposition, operation id, frozen member ids
        and the command commit envelope.

    Raises:
        IdempotencyConflict: If ``request_id`` was previously accepted with
            different cancellation content.
        PreconditionFailed: If the target Run does not exist.
        ReceiptCorrupted: If an exact retry's stored cancellation result is malformed.

    Example:
        After claiming ``run-novel7-ch12-export``, the caller submits its
        GRACEFUL request with deadline ``4_000_000`` through this wrapper. The
        receipt is ``ACCEPTED_NEW`` and names the frozen scope; replaying the same
        request returns that receipt without changing the snapshot.
    """
    return internals.commit(
        database,
        lambda connection: request_cancel_participant(
            connection, request, now_us=now_us, faults=faults
        ),
    )


def request_cancel_participant(
    connection: sqlite3.Connection,
    request: CancelRequest,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> CancelRequestResult:
    """Accept one cancellation request inside the caller's transaction.

    Args:
        connection: Caller-owned SQLite transaction. This participant neither
            commits nor opens another connection.
        request: Cancellation request whose identity and content are classified
            before any state change.
        now_us: Caller-supplied UTC instant in Unix microseconds used for all
            deadlines and timestamps written by this command.
        faults: Test seam checked before each write in the transaction.

    Returns:
        Stable receipt: a new operation, a join to an active operation, a replay,
        or ``ALREADY_TERMINAL`` when the target has nothing left to cancel.

    Raises:
        IdempotencyConflict: If the same ``request_id`` was accepted with
            different content.
        PreconditionFailed: If the target Run does not exist.
        ReceiptCorrupted: If an exact retry's stored cancellation result is malformed.

    Example:
        The first GRACEFUL request for ``run-novel7-ch12-export`` returns
        ``ACCEPTED_NEW``. Reusing ``cancel-request-novel7-ch12-1`` with FORCE
        changes content and raises ``IdempotencyConflict`` before any write; the
        outer wrapper commits only after this participant returns normally.
    """
    identity = _identity(request)
    content = ContentDigest.of(_content(request))
    decision = classify_submission(connection, identity, content)
    if isinstance(decision, Replay):
        return _decode_result(
            decision.result_payload, outcome=replayed_envelope(connection, decision)
        )
    target = internals.load_run_row(connection, request.target_run_id)
    if RunStage(str(target["stage"])) is RunStage.TERMINAL:
        return _record_already_terminal(connection, faults, request, now_us=now_us)
    existing = _controlling_operation(connection, request.target_run_id)
    if existing is not None:
        return _join_existing(connection, faults, request, existing=existing, now_us=now_us)
    return _accept_new(connection, faults, request, now_us=now_us)


def _controlling_operation(
    connection: sqlite3.Connection, target_run_id: str
) -> sqlite3.Row | None:
    """Find the ACTIVE cancellation that already owns the target Run's cleanup.

    Rooted targets and non-delegated members of an ancestor scope share one
    controlling operation; the command must never create two independent cleanup
    controllers for the same Run.

    Args:
        connection: Caller-owned cancellation transaction. Shape:
            ``sqlite3.Connection``.
        target_run_id: Run receiving the request. Shape: ``str``.

    Returns:
        Active cancellation row that controls this target, or ``None`` if no current
        operation controls it.

    Example:
        If ``cancel-run-novel7-ch12-agent-1`` already covers child ``run-novel7-ch12-export``, a request aimed at
        ``run-novel7-ch12-export`` finds that operation instead of creating a second cancellation.
    """
    rooted = cancellation_mechanics.active_cancellation_for(connection, target_run_id)
    if rooted is not None:
        return rooted
    member = cancellation_mechanics.active_member_for(connection, target_run_id)
    if member is None:
        return None
    return connection.execute(
        "SELECT * FROM durable_cancellations WHERE cancellation_id = ? AND state = ?",
        (str(member["cancellation_id"]), str(CancellationState.ACTIVE)),
    ).fetchone()


def _identity(request: CancelRequest) -> SubmissionIdentity:
    """Build the cancellation submission identity from the caller's stable request id.

    Args:
        request: Immutable cancellation request. Shape: ``CancelRequest``.

    Returns:
        ``SubmissionIdentity`` keyed by command ``request_cancel`` and the exact
        ``request_id``; target and mode are checked as request content.

    Example:
        The chapter-export request with id ``cancel-request-novel7-ch12-1`` has the same identity on exact
        replay; changing its stop mode to FORCE is a content conflict under ``cancel-request-novel7-ch12-1``.
    """
    return SubmissionIdentity.of(COMMAND, request.request_id)


#: What a cancellation request is addressed by, and what makes it *this* one.
CONTRACT = canonical.SubmissionContract.of(
    command_kind=COMMAND,
    request_type=CancelRequest,
    identity_paths=("request_id",),
    exclusions={"event_id": "audit identifier; names the record, not the fact"},
)


def _content(request: CancelRequest) -> dict[str, object]:
    """Canonicalize every semantic field that determines this cancellation request.

    Args:
        request: Request carrying requester, target, stop mode, optional deadline,
            cause and proposed cancellation id. Shape: ``CancelRequest``.

    Returns:
        Canonical mapping of those semantic fields for receipt comparison. The
        separate audit ``event_id`` is not request meaning.

    Example:
        The chapter-export flow ``cancel-request-novel7-ch12-1`` request for ``run-novel7-ch12-export`` records principal-novel7, GRACEFUL,
        deadline ``4_000_000``, cause text ``stop chapter export`` and ``cancel-run-novel7-ch12-export-1``; reusing the request id
        with FORCE changes this mapping and is rejected.
    """
    return CONTRACT.content(request)


def _encode_result(result: CancelRequestResult) -> dict[str, object]:
    """Encode the first accepted cancellation result into its receipt body.

    Args:
        result: Result produced by request_cancel. Shape: ``CancelRequestResult``.

    Returns:
        JSON-compatible mapping with request id, disposition, nullable cancellation
        id and the ordered tuple of materialized member Run ids encoded as a list.

    Example:
        The chapter-export flow request ``cancel-request-novel7-ch12-1`` on ``run-novel7-ch12-export`` encodes its ACCEPTED_NEW disposition,
        ``cancel-run-novel7-ch12-export-1`` id and the exact member ids captured when the scope opened.
    """
    return {
        "request_id": result.request_id,
        "disposition": str(result.disposition),
        "cancellation_id": result.cancellation_id,
        "member_run_ids": list(result.member_run_ids),
    }


def _decode_result(
    payload: Mapping[str, Any], *, outcome: CommandOutcome
) -> CancelRequestResult:
    """Rebuild the original cancellation result from a stored receipt payload.

    Args:
        payload: Receipt mapping with ``request_id``, ``disposition``,
            ``cancellation_id`` and ``member_run_ids``. Shape: ``Mapping[str, Any]``.
        outcome: APPLIED/REPLAYED envelope for this command invocation. Shape:
            ``CommandOutcome``.

    Returns:
        ``CancelRequestResult`` containing the original materialized member ids and
        the current receipt outcome; it does not recompute scope from today's Runs.

    Raises:
        ReceiptCorrupted if keys, types or disposition values do not match the
        stored command result contract.

    Example:
        Replaying the chapter-export flow's ``cancel-request-novel7-ch12-1`` returns the original ``cancel-run-novel7-ch12-export-1`` result and
        captured ``run-novel7-ch12-export`` scope even if unrelated state has since changed.
    """
    context = f"{COMMAND} receipt"
    require_exact_keys(
        payload,
        expected=frozenset(
            {"request_id", "disposition", "cancellation_id", "member_run_ids"}
        ),
        context=context,
    )
    return CancelRequestResult(
        request_id=require_str(payload, "request_id", context=context),
        disposition=require_enum(
            payload, "disposition", enum_type=RequestDisposition, context=context
        ),
        cancellation_id=require_optional_str(
            payload, "cancellation_id", context=context
        ),
        member_run_ids=require_str_tuple(payload, "member_run_ids", context=context),
        outcome=outcome,
    )


def _insert_request(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: CancelRequest,
    *,
    disposition: RequestDisposition,
    cancellation_id: str | None,
    now_us: int,
) -> None:
    """Persist the immutable request receipt after its operation outcome is known.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Injector for ``request_cancel.insert_request``. Shape:
            ``FaultPoints``.
        request: Submitted caller request. Shape: ``CancelRequest``.
        disposition: Accepted-new, joined, replay or already-terminal result. Shape:
            ``RequestDisposition``.
        cancellation_id: Operation id associated with this request, or ``None`` when
            target was already terminal. Shape: ``str | None``.
        now_us: Receipt acceptance instant. Shape: integer microseconds.

    Returns:
        ``None`` after the receipt insert; it commits only with the operation and
        scope writes in the caller's transaction.

    Example:
        The chapter-export flow's ``cancel-request-novel7-ch12-1`` receipt records ACCEPTED_NEW and ``cancel-run-novel7-ch12-export-1`` with the
        same commit that creates its scope; rollback leaves no receipt.
    """
    faults.check(f"{COMMAND}.insert_request")
    connection.execute(
        """
        INSERT INTO durable_cancellation_requests(
            request_id, request_digest, requested_by, target_run_id,
            requested_mode, requested_deadline_at_us, cause_json, cause_digest,
            disposition, cancellation_id, created_at_us
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            request.request_id,
            request.digest(),
            request.requested_by,
            request.target_run_id,
            str(request.requested_mode),
            request.requested_deadline_at_us,
            request.cause_json,
            digest_of(request.cause_json),
            str(disposition),
            cancellation_id,
            now_us,
        ),
    )


def _record_already_terminal(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: CancelRequest,
    *,
    now_us: int,
) -> CancelRequestResult:
    """Record a stable ALREADY_TERMINAL receipt without opening a cancellation operation.

    No Run verdict is rewritten and no cleanup membership is created because the
    target has already completed.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Receipt write-point injector. Shape: ``FaultPoints``.
        request: Request aimed at the terminal Run. Shape: ``CancelRequest``.
        now_us: Receipt instant. Shape: integer microseconds.

    Returns:
        ``CancelRequestResult`` with ALREADY_TERMINAL, no cancellation id and no
        member ids.

    Example:
        A new request ``cancel-request-novel7-ch12-after-terminal`` targeting terminal ``run-novel7-ch12-export`` receives
        ALREADY_TERMINAL; its accepted SUCCESS verdict remains unchanged.
    """
    _insert_request(
        connection,
        faults,
        request,
        disposition=RequestDisposition.ALREADY_TERMINAL,
        cancellation_id=None,
        now_us=now_us,
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = CancelRequestResult(
        request_id=request.request_id,
        disposition=RequestDisposition.ALREADY_TERMINAL,
        cancellation_id=None,
        member_run_ids=(),
        outcome=CommandOutcome.applied(activity),
    )
    record_submission(
        connection,
        faults,
        identity=_identity(request),
        content=ContentDigest.of(_content(request)),
        result_payload=_encode_result(result),
        outcome=result.outcome,
        now_us=now_us,
    )
    return result


def _accept_new(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: CancelRequest,
    *,
    now_us: int,
) -> CancelRequestResult:
    """Create a cancellation operation, freeze its scope and apply the first stop requirements.

    All request, operation, member, Run and event writes remain in the caller's single
    transaction. Existing delegated scopes are referenced rather than duplicated.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Injector for each operation/member/Run/event write. Shape:
            ``FaultPoints``.
        request: New cancellation request with target and stop strength. Shape:
            ``CancelRequest``.
        now_us: Acceptance instant used for scope and deadlines. Shape: integer
            microseconds.

    Returns:
        ``CancelRequestResult`` with ACCEPTED_NEW, created operation id and frozen
        member Run ids.

    Example:
        The chapter-export flow's first ``cancel-request-novel7-ch12-1`` GRACEFUL request on ``run-novel7-ch12-export`` creates
        ``cancel-run-novel7-ch12-export-1`` and records its scope before the transaction commits.
    """
    _insert_request(
        connection,
        faults,
        request,
        disposition=RequestDisposition.ACCEPTED_NEW,
        cancellation_id=request.cancellation_id,
        now_us=now_us,
    )
    _insert_cancellation(connection, faults, request, now_us=now_us)
    members = _materialise_scope(connection, faults, request, now_us=now_us)
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=request.event_id or f"{request.request_id}:accepted",
        event_type=EventType.RUN_CANCEL_REQUESTED,
        run_id=request.target_run_id,
        cancellation_id=request.cancellation_id,
        aggregate_version=1,
        occurred_at_us=now_us,
        payload={"mode": str(request.requested_mode), "members": list(members)},
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = CancelRequestResult(
        request_id=request.request_id,
        disposition=RequestDisposition.ACCEPTED_NEW,
        cancellation_id=request.cancellation_id,
        member_run_ids=members,
        outcome=CommandOutcome.applied(activity),
    )
    record_submission(
        connection,
        faults,
        identity=_identity(request),
        content=ContentDigest.of(_content(request)),
        result_payload=_encode_result(result),
        outcome=result.outcome,
        now_us=now_us,
    )
    return result


def _insert_cancellation(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: CancelRequest,
    *,
    now_us: int,
) -> None:
    """Insert the ACTIVE cancellation operation rooted at the requested Run.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Injector for ``request_cancel.insert_cancellation``. Shape:
            ``FaultPoints``.
        request: Request establishing root, operation id and stop requirement. Shape:
            ``CancelRequest``.
        now_us: Operation creation instant. Shape: integer microseconds.

    Returns:
        ``None`` after inserting the operation row; scope and receipt are written by
        sibling participants in the same transaction.

    Example:
        The chapter-export flow request creates ACTIVE operation ``cancel-run-novel7-ch12-export-1`` rooted at ``run-novel7-ch12-export``
        with the requested GRACEFUL mode and deadline.
    """
    faults.check(f"{COMMAND}.insert_cancellation")
    connection.execute(
        """
        INSERT INTO durable_cancellations(
            cancellation_id, target_run_id, state, root_mode,
            root_grace_deadline_at_us, primary_request_id, cause_json, cause_digest,
            accepted_at_us, updated_at_us, completed_at_us, version
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 1)
        """,
        (
            request.cancellation_id,
            request.target_run_id,
            str(CancellationState.ACTIVE),
            str(request.requested_mode),
            request.requested_deadline_at_us,
            request.request_id,
            request.cause_json,
            digest_of(request.cause_json),
            now_us,
            now_us,
        ),
    )


def _materialise_scope(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: CancelRequest,
    *,
    now_us: int,
) -> tuple[str, ...]:
    """Freeze the live ownership closure into cancellation members and close admission.

    Args:
        connection: Caller-owned transaction for the closure snapshot and writes.
            Shape: ``sqlite3.Connection``.
        faults: Member/admission write-point injector. Shape: ``FaultPoints``.
        request: Root target, stop mode and deadline for the scope. Shape:
            ``CancelRequest``.
        now_us: Scope acceptance instant. Shape: integer microseconds.

    Returns:
        Tuple of Run ids in the persisted member scope, ordered by depth then Run id.
        Later children are outside this frozen scope because admission is closed.

    Example:
        If ``run-novel7-ch12-agent`` owns ``run-novel7-ch12-export`` at acceptance, its new cancellation captures
        both member identities; a child created after acceptance cannot enter the
        operation because the owner is no longer admitting work.
    """
    scope = internals.live_ownership_closure(connection, request.target_run_id)
    placed: list[str] = []
    for run_id, depth in scope:
        delegated = _delegated_operation_for(connection, run_id, request.cancellation_id)
        spec = _member_spec_for(
            connection,
            run_id=run_id,
            depth=depth,
            delegated_cancellation_id=delegated,
            request=request,
        )
        cancellation_mechanics.insert_member(
            connection,
            faults,
            command=COMMAND,
            cancellation_id=request.cancellation_id,
            spec=spec,
        )
        if delegated is not None:
            _tighten_delegated_scope(connection, faults, delegated, request, now_us=now_us)
        else:
            _close_admission(connection, faults, run_id=run_id, request=request, now_us=now_us)
        placed.append(run_id)
    return tuple(placed)


def _delegated_operation_for(
    connection: sqlite3.Connection, run_id: str, cancellation_id: str
) -> str | None:
    """Find the ACTIVE cancellation delegated to this member by an ancestor scope.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        run_id: Member Run being placed in a new scope. Shape: ``str``.
        cancellation_id: Current operation id, excluded from the lookup. Shape:
            ``str``.

    Returns:
        Other controlling cancellation id, or ``None`` if this member has no
        delegated operation.

    Example:
        While ``cancel-run-novel7-ch12-agent-1`` already controls its child ``run-novel7-ch12-export``, materializing
        an ancestor scope for ``run-novel7-ch12-agent`` records that delegated operation instead of
        duplicating the child's subtree.
    """
    member = cancellation_mechanics.active_member_for(connection, run_id)
    if member is None:
        return None
    existing = str(member["cancellation_id"])
    return None if existing == cancellation_id else existing


def _member_spec_for(
    connection: sqlite3.Connection,
    *,
    run_id: str,
    depth: int,
    delegated_cancellation_id: str | None,
    request: CancelRequest,
) -> MemberSpec:
    """Fix a member's cutoff execution and its effective stop requirement at acceptance.

    Args:
        connection: Caller transaction used to read the Run/current Group. Shape:
            ``sqlite3.Connection``.
        run_id: Run included in the frozen scope. Shape: ``str``.
        depth: Ownership distance below the request root; root is zero. Shape: ``int``.
        delegated_cancellation_id: Existing operation already controlling this member,
            or ``None``. Shape: ``str | None``.
        request: New stop requirement to merge with the member's existing requirement.
            Shape: ``CancelRequest``.

    Returns:
        ``MemberSpec`` containing the fixed Attempt/Group cutoff, depth, delegated id
        and effective mode/deadline.

    Example:
        ``run-novel7-ch12-export`` at depth 1 under ``run-novel7-ch12-agent`` captures its then-current
        ``attempt-run-novel7-ch12-export-1``/``run-novel7-ch12-export-group-1`` cutoff so later retries cannot move cancellation scope.
    """
    run_row = internals.load_run_row(connection, run_id)
    attempt_id = (
        None if run_row["current_attempt_id"] is None else str(run_row["current_attempt_id"])
    )
    group_id = None
    if attempt_id is not None:
        group = connection.execute(
            "SELECT execution_group_id FROM durable_execution_groups WHERE attempt_id = ?",
            (attempt_id,),
        ).fetchone()
        group_id = None if group is None else str(group[0])
    return MemberSpec(
        run_id=run_id,
        depth=depth,
        cutoff_attempt_id=attempt_id,
        cutoff_execution_group_id=group_id,
        delegated_cancellation_id=delegated_cancellation_id,
        effective_mode=request.requested_mode,
        effective_grace_deadline_at_us=request.requested_deadline_at_us,
    )


def _tighten_delegated_scope(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    delegated_cancellation_id: str,
    request: CancelRequest,
    *,
    now_us: int,
) -> None:
    """Apply an ancestor request's stronger requirement to all unfinished delegated members.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Injector for member and stop-intent writes. Shape: ``FaultPoints``.
        delegated_cancellation_id: Existing child operation to tighten. Shape: ``str``.
        request: Ancestor request whose mode/deadline may strengthen the scope. Shape:
            ``CancelRequest``.
        now_us: Effective update instant. Shape: integer microseconds.

    Returns:
        ``None`` after strengthening unfinished members; a weaker request never
        downgrades their standing requirement.

    Example:
        A FORCE request on ``run-novel7-ch12-agent`` strengthens its delegated ``run-novel7-ch12-export`` subtree;
        an existing earlier FORCE deadline remains in force if a later GRACEFUL
        request arrives.
    """
    rows = connection.execute(
        """
        SELECT * FROM durable_cancellation_members
         WHERE cancellation_id = ? AND state = ?
        """,
        (delegated_cancellation_id, str(CancellationState.ACTIVE)),
    ).fetchall()
    for row in rows:
        cancellation_mechanics.tighten_member(
            connection,
            faults,
            command=COMMAND,
            member_row=row,
            mode=request.requested_mode,
            deadline_at_us=request.requested_deadline_at_us,
        )
    operation = connection.execute(
        "SELECT * FROM durable_cancellations WHERE cancellation_id = ?",
        (delegated_cancellation_id,),
    ).fetchone()
    if operation is not None:
        cancellation_mechanics.tighten_operation(
            connection,
            faults,
            command=COMMAND,
            cancellation_row=operation,
            mode=request.requested_mode,
            deadline_at_us=request.requested_deadline_at_us,
            now_us=now_us,
        )


def _close_admission(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    run_id: str,
    request: CancelRequest,
    now_us: int,
) -> None:
    """Close a member's execution/child admission and persist its effective stop intent.

    An already accepted verdict remains authoritative; cancellation adds cleanup work
    without moving that Run back to CANCELLING.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Injector for the Run/admission/stop-intent writes. Shape:
            ``FaultPoints``.
        run_id: Scope member being closed. Shape: ``str``.
        request: Cancellation request used to derive effective mode/deadline. Shape:
            ``CancelRequest``.
        now_us: Update instant. Shape: integer microseconds.

    Returns:
        ``None`` after applying the effective stop requirement when the member has
        an eligible Group. A terminal Run or a member without a current non-REAPED
        Group receives no new stop-intent write.

    Example:
        Accepting FORCE for RUNNING ``run-novel7-ch12-export`` moves it to
        CANCELLING and persists FORCE on
        ``run-novel7-ch12-export-group-1``; the later P3 cycle performs the stop.
    """
    run_row = internals.load_run_row(connection, run_id)
    stage = RunStage(str(run_row["stage"]))
    if stage is RunStage.TERMINAL:
        return
    if run_row["verdict"] is None:
        _enter_cancelling(connection, faults, run_row=run_row, now_us=now_us)
        _withdraw_round(connection, faults, run_row=run_row, now_us=now_us)
    _request_stop_on_current_group(
        connection,
        faults,
        run_row=run_row,
        mode=request.requested_mode,
        grace_deadline_at_us=request.requested_deadline_at_us,
        now_us=now_us,
    )


def _enter_cancelling(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    run_row: sqlite3.Row,
    now_us: int,
) -> None:
    """Move an undecided member Run to CANCELLING and clear its pending retry fields.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Injector for ``request_cancel.enter_cancelling``. Shape:
            ``FaultPoints``.
        run_row: Current member Run row. Shape: ``sqlite3.Row``.
        now_us: Cancellation acceptance instant. Shape: integer microseconds.

    Returns:
        ``None`` after the CAS update succeeds.

    Raises:
        PreconditionFailed if the Run version/stage changed before the update.

    Example:
        A RUNNING ``run-novel7-ch12-export`` with an arranged retry enters CANCELLING and loses that
        retry plan; stale row state aborts the whole cancellation transaction.
    """
    faults.check(f"{COMMAND}.enter_cancelling")
    cursor = connection.execute(
        """
        UPDATE durable_runs
           SET candidacy_version = ?, stage = ?, version = version + 1, updated_at_us = ?,
               retry_source_attempt_id = NULL, retry_not_before_at_us = NULL,
               retry_reason_code = NULL, retry_reason_ref = NULL
         WHERE run_id = ? AND version = ? AND verdict IS NULL
        """,
        (internals.candidacy_stamp(connection), str(RunStage.CANCELLING), now_us, str(run_row["run_id"]), int(run_row["version"])),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("member run changed before admission was closed")


def _withdraw_round(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    run_row: sqlite3.Row,
    now_us: int,
) -> None:
    """Withdraw this member's still-pending Wait round without cancelling its targets.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Wait mechanics fault injector. Shape: ``FaultPoints``.
        run_row: Member Run row as read before its cancellation transition. Shape:
            ``sqlite3.Row``.
        now_us: Withdrawal instant. Shape: integer microseconds.

    Returns:
        ``None``; if the current round has pending Waits, they are withdrawn atomically.

    Example:
        Cancelling a chapter Agent waiting on ``wait-export-result`` withdraws its
        Wait round; the child target is cancelled only when that child is independently in
        this ownership scope.
    """
    if int(run_row["wait_generation"]) == 0:
        return
    if WaitConclusion(str(run_row["wait_conclusion"])) is not WaitConclusion.PENDING:
        return
    cancel_round.cancel_wait_generation_participant(
        connection,
        waiter_run_id=str(run_row["run_id"]),
        expected_generation=int(run_row["wait_generation"]),
        reason=WaitCancelReason.PARENT_CANCELLED,
        now_us=now_us,
        faults=faults,
    )


def _request_stop_on_current_group(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    run_row: sqlite3.Row,
    mode: CancellationMode,
    grace_deadline_at_us: int | None,
    now_us: int,
) -> None:
    """Persist a stop intent on the member's fixed cutoff Group, without invoking the OS.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Stop-intent write-point injector. Shape: ``FaultPoints``.
        run_row: Member Run row identifying its current Attempt. Shape:
            ``sqlite3.Row``.
        mode: Effective stop strength after merging existing scope requirements.
            Shape: ``CancellationMode``.
        grace_deadline_at_us: Effective graceful deadline, or ``None``. Shape:
            ``int | None``.
        now_us: Intent timestamp. Shape: integer microseconds.

    Returns:
        ``None`` after persisting an intent for a current, non-REAPED Group; if the
        Run has no current Attempt or its Group is already REAPED, this helper is a
        no-op. P3 performs backend stop/observe outside database transactions.

    Example:
        The chapter-export flow's GRACEFUL request records the persisted deadline on ``run-novel7-ch12-export-group-1``; no
        process call happens until a later Engine P3 cycle.
    """
    attempt_id = run_row["current_attempt_id"]
    if attempt_id is None:
        return
    group = connection.execute(
        "SELECT * FROM durable_execution_groups WHERE attempt_id = ?", (str(attempt_id),)
    ).fetchone()
    if group is None or GroupStage(str(group["stage"])) is GroupStage.REAPED:
        return
    stop_command.request_group_stop_participant(
        connection,
        execution_group_id=str(group["execution_group_id"]),
        desired_stop=_DESIRED_STOP_FOR_MODE[mode],
        stop_reason=StopReason.CANCELLATION,
        now_us=now_us,
        grace_deadline_at_us=grace_deadline_at_us,
        faults=faults,
    )


def _members_in_request_scope(
    connection: sqlite3.Connection,
    *,
    cancellation_id: str,
    request: CancelRequest,
    whole_scope: bool,
) -> tuple[sqlite3.Row, ...]:
    """Select ACTIVE operation members this request may strengthen.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        cancellation_id: Existing operation being joined. Shape: ``str``.
        request: New request determining target subtree and strength. Shape:
            ``CancelRequest``.
        whole_scope: True when the request targets the operation root; False when it
            targets one member subtree. Shape: ``bool``.

    Returns:
        Active member rows ordered by depth and Run id; completed members are omitted.

    Example:
        A stronger request against ``cancel-run-novel7-ch12-agent-1`` root selects all unfinished
        members; one aimed at descendant ``run-novel7-ch12-export`` selects its live subtree and leaves
        an unrelated sibling untouched.
    """
    rows = connection.execute(
        """
        SELECT * FROM durable_cancellation_members
         WHERE cancellation_id = ? AND state = ?
         ORDER BY depth, run_id
        """,
        (cancellation_id, str(CancellationState.ACTIVE)),
    ).fetchall()
    if whole_scope:
        return tuple(rows)
    subtree = {
        run_id
        for run_id, _ in internals.live_ownership_closure(connection, request.target_run_id)
    }
    return tuple(row for row in rows if str(row["run_id"]) in subtree)


def _effective_requirement(
    connection: sqlite3.Connection, *, cancellation_id: str, run_id: str
) -> tuple[CancellationMode, int | None]:
    """Read the strongest stop mode and earliest deadline currently standing for one member.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        cancellation_id: Operation containing the member. Shape: ``str``.
        run_id: Member Run whose requirement is read. Shape: ``str``.

    Returns:
        ``(CancellationMode, grace_deadline_at_us)`` for the effective requirement;
        deadline is ``None`` when no graceful deadline applies.

    Example:
        After ``cancel-run-novel7-ch12-export-1`` has GRACEFUL and a later FORCE request, this returns
        FORCE for ``run-novel7-ch12-export``; a subsequent weaker request cannot downgrade it.
    """
    row = connection.execute(
        """
        SELECT effective_mode, effective_grace_deadline_at_us
          FROM durable_cancellation_members
         WHERE cancellation_id = ? AND run_id = ?
        """,
        (cancellation_id, run_id),
    ).fetchone()
    deadline = row["effective_grace_deadline_at_us"]
    return (
        CancellationMode(str(row["effective_mode"])),
        None if deadline is None else int(deadline),
    )


def _join_existing(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    request: CancelRequest,
    *,
    existing: sqlite3.Row,
    now_us: int,
) -> CancelRequestResult:
    """Join the active operation already controlling the target and strengthen only authorized scope.

    Root-target requests tighten every unfinished member; descendant-target requests
    tighten that member's LIVE ownership subtree. No duplicate operation is created,
    and the merge uses the strongest mode and earliest deadline.

    Args:
        connection: Caller-owned transaction. Shape: ``sqlite3.Connection``.
        faults: Injector for scope/member/receipt writes. Shape: ``FaultPoints``.
        request: New request being accepted. Shape: ``CancelRequest``.
        existing: ACTIVE operation row found for the target. Shape: ``sqlite3.Row``.
        now_us: Join instant. Shape: integer microseconds.

    Returns:
        ``CancelRequestResult`` with JOINED disposition, existing cancellation id and
        the exact request scope represented in the receipt.

    Example:
        A second FORCE request ``cancel-request-novel7-ch12-force`` for ``run-novel7-ch12-export`` joins
        ``cancel-run-novel7-ch12-export-1`` and moves its grace deadline earlier without creating a
        second cancellation operation.
    """
    cancellation_id = str(existing["cancellation_id"])
    _insert_request(
        connection,
        faults,
        request,
        disposition=RequestDisposition.JOINED_EXISTING,
        cancellation_id=cancellation_id,
        now_us=now_us,
    )
    targets_root = str(existing["target_run_id"]) == request.target_run_id
    version = int(existing["version"])
    if targets_root:
        version = cancellation_mechanics.tighten_operation(
            connection,
            faults,
            command=COMMAND,
            cancellation_row=existing,
            mode=request.requested_mode,
            deadline_at_us=request.requested_deadline_at_us,
            now_us=now_us,
        )
    members = _members_in_request_scope(
        connection, cancellation_id=cancellation_id, request=request, whole_scope=targets_root
    )
    tightened: list[str] = []
    for member in members:
        cancellation_mechanics.tighten_member(
            connection,
            faults,
            command=COMMAND,
            member_row=member,
            mode=request.requested_mode,
            deadline_at_us=request.requested_deadline_at_us,
        )
        effective = _effective_requirement(
            connection, cancellation_id=cancellation_id, run_id=str(member["run_id"])
        )
        run_row = internals.load_run_row(connection, str(member["run_id"]))
        _request_stop_on_current_group(
            connection,
            faults,
            run_row=run_row,
            mode=effective[0],
            grace_deadline_at_us=effective[1],
            now_us=now_us,
        )
        tightened.append(str(member["run_id"]))
    internals.append_event(
        connection,
        faults,
        command=COMMAND,
        event_id=request.event_id or f"{request.request_id}:joined",
        event_type=EventType.RUN_CANCEL_REQUESTED,
        run_id=request.target_run_id,
        cancellation_id=cancellation_id,
        aggregate_version=version,
        occurred_at_us=now_us,
        payload={"mode": str(request.requested_mode), "joined": True},
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    result = CancelRequestResult(
        request_id=request.request_id,
        disposition=RequestDisposition.JOINED_EXISTING,
        cancellation_id=cancellation_id,
        member_run_ids=tuple(tightened),
        outcome=CommandOutcome.applied(activity),
    )
    record_submission(
        connection,
        faults,
        identity=_identity(request),
        content=ContentDigest.of(_content(request)),
        result_payload=_encode_result(result),
        outcome=result.outcome,
        now_us=now_us,
    )
    return result
