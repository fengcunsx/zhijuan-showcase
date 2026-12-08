"""Shared Wait and Barrier write mechanics.

Three commands change Wait state — ``suspend_with_waits`` opens a round,
``settle_wait`` answers a member, ``cancel_wait_generation`` withdraws one — and
``terminalize_run`` joins the second of those as a participant. They all go
through the functions here, so the aggregation rule, the stable winner selection
and the round's single immutable outcome exist in one place.

There is no fourth write entry point and no authoritative pending count: a round
is always recomputed from its member rows.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Mapping

from durable_control.errors import IdempotencyConflict, PreconditionFailed
from durable_control.model.barrier import (
    BarrierConclusion,
    BarrierMember,
    evaluate_barrier,
)
from durable_control.model.enums import (
    Acceptance,
    JoinMode,
    ResultKind,
    RunStage,
    StorageKind,
    WaitCancelReason,
    WaitConclusion,
    WaitKind,
    WaitResolutionKind,
    WaitState,
    WaitSubmissionSource,
)
from durable_control.model.evidence import canonical_json
from durable_control.model.wait import resolution_allowed_for, submission_source_for
from durable_control.persistence import internals
from durable_control.persistence.internals import ResultBody
from durable_control.persistence.submission import (
    require_bool,
    require_enum,
    require_exact_keys,
    require_int,
    require_optional_str,
    require_str,
    require_str_tuple,
)
from durable_control.ports import FaultPoints


@dataclass(frozen=True, slots=True)
class WaitSpec:
    """One member condition of a round, fixed when the round is created.

    Args:
        wait_id: Stable member identity within this generation, such as
            ``"wait-approval-ch12"``.
        participant_key: Caller-stable member key, such as
            ``"human:alias-review"``.
        kind: Wait source/condition kind: HUMAN for an author decision,
            CHILD_RUN for an extraction child, or TIMER for a due instant.
        condition_json: Canonical JSON condition stored with its digest; for a
            human alias decision it records the chapter/entity under review.
        target_run_id: Child Run identity only for CHILD_RUN; ``None`` for a
            human decision.
        deadline_at_us: TIMER due instant or optional timeout on another Wait;
            ``None`` when unbounded.

    Example:
        A chapter Run asking the author to approve an alias resolution creates a
        HUMAN member keyed ``human:alias-review`` with no child target; the
        condition and member identity are fixed when generation 1 opens.
    """

    wait_id: str
    participant_key: str
    kind: WaitKind
    condition_json: str
    target_run_id: str | None = None
    deadline_at_us: int | None = None


@dataclass(frozen=True, slots=True)
class WaitSubmission:
    """An authenticated answer for one member of the current round.

    Args:
        wait_id: Open member being answered, not the waiter Run id.
        resolution_kind: Closed answer such as ``HUMAN_APPROVED`` for a HUMAN
            Wait or ``CHILD_SUCCESS`` for a CHILD_RUN Wait.
        resolution_json: Canonical decision body persisted on the Wait.
        submission_source: Authenticated source; HUMAN and CHILD_TERMINAL are
            distinct even when their answer values match.
        accepted_submission_id: Stable accepted-answer identity for receipts.
        result_body: Published answer and storage metadata bound to the result
            reference on the Wait.

    Example:
        Answering ``wait-approval-ch12`` uses HUMAN_APPROVED, source HUMAN, a
        stable id derived from that Wait, a canonical decision body, and the
        inline result the resumed chapter Agent reads.
    """

    wait_id: str
    resolution_kind: WaitResolutionKind
    resolution_json: str
    submission_source: WaitSubmissionSource
    accepted_submission_id: str
    result_body: ResultBody


@dataclass(frozen=True, slots=True)
class RoundOutcome:
    """What a settle or withdrawal did to the round.

        ``already_answered`` describes the *Wait row* — the member already carried
        this exact answer — and is deliberately not the command's disposition. Which
        envelope a command reports is decided by its receipt, one layer up.

    Args:
        waiter_run_id: Run that owns and aggregates the round.
        generation: Immutable generation number within that Run.
        conclusion: Current Barrier result, PENDING or a settled answer.
        winner_wait_id: Winning member for a concluded ANY round; ``None`` for
            pending, ALL, or unsatisfied rounds.
        result_ref: Published immutable result body for a concluded round.
        withdrawn_wait_ids: Open sibling members closed when the round settled.
        run_version: Waiter Run version after round writes, or unchanged while
            the round remains pending.
        already_answered: Whether the Wait row already held this exact answer;
            this is not the command receipt's replay disposition.

    Example:
        Settling one child in an ALL round can return PENDING with no winner or
        result, no withdrawn members, and ``already_answered=False``. The
        receipt envelope separately says whether the command applied or replayed.
    """

    waiter_run_id: str
    generation: int
    conclusion: WaitConclusion
    winner_wait_id: str | None
    result_ref: str | None
    withdrawn_wait_ids: tuple[str, ...]
    run_version: int
    already_answered: bool


#: The keys a stored round outcome is made of. A round that never had a winner
#: still stores the key holding ``None``, so the three commands that publish a
#: round agree on one shape and one decoder rather than three near-copies.
ROUND_OUTCOME_KEYS = frozenset(
    {
        "waiter_run_id",
        "generation",
        "conclusion",
        "winner_wait_id",
        "result_ref",
        "withdrawn_wait_ids",
        "run_version",
        "already_answered",
    }
)


def encode_round_outcome(outcome: RoundOutcome) -> dict[str, object]:
    """Render a round outcome for storage in a receipt.

    Args:
        outcome: First accepted state of the round, including whether the Wait
            row already held the answer before this operation.

    Returns:
        JSON mapping with exactly ``ROUND_OUTCOME_KEYS``. The conclusion is its
        string value and withdrawn Wait ids are stored as a JSON list.

    Example:
        Encoding a pending ALL round stores null winner/result fields and an
        empty ``withdrawn_wait_ids`` list.
    """
    return {
        "waiter_run_id": outcome.waiter_run_id,
        "generation": outcome.generation,
        "conclusion": str(outcome.conclusion),
        "winner_wait_id": outcome.winner_wait_id,
        "result_ref": outcome.result_ref,
        "withdrawn_wait_ids": list(outcome.withdrawn_wait_ids),
        "run_version": outcome.run_version,
        "already_answered": outcome.already_answered,
    }


def decode_round_outcome(payload: Mapping[str, Any], *, context: str) -> RoundOutcome:
    """Rebuild a round outcome from a receipt, refusing anything malformed.

        ``already_answered`` is read back, never inferred. It describes what the
        *first* submission found on the Wait row; that this call happens to be a
        replay is a different fact, carried by the command's envelope. Deriving one
        from the other made every replay claim the member had already been answered.

    Args:
        payload: Receipt mapping emitted by ``encode_round_outcome``.
        context: Command and receipt identity included in corruption diagnostics.

    Returns:
        Original round outcome with the stored ``already_answered`` fact
        preserved rather than inferred from a replay.

    Raises:
        ReceiptCorrupted: If any field is missing, unknown or ill-typed.

    Example:
        A list of stored withdrawn Wait ids decodes to the same ordered tuple;
        a receipt with a missing or extra field raises ``ReceiptCorrupted``.
    """
    require_exact_keys(payload, expected=ROUND_OUTCOME_KEYS, context=context)
    return RoundOutcome(
        waiter_run_id=require_str(payload, "waiter_run_id", context=context),
        generation=require_int(payload, "generation", context=context),
        conclusion=require_enum(
            payload, "conclusion", enum_type=WaitConclusion, context=context
        ),
        winner_wait_id=require_optional_str(payload, "winner_wait_id", context=context),
        result_ref=require_optional_str(payload, "result_ref", context=context),
        withdrawn_wait_ids=require_str_tuple(
            payload, "withdrawn_wait_ids", context=context
        ),
        run_version=require_int(payload, "run_version", context=context),
        already_answered=require_bool(payload, "already_answered", context=context),
    )


def open_round(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    run_row: sqlite3.Row,
    generation: int,
    join_mode: JoinMode,
    acceptance: Acceptance,
    now_us: int,
    checkpoint_ref: str | None = None,
) -> int:
    """Move the waiter Run to WAITING and install a new PENDING round.

        A round is created once and completely. Its rule and its member set cannot be
        changed afterwards, and a later round replaces these projection columns
        atomically without deleting the historical member rows.

    Args:
        connection: Caller-owned transaction that also inserts members and
            publishes the suspension event.
        faults: Fault injector; this write point is named
            ``<command>.open_round``.
        command: Owning command name used to namespace fault points.
        run_row: Waiter Run row read in the same transaction and used for the
            version compare-and-set.
        generation: New positive round number, exactly the previous generation
            plus one.
        join_mode: ALL or ANY aggregation rule stored on the waiter Run.
        acceptance: Barrier success rule, such as requiring all children to
            succeed versus accepting any successful child.
        now_us: Persisted-clock instant for the WAITING/version update.
        checkpoint_ref: Optional continuation checkpoint; ``None`` keeps the
            existing reference.

    Returns:
        New waiter Run version after the compare-and-set succeeds.

    Raises:
        PreconditionFailed: If another connection changed the Run first.

    Example:
        ``suspend_with_waits`` opens generation 1, increments the chapter Run
        version, sets WAITING/PENDING, then inserts the fixed human/child/timer
        member set before this transaction commits.
    """
    faults.check(f"{command}.open_round")
    version = int(run_row["version"]) + 1
    cursor = connection.execute(
        """
        UPDATE durable_runs
           SET candidacy_version = ?, stage = ?, version = ?, updated_at_us = ?,
               checkpoint_ref = COALESCE(?, checkpoint_ref),
               wait_generation = ?, wait_join_mode = ?, wait_acceptance = ?,
               wait_conclusion = ?, wait_winner_wait_id = NULL,
               wait_result_ref = NULL, wait_resolved_at_us = NULL
         WHERE run_id = ? AND version = ?
        """,
        (
            internals.candidacy_stamp(connection),
            str(RunStage.WAITING),
            version,
            now_us,
            checkpoint_ref,
            generation,
            str(join_mode),
            str(acceptance),
            str(WaitConclusion.PENDING),
            str(run_row["run_id"]),
            int(run_row["version"]),
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("waiter run changed before the round was installed")
    return version


def insert_wait(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    spec: WaitSpec,
    waiter_run_id: str,
    generation: int,
    now_us: int,
) -> None:
    """Write one OPEN member of a round.

    Args:
        connection: Caller-owned suspension transaction; this helper neither
            commits nor opens a nested transaction.
        faults: Fault injector checked immediately before this row's insert.
        command: Command name that namespaces the injected write point; the
            suspension participant passes ``"suspend_with_waits"``.
        spec: Immutable Wait identity, condition kind/body and optional child
            target or deadline.
        waiter_run_id: Parent chapter Run that owns and aggregates the round.
        generation: Newly opened Wait generation receiving this member.
        now_us: Persisted creation instant shared by the suspension write set.

    Returns:
        ``None`` after inserting one OPEN row with its condition digest and no
        answer, result, or withdrawal.

    Example:
        While ``run-novel7-ch12-extract`` suspends on a child chapter Run,
        ``command="suspend_with_waits"`` makes the fault point
        ``"suspend_with_waits.insert_wait"``. The insert records the child Wait
        under the parent's new generation; it does not start the child.
    """
    faults.check(f"{command}.insert_wait")
    connection.execute(
        """
        INSERT INTO durable_waits(
            candidacy_version, wait_id, waiter_run_id, generation, participant_key,
            kind, condition_json, condition_digest, target_run_id, deadline_at_us,
            state, created_at_us, resolved_at_us,
            resolution_kind, resolution_json, result_ref, submission_source,
            accepted_submission_id, cancel_reason_code
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, NULL)
        """,
        (
            internals.candidacy_stamp(connection),
            spec.wait_id,
            waiter_run_id,
            generation,
            spec.participant_key,
            str(spec.kind),
            spec.condition_json,
            _digest(spec.condition_json),
            spec.target_run_id,
            spec.deadline_at_us,
            str(WaitState.OPEN),
            now_us,
        ),
    )


def _digest(text: str) -> str:
    """Return the digest stored beside a canonical condition or resolution body.

    Args:
        text: Canonical JSON condition or resolution body whose digest is stored
            beside the row.

    Returns:
        Lowercase SHA-256 digest as a 64-character hexadecimal string.

    Example:
        The canonical decision ``'{"decision":"approve"}'`` receives one
        stable digest; hashing that same text on replay produces the same value.
    """
    from durable_control.model.evidence import digest_of

    return digest_of(text)


def load_members(
    connection: sqlite3.Connection, waiter_run_id: str, generation: int
) -> tuple[BarrierMember, ...]:
    """Project every member row of a round for the Barrier evaluator.

    Args:
        connection: Caller-owned transaction holding the round projection.
        waiter_run_id: Run whose Wait member rows are projected.
        generation: Exact immutable generation to load.

    Returns:
        Tuple with one ``BarrierMember`` per persisted Wait row, ordered by
        stable Wait identity; no separate pending-count cache is consulted.

    Example:
        After one child answer, loading the current generation shows that
        member RESOLVED and its sibling still OPEN for Barrier evaluation.
    """
    members: list[BarrierMember] = []
    for row in internals.load_round_waits(connection, waiter_run_id, generation):
        state = WaitState(str(row["state"]))
        resolution = (
            WaitResolutionKind(str(row["resolution_kind"]))
            if state is WaitState.RESOLVED
            else None
        )
        members.append(
            BarrierMember(
                wait_id=str(row["wait_id"]),
                state=state,
                resolution=resolution,
                result_ref=None if row["result_ref"] is None else str(row["result_ref"]),
                resolved_at_us=(
                    None if row["resolved_at_us"] is None else int(row["resolved_at_us"])
                ),
            )
        )
    return tuple(members)


def settle_member(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    submission: WaitSubmission,
    now_us: int,
) -> RoundOutcome:
    """Accept one answer, re-evaluate the round, and close it if it is decided.

        This is the whole of ``settle_wait``'s behaviour, factored out so that a
        child's terminal transaction can join it without opening a second one.

    Args:
        connection: Caller-owned transaction; a child terminal command joins
            this participant so parent and child state commit together.
        faults: Fault injector for Wait/result/Barrier writes.
        command: Owning command name used in fault-point namespaces.
        submission: Authorized source and closed-union answer for one Wait.
        now_us: Persisted-clock instant shared by the related writes.

    Returns:
        Updated round. A still-pending Barrier has no winner/result; a settled
        Barrier records its immutable conclusion and any open siblings withdrawn.

    Raises:
        IdempotencyConflict: If the Wait has a different accepted submission id or
            resolution kind. The current replay check does not compare
            ``resolution_json`` or ``result_body`` when both checked fields match.
        PreconditionFailed: If the Wait is not an OPEN member of the waiter's
        current round, the source may not answer this kind of Wait, the
        answer is not in the kind's closed union, or a TIMER has not elapsed.

    Example:
        One successful child answer in an ALL round leaves PENDING while another
        child Wait remains OPEN. In an ANY round, the same answer can close the
        round and withdraw its sibling without cancelling that sibling's target.
    """
    wait_row, run_row, replay = _accept_submission(
        connection, faults, command=command, submission=submission, now_us=now_us
    )
    if replay is not None:
        return replay
    generation = int(wait_row["generation"])
    waiter_run_id = str(run_row["run_id"])
    conclusion = evaluate_barrier(
        JoinMode(str(run_row["wait_join_mode"])),
        Acceptance(str(run_row["wait_acceptance"])),
        load_members(connection, waiter_run_id, generation),
    )
    if not conclusion.is_settled:
        return RoundOutcome(
            waiter_run_id=waiter_run_id,
            generation=generation,
            conclusion=WaitConclusion.PENDING,
            winner_wait_id=None,
            result_ref=None,
            withdrawn_wait_ids=(),
            run_version=int(run_row["version"]),
            already_answered=False,
        )
    return close_round(
        connection,
        faults,
        command=command,
        run_row=run_row,
        generation=generation,
        conclusion=conclusion,
        cancel_reason=WaitCancelReason.BARRIER_SETTLED,
        now_us=now_us,
    )


def _accept_submission(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    submission: WaitSubmission,
    now_us: int,
) -> tuple[sqlite3.Row, sqlite3.Row, RoundOutcome | None]:
    """Apply one answer's validation and CAS without evaluating its round.

        The caller owns the transaction. A replay returns its prior round outcome
        without publishing another result or changing the Wait.

    Args:
        connection: Caller-owned write transaction.
        faults: Fault injector for result publication and the Wait resolution CAS.
        command: Owner command name used to namespace write faults.
        submission: Authenticated answer to one Wait member.
        now_us: Persisted-clock acceptance instant.

    Returns:
        ``(wait_row, waiter_run_row, replay_outcome)``; the last value is an
        original ``RoundOutcome`` only for an identical accepted replay and is
        ``None`` for a fresh answer requiring aggregation.

    Raises:
        PreconditionFailed: If the answer has no authority or the Wait left OPEN.
        IdempotencyConflict: If the Wait already stores another submission id or
            resolution kind. A matching pair reuses the stored outcome without
            comparing the submitted resolution body or result body.

    Example:
        An identical accepted answer returns its original outcome without
        publishing another result or changing the Wait; a new answer proceeds
        only after current-row authority checks pass.
    """
    wait_row = _load_wait(connection, submission.wait_id)
    replay = _find_submission_replay(connection, wait_row, submission)
    run_row = internals.load_run_row(connection, str(wait_row["waiter_run_id"]))
    if replay is not None:
        return wait_row, run_row, replay
    _check_submission_authority(wait_row, submission, run_row=run_row, now_us=now_us)
    result_ref = internals.publish_result(
        connection, faults, command=command, body=submission.result_body, now_us=now_us
    )
    _apply_resolution(
        connection, faults, command=command, submission=submission,
        result_ref=result_ref, now_us=now_us,
    )
    return wait_row, run_row, None


def close_round(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    run_row: sqlite3.Row,
    generation: int,
    conclusion: BarrierConclusion,
    cancel_reason: WaitCancelReason,
    now_us: int,
) -> RoundOutcome:
    """Withdraw the remaining members, bind the result, and fix the conclusion.

    Args:
        connection: Caller-owned transaction containing member, Run, and
            Barrier writes.
        faults: Fault injector for sibling withdrawal, result publication, and
            Run conclusion writes.
        command: Owning command name for fault-point namespaces.
        run_row: Current waiter Run row from this transaction.
        generation: Exact round being concluded.
        conclusion: Closed Barrier result selected from persisted member states.
        cancel_reason: Reason assigned to still-open siblings; their target Runs
            remain untouched.
        now_us: Persisted-clock instant for the closing write set.

    Returns:
        Closed round with its immutable result reference, updated Run version,
        and ordered sibling Wait ids actually withdrawn.

    Example:
        When an ANY answer wins, this closes the round, publishes the winner's
        result, and withdraws only siblings still OPEN at commit time.
    """
    waiter_run_id = str(run_row["run_id"])
    withdrawn = withdraw_open_members(
        connection,
        faults,
        command=command,
        waiter_run_id=waiter_run_id,
        generation=generation,
        reason=cancel_reason,
        now_us=now_us,
    )
    result_ref = _bind_round_result(
        connection,
        faults,
        command=command,
        waiter_run_id=waiter_run_id,
        generation=generation,
        conclusion=conclusion,
        now_us=now_us,
    )
    version = _write_conclusion(
        connection,
        faults,
        command=command,
        run_row=run_row,
        conclusion=conclusion,
        result_ref=result_ref,
        now_us=now_us,
    )
    return RoundOutcome(
        waiter_run_id=waiter_run_id,
        generation=generation,
        conclusion=conclusion.conclusion,
        winner_wait_id=conclusion.winner_wait_id,
        result_ref=result_ref,
        withdrawn_wait_ids=withdrawn,
        run_version=version,
        already_answered=False,
    )


def withdraw_open_members(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    waiter_run_id: str,
    generation: int,
    reason: WaitCancelReason,
    now_us: int,
) -> tuple[str, ...]:
    """Close every still-OPEN member of a round without answering it.

        Withdrawing a Wait is not cancelling its target, and it never overwrites a
        member that has already been answered.

    Args:
        connection: Caller-owned transaction containing the round settlement.
        faults: Fault injector; CAS point is ``<command>.withdraw_waits``.
        waiter_run_id: Run owning the Wait generation.
        generation: Exact round whose open members are to be closed.
        reason: Cancellation reason recorded on each changed Wait.
        now_us: Persisted-clock withdrawal instant.
        command: Owning command name used for the fault point.

    Returns:
        Wait ids transitioned from OPEN to CANCELLED, ordered by id; answered
        and already-cancelled rows are omitted.

    Example:
        An ANY winner may return only the still-OPEN sibling ids; it never
        cancels their child target Runs or overwrites a prior answer.
    """
    open_ids = tuple(
        str(row["wait_id"])
        for row in internals.load_round_waits(connection, waiter_run_id, generation)
        if WaitState(str(row["state"])) is WaitState.OPEN
    )
    if not open_ids:
        return ()
    faults.check(f"{command}.withdraw_waits")
    connection.execute(
        f"""
        UPDATE durable_waits
           SET candidacy_version = ?, state = ?, resolved_at_us = ?, cancel_reason_code = ?
         WHERE state = ? AND wait_id IN ({",".join("?" * len(open_ids))})
        """,
        (internals.candidacy_stamp(connection), str(WaitState.CANCELLED), now_us, str(reason), str(WaitState.OPEN), *open_ids),
    )
    return open_ids


def _load_wait(connection: sqlite3.Connection, wait_id: str) -> sqlite3.Row:
    """Read one Wait row.

    Args:
        connection: Caller-owned transaction reading the current answer member.
        wait_id: Exact member identity, such as ``wait-approval-ch12``.

    Returns:
        Persisted Wait row including owner, generation, kind, resolution,
        result reference, and withdrawal fields.

    Raises:
        PreconditionFailed: If the Wait does not exist.

    Example:
        A missing ``wait-approval-ch12`` raises ``PreconditionFailed`` before an
        answer write is attempted.
    """
    row = connection.execute(
        "SELECT * FROM durable_waits WHERE wait_id = ?", (wait_id,)
    ).fetchone()
    if row is None:
        raise PreconditionFailed(f"wait {wait_id!r} does not exist")
    return row


def _find_submission_replay(
    connection: sqlite3.Connection,
    wait_row: sqlite3.Row,
    submission: WaitSubmission,
) -> RoundOutcome | None:
    """Return the original outcome when this submission was already accepted.

    Args:
        connection: Caller-owned transaction used to inspect the accepted
            submission receipt.
        wait_row: Persisted member row being answered.
        submission: Proposed authenticated answer and result body.

    Returns:
        Original ``RoundOutcome`` when this exact answer was accepted before;
        ``None`` when fresh authority checks should continue.

    Raises:
        IdempotencyConflict: If the accepted submission id or resolution kind differs
            from the values stored on the resolved Wait. When both match, this helper
            returns the stored outcome without comparing the submitted resolution body
            or result body.

    Example:
        If ``wait-1`` stored ``sub-1``/HUMAN_APPROVED, a retry with those same two
        fields reconstructs the stored outcome even if its supplied resolution JSON
        differs; changing the id or answer kind raises ``IdempotencyConflict``.
    """
    state = WaitState(str(wait_row["state"]))
    if state is WaitState.OPEN:
        return None
    if state is WaitState.CANCELLED:
        raise PreconditionFailed(
            f"wait {submission.wait_id!r} was withdrawn and cannot be answered"
        )
    stored_id = str(wait_row["accepted_submission_id"])
    stored_kind = str(wait_row["resolution_kind"])
    if stored_id != submission.accepted_submission_id or stored_kind != str(
        submission.resolution_kind
    ):
        raise IdempotencyConflict(
            f"wait {submission.wait_id!r}",
            stored_digest=f"{stored_id}/{stored_kind}",
            submitted_digest=f"{submission.accepted_submission_id}/{submission.resolution_kind}",
        )
    run_row = internals.load_run_row(connection, str(wait_row["waiter_run_id"]))
    return RoundOutcome(
        waiter_run_id=str(run_row["run_id"]),
        generation=int(wait_row["generation"]),
        conclusion=WaitConclusion(str(run_row["wait_conclusion"])),
        winner_wait_id=(
            None
            if run_row["wait_winner_wait_id"] is None
            else str(run_row["wait_winner_wait_id"])
        ),
        result_ref=(
            None if run_row["wait_result_ref"] is None else str(run_row["wait_result_ref"])
        ),
        withdrawn_wait_ids=(),
        run_version=int(run_row["version"]),
        already_answered=True,
    )


def _check_submission_authority(
    wait_row: sqlite3.Row,
    submission: WaitSubmission,
    *,
    run_row: sqlite3.Row,
    now_us: int,
) -> None:
    """Verify who is answering, what they answer, and that the round is current.

    Args:
        wait_row: Current persisted member row, including generation and kind.
        submission: Answer source, resolution, accepted id, and published result.
        run_row: Current waiter Run row supplying generation and Barrier policy.
        now_us: Persisted instant used to determine whether a TIMER is due.

    Raises:
        PreconditionFailed: If the source may not answer this kind of Wait, the
        answer is not in the kind's closed union, the round is not the Run's
        current one, the round is already closed, or a TIMER has not elapsed.

    Returns:
        ``None`` after source, answer union, generation, lifecycle, and timer
        deadline checks all pass.

    Example:
        HUMAN may submit HUMAN_APPROVED for a HUMAN Wait; CHILD_SUCCESS from a
        human source is rejected, as is TIMER_ELAPSED before the due instant.
    """
    kind = WaitKind(str(wait_row["kind"]))
    if submission.submission_source is not submission_source_for(kind):
        raise PreconditionFailed(
            f"{submission.submission_source} may not resolve a {kind} wait"
        )
    if not resolution_allowed_for(kind, submission.resolution_kind):
        raise PreconditionFailed(
            f"{submission.resolution_kind} is not a legal answer for a {kind} wait"
        )
    if int(wait_row["generation"]) != int(run_row["wait_generation"]):
        raise PreconditionFailed("a submission for an old round cannot wake the current one")
    if WaitConclusion(str(run_row["wait_conclusion"])) is not WaitConclusion.PENDING:
        raise PreconditionFailed("the current round is already settled")
    if kind is WaitKind.TIMER and now_us < int(wait_row["deadline_at_us"]):
        raise PreconditionFailed("a TIMER may not be resolved before it elapses")


def _apply_resolution(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    submission: WaitSubmission,
    result_ref: str,
    now_us: int,
) -> None:
    """Move one member from OPEN to RESOLVED under a compare-and-set.

    Args:
        connection: Caller-owned transaction containing the answer and
            aggregation writes.
        faults: Fault injector; CAS write point is ``<command>.resolve_wait``.
        command: Owning command name for the write-fault namespace.
        submission: Authorized answer for a Wait that must still be OPEN.
        result_ref: Immutable reference returned by publishing its result body.
        now_us: Persisted acceptance instant recorded on the Wait.

    Raises:
        PreconditionFailed: If the member left OPEN first; a legal answer and a
        legal withdrawal race, and whoever commits first wins.

    Returns:
        ``None`` after storing answer source, resolution, result reference,
        canonical digest and timestamp while moving OPEN to RESOLVED.

    Example:
        If answer and cancellation race, the first successful state CAS wins;
        this method refuses to overwrite a Wait already moved out of OPEN.
    """
    faults.check(f"{command}.resolve_wait")
    cursor = connection.execute(
        """
        UPDATE durable_waits
           SET candidacy_version = ?, state = ?, resolved_at_us = ?, resolution_kind = ?, resolution_json = ?,
               result_ref = ?, submission_source = ?, accepted_submission_id = ?
         WHERE wait_id = ? AND state = ?
        """,
        (
            internals.candidacy_stamp(connection),
            str(WaitState.RESOLVED),
            now_us,
            str(submission.resolution_kind),
            submission.resolution_json,
            result_ref,
            str(submission.submission_source),
            submission.accepted_submission_id,
            submission.wait_id,
            str(WaitState.OPEN),
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed(f"wait {submission.wait_id!r} left OPEN before the answer")


def _bind_round_result(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    waiter_run_id: str,
    generation: int,
    conclusion: BarrierConclusion,
    now_us: int,
) -> str:
    """Publish the round's one immutable outcome body and return its reference.

        An ``ANY`` round cites its winner's result; an ``ALL`` round cites the set it
        selected; an unsatisfied or withdrawn round still cites a typed body rather
        than a free-text reason.

    Args:
        connection: Caller-owned transaction receiving the immutable result
            body and result index.
        faults: Fault injector for ``<command>.publish_result``.
        command: Owning command name for the result write.
        waiter_run_id: Run whose Barrier conclusion is published.
        generation: Closed generation represented by the result body.
        conclusion: Evaluated Barrier answer, including winner/member set.
        now_us: Persisted timestamp for the immutable body.

    Returns:
        Content-addressed result reference bound to the waiter Run's round
        projection.

    Example:
        ANY publishes its winner's result; ALL publishes the selected member
        result set; UNSATISFIED still receives a typed body rather than a reason
        string.
    """
    payload = canonical_json(
        {
            "conclusion": str(conclusion.conclusion),
            "winner_wait_id": conclusion.winner_wait_id,
            "selected_result_refs": list(conclusion.selected_result_refs),
        }
    )
    body = ResultBody(
        result_ref=f"waitround:{waiter_run_id}:{generation}",
        result_kind=ResultKind.WAIT_ROUND,
        storage_kind=StorageKind.INLINE,
        payload_json=payload,
    )
    return internals.publish_result(
        connection, faults, command=command, body=body, now_us=now_us
    )


def _write_conclusion(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    run_row: sqlite3.Row,
    conclusion: BarrierConclusion,
    result_ref: str,
    now_us: int,
) -> int:
    """Fix the round's conclusion on the waiter Run, and resume it if it can.

        Core model section 10.6 makes a Run READY only when its round has concluded
        *and* its previous Attempt is finalized, and W-C3 allows those two to happen
        in either order. ``reap_and_finalize`` covers "concluded first": it reads the
        conclusion when it releases the execution position. This write covers the
        other order. When the round concludes after the position was already
        released — no current Attempt, no unfinalized Attempt, no unreaped Group —
        the Run moves WAITING → READY here, in the same transaction that fixed the
        conclusion. Without it such a Run would stay WAITING forever with nothing
        left to move it (open question Q8).

        A Run still holding its position stays WAITING; the reap that releases it
        will find the conclusion and resume it. A Run that is no longer WAITING —
        cancelling, say — is left alone.

    Args:
        connection: Caller-owned transaction holding this Run and its Wait rows.
        faults: Fault injector; the update point is ``<command>.write_conclusion``.
        command: Owning command name for the fault point.
        run_row: Current Run projection used for the version compare-and-set.
        conclusion: Evaluated immutable Barrier result.
        result_ref: Result body already published for this generation.
        now_us: Persisted instant the round conclusion is fixed.

    Returns:
        New Run version after binding the conclusion and deciding its stage.

    Raises:
        PreconditionFailed: If another connection settled the round first.

    Example:
        If the previous Attempt and Groups were already released, WAITING can
        become READY in this same transaction. While an execution holds its
        position, the Run stays WAITING for reaping to release it.
    """
    faults.check(f"{command}.write_conclusion")
    version = int(run_row["version"]) + 1
    stage = _stage_after_conclusion(connection, run_row)
    cursor = connection.execute(
        """
        UPDATE durable_runs
           SET candidacy_version = ?, stage = ?, wait_conclusion = ?,
               wait_winner_wait_id = ?, wait_result_ref = ?,
               wait_resolved_at_us = ?, version = ?, updated_at_us = ?
         WHERE run_id = ? AND version = ? AND wait_conclusion = ?
        """,
        (
            internals.candidacy_stamp(connection),
            str(stage),
            str(conclusion.conclusion),
            conclusion.winner_wait_id,
            result_ref,
            now_us,
            version,
            now_us,
            str(run_row["run_id"]),
            int(run_row["version"]),
            str(WaitConclusion.PENDING),
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("the round was settled by another connection")
    return version


def _stage_after_conclusion(connection: sqlite3.Connection, run_row: sqlite3.Row) -> RunStage:
    """Decide the waiter's stage once its round has a conclusion.

        The mirror of ``reap_and_finalize``'s release rule: whichever of "round
        concluded" and "previous execution fully released" happens second is the
        write that makes the Run claimable.

    Args:
        connection: Caller-owned transaction used to inspect active Attempt and
            unreaped Group obligations.
        run_row: Waiter Run projection before the conclusion update.

    Returns:
        ``READY`` only when the Run is WAITING and has no current Attempt,
        unfinalized Attempt, or unreaped Group; otherwise its current stage is
        preserved.

    Example:
        A Run whose Wait round concluded but whose prior Group remains unreaped
        stays WAITING; the later reap that releases the Group makes it claimable.
    """
    stage = RunStage(str(run_row["stage"]))
    if stage is not RunStage.WAITING or run_row["current_attempt_id"] is not None:
        return stage
    run_id = str(run_row["run_id"])
    if internals.count_unfinalized_attempts(connection, run_id):
        return stage
    if internals.count_unreaped_groups(connection, run_id):
        return stage
    return RunStage.READY
