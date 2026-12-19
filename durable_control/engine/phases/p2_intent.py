"""P2: withdraw a right to write, and record the obligation that replaces it.

Every obligation this phase fixes is one short transaction, and the shape of that
transaction is not negotiable. A seal and the stop intent it implies commit
**together**, because splitting them produces a containment that is never asked
to stop: once the Attempt is sealed it leaves both expiry queries — they filter
on ``stage IN (CLAIMED, RUNNING)`` — while its Group is still not REAPED, so the
physical phase keeps finding the Group and keeps finding no stop intent on it.
The execution would stay alive forever with nobody left to ask it to stop.

The phase calls no operating-system function and holds no transaction across one.

**What it hands forward.** Every stop intent this phase commits restamps its
Group, which puts the Group outside the physical phase's current scan
generation. Rediscovery from SQLite alone would therefore be one cycle late, so
the phase returns the Group ids it committed intents for, and P3 acts on them in
the same cycle through its direct lane. That handoff is an optimisation of
latency only: a crash between the two phases loses nothing, because the intent is
persisted and the next generation's scan finds it.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Callable, TypeVar

from control_plane.database import ControlDatabase
from durable_control.engine.accounting import (
    CANDIDATE_FAILURES,
    PhaseRecorder,
    close_scan,
    next_generation_holds,
    run_two_lanes,
)
from durable_control.engine.context import (
    P2_LEASES,
    P2_MEMBERS, P2_OWNERS,
    P2_SEALED,
    P2_STARTUPS,
    CycleContext,
    ScanStream,
)
from durable_control.engine.decisions import stop_strength, system_seal_plan
from durable_control.engine.report import Phase
from durable_control.model.enums import (
    AttemptStage, CancellationMode,
    DesiredStop,
    GroupStage,
    OutcomeKind,
    SealReason,
    StopReason,
)
from durable_control.model.evidence import canonical_json, digest_of
from durable_control.persistence.commands.request_cancel import CancelRequest, request_cancel_participant
from durable_control.persistence import cancellation_mechanics, internals
from durable_control.persistence.commands.remote_stop_probing import seed_probe_due_participant
from durable_control.persistence.commands import (
    RecordBlocked,
    SealAttemptRequest,
    SystemAuthority,
    progress_cancellation_participant,
    request_group_stop_participant,
    seal_attempt_participant,
)
from durable_control.persistence.queries import engine_phases, lookups
from durable_control.persistence.queries.engine_phases import (
    CancellationMemberCandidate,
    LeaseExpiryCandidate,
    ResidueCandidate,
)
from durable_control.persistence.queries.paging import Page

CandidateT = TypeVar("CandidateT")


@dataclass(frozen=True, slots=True)
class CompletableMember:
    """A cancellation member whose remaining obligations P4 may settle.

    Args:
        cancellation_id: Active cancellation operation that owns the member.
        run_id: Member Run now free of intervention, live containment and other blockers.
        expire_remote_stop: Whether P4 should close an elapsed unconfirmed remote-stop
            occurrence as part of the completion transaction.

    Example:
        When a chapter worker's process group has been proven empty and no other
        blocker remains, P2 hands its member to P4 rather than publishing a terminal
        result itself."""

    cancellation_id: str
    run_id: str
    expire_remote_stop: bool = False


@dataclass(slots=True)
class IntentOutcome:
    """P2 writes that later phases of this same cycle can act on.

    Args:
        stopped_groups: Group ids whose stop intents this phase committed, in write order.
        completable_members: Cancellation members whose blockers cleared and are ready
            for P4 terminal publication.

    Example:
        A startup timeout seals a chapter Attempt and sets FORCE on its Group; P2
        returns that group id so P3 can stop/observe it in the current cycle."""

    stopped_groups: list[str] = field(default_factory=list)
    completable_members: list[CompletableMember] = field(default_factory=list)


def fix_intents(
    database: ControlDatabase, context: CycleContext, recorder: PhaseRecorder
) -> IntentOutcome:
    """Process due startup, lease, sealed-containment and cancellation obligations.

    P2 commits each candidate's Attempt seal and required Group stop intent together;
    it performs no OS call. Group ids whose intents commit are passed to P3 for
    same-cycle physical work, while members free to finish are passed to P4.

    Args:
        database: Control database used for bounded reads and candidate transactions.
        context: Cycle instant, scan windows, recovery/effect ports and fault injector.
        recorder: P2 scan/action accounting and isolated candidate failures.

    Returns:
        IntentOutcome containing stop-group handoffs and cancellation members P4 may
        complete.

    Example:
        A chapter Attempt past startup deadline is sealed and its Group handed to P3;
        a different cancellation member whose child has already drained is returned
        for P4 terminal settlement."""
    outcome = IntentOutcome()
    handled: set[str] = set()
    _expiries(
        database,
        context,
        recorder,
        outcome,
        handled,
        stream=P2_STARTUPS,
        query=engine_phases.expiring_startups,
        seal_reason=SealReason.STARTUP_TIMEOUT,
        stop_reason=StopReason.STARTUP_TIMEOUT,
        force_stop=True,
    )
    _expiries(
        database,
        context,
        recorder,
        outcome,
        handled,
        stream=P2_LEASES,
        query=engine_phases.expiring_leases,
        seal_reason=SealReason.LEASE_EXPIRED,
        stop_reason=StopReason.LEASE_EXPIRED,
        force_stop=False,
    )
    _sealed_cleanup(database, context, recorder, outcome)
    _failed_owners(database, context, recorder)
    _cancellation_members(database, context, recorder, outcome)
    if recorder.may_act():
        seeded = internals.commit(
            database,
            lambda connection: seed_probe_due_participant(
                connection, now_us=context.cycle_now_us,
                limit=context.budget(Phase.P2_INTENT).scan_limit,
                faults=context.faults,
            ),
        )
        if seeded:
            recorder.act()
    recorder.note_handoff(tuple(dict.fromkeys(outcome.stopped_groups)))
    return outcome


def _read(
    database: ControlDatabase,
    read: Callable[[sqlite3.Connection], Page[CandidateT]],
) -> Page[CandidateT]:
    """Run one bounded read query using a short-lived database connection.

    Args:
        database: Control database providing the connection.
        read: Query callback invoked with the connection and returning a candidate page.

    Returns:
        The callback's Page, including candidates, per-row cursors and exhaustion state.

    Example:
        P2 opens a connection for the startup-deadline query, reads one page, and
        closes the connection before beginning any seal/stop transaction."""
    connection = database.connect()
    try:
        return read(connection)
    finally:
        connection.close()


# --------------------------------------------------------------------------- #
# Startup and lease expiry
# --------------------------------------------------------------------------- #


def _expiries(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    outcome: IntentOutcome,
    handled: set[str],
    *,
    stream: ScanStream,
    query: Callable[..., Page[LeaseExpiryCandidate]],
    seal_reason: SealReason,
    stop_reason: StopReason,
    force_stop: bool,
) -> None:
    """Seal due Attempts from one expiry stream and commit their stop intents.

    Startup and lease pages can overlap; ``handled`` avoids spending an action twice
    on an Attempt already sealed by the more specific startup stream.

    Args:
        database: Control database for read page and per-candidate transactions.
        context: Cycle clock, scan configuration and fault points.
        recorder: P2 examination/action/backlog accounting.
        outcome: Collector for committed Group ids handed to P3.
        handled: Attempt ids already processed by an earlier expiry stream this cycle.
        stream: P2 scan stream whose cursor is advanced for this query.
        query: Startup or lease expiry candidate query.
        seal_reason: Attempt seal cause for this expiry type.
        stop_reason: Physical Group stop cause persisted with the seal.
        force_stop: Force a never-confirmed startup; lease expiry may honor active
            cancellation grace instead.

    Returns:
        None; successful candidates add their Group ids to ``outcome`` and failures
        are isolated on their Attempt id.

    Example:
        The startup query runs first; a CLAIMED chapter Attempt due in both startup
        and lease streams is sealed once with STARTUP_TIMEOUT and skipped by the lease scan."""
    scan = context.scan(stream, Phase.P2_INTENT)
    page = _read(
        database,
        lambda connection: query(
            connection, now_us=context.cycle_now_us, window=scan.window
        ),
    )

    def act(candidate: LeaseExpiryCandidate) -> None:
        """Seal one due expiry candidate and collect its committed Group handoff.

    Args:
        candidate: Run, Attempt and deadline selected by the startup or lease query.

    Returns:
        None; a successful seal-and-stop transaction adds its Group id to
        ``outcome.stopped_groups``; an expected candidate failure is recorded on the Attempt.

    Example:
        A CLAIMED chapter Attempt past its startup deadline is sealed with
        STARTUP_TIMEOUT and its Group id is handed to P3 after both writes commit."""
        try:
            group_id = internals.commit(
                database,
                lambda connection: _seal_and_stop(
                    connection,
                    context,
                    candidate=candidate,
                    seal_reason=seal_reason,
                    stop_reason=stop_reason,
                    force_stop=force_stop,
                ),
            )
        except CANDIDATE_FAILURES as error:
            recorder.fail_candidate(candidate.attempt_id, error)
        else:
            handled.add(candidate.attempt_id)
            outcome.stopped_groups.append(group_id)

    run_two_lanes(
        recorder=recorder,
        scan=scan,
        direct=(),
        candidates=page.candidates,
        direct_first=False,
        direct_is_eligible=lambda _: False,
        scan_is_eligible=lambda candidate: candidate.attempt_id not in handled,
        act_direct=lambda _: None,
        act_scan=act,
    )
    close_scan(
        scan,
        page,
        recorder,
        probe=lambda window: next_generation_holds(
            _read(
                database,
                lambda connection: query(
                    connection, now_us=context.cycle_now_us, window=window
                ),
            ),
            lambda candidate: True,
        ),
    )


def _seal_and_stop(
    connection: sqlite3.Connection,
    context: CycleContext,
    *,
    candidate: LeaseExpiryCandidate,
    seal_reason: SealReason,
    stop_reason: StopReason,
    force_stop: bool,
) -> str:
    """Seal one expired Attempt and tighten its Group stop intent in one transaction.

    The Attempt loses its write fence and the Group receives a stop request atomically.
    If either participant fails, the transaction rolls back and the next cycle can
    rediscover the original expiry.

    Args:
        connection: Caller-owned transaction for the seal and Group stop command.
        context: Cycle time, target resolver and injected fault points.
        candidate: Expired Attempt/Run identity and deadline from the read page.
        seal_reason: Persisted reason the Attempt lost submission authority.
        stop_reason: Persisted cause for asking its containment to stop.
        force_stop: Whether this path overrides cancellation grace for startup timeout.

    Returns:
        Execution Group id whose stop intent was committed.

    Raises:
        DurableControlError: If either participant refuses or fails; both writes roll back.

    Example:
        A CLAIMED chapter Attempt past startup deadline is sealed with STARTUP_TIMEOUT
        and its Group is marked FORCE in the same commit; neither fact can appear alone."""
    attempt = lookups.read_attempt(connection, candidate.attempt_id)
    run = lookups.read_run(connection, candidate.run_id)
    group = lookups.read_group_of_attempt(connection, candidate.attempt_id)
    member = lookups.read_active_member(connection, candidate.run_id)
    observed = canonical_json(
        {
            "cause": str(seal_reason),
            "deadline_at_us": candidate.deadline_at_us,
            "observed_at_us": context.cycle_now_us,
        }
    )
    plan = system_seal_plan(
        run,
        attempt=attempt,
        member=member,
        now_us=context.cycle_now_us,
        seal_reason=seal_reason,
        targets=context.effect_targets,
        evidence_json=observed,
    )
    seal_attempt_participant(
        connection,
        SealAttemptRequest(
            authority=SystemAuthority(
                run_id=run.run_id,
                attempt_id=attempt.attempt_id,
                run_execution_epoch=attempt.run_execution_epoch,
            ),
            outcome_kind=OutcomeKind.FAILURE,
            seal_reason=seal_reason,
            follow_up=plan.follow_up,
            reconciliation=plan.reconciliation,
            additional_reconciliations=plan.additional_reconciliations,
            error_json=observed,
            event_id=f"{attempt.attempt_id}:{seal_reason}",
        ),
        now_us=context.cycle_now_us,
        faults=context.faults,
    )
    desired_stop, grace = stop_strength(None if force_stop else member)
    request_group_stop_participant(
        connection,
        execution_group_id=group.execution_group_id,
        desired_stop=desired_stop,
        stop_reason=stop_reason,
        now_us=context.cycle_now_us,
        grace_deadline_at_us=grace,
        faults=context.faults,
    )
    return group.execution_group_id


# --------------------------------------------------------------------------- #
# Containments whose execution is over
# --------------------------------------------------------------------------- #


def _sealed_cleanup(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    outcome: IntentOutcome,
) -> None:
    """Set a missing cleanup stop intent for sealed Attempts with unreaped Groups.

    A sealed worker can no longer submit results, but its process containment may still
    be alive. This pass records a stop intent once; the P3 direct handoff performs the
    physical stop/observation later in the same cycle.

    Args:
        database: Control database for residue scans and candidate transactions.
        context: Cycle scan window, instant and fault points.
        recorder: P2 accounting for examined residues and issued stop commands.
        outcome: Collector for Group ids whose cleanup intent committed.

    Returns:
        None; P4-owned REAPED residues and Groups already carrying stop intents are
        not rewritten.

    Example:
        A sealed chapter Attempt with an unreaped Group and DesiredStop.NONE is given
        a stop intent once; a later P2 scan sees that intent and leaves it unchanged."""
    scan = context.scan(P2_SEALED, Phase.P2_INTENT)
    page = _read(
        database,
        lambda connection: engine_phases.finalize_residue(connection, window=scan.window),
    )

    def act(candidate: ResidueCandidate) -> None:
        """Request cleanup for one sealed Attempt whose Group lacks a stop intent.

    Args:
        candidate: Sealed Attempt and unreaped Group pair selected by the residue page.

    Returns:
        None; a successful transaction adds the Group id to ``outcome.stopped_groups``
        for P3, while an expected candidate failure is recorded against that Group.

    Example:
        A sealed chapter Attempt with an unreaped Group at DesiredStop.NONE gets a
        cleanup intent; the committed Group id is handed to P3 for same-cycle observation."""
        try:
            internals.commit(
                database,
                lambda connection: _request_sealed_stop(
                    connection, context, candidate.execution_group_id, candidate.run_id
                ),
            )
        except CANDIDATE_FAILURES as error:
            recorder.fail_candidate(candidate.execution_group_id, error)
        else:
            outcome.stopped_groups.append(candidate.execution_group_id)

    run_two_lanes(
        recorder=recorder,
        scan=scan,
        direct=(),
        candidates=page.candidates,
        direct_first=False,
        direct_is_eligible=lambda _: False,
        scan_is_eligible=lambda candidate: _awaits_cleanup_stop(database, candidate),
        act_direct=lambda _: None,
        act_scan=act,
    )
    close_scan(
        scan,
        page,
        recorder,
        probe=lambda window: next_generation_holds(
            _read(
                database,
                lambda connection: engine_phases.finalize_residue(
                    connection, window=window
                ),
            ),
            lambda candidate: _awaits_cleanup_stop(database, candidate),
        ),
    )


def _awaits_cleanup_stop(database: ControlDatabase, candidate: ResidueCandidate) -> bool:
    """Check whether a residue still needs its first sealed-execution stop intent.

    Args:
        database: Control database used to read the current Group stop intent.
        candidate: Residue pair from ``finalize_residue``.

    Returns:
        True only for a SEALED Attempt whose Group is not REAPED and still has
        DesiredStop.NONE; false for open attempts, reaped groups or existing intents.

    Example:
        A SEALED chapter Attempt with a live Group and no intent is eligible; after
        P2 commits stop, a later read returns false to avoid rewriting that intent."""
    if candidate.attempt_stage is not AttemptStage.SEALED:
        return False
    if candidate.group_stage is GroupStage.REAPED:
        return False
    connection = database.connect()
    try:
        group = lookups.read_group(connection, candidate.execution_group_id)
    finally:
        connection.close()
    return group.desired_stop is DesiredStop.NONE


def _request_sealed_stop(
    connection: sqlite3.Connection,
    context: CycleContext,
    execution_group_id: str,
    run_id: str,
) -> None:
    """Persist cleanup stop intent for one sealed execution using its cancellation authority.

    Args:
        connection: Caller-owned transaction for Group stop command.
        context: Cycle instant and injected fault points.
        execution_group_id: Unreaped Group whose worker execution is already sealed.
        run_id: Owning Run whose active cancellation may require a stronger intent.

    Returns:
        None after the stop intent is recorded in the caller's transaction.

    Raises:
        DurableControlError: If the stop participant rejects the write; caller rolls back.

    Example:
        A sealed chapter Run under an accepted graceful cancellation retains that
        member's strength and deadline; ordinary cleanup does not weaken or replace it."""
    member = lookups.read_active_member(connection, run_id)
    if member is None:
        desired_stop = DesiredStop.GRACEFUL
        grace = context.cycle_now_us + context.limits.sealed_grace_us
        reason = StopReason.SEALED_CLEANUP
    else:
        desired_stop, grace = stop_strength(member)
        reason = StopReason.CANCELLATION
    request_group_stop_participant(
        connection,
        execution_group_id=execution_group_id,
        desired_stop=desired_stop,
        stop_reason=reason,
        now_us=context.cycle_now_us,
        grace_deadline_at_us=grace,
        faults=context.faults,
    )


# --------------------------------------------------------------------------- #
# Cancellation members
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class _MemberStep:
    """Outcome of one cancellation-member progress transaction.

    Args:
        completable: Whether blockers cleared and P4 can publish terminal completion.
        tightened_groups: Group ids whose stop intents this transaction strengthened.
        expire_remote_stop: Whether an elapsed remote-stop occurrence should be
            closed by P4 when completing this member.

    Example:
        If a chapter child has drained, the step is completable with no tightened groups;
        if its group still runs, the step returns that group id and a fresh retry time is stored."""

    completable: bool
    tightened_groups: tuple[str, ...]
    expire_remote_stop: bool = False


def _cancellation_members(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    outcome: IntentOutcome,
) -> None:
    """Advance each due ACTIVE cancellation member and collect its next action.

    The member transaction either tightens owned Group stop intents and records a
    retry instant, or reports the member ready for P4; P2 never publishes the Run's
    terminal result itself.

    Args:
        database: Control database for due-member scan and per-member writes.
        context: Cycle time, cancellation recheck limits and fault points.
        recorder: P2 candidate/action accounting.
        outcome: Collector for tightened Group ids and completable members.

    Returns:
        None; completed members and Group handoffs are appended to ``outcome``.

    Example:
        A cancellation of a chapter/child Run tree tightens a due child's Group first;
        once its blockers clear, P2 hands the child member to P4 for terminal settlement."""
    scan = context.scan(P2_MEMBERS, Phase.P2_INTENT)
    page = _read(
        database,
        lambda connection: engine_phases.cancellation_members_to_progress(
            connection, now_us=context.cycle_now_us, window=scan.window
        ),
    )

    def act(candidate: CancellationMemberCandidate) -> None:
        """Progress one due cancellation member and collect the resulting state transition.

    Args:
        candidate: Cancellation/member identity, depth and retry instant from the page.

    Returns:
        None; a successful member transaction contributes tightened Groups or a
        completable member to ``outcome``.

    Example:
        A remote-stop member that still lacks confirmation records a recheck and does
        not become completable; its physical Group id is handed to P3 if stop was tightened."""
        try:
            step = internals.commit(
                database,
                lambda connection: _tighten_member(connection, context, candidate),
            )
        except CANDIDATE_FAILURES as error:
            recorder.fail_candidate(candidate.run_id, error)
            return
        outcome.stopped_groups.extend(step.tightened_groups)
        if step.completable:
            outcome.completable_members.append(
                CompletableMember(
                    candidate.cancellation_id, candidate.run_id,
                    step.expire_remote_stop,
                )
            )

    run_two_lanes(
        recorder=recorder,
        scan=scan,
        direct=(),
        candidates=page.candidates,
        direct_first=False,
        direct_is_eligible=lambda _: False,
        scan_is_eligible=lambda candidate: True,
        act_direct=lambda _: None,
        act_scan=act,
    )
    close_scan(
        scan,
        page,
        recorder,
        probe=lambda window: next_generation_holds(
            _read(
                database,
                lambda connection: engine_phases.cancellation_members_to_progress(
                    connection, now_us=context.cycle_now_us, window=window
                ),
            ),
            lambda candidate: True,
        ),
    )


def _tighten_member(
    connection: sqlite3.Connection,
    context: CycleContext,
    candidate: CancellationMemberCandidate,
) -> _MemberStep:
    """Re-evaluate one cancellation member and write its next step atomically.

    A member with no remaining blockers is returned for P4, which owns terminal
    publication. A blocked member has its Groups' stop intents tightened and receives
    a fresh cancellation recheck instant; this cadence is independent of Run retry policy.

    Args:
        connection: Caller-owned transaction for membership, blocker and stop-intent reads/writes.
        context: Cycle instant, cancellation recheck cadence, target resolver and faults.
        candidate: Due cancellation member selected by P2's child-first query.

    Returns:
        Member step containing completion status, tightened Group ids and whether a
        remote-stop obligation reached its expiry rule.

    Example:
        An alias-review cancellation blocked only by an unconfirmed remote stop whose
        deadline has elapsed is marked completable for P4 to expire; unresolved human
        blockers instead keep the member active with a new retry_at_us."""
    member = lookups.read_active_member(connection, candidate.run_id)
    if member is None:
        return _MemberStep(completable=False, tightened_groups=())
    blockers = cancellation_mechanics.member_completion_blockers(
        connection, cancellation_id=candidate.cancellation_id, run_id=candidate.run_id
    )
    if not blockers:
        return _MemberStep(completable=True, tightened_groups=())
    deadlines = cancellation_mechanics.remote_stop_deadlines(connection, candidate.run_id)
    only_remote_stop = (
        len(blockers) == 1
        and blockers[0].startswith("remote cancellation is unconfirmed")
        and bool(deadlines)
    )
    if only_remote_stop and all(deadline <= context.cycle_now_us for _, deadline in deadlines):
        return _MemberStep(
            completable=True, tightened_groups=(), expire_remote_stop=True
        )
    desired_stop, grace = stop_strength(member)
    tightened: list[str] = []
    for group in lookups.read_unreaped_groups_of_run(connection, candidate.run_id):
        request_group_stop_participant(
            connection,
            execution_group_id=group.execution_group_id,
            desired_stop=desired_stop,
            stop_reason=StopReason.CANCELLATION,
            now_us=context.cycle_now_us,
            grace_deadline_at_us=grace,
            faults=context.faults,
        )
        tightened.append(group.execution_group_id)
    progress_cancellation_participant(
        connection,
        RecordBlocked(
            last_error_json=canonical_json({"blockers": list(blockers)}),
            retry_at_us=(
                min(context.cycle_now_us + context.limits.cancellation_recheck_us,
                    min(deadline for _, deadline in deadlines if deadline > context.cycle_now_us))
                if only_remote_stop else context.cycle_now_us + context.limits.cancellation_recheck_us
            ),
            # A remote side that was never confirmed stopped can only be settled
            # by evidence from outside: report it as needing a person rather
            # than as something time will fix (ruling Q14).
            intervention_required=False if only_remote_stop else member.intervention_required,
        ),
        cancellation_id=candidate.cancellation_id,
        run_id=candidate.run_id,
        now_us=context.cycle_now_us,
        faults=context.faults,
    )
    return _MemberStep(completable=False, tightened_groups=tuple(tightened))


def _failed_owners(database: ControlDatabase, context: CycleContext, recorder: PhaseRecorder) -> None:
    """Start child cancellation only after a definitive failure. P4 owns terminal release."""
    scan = context.scan(P2_OWNERS, Phase.P2_INTENT)

    def read(window):
        return _read(database, lambda conn: engine_phases.failed_owner_children(conn, window=window))

    def act(edge: engine_phases.FailedOwnerChild) -> None:
        try:
            internals.commit(database, lambda conn: _cancel_failed_child(conn, edge, context))
        except CANDIDATE_FAILURES as error:
            recorder.fail_candidate(edge.run_id, error)

    page = read(scan.window)
    run_two_lanes(recorder=recorder, scan=scan, direct=(), candidates=page.candidates,
                  direct_first=False, direct_is_eligible=lambda _: False, scan_is_eligible=lambda _: True,
                  act_direct=lambda _: None, act_scan=act)
    close_scan(scan, page, recorder, probe=lambda window: next_generation_holds(read(window), lambda _: True))


def _cancel_failed_child(connection: sqlite3.Connection, edge: engine_phases.FailedOwnerChild,
                         context: CycleContext) -> None:
    """Freeze a still-live subtree once. Parent failure and existing child verdicts are immutable."""
    if not engine_phases.still_owned_after_failure(connection, edge):
        return
    cause = canonical_json({"reason": "owner_failed", "owner": edge.owner_id, "child": edge.run_id})
    key = digest_of(cause)
    request_cancel_participant(connection, CancelRequest(
        request_id=f"owner-failed-request:{key}", cancellation_id=f"owner-failed:{key}",
        requested_by="system", target_run_id=edge.run_id, requested_mode=CancellationMode.GRACEFUL,
        cause_json=cause, requested_deadline_at_us=edge.failed_at + 2_000_000),
        now_us=context.cycle_now_us, faults=context.faults)
