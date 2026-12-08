"""P4: consume evidence and decisions, and move the logical state atomically.

Six channels, one rule each time: a single short transaction owns the whole
consequence of one fact. The reap channel is the strictest of them — evidence,
REAPED, FINALIZED, the release of the execution position, the Run's next stage,
both events and any folded terminal publication are one commit or none. That is
what keeps a proven-empty containment from becoming permission to start a
replacement before the Attempt it held is finalized.

Nothing here calls the operating system, and nothing here finishes half a
transaction from memory. A channel that fails leaves its object exactly as it
was, to be rediscovered from SQLite by a later cycle.

**What it hands forward.** A Run this phase makes READY was restamped by the
very commit that did so, which puts it outside the admission phase's current
scan generation. The phase therefore collects, from the *results* of the
commands it committed — never from a query over time or state — every Run that
may have become READY, and hands those ids to P5. The list is bounded only by
truncation at P5's budget, not by a per-command constant: one child's terminal
publication settles every OPEN Wait that targets it. Whatever P5 cannot take is
a persisted READY row that the next generation's scan finds.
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
    P4_RESIDUE,
    P4_RETRIES,
    P4_TERMINAL,
    P4_WAITS,
    CycleContext,
)
from durable_control.engine.decisions import deadline_resolution, system_seal_plan
from durable_control.engine.phases.p3_physical import EmptyProof
from durable_control.engine.phases.p2_intent import CompletableMember
from durable_control.engine.report import Phase
from durable_control.errors import PreconditionFailed
from durable_control.model.enums import (
    AttemptStage,
    GroupStage,
    Observation,
    OutcomeKind,
    ResultKind,
    RunStage,
    SealReason,
    StorageKind,
)
from durable_control.model.evidence import canonical_json
from durable_control.model.wait import submission_source_for
from durable_control.persistence import internals
from durable_control.persistence.commands import (
    CompleteMember,
    ExpireRemoteStop,
    ReapRequest,
    ReapResult,
    SealFacts,
    SystemSeal,
    TerminalizeRequest,
    TerminalizeResult,
    open_expire_retry_arrangement,
    open_progress_cancellation,
    open_reap_and_finalize,
    open_settle_wait,
    open_terminalize_run,
)
from durable_control.persistence.commands.terminalize_run import terminal_blockers
from durable_control.persistence.internals import ResultBody
from durable_control.persistence.queries import engine_phases, lookups
from durable_control.persistence.queries.engine_phases import (
    ResidueCandidate,
    RetryExpiryCandidate,
    TerminalObligationCandidate,
    WaitDeadlineCandidate,
)
from durable_control.persistence.queries.paging import Page

CandidateT = TypeVar("CandidateT")
from durable_control.persistence.wait_mechanics import WaitSubmission


@dataclass(slots=True)
class SettleOutcome:
    """The Runs P4's committed commands made eligible for same-cycle P5 consideration.

    Args:
        ready_candidates: Deduplicated Run ids in commit order, sourced from command
            results that may have transitioned a Run to READY.

    Example:
        Settling an extraction child's terminal Wait can make its chapter parent READY;
        P4 records that parent id so P5 can re-read and attempt the full claim gate."""

    ready_candidates: list[str] = field(default_factory=list)

    def add(self, run_id: str) -> None:
        """Record one newly READY Run for same-cycle P5 consideration, once.

    Args:
        run_id: Run id reported by a command result as potentially READY.

    Returns:
        None; repeated ids keep their original order and are ignored.

    Example:
        Two child settlements can make ``run-chapter-12`` eligible through duplicate
        Wait results; the handoff contains it once at its first commit position."""
        if run_id not in self.ready_candidates:
            self.ready_candidates.append(run_id)


def settle(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    *,
    proofs: tuple[EmptyProof, ...],
    completable_members: tuple[CompletableMember, ...],
) -> SettleOutcome:
    """Run P4's evidence-consuming channels once, then return READY handoffs to P5.

    Each candidate consequence commits in its own short command transaction. Order is
    reap proofs, repair eligible residue, expired Waits, expired retries, cancellation
    members, then terminal obligations. This phase makes no physical calls.

    Args:
        database: Control database for bounded reads and per-candidate commands.
        context: Cycle instant, scan windows, policies and fault injector.
        recorder: P4 examination/action/backlog and candidate failure accounting.
        proofs: Cycle-local P3 Empty proofs; only consumed proofs can release positions.
        completable_members: P2 cancellation members whose blockers already cleared.

    Returns:
        SettleOutcome with deduplicated Run ids that committed a READY transition and
        may be tried by P5 in the current cycle.

    Example:
        A P3 proof for an empty chapter extraction group is rechecked and consumed with
        Attempt finalization; if that wakes its parent Wait, P5 receives the parent id."""
    outcome = SettleOutcome()
    _reap_proven_empty(database, context, recorder, outcome, proofs)
    _repair_residue(database, context, recorder, outcome)
    _settle_expired_waits(database, context, recorder, outcome)
    _expire_retry_arrangements(database, context, recorder)
    _complete_members(database, context, recorder, outcome, completable_members)
    _discharge_terminal_obligations(database, context, recorder, outcome)
    recorder.note_handoff(tuple(outcome.ready_candidates))
    return outcome


def _read(
    database: ControlDatabase, read: Callable[[sqlite3.Connection], Page[CandidateT]]
) -> Page[CandidateT]:
    """Run one read-only candidate query on a short-lived connection.

    Args:
        database: Control database providing the query connection.
        read: Callback returning one bounded Page from that connection.

    Returns:
        The query's Page with candidates, stable cursors and generation exhaustion.

    Example:
        P4 reads one due-Wait page, closes its connection, then settles each candidate
        in its own command transaction."""
    connection = database.connect()
    try:
        return read(connection)
    finally:
        connection.close()


def _hand_over_waiters(
    database: ControlDatabase,
    outcome: SettleOutcome,
    terminal: TerminalizeResult | None,
) -> None:
    """Collect only waiters named by a terminal publication's settled Wait ids.

    The command result is the authority: querying by child Run could include old Waits
    that settled in earlier cycles and incorrectly treat their owners as newly READY.

    Args:
        database: Control database used to resolve each settled Wait id to its waiter Run.
        outcome: Collector of deduplicated same-cycle READY candidate ids.
        terminal: Applied/replayed terminal publication, or None when no publication ran.

    Returns:
        None; each waiter named by the command result is added once, in first-seen order.

    Example:
        When child ``run-extract-12`` terminalizes and settles the current parent Wait,
        P4 hands ``run-chapter-12`` to P5; an older already-settled Wait is not included."""
    if terminal is None or not terminal.settled_wait_ids:
        return
    connection = database.connect()
    try:
        for wait_id in terminal.settled_wait_ids:
            outcome.add(lookups.read_wait(connection, wait_id).waiter_run_id)
    finally:
        connection.close()


# --------------------------------------------------------------------------- #
# (a) Proven-empty containments
# --------------------------------------------------------------------------- #


def _reap_proven_empty(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    outcome: SettleOutcome,
    proofs: tuple[EmptyProof, ...],
) -> None:
    """Consume this cycle's Empty proofs and atomically release their execution positions.

    Proofs that cannot be started before the P4 action budget ends are not retained;
    they must be observed again next cycle. Each successful transaction combines
    proof/fence validation, Group REAPED, Attempt FINALIZED, Run transition/events and
    any folded terminal publication.

    Args:
        database: Control database for per-proof reap transactions.
        context: Cycle timestamp and injected faults.
        recorder: P4 action accounting and isolated candidate failures.
        outcome: Collector for any Run made READY by a completed reap transaction.
        proofs: P3's cycle-local proof tuple.

    Returns:
        None; successful commands update ``outcome`` from their committed result.

    Example:
        If the action budget cannot reach an Empty proof for a chapter worker Group,
        P4 drops that proof at cycle end and P3 must observe the Group again next cycle."""
    for proof in proofs:
        if not recorder.may_act():
            recorder.note_backlog()
            return
        recorder.examine()
        recorder.act()
        try:
            result = open_reap_and_finalize(
                database,
                ReapRequest(
                    execution_group_id=proof.execution_group_id,
                    reaper_owner=proof.reaper_owner,
                    reaper_epoch=proof.reaper_epoch,
                    empty_evidence=proof.evidence,
                    system_seal=_system_seal_for(database, context, proof),
                    publish_terminal=True,
                ),
                now_us=context.cycle_now_us,
                faults=context.faults,
            )
        except CANDIDATE_FAILURES as error:
            recorder.fail_candidate(proof.execution_group_id, error)
            continue
        if result.run_stage is RunStage.READY:
            outcome.add(result.run_id)
        _hand_over_waiters(database, outcome, result.terminal)


def _system_seal_for(
    database: ControlDatabase, context: CycleContext, proof: EmptyProof
) -> SystemSeal | None:
    """Build the system seal required when an empty worker never reported an outcome.

    An empty containment with an unsealed Attempt means the Worker vanished; that does
    not prove its novel-writing side effects did not happen. The same pure recovery
    logic used by P2 selects the follow-up and uncertain-effect obligations.

    Args:
        database: Control database for reading current Run/Attempt/cancellation facts.
        context: Cycle time, target resolver, and injected command faults.
        proof: Empty proof identifying the lost execution and its fenced evidence.

    Returns:
        SystemSeal request if the Attempt still accepts results; None if it was already
        sealed and the reap needs no additional system seal.

    Example:
        A chapter worker proven empty before any T2/ready report gets an explicit
        worker-exited-without-outcome seal rather than an invented SUCCESS verdict."""
    connection = database.connect()
    try:
        attempt = lookups.read_attempt(connection, proof.attempt_id)
        if attempt.stage not in {AttemptStage.CLAIMED, AttemptStage.RUNNING}:
            return None
        run = lookups.read_run(connection, proof.run_id)
        member = lookups.read_active_member(connection, proof.run_id)
    finally:
        connection.close()
    observed = canonical_json(
        {
            "cause": str(SealReason.WORKER_EXITED_WITHOUT_OUTCOME),
            "evidence_kind": str(proof.evidence.kind),
            "root_exit_code": proof.root_exit_code,
        }
    )
    plan = system_seal_plan(
        run,
        attempt=attempt,
        member=member,
        now_us=context.cycle_now_us,
        seal_reason=SealReason.WORKER_EXITED_WITHOUT_OUTCOME,
        targets=context.effect_targets,
        evidence_json=observed,
    )
    return SystemSeal(
        facts=SealFacts(
            outcome_kind=OutcomeKind.FAILURE,
            seal_reason=SealReason.WORKER_EXITED_WITHOUT_OUTCOME,
            error_json=observed,
            reconciliation_id=plan.reconciliation_id(),
        ),
        follow_up=plan.follow_up,
        reconciliation=plan.reconciliation,
        additional_reconciliations=plan.additional_reconciliations,
    )


# --------------------------------------------------------------------------- #
# (b) Defensive residue repair
# --------------------------------------------------------------------------- #


def _repair_residue(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    outcome: SettleOutcome,
) -> None:
    """Scan and repair a REAPED Group whose paired Attempt was not finalized.

    This is not a state produced by normal commands, which commit REAPED and FINALIZED
    together. Repair uses only the Group's persisted whole-containment EMPTY proof and
    fence data; a sealed Attempt with a non-reaped Group is ordinary cleanup, not residue.

    Args:
        database: Control database for residue reads and repair transactions.
        context: P4 scan generation, cycle instant and fault injector.
        recorder: Candidate/action accounting and repair failure isolation.
        outcome: Collector of Run ids made READY by successful repair publication.

    Returns:
        None; successful repairs hand newly READY waiters to P5.

    Example:
        An abnormal REAPED chapter Group with valid persisted EMPTY evidence
        but an Attempt still SEALED is re-submitted once through the reap command."""
    scan = context.scan(P4_RESIDUE, Phase.P4_SETTLE)
    page = _read(
        database,
        lambda connection: engine_phases.finalize_residue(connection, window=scan.window),
    )

    def act(candidate: ResidueCandidate) -> None:
        """Apply the selected residue repair and collect any resulting READY handoff.

            Args:
                candidate: REAPED Group selected because its Attempt is not FINALIZED.

            Returns:
                None. A successful repair can add its terminal result's READY waiter Run
                to ``outcome`` for P5 in this cycle.

            Example:
                For a chapter Group already REAPED with a still-SEALED Attempt, this
                callback re-submits the saved EMPTY proof; if the command returns a
                READY waiter Run, that id is added to the cycle handoff set.
        """
        try:
            result = _repair_one(database, context, candidate.execution_group_id)
        except CANDIDATE_FAILURES as error:
            recorder.fail_candidate(candidate.execution_group_id, error)
            return
        if result.run_stage is RunStage.READY:
            outcome.add(result.run_id)
        _hand_over_waiters(database, outcome, result.terminal)

    def is_residue(candidate: ResidueCandidate) -> bool:
        """Check whether this Group/Attempt pair is an abnormal repair candidate.

    Args:
        candidate: Pair selected by the shared residue query.

    Returns:
        True only for a REAPED Group whose paired Attempt is not yet FINALIZED; false
        for normal sealed execution cleanup or an already finalized pair.

    Example:
        ``group_stage=REAPED`` with ``attempt_stage=SEALED`` is a residue; a RUNNING
        Group with that Attempt is still waiting for P3 empty proof."""
        return candidate.group_stage is GroupStage.REAPED

    run_two_lanes(
        recorder=recorder,
        scan=scan,
        direct=(),
        candidates=page.candidates,
        direct_first=False,
        direct_is_eligible=lambda _: False,
        scan_is_eligible=is_residue,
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
            is_residue,
        ),
    )


def _repair_one(
    database: ControlDatabase, context: CycleContext, execution_group_id: str
) -> ReapResult:
    """Re-submit a REAPED Group's own proof to finish its Attempt and Run transition.

    Args:
        database: Control database owning the Group, Attempt and reap receipt.
        context: Current time and fault points used by the reap command.
        execution_group_id: Reaped Group identity whose recorded proof supports repair.

    Returns:
        ReapResult from the repair command, including terminal publication if folded in.

    Raises:
        PreconditionFailed: If the Group lacks authoritative whole-containment EMPTY proof.
        FenceRejected: If the recorded Reaper owner/epoch is no longer valid.

    Example:
        A repair of ``group-ch12-attempt1`` succeeds only by resubmitting its persisted
        proof; P4 cannot manufacture an empty sighting from current process absence."""
    connection = database.connect()
    try:
        group = lookups.read_group(connection, execution_group_id)
    finally:
        connection.close()
    observation = group.observation
    if (
        observation is None
        or observation.observation is not Observation.EMPTY
        or not observation.evidence.proves_empty
        or group.reaper is None
    ):
        raise PreconditionFailed(
            f"execution group {execution_group_id!r} carries no proof that would "
            "support a defensive repair"
        )
    proof = EmptyProof(
        execution_group_id=group.execution_group_id,
        attempt_id=group.attempt_id,
        run_id=group.run_id,
        reaper_owner=group.reaper.owner,
        reaper_epoch=group.reaper.epoch,
        evidence=observation.evidence,
        root_exit_code=group.root_exit_code,
        root_exited_at_us=group.root_exited_at_us,
    )
    return open_reap_and_finalize(
        database,
        ReapRequest(
            execution_group_id=proof.execution_group_id,
            reaper_owner=proof.reaper_owner,
            reaper_epoch=proof.reaper_epoch,
            empty_evidence=proof.evidence,
            system_seal=_system_seal_for(database, context, proof),
            publish_terminal=True,
            event_id_prefix=f"{proof.attempt_id}:repair",
        ),
        now_us=context.cycle_now_us,
        faults=context.faults,
    )


# --------------------------------------------------------------------------- #
# (c) Waits past their deadline
# --------------------------------------------------------------------------- #


def _settle_expired_waits(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    outcome: SettleOutcome,
) -> None:
    """Settle every due OPEN Wait with its kind-specific deadline answer.

    TIMER means the condition elapsed; a human/child Wait deadline means timeout.
    The settle command rechecks generation, OPEN state and idempotency in its own
    transaction before publishing a round outcome.

    Args:
        database: Control database for due Wait scans and settlement commands.
        context: Cycle instant, scan bounds and fault injector.
        recorder: P4 action/failure accounting.
        outcome: Collector for waiters made READY by completed rounds.

    Returns:
        None; newly eligible waiters are collected from settlement results.

    Example:
        A chapter's timed author approval becomes DEADLINE_EXCEEDED at its timeout;
        an elapsed TIMER member instead becomes TIMER_ELAPSED."""
    scan = context.scan(P4_WAITS, Phase.P4_SETTLE)
    page = _read(
        database,
        lambda connection: engine_phases.waits_past_deadline(
            connection, now_us=context.cycle_now_us, window=scan.window
        ),
    )

    def act(candidate: WaitDeadlineCandidate) -> None:
        """Resolve one due Wait according to its persisted kind and publish the round result.

            Args:
                candidate: Due OPEN Wait id and deadline returned by the P4 scan.

            Returns:
                None. On successful settlement, adds the round's waiter Run id to
                ``outcome``; candidate command failures are recorded and isolated.

            Example:
                When a chapter's author-approval Wait reaches its deadline, the callback
                reads its kind, chooses that kind's deadline resolution, and adds the
                completed round's waiter Run to P5 handoffs.
        """
        connection = database.connect()
        try:
            kind = lookups.read_wait(connection, candidate.wait_id).kind
        finally:
            connection.close()
        resolution = deadline_resolution(kind)
        try:
            result = open_settle_wait(
                database,
                WaitSubmission(
                    wait_id=candidate.wait_id,
                    resolution_kind=resolution,
                    resolution_json=canonical_json(
                        {"deadline_at_us": candidate.deadline_at_us}
                    ),
                    submission_source=submission_source_for(kind),
                    accepted_submission_id=f"{candidate.wait_id}:deadline",
                    result_body=ResultBody(
                        result_ref=f"{candidate.wait_id}:deadline",
                        result_kind=ResultKind.WAIT_ROUND,
                        storage_kind=StorageKind.INLINE,
                        payload_json=canonical_json(
                            {
                                "resolution": str(resolution),
                                "deadline_at_us": candidate.deadline_at_us,
                            }
                        ),
                    ),
                ),
                now_us=context.cycle_now_us,
                faults=context.faults,
            )
        except CANDIDATE_FAILURES as error:
            recorder.fail_candidate(candidate.wait_id, error)
            return
        outcome.add(result.round_outcome.waiter_run_id)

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
                lambda connection: engine_phases.waits_past_deadline(
                    connection, now_us=context.cycle_now_us, window=window
                ),
            ),
            lambda candidate: True,
        ),
    )


# --------------------------------------------------------------------------- #
# (d) Retry arrangements that can no longer be claimed
# --------------------------------------------------------------------------- #


def _expire_retry_arrangements(
    database: ControlDatabase, context: CycleContext, recorder: PhaseRecorder
) -> None:
    """Close recovery arrangements whose claim deadline has arrived.

    A retry at or after its recovery deadline cannot be admitted. Leaving the pending
    arrangement would strand the Run in READY with a retry nothing may claim, so P4
    moves it toward terminal publication and does not hand it to P5.

    Args:
        database: Control database for retry-expiry scans and command transactions.
        context: Persisted cycle instant, scan window and fault injector.
        recorder: P4 scan/action/failure accounting.

    Returns:
        None; retry-expiry outcomes do not create READY claim handoffs.

    Example:
        A chapter retry with deadline ``1_800_000_000_000_000`` is finalized at that
        exact instant, matching the claim gate's closed ``now >= deadline`` boundary."""
    scan = context.scan(P4_RETRIES, Phase.P4_SETTLE)
    page = _read(
        database,
        lambda connection: engine_phases.expiring_retry_arrangements(
            connection, now_us=context.cycle_now_us, window=scan.window
        ),
    )

    def act(candidate: RetryExpiryCandidate) -> None:
        """Expire one retry arrangement whose admission deadline has arrived.

            Args:
                candidate: Run id and source Attempt id for the expired retry.

            Returns:
                None. This command moves the expired retry toward terminal publication;
                it does not add a READY claim handoff.

            Example:
                For an extraction Run whose retry source Attempt has deadline
                ``1_800_000_000_000_000``, when P4's cycle time reaches that value,
                the callback closes that arrangement through
                ``open_expire_retry_arrangement``.
        """
        try:
            open_expire_retry_arrangement(
                database,
                run_id=candidate.run_id,
                source_attempt_id=candidate.retry_source_attempt_id,
                now_us=context.cycle_now_us,
                faults=context.faults,
            )
        except CANDIDATE_FAILURES as error:
            recorder.fail_candidate(candidate.run_id, error)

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
                lambda connection: engine_phases.expiring_retry_arrangements(
                    connection, now_us=context.cycle_now_us, window=window
                ),
            ),
            lambda candidate: True,
        ),
    )


# --------------------------------------------------------------------------- #
# (e) and (f) Cancellation completion and terminal publication
# --------------------------------------------------------------------------- #


def _complete_members(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    outcome: SettleOutcome,
    members: tuple[CompletableMember, ...],
) -> None:
    """Publish terminal completion for cancellation members P2 found unblocked.

    The terminalize participant commits member completion, Run terminal result, parent
    Wait/Notification effects and Ownership release together. P4 uses command-returned
    settled Wait ids to hand parent Runs to P5.

    Args:
        database: Control database for member completion transactions.
        context: Current time and fault injector.
        recorder: P4 action accounting and candidate failure isolation.
        outcome: Collector for newly READY waiter Runs.
        members: Cancellation/member pairs P2 determined completable.

    Returns:
        None; terminal publications may add waiter Run ids to ``outcome``.

    Example:
        When an extraction child cancellation has drained, its terminal result and the
        parent chapter's cancellation Wait settlement commit atomically; P5 can receive
        that parent only if the actual command result says its Wait was settled."""
    for member in members:
        cancellation_id, run_id = member.cancellation_id, member.run_id
        if not recorder.may_act():
            recorder.note_backlog()
            return
        recorder.examine()
        recorder.act()
        try:
            result = open_progress_cancellation(
                database,
                ExpireRemoteStop() if member.expire_remote_stop else CompleteMember(),
                cancellation_id=cancellation_id,
                run_id=run_id,
                now_us=context.cycle_now_us,
                faults=context.faults,
            )
        except CANDIDATE_FAILURES as error:
            recorder.fail_candidate(run_id, error)
            continue
        _hand_over_waiters(database, outcome, result.terminal)


def _discharge_terminal_obligations(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    outcome: SettleOutcome,
) -> None:
    """Publish Runs in FINALIZING or CANCELLING whose remaining obligations are clear.

    FINALIZING uses terminalize_run. CANCELLING uses progress_cancellation so the
    terminal publication and membership completion share one commit and cannot diverge.

    Args:
        database: Control database for readiness reads and terminal commands.
        context: Cycle time, limits and fault injector.
        recorder: P4 candidate/action accounting.
        outcome: Collector of waiters settled by published terminal results.

    Returns:
        None; successful terminal publications may create same-cycle P5 handoffs.

    Example:
        A FINALIZING chapter Run publishes directly through terminalize_run; a
        CANCELLING extraction Run publishes through its cancellation member participant."""
    scan = context.scan(P4_TERMINAL, Phase.P4_SETTLE)
    page = _read(
        database,
        lambda connection: engine_phases.runs_with_terminal_obligations(
            connection, window=scan.window
        ),
    )

    def act(candidate: TerminalObligationCandidate) -> None:
        """Publish one candidate only when its terminal obligations are clear.

            Args:
                candidate: FINALIZING or CANCELLING Run plus its scan ordering key.

            Returns:
                None. A successful terminal result is inspected for settled Waiters
                that can be handed to P5 in this cycle.

            Example:
                A FINALIZING chapter Run with no remaining obligations is published by
                ``terminalize_run``; its settled Waiter ids are then collected for P5.
        """
        plan = _publication_plan(database, candidate.run_id)
        if plan is None:
            return
        try:
            terminal = _publish(database, context, candidate.run_id, plan)
        except CANDIDATE_FAILURES as error:
            recorder.fail_candidate(candidate.run_id, error)
            return
        _hand_over_waiters(database, outcome, terminal)

    def is_ready(candidate: TerminalObligationCandidate) -> bool:
        """Pre-filter whether this terminal-obligation candidate has no remaining blocker.

    Args:
        candidate: Run selected from FINALIZING/CANCELLING obligations.

    Returns:
        True when ``_publication_plan`` finds a direct or coupled publication path;
        false while the Run still owes work or external input.

    Example:
        A chapter Run with an open author-review Wait returns false and is not
        terminalized; after that Wait closes, it may pass this prefilter."""
        return _publication_plan(database, candidate.run_id) is not None

    run_two_lanes(
        recorder=recorder,
        scan=scan,
        direct=(),
        candidates=page.candidates,
        direct_first=False,
        direct_is_eligible=lambda _: False,
        scan_is_eligible=is_ready,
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
                lambda connection: engine_phases.runs_with_terminal_obligations(
                    connection, window=window
                ),
            ),
            is_ready,
        ),
    )


def _publication_plan(database: ControlDatabase, run_id: str) -> str | None:
    """Pre-filter whether a Run's terminal publication is worth attempting.

    This is not the authoritative completion decision; the publishing command rechecks
    all blockers and fences inside its transaction.

    Args:
        database: Control database for fresh Run and obligation reads.
        run_id: FINALIZING/CANCELLING Run candidate.

    Returns:
        Cancellation id when publication must complete an active member, empty string
        for direct FINALIZING publication, or None when obligations remain.

    Example:
        A FINALIZING chapter Run with no open Waits, live Groups or reconciliation
        returns the direct-publication marker; an active cancellation member returns
        its cancellation id for the coupled completion path."""
    connection = database.connect()
    try:
        run_row = internals.load_run_row(connection, run_id)
        if terminal_blockers(connection, run_row):
            return None
        if RunStage(str(run_row["stage"])) is RunStage.CANCELLING:
            member = lookups.read_active_member(connection, run_id)
            return None if member is None else member.cancellation_id
        return ""
    finally:
        connection.close()


def _publish(
    database: ControlDatabase, context: CycleContext, run_id: str, plan: str
) -> TerminalizeResult | None:
    """Publish one ready Run through the participant required by its stage.

    Args:
        database: Control database for terminal publication.
        context: Cycle time and injected fault points.
        run_id: Run whose terminal obligations were rechecked as discharged.
        plan: Cancellation id for coupled member completion, or empty string for direct
            FINALIZING publication.

    Returns:
        TerminalizeResult from whichever command entry point committed, or None when
        the command reports no publication due to a concurrent state change.

    Raises:
        DurableControlError: If the command refuses/fails; its transaction rolls back.

    Example:
        A CANCELLING chapter child uses its cancellation id so the terminal result and
        cancellation-member completion are one atomic write."""
    if plan:
        return open_progress_cancellation(
            database,
            CompleteMember(),
            cancellation_id=plan,
            run_id=run_id,
            now_us=context.cycle_now_us,
            faults=context.faults,
        ).terminal
    return open_terminalize_run(
        database,
        TerminalizeRequest(run_id=run_id),
        now_us=context.cycle_now_us,
        faults=context.faults,
    )
