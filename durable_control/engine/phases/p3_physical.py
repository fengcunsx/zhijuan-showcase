"""P3: act on persisted intents, and bring back evidence that carries a fence.

The shape of this phase is the whole of the atomicity argument. A short
transaction takes a Reaper fence; the physical calls happen **outside** any
transaction; a second short transaction records what was seen. Nothing spans the
two, so a crash anywhere leaves either a complete commit or nothing.

``EMPTY`` is the exception that proves the rule, and it is handled by *not*
writing. An authoritative EMPTY that another transaction could read would be
permission to start a replacement while this Attempt is still unfinalized, so the
proof is carried forward in memory and consumed by P4 inside the same transaction
that reaps, finalizes and releases. If this cycle dies before that, the proof
dies with it and the containment is observed again — which is the correct outcome,
because a remembered observation is not evidence.

``LIVE`` and ``UNKNOWN`` may be committed on their own precisely because they
release nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

from control_plane.database import ControlDatabase
from durable_control.engine.accounting import (
    CANDIDATE_FAILURES,
    PhaseRecorder,
    close_scan,
    next_generation_holds,
    run_two_lanes,
)
from durable_control.engine.backends import (
    BackendUnavailable,
    ContainmentBackend,
    Sighting,
)
from durable_control.engine.context import P3_GROUPS, CycleContext
from durable_control.engine.decisions import needs_physical_action, stop_call_strength
from durable_control.engine.report import Phase
from durable_control.engine.signals import VerifiedLocalFacts
from durable_control.errors import PreconditionFailed
from durable_control.model.enums import (
    AttemptStage,
    DesiredStop,
    GroupStage,
    Observation,
    ObservationEvidenceKind,
)
from durable_control.model.evidence import ObservationEvidence, canonical_json
from durable_control.persistence.commands import (
    open_claim_reaper,
    open_record_group_observation,
)
from durable_control.persistence.queries import engine_phases, lookups
from durable_control.persistence.queries.engine_phases import GroupCandidate
from durable_control.persistence.queries.paging import Page, ScanWindow


@dataclass(frozen=True, slots=True)
class EmptyProof:
    """Cycle-local proof that one fenced containment is empty and ready for P4.

    It is never persisted alone: P4 rechecks the same Reaper owner/epoch and consumes
    the proof in the transaction that reaps the Group and releases the execution
    position. If the cycle crashes first, the proof is lost and containment is
    observed again.

    Args:
        execution_group_id: Physical containment proven empty.
        attempt_id: Attempt that launched the containment.
        run_id: Run owning the Attempt.
        reaper_owner: Engine identity that held the fence during observation.
        reaper_epoch: Fencing epoch that prevents a stale observer from releasing it.
        evidence: Whole-containment empty evidence accepted by the reap command.
        root_exit_code: Root process exit status when the backend knows it.
        root_exited_at_us: Persisted-clock instant the root process exited, if known.

    Example:
        P3 proves the chapter worker's entire process group empty under reaper epoch 7;
        it passes that proof to P4 without writing EMPTY as a reusable database fact."""

    execution_group_id: str
    attempt_id: str
    run_id: str
    reaper_owner: str
    reaper_epoch: int
    evidence: ObservationEvidence
    root_exit_code: int | None = None
    root_exited_at_us: int | None = None


#: Lane key for P3's direct handoff in the cursor store.
_LANES = "p3.lanes"


def act_physically(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    backend: ContainmentBackend,
    facts: VerifiedLocalFacts,
    handoff: tuple[str, ...] = (),
) -> tuple[EmptyProof, ...]:
    """Stop and observe due containments, carrying Empty proofs to P4 in memory.

    The phase first acquires a Reaper fence in a short transaction, performs backend
    calls outside transactions, and then records non-empty evidence under that fence.
    An EMPTY proof is returned only in memory so the same cycle's P4 reap transaction
    can consume it atomically.

    Args:
        database: Durable-control database for fences and observation records.
        context: Cycle boundary, limits, clock instant, and fault injector.
        recorder: P3 scan/action accounting and isolated candidate failures.
        backend: Physical stop/observe boundary; never called with a DB transaction open.
        facts: P1-verified local signals attached to matching observations.
        handoff: Group ids whose stop intent P2 committed this cycle; direct lane work.

    Returns:
        EmptyProof tuple for containments proven empty during this cycle; P4 consumes
        them, while LIVE/UNKNOWN observations are persisted and need no proof object.

    Example:
        P2 commits FORCE for a chapter worker group; P3 handles the direct handoff,
        calls stop/observe outside SQL, and returns an EmptyProof for P4 if the entire
        group is empty."""
    scan = context.scan(P3_GROUPS, Phase.P3_PHYSICAL)
    page = _page(database, context, scan.window)
    proofs: list[EmptyProof] = []
    handled: set[str] = set()
    # A Worker verified to have exited is looked at now, not when its lease
    # runs out: if the whole containment is empty, P4 seals the execution as
    # WORKER_EXITED_WITHOUT_OUTCOME (precheck C.5).
    exited = facts.exited_groups()

    def act(candidate: GroupCandidate) -> None:
        """Act on one scanned Group that currently owes stop or observation work.

    Args:
        candidate: Group candidate selected by the current P3 scan page.

    Returns:
        None; a proof returned by ``_act_on`` is collected for same-cycle P4 handling.

    Example:
        A sealed chapter Attempt with a due stop intent is fenced, stopped, and
        observed; if empty, its proof is appended to P4's in-memory input."""
        handled.add(candidate.execution_group_id)
        proof = _act_on(database, context, recorder, backend, facts, candidate)
        if proof is not None:
            proofs.append(proof)

    def act_direct(group_id: str) -> None:
        """Re-read and act on a Group handed over from P2 or P1 this cycle.

    Args:
        group_id: Group identity from P2's committed stop handoff, a carried-over lane,
            or P1's verified root-exit facts.

    Returns:
        None; stale/moved-on handoffs become isolated candidate failures and do not
        prevent the scan lane from running.

    Example:
        If P2 just restamped ``group-ch12-attempt1`` with a stop intent, this callback
        re-reads it and acts in the same cycle; if it has already been REAPED, it is skipped."""
        try:
            candidate = _require_direct(database, group_id, exited=group_id in exited)
        except CANDIDATE_FAILURES as error:
            recorder.fail_candidate(group_id, error)
            return
        act(candidate)

    direct = context.cursors.carry_over(_LANES) + tuple(handoff) + exited
    lanes = run_two_lanes(
        recorder=recorder,
        scan=scan,
        direct=tuple(dict.fromkeys(direct)),
        candidates=page.candidates,
        direct_first=context.cursors.direct_goes_first(_LANES),
        direct_is_eligible=lambda group_id: group_id not in handled
        and _direct_candidate(database, group_id, exited=group_id in exited) is not None,
        scan_is_eligible=lambda candidate: candidate.execution_group_id not in handled
        and _is_due(database, candidate),
        act_direct=act_direct,
        act_scan=act,
    )
    if lanes.contended:
        context.cursors.flip(_LANES)
    context.cursors.defer(
        _LANES,
        lanes.leftover,
        limit=context.budget(Phase.P3_PHYSICAL).action_limit,
    )
    if lanes.leftover:
        recorder.note_backlog()
    close_scan(
        scan,
        page,
        recorder,
        probe=lambda window: next_generation_holds(
            _page(database, context, window),
            lambda candidate: _is_due(database, candidate),
        ),
    )
    return tuple(proofs)


def _page(
    database: ControlDatabase, context: CycleContext, window: ScanWindow
) -> Page[GroupCandidate]:
    """Read one P3 Group candidate page under the cycle generation window.

    Args:
        database: Control database for opening the short-lived read connection.
        context: Current cycle instant and the P3 scan-generation policy.
        window: Stable Group cursor/horizons for the current scan or next-generation probe.

    Returns:
        Page of typed GroupCandidates in the physical phase's retry/group-id order.

    Example:
        The main P3 scan uses its current Group cursor; a closed-generation probe uses
        the same query with ``beyond_horizon=True`` to detect newly due work."""
    connection = database.connect()
    try:
        return engine_phases.groups_to_stop_or_observe(
            connection, now_us=context.cycle_now_us, window=window
        )
    finally:
        connection.close()


def _direct_candidate(
    database: ControlDatabase, group_id: str, *, exited: bool = False
) -> GroupCandidate | None:
    """Check whether a handed-over Group still owes physical work.

    Args:
        database: Control database for the current Group read.
        group_id: Group id handed off or carried from an earlier P3 cycle.
        exited: True when a P1-verified local fact says the root process exited, making
            containment observation due even without a stop intent.

    Returns:
        Current GroupCandidate if its stop/observation gate still passes, otherwise None
        when it was reaped, moved on, or no longer needs physical action.

    Example:
        A worker exit fact makes its unreaped Group eligible for observation; a Group
        that P4 already reaped before the callback is discarded as stale."""
    connection = database.connect()
    try:
        group = lookups.read_group(connection, group_id)
    finally:
        connection.close()
    if group.stage is GroupStage.REAPED:
        return None
    candidate = GroupCandidate(
        execution_group_id=group.execution_group_id,
        run_id=group.run_id,
        attempt_id=group.attempt_id,
        stage=group.stage,
        desired_stop=group.desired_stop,
        observation=(
            Observation.UNKNOWN if group.observation is None else group.observation.observation
        ),
        containment_ref=group.containment_ref,
        grace_deadline_at_us=group.grace_deadline_at_us,
        retry_at_us=group.retry_at_us,
    )
    return candidate if exited or _is_due(database, candidate) else None


def _require_direct(
    database: ControlDatabase, group_id: str, *, exited: bool = False
) -> GroupCandidate:
    """Re-read a direct handoff and require that its physical-action gate still passes.

    Args:
        database: Control database for the current Group read.
        group_id: Group id P2 or P1 handed to this same-cycle direct lane.
        exited: Whether a verified local fact reports that the root process exited.

    Returns:
        Current GroupCandidate eligible for stop/observation.

    Raises:
        PreconditionFailed: If the Group moved on or no longer requires an action; the
            caller records this as an isolated stale-handoff failure.

    Example:
        Between P2's stop commit and P3's callback, another path may reap the Group;
        this check refuses to act on its stale handoff."""
    candidate = _direct_candidate(database, group_id, exited=exited)
    if candidate is None:
        raise PreconditionFailed(f"execution group {group_id!r} no longer owes an action")
    return candidate


def _act_on(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    backend: ContainmentBackend,
    facts: VerifiedLocalFacts,
    candidate: GroupCandidate,
) -> EmptyProof | None:
    """Take one eligible Group through fence acquisition, physical call and evidence handling.

    Args:
        database: Control database for fence and evidence transactions.
        context: Cycle deadline/instant, limits, host identity and fault injector.
        recorder: P3 action accounting and candidate-local failure sink.
        backend: Physical containment boundary called outside all DB transactions.
        facts: P1-verified local facts available to enrich a matching observation.
        candidate: Group whose persisted intent/observation state passed the due gate.

    Returns:
        EmptyProof when the backend proves the full containment empty; otherwise None
        after a LIVE/UNKNOWN observation is persisted or a candidate failure is recorded.

    Example:
        A P3 lease claims the Group, calls bounded stop then observe outside SQL, and
        returns the fence/evidence in an EmptyProof only when the whole group is empty."""
    try:
        lease = open_claim_reaper(
            database,
            execution_group_id=candidate.execution_group_id,
            reaper_owner=context.reaper_owner,
            now_us=context.cycle_now_us,
            lease_expires_at_us=context.cycle_now_us + context.limits.reaper_lease_us,
            faults=context.faults,
        )
    except CANDIDATE_FAILURES as error:
        recorder.fail_candidate(candidate.execution_group_id, error)
        return None
    try:
        sighting = _stop_and_observe(backend, context, candidate)
    except BackendUnavailable as error:
        _record_backend_failure(database, context, recorder, candidate, lease, error)
        return None
    fact = facts.fact_for(candidate.execution_group_id)
    exit_code = sighting.root_exit_code
    exited_at = sighting.root_exited_at_us
    if fact is not None and fact.attempt_id == candidate.attempt_id:
        exit_code = exit_code if exit_code is not None else fact.root_exit_code
        exited_at = exited_at if exited_at is not None else fact.root_exited_at_us
    if sighting.observation is Observation.EMPTY:
        return EmptyProof(
            execution_group_id=candidate.execution_group_id,
            attempt_id=candidate.attempt_id,
            run_id=candidate.run_id,
            reaper_owner=lease.reaper_owner,
            reaper_epoch=lease.reaper_epoch,
            evidence=sighting.evidence,
            root_exit_code=exit_code,
            root_exited_at_us=exited_at,
        )
    _record_sighting(
        database,
        context,
        recorder,
        candidate,
        lease,
        sighting,
        root_exit_code=exit_code,
        root_exited_at_us=exited_at,
    )
    return None


def _is_due(database: ControlDatabase, candidate: GroupCandidate) -> bool:
    """Check whether this Group candidate should consume a P3 physical action slot.

    Args:
        database: Control database used to read the paired Attempt's current stage.
        candidate: Current Group projection from the P3 query.

    Returns:
        True when a stop intent exists, a verified root-exit fact requires observation,
        the Attempt is sealed, or its observation is UNKNOWN; otherwise false.

    Example:
        A healthy RUNNING chapter worker with no stop intent is left alone; its sealed
        Attempt is observed even if no stop intent remains to deliver."""
    connection = database.connect()
    try:
        attempt = lookups.read_attempt(connection, candidate.attempt_id)
    finally:
        connection.close()
    return needs_physical_action(
        candidate.desired_stop,
        candidate.observation,
        attempt.stage in {AttemptStage.SEALED, AttemptStage.FINALIZED},
    )


def _stop_and_observe(
    backend: ContainmentBackend, context: CycleContext, candidate: GroupCandidate
) -> Sighting:
    """Deliver the persisted stop request if needed, then observe the same containment.

    No database transaction is open during either bounded backend call.

    Args:
        backend: Physical boundary for issuing stop and collecting a sighting.
        context: Per-action timeout and current cycle settings.
        candidate: Group carrying the stop intent and stable containment reference.

    Returns:
        Sighting containing the backend's LIVE or EMPTY result and any root exit facts.

    Raises:
        BackendUnavailable: If stop or observe fails/times out; callers persist UNKNOWN
        with BACKEND_ERROR evidence and a retry instant.

    Example:
        For a chapter Group marked GRACEFUL, the backend receives graceful stop before
        observe; after the persisted grace deadline the physical call may be FORCE."""
    if candidate.desired_stop is not DesiredStop.NONE:
        backend.stop(
            containment_ref=candidate.containment_ref,
            desired_stop=stop_call_strength(
                candidate.desired_stop,
                candidate.grace_deadline_at_us,
                context.cycle_now_us,
            ),
            timeout_us=context.limits.action_timeout_us,
        )
    return backend.observe(
        containment_ref=candidate.containment_ref,
        timeout_us=context.limits.action_timeout_us,
    )


def _record_sighting(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    candidate: GroupCandidate,
    lease,
    sighting: Sighting,
    *,
    root_exit_code: int | None,
    root_exited_at_us: int | None,
) -> None:
    """Record LIVE/UNKNOWN evidence under the Reaper fence used for observation.

    EMPTY is intentionally excluded: it is returned as an EmptyProof and consumed by
    P4 in the same cycle's reap/finalize transaction, never released as an independent
    persisted fact.

    Args:
        database: Control database for the fenced observation command.
        context: Cycle instant and fault injector.
        recorder: Candidate failure and deferred retry accounting.
        candidate: Group that was observed.
        lease: Reaper lease/owner/epoch held for that observation.
        sighting: Backend result being classified and recorded.
        root_exit_code: Root exit status when known.
        root_exited_at_us: Root process exit instant when known.

    Returns:
        None after committing LIVE or UNKNOWN evidence under the lease; an EMPTY
        sighting is not recorded here.

    Example:
        A LIVE chapter process sighting is recorded with the current reaper epoch, so
        the next P3 pass can retry later without allowing it to release the Run position."""
    retry_at = context.cycle_now_us + context.limits.retry_backoff_us
    try:
        open_record_group_observation(
            database,
            execution_group_id=candidate.execution_group_id,
            reaper_owner=lease.reaper_owner,
            reaper_epoch=lease.reaper_epoch,
            observation=sighting.observation,
            evidence=sighting.evidence,
            now_us=context.cycle_now_us,
            retry_at_us=retry_at,
            root_exit_code=root_exit_code,
            root_exited_at_us=root_exited_at_us,
            faults=context.faults,
        )
    except CANDIDATE_FAILURES as error:
        recorder.fail_candidate(candidate.execution_group_id, error)


def _record_backend_failure(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    candidate: GroupCandidate,
    lease,
    error: BackendUnavailable,
) -> None:
    """Persist a failed stop/observe as UNKNOWN and schedule the Group for retry.

    A backend exception proves nothing about process state and can never release an
    execution position. Recording its diagnostic and retry instant prevents a hot loop
    while allowing other Groups to progress.

    Args:
        database: Control database for the fenced UNKNOWN observation command.
        context: Current cycle time, retry cadence and fault injector.
        recorder: Candidate failure accounting.
        candidate: Group whose backend operation failed.
        lease: Reaper fence under which the attempted operation was made.
        error: Backend failure or timeout detail.

    Returns:
        None; a successfully recorded diagnosis marks the failure deferred.

    Example:
        If stopping ``group-ch12-attempt1`` times out, P3 stores UNKNOWN with
        BACKEND_ERROR evidence and ``retry_at_us`` instead of claiming the group is empty."""
    evidence = ObservationEvidence(
        kind=ObservationEvidenceKind.BACKEND_ERROR,
        containment_ref=candidate.containment_ref,
        scope="whole containment",
        detail=f"{type(error).__name__}",
    )
    try:
        open_record_group_observation(
            database,
            execution_group_id=candidate.execution_group_id,
            reaper_owner=lease.reaper_owner,
            reaper_epoch=lease.reaper_epoch,
            observation=Observation.UNKNOWN,
            evidence=evidence,
            now_us=context.cycle_now_us,
            last_error_json=canonical_json(
                {"error": f"{error}", "kind": type(error).__name__}
            ),
            retry_at_us=context.cycle_now_us + context.limits.retry_backoff_us,
            faults=context.faults,
        )
    except CANDIDATE_FAILURES as write_error:
        recorder.fail_candidate(candidate.execution_group_id, write_error)
    else:
        # The diagnosis and its retry instant committed, so this object is
        # scheduled rather than pending. Only a failure that could not even
        # record itself is still immediate backlog.
        recorder.fail_candidate(candidate.execution_group_id, error, deferred=True)
