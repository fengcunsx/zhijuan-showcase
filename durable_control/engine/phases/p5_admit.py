"""P5: create and start new executions, last and never first.

Admission runs after stopping, reaping and settling for a reason that is not
about priority: a replacement must not be created while the execution it
replaces still holds a containment. By the time this phase runs, everything that
could have released an execution position this cycle already has, and everything
that could not is visibly still holding one — so ``claim_run`` refuses rather
than races.

Before any claim, two host-local filters apply (``engine.admission``): a backend
that cannot prove a containment EMPTY admits nothing, and a Run whose exact
Adapter binding does not resolve here is reported ``ADAPTER_UNAVAILABLE``. Both
write nothing and spend nothing.

The phase is then: T1 claims atomically, the backend allocates the containment
and starts the Worker outside any transaction, and the started Worker is handed
to the local supervisor. The supervisor — not P5 — is the source of READY: it
commits T2 when the Worker reports, and only then opens the Handler gate
(precheck C.3). P5 never waits for READY. A crash between T1 and the start leaves a
CLAIMED Attempt with an ALLOCATING Group, which the next cycle's startup deadline
finds; a failed start is fixed as a failure plus a stop intent **in this cycle**
and cleaned up by the next one's physical phase, because a tick never jumps back.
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
from durable_control.engine.backends import BackendUnavailable, ContainmentBackend
from durable_control.engine.context import P5_CLAIMS, CycleContext
from durable_control.engine.decisions import (
    execution_reason,
    is_claimable_now,
    stop_strength,
    system_seal_plan,
)
from durable_control.engine.admission import AdapterAvailability, admission_blocker
from durable_control.engine.handshake import LaunchSupervisor
from durable_control.engine.report import Phase
from durable_control.errors import DurableControlError
from durable_control.launch import LaunchSettings, WorkerLaunchSpec
from durable_control.model.enums import (
    OutcomeKind,
    SealReason,
    StopReason,
)
from durable_control.model.evidence import ObservationEvidence, canonical_json, digest_of
from durable_control.model.safety import BindingRef
from durable_control.persistence import internals
from durable_control.persistence.commands import (
    ClaimRunRequest,
    ClaimRunResult,
    SealAttemptRequest,
    SystemAuthority,
    open_claim_run,
    request_group_stop_participant,
    seal_attempt_participant,
)
from durable_control.persistence.internals import WorkerFence
from durable_control.model.run import Run
from durable_control.persistence.queries import engine_phases, lookups
from durable_control.persistence.queries.engine_phases import ClaimCandidate
from durable_control.persistence.queries.paging import Page, ScanWindow
from durable_control.ports import IdFactory


def admit(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    *,
    backend: ContainmentBackend,
    supervisor: LaunchSupervisor,
    adapters: AdapterAvailability,
    launch_settings: LaunchSettings,
    ids: IdFactory,
    handoff: tuple[str, ...] = (),
) -> None:
    """Claim and start eligible READY Runs after earlier phases release positions.

Two lanes share P5's action budget: P4's same-cycle READY handoffs are outside the scan generation, while the scan lane walks that generation. A lone eligible lane may use every slot; contested lanes alternate. T1 commits before physical calls, and the supervisor owns T2 and READY. P5 does not wait for READY.

Args:
    database: SQLite control database for claim and startup-repair transactions.
    context: Cycle time, limits, host identity, fault injector and lane cursors.
    recorder: P5 scan/action/blocker/failure accounting shared with the report.
    backend: Host containment implementation; calls run outside SQLite transactions.
    supervisor: Local owner that adopts a started Worker and completes its T2 handshake.
    adapters: Exact adapter bindings available on this host.
    launch_settings: Host registry, database and application-context values.
    ids: Factory for Attempt, Group, Worker and containment identities.
    handoff: Ordered Run ids P4 made READY this tick; they use the direct lane.

Returns:
    None. Successful starts are adopted locally; READY follows only after T2 commits.

Example:
    If P4 settles the approval Wait for ``run-ch12-review``, that Run id enters
    ``handoff``. With local ``chapter-writer@v3`` available and one action left, P5
    claims and starts the chapter Worker in this tick; the supervisor later commits READY.
    """
    if not context.admits_new_work():
        recorder.skip()
        return
    scan = context.scan(P5_CLAIMS, Phase.P5_ADMIT)
    page = _page(database, scan.window)
    started: set[str] = set()

    def claimable(run_id: str) -> bool:
        """Re-read a Run and apply the cycle-time and host admission gates.

Args:
    run_id: Candidate from a P4 handoff or READY scan row.

Returns:
    True only if the Run still exists, is claimable now, and its exact binding and
    backend capabilities are usable. False also covers duplicate, missing, stale,
    or not-yet-claimable candidates; only a resolved admission blocker is recorded
    in the phase outcome.

Example:
    READY ``run-ch12-review`` bound to local ``chapter-writer@v3`` returns True; if that
    exact version is unavailable, the predicate records ADAPTER_UNAVAILABLE and returns False.
        """
        if run_id in started:
            return False
        run = _read_run(database, run_id)
        if run is None or not is_claimable_now(run, now_us=context.cycle_now_us):
            return False
        blocker = admission_blocker(
            run,
            host_instance_id=context.host_instance_id,
            capabilities=backend.capabilities,
            adapters=adapters,
        )
        if blocker is not None:
            recorder.note_blocker(blocker)
            return False
        return True

    def start(run_id: str) -> None:
        """Run claim, physical start and local supervisor handoff for one eligible Run.

Args:
    run_id: Candidate selected by the direct or scan lane after ``claimable`` passes.

Returns:
    None. A backend start failure is sealed with a stop intent for next cycle's P3;
    successful evidence is adopted without waiting for READY.

Example:
    For ``run-ch12-review``, this callback calls ``_start_one``; after backend start,
    evidence goes to the supervisor while the Worker may still be pre-READY.
        """
        started.add(run_id)
        _start_one(
            database,
            context,
            recorder,
            run_id,
            _Launcher(backend=backend, supervisor=supervisor, settings=launch_settings),
            ids,
        )

    direct = tuple(dict.fromkeys(context.cursors.carry_over(_LANES) + tuple(handoff)))
    lanes = run_two_lanes(
        recorder=recorder,
        scan=scan,
        direct=direct,
        candidates=page.candidates,
        direct_first=context.cursors.direct_goes_first(_LANES),
        direct_is_eligible=claimable,
        scan_is_eligible=lambda candidate: claimable(candidate.run_id),
        act_direct=start,
        act_scan=lambda candidate: start(candidate.run_id),
    )
    if lanes.contended:
        context.cursors.flip(_LANES)
    context.cursors.defer(
        _LANES, lanes.leftover, limit=context.budget(Phase.P5_ADMIT).action_limit
    )
    if lanes.leftover:
        recorder.note_backlog()
    close_scan(
        scan,
        page,
        recorder,
        probe=lambda window: next_generation_holds(
            _page(database, window),
            lambda candidate: claimable(candidate.run_id),
        ),
    )


#: Lane key for P5's direct handoff in the cursor store.
_LANES = "p5.lanes"


def _page(database: ControlDatabase, window: ScanWindow) -> Page[ClaimCandidate]:
    """Read one bounded page of READY Run claim candidates on a short-lived connection.

Args:
    database: Control store holding the candidate Runs.
    window: Current generation/cursor bounds or a fresh close-scan probe window.

Returns:
    Page of ClaimCandidate rows, stable continuation cursor and generation exhaustion.

Example:
    A fresh P5 generation containing ``run-ch12-review`` returns that candidate; the
    connection closes before backend allocation starts.
    """
    connection = database.connect()
    try:
        return engine_phases.claimable_runs(connection, window=window)
    finally:
        connection.close()


def _read_run(database: ControlDatabase, run_id: str) -> Run | None:
    """Re-read a candidate Run after scanning, treating a stale/missing row as absent.

Args:
    database: Control store opened for this single lookup.
    run_id: Run id to resolve, such as ``run-ch12-review``.

Returns:
    Current Run model, or None when lookup raises DurableControlError.

Example:
    If ``run-ch12-review`` disappears after page selection, the lane drops it without
    issuing a claim.
    """
    connection = database.connect()
    try:
        return lookups.read_run(connection, run_id)
    except DurableControlError:
        return None
    finally:
        connection.close()


@dataclass(frozen=True, slots=True)
class _Launcher:
    """Bundle host dependencies used to turn a committed claim into a running Worker.

Attributes:
    backend: Containment create/start adapter called outside transactions.
    supervisor: Local owner that adopts evidence and commits T2.
    settings: Registry, database and application context copied into launch specs.

Example:
    Engine wiring passes its backend, matching LaunchSupervisor and LaunchSettings as
    one bundle; ``_start_one`` uses it for ``run-ch12-review`` after T1.
    """

    backend: ContainmentBackend
    supervisor: LaunchSupervisor
    settings: LaunchSettings


def _start_one(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    run_id: str,
    launcher: _Launcher,
    ids: IdFactory,
) -> None:
    """Commit T1, start the Worker outside the transaction, then hand it to the supervisor.

Args:
    database: Store for the atomic claim and startup-failure repair.
    context: Cycle time, action timeout, lease/startup durations and injected faults.
    recorder: Sink for candidate failures.
    run_id: READY Run selected for admission, e.g. ``run-ch12-review``.
    launcher: Host backend, supervisor and immutable launch settings.
    ids: Factory for containment and claim identities.

Returns:
    None. A stale re-read exits; a failed physical start is repaired in SQLite; successful
    evidence is offered to ``supervisor.adopt`` for the Worker-ready handshake.

Example:
    For ``run-ch12-review``, T1 stores a CLAIMED Attempt and ALLOCATING Group before the
    backend starts. P5 returns after supervisor adoption, before the Worker reports READY.
    """
    containment_ref = ids.new_id("containment")
    request = _claim_request(
        database, context, run_id, containment_ref, ids, launcher.backend
    )
    if request is None:
        return
    try:
        claim = open_claim_run(
            database, request, now_us=context.cycle_now_us, faults=context.faults
        )
    except CANDIDATE_FAILURES as error:
        recorder.fail_candidate(run_id, error)
        return
    launch = _launch_spec(database, context, request, claim, launcher.settings)
    try:
        evidence = _launch(launcher.backend, context, containment_ref, launch)
    except BackendUnavailable as error:
        _fix_startup_failure(database, context, recorder, run_id, claim, error)
        return
    try:
        launcher.supervisor.adopt(
            launch,
            evidence,
            now_us=context.cycle_now_us,
            lease_expires_at_us=context.cycle_now_us + context.limits.lease_us,
        )
    except CANDIDATE_FAILURES as error:
        recorder.fail_candidate(run_id, error)


def _launch_spec(
    database: ControlDatabase,
    context: CycleContext,
    request: ClaimRunRequest,
    claim: ClaimRunResult,
    settings: LaunchSettings,
) -> WorkerLaunchSpec:
    """Resolve the persisted Run binding and assemble the Worker's fenced launch contract.

Args:
    database: Store used to re-read the committed Run binding.
    context: Cycle timing and lease duration.
    request: T1 input with Run, Worker, containment and deadline identities.
    claim: T1 result with Attempt, Group and execution epoch.
    settings: Host registry/database/application-context configuration.

Returns:
    WorkerLaunchSpec with Run/Attempt/epoch/Worker/lease fence, fixed adapter binding,
    execution-basis digest and startup deadline.

Example:
    The ``run-ch12-review`` launch spec carries ``chapter-writer@v3`` read from its Run
    row and the Attempt/epoch returned by T1; it does not resolve a newer adapter version.
    """
    connection = database.connect()
    try:
        run = lookups.read_run(connection, request.run_id)
    finally:
        connection.close()
    return WorkerLaunchSpec(
        fence=WorkerFence(
            run_id=request.run_id,
            attempt_id=claim.attempt_id,
            run_execution_epoch=claim.run_execution_epoch,
            worker_id=request.worker_id,
            lease_epoch=request.lease_epoch,
        ),
        execution_group_id=claim.execution_group_id,
        containment_ref=request.containment_ref,
        backend_kind=request.backend_kind,
        binding=BindingRef(
            kind=run.kind,
            adapter_id=run.adapter_id,
            adapter_version=run.adapter_version,
            capability_digest=run.capability_digest,
        ),
        execution_basis_digest=digest_of(request.execution_basis_json),
        registry_entry=settings.registry_entry,
        database_path=settings.database_path,
        startup_deadline_at_us=request.startup_deadline_at_us,
        lease_us=context.limits.lease_us,
        application_context_json=settings.application_context_json,
        application_context_digest=settings.application_context_digest,
    )


def _claim_request(
    database: ControlDatabase,
    context: CycleContext,
    run_id: str,
    containment_ref: str,
    ids: IdFactory,
    backend: ContainmentBackend,
) -> ClaimRunRequest | None:
    """Re-read a Run and prepare the atomic request that creates its Attempt and Group.

Args:
    database: Store used to resolve the persisted execution basis.
    context: Cycle time, host id and lease/startup limits.
    run_id: Candidate Run such as ``run-ch12-review``.
    containment_ref: Reference the backend will allocate after T1.
    ids: Factory for Attempt, Group and Worker ids.
    backend: Backend kind persisted in the claim.

Returns:
    ClaimRunRequest capturing adapter identity/version/capability digest as canonical
    basis JSON, epoch 1, no slot and computed deadlines; None if the candidate vanished.
    Building this value performs no write.

Example:
    A surviving ``run-ch12-review`` bound to ``chapter-writer@v3`` yields a request that
    snapshots that binding and derives lease/startup deadlines from cycle time; T1 follows
    later through ``open_claim_run``.
    """
    connection = database.connect()
    try:
        run = lookups.read_run(connection, run_id)
    except DurableControlError:
        return None
    finally:
        connection.close()
    return ClaimRunRequest(
        run_id=run_id,
        attempt_id=ids.new_id("attempt"),
        execution_group_id=ids.new_id("group"),
        execution_reason=execution_reason(run),
        execution_basis_json=canonical_json(
            {
                "adapter_id": run.adapter_id,
                "adapter_version": run.adapter_version,
                "capability_digest": run.capability_digest,
            }
        ),
        worker_id=ids.new_id("worker"),
        lease_expires_at_us=context.cycle_now_us + context.limits.lease_us,
        startup_deadline_at_us=context.cycle_now_us + context.limits.startup_us,
        host_instance_id=context.host_instance_id,
        backend_kind=backend.capabilities.backend_kind,
        containment_ref=containment_ref,
        lease_epoch=1,
        slot_id=None,
        slot_generation=0,
    )


def _launch(
    backend: ContainmentBackend,
    context: CycleContext,
    containment_ref: str,
    launch: WorkerLaunchSpec,
) -> ObservationEvidence:
    """Create a containment and start its Worker outside every database transaction.

Args:
    backend: Physical implementation for containment create/start.
    context: Source of the per-action timeout for both calls.
    containment_ref: Reference persisted by the T1 claim.
    launch: WorkerLaunchSpec with claim fences and fixed adapter binding.

Returns:
    ObservationEvidence from backend.start, passed to the supervisor for T2.

Raises:
    BackendUnavailable: If create or start fails/times out. The caller records a failed
        start and persists a stop intent; a later cycle's P3 performs cleanup.

Example:
    After T1 assigns ``cg-ch12-1`` to ``run-ch12-review``, this helper creates that
    containment, starts its Worker, and returns the backend observation for adoption.
    """
    backend.create(
        containment_ref=containment_ref, timeout_us=context.limits.action_timeout_us
    )
    return backend.start(
        containment_ref=containment_ref,
        launch=launch,
        timeout_us=context.limits.action_timeout_us,
    )


def _fix_startup_failure(
    database: ControlDatabase,
    context: CycleContext,
    recorder: PhaseRecorder,
    run_id: str,
    claim: ClaimRunResult,
    error: BackendUnavailable,
) -> None:
    """Persist failed-start sealing and stop intent after a backend error.

Args:
    database: Control store for the repair transaction.
    context: Cycle time, effect targets and fault injector.
    recorder: Records the backend error and any repair-write failure.
    run_id: Run whose T1 claim failed to start.
    claim: T1 Attempt, Group and execution-epoch fences.
    error: BackendUnavailable from create/start.

Returns:
    None. One transaction seals the Attempt STARTUP_FAILED and requests Group stop;
    physical cleanup waits for next cycle's P3.

Example:
    If starting ``run-ch12-review`` times out after T1, this function records failure
    plus stop intent; next cycle P3 observes the containment.
    """
    recorder.fail_candidate(run_id, error)
    try:
        internals.commit(
            database,
            lambda connection: _seal_failed_start(
                connection, context, run_id, claim, error
            ),
        )
    except CANDIDATE_FAILURES as write_error:
        recorder.fail_candidate(run_id, write_error)


def _seal_failed_start(
    connection,
    context: CycleContext,
    run_id: str,
    claim: ClaimRunResult,
    error: BackendUnavailable,
) -> None:
    """Apply failed-start seal and stop participants on the caller-owned transaction.

Args:
    connection: Open transaction from ``internals.commit``; this helper never commits it.
    context: Cycle time, effect targets and participant fault injector.
    run_id: Run whose current Attempt and active Group member are resolved.
    claim: T1 Attempt, Group and execution-epoch identities.
    error: Physical failure included in canonical error evidence.

Raises:
    DurableControlError: If either participant rejects its precondition; the owner rolls
        back both writes.

Returns:
    None. On commit the Attempt is FAILURE/STARTUP_FAILED and its Group has a
    STARTUP_TIMEOUT stop intent.

Example:
    For ``run-ch12-review``, seal and stop participants share one connection; a stop
    refusal rolls back the seal, leaving the startup deadline as recovery backstop.
    """
    run = lookups.read_run(connection, run_id)
    attempt = lookups.read_attempt(connection, claim.attempt_id)
    member = lookups.read_active_member(connection, run_id)
    observed = canonical_json({"cause": str(SealReason.STARTUP_FAILED), "error": f"{error}"})
    plan = system_seal_plan(
        run,
        attempt=attempt,
        member=member,
        now_us=context.cycle_now_us,
        seal_reason=SealReason.STARTUP_FAILED,
        targets=context.effect_targets,
        evidence_json=observed,
    )
    seal_attempt_participant(
        connection,
        SealAttemptRequest(
            authority=SystemAuthority(
                run_id=run_id,
                attempt_id=claim.attempt_id,
                run_execution_epoch=claim.run_execution_epoch,
            ),
            outcome_kind=OutcomeKind.FAILURE,
            seal_reason=SealReason.STARTUP_FAILED,
            follow_up=plan.follow_up,
            reconciliation=plan.reconciliation,
            additional_reconciliations=plan.additional_reconciliations,
            error_json=observed,
            event_id=f"{claim.attempt_id}:{SealReason.STARTUP_FAILED}",
        ),
        now_us=context.cycle_now_us,
        faults=context.faults,
    )
    desired_stop, grace = stop_strength(member)
    request_group_stop_participant(
        connection,
        execution_group_id=claim.execution_group_id,
        desired_stop=desired_stop,
        stop_reason=StopReason.STARTUP_TIMEOUT,
        now_us=context.cycle_now_us,
        grace_deadline_at_us=grace,
        faults=context.faults,
    )
