"""The one orchestrator: a serial, bounded, replayable cycle.

``tick`` is not a long poll. It discovers what is currently owed from SQLite,
advances it through the narrow commands and the physical port, and returns what
it found. It never waits for a Worker, an external system or a physical cleanup;
the Driver decides when to call it again.

Three properties are structural rather than defensive:

* **Serial.** One lock covers a whole cycle and ``stop_claiming``, so the
  boundary between "still admitting" and "no longer admitting" is a point, not a
  window. A CLOSED host refuses to tick at all.
* **Forward only.** Each phase runs at most once. An obligation a later phase
  creates for an earlier one is not chased within the cycle; it is reported as
  ``NOW`` and picked up by the next one, which is also exactly what happens after
  a crash — so the recovery path and the normal path are the same path.
* **Bounded.** Every phase has its own scan and action budget. Running out is
  reported as backlog, never worked around by looping.
"""

from __future__ import annotations

import sqlite3
import threading
from typing import Callable, TypeVar

from control_plane.database import ControlDatabase
from durable_control.engine.accounting import PhaseRecorder
from durable_control.engine.backends import ContainmentBackend, InMemoryContainment
from durable_control.engine.context import (
    NO_FAULTS,
    ClaimGate,
    CursorStore,
    CycleDeadline,
    CycleContext,
    EngineLimits,
)
from durable_control.engine.admission import AdapterAvailability, AnyAdapterAvailable
from durable_control.engine.handshake import (
    CommandWorkerHandshake,
    InlineReadySupervisor,
    LaunchSupervisor,
    WorkerHandshake,
)
from durable_control.launch import LaunchSettings
from durable_control.engine.phases import (
    p1_refresh,
    p2_intent,
    p3_physical,
    p4_settle,
    p5_admit,
    p6_report,
)
from durable_control.engine.report import (
    CycleReport,
    HostState,
    Phase,
    PhaseOutcome,
)
from durable_control.engine.signals import (
    LocalSignalSource,
    NoLocalSignals,
    VerifiedLocalFacts,
)
from durable_control.errors import DurableControlError
from durable_control.persistence import internals
from durable_control.persistence.queries import engine_phases, lookups
from durable_control.persistence.queries.paging import ScanWindow
from durable_control.ports import (
    Clock,
    EffectTargets,
    FaultPoints,
    IdFactory,
    MonotonicClock,
    RunIdentityEffectTargets,
    SystemMonotonicClock,
    UuidIdFactory,
)

T = TypeVar("T")


class EngineClosed(DurableControlError):
    """Raised when ``tick`` is called on a host that has already closed.

    Example:
        Once ``engine.close()`` returns ``True``, a later ``engine.tick()``
        raises ``EngineClosed`` because the host has proved its local resources
        released.
    """


class DurableEngine:
    """The only thing that orchestrates a complete lifecycle cycle.

        The Engine owns no domain rules. It decides *what is owed* and *in what
        order*, and delegates every state change to a narrow command that re-proves
        its own preconditions. Nothing here writes SQL.

    Args:
        database: Control database holding Runs, Attempts, lifecycle events and
            command receipts for this host.
        clock: Injected wall clock; one reading fixes the time boundary for a
            cycle and all commands it invokes.
        ids: Identity source for newly claimed Attempts, Groups, Workers and
            containment handles; defaults to UUIDs.
        backend: Physical containment port; omitted configuration uses the
            in-memory backend for non-process execution.
        handshake: Worker READY/T2 handshake port; omitted configuration uses
            the command-backed inline handshake.
        signals: Source of volatile host-local facts such as process exits.
        faults: Optional injected command failure points; production uses the
            no-fault implementation.
        monotonic: Local elapsed-time clock for the soft cycle budget.
        limits: Per-phase scan/action budgets and cycle timeout.
        host_instance_id: Stable identity used to discover this host's Groups.
        reaper_owner: Identity for Reaper leases; defaults to the host id.
        effect_targets: Resolver for the external target an uncertain execution
            may have affected; defaults to the Run identity fallback.
        supervisor: Takes over a launched Worker and completes its startup
            handshake; inline supervision fits a backend without real processes.
        adapters: Admission policy for exact Adapter bindings; real hosts inject
            their trusted registry.
        registry_entry: Importable ``"module:factory"`` used by a started
            Worker to rebuild the trusted registry.
        application_context_json: Canonical, non-secret JSON passed to that
            factory for application-owned setup.

    Example:
        A chapter-writing host builds an Engine with the control database,
        injected clock, and ``registry_entry="novel_runtime:build_registry"``;
        one ``tick()`` returns a bounded ``CycleReport`` for the current work.
    """

    def __init__(
        self,
        database: ControlDatabase,
        *,
        clock: Clock,
        ids: IdFactory | None = None,
        backend: ContainmentBackend | None = None,
        handshake: WorkerHandshake | None = None,
        signals: LocalSignalSource | None = None,
        faults: FaultPoints | None = None,
        monotonic: MonotonicClock | None = None,
        limits: EngineLimits | None = None,
        host_instance_id: str = "host-1",
        reaper_owner: str | None = None,
        effect_targets: EffectTargets | None = None,
        supervisor: LaunchSupervisor | None = None,
        adapters: AdapterAvailability | None = None,
        registry_entry: str = "",
        application_context_json: str = "{}",
    ) -> None:
        """Build an Engine over one control database.

        Defaults provide an in-memory containment backend and inline handshake. Production hosts inject their process backend, trusted Adapter registry, clock, and supervisor. Construction does not write durable state.

        Args:
            database: Control database this Engine advances.
            clock: Clock whose reading fixes each cycle's persisted instant.
            ids: Optional source for Attempt, Group, and Worker identities.
            backend: Physical containment implementation; defaults to the test inline backend.
            handshake: Worker READY/T2 command port.
            signals: Source of local Worker facts offered to refresh.
            faults: Optional command write-fault injector.
            monotonic: Clock for measuring cycle soft deadlines.
            limits: Per-phase scan/action budgets and cycle timeout.
            host_instance_id: Host identity used to find its local Groups.
            reaper_owner: Reaper lease owner; defaults to the host identity.
            effect_targets: Resolver for uncertain outside effects.
            supervisor: Supervisor for launched Worker processes.
            adapters: Admission policy for exact Adapter bindings.
            registry_entry: Worker-importable ``module:factory`` path.
            application_context_json: Canonical non-secret JSON passed to the Worker factory.

        Returns:
            ``None``; the Engine stores these dependencies and does not open a cycle or write rows during construction.

        Example:
            A deterministic chapter extraction harness constructs ``DurableEngine(database=control_db, clock=FixedClock(now=1_000_000))`` with its test backend and then calls ``tick()`` to obtain phase reports for the persisted Run.
        """
        self._database = database
        self._clock = clock
        self._ids = ids or UuidIdFactory()
        self._backend = backend or InMemoryContainment()
        self._handshake = handshake or CommandWorkerHandshake(database)
        self._signals = signals or NoLocalSignals()
        self._faults = faults or NO_FAULTS
        self._effect_targets = effect_targets or RunIdentityEffectTargets()
        self._supervisor = supervisor or InlineReadySupervisor(self._handshake)
        self._adapters = adapters or AnyAdapterAvailable()
        self._launch_settings = LaunchSettings(
            registry_entry=registry_entry,
            database_path=str(database.path),
            application_context_json=application_context_json,
        )
        self._monotonic = monotonic or SystemMonotonicClock()
        self._limits = limits or EngineLimits()
        self._host_instance_id = host_instance_id
        self._reaper_owner = reaper_owner or host_instance_id
        self._lock = threading.Lock()
        self._state = HostState.NEW
        self._cursors = CursorStore()
        self._fruitless_now = 0

    # ------------------------------------------------------------------ #
    # Host lifecycle
    # ------------------------------------------------------------------ #

    @property
    def host_state(self) -> HostState:
        """Return the host's current lifecycle state.

        Returns:
            Host lifecycle state read under the Engine lock, so it never shows a value
            from the middle of a transition.

        Example:
            After the first ``tick()``, ``engine.host_state`` is ``RUNNING``;
            after ``stop_claiming()``, it is ``DRAINING``.
        """
        with self._lock:
            return self._state

    @property
    def cursors(self) -> CursorStore:
        """Return the scan cursors, for the restart cases to discard.

        Returns:
            In-memory cursor store. It holds no durable obligation: dropping it costs a repeated
            scan and nothing else.

        Example:
            Restarting with a fresh cursor store repeats a scan while persisted
            Run and Wait obligations remain available in SQLite.
        """
        return self._cursors

    def stop_claiming(self) -> None:
        """Stop admitting new executions while allowing cleanup and reporting phases to continue.

        The call shares the Engine lock with ``tick``. A cycle therefore runs wholly before or after the admission gate changes; later cycles still refresh, fix intents, stop and reap Workers, settle Waits, and report.

        Returns:
            ``None`` after future cycles have been prevented from claiming new Runs.

        Example:
            After ``run-chapter-12`` is admitted, calling ``stop_claiming()`` prevents the next READY Run from starting while later cycles continue stopping and reaping the current Worker.
        """
        with self._lock:
            if self._state is not HostState.CLOSED:
                self._state = HostState.DRAINING

    def close(self) -> bool:
        """Declare the host CLOSED, if it can durably prove it is finished.

            The proof is two persisted facts, not the absence of a signal: this host
            holds no unreaped Group, and this Engine holds no Reaper fence. Without
            both, the host stays DRAINING and the caller is told so, because
            "nothing arrived" is not evidence that nothing is outstanding.

        Returns:
            ``True`` when the host is now CLOSED, ``False`` when it must keep
            draining.

        Example:
            ``close()`` returns ``False`` while the chapter-12 Worker still has
            an unreaped Group; after its Group and Reaper fence are released it
            returns ``True``.
        """
        with self._lock:
            if self._state is HostState.CLOSED:
                return True
            if self.outstanding_local_work():
                self._state = HostState.DRAINING
                return False
            self._state = HostState.CLOSED
            return True

    def outstanding_local_work(self) -> tuple[str, ...]:
        """Return the durable evidence that this host is not finished.

        Returns:
            Sorted, de-duplicated Group ids this host still owns or holds a
            Reaper fence on. An empty tuple is the durable proof used by
            ``close()`` that this host has no local cleanup obligation.

        Example:
            While the chapter-12 Worker Group is unreaped, its id appears in the
            tuple; after reap and fence release the result is ``()``.
        """
        connection = self._database.connect()
        try:
            groups = lookups.reaper_fences_held_by(connection, self._reaper_owner)
            local = tuple(
                candidate.execution_group_id
                for candidate in _all_local_groups(connection, self._host_instance_id)
            )
        finally:
            connection.close()
        return tuple(sorted(set(groups) | set(local)))

    # ------------------------------------------------------------------ #
    # The cycle
    # ------------------------------------------------------------------ #

    def tick(self) -> CycleReport:
        """Run one bounded cycle.

        Returns:
            ``CycleReport`` with the fixed cycle time, phase outcomes, durable
            progress, immediate backlog and current host state.

        Raises:
            EngineClosed: If the host has already closed. A closed host has
            declared its local resources released; ticking again could only
            contradict that.

        Example:
            An idle tick returns a report with no admission progress; a tick
            that admits a READY chapter Run records the P5 action and remaining
            backlog in the report.
        """
        with self._lock:
            if self._state is HostState.CLOSED:
                raise EngineClosed("a closed host does not tick")
            if self._state is HostState.NEW:
                self._state = HostState.RUNNING
            context = self._boundary()
            if isinstance(context, str):
                report = p6_report.degraded_report(
                    reason=context,
                    cycle_now_us=self._clock.now_us(),
                    host_state=self._state,
                    limits=self._limits,
                )
            else:
                report = self._run_phases(context)
            # The counter measures one thing: consecutive cycles that had work
            # ready *now* and committed nothing. It grows only on such cycles and
            # resets on any other, so an idle stretch cannot pre-load it and make
            # the first real retry look like a busy loop. It is keyed on the raw
            # backlog, not on the chosen disposition, so a cycle it demoted still
            # counts and the demotion cannot undo itself.
            fruitless = report.immediate_backlog and not report.durable_progress
            self._fruitless_now = self._fruitless_now + 1 if fruitless else 0
            return report

    def _boundary(self) -> CycleContext | str:
        """P0: fix this cycle's instant, version, budgets, windows and gate.

        Returns:
            The immutable ``CycleContext`` every later phase reads, or a string
            explaining why P0 could not read the activity version. On that
            failure ``tick()`` skips P1-P5 and asks P6's degraded-report path
            to return an untrusted report; cleanup does not run against an
            unknown version horizon.

        Example:
            If SQLite reports activity version ``12``, P0 fixes ``12`` and the
            clock instant in the returned context for every later phase.
        """
        cycle_now_us = self._clock.now_us()
        try:
            connection = self._database.connect()
            try:
                entry_version = internals.read_activity_version(connection)
            finally:
                connection.close()
        except (sqlite3.Error, DurableControlError) as error:
            return f"P0 could not read the activity version: {error}"
        return CycleContext(
            cycle_now_us=cycle_now_us,
            host_state=self._state,
            limits=self._limits,
            host_instance_id=self._host_instance_id,
            reaper_owner=self._reaper_owner,
            entry_activity_version=entry_version,
            claim=ClaimGate(),
            cursors=self._cursors,
            deadline=CycleDeadline(
                self._monotonic, limit_us=self._limits.cycle_time_limit_us
            ),
            faults=self._faults,
            effect_targets=self._effect_targets,
            adapters=self._adapters,
        )

    def _run_phases(self, context: CycleContext) -> CycleReport:
        """Run P1 through P6 once each, in order, and report.

            A phase that fails as a whole closes the claim gate and the cycle
            continues: stopping, reaping and settling work from obligations that were
            already persisted with their preconditions, so they stay safe even when
            another phase's judgement cannot be trusted. Only admission, which needs
            that judgement, is withdrawn.

            Each phase hands the next only what it itself committed this cycle —
            P2's stop intents to P3, P3's proofs and P2's completable members to P4,
            P4's possibly-READY Runs to P5 — because those rows were restamped by
            the commits and are outside the next phase's current scan generation.

        Args:
            context: Immutable time, activity-version, limits and admission-gate
                snapshot established by P0.

        Returns:
            Report containing P1-P6 outcomes and the cycle's backlog/progress
            classification.

        Example:
            With no work in the chapter queue, each phase contributes its empty
            outcome and the final report classifies the cycle as idle.
        """
        outcomes: list[PhaseOutcome] = []
        facts = self._phase(
            context,
            outcomes,
            Phase.P1_REFRESH,
            lambda recorder: self._refresh(context, recorder),
            default=VerifiedLocalFacts(),
        )
        intents = self._phase(
            context,
            outcomes,
            Phase.P2_INTENT,
            lambda recorder: p2_intent.fix_intents(self._database, context, recorder),
            default=p2_intent.IntentOutcome(),
        )
        proofs = self._phase(
            context,
            outcomes,
            Phase.P3_PHYSICAL,
            lambda recorder: p3_physical.act_physically(
                self._database,
                context,
                recorder,
                self._backend,
                facts,
                tuple(intents.stopped_groups),
            ),
            default=(),
        )
        settled = self._phase(
            context,
            outcomes,
            Phase.P4_SETTLE,
            lambda recorder: p4_settle.settle(
                self._database,
                context,
                recorder,
                proofs=proofs,
                completable_members=tuple(intents.completable_members),
            ),
            default=p4_settle.SettleOutcome(),
        )
        self._phase(
            context,
            outcomes,
            Phase.P5_ADMIT,
            lambda recorder: p5_admit.admit(
                self._database,
                context,
                recorder,
                backend=self._backend,
                supervisor=self._supervisor,
                adapters=self._adapters,
                launch_settings=self._launch_settings,
                ids=self._ids,
                handoff=tuple(settled.ready_candidates),
            ),
            default=None,
        )
        return self._report(context, tuple(outcomes))

    def _phase(
        self,
        context: CycleContext,
        outcomes: list[PhaseOutcome],
        phase: Phase,
        body: Callable[[PhaseRecorder], T],
        *,
        default: T,
    ) -> T:
        """Run one phase, isolating a failure of the phase itself.

        Args:
            context: Fixed time/version/limit snapshot shared by the cycle.
            outcomes: Cycle-local list receiving this phase's outcome record.
            phase: Phase identifier used to select budgets and label the result.
            body: Phase implementation receiving its action recorder.
            default: Safe empty result returned if the deadline expired before
                the phase started or the phase raised.

        Returns:
            Phase value of type ``T``, or the supplied ``default`` after an
            expired deadline or phase failure.

        Example:
            If the deadline expires before P3 starts, the helper records P3's
            backlog and returns its supplied empty proof tuple.
        """
        recorder = PhaseRecorder(phase, context.budget(phase), context.deadline)
        if context.deadline.expired():
            # The soft time budget is checked at every phase boundary as well as
            # between candidates. A phase that does not start still owes whatever
            # it would have done, which is immediate backlog, not completion.
            recorder.note_backlog()
            outcomes.append(recorder.outcome())
            return default
        try:
            produced = body(recorder)
        except Exception as error:  # noqa: BLE001 - a phase failure is reportable
            recorder.fail_phase(error)
            context.claim.close(f"{phase} failed: {error}")
            produced = default
        outcomes.append(recorder.outcome())
        return produced

    def _refresh(self, context: CycleContext, recorder: PhaseRecorder):
        """Run P1 against its own read-only connection.

        Args:
            context: Fixed cycle boundary P1 must read.
            recorder: P1 accounting for scans, actions and remaining backlog.

        Returns:
            Verified local Worker facts available to later physical phases.

        Example:
            P1 returns only local Worker observations that still match their
            persisted fences and execution identities.
        """
        connection = self._database.connect()
        try:
            return p1_refresh.refresh_facts(connection, context, recorder, self._signals)
        finally:
            connection.close()

    def _report(
        self, context: CycleContext, outcomes: tuple[PhaseOutcome, ...]
    ) -> CycleReport:
        """Run P6 and render the cycle's report.

            A projection that cannot be taken at all is still a report: it comes back
            untrusted and DEGRADED rather than as an exception, because the Driver
            has to be told to back off rather than left to guess.

        Args:
            context: Fixed boundary shared by every phase this cycle.
            outcomes: Ordered records from the phases already completed.

        Returns:
            Trusted classified report, or an untrusted DEGRADED report when
            P6 cannot read the required projection.

        Example:
            If SQLite fails while P6 opens its projection connection, the result
            is an untrusted DEGRADED report that records the failed read.
        """
        try:
            connection = self._database.connect()
        except (sqlite3.Error, DurableControlError) as error:
            return p6_report.untrusted_projection_report(
                context, outcomes, reason=f"P6 could not connect: {error}"
            )
        try:
            return p6_report.classify(
                connection,
                context,
                outcomes,
                consecutive_idle_now=self._fruitless_now,
            )
        except (sqlite3.Error, DurableControlError) as error:
            return p6_report.untrusted_projection_report(
                context, outcomes, reason=f"P6 projection failed: {error}"
            )
        finally:
            connection.close()


def _all_local_groups(
    connection: sqlite3.Connection, host_instance_id: str
) -> tuple[engine_phases.GroupCandidate, ...]:
    """Return every unreaped Group of one host, without a scan limit.

        The CLOSED proof must cover *all* of them, so this deliberately does not use
        the paged phase query: a budgeted page that happened to come back empty would
        look like a completed handoff.

    Args:
        connection: Open connection used to page every local Group without a
            phase scan limit.
        host_instance_id: Host identity whose unreaped Groups must be counted.

    Returns:
        Tuple of every unreaped Group candidate for this host; empty only after
        all pages are exhausted and no unreaped Group remains.

    Example:
        If ``writer-host-a`` has two unreaped chapter-worker Groups, both
        candidate rows are returned even when the Groups span multiple query
        pages.
    """
    collected: list[engine_phases.GroupCandidate] = []
    cursor = None
    while True:
        page = engine_phases.local_host_groups(
            connection,
            host_instance_id=host_instance_id,
            window=ScanWindow(scan_limit=256, cursor=cursor),
        )
        collected.extend(page.candidates)
        if page.exhausted:
            return tuple(collected)
        cursor = page.next_cursor
