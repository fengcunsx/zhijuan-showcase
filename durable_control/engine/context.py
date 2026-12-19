"""The immutable boundary P0 fixes for one cycle.

Three things live here and nowhere else:

* **One instant.** ``cycle_now_us`` is read once per cycle and every persisted
  deadline comparison in that cycle uses it, so a tick that happens to straddle
  several real deadlines still judges them all consistently.
* **Per-stream scan windows.** Each candidate query has its own limit and its own
  resumable cursor, so a long Reaper backlog cannot eat the Cancellation, Wait or
  claim scan window.
* **A one-way claim gate.** A phase-level untrusted failure closes it for the
  rest of the cycle and nothing reopens it.

Cursors are a process-local fairness aid, never recovery truth. Losing them at a
restart may repeat a scan; it can never lose an obligation or repeat a side
effect, because every effect is gated by a persisted precondition re-checked
inside its command's transaction.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from durable_control.engine.report import HostState, Phase
from durable_control.persistence.queries.paging import Page, ScanWindow
from durable_control.ports import (
    EffectTargets,
    FaultPoints,
    MonotonicClock,
    NullFaultPoints,
    RunIdentityEffectTargets,
)
from durable_control.engine.admission import AdapterAvailability, AnyAdapterAvailable

#: Production's injection surface: every write point passes through untouched.
NO_FAULTS: FaultPoints = NullFaultPoints()


class ScanStream(str):
    """Name one independently resumable candidate scan.

    A stream gets its own cursor, so a large P4 Reaper-residue scan cannot move
    the cursor used by P5's claimable-Run scan. Callers normally use the named
    constants in this module rather than creating ad hoc names.

    Example:
        P5 asks for the stream dedicated to claimable Runs::

            stream = P5_CLAIMS
            assert str(stream) == "p5.claimable_runs"
    """

    __slots__ = ()


#: Every scan stream, named ``"<phase>.<query>"``. A stream owns one cursor.
P1_LOCAL_GROUPS = ScanStream("p1.local_host_groups")
P2_STARTUPS = ScanStream("p2.expiring_startups")
P2_LEASES = ScanStream("p2.expiring_leases")
P2_OWNERS = ScanStream("p2.failed_owners")
P2_MEMBERS = ScanStream("p2.cancellation_members_to_progress")
P2_SEALED = ScanStream("p2.sealed_awaiting_stop")
P3_GROUPS = ScanStream("p3.groups_to_stop_or_observe")
P4_RESIDUE = ScanStream("p4.finalize_residue")
P4_WAITS = ScanStream("p4.waits_past_deadline")
P4_RETRIES = ScanStream("p4.expiring_retry_arrangements")
P4_TERMINAL = ScanStream("p4.runs_with_terminal_obligations")
P5_CLAIMS = ScanStream("p5.claimable_runs")

ALL_STREAMS: tuple[ScanStream, ...] = (
    P1_LOCAL_GROUPS,
    P2_STARTUPS,
    P2_LEASES,
    P2_OWNERS,
    P2_MEMBERS,
    P2_SEALED,
    P3_GROUPS,
    P4_RESIDUE,
    P4_WAITS,
    P4_RETRIES,
    P4_TERMINAL,
    P5_CLAIMS,
)

#: Which phase owns which streams, for budget accounting.
STREAMS_OF_PHASE: dict[Phase, tuple[ScanStream, ...]] = {
    Phase.P1_REFRESH: (P1_LOCAL_GROUPS,),
    Phase.P2_INTENT: (P2_STARTUPS, P2_LEASES, P2_OWNERS, P2_MEMBERS, P2_SEALED),
    Phase.P3_PHYSICAL: (P3_GROUPS,),
    Phase.P4_SETTLE: (P4_RESIDUE, P4_WAITS, P4_RETRIES, P4_TERMINAL),
    Phase.P5_ADMIT: (P5_CLAIMS,),
}


@dataclass(frozen=True, slots=True)
class PhaseBudget:
    """Bound one phase's candidate inspection and issued actions per cycle.

    Attributes:
        scan_limit: ``int`` maximum candidates one stream can examine. Rejected
            candidates count as examined and advance the cursor, so one
            permanently ineligible Run cannot starve later candidates.
        action_limit: ``int`` maximum commands or physical calls the phase can issue.
            Reaching this limit leaves remaining work for a later cycle and
            reports immediate backlog; the phase does not drain an unbounded
            queue in one tick.

    Example:
        A small P5 budget lets an acceptance scenario prove that the first
        claimable Run uses one slot while a second remains for the next tick::

            p5_budget = PhaseBudget(scan_limit=2, action_limit=1)
            assert p5_budget.scan_limit == 2
            assert p5_budget.action_limit == 1

    Args:
        scan_limit: Candidate count per stream, for example ``2`` claimable
            Runs inspected in this P5 pass.
        action_limit: Commands or physical calls issued by the phase, for
            example ``1`` Run claim command before yielding to the next tick.
    """

    scan_limit: int = 64
    action_limit: int = 32


@dataclass(frozen=True, slots=True)
class EngineLimits:
    """Every bound one cycle operates under.

    Attributes:
        budgets: ``dict[Phase, PhaseBudget]`` overrides keyed by phase. For example, the P5 entry can
            inspect two claimable Runs but issue only one claim command.
        action_timeout_us: ``int`` microseconds, maximum time one physical backend call may run
            before the adapter's timeout is applied.
        lease_us: ``int`` microseconds assigned when a Run is claimed into a new Attempt.
        startup_us: ``int`` microseconds allowed for that Attempt's Worker to confirm READY.
        reaper_lease_us: ``int`` microseconds for which this Engine owns a Reaper fence.
        sealed_grace_us: ``int`` microseconds for a sealed containment to exit before
            P3 escalates the stop to force.
        retry_backoff_us: ``int`` microseconds before retrying a failed physical action.
        degraded_backoff_us: ``int`` microseconds before retrying after the cycle could not
            establish trustworthy phase state.
        no_progress_ticks: ``int`` count of immediate-backlog cycles without durable progress
            tolerated before the disposition is demoted.
        cycle_time_limit_us: ``int`` microseconds for the soft local deadline for starting more work. It is
            checked between candidates and phases and does not interrupt a
            transaction or an already-started backend call.
        cancellation_recheck_us: ``int`` microseconds before reconsidering a cancellation
            member that is still blocked by another member.
        max_idle_recheck_us: ``int`` microseconds, upper bound on a Driver wait, ensuring an
            external-process commit is eventually observed even if it cannot
            signal this Driver.

    Example:
        Keep P5 fair while testing a chapter export Run competing with another
        claimable Run; the scan sees both, but the phase issues one claim::

            limits = EngineLimits(
                budgets={Phase.P5_ADMIT: PhaseBudget(scan_limit=2, action_limit=1)},
                lease_us=30_000_000,
            )
            p5 = limits.budget(Phase.P5_ADMIT)
            assert (p5.scan_limit, p5.action_limit) == (2, 1)
    """

    budgets: dict[Phase, PhaseBudget] = field(default_factory=dict)
    action_timeout_us: int = 5_000_000
    lease_us: int = 30_000_000
    startup_us: int = 10_000_000
    reaper_lease_us: int = 30_000_000
    sealed_grace_us: int = 5_000_000
    retry_backoff_us: int = 1_000_000
    degraded_backoff_us: int = 5_000_000
    no_progress_ticks: int = 3
    cycle_time_limit_us: int = 2_000_000
    cancellation_recheck_us: int = 1_000_000
    max_idle_recheck_us: int = 30_000_000

    def budget(self, phase: Phase) -> PhaseBudget:
        """Return the configured budget for a phase, or its default.

        Args:
            phase (``Phase``): Phase whose work is being bounded, such as
                ``Phase.P5_ADMIT`` for claimable Run admission.

        Returns:
            The configured ``PhaseBudget``, or ``PhaseBudget()`` when the
            limits do not override this phase.

        Example:
            limits = EngineLimits(
                budgets={Phase.P5_ADMIT: PhaseBudget(scan_limit=2, action_limit=1)}
            )
            budget = limits.budget(Phase.P5_ADMIT)
            assert budget.action_limit == 1
        """
        return self.budgets.get(phase, PhaseBudget())


class CycleDeadline:
    """The soft local time budget of one cycle.

        Only :meth:`expired` is ever asked, and only between candidates or between
        phases. Nothing is interrupted: a short transaction or a physical call that
        has started runs to completion, which is why the limit is soft.

    Args:
        clock (``MonotonicClock``): Injected monotonic clock used by the Engine for local elapsed
            time; it is independent of persisted wall-clock deadlines.
        limit_us (``int``): Microseconds after cycle entry when new work should stop
            starting, e.g. ``2_000_000`` for a two-second soft limit.

    Example:
        The P5 loop checks this between candidates; a call already issued is
        allowed to finish::

            expired = deadline.expired()  # P5 checks before issuing its next claim
    """

    __slots__ = ("_clock", "_deadline_ns")

    def __init__(self, clock: MonotonicClock, *, limit_us: int) -> None:
        """Start the budget now.

        Args:
            clock (``MonotonicClock``): The injected monotonic time source for this Engine cycle.
            limit_us (``int``): Soft duration, in microseconds, during which phases may
                start additional actions.

        Returns:
            None. The clock and computed monotonic deadline are stored on the instance.

        Example:
            ``deadline = CycleDeadline(clock=engine_clock, limit_us=2_000_000)``
        """
        self._clock = clock
        self._deadline_ns = clock.monotonic_ns() + limit_us * 1_000

    def expired(self) -> bool:
        """Report whether the cycle should stop starting new actions.

        Returns:
            ``True`` when the injected monotonic clock has reached the local
            deadline; otherwise ``False``. This says not to start more work,
            not that an in-flight operation was interrupted.

        Example:
            ``expired = deadline.expired()``  # P5 uses this before its next claim
        """
        return self._clock.monotonic_ns() >= self._deadline_ns


class ClaimGate:
    """A latch that only ever closes.

        A phase-level untrusted failure withdraws this cycle's permission to start
        new executions. Safe cleanup of already-persisted obligations continues —
        stopping and reaping do not depend on the failed phase — but anything that
        would need that phase's admission evidence is refused for the rest of the
        cycle. Nothing reopens the gate; the next cycle starts a new one.

    Example:
        If a P2 intent command fails with untrusted state, P5 must not claim
        a new Run later in the same cycle, while P3/P4 cleanup can proceed::

            claim = ClaimGate()
            claim.close("P2 could not verify the cancellation intent")
            assert not claim.allowed
            assert claim.reasons == ("P2 could not verify the cancellation intent",)
    """

    __slots__ = ("_allowed", "_reasons")

    def __init__(self) -> None:
        """Open a fresh gate for one cycle.

        Returns:
            None. Admission starts open and the reason list starts empty.

        Example:
            The new cycle starts with admission open::

                claim = ClaimGate()
                assert claim.allowed
        """
        self._allowed = True
        self._reasons: list[str] = []

    @property
    def allowed(self) -> bool:
        """Report whether new executions may still be claimed this cycle.

        Returns:
            ``True`` until a phase reports an untrusted failure for this cycle;
            afterward it is ``False`` for the rest of the tick.

        Example:
            ``can_claim = claim.allowed``  # consumed by CycleContext.admits_new_work
        """
        return self._allowed

    @property
    def reasons(self) -> tuple[str, ...]:
        """Return why the gate was closed.

        Returns:
            Reasons in the order the failed phases closed the gate; empty when
            it remains open. A reason identifies the failed evidence check.

        Example:
            ``reasons = claim.reasons``
        """
        return tuple(self._reasons)

    def close(self, reason: str) -> None:
        """Close the gate for the rest of this cycle.

        Args:
            reason (``str``): Diagnostic for the failed phase evidence, such as
                ``"P2 could not verify the cancellation intent"``. Every
                reason is retained, including ones recorded after closure.

        Returns:
            None. The gate is closed and the reason is appended to its diagnostics.

        Example:
            ``claim.close("P2 could not verify the cancellation intent")``
        """
        self._allowed = False
        self._reasons.append(reason)


@dataclass(slots=True)
class _Generation:
    """One stream's open scan generation.

    Attributes:
        cursor: ``tuple[object, ...] | None``. Last candidate key actually examined, or ``None`` before the
            first candidate in the generation.
        version_horizon: ``int``. Entry activity version captured when the generation
            opened; later-created or reactivated rows wait for the next one.
        due_horizon_us: ``int``. Cycle instant captured for time-driven scans; rows
            becoming due later belong to a later generation.

    Example:
        A claim scan opened at activity version 41 keeps newly committed Runs
        for the next generation, even if the current page is not finished::

            generation = _Generation(
                cursor=(10, 1_800_000_000_000_000, "run-novel7-ch12-export"),
                version_horizon=41,
                due_horizon_us=1_800_000_000_000_000,
            )
            assert generation.version_horizon == 41
    """

    cursor: tuple[object, ...] | None
    version_horizon: int
    due_horizon_us: int


class CursorStore:
    """The Engine's per-stream scan generations, carried across ticks.

        This is the only mutable state that outlives a cycle, and it holds no
        obligation of its own. Every generation here can be dropped at any moment —
        a restart does exactly that — and the only consequence is that the next
        cycle opens a fresh generation and repeats part of a scan. Nothing here is
        ever consulted to decide whether something is owed.

        Besides the generations it keeps two small per-lane fairness aids
        (:meth:`direct_goes_first` and :meth:`carry_over`) with the same status:
        lost at a restart, recovered by scanning.

    Example:
        The Engine reuses one store between ticks so a bounded P5 scan resumes
        after its last examined Run; a process restart may replace the store::

            cursors = CursorStore()
            first_window = cursors.window(
                P5_CLAIMS, scan_limit=2, entry_version=41, cycle_now_us=1_800_000_000
            )
            assert first_window.cursor is None
    """

    __slots__ = ("_generations", "_direct_first", "_carry")

    def __init__(self) -> None:
        """Start with no open generation on any stream.

        Returns:
            None. Cursor generations, lane preferences, and deferred IDs start empty.

        Example:
            A new Engine process begins without scan fairness state::

                cursors = CursorStore()
                assert cursors.position(P5_CLAIMS) is None
        """
        self._generations: dict[str, _Generation] = {}
        self._direct_first: dict[str, bool] = {}
        self._carry: dict[str, tuple[str, ...]] = {}

    def window(
        self,
        stream: ScanStream,
        *,
        scan_limit: int,
        entry_version: int,
        cycle_now_us: int,
    ) -> ScanWindow:
        """Return the window to resume one stream with, opening a generation if needed.

        Args:
            stream (``ScanStream``): Candidate query whose cursor should resume, such as
                ``P5_CLAIMS`` for claimable Runs.
            scan_limit (``int``): Maximum candidates this query may return this cycle.
            entry_version (``int``): Activity version captured by P0; it freezes which
                newly active Runs belong to this generation.
            cycle_now_us (``int``): The cycle's single timestamp; it freezes due-time
                eligibility for time-driven streams.

        Returns:
            A ``ScanWindow`` after the last examined candidate and bounded by
            the generation's captured activity and due-time horizons.

        Example:
            window = cursors.window(
                P5_CLAIMS, scan_limit=2, entry_version=41, cycle_now_us=1_800_000_000
            )
            assert window.version_horizon == 41
            assert window.scan_limit == 2
        """
        generation = self._generations.get(str(stream))
        if generation is None:
            generation = _Generation(
                cursor=None,
                version_horizon=entry_version,
                due_horizon_us=cycle_now_us,
            )
            self._generations[str(stream)] = generation
        return ScanWindow(
            scan_limit=scan_limit,
            cursor=generation.cursor,
            version_horizon=generation.version_horizon,
            due_horizon_us=generation.due_horizon_us,
        )

    def advance(
        self, stream: ScanStream, page: Page[Any], *, examined: int, scan_limit: int
    ) -> ScanWindow | None:
        """Record how far a stream got, never past what was examined.

            ``examined`` counts candidates a command was issued for plus candidates a
            gate judged ineligible this cycle. A candidate that was eligible but left
            because a budget ran out is *not* examined, and the cursor stops before
            it so the next cycle starts there.

        Args:
            stream (``ScanStream``): The stream that read the page, such as ``P5_CLAIMS``.
            page (``Page[Any]``): The actual page returned by the claimable-Run query.
            examined (``int``): Number of leading candidates the phase inspected or
                issued a command for; candidates skipped only because the
                action budget ran out are excluded.
            scan_limit (``int``): Candidate limit to use if closing this generation
                produces a probe window.

        Returns:
            A complement ``ScanWindow`` when the page exhausts the generation,
            allowing the phase to check whether newly active Runs already
            make the next generation immediate; otherwise ``None``.

        Example:
            probe = cursors.advance(
                P5_CLAIMS,
                claim_page,
                examined=2,
                scan_limit=2,
            )  # for an exhausted two-row page, probe.beyond_horizon is True
        """
        generation = self._generations.get(str(stream))
        if generation is None:
            return None
        if examined >= len(page.candidates) and page.exhausted:
            del self._generations[str(stream)]
            return ScanWindow(
                scan_limit=scan_limit,
                version_horizon=generation.version_horizon,
                due_horizon_us=generation.due_horizon_us,
                beyond_horizon=True,
            )
        if examined > 0:
            generation.cursor = page.cursors[examined - 1]
        return None

    def position(self, stream: ScanStream) -> tuple[object, ...] | None:
        """Return one stream's current cursor.

        Args:
            stream (``ScanStream``): Stream whose last examined key is being inspected, for
                example ``P5_CLAIMS`` after the claimable-Run page is processed.

        Returns:
            The last examined key, or ``None`` when no generation is open or
            its first candidate has not yet been examined.

        Example:
            After P5 examines ``run-novel7-ch12-export``, the cursor reports that
            Run key; before the first candidate it is ``None``::

                last_run_key = cursors.position(P5_CLAIMS)
                assert last_run_key == (10, 1_800_000_000_000_000, "run-novel7-ch12-export")
        """
        generation = self._generations.get(str(stream))
        return None if generation is None else generation.cursor

    def direct_goes_first(self, lane_key: str) -> bool:
        """Report which lane takes the first slot the next time both compete.

        Args:
            lane_key (``str``): Scheduler key for the phase's direct-handoff and scan
                lanes, such as ``"p5_admit"``.

        Returns:
            ``True`` when direct-handoff candidates get the first contested
            action slot; otherwise the scan lane gets it.

        Example:
            direct_first = cursors.direct_goes_first("p5_admit")
        """
        return self._direct_first.get(lane_key, True)

    def flip(self, lane_key: str) -> None:
        """Hand the first contested slot to the other lane next time.

        Args:
            lane_key (``str``): Scheduler key for the phase whose lanes just competed,
                such as ``"p5_admit"``.

        Returns:
            ``None``; the next contested P5 slot is assigned to the other lane.

        Example:
            If direct handoffs just got the first contested slot,
            ``cursors.flip("p5_admit")`` makes the next ``direct_goes_first`` return
            ``False``.
        """
        self._direct_first[lane_key] = not self.direct_goes_first(lane_key)

    def carry_over(self, lane_key: str) -> tuple[str, ...]:
        """Return and clear the direct-handoff identifiers deferred last cycle.

        Args:
            lane_key (``str``): Scheduler key of the phase currently consuming saved
                direct-handoff Run IDs, such as ``"p5_admit"``.

        Returns:
            Saved identifiers in FIFO order. Reading clears the saved batch so
            it cannot be replayed as a fairness hint on another tick.

        Example:
            carried_run_ids = cursors.carry_over("p5_admit")
        """
        return self._carry.pop(lane_key, ())

    def defer(self, lane_key: str, identifiers: tuple[str, ...], *, limit: int) -> None:
        """Keep up to ``limit`` unprocessed handoff identifiers for next cycle.

            Anything beyond the limit is simply not remembered. It is not lost: each
            identifier names a persisted row whose candidacy version is above the
            generation that could not take it, so the next generation's scan finds
            it, and the end-of-generation probe reports it as immediate meanwhile.

        Args:
            lane_key (``str``): Scheduler key for the phase that ran out of direct
                handoff slots, such as ``"p5_admit"``.
            identifiers (``tuple[str, ...]``): Unprocessed persisted Run IDs, oldest first, e.g.
                ``("run-novel7-ch12-export", "run-novel7-ch13-export")``.
            limit (``int``): Maximum number of IDs to retain as a fairness hint. Omitted
                IDs remain discoverable through the durable next-generation scan.

        Returns:
            ``None``; stores at most the oldest ``limit`` IDs as next-cycle fairness
            hints. Omitted IDs remain discoverable from persisted rows.

        Example:
            Deferring ``run-novel7-ch12-export`` and ``run-novel7-ch13-export`` with
            ``limit=1`` makes the next ``carry_over("p5_admit")`` return only the
            chapter-12 Run ID.
        """
        if identifiers:
            self._carry[lane_key] = identifiers[: max(limit, 0)]

    def forget_all(self) -> None:
        """Drop every generation and lane aid, as a restart would.

            Used by the restart acceptance cases to prove that losing fairness state
            costs at most a repeated scan.

        Returns:
            ``None``; generation and lane hints are cleared, while persisted Run,
            Attempt and Group obligations remain untouched.

        Example:
            Simulate an Engine restart: the next tick will repeat scans from
            their heads, while durable obligations remain in storage::

                cursors.forget_all()
                assert cursors.position(P5_CLAIMS) is None
        """
        self._generations.clear()
        self._direct_first.clear()
        self._carry.clear()


class StreamScan:
    """One cycle's pass over one stream: its window, and how far it got.

        A phase reads its page with :attr:`window`, calls :meth:`examined_one` for
        each candidate it acts on or rejects — in page order — and calls
        :meth:`finish` exactly once. That is the whole cursor protocol, kept in one
        place so that no phase can advance a cursor past a candidate it never looked
        at.

    Example:
        A P5 phase binds the page window to the cursor store, marks each
        inspected Run, then advances only through the inspected prefix::

            scan = context.scan(P5_CLAIMS, Phase.P5_ADMIT)
            claim_page = queries.claimable_runs(scan.window)
            scan.examined_one()  # P5 evaluated the first returned Run
            probe = scan.finish(claim_page)

    Args:
        store: ``CursorStore`` shared by the Engine's phases across ticks.
        stream: ``ScanStream`` query this object tracks, such as ``P5_CLAIMS``.
        scan_limit: ``int`` P5 per-stream limit, reused for the next-generation probe.
        window: ``ScanWindow`` selected for this cycle and generation.
    """

    __slots__ = ("_store", "_stream", "_scan_limit", "window", "_examined")

    def __init__(
        self,
        *,
        store: CursorStore,
        stream: ScanStream,
        scan_limit: int,
        window: ScanWindow,
    ) -> None:
        """Bind a scan to its stream and generation window.

        Args:
            store (``CursorStore``): Store that owns the scan generation across Engine ticks.
            stream (``ScanStream``): Named query being scanned, for example ``P5_CLAIMS``.
            scan_limit (``int``): Limit used for this page and any generation probe.
            window (``ScanWindow``): Cursor and activity/time horizons for this cycle's query.

        Returns:
            None. The store, stream, scan limit, and current scan window are retained.

        Example:
            ``scan = StreamScan(store=cursors, stream=P5_CLAIMS, scan_limit=2, window=window)``
        """
        self._store = store
        self._stream = stream
        self._scan_limit = scan_limit
        self.window = window
        self._examined = 0

    @property
    def examined(self) -> int:
        """Return how many leading candidates of the page were examined.

        Returns:
            Number of leading candidates this stream marked examined. A command-issued
            candidate and an ineligible candidate count; a budget-deferred one
            does not.

        Example:
            ``examined_count = scan.examined``
        """
        return self._examined

    def examined_one(self) -> None:
        """Record that the next candidate in page order was examined.

        Returns:
            ``None``; increments the examined prefix by one.

        Example:
            P5 checked ``run-novel7-ch12-export`` but found its requested adapter
            unavailable; it still counts as examined so the cursor can move::

                scan.examined_one()
        """
        self._examined += 1

    def finish(self, page: Page[Any]) -> ScanWindow | None:
        """Advance the stream's cursor to the last examined candidate.

        Args:
            page (``Page[Any]``): Exact page returned by the query using ``self.window``; for
                P5, this is the claimable-Run page just evaluated by the phase.

        Returns:
            Complement probe window if the page exhausted this generation;
            otherwise ``None``. The probe lets P5 detect already-pending work
            in the next generation without advancing past unseen candidates.

        Example:
            ``next_generation = scan.finish(claim_page)`` returns a probe window
            when the page closes this generation, and ``None`` while candidates
            remain in the current generation.
        """
        return self._store.advance(
            self._stream, page, examined=self._examined, scan_limit=self._scan_limit
        )


@dataclass(frozen=True, slots=True)
class CycleContext:
    """The immutable boundary of one cycle.

    Attributes:
        cycle_now_us: ``int``. One instant captured at P0 and reused for all due-time
            comparisons during this tick.
        host_state: ``HostState``. Host lifecycle state linearized at P0.
        limits: ``EngineLimits``. Phase budgets and operation timeouts for this Engine.
        host_instance_id: ``str``. Host identity used to reconcile this process's Groups.
        reaper_owner: ``str``. Identity used when acquiring persisted Reaper fences.
        entry_activity_version: ``int``. Activity version captured before any phase ran;
            it bounds scan generations opened in this cycle.
        claim: ``ClaimGate``. One-way gate that can revoke P5 admission for this tick.
        cursors: ``CursorStore``. Process-local scan generations and lane fairness aids.
        deadline: ``CycleDeadline``. Soft local deadline for starting more work.
        faults: ``FaultPoints``. Fault-injection port passed to commands; production uses a
            no-fault implementation and acceptance cases arm named write points.
        effect_targets: ``EffectTargets``. Port resolving which external target a system seal must
            reconcile after a possibly effective lost execution.
        adapters: ``AdapterAvailability``. Port deciding whether the Run's requested adapter is available.

    Example:
        P0 captured version 41; the context then opens the P5 claim scan at that
        same horizon so a Run committed later cannot jump into this generation::

            context = CycleContext(
                cycle_now_us=1_800_000_000,
                host_state=HostState.RUNNING,
                limits=EngineLimits(),
                host_instance_id="host-novel7-a",
                reaper_owner="reaper-novel7-a",
                entry_activity_version=41,
                claim=ClaimGate(),
                cursors=CursorStore(),
                deadline=CycleDeadline(clock=engine_clock, limit_us=2_000_000),
            )
            p5_scan = context.scan(P5_CLAIMS, Phase.P5_ADMIT)
            assert p5_scan.window.version_horizon == 41
    """

    cycle_now_us: int
    host_state: HostState
    limits: EngineLimits
    host_instance_id: str
    reaper_owner: str
    entry_activity_version: int
    claim: ClaimGate
    cursors: CursorStore
    deadline: CycleDeadline
    faults: FaultPoints = NO_FAULTS
    effect_targets: EffectTargets = RunIdentityEffectTargets()
    adapters: AdapterAvailability = AnyAdapterAvailable()

    def scan(self, stream: ScanStream, phase: Phase) -> StreamScan:
        """Begin this cycle's pass over one stream of one phase.

        Args:
            stream (``ScanStream``): Candidate query to scan, such as ``P5_CLAIMS`` for Runs
                eligible to become Attempts.
            phase (``Phase``): Phase owning that stream, such as ``Phase.P5_ADMIT``.

        Returns:
            A ``StreamScan`` positioned at the open generation, or one opened
            using this cycle's entry activity version and instant.

        Example:
            The phase asks for claimable Runs after P0 captured this cycle's
            version and instant::

                scan = context.scan(P5_CLAIMS, Phase.P5_ADMIT)
                assert scan.window.version_horizon == context.entry_activity_version
        """
        scan_limit = self.limits.budget(phase).scan_limit
        return StreamScan(
            store=self.cursors,
            stream=stream,
            scan_limit=scan_limit,
            window=self.cursors.window(
                stream,
                scan_limit=scan_limit,
                entry_version=self.entry_activity_version,
                cycle_now_us=self.cycle_now_us,
            ),
        )

    def budget(self, phase: Phase) -> PhaseBudget:
        """Return one phase's budget.

        Args:
            phase (``Phase``): Phase whose configured work bounds are needed, such as
                ``Phase.P5_ADMIT`` before scanning Runs for admission.

        Returns:
            The configured phase budget, or the default ``PhaseBudget()``.

        Example:
            The P5 phase uses the same configured limit as the scan it opens::

                budget = context.budget(Phase.P5_ADMIT)
                scan = context.scan(P5_CLAIMS, Phase.P5_ADMIT)
                assert scan.window.scan_limit == budget.scan_limit
        """
        return self.limits.budget(phase)

    def admits_new_work(self) -> bool:
        """Report whether P5 may run at all this cycle.

        Returns:
            ``True`` only when the host is RUNNING and the claim gate is open;
            otherwise P5 must skip new admissions for this cycle.
            DRAINING deliberately keeps P1-P4 and P6 running: a draining host
            still has to stop, reap, settle and deliver.

        Example:
            After P2 closes the gate on uncertain intent state, the P5
            admission phase skips claiming while cleanup phases still run::

                context.claim.close("P2 could not verify the cancellation intent")
                assert context.admits_new_work() is False
        """
        return self.host_state is HostState.RUNNING and self.claim.allowed

    def with_state(self, host_state: HostState) -> CycleContext:
        """Return this context with a different host state.

        Args:
            host_state (``HostState``): Snapshot to expose to later phases, such as
                ``HostState.DRAINING`` after P0 observes a shutdown request.

        Returns:
            A new context with the requested host state. The mutable claim gate
            and cursor store remain shared, so earlier phase decisions and scan
            progress are preserved.

        Example:
            P0 observes shutdown between cycles and passes a draining snapshot
            to later phases without discarding shared scan progress::

                draining_context = context.with_state(HostState.DRAINING)
                assert not draining_context.admits_new_work()
                assert draining_context.cursors is context.cursors
        """
        return replace(self, host_state=host_state)
