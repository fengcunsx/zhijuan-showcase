"""The Driver: call ``tick``, then wait for exactly as long as the report says.

The Driver holds no policy. It does not decide what is due, does not read a
clock, does not generate an identifier and never polls. Its whole behaviour is a
translation of one disposition into one way of waiting, and the only thing it
carries between cycles is the activity version its last report was taken at —
which it hands straight back, because that is the double check that makes a lost
wakeup impossible.

``NOW`` yields once rather than sleeping: the next cycle is independent work that
is ready now, and delaying it would be inventing a latency the design did not
ask for. Every other disposition waits, and each waits on something concrete: a
persisted instant, a version change, or a bounded backoff. None of them spins.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from control_plane.database import ControlDatabase
from durable_control.engine.context import EngineLimits
from durable_control.engine.engine import DurableEngine
from durable_control.engine.report import CycleReport, Disposition
from durable_control.engine.wake import (
    ActivityWakeSource,
    ConditionTimer,
    StopSignal,
    WakeReason,
    WakeSource,
)
from durable_control.persistence.notifying import NotifyingDatabase
from durable_control.persistence.queries import lookups
from durable_control.ports import Clock


@dataclass(frozen=True, slots=True)
class ServeSummary:
    """Summary value returned when a Driver serving loop observes its stop signal.

    Attributes:
        cycles: Number of Engine ticks completed during this ``serve`` call.
        dispositions: Tick dispositions in order, including NOW cycles that only yielded.
        wake_reasons: Results of waits that actually ran; NOW yields are not included.
        last_report: Final CycleReport, or ``None`` when stop was already set before serving began.

    Example:
        The production-wake stop test starts an idle Driver, waits for its condition registration, then stops it; its summary has at least one cycle and the last recorded wake reason is ``WakeReason.STOPPED``.
    """

    cycles: int
    dispositions: tuple[Disposition, ...]
    wake_reasons: tuple[WakeReason, ...]
    last_report: CycleReport | None


@dataclass
class Driver:
    """Translate each completed DurableEngine report into one host yield, bounded backoff or lost-wakeup-safe activity wait.

    Attributes:
        engine: DurableEngine whose ``tick`` produces each CycleReport.
        wake: Host wait port used according to each report disposition.
        after_cycle: Optional callback invoked after the tick and before selecting the wait action.
        _dispositions: Per-instance record of reports seen by serve.
        _wake_reasons: Per-instance record of waits that returned; NOW yields add no entry.

    Example:
        ``Driver(harness.engine, activity_wake_source(harness.database, clock=harness.clock, limits=limits))`` runs a real cycle; when a chapter Run commit advances activity, the next registered wait returns ACTIVITY.
    """

    engine: DurableEngine
    wake: WakeSource
    after_cycle: Callable[[CycleReport], None] | None = None
    _dispositions: list[Disposition] = field(default_factory=list)
    _wake_reasons: list[WakeReason] = field(default_factory=list)

    def serve(self, stop: StopSignal) -> ServeSummary:
        """Run Engine cycles until the supplied host stop signal is set.

        Args:
            stop: Host-owned signal checked before each tick; for production, ``ThreadStopSignal`` also interrupts a blocked wake wait.

        Returns:
            ``ServeSummary`` containing this instance's accumulated dispositions and wait results, the number of ticks in this call, and its last report (``None`` if no tick ran).

        Example:
            When the idle production Driver reaches ``ActivityWakeSource.wait``, ``ThreadStopSignal.stop()`` interrupts it; serve exits and its last report is the idle tick preceding ``WakeReason.STOPPED``.
        """
        last: CycleReport | None = None
        cycles = 0
        while not stop.is_set():
            last = self.engine.tick()
            if self.after_cycle is not None:
                self.after_cycle(last)
            cycles += 1
            self._dispositions.append(last.disposition)
            self._after(last)
        return ServeSummary(
            cycles=cycles,
            dispositions=tuple(self._dispositions),
            wake_reasons=tuple(self._wake_reasons),
            last_report=last,
        )

    def _after(self, report: CycleReport) -> None:
        """Apply the wait action selected by one completed report without recomputing classification.

        Args:
            report: Completed CycleReport supplying disposition, trusted activity version and next wake deadline.

        Raises:
            ValueError: A DEGRADED report has no backoff deadline, or a non-DEGRADED report has no trusted activity version.

        Returns:
            ``None``; NOW calls ``yield_once`` without recording a wake reason, DEGRADED records ``back_off``'s result, and other dispositions call ``wait`` with the P6 projection version.

        Example:
            The CY13 projection-failure case gives Driver a DEGRADED report with a backoff instant; a real commit during that backoff does not shorten it, and the recorded reason is DEADLINE.
        """
        if report.disposition is Disposition.NOW:
            self.wake.yield_once()
            return
        if report.disposition is Disposition.DEGRADED:
            if report.next_wakeup_at_us is None:
                raise ValueError("a DEGRADED report must carry its backoff instant")
            self._wake_reasons.append(
                self.wake.back_off(until_us=report.next_wakeup_at_us)
            )
            return
        if report.activity_version is None:
            raise ValueError(
                f"a {report.disposition} report must carry its projection's version"
            )
        self._wake_reasons.append(
            self.wake.wait(
                until_us=report.next_wakeup_at_us,
                since_activity_version=report.activity_version,
            )
        )


def activity_wake_source(
    database: ControlDatabase,
    *,
    clock: Clock,
    limits: EngineLimits,
    timer: ConditionTimer | None = None,
    before_register: Callable[[], None] | None = None,
) -> ActivityWakeSource:
    """Compose an ActivityWakeSource around the Engine's database, clock and timing bounds.

    Args:
        database: Control database whose activity version the source reads; a ``NotifyingDatabase`` also publishes same-process commits, while a plain handle relies on bounded rechecks.
        clock: Shared time source used by Engine deadlines and wake deadlines.
        limits: EngineLimits supplying ``max_idle_recheck_us`` and ``degraded_backoff_us``.
        timer: Optional ConditionTimer for deterministic tests; ``None`` uses real condition waits.
        before_register: Optional no-argument hook at the snapshot-to-wait seam, used to inject a racing commit or stop.

    Returns:
        Production ``ActivityWakeSource`` with a fresh-connection version reader; notifying databases subscribe its commit callback before return.

    Example:
        CY16 builds this with the harness notifying database and a signalling timer; after the waiter registers, ``harness.scenario.create_run(RunPlan(run_id="run-1"))`` commits and wakes it with ACTIVITY.
    """

    def read_version() -> int:
        """Read the current committed activity version using a short-lived database connection.

        Returns:
            Non-negative integer from ``current_activity_version``; the connection closes in ``finally`` even if the query raises.

        Example:
            After a real chapter Run commit, the closure returns its incremented version; ActivityWakeSource compares that value with the ``activity_version`` carried by the preceding CycleReport before blocking.
        """
        connection = database.connect()
        try:
            return lookups.current_activity_version(connection)
        finally:
            connection.close()

    wake = ActivityWakeSource(
        clock,
        read_version=read_version,
        max_idle_recheck_us=limits.max_idle_recheck_us,
        unreadable_backoff_us=limits.degraded_backoff_us,
        timer=timer,
        before_register=before_register,
    )
    if isinstance(database, NotifyingDatabase):
        database.subscribe(wake.publish)
    return wake
