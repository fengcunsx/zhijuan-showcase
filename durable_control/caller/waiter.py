"""Waiting for a Run to reach a caller boundary, without driving anything.

The legacy facade made the caller's own coroutine tick the Engine until a
boundary appeared, falling back to a fixed poll interval. Here the host's
Driver thread is the only thing that advances the Engine; a caller only waits,
and waits the same way the Driver does (phase-6 pre-check C.2): take one
projection, and if it is not a boundary, block on the activity-version double
check the projection was taken at, bounded by the earliest persisted instant
and the caller's own deadline. No new wake channel, no sleep, no poll.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Callable

from control_plane.database import ControlDatabase
from durable_control.caller.boundary import BoundaryKind, NotAtBoundary, RunBoundary, judge
from durable_control.engine.context import EngineLimits
from durable_control.engine.driver import activity_wake_source
from durable_control.engine.wake import WakeReason
from durable_control.host.host import HostUnavailable
from durable_control.persistence.queries.boundary import read_run_closure
from durable_control.ports import Clock


@dataclass(frozen=True, slots=True)
class BoundaryTimeout:
    """The caller's deadline arrived before a boundary.

    Attributes:
        last: Last consistent projection explaining why the Run had not yet
            reached a terminal, external, scheduled, or blocked boundary.

    Example:
        Waiting for hanging ``run-1`` until its caller deadline returns
        ``BoundaryTimeout`` whose ``last.run.stage`` is still nonterminal.
    """

    last: NotAtBoundary


class BoundaryWaiter:
    """Waits for Runs of one control database to reach a caller boundary.

    Args:
        database: Control database containing the Run closure and activity
            version. A notifying database makes in-process commits wake waits.
        clock: Host clock shared with the Engine for deadlines and due times.
        limits: Engine wait limits, including the maximum idle recheck interval.
        require_serving: Host-state guard called before sleeping and after a
            stopped wake; it raises ``HostUnavailable`` when nobody can advance
            the Engine.

    Example:
        The durable-v2 gateway builds this with the host database, host clock,
        host limits, and ``host.require_serving``; the caller waits while the
        host Driver performs Engine ticks.
    """

    def __init__(
        self,
        database: ControlDatabase,
        *,
        clock: Clock,
        limits: EngineLimits,
        require_serving: Callable[[], None],
    ) -> None:
        """Bind projections and waits to one serving host's database.

        Args:
            database: Host control database; its consistent read supplies the
                Run closure and activity version used by the lost-wakeup check.
            clock: Time source shared by the host Engine and caller deadlines.
            limits: Host's Engine limits, including the idle recheck bound.
            require_serving: Callback that raises if the host cannot make
                progress, preventing an indefinite wait on a dead/closed host.

        Returns:
            ``None`` after constructing a database-backed wake source and
            storing the serving guard; no Engine tick is performed here.

        Example:
            The host waiter uses its database wrapper so a committed human
            answer publishes activity and wakes an awaiting caller immediately.
        """
        self._database = database
        self._clock = clock
        self._require_serving = require_serving
        self._wake = activity_wake_source(database, clock=clock, limits=limits)

    def project(self, run_id: str) -> RunBoundary | NotAtBoundary:
        """Take one consistent projection of a Run.

        Args:
            run_id: Durable target Run whose caller-visible boundary is being
                checked, e.g. ``run-1`` in the caller-boundary acceptance flow.

        Returns:
            ``RunBoundary`` when closure judgment finds a boundary; otherwise
            ``NotAtBoundary`` carrying the same closure's activity version and
            earliest persisted due instant.

        Example:
            The ``succeed`` script for ``run-1`` projects a TERMINAL boundary
            with a SUCCESS verdict; the ``hang`` script projects
            ``NotAtBoundary`` until cancellation is durably completed.
        """
        connection = self._database.connect()
        try:
            closure = read_run_closure(connection, run_id)
        finally:
            connection.close()
        return judge(closure, now_us=self._clock.now_us())

    async def await_boundary(
        self, run_id: str, *, deadline_us: int | None = None, after_wait_generation: int | None = None
    ) -> RunBoundary | BoundaryTimeout:
        """Wait until the Run reaches a boundary or the deadline arrives.

        Args:
            run_id: Durable Run identity whose current closure is projected.
            deadline_us: Optional absolute deadline in the injected host-clock
                microseconds; at expiry the last projection is returned in
                ``BoundaryTimeout``.
            after_wait_generation: Ignore this already-observed EXTERNAL wait
                generation, waiting through the existing activity-version wake
                source. Other boundaries, including blockers/cancellation, remain
                visible. None preserves the original caller behavior.

        Returns:
            Terminal/external/scheduled/blocked ``RunBoundary`` when one exists by the
            deadline, otherwise ``BoundaryTimeout(last=projection)``. The method only
            reads and waits; the host Driver owns ticking.

        Raises:
            HostUnavailable: If the host stops serving, or :meth:`close` was called,
                while the Run has no boundary yet.

        Example:
            In the caller-boundary acceptance flow, a ``succeed`` ``run-1`` returns a
            TERMINAL boundary with a SUCCESS verdict without caller-side ticking. A
            ``hang`` ``run-1`` with a deadline 500,000 microseconds ahead returns
            ``BoundaryTimeout``; after FORCE cancellation is processed, the next wait
            returns a CANCELLED terminal boundary.
        """
        while True:
            projection = self.project(run_id)
            same_wait = (isinstance(projection, RunBoundary)
                and projection.kind is BoundaryKind.EXTERNAL_WAIT
                and projection.run.wait is not None
                and projection.run.wait.generation == after_wait_generation)
            if isinstance(projection, RunBoundary) and not same_wait:
                return projection
            self._require_serving()
            if deadline_us is not None and self._clock.now_us() >= deadline_us:
                return BoundaryTimeout(NotAtBoundary(projection.run, projection.activity_version, projection.next_wakeup_at_us))
            until = _earliest(projection.next_wakeup_at_us, deadline_us)
            reason = await asyncio.to_thread(
                self._wake.wait,
                until_us=until,
                since_activity_version=projection.activity_version,
            )
            if reason is WakeReason.STOPPED:
                self._require_serving()
                raise HostUnavailable("waiting was stopped")

    def close(self) -> None:
        """End any wait in progress; later waits return at once.

        Returns:
            ``None`` after permanently interrupting this waiter's wake source;
            any blocked await wakes and reports ``HostUnavailable`` unless a
            boundary had already been returned.

        Example:
            Closing a waiter blocked on ``run-1`` releases its wait; it does not
            stop the host Engine or cancel the Run.
        """
        self._wake.interrupt()


def _earliest(first: int | None, second: int | None) -> int | None:
    """Return the earlier of two optional instants.

    Args:
        first: Optional due instant from the Run closure.
        second: Optional caller deadline.

    Returns:
        Earlier non-``None`` instant, or ``None`` when neither bound exists.

    Example:
        ``_earliest(40_000, 35_000)`` returns ``35_000``; when both arguments
        are ``None`` the caller waits only for activity or the wake source's
        bounded idle recheck.
    """
    present = [value for value in (first, second) if value is not None]
    return min(present) if present else None


__all__ = ["BoundaryTimeout", "BoundaryWaiter"]
