"""The no-lost-wakeup contract between a commit and a wait.

Every commit that can change what is claimable, what is due, or what is visible
as terminal advances the database's ``activity_version``. A Driver reads that
version as part of its P6 projection and hands it back when it waits. The
contract is then one sentence:

    If the version has already moved past the value the caller snapshotted,
    ``wait`` returns immediately instead of sleeping.

That is what makes the race harmless. A wake may be merged with another, may be
delivered twice, and may be dropped once — the next persisted deadline or the
next scan still finds the obligation. What may never happen is a caller sleeping
through a commit it had not yet seen.

The double check needs a version to compare against and a database to read. When
either is missing, the contract changes to a **backoff**: a wait that ends only
at its deadline or on a stop, reads nothing, and ignores every announcement.

* A DEGRADED cycle has no trustworthy projection, so the Driver calls
  :meth:`WakeSource.back_off` instead of :meth:`WakeSource.wait`.
* A double check whose own read fails backs off for a bounded interval before
  returning ``UNREADABLE``. It does not rely on the next cycle failing too: the
  Engine's boundary and the wake source read through different connections, and
  one can keep succeeding while the other keeps failing. The backoff alone is
  what bounds the rate of cycles.
"""

from __future__ import annotations

import enum
import sqlite3
import threading
from dataclasses import dataclass, field
from typing import Callable, Protocol, runtime_checkable

from durable_control.errors import DurableControlError
from durable_control.ports import Clock


class WakeReason(enum.StrEnum):
    """Classify why the Driver should choose its next cycle or stop.

    Example:
        After a real persisted Run commit advances activity version 12 to 13,
        ``ActivityWakeSource.wait(until_us=None, since_activity_version=12)`` returns
        ``WakeReason.ACTIVITY``. A timer reaching its persisted due instant
        returns ``DEADLINE``; stopping returns ``STOPPED``.
    """

    ACTIVITY = "ACTIVITY"
    DEADLINE = "DEADLINE"
    RECHECK = "RECHECK"
    SIGNALLED = "SIGNALLED"
    STOPPED = "STOPPED"
    UNREADABLE = "UNREADABLE"


@runtime_checkable
class WakeSource(Protocol):
    """How the Driver waits, and how it yields between immediate cycles.

    Example:
        The Driver receives a wake port from composition. A trusted idle report
        with activity version 12 and next deadline 40,000 waits against those
        values; a degraded cycle uses ``back_off`` instead of trusting them.
    """

    def wait(self, *, until_us: int | None, since_activity_version: int) -> WakeReason:
        """Block until something is worth another cycle.

        Args:
            until_us: Earliest persisted deadline in the injected clock domain,
                or ``None`` for an unbounded idle projection.
            since_activity_version: Activity version captured by the trusted
                Engine projection. If SQLite is already newer, return
                ``ACTIVITY`` without sleeping.

        Returns:
            A ``WakeReason`` such as ``ACTIVITY`` for a commit after the
            projection or ``DEADLINE`` when the due instant arrives.

        Example:
            If the Engine projected version ``12`` and the database is already
            at ``13``, ``wait(until_us=40_000, since_activity_version=12)``
            returns ``ACTIVITY`` immediately.
        """
        ...

    def back_off(self, *, until_us: int) -> WakeReason:
        """Wait out the bounded backoff after an untrusted cycle.

        After a DEGRADED cycle the Engine has no trustworthy projection to double-check. A published commit therefore does not shorten this wait; only reaching the bound or stopping ends it.

        Args:
            until_us: Absolute backoff end instant in the injected clock's microsecond domain.

        Returns:
            ``DEADLINE`` when the bound elapses or ``STOPPED`` when interrupted.

        Example:
            If the cycle instant is ``1_800_000_000_000_000`` and the configured backoff is ``250_000`` microseconds, ``back_off(until_us=1_800_000_000_250_000)`` returns ``DEADLINE`` at that instant unless the host stops first.
        """
        ...

    def yield_once(self) -> None:
        """Yield once before an immediate next cycle.

        A NOW report means the Engine has immediately actionable work. Yielding gives other host threads one scheduling opportunity without introducing a timed delay.

        Returns:
            ``None`` after yielding to the scheduler once.

        Example:
            After a chapter Run reports ``NOW``, the Driver calls ``yield_once()`` before ticking again so its Worker reader thread can deliver queued signals.
        """
        ...


@runtime_checkable
class StopSignal(Protocol):
    """Whether the Driver should leave its loop.

    Example:
        ``Driver.serve`` checks an injected ``CountingStopSignal`` after each
        tick; its third check returns true after two permitted cycles.
    """

    def is_set(self) -> bool:
        """Report whether serving should stop.

        Returns:
            ``True`` when the host has requested shutdown; otherwise ``False``.

        Example:
            The Driver checks this after finishing its current Engine cycle; a
            set stop signal then exits the serving loop.
        """
        ...


@runtime_checkable
class ConditionTimer(Protocol):
    """How a registered waiter blocks on the condition variable.

        Production blocks for real. A test substitutes an implementation that
        advances a fixed clock by the timeout and returns at once, which is how the
        bounded recheck is exercised with no sleep and no dependence on scheduling.

    Example:
        Production uses ``RealConditionTimer``; acceptance tests use a timer
        that advances ``FixedClock`` by the requested interval and returns
        immediately, avoiding wall-clock sleeps.
    """

    def wait(self, condition: threading.Condition, timeout_s: float) -> None:
        """Block on ``condition`` for at most ``timeout_s`` seconds.

        Args:
            condition: Condition whose lock the caller holds while checking and
                registering; waiting releases it atomically and reacquires it.
            timeout_s: Maximum wait duration in seconds before the caller
                rechecks stop, version, notification, and deadline state.

        Returns:
            ``None`` after the condition is notified or the timeout expires.

        Example:
            If a commit calls ``notify_all`` while the Driver waits for up to
            0.25 seconds, ``condition.wait(timeout=0.25)`` returns early and
            the caller performs its persisted-version check.
        """
        ...


class RealConditionTimer:
    """Production :class:`ConditionTimer`: an ordinary bounded wait.

    Example:
        ``ActivityWakeSource`` uses this default timer to wait on its condition
        for no longer than the next persisted deadline or idle-recheck bound.
    """

    def wait(self, condition: threading.Condition, timeout_s: float) -> None:
        """Block on the condition for at most ``timeout_s`` seconds.

        Args:
            condition: Condition whose lock the caller holds during the
                check-register sequence.
            timeout_s: Maximum number of seconds to block before the wake source
                rechecks persisted activity and deadlines.

        Returns:
            ``None`` after a notification or timeout releases the wait.

        Example:
            A 0.5-second idle-recheck bound is passed directly to the Python
            condition wait as ``timeout=0.5``.
        """
        condition.wait(timeout=timeout_s)


class ActivityWakeSource:
    """Production :class:`WakeSource`: persisted double check, commit wakes, stop.

        Six mechanisms, each covering a gap the others leave:

        1. **Persisted double check.** Inside the condition's lock, before
        registering, the waiter reads the activity version *from SQLite*. Any
        commit that landed after the caller's projection — whether or not anyone
        announced it — makes the wait return ``ACTIVITY`` at once.
        2. **Commit wake.** :meth:`publish` is subscribed to
        :class:`~durable_control.persistence.notifying.NotifyingDatabase`, so an
        in-process commit wakes a registered waiter. Because :meth:`publish`
        needs the same lock, a commit that lands after the check can only
        announce itself after the waiter has registered, and cannot be missed.
        3. **Volatile event wake.** A Worker exit has no committed activity version
        yet. :meth:`publish_local` remembers that notification until the next wait, so
        an exit between a projection and registration still triggers a cycle.
        4. **Bounded recheck.** No wait lasts longer than ``max_idle_recheck_us``.
        A commit from another process cannot notify this one, and a failed
        notification is swallowed rather than surfaced; the bound guarantees
        either is noticed eventually. It is a safety net, not the mechanism an
        in-process commit relies on.
        5. **Persistent stop.** :meth:`interrupt` sets a flag under the same lock
        and the waiter checks it before registering. A stop that lands after the
        Driver's last tick but before it began to wait therefore still ends the
        wait immediately; a bare ``notify`` in that window would have woken
        nobody.
        6. **Backoff.** :meth:`back_off`, and any double check whose read fails,
        wait a bounded interval that only its end or a stop can shorten.

    Args:
        clock: Shared clock used to compare persisted deadlines and bound the
            wait duration.
        read_version: Callback that reads the committed SQLite
            ``activity_version``; SQLite/control-plane read errors trigger a
            bounded ``UNREADABLE`` backoff.
        max_idle_recheck_us: Maximum quiet wait, including cross-process
            commits that cannot invoke this process's commit listener.
        unreadable_backoff_us: Positive duration to wait after a failed version
            read before returning ``UNREADABLE``.
        timer: Optional condition timer; ``None`` uses real condition waits.
        before_register: Optional test seam called immediately before taking
            the condition lock, used to reproduce a commit in the snapshot to
            registration window.

    Example:
        A production source may be composed with the shared host clock, a
        callback returning the database activity version, a 30-second idle
        recheck, and a 2-second unreadable backoff. With a notifying database,
        commit callbacks call ``publish``; the source still performs a persisted
        double-check to cover commits whose notification was missed.
    """

    __slots__ = (
        "_clock",
        "_read_version",
        "_max_idle_recheck_us",
        "_unreadable_backoff_us",
        "_timer",
        "_before_register",
        "_condition",
        "_version",
        "_notification_epoch",
        "_observed_notification_epoch",
        "_stopped",
    )

    def __init__(
        self,
        clock: Clock,
        *,
        read_version: Callable[[], int],
        max_idle_recheck_us: int,
        unreadable_backoff_us: int,
        timer: ConditionTimer | None = None,
        before_register: Callable[[], None] | None = None,
    ) -> None:
        """Create a wake source bound to one control database's activity version.

        Args:
            clock: Shared time source that makes Driver deadlines and wake
                deadlines comparable.
            read_version: Callback that returns the database's committed
                activity version.
            max_idle_recheck_us: Positive or zero quiet-wait bound before a
                second database check, including for cross-process commits.
            unreadable_backoff_us: Must be positive; bounds repeated retries
                when the activity-version read keeps failing.
            timer: Optional wait implementation; omitted in production to use a
                real condition wait.
            before_register: Test callback executed after the caller's
                projection but before the waiter registers, for constructing
                the lost-wakeup race. Production leaves it unset.

        Raises:
            ValueError: If ``unreadable_backoff_us`` is not positive.

        Returns:
            ``None`` after storing the dependencies and initializing the
            condition, announcement epochs, and persistent stop flag.

        Example:
            With ``max_idle_recheck_us=3_600_000_000`` and
            ``unreadable_backoff_us=250_000``, an idle wait can sleep up to an
            hour, while a failing version read retries after 250 ms.
        """
        if unreadable_backoff_us <= 0:
            raise ValueError("unreadable_backoff_us must be positive")
        self._clock = clock
        self._read_version = read_version
        self._max_idle_recheck_us = max_idle_recheck_us
        self._unreadable_backoff_us = unreadable_backoff_us
        self._timer = timer or RealConditionTimer()
        self._before_register = before_register
        self._condition = threading.Condition()
        self._version = 0
        self._notification_epoch = 0
        self._observed_notification_epoch = 0
        self._stopped = False

    @property
    def stopped(self) -> bool:
        """Report whether :meth:`interrupt` has been called.

        Returns:
            ``True`` after ``interrupt`` has set the stop flag, including before
            any later wait begins.

        Example:
            Immediately after ``wake.interrupt()``, ``wake.stopped`` is
            ``True`` and the next ``wait`` returns ``STOPPED``.
        """
        with self._condition:
            return self._stopped

    def publish(self, activity_version: int | None = None) -> None:
        """Announce a commit and wake any registered waiter.

        Args:
            activity_version: Optional committed activity version. A larger
                value advances the in-memory marker; a lower or equal value is
                ignored. ``None`` is a notification without a known version and
                wakes the waiter to read SQLite itself.

        Returns:
            ``None`` after notifying registered waiters. It does not write to
            the database.

        Example:
            If the last announcement was version 13, ``publish(12)`` keeps 13;
            ``publish(None)`` only notifies and leaves the marker unchanged.
        """
        with self._condition:
            if activity_version is not None and activity_version > self._version:
                self._version = activity_version
            self._condition.notify_all()

    def publish_local(self) -> None:
        """Wake for a Worker event that has not changed persisted activity yet.

            The event remains pending if it arrives before the Driver registers its
            wait. A later wait consumes it with one ``RECHECK`` cycle.

        Returns:
            ``None`` after recording a local notification epoch and waking
            current waiters; one pending epoch also survives until the next
            registered wait.

        Example:
            If a Worker exits between the Driver's projection and wait
            registration, ``publish_local`` makes the next wait return
            ``RECHECK`` instead of sleeping through the exit.
        """
        with self._condition:
            self._notification_epoch += 1
            self._condition.notify_all()

    def interrupt(self) -> None:
        """Ask every current and future wait to return ``STOPPED``.

        Returns:
            ``None`` after permanently setting the stop flag and waking any
            current waiter. Future waits also return ``STOPPED``.

        Example:
            Stopping the host while its Driver is blocked wakes that wait and
            prevents a later wait from registering.
        """
        with self._condition:
            self._stopped = True
            self._condition.notify_all()

    def wait(self, *, until_us: int | None, since_activity_version: int) -> WakeReason:
        """Block until a commit, a deadline, the recheck bound, or a stop.

        Args:
            until_us: Optional persisted due time in the same microsecond clock
                domain as ``clock.now_us()``.
            since_activity_version: Version captured with the caller's
                projection; SQLite is checked before registration and after a
                timed/announced wake.

        Returns:
            ``STOPPED`` if serving was asked to stop, ``ACTIVITY`` if the
            persisted version is past ``since_activity_version``, ``DEADLINE`` if
            ``until_us`` arrived, ``RECHECK`` if only the idle bound did, and
            ``UNREADABLE`` — only after a full backoff — if the version could not
            be read. A read failure is never raised: the Driver has nothing
            better to do with it than wait and try again.

        Example:
            A projection at version 12 followed by a committed run at version
            13 returns ``ACTIVITY`` immediately. If the database remains at 12
            until deadline ``40_000``, the same call returns ``DEADLINE``;
            without a deadline, the idle bound returns ``RECHECK``.
        """
        if self._before_register is not None:
            self._before_register()
        with self._condition:
            if self._stopped:
                return WakeReason.STOPPED
            moved = self._moved_past(since_activity_version)
            if moved is None:
                return self._back_off_unreadable()
            if moved:
                self._observed_notification_epoch = self._notification_epoch
                return WakeReason.ACTIVITY
            if self._notification_epoch != self._observed_notification_epoch:
                self._observed_notification_epoch = self._notification_epoch
                return WakeReason.RECHECK
            now_us = self._clock.now_us()
            bound_us = now_us + self._max_idle_recheck_us
            target_us = bound_us if until_us is None else min(until_us, bound_us)
            if target_us > now_us:
                self._timer.wait(self._condition, (target_us - now_us) / 1_000_000)
            if self._stopped:
                return WakeReason.STOPPED
            moved = self._moved_past(since_activity_version)
            if moved is None:
                return self._back_off_unreadable()
            if moved:
                self._observed_notification_epoch = self._notification_epoch
                return WakeReason.ACTIVITY
            if self._notification_epoch != self._observed_notification_epoch:
                self._observed_notification_epoch = self._notification_epoch
                return WakeReason.RECHECK
            if until_us is not None and self._clock.now_us() >= until_us:
                return WakeReason.DEADLINE
            return WakeReason.RECHECK

    def back_off(self, *, until_us: int) -> WakeReason:
        """Wait until ``until_us`` or a stop, and nothing else.

        Args:
            until_us: End instant of the caller's trusted degraded-backoff
                interval, in the shared clock domain.

        Returns:
            ``STOPPED`` if serving was asked to stop, otherwise ``DEADLINE``.

        Example:
            A degraded tick at time 10,000 with ``until_us=260,000`` waits the
            full 250,000 microseconds despite commit notifications, unless
            ``interrupt`` is called.
        """
        with self._condition:
            if self._sleep_until(until_us):
                return WakeReason.STOPPED
            return WakeReason.DEADLINE

    def _back_off_unreadable(self) -> WakeReason:
        """Back off after a failed version read; the lock is held.

            The interval starts now and ignores the caller's deadline on purpose: a
            deadline already in the past would make the backoff zero, and then
            nothing would bound how often a Driver whose reads keep failing cycles.

        Returns:
            ``STOPPED`` if serving was asked to stop, otherwise ``UNREADABLE``.

        Example:
            If SQLite's version read fails at time 10,000 and the configured
            unreadable bound is 250,000, the method returns ``UNREADABLE`` at
            time 260,000 or ``STOPPED`` if interrupted first.
        """
        target_us = self._clock.now_us() + self._unreadable_backoff_us
        if self._sleep_until(target_us):
            return WakeReason.STOPPED
        return WakeReason.UNREADABLE

    def _sleep_until(self, target_us: int) -> bool:
        """Block until ``target_us`` or a stop; the lock is held.

            A notification — an announced commit — wakes the timer early. The loop
            then simply waits out the remainder, which is what makes this a backoff
            rather than a wait.

        Args:
            target_us: Absolute microsecond instant at which this bounded wait
                may end normally.

        Returns:
            ``True`` only when interrupted; ``False`` when the clock reaches
            ``target_us``. Early commit announcements do not shorten a backoff.

        Example:
            If the target is 260,000 and the clock is 10,000, a local activity
            notification wakes the timer but the loop waits out the remainder;
            reaching 260,000 returns ``False``.
        """
        while not self._stopped:
            now_us = self._clock.now_us()
            if now_us >= target_us:
                return False
            self._timer.wait(self._condition, (target_us - now_us) / 1_000_000)
        return True

    def _moved_past(self, since_activity_version: int) -> bool | None:
        """Report whether a commit newer than the caller's projection exists.

        Args:
            since_activity_version: Version captured by the Engine projection.

        Returns:
            ``True`` when either the announced or the persisted version is newer,
            ``False`` when neither is, and ``None`` when the persisted version
            could not be read. The persisted read is what makes the check
            independent of whether any announcement arrived.

        Example:
            When the caller saw 12, announcement 13 returns ``True`` without a
            read; otherwise SQLite returning 12 gives ``False``, and a
            ``sqlite3.OperationalError`` returns ``None``.
        """
        if self._version > since_activity_version:
            return True
        try:
            return self._read_version() > since_activity_version
        except (sqlite3.Error, DurableControlError):
            return None

    def yield_once(self) -> None:
        """Give up the processor once.

        Returns:
            ``None`` after yielding the host thread once; no timer delay is
            introduced.

        Example:
            The Driver uses this after a report with ``next_wakeup_at_us`` equal
            to its current cycle time, allowing other host threads to run before
            the immediate next tick.
        """
        import time

        time.sleep(0)


class ThreadStopSignal:
    """A :class:`StopSignal` whose stop also ends any wait in progress.

        Stopping is recorded as a persistent flag on the wake source, not only as a
        notification, so a stop that lands between the Driver's last tick and its
        next wait is still seen before the wait registers.

    Args:
        wake: Optional production wake source that can be interrupted to release
            a Driver blocked inside ``wait``.

    Example:
        The host binds one ``ThreadStopSignal`` to its ``ActivityWakeSource``;
        calling ``stop`` sets the event and interrupts the condition wait.
    """

    __slots__ = ("_wake", "_event")

    def __init__(self, wake: ActivityWakeSource | None = None) -> None:
        """Create an unset signal, optionally bound to the Driver's wake source.

        Args:
            wake: Optional wake source used to interrupt an in-flight wait.

        Returns:
            ``None`` after binding the wake port and creating an unset event.

        Example:
            A standalone stop signal can be constructed without a wake source,
            but a production host supplies the source so stopping is immediate.
        """
        self._wake = wake
        self._event = threading.Event()

    def is_set(self) -> bool:
        """Report whether serving should stop.

        Returns:
            Whether ``stop`` has been called.

        Example:
            Before stop, ``is_set()`` is false; after ``stop()`` it is true even
            if the interrupted wait has already returned.
        """
        return self._event.is_set()

    def stop(self) -> None:
        """Ask the Driver to leave its loop, ending any wait in progress.

        Returns:
            ``None`` after setting the stop event and, when bound, interrupting
            the wake source.

        Example:
            A Driver waiting for an activity version is released immediately by
            ``stop`` and then observes the set stop event.
        """
        self._event.set()
        if self._wake is not None:
            self._wake.interrupt()


@dataclass
class ScriptedWakeSource:
    """A deterministic :class:`WakeSource` for acceptance tests.

        No test waits on time. A test instead declares what happened between the
        projection and the wait: :meth:`publish_before_next_wait` is exactly the
        "commit landed after the snapshot but before the waiter registered" race, and
        it must make the very next :meth:`wait` return ``ACTIVITY`` without sleeping.

    Attributes:
        waits: Recorded calls as ``(until_us, since_activity_version,
            WakeReason)`` tuples, allowing tests to assert the exact race result.
        backoffs: Degraded retry deadlines in call order.
        yields: Number of immediate-cycle yields made by the Driver.
        version: Highest committed activity version published to this fake.
        _pending: Announcements queued to land between a projection and its
            next wait call.

    Example:
        The CY16 race queues version 13 with ``publish_before_next_wait(13)``;
        the next wait using snapshot version 12 records and returns
        ``WakeReason.ACTIVITY`` without a real sleep.

    Args:
        waits: Optional prior wait records; defaults to an empty list.
        backoffs: Optional prior degraded deadlines; defaults to an empty list.
        yields: Number of already-recorded yields, normally zero at construction.
        version: Highest already published version, normally zero.
        _pending: Versions staged for the next wait, normally empty.
    """

    waits: list[tuple[int | None, int, WakeReason]] = field(default_factory=list)
    backoffs: list[int] = field(default_factory=list)
    yields: int = 0
    version: int = 0
    _pending: list[int] = field(default_factory=list)

    def publish(self, activity_version: int) -> None:
        """Announce a committed activity version immediately.

        Args:
            activity_version: Newly committed version observed by the fake.

        Returns:
            ``None`` after keeping the maximum of the old and supplied versions.

        Example:
            Publishing 13 after 12 sets ``version`` to 13; a later out-of-order
            publish of 11 leaves it at 13.
        """
        self.version = max(self.version, activity_version)

    def publish_before_next_wait(self, activity_version: int) -> None:
        """Stage a commit version for the next wait-registration race.

        The fake applies this version at the start of its next ``wait`` call,
        reproducing a commit that lands after the caller's projection but before
        the caller registers with its wake source.

        Args:
            activity_version: Committed activity version to publish before that next wait.

        Returns:
            ``None`` after queuing the version for the next wait.

        Example:
            The CY16 lost-wakeup case snapshots version 12, stages version 13,
            then ``wait(until_us=1_800_000_000_000_000, since_activity_version=12)``
            returns ``ACTIVITY`` before waiting for the future deadline.
        """
        self._pending.append(activity_version)

    def wait(self, *, until_us: int | None, since_activity_version: int) -> WakeReason:
        """Return without blocking, reporting why the fake wait would end.

        Args:
            until_us: Optional deadline offered by the caller.
            since_activity_version: Activity version the caller already projected.

        Returns:
            ``ACTIVITY`` when the stored or staged version is newer; otherwise
            ``DEADLINE`` when a deadline was supplied, or ``STOPPED`` when neither
            a new version nor deadline exists.

        Example:
            After version 13 is staged, ``wait(until_us=1_800_000_000_000_000, since_activity_version=12)`` returns ``ACTIVITY`` immediately and records the same arguments and reason in ``waits``.
        """
        while self._pending:
            self.publish(self._pending.pop(0))
        if self.version > since_activity_version:
            reason = WakeReason.ACTIVITY
        elif until_us is not None:
            reason = WakeReason.DEADLINE
        else:
            reason = WakeReason.STOPPED
        self.waits.append((until_us, since_activity_version, reason))
        return reason

    def back_off(self, *, until_us: int) -> WakeReason:
        """Record a backoff and report that it ran to its end.

        Args:
            until_us: Absolute end instant of the degraded retry interval.

        Returns:
            ``DEADLINE``.

        Example:
            ``back_off(until_us=260_000)`` records ``260_000`` and returns
            ``WakeReason.DEADLINE`` immediately for deterministic driver tests.
        """
        self.backoffs.append(until_us)
        return WakeReason.DEADLINE

    def yield_once(self) -> None:
        """Record that the Driver yielded before an immediate next cycle.

        Returns:
            ``None`` after incrementing the recorded immediate-cycle yield count.

        Example:
            One Driver NOW transition changes ``yields`` from zero to one.
        """
        self.yields += 1


@dataclass
class CountingStopSignal:
    """A :class:`StopSignal` that stops the Driver after a fixed number of asks.

    Attributes:
        remaining: Number of future checks that should still return false.
        asked: Total number of checks made, including the check that returns true.

    Example:
        ``CountingStopSignal(remaining=2)`` allows two loop checks, then returns
        true on the third check; ``asked`` becomes 3.

    Args:
        remaining: Number of cycles to allow before stopping.
        asked: Existing check count, usually zero when created.
    """

    remaining: int
    asked: int = 0

    def is_set(self) -> bool:
        """Report whether serving should stop.

        Returns:
            ``False`` while consuming an allowed cycle; ``True`` once no cycles
            remain.

        Example:
            Starting with two allowed cycles, the first two calls return false
            and leave ``remaining == 0``; the third returns true.
        """
        self.asked += 1
        if self.remaining <= 0:
            return True
        self.remaining -= 1
        return False
