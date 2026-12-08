"""The real :class:`ContainmentBackend`: a platform plus a Worker spawner.

This module is the one place that decides what a platform's answer *means*,
and it does so without looking at which platform it is:

* a positive member count is ``LIVE``;
* zero members is ``EMPTY`` only when the platform declares ``proves_empty``;
  otherwise it is ``UNKNOWN`` — a process group that no longer answers proves
  nothing (precheck C.2);
* a containment that no longer exists is ``EMPTY`` only when the platform also
  declares that absence cannot hide survivors; otherwise ``UNKNOWN``;
* a failed or timed-out call is ``BackendUnavailable`` — failing to look is
  never evidence.

Every call runs outside any transaction and under the per-action timeout. The
timeout bounds one physical call; it does not bound a cycle (goal section 5.4;
open question Q7 remains open).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Protocol, TypeVar

from durable_control.engine.backends import (
    BackendCapabilities,
    BackendTimeout,
    BackendUnavailable,
    Sighting,
)
from durable_control.launch import WorkerLaunchSpec
from durable_control.model.enums import DesiredStop, Observation, ObservationEvidenceKind
from durable_control.model.evidence import ObservationEvidence
from durable_control.physical.platform import ContainmentPlatform, PlatformError

T = TypeVar("T")


class WorkerSpawner(Protocol):
    """Starts Worker processes and delivers cooperative stop requests.

    Example:
        ``ProcessContainmentBackend.start`` supplies the T1 containment and
        ``CONTAINMENT_ENUMERATED`` evidence to a spawner, then later delegates
        cooperative stop requests to the same host-owned process supervisor.
    """

    def spawn(
        self,
        launch: WorkerLaunchSpec,
        *,
        contain: Callable[[int], None],
        evidence: ObservationEvidence,
    ) -> None:
        """Start a Worker, contain it, then send it its launch spec.

        Args:
            launch: Fenced Worker command containing the Run, Attempt, Worker,
                lease epoch, binding, and containment identity.
            contain: Callback that assigns the new process id to the named OS
                containment. It must complete before launch credentials are sent.
            evidence: Whole-containment evidence that T2 records after READY.

        Returns:
            ``None`` after spawning, containing, and sending the Worker launch.
                Implementations must clean up a child if containment assignment
                fails before the launch is sent.

        Example:
            For ``contain-novel7-ch12``, a concrete spawner calls the supplied
            ``contain(pid)`` before sending the chapter-export launch JSON; a
            containment failure leaves the Worker without its fence.
        """
        ...

    def request_stop(self, containment_ref: str) -> bool:
        """Ask a Worker to stop cooperatively.

        Args:
            containment_ref: Stable OS containment reference persisted at T1,
                such as ``contain-novel7-ch12``.

        Returns:
            ``True`` only when STOP was delivered to a live Worker channel;
            ``False`` when absent, exited, closed, or unwritable. Delivery does
            not prove the Worker exited or its descendants are gone.

        Example:
            A graceful cancellation for ``contain-novel7-ch12`` returns true
            when its STOP line is written; the Engine still observes the
            containment before it can conclude EMPTY.
        """
        ...


class ProcessContainmentBackend:
    """A containment backend over real processes.

    Attributes:
        capabilities: The platform's, unchanged.

    Args:
        platform: OS-specific containment implementation. Its declared
            capabilities determine when a member count of zero proves EMPTY.
        spawner: Process implementation that starts Workers and sends
            cooperative STOP messages.

    Example:
        Host composition pairs a Linux cgroup backend, whose membership
        observations can prove emptiness, with the process-backed local Worker
        supervisor. The backend exposes the platform's capability contract
        unchanged.
    """

    def __init__(self, platform: ContainmentPlatform, spawner: WorkerSpawner) -> None:
        """Compose a platform and a spawner.

        Args:
            platform: Port for create/assign/member-count/terminate/release
                operations on the OS containment.
            spawner: Port for spawning a Worker and requesting its cooperative
                stop.

        Returns:
            ``None`` after retaining both ports and copying the platform's
            ``BackendCapabilities`` for callers.

        Example:
            Constructing the host backend copies ``platform.capabilities``;
            it performs no OS call until P5 asks it to create a containment.
        """
        self._platform = platform
        self._spawner = spawner
        self.capabilities: BackendCapabilities = platform.capabilities

    def create(self, *, containment_ref: str, timeout_us: int) -> None:
        """Create the containment.

        Args:
            containment_ref: T1-persisted identity for the containment, e.g.
                ``contain-novel7-ch12``.
            timeout_us: Maximum duration for this single platform call in
                microseconds, separate from the Engine cycle deadline.

        Raises:
            BackendUnavailable: If the platform refused or timed out.

        Returns:
            ``None`` after the platform creates the named containment.

        Example:
            P5 requests ``create(containment_ref="contain-novel7-ch12",
            timeout_us=250_000)`` before starting the Worker; the call is made
            outside any SQLite transaction.
        """
        _bounded(lambda: self._platform.create(containment_ref), timeout_us, "create")

    def start(
        self, *, containment_ref: str, launch: WorkerLaunchSpec, timeout_us: int
    ) -> ObservationEvidence:
        """Spawn the Worker, place it in the containment, then launch it.

        Args:
            containment_ref: Existing T1 containment receiving the new Worker.
            launch: Fenced operation and adapter payload the Worker will execute
                only after its READY/T2 handshake succeeds.
            timeout_us: Maximum duration of this one spawn/assign/send operation.

        Returns:
            ``CONTAINMENT_ENUMERATED`` evidence scoped to ``whole containment``
            and bound to ``containment_ref``. It records that the Worker was
            assigned before launch; it does not itself prove the family is
            currently empty or live.

        Raises:
            BackendUnavailable: If spawning or placing failed or timed out.

        Example:
            Starting ``contain-novel7-ch12`` returns evidence with kind
            ``CONTAINMENT_ENUMERATED`` and the detail that the Worker was placed
            in containment before launch; this exact evidence travels to T2.
        """
        evidence = ObservationEvidence(
            kind=ObservationEvidenceKind.CONTAINMENT_ENUMERATED,
            containment_ref=containment_ref,
            scope="whole containment",
            detail="worker placed in containment before it was launched",
        )
        _bounded(
            lambda: self._spawner.spawn(
                launch,
                contain=lambda pid: self._platform.assign(containment_ref, pid),
                evidence=evidence,
            ),
            timeout_us,
            "start",
        )
        return evidence

    def stop(
        self, *, containment_ref: str, desired_stop: DesiredStop, timeout_us: int
    ) -> None:
        """Deliver a stop: a cooperative request, or ending the whole family.

        Args:
            containment_ref: Persisted OS reference of the Worker's process
                family.
            desired_stop: ``GRACEFUL`` sends the Worker a cooperative STOP;
                ``FORCE`` asks the platform to terminate the whole containment.
            timeout_us: Maximum duration for the single cooperative-send or
                platform-terminate call.

        Raises:
            BackendUnavailable: If a forced stop could not be requested.

        Returns:
            ``None`` after the selected stop request completes. A cooperative
            request is not evidence of termination; later observation remains
            required.

        Example:
            A GRACEFUL request writes STOP to ``contain-novel7-ch12``; a FORCE
            request instead terminates that whole containment. Both run outside
            the database transaction and raise ``BackendUnavailable`` when the
            call fails or times out.
        """
        if desired_stop is DesiredStop.FORCE:
            _bounded(lambda: self._platform.terminate(containment_ref), timeout_us, "stop")
            return
        _bounded(lambda: self._spawner.request_stop(containment_ref), timeout_us, "stop")

    def observe(self, *, containment_ref: str, timeout_us: int) -> Sighting:
        """Look at the containment and say what the answer proves.

        Args:
            containment_ref: Existing containment to inspect.
            timeout_us: Per-call timeout in microseconds; it does not bound a
                whole Engine cycle.

        Returns:
            A ``Sighting`` with an observation and whole-containment evidence.
            Positive membership yields LIVE; zero yields EMPTY only when the
            platform contract proves emptiness; otherwise the result is
            UNKNOWN. An EMPTY result also releases the containment.

        Raises:
            BackendUnavailable: If the platform could not be asked.

        Example:
            For a process group with zero reported members but no proof of
            descendant containment, observation returns UNKNOWN; a verified
            cgroup reporting zero members returns EMPTY and is released.
        """
        count = _bounded(lambda: self._platform.member_count(containment_ref), timeout_us, "observe")
        sighting = self._interpret(containment_ref, count)
        if sighting.observation is Observation.EMPTY:
            self._platform.release(containment_ref)
        return sighting

    def _interpret(self, containment_ref: str, count: int | None) -> Sighting:
        """Translate a member count into a sighting under the platform's contract.

        Args:
            containment_ref: Identity attached to the evidence being returned.
            count: Positive/zero live-member count, or ``None`` when the
                platform says the containment does not exist.

        Returns:
            ``LIVE`` for a positive count. ``EMPTY`` for zero only if
            ``proves_empty`` is true, or for absence only if both that flag and
            ``absent_means_empty`` are true. Other cases return ``UNKNOWN``;
            evidence kind distinguishes an unverified root exit from backend
            error/absence.

        Example:
            With ``proves_empty=False``, count zero returns ``UNKNOWN`` with
            root-exit evidence; with verified cgroup capabilities, count zero
            returns ``EMPTY`` with enumerated-containment evidence.
        """
        proves = self.capabilities.proves_empty
        if count is not None and count > 0:
            return _sighting(Observation.LIVE, ObservationEvidenceKind.CONTAINMENT_ENUMERATED,
                             containment_ref, f"{count} live member(s)")
        if count == 0 and proves:
            return _sighting(Observation.EMPTY, ObservationEvidenceKind.CONTAINMENT_ENUMERATED,
                             containment_ref, "no live member; no process can join")
        if count is None and proves and self._platform.absent_means_empty:
            return _sighting(
                Observation.EMPTY,
                ObservationEvidenceKind.CONTAINMENT_ENUMERATED,
                containment_ref,
                "containment no longer exists; it cannot outlive its last member",
            )
        return _sighting(
            Observation.UNKNOWN,
            ObservationEvidenceKind.ROOT_PROCESS_EXITED
            if count == 0
            else ObservationEvidenceKind.BACKEND_ERROR,
            containment_ref,
            "this backend cannot prove the containment empty",
        )


def _sighting(
    observation: Observation, kind: ObservationEvidenceKind, containment_ref: str, detail: str
) -> Sighting:
    """Build one observation paired with its scoped evidence.

    Args:
        observation: Classified state such as ``Observation.UNKNOWN`` when a
            process-group count cannot prove descendant emptiness.
        kind: Evidence source, e.g. ``ROOT_PROCESS_EXITED`` for a zero count
            from a platform without empty-proof capability.
        containment_ref: OS containment identity attached to the evidence.
        detail: Concrete observation detail recorded for diagnosis, such as
            ``"this backend cannot prove the containment empty"``.

    Returns:
        ``Sighting`` containing the given observation plus
        ``ObservationEvidence`` scoped to ``whole containment``.

    Example:
        A failed empty-proof path returns a Sighting whose observation is
        UNKNOWN and whose evidence records the exact containment reference and
        why zero members were insufficient.
    """
    return Sighting(
        observation=observation,
        evidence=ObservationEvidence(
            kind=kind, containment_ref=containment_ref, scope="whole containment", detail=detail
        ),
    )


def _bounded(call: Callable[[], T], timeout_us: int, what: str) -> T:
    """Run one physical call under a hard per-action timeout.

        The call runs on its own thread; if it does not finish in time the caller
        gets :class:`BackendTimeout` and the thread is abandoned. This bounds one
        physical call, not a cycle.

    Args:
        call: One injected physical action, such as
            ``platform.member_count("contain-novel7-ch12")``.
        timeout_us: Maximum wait for this action, in microseconds.
        what: Operation name used in timeout/unavailable diagnostics, such as
            ``"observe"`` or ``"start"``.

    Returns:
        The physical call's value, preserving its generic result type.

    Raises:
        BackendTimeout: If the call did not finish in time.
        BackendUnavailable: If the call raised a platform or OS error.

    Example:
        If ``member_count`` returns ``0`` within the 250,000-microsecond bound,
        that integer is returned; if it raises ``PlatformError``, the caller
        receives ``BackendUnavailable``; if it does not finish, it receives
        ``BackendTimeout`` and the daemon thread is left running.
    """
    result: list[T] = []
    failure: list[BaseException] = []

    def run() -> None:
        """Run the physical callback and capture its result or exception.

        Returns:
            ``None`` after appending the callback's result or exception to the
            thread-safe-by-join handoff lists.

        Example:
            The helper records an ``OSError`` from a containment call for the
            calling thread to translate to ``BackendUnavailable`` after join.
        """
        try:
            result.append(call())
        except BaseException as error:  # noqa: BLE001 - re-raised below, typed
            failure.append(error)

    worker = threading.Thread(target=run, name=f"physical-{what}", daemon=True)
    worker.start()
    worker.join(timeout_us / 1_000_000)
    if worker.is_alive():
        raise BackendTimeout(f"{what} exceeded {timeout_us} us")
    if failure:
        error = failure[0]
        if isinstance(error, BackendUnavailable):
            raise error
        if isinstance(error, (PlatformError, OSError)):
            raise BackendUnavailable(f"{what} failed: {error}") from error
        raise error
    return result[0]
