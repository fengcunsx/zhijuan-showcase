"""The physical boundary: creating, starting, stopping and observing containment.

This port is the only thing in the Engine that touches anything outside SQLite,
and every call to it happens **outside** a transaction. That is not a style
choice: a SQLite transaction and an operating-system action cannot be made atomic
together, so the design fixes the pattern instead — persist the intent in a short
transaction, act, obtain fenced evidence, then close the state in another short
transaction. A crash can therefore only leave a whole commit or a whole rollback.

A backend never produces business facts. It reports what a containment *is*, in
the closed vocabulary ``LIVE`` / ``EMPTY`` / ``UNKNOWN``, with the evidence that
established it. Whether a Run succeeded, whether an Attempt may retry, and
whether an execution position may be released are decisions of the command layer,
taken from persisted state.

This round ships only the in-memory fake. Real Job objects, cgroup v2 and
process groups are the next unit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from durable_control.launch import WorkerLaunchSpec
from durable_control.model.enums import (
    BackendKind,
    DesiredStop,
    Observation,
    ObservationEvidenceKind,
)
from durable_control.model.evidence import ObservationEvidence


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """What a containment backend can establish, declared up front.

    Attributes:
        backend_kind: Containment technology recorded on every Group it allocates.
        proves_empty: Whether observations can prove the complete containment is
            empty and exclude a late join. Admission refuses backends that cannot.
        platform_verified: Whether the host's real-process gate exercised this
            backend. Informational; it does not change admission.

    Example:
        The in-memory acceptance backend declares
        ``BackendCapabilities(BackendKind.IN_PROCESS, proves_empty=True)``; a
        backend with ``proves_empty=False`` blocks host admission before any Run
        is claimed.
    """

    backend_kind: BackendKind
    proves_empty: bool
    platform_verified: bool = True


class BackendUnavailable(Exception):
    """Raised by a backend call that could not complete.

    The Engine applies operation-specific recovery after the exception. A failed
    observation remains inconclusive and cannot prove EMPTY; a failed launch is
    handled as a failed admission candidate. Neither failure is converted into
    physical evidence.

    Example:
        When the backend cannot inspect ``containment-group-1``, it raises
        ``BackendUnavailable("containment probe failed")``; P3 retains the
        Group's execution position until a later observation proves it empty.
    """


class BackendTimeout(BackendUnavailable):
    """Raised when a backend call exceeded its per-action timeout.

    Example:
        If P3's bounded observation of the chapter Worker exceeds its deadline,
        the backend raises ``BackendTimeout``; P3 records the failed observation
        as inconclusive and does not let it release the execution position.
    """


@dataclass(frozen=True, slots=True)
class Sighting:
    """One bounded look at a containment.

    Attributes:
        observation: Closed physical state ``LIVE``, ``EMPTY`` or ``UNKNOWN``.
        evidence: Typed proof; only whole-containment enumeration or proof the
            containment was never created can support ``EMPTY``.
        root_exit_code: Root process status when observed; it cannot alone prove
            the complete containment empty.
        root_exited_at_us: Persisted-clock instant when root exit was seen.

    Example:
        A live chapter Worker sighting carries ``Observation.LIVE`` and
        ``CONTAINMENT_ENUMERATED`` evidence covering ``"whole containment"``. A
        vanished root alone is diagnostic and cannot authorize reaping.
    """

    observation: Observation
    evidence: ObservationEvidence
    root_exit_code: int | None = None
    root_exited_at_us: int | None = None

    def __post_init__(self) -> None:
        """Refuse an ``EMPTY`` that its evidence cannot support.

        Raises:
            ValueError: If the observation is ``EMPTY`` and the evidence kind is
            not one of the two that cover a whole containment.

        Returns:
            ``None`` for supported observation/evidence pairs; an EMPTY paired
            with diagnostic-only evidence raises ``ValueError``.

        Example:
            EMPTY with whole-containment ``CONTAINMENT_ENUMERATED`` evidence
            passes; EMPTY with ``ROOT_PROCESS_EXITED`` evidence raises.
        """
        if self.observation is Observation.EMPTY and not self.evidence.proves_empty:
            raise ValueError(
                f"{self.evidence.kind} cannot prove a containment is empty"
            )


@runtime_checkable
class ContainmentBackend(Protocol):
    """Physical resource operations, always called outside a transaction.

        Every method is bounded by ``timeout_us`` and may raise
        :class:`BackendUnavailable`. None of them writes to the control database, and
        none of them may be called while one of the Engine's transactions is open.

    Attributes:
        capabilities: Evidence capabilities read by P5 before each claim; a
            backend that cannot prove EMPTY admits no work.

    Example:
        The Engine persists allocation intent, calls ``create`` outside its
        transaction, stores the resulting evidence, then calls ``start`` with the
        Worker launch spec.
    """

    capabilities: BackendCapabilities

    def create(self, *, containment_ref: str, timeout_us: int) -> None:
        """Allocate the containment for an execution Group.

Args:
    containment_ref: Stable reference already persisted for the Group before this call.
    timeout_us: Maximum duration allowed for this physical operation.

Raises:
    BackendUnavailable: If allocation fails or exceeds its physical timeout.

Returns:
    None. The caller records the outcome separately; this return is not evidence that a
    Worker started or that any containment is empty.

Example:
    P5 commits the T1 claim for ``run-novel7-ch12-export`` and then calls create for
    its persisted containment ref outside the transaction. A failure leaves the claim
    recoverable by a later cycle.
        """
        ...

    def start(
        self, *, containment_ref: str, launch: WorkerLaunchSpec, timeout_us: int
    ) -> ObservationEvidence:
        """Start the Worker inside an allocated containment.

            The Worker is placed in the containment *before* it is told what to
            execute: the launch spec reaches it only afterwards, so a crash between
            spawning and attaching leaves a process that never learns its fence.

        Args:
            containment_ref: Already allocated backend handle for this Group.
            launch: Spec with the Attempt fence and exact Adapter binding; the
                Worker receives it only after it has joined the containment.
            timeout_us: Per-action startup bound.

        Returns:
            Evidence that the containment now holds the Worker, suitable for the
            startup handshake.

        Raises:
            BackendUnavailable: If the Worker could not be started.

        Example:
            P5 starts the claimed Attempt inside its Group and receives
            whole-containment evidence that placement completed before the Worker
            was told what code to run.
        """
        ...

    def stop(
        self, *, containment_ref: str, desired_stop: DesiredStop, timeout_us: int
    ) -> None:
        """Ask a containment to stop, cooperatively or by force.

            The call is idempotent and replayable: it states an intent that was
            already persisted, so repeating it after a crash is always safe.

        Args:
            containment_ref: Stable backend handle from the persisted Group.
            desired_stop: Persisted stop strength, either ``GRACEFUL`` or
                ``FORCE``; ``NONE`` is never delivered.
            timeout_us: Per-action bound; no transaction is open during the call.

        Raises:
            BackendUnavailable: If the stop could not be delivered.

        Returns:
            ``None`` after delivering the stop request; a later observation, not
            this return, establishes whether the Group is empty.

        Example:
            P3 may deliver ``GRACEFUL`` for a committed cancellation intent; a
            subsequent observation decides whether the containment remains LIVE.
        """
        ...

    def observe(self, *, containment_ref: str, timeout_us: int) -> Sighting:
        """Look at a containment and report what is there.

        Args:
            containment_ref: Stable Group handle being inspected.
            timeout_us: Per-action bound; a timeout is not evidence of EMPTY.

        Returns:
            A physical state and the evidence supporting it; backend errors remain
            inconclusive and never become EMPTY.

        Raises:
            BackendUnavailable: If the containment could not be inspected. This
            is not ``EMPTY``: failing to look proves nothing.

        Example:
            An observation failure raises ``BackendUnavailable``; it is not
            translated to empty-containment evidence.
        """
        ...


@dataclass
class _FakeContainment:
    """Mutable state tracked for one reference in the deterministic containment fake.

Attributes:
    created: Whether ``create`` has allocated this handle.
    started: Whether ``start`` has been called for its Worker.
    occupied: Whether a Worker is currently represented inside the Group.
    exit_code: Simulated root process exit code once vacated, or None before exit.
    exited_at_us: Simulated observation instant for root exit, or None before exit.

Example:
    After the fake starts ``containment-group-1``, the stored record has created,
    started and occupied all true; ``vacate`` clears occupied and sets exit metadata.
    """

    created: bool = False
    started: bool = False
    occupied: bool = False
    exit_code: int | None = None
    exited_at_us: int | None = None


@dataclass
class InMemoryContainment:
    """A deterministic :class:`ContainmentBackend` for acceptance tests.

        The default behaviour is the honest one: ``create`` allocates, ``start``
        occupies, ``stop`` vacates, and ``observe`` reports ``LIVE`` while occupied
        and ``EMPTY`` once vacated. A containment that was never created reports
        ``EMPTY`` with ``CONTAINMENT_NEVER_CREATED``, which is the other proof that
        covers a whole containment.

        Every deviation is scripted explicitly, per containment reference, so a test
        states the physical world it wants instead of arranging timing. Nothing here
        sleeps.

    Attributes:
        calls: Ordered ``(method, containment_ref)`` history; tests inspect it to
            ensure physical calls occur outside transactions and healthy Workers
            are not probed on every cycle.

    Example:
        A test can call ``create``, ``start``, and ``observe`` for
        ``"containment-group-1"`` and inspect ``calls`` for that ordered history.
        It can then arm one failure or force one UNKNOWN sighting for that exact
        ref; once the script is consumed, the honest stateful behavior resumes.
    """

    calls: list[tuple[str, str]] = field(default_factory=list)
    capabilities: BackendCapabilities = field(
        default_factory=lambda: BackendCapabilities(
            backend_kind=BackendKind.IN_PROCESS, proves_empty=True
        )
    )
    launches: list[WorkerLaunchSpec] = field(default_factory=list)
    _containments: dict[str, _FakeContainment] = field(default_factory=dict)
    _failures: dict[tuple[str, str], Exception] = field(default_factory=dict)
    _forced_sightings: dict[str, list[Sighting]] = field(default_factory=dict)
    _ignores_stop: set[str] = field(default_factory=set)

    # ------------------------------------------------------------------ #
    # Scripting
    # ------------------------------------------------------------------ #

    def fail(self, method: str, containment_ref: str, error: Exception) -> None:
        """Arm one method of one containment to raise.

        Args:
            method: Backend operation to fail: ``create``, ``start``, ``stop`` or
                ``observe``.
            containment_ref: Exact physical Group handle this failure affects.
            error: Exception raised on that call, commonly ``BackendTimeout``.

        Returns:
            ``None`` after arming the requested failure.

        Example:
            ``backend.fail("observe", "containment-group-1",
            BackendTimeout("probe timed out"))`` makes the next observation of
            that Group fail without affecting any other Group.
        """
        self._failures[(method, containment_ref)] = error

    def clear_failure(self, method: str, containment_ref: str) -> None:
        """Disarm a previously armed failure.

        Args:
            method: Backend operation previously armed.
            containment_ref: Exact Group handle whose failure should be removed.

        Returns:
            ``None``; the pair is absent from the failure map afterward.

        Example:
            ``backend.clear_failure("observe", "containment-group-1")`` restores
            normal observations for that Group after a scripted probe failure.
        """
        self._failures.pop((method, containment_ref), None)

    def force_sightings(self, containment_ref: str, *sightings: Sighting) -> None:
        """Make the next observations of one containment return fixed answers.

            The sightings are consumed in order; once they run out, the honest
            behaviour resumes. This is how an ``UNKNOWN`` that must not release an
            execution position is expressed.

        Args:
            containment_ref: Exact Group handle to script.
            sightings: Ordered physical answers consumed by successive probes.

        Returns:
            ``None`` after appending the scripted sighting sequence.

        Example:
            Queueing one UNKNOWN sighting for ``"containment-group-1"`` makes the
            next observation inconclusive; the following observation resumes the
            fake's actual occupancy state.
        """
        self._forced_sightings.setdefault(containment_ref, []).extend(sightings)

    def ignore_stop(self, containment_ref: str) -> None:
        """Make a containment accept a stop call without actually vacating.

        Args:
            containment_ref: Group handle that should remain occupied after a
                stop call, modeling a Worker that has not exited yet.

        Returns:
            ``None`` after marking the ref to ignore stops.

        Example:
            If ``containment-group-1`` ignores a GRACEFUL stop, its next
            observation stays LIVE until the test calls :meth:`vacate`.
        """
        self._ignores_stop.add(containment_ref)

    def obey_stop(self, containment_ref: str) -> None:
        """Undo :meth:`ignore_stop`.

        Args:
            containment_ref: Group handle that should honor later stop calls again.

        Returns:
            ``None`` after removing the ignored-stop behavior.

        Example:
            After ``obey_stop("containment-group-1")``, the next stop call vacates
            that fake Group as normal.
        """
        self._ignores_stop.discard(containment_ref)

    def vacate(self, containment_ref: str, *, exit_code: int = 0, at_us: int = 0) -> None:
        """Make a containment become empty without a stop call.

            This is how a Worker that finished on its own is expressed.

        Args:
            containment_ref: Group handle to mark empty.
            exit_code: Simulated root-process status.
            at_us: Simulated instant root exit became observable.

        Returns:
            ``None`` after marking the fake containment unoccupied.

        Example:
            ``backend.vacate("containment-group-1", exit_code=0,
            at_us=12_000_000)`` makes the next observation report EMPTY with exit
            details.
        """
        state = self._containments.setdefault(containment_ref, _FakeContainment())
        state.occupied = False
        state.exit_code = exit_code
        state.exited_at_us = at_us

    def is_occupied(self, containment_ref: str) -> bool:
        """Report whether a containment currently holds a Worker.

        Args:
            containment_ref: Exact Group handle to inspect.

        Returns:
            True only while the fake state says a Worker occupies this ref.

        Example:
            After ``start`` for ``containment-group-1`` occupancy is true; after
            an obeyed stop or ``vacate`` it is false.
        """
        state = self._containments.get(containment_ref)
        return bool(state and state.occupied)

    def calls_to(self, method: str) -> tuple[str, ...]:
        """Return the containments one method was called on.

        Args:
            method: Backend operation, such as ``"start"`` or ``"observe"``.

        Returns:
            The containment references, in call order, with repeats.

        Example:
            After ``start`` for ``containment-group-1``,
            ``backend.calls_to("start")`` returns
            ``("containment-group-1",)``.
        """
        return tuple(ref for name, ref in self.calls if name == method)

    # ------------------------------------------------------------------ #
    # ContainmentBackend
    # ------------------------------------------------------------------ #

    def create(self, *, containment_ref: str, timeout_us: int) -> None:
        """Allocate one fake containment and record the physical call.

                Args:
                    containment_ref: Stable Group handle the Engine persisted before allocation.
                    timeout_us: Per-action bound; ignored because the fake operation is immediate.

                Raises:
                    BackendUnavailable: If this exact create operation was armed to fail.

                Returns:
                    None after marking the fake state created; no process is started until
                    ``start`` is called.

                Example:
                    After ``backend.create(containment_ref="containment-group-1", timeout_us=1_000_000)``,
                    observing that reference reports EMPTY with never-created proof replaced by
                    enumerated evidence because the fake now tracks the allocated Group."""
        self._record("create", containment_ref)
        self._containments.setdefault(containment_ref, _FakeContainment()).created = True

    def start(
        self, *, containment_ref: str, launch: WorkerLaunchSpec, timeout_us: int
    ) -> ObservationEvidence:
        """Start a Worker inside a containment.

        Args:
            containment_ref: Previously allocated fake Group handle.
            launch: Recorded for assertions; the fake does not execute a process.
            timeout_us: Ignored because the fake startup call is immediate.

        Returns:
            Evidence that the containment was enumerated and holds the Worker.

        Raises:
            BackendUnavailable: If this call was armed to fail.

        Example:
            Starting a claimed chapter Attempt returns enumerated whole-container
            evidence with ``detail="worker started"`` and records its launch spec.
        """
        self._record("start", containment_ref)
        self.launches.append(launch)
        state = self._containments.setdefault(containment_ref, _FakeContainment())
        state.started = True
        state.occupied = True
        return ObservationEvidence(
            kind=ObservationEvidenceKind.CONTAINMENT_ENUMERATED,
            containment_ref=containment_ref,
            scope="whole containment",
            detail="worker started",
        )

    def stop(
        self, *, containment_ref: str, desired_stop: DesiredStop, timeout_us: int
    ) -> None:
        """Deliver a stop intent to a containment.

        Args:
            containment_ref: Fake Group handle to stop.
            desired_stop: Persisted ``GRACEFUL`` or ``FORCE`` intent being delivered.
            timeout_us: Ignored because the fake stop call is immediate.

        Raises:
            BackendUnavailable: If this call was armed to fail.

        Returns:
            ``None``; an ignored stop leaves the Group LIVE, otherwise it becomes
            unoccupied for the next probe.

        Example:
            ``backend.stop(containment_ref="containment-group-1",
            desired_stop=DesiredStop.GRACEFUL, timeout_us=1_000_000)`` vacates an
            ordinary fake Group; ``ignore_stop`` keeps it occupied instead.
        """
        self._record("stop", containment_ref)
        state = self._containments.setdefault(containment_ref, _FakeContainment())
        if containment_ref in self._ignores_stop:
            return
        state.occupied = False
        if state.exit_code is None:
            state.exit_code = 1 if desired_stop is DesiredStop.FORCE else 0

    def observe(self, *, containment_ref: str, timeout_us: int) -> Sighting:
        """Look at a containment.

        Args:
            containment_ref: Fake Group handle to inspect.
            timeout_us: Ignored because the fake probe is immediate.

        Returns:
            A scripted sighting when one is queued, otherwise the honest one.

        Raises:
            BackendUnavailable: If this call was armed to fail.

        Example:
            An unknown ref returns EMPTY only with ``CONTAINMENT_NEVER_CREATED``;
            an occupied chapter Worker returns LIVE with enumeration evidence.
        """
        self._record("observe", containment_ref)
        queued = self._forced_sightings.get(containment_ref)
        if queued:
            return queued.pop(0)
        state = self._containments.get(containment_ref)
        if state is None:
            return Sighting(
                observation=Observation.EMPTY,
                evidence=ObservationEvidence(
                    kind=ObservationEvidenceKind.CONTAINMENT_NEVER_CREATED,
                    containment_ref=containment_ref,
                    scope="whole containment",
                    detail="no containment was ever allocated",
                ),
            )
        if state.occupied:
            return Sighting(
                observation=Observation.LIVE,
                evidence=ObservationEvidence(
                    kind=ObservationEvidenceKind.CONTAINMENT_ENUMERATED,
                    containment_ref=containment_ref,
                    scope="whole containment",
                    detail="worker present",
                ),
            )
        return Sighting(
            observation=Observation.EMPTY,
            evidence=ObservationEvidence(
                kind=ObservationEvidenceKind.CONTAINMENT_ENUMERATED,
                containment_ref=containment_ref,
                scope="whole containment",
                detail="containment holds no process",
            ),
            root_exit_code=state.exit_code,
            root_exited_at_us=state.exited_at_us,
        )

    def _record(self, method: str, containment_ref: str) -> None:
        """Log a call and raise if it was armed to fail.

        Args:
            method: Backend operation being recorded.
            containment_ref: Group handle named by the physical action.

        Raises:
            BackendUnavailable: Whatever was armed for this pair.

        Returns:
            ``None`` when the method/ref pair has no armed exception.

        Example:
            Each fake ``observe`` logs ``("observe", "containment-group-1")``
            before checking whether that exact pair has an armed failure.
        """
        self.calls.append((method, containment_ref))
        armed = self._failures.get((method, containment_ref))
        if armed is not None:
            raise armed
