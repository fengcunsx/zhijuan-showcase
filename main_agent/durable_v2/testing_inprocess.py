"""An execution host whose Workers run on threads of the test process.

The v2 composition root takes any host that advances the Engine. Production
uses ``durable_control.host`` with real Worker processes, which rebuild their
registry by name and so cannot run a test's in-process closures (ruling Q18).
Behaviour tests that were written with closures — a fake Agent built by a
lambda — run on this host instead: the same Engine, the same commands, the same
Worker code (``bootstrap``, ``call_handler``, ``submit_outcome``), with the
registry object handed over directly and each execution on a thread.

What it does not prove — real processes, containment, crash recovery across a
process boundary — the end-to-end scenarios prove on the production host.

Test support only; nothing in production imports it.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from durable_control.adapters.registry import TrustedRegistry
from durable_control.engine.backends import InMemoryContainment
from durable_control.engine.context import EngineLimits
from durable_control.engine.driver import Driver, activity_wake_source
from durable_control.engine.engine import DurableEngine
from durable_control.engine.handshake import CommandWorkerHandshake
from durable_control.engine.report import HostState
from durable_control.engine.wake import ThreadStopSignal
from durable_control.errors import FenceRejected
from durable_control.host import HostUnavailable
from durable_control.launch import WorkerLaunchSpec
from durable_control.model.enums import DesiredStop
from durable_control.model.evidence import ObservationEvidence
from durable_control.persistence.notifying import NotifyingDatabase
from durable_control.ports import SystemClock, UuidIdFactory
from durable_control.schema.bootstrap import require_installed
from durable_control.worker.runtime import (
    Bootstrapped,
    HandlerRaised,
    adapter_ports,
    bootstrap,
    call_handler,
    submit_outcome,
)


@dataclass
class _ThreadBackend(InMemoryContainment):
    """In-memory containment whose Workers are threads, started after T2.

        A containment stays LIVE until its thread has finished, so EMPTY is only
        ever reported for an execution that really ended. A stop sets the thread's
        stop flag; it cannot kill a thread, so FORCE waits for it like GRACEFUL.

    Attributes:
        stops: Cooperative stop events keyed by the containment reference of
            each currently running Worker thread.

    Example:
        The supervisor records one event here after T2; a cancellation request
        sets only the event associated with that execution.
    """

    stops: dict[str, threading.Event] = field(default_factory=dict)

    def stop(self, *, containment_ref: str, desired_stop: DesiredStop, timeout_us: int) -> None:
        """Deliver a stop request to the execution's thread.

        Args:
            containment_ref: Live containment whose Worker thread receives the
                cooperative stop signal.
            desired_stop: Requested ``GRACEFUL`` or ``FORCE`` stop mode; this
                thread backend treats both as setting the same event.
            timeout_us: Backend stop bound; ignored because thread joining is
                performed during host release.

        Returns:
            ``None`` after setting the stop event for that containment, if one
            is currently registered.

        Example:
            Stopping the active ``containment-attempt-12`` sets the event the
            Worker uses to observe cancellation.
        """
        self.calls.append(("stop", containment_ref))
        flag = self.stops.get(containment_ref)
        if flag is not None:
            flag.set()


class _ThreadSupervisor:
    """Completes T2 at once, then runs the Worker on a thread.

    Args:
        host: Host that owns the in-process Engine, containment backend, and
            Worker thread list.

    Example:
        ``InProcessHost`` constructs this supervisor so its Engine can confirm
        T2 and then launch handlers on threads.
    """

    def __init__(self, host: "InProcessHost") -> None:
        """
        Initialize instance state and validate constructor inputs.

        Args:
            host: InProcessHost whose database and thread state this supervisor
            uses.

        Returns:
            ``None`` after binding the Worker handshake to the host database.

        Example:
            Each host instance gets its own supervisor and command handshake.
        """
        self._host = host
        self._handshake = CommandWorkerHandshake(host.database)

    def adopt(
        self,
        launch: WorkerLaunchSpec,
        evidence: ObservationEvidence,
        *,
        now_us: int,
        lease_expires_at_us: int,
    ) -> None:
        """Commit T2, then start the execution.

        Args:
            launch: Worker launch whose fence and containment are being adopted.
            evidence: Observation proving the Worker occupies that containment.
            now_us: Engine cycle time in microseconds.
            lease_expires_at_us: First heartbeat lease deadline in microseconds.

        Returns:
            ``None`` after recording the initial heartbeat, confirming readiness
            (T2), registering a stop flag, and starting the Worker thread.

        Example:
            The handler thread starts only after the handshake records matching
            occupation evidence for the claimed chapter Run's fence.
        """
        self._handshake.record_first_heartbeat(
            launch.fence, now_us=now_us, lease_expires_at_us=lease_expires_at_us
        )
        self._handshake.confirm_ready(
            launch.fence, evidence, now_us=now_us, lease_expires_at_us=lease_expires_at_us
        )
        flag = threading.Event()
        self._host.backend.stops[launch.containment_ref] = flag
        thread = threading.Thread(
            target=self._host._execute, args=(launch, flag), name=f"worker-{launch.fence.attempt_id}", daemon=True
        )
        self._host.threads.append(thread)
        thread.start()


class InProcessHost:
    """A serving host whose Workers are threads (an ``ExecutionHost``).

    Args:
        database_path: Existing SQLite database path with the durable schema
            installed, such as ``tmp_path / "control.sqlite3"``.
        registry: Trusted registry that in-process Workers call after T2.
        limits: Optional durable Engine limits; defaults to ``EngineLimits()``.

    Example:
        Tests use this host for closure-based Agent factories while preserving
        production bootstrap, handler, and outcome-submission code.
    """

    def __init__(self, database_path: Path, registry: TrustedRegistry, *, limits: EngineLimits | None = None) -> None:
        """
        Build and start the host.

        Args:
            database_path: Existing database containing the installed v2
            schema; ``require_installed`` refuses an uninitialized database.
            registry: Trusted registry with the Adapter closures executed by
            this host's Worker threads.
            limits: Optional Engine limits shared with its wake source.

        Returns:
            ``None`` after starting the Engine driver thread.

        Example:
            Construction fails before the driver starts if the existing control
            database lacks the durable schema.
        """
        self.registry = registry
        self._limits = limits or EngineLimits()
        self._clock = SystemClock()
        self.database = NotifyingDatabase(database_path)
        require_installed(self.database)
        self.backend = _ThreadBackend()
        self.threads: list[threading.Thread] = []
        self.engine = DurableEngine(
            self.database,
            clock=self._clock,
            ids=UuidIdFactory(),
            backend=self.backend,
            supervisor=_ThreadSupervisor(self),
            adapters=registry,
            effect_targets=registry,
            host_instance_id=f"in-process-{uuid.uuid4().hex}",
            limits=self._limits,
        )
        self.wake = activity_wake_source(self.database, clock=self._clock, limits=self._limits)
        self._stop = ThreadStopSignal(self.wake)
        self._failure: BaseException | None = None
        self._driver_thread = threading.Thread(target=self._serve, name="in-process-driver", daemon=True)
        self._driver_thread.start()

    @property
    def limits(self) -> EngineLimits:
        """The Engine limits.

        Returns:
            Engine limits object configured for the durable Engine and wake source.

        Example:
            ``compose_turn_coordinator`` reads ``host.limits`` when building the gateway.
        """
        return self._limits

    def require_serving(self) -> None:
        """Raise unless the Driver thread is serving.

        Raises:
            HostUnavailable: If it stopped or failed.

        Returns:
            ``None`` while the Driver is alive and the Engine is neither draining nor closed.

        Example:
            Gateway admission calls this precondition; a stopped Driver raises ``HostUnavailable``.
        """
        if self._failure is not None:
            raise HostUnavailable("the in-process Driver failed") from self._failure
        if not self._driver_thread.is_alive() or self.engine.host_state in (HostState.DRAINING, HostState.CLOSED):
            raise HostUnavailable(f"the in-process host is {self.engine.host_state}")

    def release(self, *, timeout_s: float) -> bool:
        """Stop serving and wait for the Worker threads.

        Args:
            timeout_s: Seconds to wait for the Driver and each Worker thread before checking which Workers remain alive.

        Returns:
            ``True`` if all Worker threads ended within the join bounds; otherwise ``False``. The Driver is also joined.

        Example:
            Test teardown calls ``host.release(timeout_s=30.0)`` to stop claims and join its driver and Worker threads.
        """
        self.engine.stop_claiming()
        self._stop.stop()
        self._driver_thread.join(timeout=timeout_s)
        for thread in self.threads:
            thread.join(timeout=timeout_s)
        return not any(thread.is_alive() for thread in self.threads)

    def _serve(self) -> None:
        """Run the internal ``serve`` step.

        Returns:
            ``None`` after the Driver stops; any failure is retained for ``require_serving`` to raise as ``HostUnavailable``.

        Example:
            The daemon driver thread runs ``Driver.serve`` until the host stop signal is set.
        """
        try:
            Driver(self.engine, self.wake).serve(self._stop)
        except BaseException as error:  # noqa: BLE001 - surfaced through require_serving
            self._failure = error

    def _execute(self, launch: WorkerLaunchSpec, flag: threading.Event) -> None:
        """Run one execution the way a Worker process would, then vacate.

        Args:
            launch: Worker launch spec passed through bootstrap for this attempt.
            flag: Cancellation event associated with the launch's containment.

        Returns:
            ``None`` after the worker seals bootstrap rejection, submits its outcome, or handles its failure exit; containment vacancy and local wake occur in ``finally``.

        Example:
            The thread uses production bootstrap/handler/submit functions and always vacates containment on exit.
        """
        exit_code = 0
        try:
            booted = bootstrap(launch, clock=self._clock, registry=self.registry)
            if not isinstance(booted, Bootstrapped):
                booted.port.seal_rejected(booted.reason, booted.detail)
                self.registry.note_rejection(launch.binding, booted.reason)
                return
            try:
                outcome = call_handler(booted, adapter_ports(booted, flag))
            except HandlerRaised:
                exit_code = 3
                return
            try:
                submit_outcome(booted, outcome)
            except FenceRejected:
                exit_code = 4
        except Exception:  # noqa: BLE001 - a crashed Worker exits without an outcome
            exit_code = 1
        finally:
            self.backend.vacate(launch.containment_ref, exit_code=exit_code, at_us=self._clock.now_us())
            self.wake.publish_local()


def in_process_turn_coordinator(
    store: Any,
    *,
    agent_factory: Any,
    service_router: Any = None,
    workspace_root: Path | None = None,
    **coordinator_options: Any,
) -> Any:
    """Build a v2 TurnCoordinator whose Worker handlers run on host threads.

    The durable schema is installed beside the Session schema. The application
    graph uses inert model providers, while the supplied MainAgent factory
    owns the test Agent implementation.

    Args:
        store: SessionStore whose database receives the durable schema and is
            shared with the in-process Engine.
        agent_factory: Factory consumed by ``MainAgentAttemptFactory`` to build
            the per-session/turn Agent for this fixture.
        service_router: Optional canonical service router for service Run tests;
            defaults to an empty router.
        workspace_root: Root used by Tool backends; defaults to the SessionStore
            database's parent directory.
        **coordinator_options: Legacy fixture keywords accepted for
            compatibility and discarded by this implementation.

    Returns:
        TurnCoordinator whose ``aclose`` stops its in-process host and Worker
        threads. It is also registered in ``_OPEN`` for test cleanup.

    Example:
        A test supplies its SessionStore and chapter Agent factory; the resulting
        coordinator advances Runs through the durable Engine while handlers run
        on threads. Extra keywords are accepted and currently discarded.
    """
    from durable_control.schema.bootstrap import install_durable_control_schema
    from main_agent.context_projection import SessionContextProjector
    from main_agent.domain_services import CanonicalServiceRouter
    from main_agent.durable_v2.assembly import build_assembly
    from main_agent.durable_v2.composition import build_registry, compose_turn_coordinator
    from main_agent.main_attempt import MainAgentAttemptFactory
    from main_agent.runtime_config import MainAgentRuntimeConfig, RuntimeProviders

    del coordinator_options

    def no_model(*_args: Any) -> Any:
        """Reject a model call in this closure-based fixture.

        Args:
            *_args: Arguments unexpectedly passed by a model gateway; this host
                supplies Agent instances directly.

        Returns:
            Never returns; raises ``AssertionError`` on every call.

        Example:
            The inert MainAgent and SubAgent gateways fail if code bypasses the
            injected Agent factory and requests model output.
        """
        raise AssertionError("the in-process fixture supplies its own Agents")

    root = workspace_root or Path(store.path).parent
    assembly = build_assembly(
        store,
        MainAgentRuntimeConfig(workspace_root=root, session_id="unused"),
        RuntimeProviders(turn_id=lambda: None, main_gateway=no_model, subagent_gateway=no_model),
    )
    assembly.attempt_factory = MainAgentAttemptFactory(
        store=store, agent_factory=agent_factory, context_projector=SessionContextProjector()
    )
    assembly.service_router = service_router or CanonicalServiceRouter()
    install_durable_control_schema(store.database, now_us=SystemClock().now_us())
    registry = build_registry(assembly, store.database)
    host = InProcessHost(Path(store.path), registry)
    coordinator = compose_turn_coordinator(assembly, host, registry=registry)
    _OPEN.append(coordinator)
    return coordinator


#: Coordinators built by :func:`in_process_turn_coordinator` and not yet closed.
_OPEN: list[Any] = []


class _HostCloser:
    """Adapt a directly built host to the asynchronous test cleanup list.

    Args:
        host: InProcessHost whose Driver and Worker threads should be released.

    Example:
        ``track_host`` wraps a bare host in this closer so teardown can release it alongside coordinators.
    """

    def __init__(self, host: InProcessHost) -> None:
        """
        Initialize instance state and validate constructor inputs.

        Args:
            host: Host retained until shared teardown invokes ``aclose``.

        Returns:
            ``None`` after retaining the host reference.

        Example:
            Teardown later releases the host with a 30-second join bound.
        """
        self._host = host

    async def aclose(self) -> None:
        """Release this host with a bounded wait for its Worker threads.

        Returns:
            ``None`` after calling the host's ``release(timeout_s=30.0)``.

        Example:
            Test cleanup awaits this method to stop claims and wait for the
            thread-backed Workers to exit.
        """
        self._host.release(timeout_s=30.0)


def track_host(host: InProcessHost) -> InProcessHost:
    """Register a host a test built directly, so it is closed after the test.

    Args:
        host: Directly constructed InProcessHost that must be included in test teardown.

    Returns:
        The identical host object, also added to ``_OPEN`` through a closer.

    Example:
        A fixture returns ``track_host(host)`` and relies on teardown to stop its Worker threads.
    """
    _OPEN.append(_HostCloser(host))
    return host


def close_in_process_runtimes() -> None:
    """Close every coordinator the fixture built (its host's threads end).

        A test harness calls this after each test, so no Driver thread outlives
        the test that started it.

    Returns:
        ``None`` after awaiting each registered closer; ``_OPEN`` is empty afterward.

    Example:
        ``result = close_in_process_runtimes()``
    """
    import asyncio

    while _OPEN:
        coordinator = _OPEN.pop()
        asyncio.run(coordinator.aclose())


__all__ = ["InProcessHost", "close_in_process_runtimes", "in_process_turn_coordinator", "track_host"]
