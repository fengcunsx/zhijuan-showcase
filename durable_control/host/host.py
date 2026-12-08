"""The production host: one Engine, its Driver, a supervisor and a real backend.

Phase 5 assembled these parts only for its real-process tests. This module is
that assembly promoted to production (phase-6 pre-check C.3); the test host now
reuses it rather than the other way round.

A host runs in the process that uses it. Its Driver serves on one dedicated
thread and is the only thing that advances the Engine: callers never tick it,
they wait for a boundary (``durable_control.caller``). Several processes may
host the same database at once — the claim compare-and-swap, the Reaper fence
and the host identity were designed for exactly that — and every start uses a
fresh host identity, so a restarted process is a new host whose predecessor's
Groups are taken over by the replacement Reaper. Nothing here is persisted
beyond what the Engine's commands already persist; there is no single-instance
lock.

Closing is two-stage, as the Engine defines it: stop claiming (DRAINING), keep
serving until the Engine can durably prove it holds no unreaped Group and no
Reaper fence, then CLOSED. A host whose process exits without closing is
indistinguishable from a crashed one, which the design already handles.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from durable_control.adapters.registry import TrustedRegistry
from durable_control.engine.context import EngineLimits
from durable_control.engine.driver import Driver, ServeSummary, activity_wake_source
from durable_control.engine.engine import DurableEngine
from durable_control.engine.handshake import CommandWorkerHandshake
from durable_control.engine.report import CycleReport, HostState
from durable_control.engine.wake import ActivityWakeSource, ThreadStopSignal
from durable_control.errors import DurableControlError
from durable_control.launch import check_application_context
from durable_control.persistence.internals import NO_FAULTS
from durable_control.persistence.notifying import NotifyingDatabase
from durable_control.physical.backend import ProcessContainmentBackend
from durable_control.physical.platform import ContainmentPlatform
from durable_control.physical.selection import host_platform
from durable_control.physical.resources import WorkerLimits
from durable_control.ports import Clock, FaultPoints, SystemClock, UuidIdFactory
from durable_control.schema.bootstrap import require_installed
from durable_control.supervision.supervisor import LocalSupervisor

from durable_control.persistence.application import install_application_participants


class HostUnavailable(DurableControlError):
    """The production host is not able to serve application work.

Raised before start, while draining/closed, or after the Driver thread failed. A caller
must treat this as host lifecycle state, not as a failure of the novel-writing Run.

Example:
    After ``host.stop_claiming()``, a new chapter request calling ``host.require_serving()``
    raises HostUnavailable while the Driver continues cleanup for already claimed Runs.
    """


@dataclass(frozen=True, slots=True)
class DurableHostConfig:
    """Immutable dependencies and host-wide launch settings for one production host.

Args:
    database_path: Existing control database whose durable schema was installed by the
        composition root.
    registry: Trusted adapter registry used both for admission and worker bootstrap.
    registry_entry: Importable ``module:factory`` entry that child Workers use to rebuild
        the same registry.
    log_directory: Directory for per-Worker diagnostics.
    application_context_json: Canonical, non-secret JSON passed to every Worker factory.
    limits: Engine action, lease, recheck and backoff bounds.
    worker_limits: One configurable memory/process budget shared by all RunKinds;
        applied only to the Linux worker leaf or Windows Job before T2.
    after_cycle: Optional observer called by the Driver after each report.

Example:
    Production composition passes the installed workspace database, the same trusted
    registry and ``module:factory`` registry entry to DurableHostConfig so P5 and spawned
    Workers resolve the chapter Run against the same exact adapter version.
    """

    database_path: Path
    registry: TrustedRegistry
    registry_entry: str
    log_directory: Path
    application_context_json: str = "{}"
    limits: EngineLimits = field(default_factory=EngineLimits)
    worker_limits: WorkerLimits = field(default_factory=WorkerLimits)
    after_cycle: Callable[[CycleReport], None] | None = None

    def __post_init__(self) -> None:
        """Validate host settings before opening the database or starting a Worker.

Raises:
    ValueError: When registry_entry is empty.
    InvariantViolation: When application_context_json is not a canonical JSON object.

Returns:
    None when both configuration invariants hold.

Example:
    A config with a blank registry entry is rejected at construction, so no host thread
    or process is created.
        """
        if not self.registry_entry:
            raise ValueError("a production host needs a registry entry for its Workers")
        check_application_context(self.application_context_json)


class DurableHost:
    """Production composition of one Engine, its Driver, supervisor and process backend.

Closing first prevents new claims, keeps the Driver serving cleanup, and declares CLOSED
only after the Engine durably proves no unreaped Group or Reaper fence remains.

Example:
    The workspace service owns one DurableHost for its control database. A second process
    may host the same database with a fresh host identity; persisted fences coordinate the
    competing Engines.
    """

    def __init__(
        self,
        config: DurableHostConfig,
        *,
        clock: Clock | None = None,
        platform: ContainmentPlatform | None = None,
        host_instance_id: str | None = None,
        supervisor_faults: FaultPoints = NO_FAULTS,
        wake_before_register: Callable[[], None] | None = None,
    ) -> None:
        """Assemble shared host services; do not start the Driver thread yet.

Args:
    config: Validated database, adapter registry, worker entry and launch configuration.
    clock: Optional shared clock; defaults to the system clock used by Engine, supervisor
        and activity wake source.
    platform: Optional containment platform; defaults to host-platform selection.
    host_instance_id: Optional identity override for controlled tests or named replacement.
    supervisor_faults: Injected supervisor fault points, defaulting to no faults.
    wake_before_register: Optional race hook used to commit between snapshot and wake
        subscription in lost-wakeup tests.

Raises:
    SchemaVersionMismatch: Database is not installed at the current durable schema.
    HostUnavailable: The chosen platform cannot prove whole-containment emptiness.

Returns:
    None. Constructs database, wake source, supervisor, backend and Engine; serving starts
    only when ``start`` is called.

Example:
    In the production host test, construction with a backend lacking EMPTY proof raises
    HostUnavailable before ``start`` and no chapter Run can be claimed.
        """
        self.config = config
        self.host_instance_id = host_instance_id or f"host-{uuid.uuid4().hex}"
        self._clock = clock or SystemClock()
        self.database = NotifyingDatabase(config.database_path)
        install_application_participants(self.database, config.registry)
        require_installed(self.database)
        self.platform = platform or host_platform(limits=config.worker_limits)
        if not self.platform.capabilities.proves_empty:
            raise HostUnavailable(
                "production host requires an EMPTY-proving containment; configure "
                "DURABLE_CONTROL_CGROUP_ROOT on Linux"
            )
        self._changes = threading.Condition()
        self._change_count = 0
        self.wake: ActivityWakeSource = activity_wake_source(
            self.database, clock=self._clock, limits=config.limits,
            before_register=wake_before_register,
        )
        self.database.subscribe(self._changed)
        self.supervisor = LocalSupervisor(
            CommandWorkerHandshake(self.database),
            clock=self._clock,
            host_instance_id=self.host_instance_id,
            registry=config.registry,
            log_directory=config.log_directory,
            on_change=self._worker_event,
            faults=supervisor_faults,
        )
        self.backend = ProcessContainmentBackend(self.platform, self.supervisor)
        self.engine = DurableEngine(
            self.database,
            clock=self._clock,
            ids=UuidIdFactory(),
            backend=self.backend,
            signals=self.supervisor,
            supervisor=self.supervisor,
            adapters=config.registry,
            effect_targets=config.registry,
            registry_entry=config.registry_entry,
            application_context_json=config.application_context_json,
            host_instance_id=self.host_instance_id,
            limits=config.limits,
        )
        self._stop = ThreadStopSignal(self.wake)
        self._thread: threading.Thread | None = None
        self._failure: BaseException | None = None
        self._summary: ServeSummary | None = None

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        """Start the single Driver loop on a dedicated daemon thread.

Raises:
    HostUnavailable: This host object was already started.

Returns:
    None after the Driver thread is launched; its later exception is retained and surfaced
    through ``require_serving``.

Example:
    After ``host.start()``, the host thread ticks the Engine and a READY chapter Run may
    be admitted without the application caller advancing the Engine itself.
        """
        if self._thread is not None:
            raise HostUnavailable("the host was already started")
        driver = Driver(self.engine, self.wake, after_cycle=self.config.after_cycle)
        self._thread = threading.Thread(
            target=self._serve, args=(driver,), name=f"durable-{self.host_instance_id}", daemon=True
        )
        self._thread.start()

    def stop_claiming(self) -> None:
        """Enter DRAINING and wake the Driver so it observes the closed admission gate.

Returns:
    None. New Runs are not claimed, while stop/reap/settle and terminal publication keep
    running for existing work.

Example:
    Calling this after ``run-novel7-ch12`` starts prevents a queued chapter-13 Run from
    starting but still lets P3 stop and reap the chapter-12 Worker.
        """
        self.engine.stop_claiming()
        self.wake.publish_local()

    def close(self, *, timeout_s: float) -> bool:
        """Stop admission, wait for durable cleanup progress, and request Driver shutdown.

Args:
    timeout_s: Total monotonic-time budget for waiting on commit or Worker notifications.

Returns:
    True only when Engine.close has durably proved it can declare CLOSED; False when it
    remains DRAINING because an unreaped Group or Reaper fence is still present.

Example:
    If ``run-novel7-ch12`` has exited and P3 records EMPTY then reaps its Group before the
    deadline, ``close`` returns True. If observation remains UNKNOWN, it returns False and
    leaves the database state available for replacement-host recovery.
        """
        self.stop_claiming()
        deadline = time.monotonic() + timeout_s
        closed = self.engine.close()
        while not closed and self.serving:
            with self._changes:
                seen = self._change_count
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._changes.wait_for(lambda: self._change_count != seen, timeout=remaining)
            closed = self.engine.close()
        self._stop.stop()
        if self._thread is not None:
            self._thread.join(timeout=max(0.0, deadline - time.monotonic()) + 5.0)
        return closed

    @property
    def serving(self) -> bool:
        """Report whether the host's Driver thread is alive and Engine is not CLOSED.

Returns:
    True when a started Driver thread is alive and host state is not CLOSED; False before
    start, after thread exit, or after closure.

Example:
    After ``stop_claiming`` but while existing chapter work drains, ``host.serving`` remains
    True; it becomes False after the Driver exits or Engine closes.
        """
        thread = self._thread
        return (
            thread is not None
            and thread.is_alive()
            and self.engine.host_state is not HostState.CLOSED
        )

    def require_serving(self) -> None:
        """Require a live host that is still accepting new work.

Raises:
    HostUnavailable: Before start, during DRAINING/CLOSED, or when the Driver thread died;
        a stored Driver exception is chained as the cause.

Returns:
    None when the host is running and admission remains open.

Example:
    An HTTP chapter submission route calls this before creating a Run; after graceful drain
    begins it receives HostUnavailable rather than creating work that will not be claimed.
        """
        if self._failure is not None:
            raise HostUnavailable("the host's Driver thread failed") from self._failure
        if not self.serving or self.engine.host_state is HostState.DRAINING:
            raise HostUnavailable(f"the host is {self.engine.host_state}")

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _serve(self, driver: Driver) -> None:
        """Run the Driver loop and retain any thread failure for callers to observe.

Args:
    driver: Driver wired to this host's Engine and wake source.

Returns:
    None. A normal stop stores ServeSummary; any Driver exception is saved in ``_failure``
    and later chained by ``require_serving``.

Example:
    When the Driver encounters a database error that escapes its bounded recovery path,
    this thread stores that exception and ``require_serving`` reports the dead host.
        """
        try:
            self._summary = driver.serve(self._stop)
        except BaseException as error:  # noqa: BLE001 - surfaced through require_serving
            self._failure = error

    def _changed(self) -> None:
        """Notify close waiters that a database commit or Worker event advanced host work.

Returns:
    None after incrementing the guarded change counter and waking all current waiters.

Example:
    A P3 reap commit invokes the database listener; ``close`` wakes and rechecks whether
    that was the final Group needed to prove CLOSED.
        """
        with self._changes:
            self._change_count += 1
            self._changes.notify_all()

    def _worker_event(self) -> None:
        """Wake the Driver and host closer after a Worker message or process exit.

Returns:
    None. The local wake notification prompts another Engine tick, and the change counter
    releases any close waiter so it can re-evaluate durable quiescence.

Example:
    When the chapter-12 Worker exits, the supervisor callback publishes local activity;
    the Driver runs P3 to observe containment and ``close`` rechecks its drain condition.
        """
        self.wake.publish_local()
        self._changed()


__all__ = ["DurableHost", "DurableHostConfig", "HostUnavailable"]
