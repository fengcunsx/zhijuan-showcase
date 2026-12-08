"""A host with real Worker processes, for the slice 5.2 acceptance tests.

Everything is production code except the registry, which holds only the
scripted test Adapter. The clock is the system clock in every process — the
Engine, the supervisor and each Worker judge the same leases — so these tests
avoid persisted deadlines and are driven by explicit events instead: a Worker's
message or exit wakes :meth:`ProcessHost.tick_until`, which is bounded.
"""

from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from control_plane.database import ControlDatabase
from durable_control.adapters.registry import TrustedRegistry
from durable_control.engine.context import EngineLimits
from durable_control.engine.engine import DurableEngine
from durable_control.engine.report import CycleReport
from durable_control.host.host import DurableHost, DurableHostConfig
from durable_control.model.enums import RunKind
from durable_control.persistence import commands
from durable_control.persistence.internals import NO_FAULTS
from durable_control.physical.backend import ProcessContainmentBackend
from durable_control.physical.platform import ContainmentPlatform, PlatformError
from durable_control.physical.resources import WorkerLimits
from durable_control.ports import FaultPoints, SystemClock
from durable_control.supervision.supervisor import LocalSupervisor
from durable_control.testing import RunPlan, Scenario, new_control_database
from durable_control.testing_adapters import SCRIPTED_REGISTRY_ENTRY, scripted_registry


@dataclass
class ProcessHost:
    """Production DurableHost wiring used by real-process integration tests.

    Attributes:
        scenario: Read/write facade for the same control database as the host; tests use it to admit and inspect the chapter export Run.
        registry: Trusted registry used by host admission and Worker bootstrap so both resolve the persisted adapter binding.
        supervisor: Local process supervisor that starts Workers and reports their messages and exits.
        backend: Process containment backend used by Engine cleanup.
        engine: Durable Engine advanced explicitly by ``tick_until`` in these tests.
        platform: OS operations used to terminate, inspect, and release test-owned process groups.

    Example:
        ``new_process_host(Path("tests/tmp/novel7-export"))`` creates the real process boundary. After the test admits ``run-novel7-ch12-export``, ``tick_until`` returns the ordered cycle reports through its terminalization.
    """

    scenario: Scenario
    registry: TrustedRegistry
    supervisor: LocalSupervisor
    backend: ProcessContainmentBackend
    engine: DurableEngine
    platform: ContainmentPlatform

    def create(
        self, run_id: str, script: str, *, adapter_id: str = "scripted", **fields: object
    ) -> None:
        """Create a scripted Run with this host's trusted registry binding.

        Args:
            run_id: Durable task identity, for example ``"run-novel7-ch12-export"``.
            script: Scripted Worker behavior; ``"succeed"`` reports success, while ``"stubborn"`` keeps a Worker alive for teardown coverage.
            adapter_id: Registered Tool identity; use ``"scripted"`` for the replay-safe fixture or ``"scripted-unsafe"`` for unsafe-effect policy coverage.
            **fields: JSON-serializable script inputs and ``RunPlan`` fields. For the export fixture, ``marker="novel7/ch12.md"`` and ``plan_session_id="session-1"`` are concrete inputs.

        Returns:
            ``None`` after the Run creation command commits. This does not claim
            an execution slot; a later Engine cycle must claim it before a
            Worker starts.

        Example:
            ``host.create("run-novel7-ch12-export", "succeed", plan_session_id="session-1")`` persists a TOOL Run whose serialized script input is ``{"script": "succeed"}``; the host's next admission cycle can then claim it.
        """
        body: dict[str, object] = {"script": script}
        plan_fields = {k[5:]: v for k, v in fields.items() if k.startswith("plan_")}
        body.update({k: v for k, v in fields.items() if not k.startswith("plan_")})
        request = self.scenario.create_request(
            RunPlan(run_id=run_id, input_json=json.dumps(body, sort_keys=True), **plan_fields)  # type: ignore[arg-type]
        )
        binding = self.registry.bind(RunKind.TOOL, adapter_id, "1")
        commands.open_create_run(
            self.scenario.database,
            dataclasses.replace(request, binding=binding),
            now_us=self.scenario.clock.now_us(),
        )

    def create_bound(
        self,
        run_id: str,
        *,
        kind: RunKind,
        adapter_id: str,
        adapter_version: str,
        input_json: str,
        authorization_ref: str,
        **plan: Any,
    ) -> None:
        """Create a Run using an exact registered adapter binding.

        Args:
            run_id: Durable task identity, such as ``"run-novel7-ch12-export"``.
            kind: Work category; the real process fixture uses ``RunKind.TOOL``.
            adapter_id: Registered adapter ID, such as ``"scripted"``.
            adapter_version: Registered adapter version, ``"1"`` for the scripted fixture.
            input_json: Canonical Worker input, for example ``'{"script":"succeed"}'``.
            authorization_ref: Admission authorization recorded with the Run, such as ``"grant-novel7-ch12-export"``.
            **plan: Additional ``RunPlan`` fields, such as ``session_id="session-1"`` and ``idempotency_key="export:ch.00012:v1"``.

        Returns:
            ``None`` after persisting the Run with the requested registry binding and authorization; it does not launch a Worker.

        Example:
            Calling ``host.create_bound("run-novel7-ch12-export", kind=RunKind.TOOL, adapter_id="scripted", adapter_version="1", input_json='{"script":"succeed"}', authorization_ref="grant-novel7-ch12-export", session_id="session-1", idempotency_key="export:ch.00012:v1")`` stores an export Run that the host's later Engine cycle may claim.
        """
        request = self.scenario.create_request(
            RunPlan(run_id=run_id, kind=kind, input_json=input_json, **plan)
        )
        commands.open_create_run(
            self.scenario.database,
            dataclasses.replace(
                request,
                binding=self.registry.bind(kind, adapter_id, adapter_version),
                authorization_ref=authorization_ref,
            ),
            now_us=self.scenario.clock.now_us(),
        )

    def shutdown(self) -> None:
        """Stop Workers and release test-owned containments during teardown.

        ``ProcessHost`` does not start the ``DurableHost`` background Driver;
        tests advance its Engine through ``tick_until``. Call this after those
        cycles have stopped. Production ``DurableHost.close`` retains DRAINING
        when it cannot prove a Group empty, so a successor can continue cleanup.

        Returns:
            ``None`` after cleanup finishes. A containment is released only when
            ``member_count`` returns zero; a ``None`` count causes no release
            call, and a failed probe propagates instead of being assumed empty.

        Raises:
            AssertionError: If a containment still has members after the cleanup
                deadline.
            PlatformError: If a membership probe or proven-empty release fails;
                termination-request errors are followed by the probe and do not
                alone establish failure.

        Example:
            After ``tick_until`` has finished and no Engine loop can admit work,
            ``host.shutdown()`` requests termination for known containments,
            waits for Worker exits, then releases only containments whose member
            count is zero.
        """
        cleanup_test_containments(
            self.scenario.database, self.platform, self.supervisor,
        )

    def tick_until(
        self, predicate: Callable[[], bool], *, timeout_s: float = 60.0
    ) -> list[CycleReport]:
        """Run Engine cycles until a persisted-state predicate holds or the timeout expires.

        Between cycles the host waits for Worker messages or exits, bounded so Engine-owned immediate work is picked up without an arbitrary sleep.

        Args:
            predicate: Zero-argument check over persisted test state; for example, the chapter export Run reaching ``RunStage.TERMINAL``.
            timeout_s: Maximum wait in seconds; the normal scripted process fixture uses ``10.0``.

        Returns:
            Cycle reports in execution order, including the report that first observes the predicate as true.

        Raises:
            AssertionError: If the predicate remains false through the timeout.

        Example:
            ``reports = host.tick_until(lambda: host.scenario.run("run-novel7-ch12-export").stage.value == "TERMINAL", timeout_s=10.0)`` returns reports through the cycle that terminalizes the real chapter export Worker.
        """
        reports: list[CycleReport] = []
        deadline = time.monotonic() + timeout_s
        while True:
            seen = self.supervisor.generation
            reports.append(self.engine.tick())
            if predicate():
                return reports
            if time.monotonic() > deadline:
                raise AssertionError(
                    f"condition did not hold within {timeout_s}s; last disposition "
                    f"{reports[-1].disposition}"
                )
            self.supervisor.wait_for_change(seen, timeout_s=0.2)


def cleanup_test_containments(
    database: ControlDatabase,
    platform: ContainmentPlatform,
    supervisor: LocalSupervisor,
) -> None:
    """Request termination for test containments and release only zero-member resources.

    The caller first stops any Driver or Engine loop that could admit work during
    teardown. This helper is test-only; production hosts retain DRAINING if
    cleanup cannot prove emptiness.

    Args:
        database: ControlDatabase containing the test's execution Groups, typically ``host.scenario.database``.
        platform: ContainmentPlatform used to terminate and inspect those Worker process groups, typically ``host.platform``.
        supervisor: LocalSupervisor that owns the spawned Worker processes, typically ``host.supervisor``.

    Raises:
        AssertionError: If a containment still has members after the supervisor's
            bounded exit wait and the following shared 30-second member-count
            polling deadline.
        PlatformError: If a membership-count probe or a release of a zero-member
            containment fails. A termination request failure is ignored here
            because the later membership probe determines whether release is safe.

    Returns:
        ``None`` after the supervisor has waited up to 30 seconds for Worker
        exit notifications and known containments have been checked. Only a zero
        member count releases a containment; a ``None`` count makes no release
        call, and
        a positive count after the subsequent 30-second polling deadline raises
        ``AssertionError``.

    Example:
        After the test's ``tick_until`` loop has finished,
        ``cleanup_test_containments(host.scenario.database, host.platform, host.supervisor)``
        requests termination for remaining Workers and releases only resources
        whose ``member_count`` is zero.
    """
    scenario = Scenario(database, SystemClock())  # type: ignore[arg-type]
    persisted = tuple(
        str(row["containment_ref"])
        for row in scenario.snapshot()["durable_execution_groups"]
    )
    containments = tuple(dict.fromkeys((*supervisor.containments(), *persisted)))
    for containment in containments:
        try:
            platform.terminate(containment)
        except PlatformError:
            # The subsequent membership check still requires actual EMPTY proof.
            pass
    supervisor.wait_for(
        lambda: all(
            supervisor.exit_code_of(ref) is not None
            for ref in supervisor.containments()
        ),
        timeout_s=30,
    )
    deadline = time.monotonic() + 30
    for containment in containments:
        members = platform.member_count(containment)
        while members not in (None, 0) and time.monotonic() < deadline:
            time.sleep(0.02)
            members = platform.member_count(containment)
        if members == 0:
            platform.release(containment)
        elif members is not None:
            raise AssertionError(f"test containment {containment!r} still has {members} members")


def new_process_host(directory: Path, **options: Any) -> ProcessHost:
    """Build a real-process host over a fresh control database.

    Args:
        directory: Test directory for ``control.sqlite`` and Worker logs, such as ``Path("tests/tmp/novel7-export")``.
        **options: Host settings forwarded to ``attach_process_host``, for example ``host_instance_id="host-novel7-test"`` and ``lease_us=30_000_000``.

    Returns:
        ``ProcessHost`` wrapping a production ``DurableHost`` and a fresh database with its default session available for Run admission.

    Example:
        ``host = new_process_host(Path("tests/tmp/novel7-export"), host_instance_id="host-novel7-test")`` creates the host; ``host.create("run-novel7-ch12-export", "succeed")`` then admits the chapter export Run for a real Worker process.
    """
    database = new_control_database(directory, now_us=SystemClock().now_us())
    return attach_process_host(database.path, directory, **options)


def attach_process_host(
    database_path: Path,
    directory: Path,
    *,
    host_instance_id: str = "host-1",
    lease_us: int = 30_000_000,
    startup_us: int = 10_000_000,
    registry: TrustedRegistry | None = None,
    registry_entry: str = SCRIPTED_REGISTRY_ENTRY,
    supervisor_faults: FaultPoints = NO_FAULTS,
    worker_limits: WorkerLimits = WorkerLimits(),
    application_context_json: str = "{}",
) -> ProcessHost:
    """Build an unstarted real-process host over an existing control database.

    The caller advances this host cycle by cycle; it does not start a background
    Driver. This supports restart tests where a replacement host recovers the
    persisted Run and its exact Adapter binding from the original database.

    Args:
        database_path: Existing ``control.sqlite`` file, usually from ``new_process_host``.
        directory: Directory used for replacement-host Worker logs, such as
            ``Path("tests/tmp/novel7-export")``; the supervisor creates its log
            subdirectory when it opens a Worker log.
        host_instance_id: New host identity for ownership, such as ``"host-novel7-replacement"``.
        lease_us: Worker lease duration in microseconds; ``30_000_000`` is the real-process fixture's 30-second lease.
        startup_us: T2 startup handshake window in microseconds; the fixture uses ``10_000_000``.
        registry: Trusted adapter registry; ``None`` selects ``scripted_registry``.
            Pass the matching remote or custom registry when the existing Run's
            persisted binding came from one.
        registry_entry: Child Worker bootstrap registry entry; the scripted fixture uses ``SCRIPTED_REGISTRY_ENTRY``.
        supervisor_faults: Optional named failure injector; ``NO_FAULTS`` runs the ordinary chapter export case.

    Returns:
        ``ProcessHost`` connected to the existing database, with no Driver thread started; the caller drives it with ``tick_until``.

    Example:
        Create a chapter export Run on ``original``, then call ``attach_process_host(original.scenario.database.path, Path("tests/tmp/novel7-export"), host_instance_id="host-novel7-replacement")``. The replacement observes that same persisted Run instead of creating a new database or duplicating admission.
    """
    clock = SystemClock()
    trusted = registry or scripted_registry()
    host = DurableHost(
        DurableHostConfig(
            database_path=database_path,
            registry=trusted,
            registry_entry=registry_entry,
            log_directory=directory / "worker-logs",
            limits=EngineLimits(lease_us=lease_us, startup_us=startup_us),
            worker_limits=worker_limits,
            application_context_json=application_context_json,
        ),
        clock=clock,
        host_instance_id=host_instance_id,
        supervisor_faults=supervisor_faults,
    )
    return ProcessHost(
        scenario=Scenario(host.database, clock),  # type: ignore[arg-type]
        registry=trusted,
        supervisor=host.supervisor,
        backend=host.backend,
        engine=host.engine,
        platform=host.platform,
    )
