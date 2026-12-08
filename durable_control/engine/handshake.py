"""The startup handshake, behind a port so that it can be withheld.

Core model section 16.4 is explicit that a Worker's READY, heartbeats and outcome
are persisted by the source's own narrow transaction and are not forwarded
through the tick: the Engine is not a volatile inbox. This port exists for one
narrower purpose — P5 has to be able to complete T2 after it started something —
and its production implementation is one call to ``worker_ready``. It holds no
SQL, keeps no state, and is therefore not a second write path.

What it buys is a seam. A fake can accept the handshake, refuse it, or delay it
past the startup deadline, which is how the "startup timeout wins and a late
READY is refused forever" race is written without timing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from control_plane.database import ControlDatabase
from durable_control.launch import WorkerLaunchSpec
from durable_control.model.evidence import ObservationEvidence
from durable_control.persistence import commands
from durable_control.persistence.internals import WorkerFence


@runtime_checkable
class WorkerHandshake(Protocol):
    """Completion of T2 for an execution P5 has just started.

    Example:
        P5 hands a started chapter Worker and its launch evidence to this port;
        the implementation commits ``worker_ready`` under the Worker fence
        before opening its Handler gate.
    """

    def confirm_ready(
        self,
        fence: WorkerFence,
        evidence: ObservationEvidence,
        *,
        now_us: int,
        lease_expires_at_us: int,
    ) -> bool:
        """Record that a started Worker is ready to accept Handler work.

        Args:
            fence: Run, Attempt, execution Group, Worker and lease identity returned by the committed claim.
            evidence: Backend evidence that the Worker is in the Group named by that fence.
            now_us: Caller-supplied instant used by the handshake command.
            lease_expires_at_us: Expiry requested by the Worker's first heartbeat.

        Returns:
            ``True`` when T2 committed; ``False`` when an implementation deliberately
            withheld READY and left the Attempt CLAIMED for startup-timeout handling.

        Raises:
            FenceRejected: If the fence is stale, including READY arriving after the
                current Attempt has already been sealed.

        Example:
            P5 passes the newly claimed chapter export fence and placement proof; a
            completed handshake means ``worker_ready`` committed before the Handler gate.
            A timed-out fence is rejected instead of reopening the sealed Attempt."""
        ...


class CommandWorkerHandshake:
    """The production handshake: one call to ``worker_ready``, nothing else.

    Args:
        database: Control database whose normal connection/transaction policy
            the ``worker_ready`` command uses.

    Example:
        ``CommandWorkerHandshake(database)`` provides the production synchronous
        T2 path used when an implementation completes READY inline.
    """

    __slots__ = ("_database",)

    def __init__(self, database: ControlDatabase) -> None:
        """Bind the handshake to a control database.

        Args:
            database: Control database passed to the unit-of-work handshake command.

        Returns:
            ``None`` after retaining the database dependency.

        Example:
            The P5 composition root injects the same control database used by the
            Engine and worker command ports.
        """
        self._database = database

    def record_first_heartbeat(
        self, fence: WorkerFence, *, now_us: int, lease_expires_at_us: int
    ) -> None:
        """Persist the simulated Worker's first heartbeat under its own fence.

        Args:
            fence: Current Worker fence from the claim.
            now_us: Simulated heartbeat instant in persisted UTC microseconds.
            lease_expires_at_us: Expiry the simulated Worker requests.

        Returns:
            ``None`` after the heartbeat transaction commits; fence failures
            propagate from ``open_heartbeat_attempt``.

        Example:
            The scripted handshake records this first heartbeat before it calls
            ``worker_ready``; both writes carry the same claimed fence.
        """
        commands.open_heartbeat_attempt(
            self._database, fence, now_us=now_us,
            lease_expires_at_us=lease_expires_at_us,
        )

    def confirm_ready(
        self,
        fence: WorkerFence,
        evidence: ObservationEvidence,
        *,
        now_us: int,
        lease_expires_at_us: int,
    ) -> bool:
        """Commit T2 through the worker-ready unit-of-work command.

        Args:
            fence: Exact execution identity created by P5.
            evidence: Physical evidence that the Worker occupies the claimed Group.
            now_us: Shared persisted instant for heartbeat/READY ordering.
            lease_expires_at_us: Lease expiry requested by the first heartbeat.

        Returns:
            ``True`` after ``open_worker_ready`` commits; this adapter never withholds
            the handshake.

        Raises:
            FenceRejected: If the execution fence is no longer current.
            PreconditionFailed: If the Attempt or Group state refuses T2.

        Example:
            The production supervisor passes its launch fence and containment evidence;
            only after the command commits does it send GATE to let the chapter Handler run."""
        commands.open_worker_ready(
            self._database,
            fence,
            evidence,
            now_us=now_us,
            lease_expires_at_us=lease_expires_at_us,
        )
        return True


@dataclass
class ScriptedWorkerHandshake:
    """A handshake a test can withhold, for the startup-timeout races.

    Attributes:
        confirmed: Fences whose first heartbeat and READY transaction completed.
        withheld: Fences deliberately left CLAIMED until startup deadline logic
            decides their fate.

    Example:
        A startup-timeout test calls ``withhold_for("run-1")``; P5 records that
        fence in ``withheld`` and returns without opening the Handler gate. After
        ``speak_for("run-1")``, later starts complete T2 through ``inner``.
    """

    inner: CommandWorkerHandshake
    confirmed: list[WorkerFence] = field(default_factory=list)
    withheld: list[WorkerFence] = field(default_factory=list)
    _silent_runs: set[str] = field(default_factory=set)

    def withhold_for(self, run_id: str) -> None:
        """Never complete the handshake for one Run's executions.

        Args:
            run_id: Logical Run whose starts should not complete T2 until
                :meth:`speak_for` removes it.

        Returns:
            ``None`` after adding the Run id to the silent set.

        Example:
            ``handshake.withhold_for("run-1")`` makes every attempt for that Run
            miss READY, allowing the Engine to exercise startup-timeout sealing.
        """
        self._silent_runs.add(run_id)

    def speak_for(self, run_id: str) -> None:
        """Undo :meth:`withhold_for`.

        Args:
            run_id: Logical Run whose future starts should complete T2 again.

        Returns:
            ``None`` after removing the Run id from the silent set.

        Example:
            After ``handshake.speak_for("run-1")``, later attempts for that Run
            forward their first heartbeat and READY evidence to ``inner``.
        """
        self._silent_runs.discard(run_id)

    def confirm_ready(
        self,
        fence: WorkerFence,
        evidence: ObservationEvidence,
        *,
        now_us: int,
        lease_expires_at_us: int,
    ) -> bool:
        """Complete T2 unless this Run is configured to remain silent.

        Args:
            fence: Exact Run/Attempt/Group/Worker/lease identity P5 just started.
            evidence: Backend proof that the Worker occupies the claimed Group.
            now_us: Persisted instant used by heartbeat and READY commands.
            lease_expires_at_us: Requested lease expiry for the first heartbeat.

        Returns:
            ``False`` after recording a silent fence in ``withheld``; otherwise
            ``True`` after the inner adapter commits first heartbeat and T2 and records
            the fence in ``confirmed``.

        Raises:
            FenceRejected: Propagated when the inner command refuses the stale fence.

        Example:
            With ``run-1`` withheld, P5 leaves its Attempt CLAIMED and the engine can
            seal startup timeout. After ``speak_for("run-1")``, its next start records
            the heartbeat and READY fence in ``confirmed``."""
        if fence.run_id in self._silent_runs:
            self.withheld.append(fence)
            return False
        self.inner.record_first_heartbeat(
            fence, now_us=now_us, lease_expires_at_us=lease_expires_at_us
        )
        self.inner.confirm_ready(
            fence,
            evidence,
            now_us=now_us,
            lease_expires_at_us=lease_expires_at_us,
        )
        self.confirmed.append(fence)
        return True


@runtime_checkable
class LaunchSupervisor(Protocol):
    """Who watches a Worker once P5 has started it (precheck C.3).

        The local supervisor is the *source* of READY: it receives the Worker's
        READY over its own channel, completes T2 by calling ``worker_ready`` in its
        own short transaction, and only after that commit opens the Handler gate.
        P5 hands a started execution over and returns at once — it never waits for
        READY, so a cycle is not held by the slowest Worker, and a READY that never
        arrives is the startup deadline's business in P2.

    Example:
        P5 adopts a successfully started chapter Worker and returns; the
        supervisor independently receives READY, commits T2 and opens the gate.
    """

    def adopt(
        self,
        launch: WorkerLaunchSpec,
        evidence: ObservationEvidence,
        *,
        now_us: int,
        lease_expires_at_us: int,
    ) -> None:
        """Take over a Worker P5 has just started.

        Args:
            launch: Exact Worker launch spec produced from the committed claim.
            evidence: Backend proof of the launch's containment placement.
            now_us: Shared persisted-clock instant from the launching cycle.
            lease_expires_at_us: Lease boundary expected for the Worker's first
                heartbeat.

        Raises:
            DurableControlError: Only from an implementation that completes T2
            synchronously; a real supervisor reports failures through its
            own channel, never back into P5.

        Returns:
            ``None`` after handing off ownership; production READY arrives on the
            supervisor channel rather than synchronously from P5.

        Example:
            Once adopted, P5 does not wait for this Worker; if READY never arrives,
            P2 seals it at startup deadline and any late fence is rejected.
        """
        ...


class InlineReadySupervisor:
    """A supervisor whose Worker is READY the instant it is started.

        For hosts whose backend starts no real process — the in-memory backend of
        the phase 3-4 acceptance suite — there is no channel for READY to arrive on,
        so T2 is completed here, synchronously, through the handshake port. That is
        the behaviour those tests were written against, and the handshake remains
        the seam a test withholds to drive the startup-timeout races.

    Args:
        handshake: Port that commits the simulated Worker's heartbeat and T2.

    Example:
        The phase 3-4 in-memory acceptance harness injects
        ``InlineReadySupervisor(CommandWorkerHandshake(database))`` because no
        real process channel exists to deliver READY.
    """

    __slots__ = ("_handshake",)

    def __init__(self, handshake: WorkerHandshake) -> None:
        """Bind the supervisor to a handshake.

        Args:
            handshake: Port used to complete T2 for the just-started Worker.

        Returns:
            ``None`` after storing the handshake port.

        Example:
            The in-memory Engine is given a command-backed handshake using the
            same control database as the claim.
        """
        self._handshake = handshake

    def adopt(
        self,
        launch: WorkerLaunchSpec,
        evidence: ObservationEvidence,
        *,
        now_us: int,
        lease_expires_at_us: int,
    ) -> None:
        """Complete T2 at once.

        Args:
            launch: Claim-derived launch spec carrying the Worker fence.
            evidence: Proof the Worker was placed in its Group.
            now_us: Persisted instant used to record T2.
            lease_expires_at_us: Expiry carried by the initial heartbeat.

        Raises:
            FenceRejected: Propagated from the handshake.
            PreconditionFailed: Propagated from the handshake.

        Returns:
            ``None`` after the injected handshake commits; fence or state
            precondition failures propagate.

        Example:
            ``adopt`` extracts ``launch.fence``, confirms it with the evidence,
            and does not retain a second execution identity of its own.
        """
        self._handshake.confirm_ready(
            launch.fence,
            evidence,
            now_us=now_us,
            lease_expires_at_us=lease_expires_at_us,
        )
