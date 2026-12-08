"""The local supervisor: spawns Workers, is the source of READY, opens the gate.

Precheck C.3. The supervisor owns one volatile channel per Worker. When a Worker
reports READY, the supervisor commits T2 (``worker_ready``) in its **own** short
transaction, and only after that commit succeeds does it send the gate. A
refused T2 is answered with ``abort``; the Worker then exits without calling its
Handler. P5 never waits for any of this.

It also turns what it notices about its own processes into
:class:`~durable_control.engine.signals.LocalSignal` values for P1: a Worker
whose process ended is reported with the identity it was started under, and P1
decides whether that identity is still current.

Nothing the supervisor holds in memory is needed for recovery. If it dies, a
Worker past the gate keeps its rights through the database (E16); a Worker
before the gate sees its channel close and exits; the Engine that replaces it
finds every obligation in SQLite and reopens each containment by its persisted
reference.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

from durable_control.adapters.registry import TrustedRegistry
from durable_control.engine.handshake import WorkerHandshake
from durable_control.engine.signals import LocalSignal
from durable_control.errors import DurableControlError
from durable_control.launch import WorkerLaunchSpec
from durable_control.model.enums import ObservationEvidenceKind
from durable_control.model.evidence import ObservationEvidence
from durable_control.model.rejection import RejectionReason
from durable_control.persistence.internals import NO_FAULTS
from durable_control.ports import Clock, FaultPoints
from durable_control.worker.protocol import FromWorker, Message, ToWorker, receive, send

#: Directory ``python -m durable_control.worker`` must run from.
_IMPORT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class _Channel:
    """One Worker process and what the supervisor knows about it.

    Attributes:
        launch: The immutable launch fence and adapter binding for this Worker;
            ``containment_ref`` selects its channel and log file.
        process: The child process whose stdout/stderr/stdin the supervisor owns.
        evidence: Whole-containment start evidence passed to ``worker_ready``.
        messages: Worker message kinds observed in wire order, such as
            ``["ready", "outcome"]``.
        gate_sent: Whether the gate write succeeded after T2 committed.
        exit_code: The child's exit status after stdout closes; ``None`` while
            the child has not yet been reaped by its reader thread.

    Example:
        A channel for ``containment-novel7-ch12`` starts with no observed
        messages, a closed gate, and no exit code. After READY has committed T2
        and the gate write succeeds, ``gate_sent`` becomes ``True``.
    """

    launch: WorkerLaunchSpec
    process: subprocess.Popen[str]
    evidence: ObservationEvidence
    messages: list[str] = field(default_factory=list)
    gate_sent: bool = False
    exit_code: int | None = None



def rejection_reason(body: str) -> RejectionReason:
    """Decode the reason carried by a Worker ``rejected`` message.

        A body that cannot be read is treated as the binding-scoped
        ``BINDING_UNRESOLVED``: that only makes this host stop admitting the
        binding, never start admitting something.

    Args:
        body: JSON body from ``Message(ToWorker.ABORT, "binding_unresolved")`` or a Worker
            rejection. The supported payload has a ``reason`` member, such as
            ``'{"reason":"binding_unresolved"}'``.

    Returns:
        The decoded ``RejectionReason``. Malformed JSON, missing keys, and
        unknown enum values conservatively become ``BINDING_UNRESOLVED`` so
        this host stops admitting that binding.

    Example:
        ``rejection_reason('{"reason":"binding_unresolved"}')`` returns
        ``RejectionReason.BINDING_UNRESOLVED``; ``rejection_reason('{}')``
        returns the same conservative fallback.
    """
    try:
        return RejectionReason(str(json.loads(body)["reason"]))
    except (ValueError, KeyError, TypeError):
        return RejectionReason.BINDING_UNRESOLVED

class LocalSupervisor:
    """Spawns and watches this host's Worker processes.

        Implements the Engine's ``LaunchSupervisor`` (``adopt``) and
        ``LocalSignalSource`` (``signals_for``), and the spawning half of the
        process backend (``spawn``, ``request_stop``).

    Args:
        handshake: Port that commits READY as T2 in its own transaction before
            the gate is written.
        clock: Persisted-time source used to timestamp T2 and observed exits.
        host_instance_id: Host identity attached to emitted ``LocalSignal``
            reads; another host id receives no signals.
        registry: Optional trusted registry notified when a Worker reports an
            adapter rejection.
        log_directory: Optional directory receiving one UTF-8 stderr log per
            containment; if omitted, stderr is discarded.
        on_change: Optional nonblocking wake callback invoked after each message
            and process exit.
        faults: Named fault port used at ``supervisor.commit_t2`` and
            ``supervisor.deliver_gate`` to model loss across the two boundaries.

    Example:
        In the P5 real-process acceptance flow, the host builds a supervisor
        with its SQLite-backed handshake, shared clock, ``host-novel7``, and a
        temporary log directory. A Worker is not allowed to run its Handler
        until this supervisor's READY transaction commits and its gate arrives.
    """

    def __init__(
        self,
        handshake: WorkerHandshake,
        *,
        clock: Clock,
        host_instance_id: str,
        registry: TrustedRegistry | None = None,
        log_directory: Path | None = None,
        on_change: Callable[[], None] | None = None,
        faults: FaultPoints = NO_FAULTS,
    ) -> None:
        """Prepare a supervisor with no Workers.

        Args:
            handshake: Commits T2 when READY is received. T2 is committed
                before the Worker receives permission to execute its Handler.
            clock: Shared time source for the handshake transaction and exit
                observations.
            host_instance_id: Identity used by ``signals_for`` to isolate this
                supervisor's volatile observations.
            registry: If present, records Worker adapter rejections in the
                host-local rejection set; it does not alter persisted Run state.
            log_directory: Optional directory for per-containment stderr files.
            on_change: Nonblocking notification callback for newly read message
                or exit; commonly wakes the host Driver.
            faults: Test seam with two meaningful points:
                ``supervisor.commit_t2`` drops the channel before the READY
                transaction, while ``supervisor.deliver_gate`` drops it after
                T2 committed but before the Handler gate reaches the Worker.

        Returns:
            ``None`` after storing the injected ports and initializing empty
            channel, signal, and reader-thread collections.

        Example:
            A P5 process host passes the same clock to its Engine and supervisor,
            then calls ``spawn`` for each admitted Worker. This constructor
            performs no database write and starts no process.
        """
        self._handshake = handshake
        self._clock = clock
        self._host = host_instance_id
        self._registry = registry
        self._logs = log_directory
        self._on_change = on_change
        self._faults = faults
        self._channels: dict[str, _Channel] = {}
        self._signals: list[LocalSignal] = []
        self._changed = threading.Condition()
        self._generation = 0
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------------------ #
    # Spawning (called by the process backend, outside any transaction)
    # ------------------------------------------------------------------ #

    def spawn(
        self,
        launch: WorkerLaunchSpec,
        *,
        contain: Callable[[int], None],
        evidence: ObservationEvidence,
    ) -> None:
        """Start a Worker, place it in its containment, then tell it what to run.

            The launch spec is sent only after ``contain`` succeeded, so a process
            that never made it into the containment never learns its fence.

        Args:
            launch: Serialized Worker invocation and persisted identity fence,
                including its containment reference and lease duration.
            contain: Synchronously adds the new pid to the OS containment before
                any launch credentials are sent to it.
            evidence: Whole-containment evidence supplied to the later READY/T2
                transaction.

        Raises:
            OSError: If stderr logging, process creation, or launch-message I/O
                fails. An error writing the launch message propagates after the
                process has entered the containment; T2 and the reader thread have
                not started.
            BaseException: Whatever ``contain`` raises; the newly created child
                is killed and waited before the exception is reraised.

        Returns:
            ``None`` after the process is contained, its launch message is sent,
            and a reader thread starts. No persistence transaction is held here.

        Example:
            In ``test_real_worker_runs_to_terminal_success``, the backend starts
            ``run-1`` with its claimed Attempt fence and a callback that assigns
            the child pid to the containment. This method sends the launch only
            after that assignment; the test later observes T2, SUCCESS, and a
            reaped Group.
        """
        stderr = self._stderr_for(launch)
        try:
            process = subprocess.Popen(  # noqa: S603 - fixed interpreter and module
                [sys.executable, "-m", "durable_control.worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr,
                cwd=_IMPORT_ROOT,
                env=_worker_environment(),
                text=True,
                encoding="utf-8",
                creationflags=_NEW_PROCESS_GROUP,
                start_new_session=os.name != "nt",
            )
        finally:
            # The child has its own copy; keeping ours would pin the file.
            if not isinstance(stderr, int):
                stderr.close()
        try:
            contain(process.pid)
        except BaseException:
            process.kill()
            process.wait()
            raise
        channel = _Channel(launch=launch, process=process, evidence=evidence)
        with self._changed:
            self._channels[launch.containment_ref] = channel
        assert process.stdin is not None
        send(process.stdin, Message(ToWorker.LAUNCH, launch.to_json()))
        reader = threading.Thread(
            target=self._read, args=(channel,), name=f"supervise-{launch.containment_ref}", daemon=True
        )
        self._threads.append(reader)
        reader.start()

    def request_stop(self, containment_ref: str) -> bool:
        """Ask a Worker to stop cooperatively.

        Args:
            containment_ref: Persisted containment handle from the launch spec,
                for example ``contain-novel7-ch12``.

        Returns:
            ``True`` only when STOP was written to a live child's stdin; ``False``
            for an unknown or exited channel, absent stdin, or an ``OSError``
            while writing. A non-``None`` but already closed stream can raise
            ``ValueError``; successful delivery requests cooperative stopping
            but does not prove that the process stopped.

        Raises:
            ValueError: If the channel retains a stdin object that was closed
                before this call.

        Example:
            In ``test_c07_unrelated_claims_progress_while_member_is_stuck``,
            graceful cancellation of ``stuck`` asks the backend to write STOP.
            If ``request_stop`` returns ``True``, only delivery is established;
            the Group remains unreaped while that Worker ignores the request.
        """
        channel = self._channels.get(containment_ref)
        if channel is None or channel.exit_code is not None or channel.process.stdin is None:
            return False
        try:
            send(channel.process.stdin, Message(ToWorker.STOP))
        except OSError:
            return False
        return True

    # ------------------------------------------------------------------ #
    # LaunchSupervisor / LocalSignalSource
    # ------------------------------------------------------------------ #

    def adopt(
        self,
        launch: WorkerLaunchSpec,
        evidence: ObservationEvidence,
        *,
        now_us: int,
        lease_expires_at_us: int,
    ) -> None:
        """Accept P5's hand-over. Nothing to do: T2 waits for the Worker's READY.

        Args:
            launch: Launch accepted by P5; retained by the backend, not acted on
                here because the process backend already called ``spawn``.
            evidence: Start evidence carried by the backend; this supervisor
                uses the channel's copy when READY arrives.
            now_us: P5's cycle instant, intentionally ignored; T2 uses fresh
                time at READY rather than the earlier admission time.
            lease_expires_at_us: P5's provisional lease end, intentionally
                ignored; READY commits a lease based on its own T2 instant.

        Returns:
            ``None``; adopting does not write T2 or send the gate. Those occur
            only after the child's READY message in ``_commit_t2_then_gate``.

        Example:
            P5 may hand off at ``now_us=2_000_000`` with a provisional lease end
            of ``32_000_000``. This method leaves both values unused; READY at
            ``2_400_000`` commits T2 and computes its lease from that instant.
        """
        del launch, evidence, now_us, lease_expires_at_us

    def signals_for(self, host_instance_id: str) -> tuple[LocalSignal, ...]:
        """Drain the exit signals noticed since the last call.

        Args:
            host_instance_id: Host asking P1 for local observations. It must
                equal the id passed to this supervisor's constructor.

        Returns:
            Tuple of locally observed Worker-exit signals, drained atomically
            for the owning host. A different host receives ``()``; P1 must still
            validate every signal against current database fences.

        Example:
            After ``host-novel7``'s Worker exits, its first matching read returns
            the captured ``LocalSignal`` and the next returns ``()``. A read as
            ``host-other`` returns ``()`` without draining the owner's queue.
        """
        if host_instance_id != self._host:
            return ()
        with self._changed:
            drained, self._signals = tuple(self._signals), []
        return drained

    # ------------------------------------------------------------------ #
    # Observation helpers for callers and tests
    # ------------------------------------------------------------------ #

    def wait_for(self, predicate: Callable[[], bool], *, timeout_s: float) -> bool:
        """Wait until something the supervisor noticed makes ``predicate`` true.

        Args:
            predicate: Condition over supervisor-observed state, e.g. whether
                ``messages_of("contain-novel7-ch12")`` contains ``"ready"``.
            timeout_s: Maximum seconds to wait before returning even if no
                message or exit notification arrives.

        Returns:
            ``True`` if the predicate became true while holding the condition;
            otherwise ``False`` when the timeout elapsed.

        Raises:
            Exception: If ``predicate`` raises; the exception propagates to the
                caller instead of being treated as a false condition.

        Example:
            Waiting for ``"ready"`` returns ``True`` when READY arrives and the
            reader notifies the condition; a 0.5-second timeout with no message
            returns ``False``.
        """
        with self._changed:
            return self._changed.wait_for(predicate, timeout=timeout_s)

    @property
    def generation(self) -> int:
        """Return a counter that advances on every message and exit.

        Returns:
            Monotonic in-memory notification generation; it increases once for
            each received message and once for each observed process exit.

        Example:
            If READY and then exit were observed, ``generation`` advanced by two;
            callers can pass the old value to ``wait_for_change`` to avoid a
            lost wakeup.
        """
        with self._changed:
            return self._generation

    def wait_for_change(self, since: int, *, timeout_s: float) -> bool:
        """Wait until something new was noticed after ``since``.

        Args:
            since: Previously observed generation number, typically captured
                before inspecting messages or exit state.
            timeout_s: Maximum seconds to block for a generation change.

        Returns:
            ``True`` when the generation differs from ``since``; ``False`` on
            timeout. The counter is volatile and is not a recovery cursor.

        Example:
            A host captures ``before = supervisor.generation``, checks its
            pending state, then waits for ``before``; a concurrently observed
            READY or exit wakes it immediately.
        """
        with self._changed:
            return self._changed.wait_for(lambda: self._generation != since, timeout=timeout_s)

    def messages_of(self, containment_ref: str) -> tuple[str, ...]:
        """Return the message kinds a Worker sent, in order.

        Args:
            containment_ref: Containment handle identifying one channel, such
                as ``contain-novel7-ch12``.

        Returns:
            Tuple of protocol message kinds in read order, or ``()`` when that
            containment is unknown. This is observer state, not persisted Run
            history.

        Example:
            After the successful ``run-1`` Worker handshake and completion,
            ``messages_of(containment_ref)`` returns the received kinds in wire
            order, such as ``("ready", "done")``; before any message it returns
            ``()``.
        """
        channel = self._channels.get(containment_ref)
        return () if channel is None else tuple(channel.messages)

    def gate_delivered(self, containment_ref: str) -> bool:
        """Report whether a Worker was sent the Handler gate.

        Args:
            containment_ref: Containment handle whose launch channel is queried.

        Returns:
            ``True`` only if T2 committed and the supervisor successfully wrote
            the gate. An unknown handle or failed/lost gate write is ``False``.

        Example:
            The real-process ``_gated(host, "run-1")`` helper reads this flag:
            it becomes true only after ``worker_ready`` commits T2 and the GATE
            line is written. In the E06 gate-loss case T2 is committed but this
            flag stays false.
        """
        channel = self._channels.get(containment_ref)
        return channel is not None and channel.gate_sent

    def exit_code_of(self, containment_ref: str) -> int | None:
        """Return a Worker's exit code once it has exited.

        Args:
            containment_ref: Containment handle whose process exit is queried.

        Returns:
            Recorded process exit code, ``None`` for an unknown handle or a
            process whose reader has not yet observed its exit.

        Example:
            For a process that exits with code ``0``, the method returns ``0``;
            before the reader observes exit it returns ``None``.
        """
        channel = self._channels.get(containment_ref)
        return None if channel is None else channel.exit_code

    def containments(self) -> tuple[str, ...]:
        """Return every containment this supervisor started a Worker in.

        Returns:
            Tuple of containment references in Worker start order, including
            channels whose processes have already exited.

        Example:
            Starting the chapter exporter and then the summary worker yields
            ``("contain-novel7-ch12", "contain-novel7-summary")``.
        """
        with self._changed:
            return tuple(self._channels)

    def abandon(self) -> None:
        """Drop every channel as a crashed supervisor would, without killing anyone.

            Closing the pipes is what a Worker observes when its supervisor dies:
            before the gate it exits, after the gate it carries on.

        Returns:
            ``None`` after closing each available stdin pipe. It deliberately
            does not kill the Workers: pre-gate Workers observe EOF and exit,
            while post-gate Workers retain their database-authorized rights.

        Example:
            If the supervisor is abandoned after T2 but before GATE, as modeled
            by ``test_e06_t2_committed_gate_lost_counts_as_possibly_executed``,
            the prepared Worker sees EOF and exits without invoking its Handler.
        """
        for channel in list(self._channels.values()):
            for stream in (channel.process.stdin,):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    # ------------------------------------------------------------------ #
    # Implementation
    # ------------------------------------------------------------------ #

    def _read(self, channel: _Channel) -> None:
        """Serve one Worker's channel until it closes, then report the exit.

        Args:
            channel: The channel whose stdout is read until EOF. Its launch
                identity is copied into a local exit signal after ``wait``.

        Returns:
            ``None`` after recording the exit code, queuing a ``LocalSignal``,
            advancing the notification generation, and waking waiters. A read
            or framing ``OSError``/``ValueError`` is treated as channel closure.

        Example:
            When a Worker exits, its reader appends an exit signal carrying the
            launch Attempt/Run/Worker/lease fence; P1 later decides whether that
            fence is still current.
        """
        stdout = channel.process.stdout
        assert stdout is not None
        while True:
            try:
                message = receive(stdout)
            except (OSError, ValueError):
                message = None
            if message is None:
                break
            self._handle(channel, message)
        code = channel.process.wait()
        with self._changed:
            channel.exit_code = code
            self._signals.append(self._exit_signal(channel, code))
            self._generation += 1
            self._changed.notify_all()
        self._notify()

    def _handle(self, channel: _Channel, message: Message) -> None:
        """React to one message from a Worker.

        Args:
            channel: Channel that produced the message.
            message: Decoded protocol message; READY commits T2 then opens the
                gate, while REJECTED is recorded in the optional host registry.

        Returns:
            ``None`` after recording the message kind, incrementing generation,
            notifying waiters, and invoking the wake hook.

        Example:
            In the E06 ``run-1`` test, the Worker sends READY and T2 commits; a
            fault at gate delivery closes stdin, so the attempt has
            ``started_at_us`` but ``gate_delivered`` remains false and the
            Handler's effect marker is absent.
        """
        if message.kind == FromWorker.READY:
            self._commit_t2_then_gate(channel)
        elif message.kind == FromWorker.REJECTED and self._registry is not None:
            self._registry.note_rejection(channel.launch.binding, rejection_reason(message.body))
        with self._changed:
            channel.messages.append(message.kind)
            self._generation += 1
            self._changed.notify_all()
        self._notify()

    def _commit_t2_then_gate(self, channel: _Channel) -> None:
        """Commit T2; send the gate only after the commit succeeded.

        Args:
            channel: Channel whose Worker has reported READY and whose captured
                launch fence/evidence are submitted to ``WorkerHandshake``.

        Returns:
            ``None``. A refused handshake sends ABORT and never sends GATE; a
            committed T2 may still be followed by channel loss before GATE.

        Example:
            In ``test_e06_t2_committed_gate_lost_counts_as_possibly_executed``,
            READY for ``run-1`` commits ``started_at_us`` and the lease from the
            supervisor's current clock. The armed ``supervisor.deliver_gate``
            fault then closes stdin, so no GATE reaches the Worker.

        Raises:
            Exception: Exceptions from the clock or handshake other than
                ``DurableControlError`` propagate from the reader thread.

        Notes:
            ``DurableControlError`` means T2 was refused; this method sends
            ABORT and returns without sending GATE.
        """
        launch = channel.launch
        now = self._clock.now_us()
        stdin = channel.process.stdin
        if not self._survives("supervisor.commit_t2", channel):
            return
        try:
            self._handshake.confirm_ready(
                launch.fence,
                channel.evidence,
                now_us=now,
                lease_expires_at_us=now + launch.lease_us,
            )
        except DurableControlError as refusal:
            _send_quietly(stdin, Message(ToWorker.ABORT, f"{refusal}"))
            return
        if not self._survives("supervisor.deliver_gate", channel):
            return
        channel.gate_sent = _send_quietly(stdin, Message(ToWorker.GATE))

    def _survives(self, point: str, channel: _Channel) -> bool:
        """Pass a named fault point, or behave as if the supervisor died there.

        Args:
            point: Named boundary, currently ``supervisor.commit_t2`` or
                ``supervisor.deliver_gate``.
            channel: Channel whose stdin is closed when the armed fault models
                supervisor death.

        Returns:
            ``True`` when no fault fired; ``False`` after closing stdin at the
            selected boundary. It does not kill the child process.

        Example:
            The E06 test arms ``supervisor.deliver_gate``; this check closes the
            ``run-1`` channel and returns ``False`` after T2 committed, leaving
            the Worker without GATE and its Handler uncalled.
        """
        try:
            self._faults.check(point)
        except Exception:  # noqa: BLE001 - any armed failure means "crashed here"
            stdin = channel.process.stdin
            if stdin is not None:
                try:
                    stdin.close()
                except OSError:
                    pass
            return False
        return True

    def _exit_signal(self, channel: _Channel, code: int) -> LocalSignal:
        """Describe an ended Worker process for P1.

        Args:
            channel: Exited channel whose original identity fence is copied.
            code: Process exit status supplied by ``Popen.wait``.

        Returns:
            ``LocalSignal`` reporting root exit and the launch's Group, Attempt,
            Run, Worker, lease epoch, and containment reference. Exit alone is
            not a business outcome and cannot seal the Attempt.

        Example:
            Exit code ``7`` for a Worker launched under ``attempt-2`` produces a
            signal naming ``attempt-2`` and code ``7``; P1 rejects it if that
            Attempt is no longer current.
        """
        fence = channel.launch.fence
        return LocalSignal(
            execution_group_id=channel.launch.execution_group_id,
            attempt_id=fence.attempt_id,
            run_id=fence.run_id,
            worker_id=fence.worker_id,
            lease_epoch=fence.lease_epoch,
            slot_generation=0,
            containment_ref=channel.launch.containment_ref,
            root_exited=True,
            root_exit_code=code,
            root_exited_at_us=self._clock.now_us(),
        )

    def _notify(self) -> None:
        """Call the change hook, if any.

        Returns:
            ``None`` after invoking the optional wake hook. Exceptions from that
            hook propagate to its caller.

        Example:
            A host may install ``wake_driver`` as the hook; every received
            protocol message then wakes the Driver to refresh volatile facts.
        """
        if self._on_change is not None:
            self._on_change()

    def _stderr_for(self, launch: WorkerLaunchSpec) -> IO[str] | int:
        """Return where a Worker's diagnostics go.

        Args:
            launch: Launch spec whose containment reference names the log file.

        Returns:
            Open UTF-8 stderr file for the containment when logging is enabled;
            otherwise ``subprocess.DEVNULL`` (an integer file descriptor).

        Raises:
            OSError: If the configured log directory cannot be created or the
                per-containment log file cannot be opened.

        Example:
            With logs disabled, a Worker writes to ``DEVNULL``; with logs enabled
            and containment ``contain-novel7-ch12``, stderr is opened at
            ``<log_directory>/contain-novel7-ch12.log``.
        """
        if self._logs is None:
            return subprocess.DEVNULL
        self._logs.mkdir(parents=True, exist_ok=True)
        return open(  # noqa: SIM115 - the child process owns the handle
            self._logs / f"{launch.containment_ref}.log", "w", encoding="utf-8"
        )


def start_evidence(containment_ref: str) -> ObservationEvidence:
    """Return the evidence T2 records for a freshly contained Worker.

    Args:
        containment_ref: OS containment reference established before the
            Worker receives its launch spec, e.g. ``contain-novel7-ch12``.

    Returns:
        Evidence that the entire referenced containment was enumerated before
        launch, with kind ``CONTAINMENT_ENUMERATED`` and scope
        ``"whole containment"``.

    Example:
        ``start_evidence("contain-novel7-ch12")`` returns evidence bound to
        that exact reference; the READY/T2 command persists it with the fence.
    """
    return ObservationEvidence(
        kind=ObservationEvidenceKind.CONTAINMENT_ENUMERATED,
        containment_ref=containment_ref,
        scope="whole containment",
        detail="worker placed in containment before it was launched",
    )


def _send_quietly(stream: IO[str] | None, message: Message) -> bool:
    """Send a message, tolerating a Worker that has already gone.

    Args:
        stream: Child stdin, or ``None`` when the process channel is already
            closed.
        message: Protocol message, such as ``Message(ToWorker.ABORT,
            "binding_unresolved")`` after READY is refused.

    Returns:
        ``True`` if ``send`` wrote the framed message; ``False`` for absent
        stdin or a broken/closed stream (``OSError`` or ``ValueError``).

    Example:
        Sending GATE to a closed Worker stdin returns ``False`` without
        propagating the broken-pipe error to the reader thread.
    """
    if stream is None:
        return False
    try:
        send(stream, message)
    except (OSError, ValueError):
        return False
    return True


def _worker_environment() -> dict[str, str]:
    """Return the environment a Worker starts with.

        The control database location is never in it: the Worker learns it from
        the launch spec on stdin, so processes it starts do not inherit it
        (precheck C.8).

    Returns:
        Copy of the host process environment with ``PYTHONDONTWRITEBYTECODE=1``.
        The durable-control database location is intentionally omitted; the
        Worker receives it through its launch message so child processes do not
        inherit that capability.

    Example:
        If the host environment contains ``PYTHONDONTWRITEBYTECODE=0``, the
        returned Worker environment overrides it to ``"1"`` and does not add a
        control-database path.
    """
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


#: Detaches a Worker from the supervisor's console group on Windows, so a
#: console interrupt aimed at the host does not reach it. Elsewhere the Worker is
#: started in a new session instead, which the process-group platform relies on.
_NEW_PROCESS_GROUP: int = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
