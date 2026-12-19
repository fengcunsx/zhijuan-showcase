"""The Worker process: bootstrap, READY, the Handler gate, one execution, exit.

Control flow (core model 14.5, precheck C.1/C.3/C.5):

1. Wait for the launch spec on stdin. Nothing happens before it arrives — the
   supervisor sends it only after placing this process in its containment, so a
   process that never receives it never learns a fence.
2. Verify membership of the named containment; hold it (Windows: keep a Job
   handle, so a replacement Reaper can reopen it by name after the supervisor
   dies).
3. **Bootstrap** — rebuild the trusted registry, commit the first fenced
   heartbeat, resolve the exact binding, build the execution context and run
   ``prepare``. Only control-plane writes and local process resources are
   touched; this is the "startup" path of ruling Q5.4, precondition 2.
4. Send READY and wait. The supervisor commits T2 and only then sends the gate
   (precondition 1). A lost channel before the gate means exit without calling
   the Handler; the Attempt is then either still CLAIMED (startup deadline) or
   RUNNING — and a RUNNING execution that vanished counts as possibly executed.
5. After the gate the channel no longer matters: heartbeats and the outcome go
   straight to the database (E16). A Handler exception or an unknown native
   result is **not** sealed here; the Worker exits and the system seals
   ``WORKER_EXITED_WITHOUT_OUTCOME`` (ruling Q13, §17.6).
"""

from __future__ import annotations

import asyncio
import enum
import inspect
import sys
import threading
import traceback
from dataclasses import dataclass
from typing import IO, Any

from control_plane.database import ControlDatabase
from durable_control.adapters.contract import (
    AdapterPorts,
    AdapterRejected,
    Cancelled,
    CheckpointResumption,
    ExecutionContext,
    Failed,
    NormalizedOutcome,
    RemoteCancelResult,
    RemoteStopControl,
    Succeeded,
    Suspended,
    UnknownNativeResult,
)
from durable_control.adapters.registry import (
    AdapterRegistration,
    AdapterUnavailable,
    TrustedRegistry,
    load_registry,
)
from durable_control.errors import DurableControlError, FenceRejected
from durable_control.launch import WorkerLaunchSpec
from durable_control.model.enums import RunKind
from durable_control.model.evidence import ResolutionEvidence, canonical_json
from durable_control.model.rejection import RejectionReason
from durable_control.physical.platform import ContainmentPlatform
from durable_control.ports import Clock, ContextAppender, JournalPublisher, CheckpointPublisher
from durable_control.worker.ports import WorkerCommandPort, WorkerIdentity
from durable_control.worker.protocol import FromWorker, Message, ToWorker, receive, send

import time
from durable_control.adapters.contract import RemoteStopState
from durable_control.adapters.timed_call import timed_adapter_call
from durable_control.ports import InternalCheckpointPublisher, CheckpointPublicationDeferred
from durable_control.ports import InternalCheckpointPublisher


class WorkerExit(enum.IntEnum):
    """Diagnostic process exit codes; durable facts remain in the control database.

    Members distinguish launch, containment, bootstrap, gate, Handler, result,
    lease and success outcomes. The supervisor still reads the protocol and
    control-plane state; the exit code is a process-level summary.

    Example:
        A completed chapter Worker returns ``WorkerExit.OK`` (numeric status 0);
        a process outside its named containment returns
        ``WorkerExit.NOT_CONTAINED`` (numeric status 11).
    """

    OK = 0
    NO_LAUNCH = 10
    NOT_CONTAINED = 11
    BOOTSTRAP_FAILED = 12
    ABORTED = 13
    GATE_LOST = 14
    HANDLER_RAISED = 15
    UNKNOWN_RESULT = 16
    LEASE_LOST = 17


@dataclass(frozen=True, slots=True)
class Bootstrapped:
    """A Worker ready to send READY.

    Attributes:
        port: Fenced command port tied to the launched Attempt and exact binding.
        registration: The exact Adapter version resolved by the launch's binding.
        context: Immutable input, checkpoint and authorization basis read from
            the persisted Run and Attempt.
        prepared: Adapter-specific prepared value produced before READY.

    Example:
        After a chapter-12 Worker passes binding and checkpoint checks,
        ``Bootstrapped`` carries the port and prepared input that the Worker
        later gives to ``execute`` after the supervisor opens the gate.
    """

    port: WorkerCommandPort
    registration: AdapterRegistration
    context: ExecutionContext
    prepared: Any


@dataclass(frozen=True, slots=True)
class Rejected:
    """A Worker that refused the execution before the gate.

    Attributes:
        port: Fenced command port used to seal the pre-Handler refusal.
        reason: Typed refusal category; its scope controls whether the host
            stops admitting this Adapter binding or only this Run.
        detail: Diagnostic returned to the supervisor with the rejection.

    Example:
        A Worker that cannot resolve the saved chapter extractor digest returns
        ``Rejected`` with ``CAPABILITY_DIGEST_MISMATCH`` and seals it before
        sending the REJECTED message.
    """

    port: WorkerCommandPort
    reason: RejectionReason
    detail: str

    def message_body(self) -> str:
        """Return the ``rejected`` message body the supervisor routes on.

        Returns:
            Canonical JSON object containing the string ``reason`` and the
            human-readable ``detail`` for the supervisor's rejection path.

        Example:
            A digest mismatch becomes ``{"reason":"CAPABILITY_DIGEST_MISMATCH",
            "detail":"saved chapter binding no longer matches"}`` in the
            REJECTED protocol message.
        """
        return canonical_json({"reason": str(self.reason), "detail": self.detail})


def bootstrap(
    spec: WorkerLaunchSpec, *, clock: Clock, registry: TrustedRegistry | None = None
) -> Bootstrapped | Rejected:
    """Everything a Worker does between the launch spec and READY.

    Args:
        spec: Persisted launch identity, binding, database path and checkpoint
            coordinates supplied by the supervisor.
        clock: Source of heartbeat and command timestamps.
        registry: Optional prebuilt registry for an in-process test Worker; a
            subprocess rebuilds it from ``spec.registry_entry`` and its context.

    Returns:
        ``Bootstrapped`` after binding, context and checkpoint validation, or
        ``Rejected`` with a typed reason that the Worker must seal before READY.

    Raises:
        RegistrationRefused: If the registry entry cannot be rebuilt.
        FenceRejected: If the first heartbeat is refused.

    Example:
        A chapter-12 launch with a matching registry returns ``Bootstrapped``;
        if the Worker registry has a different capability digest it returns
        ``Rejected`` and never invokes the Handler.
    """
    registry = registry or load_registry(spec.registry_entry, spec.application_context())
    port = WorkerCommandPort(
        ControlDatabase(spec.database_path),
        WorkerIdentity(fence=spec.fence, binding=spec.binding),
        clock=clock,
        registry=registry,
    )
    port.heartbeat(spec.lease_us)
    try:
        registration = registry.resolve(spec.binding)
        context = port.execution_context()
        prepared = registration.adapter.prepare(context)
        _validate_checkpoint(registration.adapter, context, port)
    except AdapterUnavailable as error:
        return Rejected(port=port, reason=error.reason, detail=f"{error}")
    except AdapterRejected as error:
        return Rejected(port=port, reason=error.reason, detail=error.detail)
    return Bootstrapped(port=port, registration=registration, context=context, prepared=prepared)


def _validate_checkpoint(adapter: Any, context: ExecutionContext, port: WorkerCommandPort) -> None:
    """Check, before the gate, that a resumed Run's checkpoint is its own.

    An Adapter that resumes exactly from a checkpoint is asked to validate the
    accepted checkpoint body here, as part of the second check, so a mismatch
    is a Run-scoped refusal with zero Handler calls (AD04) rather than an
    exception inside ``execute``.

    Args:
        adapter: Resolved Adapter, optionally implementing exact checkpoint
            resumption.
        context: Execution basis whose accepted checkpoint reference is checked.
        port: Fenced port used to read the immutable checkpoint body.

    Returns:
        None.

    Raises:
        AdapterRejected: ``CHECKPOINT_MISMATCH`` from the Adapter.

    Example:
        A chapter Run with no checkpoint needs no validation; with a saved
        checkpoint, a resuming Adapter validates that exact result body before
        the Worker sends READY.
    """
    if context.checkpoint_ref is None or not isinstance(adapter, CheckpointResumption):
        return
    adapter.validate_checkpoint(context, port.read_result(context.checkpoint_ref))


def run_worker(
    inbound: IO[str],
    outbound: IO[str],
    *,
    platform_for: Any,
    clock: Clock,
) -> WorkerExit:
    """Run one Worker from launch to exit.

    Args:
        inbound: Supervisor-to-Worker JSON-lines channel carrying LAUNCH, GATE
            and STOP messages.
        outbound: Worker-to-supervisor JSON-lines channel; Handler output never
            shares this protocol stream.
        platform_for: Resolver for the containment platform named by the launch.
        clock: Source of durable Worker heartbeat timestamps.

    Returns:
        Typed Worker exit reason, such as ``OK`` after an outcome was submitted
        or ``NOT_CONTAINED`` when the process is outside the named boundary.

    Example:
        If the supervisor's LAUNCH names a containment that does not contain
        this process, the Worker returns ``WorkerExit.NOT_CONTAINED`` without
        bootstrapping the Adapter.
    """
    message = receive(inbound)
    if message is None or message.kind != ToWorker.LAUNCH:
        return WorkerExit.NO_LAUNCH
    spec = WorkerLaunchSpec.from_json(message.body)
    platform: ContainmentPlatform = platform_for(spec.backend_kind)
    if not platform.contains_current_process(spec.containment_ref):
        return WorkerExit.NOT_CONTAINED
    hold = platform.hold(spec.containment_ref)
    try:
        return _run_contained(spec, inbound, outbound, clock=clock)
    finally:
        hold.release()


def _run_contained(
    spec: WorkerLaunchSpec, inbound: IO[str], outbound: IO[str], *, clock: Clock
) -> WorkerExit:
    """Bootstrap, handshake, execute and submit, inside the containment.

    Args:
        spec: Launch identity and immutable Adapter binding for this Worker.
        inbound: Supervisor channel used to await the gate after READY.
        outbound: Channel carrying READY, rejection and completion messages.
        clock: Source of heartbeat and command timestamps.

    Returns:
        Typed exit reason for bootstrap refusal, lost gate, aborted protocol,
        Handler result submission or success.

    Example:
        A binding refusal is sealed and reported as REJECTED, then this helper
        returns ``WorkerExit.OK`` without waiting for a GATE or running execute.
    """
    try:
        booted = bootstrap(spec, clock=clock)
    except DurableControlError:
        traceback.print_exc(file=sys.stderr)
        return WorkerExit.BOOTSTRAP_FAILED
    if isinstance(booted, Rejected):
        booted.port.seal_rejected(booted.reason, booted.detail)
        send(outbound, Message(FromWorker.REJECTED, booted.message_body()))
        return WorkerExit.OK
    send(outbound, Message(FromWorker.READY))
    answer = receive(inbound)
    if answer is None:
        return WorkerExit.GATE_LOST
    if answer.kind != ToWorker.GATE:
        return WorkerExit.ABORTED
    return _execute_after_gate(spec, booted, inbound, outbound)


def _execute_after_gate(
    spec: WorkerLaunchSpec, booted: Bootstrapped, inbound: IO[str], outbound: IO[str]
) -> WorkerExit:
    """Run the Handler under heartbeats and submit its normalized outcome.

    Args:
        spec: Launch lease and containment data used to heartbeat and stop.
        booted: Validated Adapter and fenced port returned by ``bootstrap``.
        inbound: Supervisor channel listened to for stop requests after GATE.
        outbound: Channel used for the final DONE message.

    Returns:
        Typed exit reason; lease loss or Handler/normalization failure prevents
        the Worker from submitting a success outcome.

    Example:
        When the Handler completes after heartbeats and its fenced seal is
        accepted, the Worker sends DONE and returns ``WorkerExit.OK``.
    """
    stop = threading.Event()
    lease_lost = threading.Event()
    finished = threading.Event()
    _listen_for_stop(inbound, stop)
    heartbeat = threading.Thread(
        target=_keep_lease,
        args=(booted.port, spec.lease_us, stop, lease_lost, finished),
        name="worker-heartbeat",
        daemon=True,
    )
    heartbeat.start()
    try:
        outcome = call_handler(booted, adapter_ports(booted, stop))
    except HandlerRaised:
        return WorkerExit.HANDLER_RAISED
    except UnknownNativeResult:
        traceback.print_exc(file=sys.stderr)
        return WorkerExit.UNKNOWN_RESULT
    finally:
        finished.set()
        heartbeat.join()
    if lease_lost.is_set():
        return WorkerExit.LEASE_LOST
    try:
        submit_outcome(booted, outcome)
    except FenceRejected:
        return WorkerExit.LEASE_LOST
    send(outbound, Message(FromWorker.DONE, type(outcome).__name__))
    return WorkerExit.OK


class HandlerRaised(Exception):
    """The Handler raised; the Worker exits without an outcome.

    Example:
        When a chapter extraction Handler throws during ``execute``, the Worker
        exits with ``HANDLER_RAISED`` and does not submit an outcome.
    """


def call_handler(booted: Bootstrapped, ports: AdapterPorts) -> NormalizedOutcome:
    """Execute and normalize.

    Args:
        booted: Validated Adapter, prepared input, immutable context and fenced
            command port returned by bootstrap.
        ports: Restricted capabilities given to this Adapter's ``execute``.

    Returns:
        One member of the closed normalized outcome union, such as ``Succeeded``
        with the Adapter's result body.

    Raises:
        HandlerRaised: If ``execute`` raised.
        UnknownNativeResult: If ``normalize`` refused the native result.

    Example:
        A chapter extraction Adapter returning its native success is normalized
        to ``Succeeded``; a raised Handler becomes ``HandlerRaised`` instead.
    """
    adapter = booted.registration.adapter
    try:
        native = adapter.execute(booted.prepared, ports)
        if inspect.isawaitable(native):
            native = asyncio.run(_await(native))
    except Exception as error:  # noqa: BLE001 - any Handler exception is the same fact
        traceback.print_exc(file=sys.stderr)
        raise HandlerRaised() from error
    return adapter.normalize(native)


async def _await(awaitable: Any) -> Any:
    """Await an awaitable inside a fresh event loop.

    Args:
        awaitable: Awaitable returned by a synchronous call to an async
            Adapter's ``execute`` method.

    Returns:
        The value produced by the awaitable; ``Any`` because Adapter-specific
        native results are normalized by the Adapter afterward.

    Example:
        If ``execute`` returns a coroutine that produces the extraction result,
        this helper awaits it and returns that native result to ``normalize``.
    """
    return await awaitable


def submit_outcome(booted: Bootstrapped, outcome: NormalizedOutcome) -> None:
    """Submit a normalized outcome through its matching fenced command.

    A suspension joins the Adapter's continuation store to the suspension
    transaction. For cancellation with a remote side, the Worker requests stop,
    queries within the remaining grace when needed, then records the result as
    reconciliation evidence.

    Args:
        booted: Validated Worker state whose fenced port owns the outcome write.
        outcome: Normalized success, failure, suspension or cancellation returned
            by the Handler.

    Returns:
        ``None`` after the matching success, failure, suspension or cancellation
        command commits. A rejected command propagates its control-plane error.

    Raises:
        UnknownNativeResult: If a value outside the closed normalized outcome
            union reaches this boundary.
        FenceRejected: If the fenced command refuses this Worker execution.

    Example:
        A chapter Adapter normalized to ``Succeeded(result_json)`` causes
        ``seal_success(result_json)``; a ``Suspended`` chapter plan publishes its
        checkpoint in the same transaction as the Wait and child Runs.
    """
    port = booted.port
    registration = booted.registration
    if isinstance(outcome, Succeeded):
        port.seal_success(outcome.result)
    elif isinstance(outcome, Failed):
        port.seal_failure(outcome)
    elif isinstance(outcome, Suspended):
        port.suspend(outcome, checkpoint_publisher=registration.checkpoint_publisher)
    elif isinstance(outcome, Cancelled):
        adapter = registration.adapter
        remote = None
        original_remote = None
        query_stopped = False
        if isinstance(adapter, RemoteStopControl):
            target = adapter.remote_stop_target(booted.context.input_json)
            try:
                remote = adapter.request_remote_stop(target.identity_json)
            except Exception:  # noqa: BLE001 - a failed stop request is not confirmation
                remote = RemoteCancelResult.UNKNOWN
            original_remote = remote
            if remote is not RemoteCancelResult.CONFIRMED:
                remote = _confirm_stop_within_grace(port, adapter, target.identity_json, remote)
                query_stopped = remote is RemoteCancelResult.CONFIRMED
        port.seal_cancelled(remote, original_remote=original_remote, query_stopped=query_stopped)
    else:  # pragma: no cover - the union is closed
        raise UnknownNativeResult(f"{type(outcome).__name__} is not an outcome")


def _confirm_stop_within_grace(
    port: WorkerCommandPort,
    adapter: RemoteStopControl,
    target_identity_json: str,
    original: RemoteCancelResult,
) -> RemoteCancelResult:
    """Poll for STOPPED while preserving time to submit the fenced seal.

    Args:
        port: Fenced port that supplies the remaining cancellation grace.
        adapter: Exact Adapter protocol used to query the persisted remote target.
        target_identity_json: Canonical identity of the target the Run named.
        original: Result of the idempotent stop request, retained if polling
            cannot confirm STOPPED before the seal deadline.

    Returns:
        ``CONFIRMED`` only after a timed query reports STOPPED for that exact
        target; otherwise the original stop-request result.

    Example:
        If the chapter job reports STOPPED for the same target before the
        grace deadline, this returns ``CONFIRMED``; an unknown or mismatched
        target preserves the original result.
    """


    remaining_us = port.remote_stop_grace_remaining_us()
    deadline = time.monotonic() + max(0, remaining_us - 100_000) / 1_000_000
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return original
        finding = timed_adapter_call(
            adapter.query_remote_stop, target_identity_json,
            timeout_s=min(1.0, remaining),
        )
        if (
            finding is not None
            and finding.state is RemoteStopState.STOPPED
            and finding.observed_target == target_identity_json
        ):
            return RemoteCancelResult.CONFIRMED
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return original
        time.sleep(min(0.1, remaining))


def _keep_lease(
    port: WorkerCommandPort,
    lease_us: int,
    stop: threading.Event,
    lease_lost: threading.Event,
    finished: threading.Event,
) -> None:
    """Renew the lease at a third of its length until the Handler finishes.

    A refused heartbeat means this Worker no longer holds the execution: the
    Handler is asked to stop and no outcome will be submitted.

    Args:
        port: Fenced command port receiving lease-renewal heartbeats.
        lease_us: Lease duration; renewal waits for roughly one third of it.
        stop: Event set when the Handler must stop after lease loss.
        lease_lost: Event set when a heartbeat is refused by the control plane.
        finished: Event set when Handler execution ends and renewal can stop.

    Returns:
        None.

    Example:
        With a three-second lease, the Worker heartbeats about once per second;
        if the control plane rejects a heartbeat, it sets both ``lease_lost``
        and ``stop`` and returns without sealing an outcome.
    """
    interval = max(lease_us / 3 / 1_000_000, 0.01)
    while not finished.wait(interval):
        try:
            port.heartbeat(lease_us)
        except FenceRejected:
            lease_lost.set()
            stop.set()
            return
        except DurableControlError:
            traceback.print_exc(file=sys.stderr)


def _listen_for_stop(inbound: IO[str], stop: threading.Event) -> None:
    """Read supervisor STOP lines and set the shared cancellation event.

    Once the gate has opened, closing the channel does not invent a stop request;
    the Handler may still finish using its local cancellation event. Framing and I/O
    failures end the listener through its nested read loop.

    Args:
        inbound: Worker's supervisor-to-worker JSON-line input stream.
        stop: Event polled by the Adapter's ``cancellation_requested`` port.

    Returns:
        ``None`` after starting the daemon listener thread.

    Example:
        After the Worker receives GATE and enters chapter extraction, a later STOP
        line sets the event seen by the Handler; EOF alone leaves it unset.
    """

    def listen() -> None:
        """Read protocol messages until the supervisor closes or requests stop.

        Returns:
            ``None``.
        Example:
            Receiving ``ToWorker.STOP`` sets the shared cancellation event and
            ends this listener thread.
        """
        while True:
            try:
                message = receive(inbound)
            except (OSError, ValueError):
                return
            if message is None:
                return
            if message.kind == ToWorker.STOP:
                stop.set()

    threading.Thread(target=listen, name="worker-stop-listener", daemon=True).start()


def adapter_ports(booted: Bootstrapped, stop: threading.Event) -> AdapterPorts:
    """Build the capability-limited ports supplied to the registered Adapter.

    Args:
        booted: Validated registration and Worker fence produced during bootstrap.
        stop: Event shared with the Handler's cancellation-status port.

    Returns:
        Basic result and cancellation ports, plus notification inbox access when a
        context appender is registered and reconciliation access for MAIN_AGENT and
        SUBAGENT kinds. Capabilities unavailable to that registration are not exposed.

    Example:
        A MEMORY_EXTRACT adapter receives result reads and cancellation status; a
        registered MAIN_AGENT adapter with a context store additionally receives its
        notification inbox and reconciliation operations.
    """
    appender = booted.registration.context_appender
    reconciling = booted.registration.adapter.kind in _RECONCILING_KINDS
    if appender is None:
        ports = (_ReconcilingPorts if reconciling else _AdapterPorts)(booted.port, stop)
    else:
        ports = (_ReconcilingInboxPorts if reconciling else _InboxPorts)(booted.port, stop, appender)
    ports._journal_publisher = booted.registration.journal_publisher
    ports._checkpoint_publisher = booted.registration.checkpoint_publisher
    return ports


#: Kinds whose Adapters get the ``ReconciliationPort`` (rework D4): only an
#: Agent can be a user turn or an owner acting on an obligation.
_RECONCILING_KINDS = frozenset({RunKind.MAIN_AGENT, RunKind.SUBAGENT})


class _AdapterPorts:
    """The restricted ports an Adapter's ``execute`` receives.

    Args:
        port: Fenced Worker port; lifecycle mutation remains private. The
            registration may additionally enable application journal batches.
        stop: Shared cancellation event observed by the Adapter.

    Example:
        A graph-extraction Adapter receives this wrapper so it can read an
        immutable result and check cancellation without direct database access.
    """

    __slots__ = ("_port", "_stop", "_journal_publisher", "_checkpoint_publisher")

    def __init__(self, port: WorkerCommandPort, stop: threading.Event) -> None:
        """Wrap the Worker's port.

        Args:
            port: Fenced command port from the bootstrapped Worker.
            stop: Event set by a STOP request or lease loss.

        Returns:
            None.

        Example:
            ``_AdapterPorts(port=worker_port, stop=stop_event)`` exposes the
            restricted capabilities used during one Handler call.
        """
        self._port = port
        self._stop = stop
        self._journal_publisher: JournalPublisher | None = None
        self._checkpoint_publisher: CheckpointPublisher | None = None

    def try_internal_suspend(self, suspended: Suspended) -> bool:
        """Atomically publish a registered internal checkpoint, or continue on a race.

        Only an explicit application publisher can authorize this early boundary.
        The outer Worker submits the same outcome and replays the same receipt.
        A superseded publication rolls back before returning False.

        Args:
            suspended: Registered internal checkpoint and its wait declaration.

        Returns:
            True after the fenced Worker command commits; False after a stale
            boundary rolls back so the Agent can reach its next safe point.

        Raises:
            RuntimeError: No internal publisher was explicitly registered.
            Exception: Validation, fence or persistence failure; unchanged from
                the normal suspend command, whose port owns the transaction.
        """
        publisher = self._checkpoint_publisher
        if not isinstance(publisher, InternalCheckpointPublisher):
            raise RuntimeError('internal suspension publication is unavailable')
        publisher.check_internal_suspension(suspended.checkpoint.payload_json)
        try:
            self._port.suspend(suspended, checkpoint_publisher=publisher)
        except CheckpointPublicationDeferred:
            return False
        return True

    @property
    def journal_enabled(self) -> bool:
        """Whether the registration supplies application journal publication."""
        return self._journal_publisher is not None

    @property
    def children_enabled(self) -> bool:
        """Whether this registration explicitly authorizes the internal boundary."""
        return isinstance(self._checkpoint_publisher, InternalCheckpointPublisher)

    def journal_head(self) -> int:
        """Read the accepted Run sequence through the restricted Worker port."""
        return self._port.journal_head(self._journal_publisher)

    def append_journal_batch(self, batch_json: str) -> None:
        """Commit a journal batch without exposing SQL or lifecycle mutation."""
        if self._journal_publisher is None:
            raise RuntimeError("journal publication is unavailable")
        self._port.append_journal_batch(batch_json, self._journal_publisher, getattr(self, '_appender', None))

    def publish_background_tool(self, receipt_json: str, batch_json: str) -> None:
        """Atomically publish a detached Tool child and its acknowledgement batch."""
        if self._journal_publisher is None:
            raise RuntimeError("journal publication is unavailable")
        self._port.publish_background_tool(
            receipt_json,
            batch_json,
            self._journal_publisher,
            getattr(self, '_appender', None),
        )

    def read_mailbox(self) -> str:
        """Preview mail under this Attempt's fence; journal commit consumes it."""
        return self._port.read_mailbox(self._journal_publisher)

    def read_child_reconciliations(self, child_run_id: str):
        """Read actionable child obligations without acquiring write authority."""
        return self._port.read_child_reconciliations(child_run_id)

    def validate_dispatch(self, connection, parent_id: str) -> None:
        self._port.validate_dispatch(connection, parent_id)

    def mailbox_command(self, command_json: str) -> str:
        """Execute the registration's application mailbox under this Worker fence."""
        return self._port.mailbox_command(command_json, self._journal_publisher)

    def read_journal_checkpoint(self, reference_json: str) -> str:
        """Materialize a suspension reference through the registered read port."""
        if self._journal_publisher is None:
            raise RuntimeError("journal reader is unavailable")
        return self._port.read_journal_checkpoint(reference_json, self._journal_publisher)

    def read_result(self, result_ref: str) -> str:
        """Read an immutable result.

        Args:
            result_ref: Persisted immutable result reference, for example
                ``"result-run-chapter-12"``.

        Returns:
            Canonical JSON body stored at that immutable result reference.

        Example:
            The Adapter reads ``result-run-chapter-12`` to resume from the
            accepted extraction checkpoint body.
        """
        return self._port.read_result(result_ref)

    def cancellation_requested(self) -> bool:
        """Report whether a stop was requested.

        Returns:
            ``True`` after the supervisor requested stop or the lease renewal
            was refused; otherwise ``False``.

        Example:
            The extraction loop checks this before starting another bounded
            batch; a received STOP makes it return ``True``.
        """
        return self._stop.is_set()


class _InboxPorts(_AdapterPorts):
    """Restricted ports plus the notification inbox of a context-bearing Adapter.

    Args:
        port: Fenced Worker port for reading and consuming notifications.
        stop: Shared cancellation event from Worker execution.
        appender: Application context port; notification consumption and
            checkpoint/context writes share the owning transaction.

    Example:
        A context-bearing Agent Adapter receives this wrapper to consume
        pending chapter-child completion notifications at an execution boundary.
    """

    __slots__ = ("_appender",)

    def __init__(
        self, port: WorkerCommandPort, stop: threading.Event, appender: ContextAppender
    ) -> None:
        """Wrap the Worker's port and the Adapter's context store.

        Args:
            port: Fenced Worker command port.
            stop: Shared cancellation event.
            appender: Application-owned context port used by the same
                notification-consumption transaction.

        Returns:
            None.

        Example:
            A MainAgent Worker is constructed with its Session context appender;
            consumption records the event and updates its context together.
        """
        super().__init__(port, stop)
        self._appender = appender

    def consume_pending_notifications(self) -> tuple[str, ...]:
        """Consume one bounded batch of pending completions.

        Returns:
            Tuple of notification ids consumed in the bounded batch; an empty
            tuple means no pending completion was eligible.

        Example:
            A MainAgent consuming the completed chapter-child notification gets
            its persisted event id in the returned tuple.
        """
        return self._port.consume_pending_notifications(self._appender)


class _Reconciliation:
    """The ``ReconciliationPort`` half, over the Worker's command port.

    Attributes:
        _port: Fenced command port that performs reconciliation reads and writes.

    Example:
        The reconciliation mixin is composed only into MainAgent and SubAgent
        Worker ports, which are allowed to act on obligations.
    """

    __slots__ = ()
    _port: WorkerCommandPort

    def reconcile_with_adapter(self, reconciliation_id: str) -> bool:
        """Query the obligation Run's own Adapter and submit what it found.

        Args:
            reconciliation_id: Persisted OPEN obligation id for the affected
                outside effect.

        Returns:
            ``True`` when evidence was durably submitted; ``False`` when the
            Adapter query found no conclusive evidence to submit.

        Example:
            A MainAgent asks the obligation's exact Adapter about the recorded
            target; confirmed effect evidence returns ``True`` after submission.
        """
        return self._port.reconcile_with_adapter(reconciliation_id)

    def submit_evidence(self, reconciliation_id: str, evidence: ResolutionEvidence) -> None:
        """Submit evidence this execution obtained.

        Args:
            reconciliation_id: Persisted OPEN obligation being resolved.
            evidence: Typed evidence obtained by this execution, bound to the
                exact effect target and immutable finding.

        Returns:
            None.

        Example:
            A parent MainAgent submits a confirmed finding for the chapter
            extraction target; the command writes it under this Worker's fence.
        """
        self._port.submit_evidence(reconciliation_id, evidence)


class _ReconcilingPorts(_Reconciliation, _AdapterPorts):
    """Restricted ports of an Agent Adapter without a context store.

    Example:
        A SubAgent without a Session context store receives restricted reads,
        cancellation state and the obligation port through this composition.
    """

    __slots__ = ()


class _ReconcilingInboxPorts(_Reconciliation, _InboxPorts):
    """Restricted ports of an Agent Adapter with a context store.

    Example:
        A MainAgent with a Session context store receives the same obligation
        port plus bounded notification consumption through this composition.
    """

    __slots__ = ()
