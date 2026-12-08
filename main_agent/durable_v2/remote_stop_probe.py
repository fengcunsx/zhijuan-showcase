"""Application host probe for an unconfirmed remote stop.

The registry and session log live here. SQL, leases and the closure write live
in ``durable_control.persistence`` so a Worker cannot supply its own proof.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable

from control_plane.database import ControlDatabase
from durable_control.adapters.contract import (
    RemoteCancelResult, RemoteStopControl, RemoteStopFinding, RemoteStopState,
)
from durable_control.adapters.registry import AdapterUnavailable, TrustedRegistry
from durable_control.adapters.timed_call import timed_adapter_call
from durable_control.errors import PreconditionFailed
from durable_control.model.evidence import canonical_json, digest_of
from durable_control.persistence.commands.confirm_remote_stop import (
    RemoteStopProbe, confirm_remote_stop_participant,
)
from durable_control.persistence.commands.remote_stop_probing import (
    ProbeLease, due_probe_ids, lease_probe_participant,
    record_probe_result_participant,
)
from durable_control.ports import Clock
from main_agent.events import EventType
from main_agent.persistence.session_events import SessionEventDraft
from main_agent.session_store import SessionStore

LEASE_US = 10_000_000
CALL_TIMEOUT_S = 3.0
_LOG = logging.getLogger(__name__)


class RemoteStopProbeLoop:
    """Run host-owned remote-stop reconciliation serially outside Engine ticks.

    The loop wakes after a completed host cycle or once per second. Each probe call is bounded; ``close`` joins the in-flight call before the host lease is released, and stopped loops do not start another adapter request.

    Args:
        store: SessionStore used to append the confirmation event to the same database transaction.
        database: ControlDatabase containing probe obligations, leases, Run state, and session tables.
        registry: TrustedRegistry resolving the exact adapter binding persisted on each obligation.
        clock: Host clock used for lease and confirmation timestamps.

    Example:
        The v2 host starts ``RemoteStopProbeLoop(store, database, registry, clock)`` after acquiring its host lease; its Engine wake calls ``kick`` to request a reconciliation batch."""

    def __init__(
        self, store: SessionStore, database: ControlDatabase,
        registry: TrustedRegistry, clock: Clock,
    ) -> None:
        """Bind the host services and prepare a stopped background thread without starting it.

        Args:
            store: Session/event store sharing the control database.
            database: Control database with remote-stop reconciliation rows.
            registry: Trusted adapter registry for the persisted Run binding.
            clock: Host clock injected for due times and leases.

        Returns:
            None; creates the wake/stop events and daemon thread. The caller must call ``start`` after host composition is complete.

        Example:
            Runtime composition constructs the loop with the same SessionStore, ControlDatabase, registry, and clock used by its durable host."""
        self._store = store
        self._database = database
        self._registry = registry
        self._clock = clock
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._serve, name="remote-stop-probe", daemon=True,
        )

    def start(self) -> None:
        """Start the background probe thread and wake it for an immediate first batch.

        Returns:
            None. The daemon thread begins serving; repeated start calls follow threading.Thread's one-start restriction.

        Example:
            The host lease starts probing with ``probe_loop.start()`` after confirming its Engine driver is serving."""
        self._thread.start()
        self.kick()

    def kick(self) -> None:
        """Wake the loop without doing any database or adapter work on the caller's thread.

        Returns:
            None; sets the event only while the loop is not stopped.

        Example:
            After one Engine cycle closes, the host calls ``probe_loop.kick()``; the probe thread then selects due remote-stop obligations."""
        if not self._stop.is_set():
            self._wake.set()

    def close(self) -> None:
        """Stop future batches and join the current bounded probe step before releasing the host lease.

        Returns:
            None; after return no adapter call from this loop remains in flight. If start was never called, it simply marks the loop stopped.

        Example:
            During host shutdown, ``probe_loop.close()`` wakes the thread and waits for its finite adapter call before the database lease is released."""
        self._stop.set()
        self._wake.set()
        if self._thread.ident is not None:
            self._thread.join()

    def _serve(self) -> None:
        """Wait for kicks or the one-second polling interval and process due probe batches until stopped.

        Returns:
            None; each cycle delegates to ``probe_due_remote_stops``. Ordinary cycle exceptions are logged and leave unresolved obligations available for a later retry.

        Example:
            If a provider query fails, this loop logs the cycle failure, waits for its next kick/poll, and does not record STOPPED evidence."""
        while not self._stop.is_set():
            self._wake.wait(timeout=1.0)
            self._wake.clear()
            if self._stop.is_set():
                break
            try:
                probe_due_remote_stops(
                    self._store, self._database, self._registry,
                    clock=self._clock, stop_requested=self._stop.is_set,
                )
            except Exception:  # noqa: BLE001 - a failed probe never proves a stop
                _LOG.exception("remote-stop probe cycle failed")


def _bounded_call(function, argument):
    """Invoke one remote-stop adapter method under the shared finite call timeout.

    Args:
        function: Bound adapter method such as ``request_remote_stop`` or ``query_remote_stop``.
        argument: Canonical persisted target-identity JSON passed to that method.

    Returns:
        Result returned by ``timed_adapter_call``; a timed-out or failed call follows that helper's timeout/error contract and cannot be treated as STOPPED evidence.

    Example:
        Probing export ``export-ch12`` calls the provider's query method with its stored target JSON; this helper bounds that observation to ``CALL_TIMEOUT_S`` seconds."""
    return timed_adapter_call(function, argument, timeout_s=CALL_TIMEOUT_S)


def _probe(lease: ProbeLease, adapter: RemoteStopControl) -> RemoteStopFinding:
    """Request stop when prior evidence does not show a completed request, then query the exact persisted remote target.

    Args:
        lease: Current fenced ProbeLease containing binding, target identity, and prior evidence.
        adapter: Trusted adapter resolved for that exact persisted binding and implementing RemoteStopControl.

    Returns:
        RemoteStopFinding. A typed finding is passed through; an unexpected result is converted to UNKNOWN for this lease's target. Only finding.state STOPPED can close the reconciliation.

    Example:
        A timed-out chapter export whose last cancel result was UNKNOWN is requested to stop again, then queried; RUNNING/UNKNOWN remains unresolved and is retried later."""
    try:
        evidence = json.loads(lease.evidence_json)
        previous = evidence.get("remote_cancel") if isinstance(evidence, dict) else None
    except ValueError:
        previous = None
    if previous is None or previous == str(RemoteCancelResult.UNKNOWN):
        _bounded_call(adapter.request_remote_stop, lease.target_identity_json)
    finding = _bounded_call(adapter.query_remote_stop, lease.target_identity_json)
    if isinstance(finding, RemoteStopFinding):
        return finding
    return RemoteStopFinding(RemoteStopState.UNKNOWN, lease.target_identity_json)


def probe_due_remote_stops(
    store: SessionStore,
    database: ControlDatabase,
    registry: TrustedRegistry,
    *, clock: Clock, limit: int = 32,
    stop_requested: Callable[[], bool] = lambda: False,
) -> int:
    """Probe one bounded batch of due remote-stop obligations without running inside the Engine tick.

    Missing trusted bindings and non-evidence leave obligations unresolved. A STOPPED finding is committed together with its Session event; other findings are recorded with bounded exponential backoff.

    Args:
        store: SessionStore/event log sharing the supplied ControlDatabase.
        database: Durable control database from which due IDs are leased and results committed.
        registry: TrustedRegistry that resolves each lease's exact adapter binding.
        clock: Host Clock supplying current microsecond timestamps.
        limit: Maximum due obligation IDs selected in this batch.
        stop_requested: Host shutdown predicate checked between calls and before committing results.

    Returns:
        Count of remote-stop confirmations committed with their REMOTE_STOP_CONFIRMED event; it is not the number probed. A stale lease, unknown binding, RUNNING result, or shutdown contributes zero.

    Example:
        If three chapter export obligations are due but only one provider confirms STOPPED before shutdown, the function returns ``1`` and commits exactly that confirmation event; the other two remain due/retriable."""
    connection = database.connect()
    try:
        due = due_probe_ids(connection, now_us=clock.now_us(), limit=limit)
    finally:
        connection.close()
    confirmed = 0
    for reconciliation_id in due:
        if stop_requested():
            break
        with database.transaction() as connection:
            lease = lease_probe_participant(
                connection, reconciliation_id, now_us=clock.now_us(), lease_us=LEASE_US,
            )
        if lease is None:
            continue
        try:
            registration = registry.resolve(lease.binding)
        except AdapterUnavailable:
            continue
        adapter = registration.adapter
        if not isinstance(adapter, RemoteStopControl):
            continue
        finding = _probe(lease, adapter)
        if stop_requested():
            break
        if finding.state is RemoteStopState.STOPPED:
            probe = RemoteStopProbe(
                reconciliation_id=lease.reconciliation_id,
                binding=lease.binding,
                target_identity_json=lease.target_identity_json,
                finding=finding,
                generation=lease.generation,
            )
            try:
                with database.transaction() as connection:
                    confirmation_now_us = clock.now_us()
                    applied = confirm_remote_stop_participant(
                        connection, probe, now_us=confirmation_now_us,
                    )
                    if applied:
                        store.event_log.append_many_participant(
                            connection, lease.session_id,
                            (SessionEventDraft(
                                event_type=EventType.REMOTE_STOP_CONFIRMED,
                                payload={
                                    "reconciliation_id": lease.reconciliation_id,
                                    "run_id": lease.run_id,
                                    "observed_target_digest": digest_of(canonical_json(
                                        json.loads(finding.observed_target)
                                    )),
                                    "after_deadline": (
                                        lease.deadline_at_us is not None
                                        and confirmation_now_us >= lease.deadline_at_us
                                    ),
                                },
                                actor="system:remote-stop-probe",
                                event_id=f"remote-stop-confirmed:{lease.reconciliation_id}",
                            ),),
                        )
                        confirmed += 1
            except PreconditionFailed:
                # Another host may have renewed the lease or archived the session.
                continue
        else:
            backoff_us = min(60_000_000, 1_000_000 << min(lease.probe_count, 6))
            try:
                with database.transaction() as connection:
                    record_now_us = clock.now_us()
                    record_probe_result_participant(
                        connection, lease, now_us=record_now_us,
                        finding_json=canonical_json({
                            "state": str(finding.state),
                            "observed_target": finding.observed_target,
                            "detail_json": finding.detail_json,
                        }),
                        next_due_at_us=record_now_us + backoff_us,
                    )
            except PreconditionFailed:
                continue
    return confirmed
