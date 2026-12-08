"""Trusted machine confirmation of one unconfirmed remote stop."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

from durable_control.adapters.contract import RemoteStopFinding, RemoteStopState
from durable_control.errors import PreconditionFailed
from durable_control.model.enums import (
    EventType, EvidenceProvenance, ReconciliationClosedBy,
    ReconciliationResolutionKind,
)
from durable_control.model.evidence import canonical_json, digest_of
from durable_control.model.safety import BindingRef
from durable_control.persistence import internals, session_authority
from durable_control.ports import FaultPoints

COMMAND = "confirm_remote_stop"


@dataclass(frozen=True, slots=True)
class RemoteStopProbe:
    """Trusted host query result bound to one remote-stop obligation and lease.

    The probe result is not itself trusted: the persistence participant checks the
    Run's fixed Adapter binding, canonical target identity, STOPPED finding, open
    session, and current generation before closing anything.

    Attributes:
        reconciliation_id: REMOTE_UNCONFIRMED obligation being queried.
        binding: Persisted Run kind, Adapter/version and capability digest observed by the probe.
        target_identity_json: Canonical target identity included in the query request.
        finding: Adapter's typed query finding, including observed target and state.
        generation: Lease generation returned when this host claimed the probe.

    Example:
        A host probing ``rec-ch12-export-stop`` carries the chapter export's fixed
        binding and target plus the generation from its probe lease; a lease from an
        earlier generation cannot close the current doubt."""

    reconciliation_id: str
    binding: BindingRef
    target_identity_json: str
    finding: RemoteStopFinding
    generation: int


def confirm_remote_stop_participant(
    connection: sqlite3.Connection,
    probe: RemoteStopProbe,
    *,
    now_us: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> bool:
    """Resolve a remote-stop doubt only with exact current STOPPED evidence.

    The caller owns the transaction. This participant revalidates the session,
    persisted Adapter binding, canonical target, finding, generation and unexpired
    lease before writing the resolution and matching session event together.

    Args:
        connection: Caller-owned transaction containing this resolution and event.
        probe: Host query result with the exact obligation, binding, target and lease generation.
        now_us: Current persisted instant used to reject an expired probe lease.
        faults: Fault injection port checked before the resolution write and event/version writes.

    Returns:
        ``True`` when this call resolved the doubt and appended its event. Returns
        ``False`` when the row is already resolved by an adapter-probe
        ``REMOTE_STOP_CONFIRMED`` conclusion with the same probe generation and
        target. That replay path does not append another event or compare a newly
        supplied ``detail_json`` with the stored resolution body.

    Raises:
        PreconditionFailed: For a not-yet-resolved obligation, if the
            obligation/session/binding/target is invalid, the finding is not
            STOPPED, the lease generation is stale or the lease has expired, or a
            different conclusion/racing probe won. A matching already-resolved
            adapter-probe conclusion takes the ``False`` replay path before the
            expiry check.

    Example:
        A Q24 probe for ``rec-ch12-export-stop`` that reports STOPPED for the same
        target and current lease generation resolves it and appends one
        ``RECONCILIATION_SUBMITTED`` event; replay of that same confirmation returns
        ``False``, while a RUNNING finding is refused and leaves the doubt open."""
    row = connection.execute(
        "SELECT * FROM durable_reconciliations WHERE reconciliation_id = ?",
        (probe.reconciliation_id,),
    ).fetchone()
    if row is None or str(row["reason_code"]) != "REMOTE_UNCONFIRMED":
        raise PreconditionFailed("probe does not name a remote-stop obligation")
    run = internals.load_run_row(connection, str(row["run_id"]))
    session_authority.require_open_session(connection, str(run["session_id"]))
    if (
        str(run["kind"]) != str(probe.binding.kind)
        or str(run["adapter_id"]) != probe.binding.adapter_id
        or str(run["adapter_version"]) != probe.binding.adapter_version
        or str(run["capability_digest"]) != probe.binding.capability_digest
    ):
        raise PreconditionFailed("probe binding differs from the Run's fixed binding")
    try:
        target = canonical_json(json.loads(probe.target_identity_json))
        observed = canonical_json(json.loads(probe.finding.observed_target))
        recorded = canonical_json(json.loads(str(row["target_identity_json"])))
    except ValueError as error:
        raise PreconditionFailed("probe target is not a JSON identity") from error
    if (
        digest_of(target) != str(row["target_identity_digest"])
        or target != recorded or observed != recorded
    ):
        raise PreconditionFailed("probe observed another remote target")
    if probe.finding.state is not RemoteStopState.STOPPED:
        raise PreconditionFailed("only STOPPED confirms a remote stop")
    if int(row["probe_generation"]) != probe.generation:
        raise PreconditionFailed("probe lease generation is stale")
    if str(row["state"]) == "RESOLVED":
        if (
            str(row["resolution_kind"]) == str(ReconciliationResolutionKind.REMOTE_STOP_CONFIRMED)
            and str(row["closed_by_kind"]) == str(ReconciliationClosedBy.ADAPTER_PROBE)
        ):
            return False
        raise PreconditionFailed("the remote-stop obligation has another conclusion")
    if str(row["state"]) != "OPEN":
        raise PreconditionFailed("the remote-stop obligation is not OPEN")
    if row["probe_lease_until_us"] is None or int(row["probe_lease_until_us"]) <= now_us:
        raise PreconditionFailed("probe lease has expired")
    body = canonical_json({
        "state": str(probe.finding.state),
        "observed_target": observed,
        "detail_json": probe.finding.detail_json,
        "provenance": str(EvidenceProvenance.ADAPTER_QUERY),
    })
    faults.check(f"{COMMAND}.close")
    cursor = connection.execute(
        """
        UPDATE durable_reconciliations
           SET state = 'RESOLVED', resolution_kind = ?, resolution_json = ?,
               resolution_digest = ?, submitted_by = 'adapter-probe',
               resolved_at_us = ?, closed_by_kind = ?, version = version + 1,
               probe_lease_until_us = NULL
         WHERE reconciliation_id = ? AND state = 'OPEN' AND probe_generation = ?
        """,
        (
            str(ReconciliationResolutionKind.REMOTE_STOP_CONFIRMED),
            body, digest_of(body), now_us, str(ReconciliationClosedBy.ADAPTER_PROBE),
            probe.reconciliation_id, probe.generation,
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("another probe won the confirmation race")
    internals.append_event(
        connection, faults, command=COMMAND,
        event_id=f"{probe.reconciliation_id}:remote-stop-confirmed",
        event_type=EventType.RECONCILIATION_SUBMITTED,
        run_id=str(row["run_id"]), attempt_id=str(row["source_attempt_id"]),
        aggregate_version=int(row["version"]) + 1, occurred_at_us=now_us,
        payload={"resolution_kind": str(ReconciliationResolutionKind.REMOTE_STOP_CONFIRMED)},
    )
    internals.bump_activity_version(connection, faults, command=COMMAND, now_us=now_us)
    return True
