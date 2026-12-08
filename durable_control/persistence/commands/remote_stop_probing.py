"""Persistence participants for bounded, generation-fenced remote-stop probes."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from durable_control.errors import PreconditionFailed
from durable_control.model.enums import RunKind
from durable_control.model.safety import BindingRef
from durable_control.persistence import internals, session_authority
from durable_control.ports import FaultPoints


@dataclass(frozen=True, slots=True)
class ProbeLease:
    """Lease and immutable binding for one generation of a remote-stop probe.

    The probe worker must report against this exact reconciliation generation and
    target. A later lease increments the generation, so an old host cannot overwrite
    a newer result.

    Attributes:
        reconciliation_id: Open REMOTE_UNCONFIRMED obligation being probed.
        run_id: Durable Run whose external effect is in doubt.
        session_id: Owning session, checked for archival before recording a result.
        binding: Persisted Run kind, Adapter identity/version and capability digest.
        target_identity_json: Canonical external target passed to the probe Adapter.
        target_identity_digest: Digest proving the target was not changed after sealing.
        evidence_json: Evidence recorded when the uncertainty was created.
        deadline_at_us: Fixed remote-stop confirmation deadline, or ``None``.
        generation: Probe generation claimed by this host.
        probe_count: Number of failed/non-evidence probe results recorded before this lease.

    Example:
        Leasing ``rec-ch12-export-stop`` gives a host its generation and the exact
        chapter export target; after another host claims a later generation, the old
        lease can no longer publish its finding."""

    reconciliation_id: str
    run_id: str
    session_id: str
    binding: BindingRef
    target_identity_json: str
    target_identity_digest: str
    evidence_json: str
    deadline_at_us: int | None
    generation: int
    probe_count: int


def seed_probe_due_participant(
    connection: sqlite3.Connection, *, now_us: int, limit: int,
    faults: FaultPoints = internals.NO_FAULTS,
) -> int:
    """Schedule initial probes for a bounded batch of open, unarchived obligations.

    This participant writes only ``probe_due_at_us`` inside the caller's P2
    transaction. It does not invoke an Adapter; a later host task claims a lease and
    performs the remote query outside the Engine transaction.

    Args:
        connection: Caller-owned P2 transaction connection.
        now_us: Due instant written to newly seeded rows.
        limit: Maximum candidate rows considered; non-positive values write nothing.
        faults: Fault injector checked at each row's write point.

    Returns:
        Number of reconciliation rows whose initial due instant was written.
        Activity version advances only when this is nonzero.

    Example:
        P2 seeds up to 20 open remote-stop doubts at ``now_us=9_000_000``; archived
        sessions are skipped, and the later probe worker receives only the rows
        whose ``probe_due_at_us`` is now set."""
    if limit <= 0:
        return 0
    rows = connection.execute(
        f"""
        SELECT r.reconciliation_id, u.session_id
          FROM durable_reconciliations AS r
          JOIN durable_runs AS u ON u.run_id = r.run_id
         WHERE r.reason_code = 'REMOTE_UNCONFIRMED' AND r.state = 'OPEN'
           AND r.probe_due_at_us IS NULL
           AND NOT EXISTS (
               SELECT 1 FROM {session_authority.EVENTS_TABLE} AS e
                WHERE e.session_id = u.session_id AND e.event_type = ?
           )
         ORDER BY r.created_at_us, r.reconciliation_id LIMIT ?
        """, (session_authority.SESSION_ARCHIVED, limit),
    ).fetchall()
    count = 0
    for row in rows:
        if session_authority.session_archived(connection, str(row["session_id"])):
            continue
        faults.check("remote_stop_probe.seed_due")
        cursor = connection.execute(
            """
            UPDATE durable_reconciliations
               SET probe_due_at_us = ?, version = version + 1
             WHERE reconciliation_id = ? AND state = 'OPEN' AND probe_due_at_us IS NULL
            """, (now_us, str(row["reconciliation_id"])),
        )
        count += cursor.rowcount
    if count:
        internals.bump_activity_version(connection, faults, command="remote_stop_probe", now_us=now_us)
    return count


def due_probe_ids(connection: sqlite3.Connection, *, now_us: int, limit: int) -> tuple[str, ...]:
    """List due remote-stop obligations that have no live probe lease.

    Archived sessions are skipped before the SQL limit is applied, so archived rows
    do not starve later open-session work. This is a read only scan; it does not claim
    the rows.

    Args:
        connection: Read connection or caller-owned transaction used for the scan.
        now_us: Instant used for due-time and lease-expiry comparisons.
        limit: Maximum number of candidate rows returned after archived-session filtering.

    Returns:
        Tuple of reconciliation IDs ordered by due instant then ID; empty when no
        due, unleased obligations belong to open sessions.

    Example:
        With an archived chapter session before an open one in due order, the scan
        skips the archived doubt and returns the open chapter's reconciliation ID
        within the requested result limit."""
    rows = connection.execute(
        f"""
        SELECT r.reconciliation_id, u.session_id
          FROM durable_reconciliations AS r
          JOIN durable_runs AS u ON u.run_id = r.run_id
         WHERE r.reason_code = 'REMOTE_UNCONFIRMED' AND r.state = 'OPEN'
           AND r.probe_due_at_us <= ?
           AND (r.probe_lease_until_us IS NULL OR r.probe_lease_until_us <= ?)
           AND NOT EXISTS (
               SELECT 1 FROM {session_authority.EVENTS_TABLE} AS e
                WHERE e.session_id = u.session_id AND e.event_type = ?
           )
         ORDER BY r.probe_due_at_us, r.reconciliation_id LIMIT ?
        """,
        (now_us, now_us, session_authority.SESSION_ARCHIVED, limit),
    ).fetchall()
    return tuple(
        str(row["reconciliation_id"]) for row in rows
        if not session_authority.session_archived(connection, str(row["session_id"]))
    )


def lease_probe_participant(
    connection: sqlite3.Connection, reconciliation_id: str, *, now_us: int,
    lease_us: int, faults: FaultPoints = internals.NO_FAULTS,
) -> ProbeLease | None:
    """Atomically claim one due probe and return its generation-fenced work payload.

    The conditional update increments ``probe_generation`` and sets the lease in the
    caller's transaction. Losing a race, an archived session, a resolved obligation,
    or a not-yet-due row returns ``None`` without claiming it.

    Args:
        connection: Caller-owned transaction connection.
        reconciliation_id: Open remote-stop doubt selected by the due scan.
        now_us: Current instant used to test due and lease state.
        lease_us: Positive duration for the probe lease.
        faults: Fault injector checked immediately before the conditional update.

    Returns:
        ``ProbeLease`` with current Run binding, fixed target/evidence, deadline and
        incremented generation, or ``None`` when the row cannot be claimed.

    Raises:
        PreconditionFailed: If ``lease_us`` is not positive.

    Example:
        A worker claiming due ``rec-ch12-export-stop`` for 15 seconds at
        ``now_us=9_000_000`` receives the target and generation it must present when
        storing the probe finding."""
    if lease_us <= 0:
        raise PreconditionFailed("probe lease duration must be positive")
    row = connection.execute(
        """
        SELECT r.*, u.session_id, u.kind, u.adapter_id, u.adapter_version,
               u.capability_digest
          FROM durable_reconciliations AS r
          JOIN durable_runs AS u ON u.run_id = r.run_id
         WHERE r.reconciliation_id = ?
        """, (reconciliation_id,),
    ).fetchone()
    if row is None or str(row["state"]) != "OPEN" or str(row["reason_code"]) != "REMOTE_UNCONFIRMED":
        return None
    if session_authority.session_archived(connection, str(row["session_id"])):
        return None
    if row["probe_due_at_us"] is None or int(row["probe_due_at_us"]) > now_us:
        return None
    if row["probe_lease_until_us"] is not None and int(row["probe_lease_until_us"]) > now_us:
        return None
    faults.check("remote_stop_probe.lease")
    cursor = connection.execute(
        """
        UPDATE durable_reconciliations
           SET probe_generation = probe_generation + 1,
               probe_lease_until_us = ?, version = version + 1
         WHERE reconciliation_id = ? AND state = 'OPEN'
           AND probe_generation = ?
           AND probe_due_at_us <= ?
           AND (probe_lease_until_us IS NULL OR probe_lease_until_us <= ?)
        """,
        (now_us + lease_us, reconciliation_id, int(row["probe_generation"]), now_us, now_us),
    )
    if cursor.rowcount != 1:
        return None
    internals.bump_activity_version(connection, faults, command="remote_stop_probe", now_us=now_us)
    return ProbeLease(
        reconciliation_id=reconciliation_id,
        run_id=str(row["run_id"]),
        session_id=str(row["session_id"]),
        binding=BindingRef(
            kind=RunKind(str(row["kind"])), adapter_id=str(row["adapter_id"]),
            adapter_version=str(row["adapter_version"]),
            capability_digest=str(row["capability_digest"]),
        ),
        target_identity_json=str(row["target_identity_json"]),
        target_identity_digest=str(row["target_identity_digest"]),
        evidence_json=str(row["evidence_json"]),
        deadline_at_us=(None if row["remote_stop_deadline_at_us"] is None
                        else int(row["remote_stop_deadline_at_us"])),
        generation=int(row["probe_generation"]) + 1,
        probe_count=int(row["probe_count"]),
    )


def record_probe_result_participant(
    connection: sqlite3.Connection, lease: ProbeLease, *, now_us: int,
    finding_json: str, next_due_at_us: int, faults: FaultPoints = internals.NO_FAULTS,
) -> bool:
    """Record a probe finding only while this lease generation is current.

    A finding is not proof that the remote effect stopped. It increments the probe
    count, stores diagnostics, clears the lease and schedules another future check.
    Stale generation or expired lease returns ``False`` without a write.

    Args:
        connection: Caller-owned transaction connection for the probe result.
        lease: Exact lease payload returned by ``lease_probe_participant``.
        now_us: Current instant used to validate the lease and open session.
        finding_json: Canonical serialized query result, including the inconclusive finding.
        next_due_at_us: Future instant for the next probe attempt.
        faults: Fault injector checked before the conditional result update.

    Returns:
        ``True`` when this generation's finding was stored; ``False`` if the lease
        expired or another generation superseded it.

    Raises:
        PreconditionFailed: If the next due instant is not after ``now_us`` or the
            owning session is no longer open.

    Example:
        A query that cannot yet confirm the chapter export stopped records an
        inconclusive finding for the same ``rec-ch12-export-stop`` lease and sets a
        later due instant; it leaves the reconciliation OPEN for a future probe."""
    if next_due_at_us <= now_us:
        raise PreconditionFailed("a failed probe needs a future recheck")
    session_authority.require_open_session(connection, lease.session_id)
    faults.check("remote_stop_probe.record")
    cursor = connection.execute(
        """
        UPDATE durable_reconciliations
           SET probe_count = probe_count + 1, last_probe_json = ?,
               probe_due_at_us = ?, probe_lease_until_us = NULL,
               version = version + 1
         WHERE reconciliation_id = ? AND state = 'OPEN'
           AND probe_generation = ? AND probe_lease_until_us > ?
        """,
        (finding_json, next_due_at_us, lease.reconciliation_id, lease.generation, now_us),
    )
    if cursor.rowcount != 1:
        return False
    internals.bump_activity_version(connection, faults, command="remote_stop_probe", now_us=now_us)
    return True
