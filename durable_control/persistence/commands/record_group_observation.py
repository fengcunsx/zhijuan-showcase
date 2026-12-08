"""``record_group_observation``: persist a LIVE or UNKNOWN physical observation.

Write set: the Group's observation, evidence, digest and observation instant,
plus diagnostics, and the activity version.

``EMPTY`` is deliberately *not* writable here. An independently committed
authoritative EMPTY could be consumed by another transaction as permission to
start a replacement, so the only place an EMPTY is ever persisted is inside
``reap_and_finalize``, in the same transaction that finalizes the Attempt.

**LIVE and UNKNOWN have no strength order.** A newer ``LIVE -> UNKNOWN`` says the
containment may have been lost and is one of the most important facts this
command can record; treating UNKNOWN as "weaker" and dropping it would hide
exactly that. The rule is therefore ordered by sampling instant, and is
exhaustive:

======================================  ==========================
``observed_at`` versus the stored one   Disposition
======================================  ==========================
newer                                   ``APPLIED``
equal, same content                     ``NO_CHANGE``
equal, different content                ``IdempotencyConflict``
older                                   ``FenceRejected``
======================================  ==========================

Equal instants conflict rather than overwrite, so two observers sampling the same
moment cannot flip the stored fact by commit order: the first committer wins and
the second is told plainly. The identity is
``(group, reaper_epoch, observed_at)`` and the content is
``(observation, evidence digest)``.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from control_plane.database import ControlDatabase
from durable_control.errors import (
    FenceRejected,
    IdempotencyConflict,
    PreconditionFailed,
)
from durable_control.model.enums import Observation
from durable_control.model.evidence import ObservationEvidence
from durable_control.persistence import internals
from durable_control.persistence.commands.base import CommandOutcome
from durable_control.ports import FaultPoints

COMMAND = "record_group_observation"


@dataclass(frozen=True, slots=True)
class ObservationResult:
    """Result of persisting one diagnostic Group observation.

    Attributes:
        execution_group_id: Physical Execution Group observed by the Reaper.
        observation: Persisted ``LIVE`` or ``UNKNOWN`` sample; EMPTY is published only with finalization.
        observed_at_us: Sampling instant used to order this observation against earlier ones.
        outcome: APPLIED or NO_CHANGE command envelope and corresponding activity version.

    Example:
        A newer UNKNOWN sample for the chapter export Group returns that Group ID,
        UNKNOWN, the probe instant and an APPLIED outcome; an identical repeat at
        the same instant returns NO_CHANGE."""

    execution_group_id: str
    observation: Observation
    observed_at_us: int
    outcome: CommandOutcome


def open_record_group_observation(
    database: ControlDatabase,
    *,
    execution_group_id: str,
    reaper_owner: str,
    reaper_epoch: int,
    observation: Observation,
    evidence: ObservationEvidence,
    now_us: int,
    last_error_json: str | None = None,
    retry_at_us: int | None = None,
    root_exit_code: int | None = None,
    root_exited_at_us: int | None = None,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ObservationResult:
    """Persist a LIVE or UNKNOWN sample in a new command transaction.

    Args:
        database: Control database that owns the Group observation row.
        execution_group_id: Group identity found by the host's containment scan.
        reaper_owner: Current Reaper owner identity for that Group.
        reaper_epoch: Reaper fencing epoch that must still match the row.
        observation: Diagnostic physical state, restricted to LIVE or UNKNOWN.
        evidence: Typed proof describing the backend observation and provenance.
        now_us: Instant when the physical sample was taken.
        last_error_json: Optional backend failure diagnostic; None preserves the stored error.
        retry_at_us: Optional next instant to retry observation; replaces the stored retry instant.
        root_exit_code: Optional root process exit code; None preserves the stored code.
        root_exited_at_us: Optional root exit instant; None preserves the stored instant.
        faults: Fault injector for transactional write points.

    Returns:
        ``ObservationResult`` with the stored sample and APPLIED/NO_CHANGE outcome.

    Raises:
        PreconditionFailed: If EMPTY is requested or the Group does not exist.
        FenceRejected: If the Reaper owner/epoch is stale or the sample predates the stored one.
        IdempotencyConflict: If different evidence claims the exact stored sampling instant.

    Example:
        P3 records UNKNOWN for ``group-novel7-ch12-export`` at the cycle's shared
        instant when the backend is unreachable; the write is committed through this
        wrapper and does not release the Run's execution position."""
    return internals.commit(
        database,
        lambda connection: record_group_observation_participant(
            connection,
            execution_group_id=execution_group_id,
            reaper_owner=reaper_owner,
            reaper_epoch=reaper_epoch,
            observation=observation,
            evidence=evidence,
            now_us=now_us,
            last_error_json=last_error_json,
            retry_at_us=retry_at_us,
            root_exit_code=root_exit_code,
            root_exited_at_us=root_exited_at_us,
            faults=faults,
        ),
    )


def record_group_observation_participant(
    connection: sqlite3.Connection,
    *,
    execution_group_id: str,
    reaper_owner: str,
    reaper_epoch: int,
    observation: Observation,
    evidence: ObservationEvidence,
    now_us: int,
    last_error_json: str | None = None,
    retry_at_us: int | None = None,
    root_exit_code: int | None = None,
    root_exited_at_us: int | None = None,
    faults: FaultPoints = internals.NO_FAULTS,
) -> ObservationResult:
    """Persist a diagnostic sample under the caller's current Reaper fence.

    The caller owns the transaction. EMPTY is refused because an authoritative
    EMPTY proof may only be committed alongside Attempt finalization. LIVE and
    UNKNOWN are ordered by sample instant; same-instant identical reports are
    NO_CHANGE, different reports conflict, and an older report is fenced out.

    Args:
        connection: Caller-owned transaction connection.
        execution_group_id: Group whose physical containment was observed.
        reaper_owner: Reaper identity presenting the write.
        reaper_epoch: Current fencing epoch for the Group.
        observation: LIVE or UNKNOWN diagnostic observation, never EMPTY.
        evidence: Typed and canonicalizable evidence for the sample.
        now_us: Physical sampling instant used in monotonic observation ordering.
        last_error_json: Optional diagnostic; None leaves the existing diagnostic unchanged.
        retry_at_us: Next retry time, or None to clear a scheduled retry.
        root_exit_code: Optional root process exit code; None preserves any existing code.
        root_exited_at_us: Optional root exit instant; None preserves any existing time.
        faults: Fault injector for observation, event, and activity writes.

    Returns:
        ``ObservationResult`` with APPLIED after a new sample or NO_CHANGE for an
        identical sample at the same instant.

    Raises:
        PreconditionFailed: If EMPTY is submitted or the fenced Group is absent.
        FenceRejected: If the Reaper fence is stale or this sample is older than stored state.
        IdempotencyConflict: If a different observation/evidence digest uses the same instant.

    Example:
        A failed host probe records UNKNOWN at a later instant than the prior LIVE
        sample; this diagnostic replaces the observation but the Group remains
        allocated until a later authoritative EMPTY/finalize transaction."""
    if observation is Observation.EMPTY:
        raise PreconditionFailed(
            "an EMPTY observation is only ever persisted by reap_and_finalize"
        )
    row = internals.require_reaper_fence(
        connection,
        group_id=execution_group_id,
        reaper_owner=reaper_owner,
        reaper_epoch=reaper_epoch,
    )
    unchanged = _classify_sample(
        row, observation=observation, evidence=evidence, now_us=now_us
    )
    if unchanged:
        return ObservationResult(
            execution_group_id=execution_group_id,
            observation=observation,
            observed_at_us=now_us,
            outcome=CommandOutcome.no_change(
                internals.read_activity_version(connection)
            ),
        )
    _write_observation(
        connection,
        faults,
        row=row,
        observation=observation,
        evidence=evidence,
        last_error_json=last_error_json,
        retry_at_us=retry_at_us,
        root_exit_code=root_exit_code,
        root_exited_at_us=root_exited_at_us,
        now_us=now_us,
    )
    activity = internals.bump_activity_version(
        connection, faults, command=COMMAND, now_us=now_us
    )
    return ObservationResult(
        execution_group_id=execution_group_id,
        observation=observation,
        observed_at_us=now_us,
        outcome=CommandOutcome.applied(activity),
    )


def _classify_sample(
    row: sqlite3.Row,
    *,
    observation: Observation,
    evidence: ObservationEvidence,
    now_us: int,
) -> bool:
    """Decide whether a sample is new, an exact duplicate, or a conflict.

    Args:
        row: Reaper-fence-verified Group row with any prior sample and digest.
        observation: Proposed LIVE or UNKNOWN state.
        evidence: Evidence whose digest is compared with the stored digest.
        now_us: Proposed sampling instant.

    Returns:
        ``True`` only for identical observation and evidence at the stored instant,
        which tells the participant to skip all writes; ``False`` when the sample is newer or none exists.

    Raises:
        FenceRejected: If ``now_us`` predates the stored sampling instant.
        IdempotencyConflict: If a different state or evidence digest claims the same instant.

    Example:
        Repeating UNKNOWN with the same evidence at the same cycle instant returns
        True; changing it to LIVE for that exact instant conflicts, while a later
        UNKNOWN is allowed to replace the diagnostic."""
    stored_at = row["observed_at_us"]
    if stored_at is None:
        return False
    stored_at = int(stored_at)
    if now_us > stored_at:
        return False
    if now_us < stored_at:
        raise FenceRejected(
            f"observation at {now_us} predates the stored sample at {stored_at}"
        )
    same = (
        str(row["observation"]) == str(observation)
        and str(row["observation_digest"]) == evidence.digest()
    )
    if same:
        return True
    raise IdempotencyConflict(
        f"{row['execution_group_id']}@{stored_at}",
        stored_digest=f"{row['observation']}/{row['observation_digest']}",
        submitted_digest=f"{observation}/{evidence.digest()}",
    )


def _write_observation(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    row: sqlite3.Row,
    observation: Observation,
    evidence: ObservationEvidence,
    last_error_json: str | None,
    retry_at_us: int | None,
    root_exit_code: int | None,
    root_exited_at_us: int | None,
    now_us: int,
) -> None:
    """Update the Group sample and diagnostics if the Reaper fence still matches.

    Args:
        connection: Caller-owned transaction used for the conditional update.
        faults: Fault injector checked at ``record_group_observation.write_observation``.
        row: Group row whose owner and epoch were verified earlier in the transaction.
        observation: New LIVE or UNKNOWN diagnostic state.
        evidence: Typed evidence stored canonically with its digest.
        last_error_json: Optional new backend error; None preserves the prior error.
        retry_at_us: Next observation retry instant, or None to clear it.
        root_exit_code: Optional exit status; None preserves the existing value.
        root_exited_at_us: Optional process exit instant; None preserves the existing value.
        now_us: Observation and update instant.

    Raises:
        PreconditionFailed: If owner/epoch changed before the conditional write matched.

    Returns:
        ``None`` after storing the diagnostic and candidacy stamp; the caller then
        bumps activity version in the same transaction.

    Example:
        P3 records a later UNKNOWN backend result for a still-owned chapter export
        Group; if another Reaper took over its epoch after the read, this update
        fails and the old observer cannot overwrite the new owner's state."""
    faults.check(f"{COMMAND}.write_observation")
    cursor = connection.execute(
        """
        UPDATE durable_execution_groups
           SET candidacy_version = ?, observation = ?, observation_evidence_json = ?, observation_digest = ?,
               observed_at_us = ?, last_error_json = COALESCE(?, last_error_json),
               retry_at_us = ?, root_exit_code = COALESCE(?, root_exit_code),
               root_exited_at_us = COALESCE(?, root_exited_at_us), updated_at_us = ?
         WHERE execution_group_id = ? AND reaper_owner = ? AND reaper_epoch = ?
        """,
        (
            internals.candidacy_stamp(connection),
            str(observation),
            evidence.canonical(),
            evidence.digest(),
            now_us,
            last_error_json,
            retry_at_us,
            root_exit_code,
            root_exited_at_us,
            now_us,
            str(row["execution_group_id"]),
            str(row["reaper_owner"]),
            int(row["reaper_epoch"]),
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("reaper fence changed before the observation committed")
