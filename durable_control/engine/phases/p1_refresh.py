"""P1: turn this host's volatile signals into facts that carry an identity.

P1 writes nothing. That is a decision, not an omission, and it rests on the
command contracts: the only observation P1 could record is a ``LIVE`` or
``UNKNOWN`` diagnostic, and ``record_group_observation`` demands a Reaper owner
and epoch — which means taking a fence, which core model section 16.4 assigns to
P3. Splitting fence acquisition across two phases would move the Reaper epoch
before P3 ever looked, and the "only the current epoch may commit" guarantee is
exactly what the two-Reaper acceptance case is about.

So the output of this phase is an in-memory value handed forward to P3, and the
phase's real work is refusal: a report from a superseded Attempt, a stale slot
generation, a moved-on lease epoch or a replaced containment is dropped, with the
failing check named. A dropped signal changes nothing at all — in particular it
never touches the Run's *current* Attempt, and it is never read as a missing
outcome.
"""

from __future__ import annotations

import sqlite3

from durable_control.engine.accounting import PhaseRecorder
from durable_control.engine.context import P1_LOCAL_GROUPS, CycleContext
from durable_control.engine.report import Phase
from durable_control.engine.signals import (
    LocalSignal,
    LocalSignalSource,
    RejectedSignal,
    VerifiedFact,
    VerifiedLocalFacts,
)
from durable_control.errors import DurableControlError
from durable_control.model.execution_group import ExecutionGroup
from durable_control.persistence.queries import engine_phases, lookups


def refresh_facts(
    connection: sqlite3.Connection,
    context: CycleContext,
    recorder: PhaseRecorder,
    source: LocalSignalSource,
) -> VerifiedLocalFacts:
    """Validate local Worker/backend signals against the current durable Run, Attempt and Group rows.

    P1 writes nothing. Accepted facts are an in-memory handoff to P3; rejected
    signals carry the specific failed identity check and do not mutate the current
    Attempt or imply a missing execution outcome.

    Args:
        connection: Read-only connection for authoritative Run/Attempt/Group lookups.
        context: Cycle boundary, including host identity and P1 scan generation.
        recorder: P1 accounting for examined groups and candidate-local read failures.
        source: Volatile local signal source; its facts are never trusted without checks.

    Returns:
        VerifiedLocalFacts containing accepted facts and rejected signals with reasons;
        both are cycle-local and disappear after the Engine cycle.

    Example:
        A signal for a superseded chapter Attempt is rejected while a signal matching
        the Run's current Attempt, lease epoch, slot generation and containment ref is
        handed to P3 for physical reconciliation."""
    groups = _local_groups(connection, context, recorder)
    facts: list[VerifiedFact] = []
    rejected: list[RejectedSignal] = []
    for signal in source.signals_for(context.host_instance_id):
        recorder.examine()
        reason = _identity_failure(connection, signal, groups.get(signal.execution_group_id))
        if reason is not None:
            rejected.append(RejectedSignal(signal=signal, reason=reason))
            continue
        facts.append(
            VerifiedFact(
                execution_group_id=signal.execution_group_id,
                attempt_id=signal.attempt_id,
                root_exited=signal.root_exited,
                root_exit_code=signal.root_exit_code,
                root_exited_at_us=signal.root_exited_at_us,
            )
        )
    return VerifiedLocalFacts(facts=tuple(facts), rejected=tuple(rejected))


def _local_groups(
    connection: sqlite3.Connection, context: CycleContext, recorder: PhaseRecorder
) -> dict[str, ExecutionGroup]:
    """Read this host's unreaped Execution Groups for P1 signal validation.

    Args:
        connection: Read connection for the host-owned Group query.
        context: Cycle boundary carrying P1's scan window and host identity.
        recorder: Phase accounting that records page examinations and completion.

    Returns:
        Mapping from each Group id in this page to its validated ExecutionGroup model.
        Groups outside this bounded page are not used to validate signals this cycle.

    Example:
        If ``worker-host-3`` has an ALLOCATING chapter group in this scan page, a
        local signal referring to that group can be checked; a signal for an unseen
        group is rejected and may be re-offered in a later cycle."""
    scan = context.scan(P1_LOCAL_GROUPS, Phase.P1_REFRESH)
    page = engine_phases.local_host_groups(
        connection, host_instance_id=context.host_instance_id, window=scan.window
    )
    for _ in page.candidates:
        scan.examined_one()
    scan.finish(page)
    return {
        candidate.execution_group_id: lookups.read_group(
            connection, candidate.execution_group_id
        )
        for candidate in page.candidates
    }


def _identity_failure(
    connection: sqlite3.Connection,
    signal: LocalSignal,
    group: ExecutionGroup | None,
) -> str | None:
    """Return the first durable-identity mismatch for a local signal.

    Checks proceed from ownership of the Group through Attempt/Run binding, execution
    and lease epochs, slot generation, worker identity and containment reference.
    The named reason lets the report distinguish a stale local fact from an unknown
    execution outcome.

    Args:
        connection: Read connection for the current Attempt and Run rows.
        signal: Volatile signal containing worker, lease, slot, Attempt and containment
            identities to verify.
        group: Current host-owned Group for that id, or None if it is outside the host's
            unreaped set.

    Returns:
        First failed check as an actionable reason string, or None if all identities
        match the current durable execution.

    Example:
        If ``run-novel7-ch12`` now points to Attempt 2 while a queued signal names
        Attempt 1, the result says that the signal no longer names the Run's current
        execution; Attempt 2 remains untouched."""
    if group is None:
        return "group is not among this host's unreaped groups"
    if group.attempt_id != signal.attempt_id:
        return "signal names an attempt that no longer owns this group"
    if group.containment_ref != signal.containment_ref:
        return "signal names a superseded containment"
    if group.slot_generation != signal.slot_generation:
        return "signal carries a stale slot generation"
    try:
        attempt = lookups.read_attempt(connection, signal.attempt_id)
        run = lookups.read_run(connection, group.run_id)
    except DurableControlError as error:
        return f"signal names rows that cannot be read: {error}"
    if run.current_attempt_id != attempt.attempt_id:
        return "signal names an attempt that is not the run's current execution"
    if attempt.run_execution_epoch != run.execution_epoch:
        return "signal carries a stale run execution epoch"
    if attempt.worker_id != signal.worker_id:
        return "signal carries a worker credential that no longer holds the lease"
    if attempt.lease_epoch != signal.lease_epoch:
        return "signal carries a stale lease epoch"
    return None
