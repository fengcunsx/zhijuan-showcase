"""Shared cancellation write mechanics.

``request_cancel`` materialises a scope, ``progress_cancellation`` advances it
child-first, and ``terminalize_run`` closes a Run's own member as part of its
single publication transaction. The member and operation transitions live here so
that all three agree on when a member may complete and when an operation is done.

Mode only strengthens and a grace deadline only moves earlier; there is no
reverse transition and no ``PROPAGATING``/``DRAINING``/``STUCK`` state. Draining
is derived from the members that have not completed, and a blockage is a
diagnostic column with a retry instant, not a lifecycle state.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from durable_control.errors import PreconditionFailed
from durable_control.model.cancellation import mode_strengthens, tightened_deadline
from durable_control.model.enums import (
    CancellationCapability,
    CancellationMode,
    CancellationState,
    ReconciliationReason,
    ReconciliationState,
)
from durable_control.model.evidence import CompletionEvidence
from durable_control.persistence import internals
from durable_control.ports import FaultPoints


@dataclass(frozen=True, slots=True)
class MemberSpec:
    """One Run's fixed membership in a cancellation scope.

    The accepting transaction snapshots the cutoff Attempt and execution group so
    later work cannot silently join an already accepted cancellation. A delegated
    member records the nested cancellation that must drain before this member closes.

    Attributes:
        run_id: Run included in the scope, such as ``run-novel7-ch12-export``.
        depth: Ownership depth from the target Run; the target is depth zero.
        cutoff_attempt_id: Latest Attempt at acceptance, or ``None`` if no Attempt existed.
        cutoff_execution_group_id: Latest execution group at acceptance, or ``None`` if absent.
        delegated_cancellation_id: Nested operation responsible for this member, or ``None``.
        effective_mode: Strongest stop mode that applies to this member.
        effective_grace_deadline_at_us: Earliest applicable grace deadline, or ``None``.

    Example:
        A chapter export Run accepted at depth 1 can retain its current Attempt as
        the cutoff while the root chapter-writing Run is cancelled; a child created
        later is not added to this fixed scope."""

    run_id: str
    depth: int
    cutoff_attempt_id: str | None
    cutoff_execution_group_id: str | None
    delegated_cancellation_id: str | None
    effective_mode: CancellationMode
    effective_grace_deadline_at_us: int | None


def active_member_for(
    connection: sqlite3.Connection, run_id: str
) -> sqlite3.Row | None:
    """Find the active, directly controlled cancellation member for a Run.

    Delegated members are excluded because their nested cancellation owns their
    progress. The partial unique index makes the row-or-None result unambiguous.

    Args:
        connection: Caller-owned transaction connection; this helper neither opens nor commits it.
        run_id: Run identifier, for example ``run-novel7-ch12-export``.

    Returns:
        The active non-delegated member row, or ``None`` if no cancellation currently
        controls the Run. A caller can inspect its cutoff and effective stop mode.

    Example:
        During chapter 12 cancellation, querying ``run-novel7-ch12-export`` returns
        its active member row; after that member completes, the same query returns
        ``None``."""
    return connection.execute(
        """
        SELECT * FROM durable_cancellation_members
         WHERE run_id = ? AND state = ? AND delegated_cancellation_id IS NULL
        """,
        (run_id, str(CancellationState.ACTIVE)),
    ).fetchone()


def active_cancellation_for(
    connection: sqlite3.Connection, target_run_id: str
) -> sqlite3.Row | None:
    """Find the active cancellation operation rooted at a Run.

    Args:
        connection: Caller-owned transaction connection; this helper neither opens nor commits it.
        target_run_id: Root Run identifier, such as ``run-novel7-ch12``.

    Returns:
        The active operation row for that target, or ``None`` when no scope is active.

    Example:
        A retry of a chapter 12 cancellation request can find the existing active
        operation for ``run-novel7-ch12`` and merge a stronger mode into it instead
        of creating a second active scope."""
    return connection.execute(
        """
        SELECT * FROM durable_cancellations
         WHERE target_run_id = ? AND state = ?
        """,
        (target_run_id, str(CancellationState.ACTIVE)),
    ).fetchone()


def insert_member(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    cancellation_id: str,
    spec: MemberSpec,
) -> None:
    """Insert one active member into an accepted cancellation scope.

    The write participates in the caller's transaction and stamps the current
    activity version. The caller owns commit/rollback, so the operation and all of
    its fixed-scope members become visible together.

    Args:
        connection: Caller-owned cancellation command transaction.
        faults: Fault-injection port checked immediately before the SQL insert.
        command: Command name used to form the injection point, e.g. ``request_cancel``.
        cancellation_id: Accepted operation identity, e.g. ``cancel-novel7-ch12``.
        spec: Run, ownership depth, cutoff identities, delegated operation, and effective stop settings.

    Returns:
        ``None`` after inserting the ACTIVE row.

    Example:
        While materialising the accepted chapter 12 scope, ``request_cancel`` can
        insert ``run-novel7-ch12-export`` at depth 1 with its accepted Attempt cutoff;
        a fault at ``request_cancel.insert_member`` aborts the same transaction."""
    faults.check(f"{command}.insert_member")
    connection.execute(
        """
        INSERT INTO durable_cancellation_members(
            candidacy_version, cancellation_id, run_id, depth, cutoff_attempt_id,
            cutoff_execution_group_id, delegated_cancellation_id,
            effective_mode, effective_grace_deadline_at_us, state,
            completed_at_us, completion_evidence_json, completion_evidence_digest,
            last_error_json, last_evidence_json, retry_at_us, intervention_required
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, '{}', '{}', NULL, 0)
        """,
        (
            internals.candidacy_stamp(connection),
            cancellation_id,
            spec.run_id,
            spec.depth,
            spec.cutoff_attempt_id,
            spec.cutoff_execution_group_id,
            spec.delegated_cancellation_id,
            str(spec.effective_mode),
            spec.effective_grace_deadline_at_us,
            str(CancellationState.ACTIVE),
        ),
    )


def tighten_member(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    member_row: sqlite3.Row,
    mode: CancellationMode,
    deadline_at_us: int | None,
) -> None:
    """Strengthen an active member's mode and shorten its grace deadline.

    Mode changes only when the requested mode is stronger; a deadline changes only
    when the requested instant is earlier. The conditional update prevents a stale
    member row from reopening a completed member.

    Args:
        connection: Caller-owned cancellation command transaction.
        faults: Fault-injection port checked before the update.
        command: Command name used in the injection point, e.g. ``request_cancel``.
        member_row: Previously read active member row identifying the operation and Run.
        mode: Requested mode; weaker requests leave the stored mode unchanged.
        deadline_at_us: Requested deadline in microseconds, or ``None`` for unbounded grace.

    Raises:
        PreconditionFailed: If the row is no longer ACTIVE when the conditional update runs.

    Returns:
        ``None`` after the stronger mode/earlier deadline is stored.

    Example:
        If the chapter export member is GRACEFUL until 5,000,000 and a new request
        asks for FORCE by 3,000,000, the active row is updated to FORCE and that
        earlier deadline within the request transaction."""
    current_mode = CancellationMode(str(member_row["effective_mode"]))
    new_mode = mode if mode_strengthens(current_mode, mode) else current_mode
    current_deadline = member_row["effective_grace_deadline_at_us"]
    new_deadline = tightened_deadline(
        None if current_deadline is None else int(current_deadline), deadline_at_us
    )
    faults.check(f"{command}.tighten_member")
    cursor = connection.execute(
        """
        UPDATE durable_cancellation_members
           SET candidacy_version = ?, effective_mode = ?, effective_grace_deadline_at_us = ?
         WHERE cancellation_id = ? AND run_id = ? AND state = ?
        """,
        (
            internals.candidacy_stamp(connection),
            str(new_mode),
            new_deadline,
            str(member_row["cancellation_id"]),
            str(member_row["run_id"]),
            str(CancellationState.ACTIVE),
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("member completed before it could be tightened")


def tighten_operation(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    cancellation_row: sqlite3.Row,
    mode: CancellationMode,
    deadline_at_us: int | None,
    now_us: int,
) -> int:
    """Strengthen an active operation's root settings with optimistic versioning.

    The mode is monotonic and the grace deadline only moves earlier. The update is
    guarded by the version read from ``cancellation_row`` and refreshes
    ``updated_at_us``; the caller's transaction owns publication.

    Args:
        connection: Caller-owned cancellation command transaction.
        faults: Fault-injection port checked before the update.
        command: Command name used in the injection point, e.g. ``request_cancel``.
        cancellation_row: Current active operation row, including its identity and version.
        mode: Requested root stop mode; weaker requests do not weaken the stored mode.
        deadline_at_us: Requested grace deadline, or ``None`` when no deadline is requested.
        now_us: Caller-supplied update instant in microseconds.

    Returns:
        The incremented operation version after a successful compare-and-set.

    Raises:
        PreconditionFailed: If the operation completed or its version changed before the update.

    Example:
        Tightening ``cancel-novel7-ch12`` from version 1 at ``now_us=8_000_000``
        returns version 2; a stale version-1 row is refused instead of overwriting it."""
    current_mode = CancellationMode(str(cancellation_row["root_mode"]))
    new_mode = mode if mode_strengthens(current_mode, mode) else current_mode
    current_deadline = cancellation_row["root_grace_deadline_at_us"]
    new_deadline = tightened_deadline(
        None if current_deadline is None else int(current_deadline), deadline_at_us
    )
    faults.check(f"{command}.tighten_operation")
    version = int(cancellation_row["version"]) + 1
    cursor = connection.execute(
        """
        UPDATE durable_cancellations
           SET root_mode = ?, root_grace_deadline_at_us = ?, version = ?, updated_at_us = ?
         WHERE cancellation_id = ? AND version = ? AND state = ?
        """,
        (
            str(new_mode),
            new_deadline,
            version,
            now_us,
            str(cancellation_row["cancellation_id"]),
            int(cancellation_row["version"]),
            str(CancellationState.ACTIVE),
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed("cancellation completed before it could be tightened")
    return version


def complete_member(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    cancellation_id: str,
    run_id: str,
    evidence: CompletionEvidence,
    now_us: int,
) -> None:
    """Move one active member to COMPLETED with evidence verified by the caller.

    The row stores canonical evidence and its digest together with the completion
    instant. It does not decide whether the evidence is sufficient; callers must
    evaluate blockers before invoking this write in the same transaction.

    Args:
        connection: Caller-owned cancellation progress or terminalization transaction.
        faults: Fault-injection port checked before the update.
        command: Command name used in the injection point, e.g. ``progress_cancellation``.
        cancellation_id: Owning cancellation operation identity.
        run_id: Member Run whose cancellation obligations have drained.
        evidence: Typed proof supporting completion, such as finalized Attempt and reaped-group evidence.
        now_us: Completion instant in microseconds.

    Raises:
        PreconditionFailed: If the named member does not remain ACTIVE.

    Returns:
        ``None`` after the state, timestamp, canonical evidence and digest are written.

    Example:
        After ``run-novel7-ch12-export`` has no unreaped group or open confirmable
        remote-stop doubt, progress records its verified completion evidence under
        ``cancel-novel7-ch12``; a duplicate completion is rejected as not active."""
    faults.check(f"{command}.complete_member")
    cursor = connection.execute(
        """
        UPDATE durable_cancellation_members
           SET candidacy_version = ?, state = ?, completed_at_us = ?, completion_evidence_json = ?,
               completion_evidence_digest = ?
         WHERE cancellation_id = ? AND run_id = ? AND state = ?
        """,
        (
            internals.candidacy_stamp(connection),
            str(CancellationState.COMPLETED),
            now_us,
            evidence.canonical(),
            evidence.digest(),
            cancellation_id,
            run_id,
            str(CancellationState.ACTIVE),
        ),
    )
    if cursor.rowcount != 1:
        raise PreconditionFailed(f"member ({cancellation_id!r}, {run_id!r}) is not active")


def complete_operation_if_drained(
    connection: sqlite3.Connection,
    faults: FaultPoints,
    *,
    command: str,
    cancellation_id: str,
    now_us: int,
) -> bool:
    """Complete an active operation only after every member has completed.

    Draining is derived from the member rows rather than a separate lifecycle state.
    Both the count and conditional state transition run on the caller's transaction.

    Args:
        connection: Caller-owned transaction that also writes the completion event.
        faults: Fault-injection port checked only when there are no active members.
        command: Command name used in the injection point, e.g. ``progress_cancellation``.
        cancellation_id: Operation whose active members are counted.
        now_us: Completion and update instant in microseconds.

    Returns:
        ``True`` only when this call changed ACTIVE to COMPLETED; ``False`` if members
        remain or another transaction already completed the operation.

    Example:
        When the root chapter Run and its export child are both COMPLETED, the
        progress command returns ``True`` and stamps ``cancel-novel7-ch12``; while
        either member is still active it returns ``False`` without completing it."""
    remaining = connection.execute(
        """
        SELECT COUNT(*) FROM durable_cancellation_members
         WHERE cancellation_id = ? AND state = ?
        """,
        (cancellation_id, str(CancellationState.ACTIVE)),
    ).fetchone()
    if int(remaining[0]):
        return False
    faults.check(f"{command}.complete_operation")
    cursor = connection.execute(
        """
        UPDATE durable_cancellations
           SET state = ?, completed_at_us = ?, updated_at_us = ?, version = version + 1
         WHERE cancellation_id = ? AND state = ?
        """,
        (
            str(CancellationState.COMPLETED),
            now_us,
            now_us,
            cancellation_id,
            str(CancellationState.ACTIVE),
        ),
    )
    return cursor.rowcount == 1


def member_completion_blockers(
    connection: sqlite3.Connection, *, cancellation_id: str, run_id: str
) -> tuple[str, ...]:
    """List persisted conditions that still prevent a member from completing.

    A direct member waits for its cutoff Attempt, local groups, outgoing ownership,
    and any required remote confirmation. A delegated member waits for its nested
    cancellation operation instead. This is a read-only projection within the
    caller's transaction.

    Args:
        connection: Caller-owned transaction used for all blocker reads.
        cancellation_id: Cancellation operation containing the member.
        run_id: Member Run being evaluated.

    Returns:
        Tuple of human-readable blocker reasons; an empty tuple means this member's
        persisted completion conditions are clear.

    Raises:
        PreconditionFailed: If the requested member row does not exist.

    Example:
        For a REMOTE_CONFIRMABLE chapter export with open reconciliation
        ``recon-export-12``, the result includes a remote-cancellation-unconfirmed
        blocker; after that doubt is resolved and local groups are reaped, it is empty."""
    row = connection.execute(
        """
        SELECT * FROM durable_cancellation_members
         WHERE cancellation_id = ? AND run_id = ?
        """,
        (cancellation_id, run_id),
    ).fetchone()
    if row is None:
        raise PreconditionFailed(f"member ({cancellation_id!r}, {run_id!r}) does not exist")
    blockers: list[str] = []
    delegated = row["delegated_cancellation_id"]
    if delegated is not None:
        state = connection.execute(
            "SELECT state FROM durable_cancellations WHERE cancellation_id = ?",
            (str(delegated),),
        ).fetchone()
        if state is None or CancellationState(str(state[0])) is CancellationState.ACTIVE:
            blockers.append("delegated cancellation is still active")
        return tuple(blockers)
    if internals.count_unreaped_groups(connection, run_id):
        blockers.append("an execution group is not reaped")
    if internals.count_unfinalized_attempts(connection, run_id):
        blockers.append("an attempt is not finalized")
    if internals.count_live_outgoing_ownership(connection, run_id):
        blockers.append("a live ownership edge remains")
    unconfirmed = unconfirmed_remote_cancellations(connection, run_id)
    if unconfirmed:
        blockers.append(
            "remote cancellation is unconfirmed; reconciliation "
            + ", ".join(unconfirmed)
            + " is open"
        )
    return tuple(blockers)


def unconfirmed_remote_cancellations(
    connection: sqlite3.Connection, run_id: str
) -> tuple[str, ...]:
    """List open remote-stop doubts that block a confirmable Run's member.

    Best-effort cancellation does not block local completion; its doubt remains
    available for reconciliation. Only rows for Runs whose persisted contract says
    REMOTE_CONFIRMABLE are returned.

    Args:
        connection: Caller-owned transaction used for the join and state filter.
        run_id: Run whose remote cancellation evidence is checked.

    Returns:
        Reconciliation identifiers in ascending order; empty when no open doubt
        blocks a confirmable member.

    Example:
        An unresolved ``REMOTE_UNCONFIRMED`` reconciliation ``recon-export-12``
        for ``run-novel7-ch12-export`` yields ``("recon-export-12",)``; resolving
        it removes the identifier from the next read."""
    rows = connection.execute(
        """
        SELECT r.reconciliation_id
          FROM durable_reconciliations AS r
          JOIN durable_runs AS u ON u.run_id = r.run_id
         WHERE r.run_id = ? AND r.state = ? AND r.reason_code = ?
           AND u.cap_cancellation = ?
         ORDER BY r.reconciliation_id
        """,
        (
            run_id,
            str(ReconciliationState.OPEN),
            str(ReconciliationReason.REMOTE_UNCONFIRMED),
            str(CancellationCapability.REMOTE_CONFIRMABLE),
        ),
    ).fetchall()
    return tuple(str(row[0]) for row in rows)


def remote_stop_deadlines(
    connection: sqlite3.Connection, run_id: str,
) -> tuple[tuple[str, int], ...]:
    """Read deadlines for open remote-stop doubts on a confirmable Run.

    Results are ordered by reconciliation identity so callers can make deterministic
    due-work decisions. A missing deadline violates the persisted contract needed
    to bound confirmation and is refused rather than silently treated as unbounded.

    Args:
        connection: Caller-owned transaction used for the reconciliation/Run join.
        run_id: Run whose remote-stop deadlines are requested.

    Returns:
        Ordered ``(reconciliation_id, deadline_at_us)`` pairs for open
        REMOTE_UNCONFIRMED doubts on a REMOTE_CONFIRMABLE Run.

    Raises:
        PreconditionFailed: If any matching doubt has no remote-stop deadline.

    Example:
        For chapter export doubt ``recon-export-12`` due at ``9_000_000``, the
        result is ``(("recon-export-12", 9_000_000),)``; once resolved it is empty."""
    rows = connection.execute(
        """
        SELECT r.reconciliation_id, r.remote_stop_deadline_at_us
          FROM durable_reconciliations AS r
          JOIN durable_runs AS u ON u.run_id = r.run_id
         WHERE r.run_id = ? AND r.state = 'OPEN'
           AND r.reason_code = 'REMOTE_UNCONFIRMED'
           AND u.cap_cancellation = 'REMOTE_CONFIRMABLE'
         ORDER BY r.reconciliation_id
        """,
        (run_id,),
    ).fetchall()
    if any(row[1] is None for row in rows):
        raise PreconditionFailed("a confirmable remote-stop doubt has no deadline")
    return tuple((str(row[0]), int(row[1])) for row in rows)
