"""The P1-P5 candidate queries, each with its own order, cursor and horizon.

There is deliberately no single "pending work" table. Each obligation is read
from the authoritative rows that carry it, so a projection can never become a
second truth that drifts from the state it summarises.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from durable_control.model.enums import (
    AttemptStage,
    CancellationState,
    DesiredStop,
    GroupStage,
    Observation,
    RunStage,
    WaitState,
)
from durable_control.persistence.queries.paging import Page, ScanWindow, page_of


@dataclass(frozen=True, slots=True)
class GroupCandidate:
    """An Execution Group a physical phase may need to act on.

    Args:
        execution_group_id: Stable group identity used by P3 physical effects.
        run_id: Logical Run owning the Attempt and group.
        attempt_id: Attempt whose execution the group contains.
        stage: Persisted containment lifecycle stage.
        desired_stop: Persisted stop intent, if the group is being stopped.
        observation: Last durable observation of the physical group.
        containment_ref: Backend handle used to inspect or stop the group.
        grace_deadline_at_us: Escalation deadline, if stop grace is active.
        retry_at_us: Earliest time another stop/observe operation may run.

    Example:
        P3 can receive a STOPPING group for a chapter extraction attempt with its
        stable containment reference and retry instant; it probes that same group
        rather than creating a replacement process.
    """

    execution_group_id: str
    run_id: str
    attempt_id: str
    stage: GroupStage
    desired_stop: DesiredStop
    observation: Observation
    containment_ref: str
    grace_deadline_at_us: int | None
    retry_at_us: int | None


@dataclass(frozen=True, slots=True)
class LeaseExpiryCandidate:
    """An Attempt whose startup handshake or lease deadline has arrived.

    Args:
        attempt_id: Attempt whose startup confirmation or lease is due.
        run_id: Run owning the Attempt.
        stage: CLAIMED for startup timeout or RUNNING for lease expiry.
        deadline_at_us: Persisted due instant that selected this candidate.

    Example:
        A CLAIMED chapter Attempt past its startup deadline is returned for P2
        sealing; deadline arrival alone does not prove its process exited.
    """

    attempt_id: str
    run_id: str
    stage: AttemptStage
    deadline_at_us: int


@dataclass(frozen=True, slots=True)
class CancellationMemberCandidate:
    """A cancellation Member due for another progress attempt.

    Args:
        cancellation_id: Active cancellation operation being drained.
        run_id: Member Run whose cancellation step is due.
        depth: Distance below the root; larger values are handled child-first.
        retry_at_us: Earliest next attempt to advance the member, or None if due.
        intervention_required: Whether a person must act before this member can
            progress.

    Example:
        Cancelling a chapter Run tree selects a due extraction child before its
        parent at the same retry instant; a member needing operator input is
        surfaced with ``intervention_required=True``.
    """

    cancellation_id: str
    run_id: str
    depth: int
    retry_at_us: int | None
    intervention_required: bool


@dataclass(frozen=True, slots=True)
class ResidueCandidate:
    """A Group and Attempt pair whose stages disagree, or that is ready to reap.

    Args:
        execution_group_id: Group identity used as the P4 repair cursor.
        attempt_id: Attempt associated with the physical group.
        run_id: Logical Run that owns both records.
        group_stage: Persisted group state seen by the query.
        attempt_stage: Persisted attempt state paired with the group.

    Example:
        A REAPED group paired with a FINALIZED attempt is selected as a residue
        so P4 can apply defensive repair rules instead of assuming normal order.
    """

    execution_group_id: str
    attempt_id: str
    run_id: str
    group_stage: GroupStage
    attempt_stage: AttemptStage


@dataclass(frozen=True, slots=True)
class WaitDeadlineCandidate:
    """An OPEN Wait whose deadline has arrived.

    Args:
        wait_id: OPEN member whose persisted deadline has arrived.
        waiter_run_id: Run owning and aggregating the round.
        generation: Current Wait generation selected by the query.
        deadline_at_us: Due instant in the persisted clock domain.

    Example:
        For an author-approval Wait that times out, P4 gets this identity and
        generation then lets the settlement command choose the timeout answer.
    """

    wait_id: str
    waiter_run_id: str
    generation: int
    deadline_at_us: int


@dataclass(frozen=True, slots=True)
class RetryExpiryCandidate:
    """A Run holding an arrangement past its recovery deadline.

    Args:
        run_id: Run carrying the pending recovery arrangement.
        recovery_deadline_at_us: Exclusive last admission boundary; at or after
            this instant the claim gate refuses a new retry.
        retry_source_attempt_id: Sealed Attempt whose recovery decision created
            the pending arrangement.

    Example:
        At ``now_us == recovery_deadline_at_us``, P4 selects the retry for expiry,
        matching the claim command's ``now_us >= deadline`` refusal.
    """

    run_id: str
    recovery_deadline_at_us: int
    retry_source_attempt_id: str


@dataclass(frozen=True, slots=True)
class TerminalObligationCandidate:
    """A Run that has not yet discharged its terminal obligations.

    Args:
        run_id: Run still requiring finalization or cancellation completion.
        stage: FINALIZING or CANCELLING state selecting its terminal path.
        updated_at_us: Last persisted Run update; oldest obligations scan first.

    Example:
        A FINALIZING chapter Run remains a P4 candidate until its terminal
        record/event commit moves it to TERMINAL.
    """

    run_id: str
    stage: RunStage
    updated_at_us: int


@dataclass(frozen=True, slots=True)
class ClaimCandidate:
    """A READY Run in claim order. Every gate is re-checked inside ``claim_run``.

    Args:
        run_id: READY Run offered to P5, not yet admitted for execution.
        priority: Persisted priority; larger values precede smaller values.
        created_at_us: Creation instant used after priority for stable ordering.
        retry_not_before_at_us: Recovery retry's earliest claim instant, or None
            for a non-retry Run.
        adapter_id: Trusted registered binding identifier for execution.
        adapter_version: Exact binding version to use at claim time.

    Example:
        Priority 10 precedes priority 4; tied chapter Runs use creation instant
        then Run id. P5 still rechecks backoff, cancellation, adapter and prior
        execution cleanup in the claim transaction.
    """

    run_id: str
    priority: int
    created_at_us: int
    retry_not_before_at_us: int | None
    adapter_id: str
    adapter_version: str


def local_host_groups(
    connection: sqlite3.Connection,
    *,
    host_instance_id: str,
    window: ScanWindow = ScanWindow(),
) -> Page[GroupCandidate]:
    """Return this host's groups that still require physical reconciliation.

    Args:
        connection: Read connection for the authoritative Execution Group rows.
        host_instance_id: Host instance whose non-reaped groups must be reconciled.
        window: Stable group-id cursor and membership horizon for this P1 scan.

    Returns:
        Page of non-REAPED groups owned by this host, ordered by group id.

    Example:
        After restart, the host scans groups under its own instance id and observes
        an ALLOCATING chapter extraction group left by a crash before process setup."""
    cursor = _cursor_text(window, 0, "")
    clause, params = _generation(window, version_column="candidacy_version")
    rows = connection.execute(
        """
        SELECT execution_group_id, run_id, attempt_id, stage, desired_stop,
               observation, containment_ref, grace_deadline_at_us, retry_at_us
          FROM durable_execution_groups
         WHERE host_instance_id = ? AND stage <> ? AND execution_group_id > ?
           AND {generation}
         ORDER BY execution_group_id
         LIMIT ?
        """.format(generation=clause),
        (host_instance_id, str(GroupStage.REAPED), cursor, *params, window.scan_limit),
    ).fetchall()
    return page_of(
        tuple(_to_group_candidate(row) for row in rows),
        scan_limit=window.scan_limit,
        cursor_of=lambda item: (item.execution_group_id,),
    )


def expiring_startups(
    connection: sqlite3.Connection,
    *,
    now_us: int,
    window: ScanWindow = ScanWindow(),
) -> Page[LeaseExpiryCandidate]:
    """Return CLAIMED Attempts whose worker startup deadline is due.

    The startup deadline bounds the handshake gate; its arrival does not prove the
    physical process exited. P2 may seal the Attempt and request stop, while P3 must
    still observe containment before the Run's execution position is released.

    Args:
        connection: Read connection for authoritative Attempt rows.
        now_us: One injected cycle instant in Unix microseconds.
        window: Scan cursor/horizons for the ``(startup_deadline_at_us, attempt_id)`` order.

    Returns:
        Page of CLAIMED startup candidates ordered by deadline then Attempt id.

    Example:
        A chapter worker still CLAIMED at its persisted 10-second startup deadline
        is selected for sealing; its group remains for physical stop/observation."""
    deadline, attempt_id = _cursor_pair(window)
    clause, params = _generation(
        window,
        version_column="candidacy_version",
        due_column="startup_deadline_at_us",
        now_us=now_us,
    )
    rows = connection.execute(
        """
        SELECT attempt_id, run_id, stage, startup_deadline_at_us AS deadline_at_us
          FROM durable_attempts
         WHERE stage = ?
           AND (startup_deadline_at_us, attempt_id) > (?, ?)
           AND {generation}
         ORDER BY startup_deadline_at_us, attempt_id
         LIMIT ?
        """.format(generation=clause),
        (str(AttemptStage.CLAIMED), deadline, attempt_id, *params, window.scan_limit),
    ).fetchall()
    return _lease_page(rows, window)


def expiring_leases(
    connection: sqlite3.Connection,
    *,
    now_us: int,
    window: ScanWindow = ScanWindow(),
) -> Page[LeaseExpiryCandidate]:
    """Return CLAIMED or RUNNING Attempts whose lease expiry is due.

    Lease expiry removes the worker's right to write; it is not a death certificate.
    The physical group remains authoritative until a proven-empty observation.

    Args:
        connection: Read connection for authoritative Attempt rows.
        now_us: Injected cycle instant in Unix microseconds.
        window: Scan cursor/horizons for the ``(lease_expires_at_us, attempt_id)`` order.

    Returns:
        Page of expired lease candidates ordered by expiry then Attempt id.

    Example:
        When a chapter extraction worker's lease expires, P2 withdraws its fence;
        P3 still probes its containment group before another Attempt can be claimed."""
    deadline, attempt_id = _cursor_pair(window)
    clause, params = _generation(
        window,
        version_column="candidacy_version",
        due_column="lease_expires_at_us",
        now_us=now_us,
    )
    rows = connection.execute(
        """
        SELECT attempt_id, run_id, stage, lease_expires_at_us AS deadline_at_us
          FROM durable_attempts
         WHERE stage IN (?, ?)
           AND (lease_expires_at_us, attempt_id) > (?, ?)
           AND {generation}
         ORDER BY lease_expires_at_us, attempt_id
         LIMIT ?
        """.format(generation=clause),
        (
            str(AttemptStage.CLAIMED),
            str(AttemptStage.RUNNING),
            deadline,
            attempt_id,
            *params,
            window.scan_limit,
        ),
    ).fetchall()
    return _lease_page(rows, window)


def cancellation_members_to_progress(
    connection: sqlite3.Connection,
    *,
    now_us: int,
    window: ScanWindow = ScanWindow(),
) -> Page[CancellationMemberCandidate]:
    """Return active cancellation members eligible for another progress step.

    Within one retry instant, deeper child Runs come first so an owner is not
    completed while it still owns child work.

    Args:
        connection: Read connection for active cancellation/member rows.
        now_us: Injected cycle instant used to exclude members not yet due.
        window: Cursor and bounds for ``(retry_at_us, cancellation_id, -depth, run_id)``.

    Returns:
        Page of due members in retry order, child-first at the same instant.

    Example:
        Draining a chapter cancellation processes its extraction child before the
        parent chapter Run when both members share the same retry instant."""
    retry_at, cancellation_id, negated_depth, run_id = _cursor_quad(window)
    clause, params = _generation(
        window,
        version_column="candidacy_version",
        due_column="COALESCE(retry_at_us, 0)",
        now_us=now_us,
    )
    rows = connection.execute(
        """
        SELECT cancellation_id, run_id, depth, retry_at_us, intervention_required
          FROM durable_cancellation_members
         WHERE state = ?
           AND (COALESCE(retry_at_us, 0), cancellation_id, -depth, run_id) > (?, ?, ?, ?)
           AND {generation}
         ORDER BY COALESCE(retry_at_us, 0), cancellation_id, -depth, run_id
         LIMIT ?
        """.format(generation=clause),
        (
            str(CancellationState.ACTIVE),
            retry_at,
            cancellation_id,
            negated_depth,
            run_id,
            *params,
            window.scan_limit,
        ),
    ).fetchall()
    candidates = tuple(
        CancellationMemberCandidate(
            cancellation_id=str(row["cancellation_id"]),
            run_id=str(row["run_id"]),
            depth=int(row["depth"]),
            retry_at_us=None if row["retry_at_us"] is None else int(row["retry_at_us"]),
            intervention_required=bool(int(row["intervention_required"])),
        )
        for row in rows
    )
    return page_of(
        candidates,
        scan_limit=window.scan_limit,
        cursor_of=lambda item: (
            item.retry_at_us or 0,
            item.cancellation_id,
            -item.depth,
            item.run_id,
        ),
    )


def groups_to_stop_or_observe(
    connection: sqlite3.Connection,
    *,
    now_us: int,
    window: ScanWindow = ScanWindow(),
) -> Page[GroupCandidate]:
    """Return groups with a stop intent or an outstanding empty-proof obligation.

    Args:
        connection: Read connection for Execution Group rows.
        now_us: Injected cycle instant used to filter retry/grace deadlines.
        window: Cursor and bounds for ``(retry_at_us, execution_group_id)``.

    Returns:
        Page of stop/observation candidates ordered by retry instant then group id.

    Example:
        A chapter extraction group in STOPPING with a due retry is returned so P3
        can reissue stop or collect an empty observation against the same reference."""
    retry_at, group_id = _cursor_pair(window)
    clause, params = _generation(
        window,
        version_column="candidacy_version",
        due_column="COALESCE(retry_at_us, 0)",
        now_us=now_us,
    )
    rows = connection.execute(
        """
        SELECT execution_group_id, run_id, attempt_id, stage, desired_stop,
               observation, containment_ref, grace_deadline_at_us, retry_at_us
          FROM durable_execution_groups
         WHERE stage <> ?
           AND (COALESCE(retry_at_us, 0), execution_group_id) > (?, ?)
           AND {generation}
         ORDER BY COALESCE(retry_at_us, 0), execution_group_id
         LIMIT ?
        """.format(generation=clause),
        (str(GroupStage.REAPED), retry_at, group_id, *params, window.scan_limit),
    ).fetchall()
    return page_of(
        tuple(_to_group_candidate(row) for row in rows),
        scan_limit=window.scan_limit,
        cursor_of=lambda item: (item.retry_at_us or 0, item.execution_group_id),
    )


def finalize_residue(
    connection: sqlite3.Connection,
    *,
    window: ScanWindow = ScanWindow(),
) -> Page[ResidueCandidate]:
    """Return Group/Attempt pairs P4 must inspect for terminal cleanup.

    The query includes ordinary completed pairs awaiting reap and stage combinations
    that require defensive repair; callers must let the finalize command apply its
    transactional invariants rather than infer a repair from these rows alone.

    Args:
        connection: Read connection for paired Group and Attempt state.
        window: Scan cursor and bound for stable execution-group ordering.

    Returns:
        Page of residue candidates ordered by group id.

    Example:
        A reaped chapter process with a sealed Attempt is selected so P4 can publish
        finalization only after validating the Attempt/Group pair."""
    cursor = _cursor_text(window, 0, "")
    clause, params = _generation(
        window, version_column="MAX(g.candidacy_version, a.candidacy_version)"
    )
    rows = connection.execute(
        """
        SELECT g.execution_group_id, g.attempt_id, g.run_id,
               g.stage AS group_stage, a.stage AS attempt_stage
          FROM durable_execution_groups AS g
          JOIN durable_attempts AS a ON a.attempt_id = g.attempt_id
         WHERE ((g.stage = ? AND a.stage <> ?) OR (g.stage <> ? AND a.stage = ?))
           AND g.execution_group_id > ?
           AND {generation}
         ORDER BY g.execution_group_id
         LIMIT ?
        """.format(generation=clause),
        (
            str(GroupStage.REAPED),
            str(AttemptStage.FINALIZED),
            str(GroupStage.REAPED),
            str(AttemptStage.SEALED),
            cursor,
            *params,
            window.scan_limit,
        ),
    ).fetchall()
    candidates = tuple(
        ResidueCandidate(
            execution_group_id=str(row["execution_group_id"]),
            attempt_id=str(row["attempt_id"]),
            run_id=str(row["run_id"]),
            group_stage=GroupStage(str(row["group_stage"])),
            attempt_stage=AttemptStage(str(row["attempt_stage"])),
        )
        for row in rows
    )
    return page_of(
        candidates,
        scan_limit=window.scan_limit,
        cursor_of=lambda item: (item.execution_group_id,),
    )


def waits_past_deadline(
    connection: sqlite3.Connection,
    *,
    now_us: int,
    window: ScanWindow = ScanWindow(),
) -> Page[WaitDeadlineCandidate]:
    """Return OPEN current-generation Waits whose deadlines have arrived.

    For TIMER the deadline is its condition; for other Wait kinds it is a timeout.
    This query identifies due members only; settlement chooses the typed answer.

    Args:
        connection: Read connection for Wait rows and owning Run generation.
        now_us: Injected cycle instant in Unix microseconds.
        window: Cursor and bounds for ``(deadline_at_us, wait_id)``.

    Returns:
        Page of due Wait candidates ordered by deadline then Wait id.

    Example:
        A chapter's expired author-approval Wait is selected for timeout settlement;
        an expired TIMER Wait is instead eligible for its timer condition result."""
    deadline, wait_id = _cursor_pair(window)
    clause, params = _generation(
        window,
        version_column="candidacy_version",
        due_column="deadline_at_us",
        now_us=now_us,
    )
    rows = connection.execute(
        """
        SELECT wait_id, waiter_run_id, generation, deadline_at_us
          FROM durable_waits
         WHERE state = ? AND deadline_at_us IS NOT NULL
           AND (deadline_at_us, wait_id) > (?, ?)
           AND {generation}
         ORDER BY deadline_at_us, wait_id
         LIMIT ?
        """.format(generation=clause),
        (str(WaitState.OPEN), deadline, wait_id, *params, window.scan_limit),
    ).fetchall()
    candidates = tuple(
        WaitDeadlineCandidate(
            wait_id=str(row["wait_id"]),
            waiter_run_id=str(row["waiter_run_id"]),
            generation=int(row["generation"]),
            deadline_at_us=int(row["deadline_at_us"]),
        )
        for row in rows
    )
    return page_of(
        candidates,
        scan_limit=window.scan_limit,
        cursor_of=lambda item: (item.deadline_at_us, item.wait_id),
    )


def expiring_retry_arrangements(
    connection: sqlite3.Connection,
    *,
    now_us: int,
    window: ScanWindow = ScanWindow(),
) -> Page[RetryExpiryCandidate]:
    """Return recovery arrangements at or beyond their admission deadline.

    The deadline is closed: equality means the claim gate will refuse a new retry.

    Args:
        connection: Read connection for Run recovery arrangement rows.
        now_us: Injected cycle instant in Unix microseconds.
        window: Cursor and bounds for ``(recovery_deadline_at_us, run_id)``.

    Returns:
        Page of expired arrangements ordered by deadline then Run id.

    Example:
        A chapter retry with deadline 90 is selected at ``now_us=90`` and cannot be
        claimed at that instant, matching ``claim_run``'s exclusive deadline gate."""
    deadline, run_id = _cursor_pair(window)
    clause, params = _generation(
        window,
        version_column="candidacy_version",
        due_column="recovery_deadline_at_us",
        now_us=now_us,
    )
    rows = connection.execute(
        """
        SELECT run_id, recovery_deadline_at_us, retry_source_attempt_id
          FROM durable_runs
         WHERE retry_source_attempt_id IS NOT NULL
           AND recovery_deadline_at_us IS NOT NULL
           AND (recovery_deadline_at_us, run_id) > (?, ?)
           AND {generation}
         ORDER BY recovery_deadline_at_us, run_id
         LIMIT ?
        """.format(generation=clause),
        (deadline, run_id, *params, window.scan_limit),
    ).fetchall()
    candidates = tuple(
        RetryExpiryCandidate(
            run_id=str(row["run_id"]),
            recovery_deadline_at_us=int(row["recovery_deadline_at_us"]),
            retry_source_attempt_id=str(row["retry_source_attempt_id"]),
        )
        for row in rows
    )
    return page_of(
        candidates,
        scan_limit=window.scan_limit,
        cursor_of=lambda item: (item.recovery_deadline_at_us, item.run_id),
    )


def runs_with_terminal_obligations(
    connection: sqlite3.Connection,
    *,
    window: ScanWindow = ScanWindow(),
) -> Page[TerminalObligationCandidate]:
    """Return Runs that still owe finalization or cancellation completion.

    Args:
        connection: Read connection for durable Run rows.
        window: Cursor and membership horizon for ``(updated_at_us, run_id)`` order.

    Returns:
        Page of FINALIZING/CANCELLING Runs, oldest update first then Run id.

    Example:
        A chapter Run left FINALIZING after its Attempt was sealed remains visible
        to P4 until its terminal record and event are committed."""
    updated_at, run_id = _cursor_pair(window)
    clause, params = _generation(window, version_column="candidacy_version")
    rows = connection.execute(
        """
        SELECT run_id, stage, updated_at_us
          FROM durable_runs
         WHERE stage IN (?, ?) AND (updated_at_us, run_id) > (?, ?)
           AND {generation}
         ORDER BY updated_at_us, run_id
         LIMIT ?
        """.format(generation=clause),
        (
            str(RunStage.FINALIZING),
            str(RunStage.CANCELLING),
            updated_at,
            run_id,
            *params,
            window.scan_limit,
        ),
    ).fetchall()
    candidates = tuple(
        TerminalObligationCandidate(
            run_id=str(row["run_id"]),
            stage=RunStage(str(row["stage"])),
            updated_at_us=int(row["updated_at_us"]),
        )
        for row in rows
    )
    return page_of(
        candidates,
        scan_limit=window.scan_limit,
        cursor_of=lambda item: (item.updated_at_us, item.run_id),
    )


def claimable_runs(
    connection: sqlite3.Connection,
    *,
    window: ScanWindow = ScanWindow(),
) -> Page[ClaimCandidate]:
    """Return READY Runs in their candidate claim order.

    This is not an admission decision. Backoff, retry deadlines/budgets, active
    cancellation, adapter availability and prior-execution cleanup are rechecked by
    the claim transaction because the scan can become stale before it commits.

    Args:
        connection: Read connection for READY Run and adapter binding rows.
        window: Cursor and bounds for descending priority then creation/id order.

    Returns:
        Page of candidates in claim order, highest priority first.

    Example:
        A READY chapter Run appears in this page, but if its previous extraction
        process group is not REAPED, ``claim_run`` rejects it without creating an
        overlapping Attempt."""
    priority, created_at, run_id = _cursor_triple(window)
    clause, params = _generation(window, version_column="candidacy_version")
    rows = connection.execute(
        """
        SELECT run_id, priority, created_at_us, retry_not_before_at_us,
               adapter_id, adapter_version
          FROM durable_runs
         WHERE stage = ?
           AND (priority < ?
                OR (priority = ? AND (created_at_us, run_id) > (?, ?)))
           AND {generation}
         ORDER BY priority DESC, created_at_us, run_id
         LIMIT ?
        """.format(generation=clause),
        (
            str(RunStage.READY),
            priority,
            priority,
            created_at,
            run_id,
            *params,
            window.scan_limit,
        ),
    ).fetchall()
    candidates = tuple(
        ClaimCandidate(
            run_id=str(row["run_id"]),
            priority=int(row["priority"]),
            created_at_us=int(row["created_at_us"]),
            retry_not_before_at_us=(
                None
                if row["retry_not_before_at_us"] is None
                else int(row["retry_not_before_at_us"])
            ),
            adapter_id=str(row["adapter_id"]),
            adapter_version=str(row["adapter_version"]),
        )
        for row in rows
    )
    return page_of(
        candidates,
        scan_limit=window.scan_limit,
        cursor_of=lambda item: (item.priority, item.created_at_us, item.run_id),
    )


# --------------------------------------------------------------------------- #
# Generation membership
# --------------------------------------------------------------------------- #


def _generation(
    window: ScanWindow,
    *,
    version_column: str,
    due_column: str | None = None,
    now_us: int | None = None,
) -> tuple[str, tuple[int, ...]]:
    """Build the SQL membership predicate and bound values for one scan generation.

    Column expressions are module-owned SQL literals, never caller input. A normal
    window selects its current-generation side; ``beyond_horizon`` probes for work
    that belongs to the next generation but is due now.

    Args:
        window: ScanWindow fixing the version/time horizons and probe direction.
        version_column: Internal expression for the row's candidacy version.
        due_column: Internal due-time expression for time-driven queries, or None.
        now_us: Required injected cycle instant when ``due_column`` is supplied.

    Returns:
        SQL predicate plus positional integer parameters for the query.

    Raises:
        ValueError: If a time-driven query omits its cycle instant.

    Example:
        A normal deadline scan with due horizon 450 and cycle time 500 binds 450;
        its beyond-horizon probe can find a candidate due by 500 but newer than the
        captured candidacy version."""
    version = window.version_bound()
    if due_column is None:
        comparison = ">" if window.beyond_horizon else "<="
        return f"{version_column} {comparison} ?", (version,)
    if now_us is None:
        raise ValueError("a time-driven stream must supply the cycle instant")
    if window.beyond_horizon:
        due_horizon = now_us if window.due_horizon_us is None else window.due_horizon_us
        return (
            f"{due_column} <= ? AND ({version_column} > ? OR {due_column} > ?)",
            (now_us, version, due_horizon),
        )
    return (
        f"{due_column} <= ? AND {version_column} <= ?",
        (window.due_bound(now_us), version),
    )


# --------------------------------------------------------------------------- #
# Cursor decoding
# --------------------------------------------------------------------------- #


def _cursor_text(window: ScanWindow, index: int, default: str) -> str:
    """Read a text key from the window cursor or use its start value.

    Args:
        window: ScanWindow holding an optional resume key.
        index: Position of the text component in that key.
        default: Start-of-scan text value when there is no cursor.

    Returns:
        Cursor component converted to text, or ``default`` when no cursor exists.

    Example:
        A group-id scan starts at ``""``; after group ``group-ch12-attempt1`` it
        resumes from that persisted group identity."""
    if window.cursor is None:
        return default
    return str(window.cursor[index])


def _cursor_pair(window: ScanWindow) -> tuple[int, str]:
    """Decode a two-part numeric/id cursor used by deadline-ordered scans.

    Args:
        window: ScanWindow carrying the previous ``(instant, id)`` key.

    Returns:
        Integer instant and string identity; ``(-1, "")`` starts before real rows.

    Example:
        After Wait ``wait-alias-review`` due at 500, the cursor is ``(500,
        "wait-alias-review")`` so the next page is strictly later in SQL order."""
    if window.cursor is None:
        return -1, ""
    return int(window.cursor[0]), str(window.cursor[1])  # type: ignore[arg-type]


def _cursor_triple(window: ScanWindow) -> tuple[int, int, str]:
    """Decode a priority/creation-time/Run-id claim cursor.

    Args:
        window: ScanWindow carrying the previous claim-order key.

    Returns:
        Priority, creation instant, and Run id in the SQL order's cursor shape.

    Example:
        After claiming the first page through ``run-novel7-ch12`` at priority 10,
        the next query resumes after that candidate without repeating it."""
    if window.cursor is None:
        return 2**62, -1, ""
    return (
        int(window.cursor[0]),  # type: ignore[arg-type]
        int(window.cursor[1]),  # type: ignore[arg-type]
        str(window.cursor[2]),
    )


def _cursor_quad(window: ScanWindow) -> tuple[int, str, int, str]:
    """Decode the cancellation member's four-part retry/depth cursor.

    Args:
        window: ScanWindow carrying the previous cancellation-order key.

    Returns:
        Retry instant, cancellation id, negated depth and Run id; the default key
        begins before all real rows.

    Example:
        At one retry instant, negated depth makes a child Run sort ahead of its
        owner, while cancellation id and Run id keep ties deterministic."""
    if window.cursor is None:
        return -1, "", -(2**62), ""
    return (
        int(window.cursor[0]),  # type: ignore[arg-type]
        str(window.cursor[1]),
        int(window.cursor[2]),  # type: ignore[arg-type]
        str(window.cursor[3]),
    )


def _to_group_candidate(row: sqlite3.Row) -> GroupCandidate:
    """Convert one selected Execution Group row into the P3 candidate contract.

    Args:
        row: SQLite row containing the selected Group's state and containment data.

    Returns:
        GroupCandidate with typed stage, stop intent and observation values.

    Example:
        A stored STOPPING group is reconstructed with its containment reference
        and retry/grace instants so P3 can observe the same physical object."""
    return GroupCandidate(
        execution_group_id=str(row["execution_group_id"]),
        run_id=str(row["run_id"]),
        attempt_id=str(row["attempt_id"]),
        stage=GroupStage(str(row["stage"])),
        desired_stop=DesiredStop(str(row["desired_stop"])),
        observation=Observation(str(row["observation"])),
        containment_ref=str(row["containment_ref"]),
        grace_deadline_at_us=(
            None if row["grace_deadline_at_us"] is None else int(row["grace_deadline_at_us"])
        ),
        retry_at_us=None if row["retry_at_us"] is None else int(row["retry_at_us"]),
    )


def _lease_page(
    rows: list[sqlite3.Row], window: ScanWindow
) -> Page[LeaseExpiryCandidate]:
    """Build a page of startup/lease-expiry candidates from selected Attempt rows.

    Args:
        rows: Query rows with attempt id, Run id, stage and aliased due instant.
        window: ScanWindow whose limit and paging cursor apply to those rows.

    Returns:
        Page of typed lease candidates resumable by ``(deadline_at_us, attempt_id)``.

    Example:
        The startup query aliases ``startup_deadline_at_us`` as the due instant;
        this helper preserves that instant on each CLAIMED candidate for P2."""
    candidates = tuple(
        LeaseExpiryCandidate(
            attempt_id=str(row["attempt_id"]),
            run_id=str(row["run_id"]),
            stage=AttemptStage(str(row["stage"])),
            deadline_at_us=int(row["deadline_at_us"]),
        )
        for row in rows
    )
    return page_of(
        candidates,
        scan_limit=window.scan_limit,
        cursor_of=lambda item: (item.deadline_at_us, item.attempt_id),
    )


@dataclass(frozen=True, slots=True)
class FailedOwnerChild:
    """One direct edge awaiting cancellation, ordered by failure and unique child."""
    owner_id: str
    run_id: str
    failed_at: int


_FAILED_EDGE = """
    FROM durable_runs AS p
    JOIN durable_run_ownership AS o ON p.run_id=o.owner_run_id
    WHERE p.stage='FINALIZING' AND p.verdict='FAILURE' AND o.state='LIVE'
    AND NOT EXISTS (SELECT 1 FROM durable_cancellation_members AS m
                    WHERE m.run_id=o.owned_run_id AND m.state='ACTIVE')
"""


def failed_owner_children(connection: sqlite3.Connection, *, window: ScanWindow) -> Page[FailedOwnerChild]:
    """Scan failure obligations without traversing lineage, notifications or Wait edges."""
    clause, params = _generation(window, version_column="p.candidacy_version")
    rows = connection.execute(
        f"SELECT p.run_id, o.owned_run_id, p.verdict_at_us {_FAILED_EDGE}"
        f" AND (p.verdict_at_us,o.owned_run_id) > (?,?) AND {clause} "
        "ORDER BY p.verdict_at_us,o.owned_run_id LIMIT ?",
        (*_cursor_pair(window), *params, window.scan_limit))
    return page_of(tuple(FailedOwnerChild(*row) for row in rows), scan_limit=window.scan_limit,
                   cursor_of=lambda item: (item.failed_at, item.run_id))


def still_owned_after_failure(connection: sqlite3.Connection, edge: FailedOwnerChild) -> bool:
    """Recheck a scan result inside the cancellation writer's transaction."""
    return connection.execute(f"SELECT 1 {_FAILED_EDGE}"
        " AND p.run_id=? AND o.owned_run_id=? AND p.verdict_at_us=?",
        (edge.owner_id, edge.run_id, edge.failed_at)).fetchone() is not None
