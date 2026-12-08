"""P6: one consistent projection, and the one decision the Driver acts on.

This phase advances nothing. Its only job is to say, truthfully, which of four
things is true — and its hardest requirement is negative: it must never say IDLE
when it does not know. A read that failed, a phase whose own judgement went
unsound, and a system holding an open reconciliation are three different answers,
and collapsing any of them into "nothing to do" would stop the Driver from ever
coming back.

The counter-pressure is the opposite mistake. A cycle that keeps reporting NOW
while nothing is actually committing is a busy loop wearing the right label, so a
run of such cycles is demoted: to BLOCKED when something typed is waiting on the
outside world, and otherwise to LATER with a backoff.
"""

from __future__ import annotations

import sqlite3

from durable_control.model.reconciliation import ReconciliationCloser
from durable_control.engine.context import CycleContext, EngineLimits
from durable_control.engine.report import (
    Blocker,
    BlockerKind,
    CycleReport,
    Disposition,
    HostState,
    PhaseOutcome,
)
from durable_control.persistence.queries import lookups
from durable_control.persistence.queries.progress import ProgressSnapshot, read_progress
from durable_control.persistence.queries.snapshot import consistent_read


def classify(
    connection: sqlite3.Connection,
    context: CycleContext,
    outcomes: tuple[PhaseOutcome, ...],
    *,
    consecutive_idle_now: int,
) -> CycleReport:
    """Take the projection and decide what the Driver should do.

    Args:
        connection: Read connection used to take the consistent progress and
            blocker projection for this report.
        context: Immutable P0 boundary for this cycle, including its entry
            activity version, host state, claim gate, clock instant, and limits.
        outcomes: Results of phases that ran in this cycle, in phase order.
        consecutive_idle_now: Number of preceding NOW cycles without durable
            progress; this cycle is not included yet.

    Returns:
        CycleReport containing the trusted snapshot, typed blockers, phase
        outcomes and the disposition the Driver should act on.

    Raises:
        sqlite3.Error: If a blocker projection cannot be read. The Engine turns
        this into an untrusted report rather than letting it escape.
        DurableControlError: Likewise.

    Example:
        With one READY chapter Run still in backlog, no commit this cycle, and the
        prior ``consecutive_idle_now`` already at ``context.limits.no_progress_ticks``,
        classification chooses LATER; a typed external blocker makes it BLOCKED.
    """
    # One read transaction for the whole projection: the version, every count
    # and every blocker describe the same database instant, or the report is
    # not evidence of anything.
    with consistent_read(connection):
        snapshot = read_progress(connection)
        blockers, waived = _blockers(connection, context, outcomes, snapshot)
    trusted = (
        snapshot.trusted
        and not any(outcome.untrusted_failure for outcome in outcomes)
        and not any(blocker.kind in _INTEGRITY_FAULTS for blocker in blockers)
    )
    activity_version = snapshot.activity_version if snapshot.trusted else None
    durable_progress = (
        trusted
        and activity_version is not None
        and activity_version > context.entry_activity_version
    )
    backlog = any(outcome.has_backlog for outcome in outcomes)
    disposition = _disposition(
        trusted=trusted,
        backlog=backlog,
        durable_progress=durable_progress,
        consecutive_idle_now=consecutive_idle_now,
        limit=context.limits.no_progress_ticks,
        blockers=blockers,
        snapshot=snapshot,
    )
    return CycleReport(
        cycle_now_us=context.cycle_now_us,
        host_state=context.host_state,
        disposition=disposition,
        trusted=trusted,
        activity_version=activity_version,
        entry_activity_version=context.entry_activity_version,
        durable_progress=durable_progress,
        immediate_backlog=backlog,
        next_wakeup_at_us=_next_wakeup(snapshot, context, disposition),
        claim_allowed=context.claim.allowed,
        snapshot=snapshot,
        phases=outcomes,
        blockers=blockers,
        waived_effects=waived,
        failures=tuple(
            failure for outcome in outcomes for failure in outcome.failures
        ),
        categories=_categories(backlog=backlog, blockers=blockers, snapshot=snapshot),
    )


def _categories(
    *, backlog: bool, blockers: tuple[Blocker, ...], snapshot: ProgressSnapshot
) -> frozenset[Disposition]:
    """Return every category of obligation present, independent of the choice.

    Args:
        backlog: Whether a phase reports immediately claimable work after this
            cycle.
        blockers: Typed conditions that prevent autonomous progress, such as an
            open human Wait or unresolved reconciliation.
        snapshot: Consistent P6 projection used to determine due work and idle.

    Returns:
        Frozenset of applicable non-terminal categories among NOW, LATER, and BLOCKED;
        IDLE and DEGRADED are selected dispositions and are not categories here.

    Example:
        A READY chapter Run with a due retry and a human alias-review Wait
        yields ``{Disposition.NOW, Disposition.LATER, Disposition.BLOCKED}``.
    """
    present: set[Disposition] = set()
    if backlog:
        present.add(Disposition.NOW)
    if snapshot.next_wakeup_at_us is not None:
        present.add(Disposition.LATER)
    if blockers:
        present.add(Disposition.BLOCKED)
    return frozenset(present)


def degraded_report(
    *,
    reason: str,
    cycle_now_us: int,
    host_state: HostState,
    limits: EngineLimits,
) -> CycleReport:
    """Render the report of a cycle whose boundary could not be fixed.

        P0 failing means no version horizon, so no phase ran. The report says so:
        untrusted, admission closed, DEGRADED with a bounded backoff, and no claim
        about what is or is not owed. Both versions are unknown and are ``None``.

    Args:
        reason: P0 boundary-read failure text retained in the untrusted snapshot.
        cycle_now_us: Injected clock instant at cycle start, in Unix microseconds.
        host_state: Host lifecycle observed for this attempted cycle.
        limits: Engine limits supplying the bounded degraded backoff.

    Returns:
        DEGRADED CycleReport with unknown activity versions, claims closed,
        no phase outcomes, and ``next_wakeup_at_us`` set to the configured
        backoff from ``cycle_now_us``.

    Example:
        If P0 cannot read the activity version at cycle time
        ``1_800_000_000_000_000`` and degraded backoff is ``250_000`` us, the
        report is untrusted DEGRADED and wakes at ``1_800_000_000_250_000``.
    """
    snapshot = ProgressSnapshot(activity_version=-1, trusted=False, failure=reason)
    return CycleReport(
        cycle_now_us=cycle_now_us,
        host_state=host_state,
        disposition=Disposition.DEGRADED,
        trusted=False,
        activity_version=None,
        entry_activity_version=None,
        durable_progress=False,
        immediate_backlog=False,
        next_wakeup_at_us=cycle_now_us + limits.degraded_backoff_us,
        claim_allowed=False,
        snapshot=snapshot,
        blockers=(
            Blocker(kind=BlockerKind.UNTRUSTED_PROJECTION, subject="P0", detail=reason),
        ),
    )


def untrusted_projection_report(
    context: CycleContext, outcomes: tuple[PhaseOutcome, ...], *, reason: str
) -> CycleReport:
    """Render the report of a cycle whose P6 projection could not be taken.

        The phases ran and their outcomes are kept, but nothing can be said about
        what remains owed, so the cycle is DEGRADED with a bounded backoff. Returning
        this instead of raising is the point: a caller left to guess from an
        exception would have to invent a disposition. P0's boundary was read and is
        kept; only the projection's version is unknown.

    Args:
        context: P0 boundary already fixed for the cycle; its entry version and
            claim gate remain trustworthy even though P6 failed.
        outcomes: Phase results retained for diagnostics and failure reporting.
        reason: Projection-read failure text stored in the untrusted snapshot.

    Returns:
        DEGRADED report with the original boundary, retained phase outcomes,
        the same claim_allowed value recorded at P0, no trusted activity version,
        and a bounded wakeup based on the cycle instant.

    Example:
        If a cycle ran P1–P5 but the P6 projection query fails, their outcomes
        remain in the report while the disposition is DEGRADED and the next
        wakeup uses ``context.limits.degraded_backoff_us``.
    """
    snapshot = ProgressSnapshot(activity_version=-1, trusted=False, failure=reason)
    return CycleReport(
        cycle_now_us=context.cycle_now_us,
        host_state=context.host_state,
        disposition=Disposition.DEGRADED,
        trusted=False,
        activity_version=None,
        entry_activity_version=context.entry_activity_version,
        durable_progress=False,
        immediate_backlog=any(outcome.has_backlog for outcome in outcomes),
        next_wakeup_at_us=context.cycle_now_us + context.limits.degraded_backoff_us,
        claim_allowed=context.claim.allowed,
        snapshot=snapshot,
        phases=outcomes,
        blockers=(
            Blocker(kind=BlockerKind.UNTRUSTED_PROJECTION, subject="P6", detail=reason),
        ),
        failures=tuple(
            failure for outcome in outcomes for failure in outcome.failures
        ),
    )


def _disposition(
    *,
    trusted: bool,
    backlog: bool,
    durable_progress: bool,
    consecutive_idle_now: int,
    limit: int,
    blockers: tuple[Blocker, ...],
    snapshot: ProgressSnapshot,
) -> Disposition:
    """Choose one disposition from everything the cycle established.

        The order is fixed by the design: ``NOW > LATER > BLOCKED > IDLE``, with
        ``DEGRADED`` above all of them. Every category that applies is still
        reported; this only selects what the Driver acts on.

    Args:
        trusted: Whether the P6 projection and all phase judgments are reliable.
        backlog: Whether a phase left work ready for an immediate next cycle.
        durable_progress: Whether the activity version advanced after the P0
            entry version, proving a durable commit occurred this cycle.
        consecutive_idle_now: Prior consecutive NOW cycles with no such commit.
        limit: Maximum tolerated consecutive fruitless NOW cycles before
            demotion.
        blockers: Typed reasons progress requires an external actor or repair.
        snapshot: P6 projection used to distinguish due work from true idle.

    Returns:
        Disposition the Driver follows: DEGRADED for untrusted evidence, NOW
        while useful backlog remains, otherwise LATER/BLOCKED for due work or
        external blockers, and IDLE only when no obligations remain.

    Example:
        With trusted evidence, one READY chapter Run, and a commit that advanced
        the activity version, return NOW even if an earlier no-progress count
        reached the limit; the new commit resets the busy-loop concern.
    """
    if not trusted:
        return Disposition.DEGRADED
    if backlog:
        if durable_progress or consecutive_idle_now < limit:
            return Disposition.NOW
        # A run of NOW cycles that committed nothing is a busy loop, whatever it
        # calls itself. Demote it to something that waits.
        return Disposition.BLOCKED if blockers else Disposition.LATER
    if snapshot.next_wakeup_at_us is not None:
        return Disposition.LATER
    if blockers:
        return Disposition.BLOCKED
    if snapshot.has_obligations:
        return Disposition.LATER
    return Disposition.IDLE


def _next_wakeup(
    snapshot: ProgressSnapshot, context: CycleContext, disposition: Disposition
) -> int | None:
    """Return the instant the Driver should wake at, if any.

    Args:
        snapshot: P6 projection, including the earliest due persisted instant.
        context: Cycle instant and limits used to calculate bounded backoff.
        disposition: Selected Driver action for this cycle.

    Returns:
        Earliest persisted due instant in Unix microseconds, or None when the
        disposition can wait for an external commit. DEGRADED instead gets a
        bounded backoff, because there is no trustworthy due instant to offer and
        retrying immediately would spin. A demoted ``LATER`` with nothing
        time-bound gets the same backoff, so it cannot wait forever on a wake
        that its own lack of progress means may never come.

    Example:
        If an open child Wait is due at ``1_800_000_000_500_000``, that stored
        instant is returned; if the projection is untrusted, the return is the
        cycle instant plus the degraded backoff instead.
    """
    if disposition is Disposition.DEGRADED:
        return context.cycle_now_us + context.limits.degraded_backoff_us
    if snapshot.next_wakeup_at_us is not None:
        return snapshot.next_wakeup_at_us
    if disposition is Disposition.LATER:
        return context.cycle_now_us + context.limits.degraded_backoff_us
    return None


#: Blockers that are integrity faults rather than waits: the cycle is DEGRADED.
_INTEGRITY_FAULTS = frozenset(
    {
        BlockerKind.ARCHIVED_SESSION_OPEN_OBLIGATION,
        BlockerKind.ARCHIVED_SESSION_LIVE_RUN,
        BlockerKind.REPORTED_EFFECT_RETRY,
    }
)


def _blockers(
    connection: sqlite3.Connection,
    context: CycleContext,
    outcomes: tuple[PhaseOutcome, ...],
    snapshot: ProgressSnapshot,
) -> tuple[tuple[Blocker, ...], tuple[Blocker, ...]]:
    """Collect every typed reason the system cannot proceed on its own.

        The obligation subjects are read once and split: a waived obligation that
        blocks nothing is reported apart (Q23 §6.3), everything else is a blocker.

    Args:
        connection: Connection in the same read transaction as the P6 counts.
        context: Cycle boundary used for reconciliation and adapter availability
            lookups, including its persisted-clock instant.
        outcomes: Phase results whose blockers/failures must be carried forward.
        snapshot: Trusted projection that determines whether these blockers can
            be classified; when untrusted, a single untrusted-projection blocker
            is returned and database lookups are skipped.

    Returns:
        Pair of stable blocker tuples: actionable blockers first, then waived
        OPEN effects that remain visible but no longer block their Run.

    Example:
        An open author alias-review Wait becomes a HUMAN_WAIT blocker; a waived
        uncertain effect appears in the second tuple and is not treated as an
        outstanding obligation.
    """
    blockers: list[Blocker] = []
    if not snapshot.trusted:
        blockers.append(
            Blocker(
                kind=BlockerKind.UNTRUSTED_PROJECTION,
                subject="progress",
                detail=snapshot.failure or "the projection could not be completed",
            )
        )
        return tuple(blockers), ()
    for outcome in outcomes:
        if outcome.untrusted_failure is not None:
            blockers.append(
                Blocker(
                    kind=BlockerKind.PHASE_UNTRUSTED,
                    subject=str(outcome.phase),
                    detail=outcome.untrusted_failure,
                )
            )
        blockers.extend(outcome.blockers)
    subjects = lookups.open_reconciliation_subjects(connection, now_us=context.cycle_now_us)
    blockers.extend(_reconciliation_blockers(subjects))
    blockers.extend(
        Blocker(
            kind=BlockerKind.ADAPTER_UNAVAILABLE,
            subject=run_id,
            detail="trusted remote-stop Adapter binding is unavailable on this host",
        )
        for run_id in lookups.open_remote_stop_run_ids(connection)
        if not context.adapters.is_available(lookups.read_run(connection, run_id))
    )
    blockers.extend(
        Blocker(kind=BlockerKind.ARCHIVED_SESSION_LIVE_RUN, subject=s.subject, detail=s.detail)
        for s in lookups.archived_session_live_runs(connection)
    )
    blockers.extend(
        Blocker(kind=BlockerKind.REPORTED_EFFECT_RETRY, subject=s.subject, detail=s.detail)
        for s in lookups.reported_effect_retry_arrangements(connection)
    )
    blockers.extend(_human_wait_blockers(connection))
    blockers.extend(_intervention_blockers(connection))
    return tuple(blockers), _waived_effects(subjects)


def _reconciliation_blockers(
    subjects: tuple[lookups.BlockedSubject, ...],
) -> tuple[Blocker, ...]:
    """Return one blocker per uncertain effect still awaiting investigation.

        Every one is BLOCKED, whoever can close it: an obligation with a live
        closer is still waiting for that execution to submit, and one that only a
        future user turn can close is never IDLE (rework D4, I2). An obligation in
        an archived session is an integrity fault, not a wait (Q17).

        A waived obligation is a blocker only if it still blocks its Run (Q23 §6.3).

    Args:
        subjects: Reconciliation subjects read by the consistent projection,
            including each subject's closer and whether the waiver still blocks.

    Returns:
        One blocker for each subject whose obligation still blocks, ordered by
        reconciliation identity.

    Example:
        An OPEN uncertain effect closable by a live Run yields
        ``OPEN_RECONCILIATION``; the same effect owned by an archived session
        yields ``ARCHIVED_SESSION_OPEN_OBLIGATION``.
    """
    return tuple(
        Blocker(
            kind=(
                BlockerKind.ARCHIVED_SESSION_OPEN_OBLIGATION
                if subject.closer is ReconciliationCloser.ARCHIVED_SESSION
                else BlockerKind.OPEN_RECONCILIATION
            ),
            subject=subject.subject,
            detail=subject.detail,
            closer=subject.closer,
        )
        for subject in subjects
        if subject.still_blocks
    )


def _waived_effects(subjects: tuple[lookups.BlockedSubject, ...]) -> tuple[Blocker, ...]:
    """Return the waived obligations that block nothing: reported, never dropped (Q23 §6.3).

    Args:
        subjects: Reconciliation subjects from the projection, with waiver and
            still-blocks facts already resolved by the lookup layer.

    Returns:
        Blocker entries for waived OPEN effects that no longer block, ordered
        by reconciliation identity; no subject is discarded from reporting.

    Example:
        A waived OPEN effect with ``still_blocks=False`` is returned for the
        report's waived-effects field, while it does not force BLOCKED or LATER.
    """
    return tuple(
        Blocker(
            kind=BlockerKind.OPEN_RECONCILIATION,
            subject=subject.subject,
            detail=subject.detail,
            closer=subject.closer,
        )
        for subject in subjects
        if subject.waived and not subject.still_blocks
    )


def _human_wait_blockers(connection: sqlite3.Connection) -> tuple[Blocker, ...]:
    """Return one blocker per open Wait that only a person can answer.

    Args:
        connection: Projection connection used to query OPEN human-source Waits.

    Returns:
        HUMAN_WAIT blockers ordered by Wait id; child and timer Waits are not
        classified as human blockers.

    Example:
        An author alias approval Wait is reported as HUMAN_WAIT so a finished
        but unanswered chapter is BLOCKED rather than IDLE.
    """
    return tuple(
        Blocker(
            kind=BlockerKind.HUMAN_WAIT, subject=subject.subject, detail=subject.detail
        )
        for subject in lookups.open_human_waits(connection)
    )


def _intervention_blockers(connection: sqlite3.Connection) -> tuple[Blocker, ...]:
    """Return one blocker per cancellation member that needs a person.

    Args:
        connection: Projection connection used to query cancellation members that
            cannot progress without a human decision.

    Returns:
        INTERVENTION_REQUIRED blockers ordered by cancellation and member Run.

    Example:
        A cancellation member whose external process cannot be proven stopped
        remains an intervention blocker until an operator resolves it.
    """
    return tuple(
        Blocker(
            kind=BlockerKind.INTERVENTION_REQUIRED,
            subject=subject.subject,
            detail=subject.detail,
        )
        for subject in lookups.members_needing_intervention(connection)
    )
