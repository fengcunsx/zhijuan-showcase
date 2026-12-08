"""Whether a Run is at a caller boundary, judged from one consistent read.

This replaces the legacy ``RunBoundaryKind`` projection (phase-6 pre-check C.2).
Two things of the legacy projection are deliberately gone. It reported BLOCKED
after a number of cycles without progress, which re-implemented a scheduler
judgement from a counter; and it reported BLOCKED for a READY Run whose kind had
no local Handler, which in v2 is an admission question the Engine settles by
itself (a refused preparation terminalizes the Run). Here every answer is a pure
function of persisted facts.

The judgement is made over the Run's *wait closure*: the Run and, recursively,
each Run an OPEN child-run member of its current round points at.

A Run whose previous execution has not been cleaned up — an Execution Group not
yet REAPED — still has Engine work, as in the legacy projection
(``execution_cleanup_complete``).

============== =========================================================
Boundary       When
============== =========================================================
TERMINAL       the Run is TERMINAL
BLOCKED        nothing in the closure can progress, and an OPEN
               reconciliation or a cancellation member needing a person
               concerns the closure
EXTERNAL_WAIT  the Run is WAITING, nothing in the closure can progress,
               and some OPEN member awaits a person or an external answer
SCHEDULED_WAIT the Run is WAITING, nothing in the closure can progress,
               and what remains is bound only to persisted instants
               (timers not yet due, retries not yet due)
(none)         anything else: the Engine still has work in the closure
============== =========================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from durable_control.model.enums import RunStage, WaitKind
from durable_control.model.run import Run
from durable_control.persistence.queries.boundary import ClosureMember, RunClosure


class BoundaryKind(StrEnum):
    """The caller boundaries a Run can reach.

    Example:
        ``BoundaryKind.SCHEDULED_WAIT`` tells the caller to wait until a
        persisted timer or retry becomes due; ``EXTERNAL_WAIT`` means a person or
        external actor must answer first.
    """

    TERMINAL = "TERMINAL"
    EXTERNAL_WAIT = "EXTERNAL_WAIT"
    SCHEDULED_WAIT = "SCHEDULED_WAIT"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True, slots=True)
class RunBoundary:
    """The Run has reached a boundary.

    Attributes:
        kind: Boundary outcome: terminal, externally waiting, scheduled waiting,
            or blocked on an obligation/person.
        run: Target Run from the consistent closure read used for the judgement.
        activity_version: Version of the projection the caller must present to
            its wake source to avoid sleeping through a commit.
        blockers: Persisted obligation/member identities explaining a BLOCKED or
            waiting boundary.
        next_wakeup_at_us: Earliest future persisted instant in the closure, used
            for SCHEDULED_WAIT.
        waived_effects: Reconciliation ids a human waived. Waiver ends blocking
            but does not claim the underlying effect did not happen.

    Example:
        If a chapter extraction Run is WAITING only on a future retry instant,
        the boundary is ``SCHEDULED_WAIT`` with that instant in
        ``next_wakeup_at_us``. If its closure contains an open reconciliation
        needing a person and no runnable work, the boundary is ``BLOCKED`` and
        ``blockers`` identifies the obligation.
    """

    kind: BoundaryKind
    run: Run
    activity_version: int
    blockers: tuple[str, ...] = ()
    next_wakeup_at_us: int | None = None
    waived_effects: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class NotAtBoundary:
    """The Engine still has work in the closure.

    Attributes:
        run: Target Run from the same consistent closure read.
        activity_version: Projection version the caller passes to the wake
            source's double check.
        next_wakeup_at_us: Earliest persisted instant that could make a closure
            member progress, or ``None`` when progress depends on another event.

    Example:
        A WAITING chapter Run with an unanswered child result that has already
        become terminal is ``NotAtBoundary``: the Engine still needs to settle the
        member, so the caller must not present it as stable external waiting.
    """

    run: Run
    activity_version: int
    next_wakeup_at_us: int | None = None


_MOVING = frozenset({RunStage.RUNNING, RunStage.FINALIZING, RunStage.CANCELLING})
_OUTSIDE = frozenset({WaitKind.HUMAN, WaitKind.EXTERNAL})


def judge(closure: RunClosure, *, now_us: int) -> RunBoundary | NotAtBoundary:
    """Judge one closure read.

    Args:
        closure: One consistent read of the target Run and its recursive open
            child-Wait closure, including activity version and blockers.
        now_us: Caller-provided persisted-clock instant used to decide whether
            timer and retry deadlines are due.

    Returns:
        The boundary, or that there is none yet.

    Example:
        When the consistent closure for ``run-chapter-12`` contains only an
        OPEN timer due at ``1_800_000_000_000_000``, passing that closure with
        ``now_us=1_799_999_999_999_999`` returns ``SCHEDULED_WAIT`` and that
        due instant as ``next_wakeup_at_us``; at the due instant the Engine
        can work the Run again.
    """
    target = closure.target
    version = closure.activity_version
    waived = closure.waived_reconciliations
    if target.stage is RunStage.TERMINAL:
        return RunBoundary(BoundaryKind.TERMINAL, target, version, waived_effects=waived)
    stuck = {subject.rpartition("/")[2] for subject in closure.interventions}
    by_id = {member.run.run_id: member.run for member in closure.members}
    progressable = False
    outside = False
    instants: list[int] = []
    for member in closure.members:
        state = _member(member, by_id, stuck, now_us=now_us)
        progressable = progressable or state.progressable
        outside = outside or state.outside
        instants.extend(state.instants)
    next_at = min(instants) if instants else None
    if progressable:
        return NotAtBoundary(target, version, next_at)
    blockers = closure.open_reconciliations + closure.interventions
    if target.stage is RunStage.WAITING and outside:
        return RunBoundary(
            BoundaryKind.EXTERNAL_WAIT, target, version, blockers=blockers, waived_effects=waived
        )
    if target.stage is RunStage.WAITING and next_at is not None:
        return RunBoundary(
            BoundaryKind.SCHEDULED_WAIT, target, version, blockers=blockers,
            next_wakeup_at_us=next_at, waived_effects=waived,
        )
    if blockers and next_at is None:
        return RunBoundary(
            BoundaryKind.BLOCKED, target, version, blockers=blockers, waived_effects=waived
        )
    return NotAtBoundary(target, version, next_at)


@dataclass(frozen=True, slots=True)
class _MemberState:
    """What one Run of the closure contributes to the judgement.

    Attributes:
        progressable: Whether another Engine cycle can move this member now.
        outside: Whether an open member waits on a person or external source.
        instants: Future persisted deadlines that can make this member progress.

    Example:
        An open HUMAN approval is ``outside=True``; a future TIMER contributes
        its deadline to ``instants``; a ready child whose terminal is unsettled
        sets ``progressable=True``.
    """

    progressable: bool
    outside: bool = False
    instants: tuple[int, ...] = ()


def _member(
    member: ClosureMember, by_id: dict[str, Run], stuck: set[str], *, now_us: int
) -> _MemberState:
    """Classify one Run of the closure.

    Args:
        member: One Run and its current open Wait members from the closure read.
        by_id: Run lookup for resolving CHILD_RUN targets within that closure.
        stuck: Run ids whose cancellation has an outstanding human intervention.
        now_us: Same persisted-time instant used by :func:`judge`.

    Returns:
        ``_MemberState`` with whether the Engine can still progress, whether the
        member awaits an outside answer, and its future due instants.

    Example:
        A RUNNING chapter child returns ``_MemberState(progressable=True)``; a
        WAITING child with a future timer returns that due instant in
        ``instants``, while an unanswered HUMAN Wait sets ``outside=True``.
    """
    run = member.run
    if run.run_id in stuck:
        return _MemberState(progressable=False)
    if member.unreaped_groups and run.stage is not RunStage.TERMINAL:
        # Execution cleanup is still owed: the boundary is not externally stable
        # until the previous Attempt's containment is proven empty and reaped.
        return _MemberState(progressable=True)
    if run.stage in _MOVING:
        return _MemberState(progressable=True)
    if run.stage is RunStage.READY:
        if run.retry is not None and run.retry.not_before_at_us > now_us:
            return _MemberState(progressable=False, instants=(run.retry.not_before_at_us,))
        return _MemberState(progressable=True)
    if run.stage is not RunStage.WAITING:
        return _MemberState(progressable=False)
    if not member.open_waits:
        # A concluded round the Engine has yet to act on.
        return _MemberState(progressable=True)
    progressable = False
    outside = False
    instants: list[int] = []
    for wait in member.open_waits:
        if wait.deadline_at_us is not None:
            if wait.deadline_at_us <= now_us:
                progressable = True
            else:
                instants.append(wait.deadline_at_us)
        if wait.kind in _OUTSIDE:
            outside = True
        elif wait.kind is WaitKind.CHILD_RUN:
            child = by_id.get(wait.target_run_id or "")
            if child is None or child.stage is RunStage.TERMINAL:
                # A finished child whose terminal the Engine has yet to settle.
                progressable = True
    return _MemberState(progressable, outside, tuple(instants))


def is_terminal(run: Run) -> bool:
    """Whether a Run is TERMINAL.

    Args:
        run: Run read from the caller's consistent projection.

    Returns:
        ``True`` exactly when the persisted Run stage is TERMINAL.

    Example:
        ``is_terminal(scenario.run("run-1"))`` is ``True`` after its terminal
        event commits and false while that chapter Run is still RUNNING.
    """
    return run.stage is RunStage.TERMINAL


__all__ = ["BoundaryKind", "NotAtBoundary", "RunBoundary", "is_terminal", "judge"]
