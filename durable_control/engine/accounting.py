"""How a phase keeps score, and how it knows when to stop.

Two things need to be true of every phase and are easy to get subtly wrong, so
they live in one place instead of six:

* A candidate that was **examined** counts even when it failed its gate, because
  the cursor advances by examinations. Counting only successes is how a
  permanently ineligible head starves everything behind it.
* An **action** budget is separate from a scan budget. A phase may look at many
  candidates and act on few; running out of actions leaves the rest for the next
  cycle and is reported as backlog, never as completion.
"""

from __future__ import annotations

import sqlite3

from collections import deque
from dataclasses import dataclass
from typing import Callable, Sequence, TypeVar

from durable_control.engine.context import CycleDeadline, PhaseBudget, StreamScan
from durable_control.engine.report import (
    Blocker,
    BlockerKind,
    CandidateFailure,
    Phase,
    PhaseOutcome,
)
from durable_control.errors import DurableControlError
from durable_control.persistence.queries.paging import Page, ScanWindow

CandidateT = TypeVar("CandidateT")


#: What a phase isolates to one candidate rather than distrusting itself for.
#:
#: A refused precondition, a rejected fence and a failed write are all *expected*
#: on some cycle: they mean this object could not be advanced now, and the design
#: answer is to record it and move on. Anything else — a name error, a contract
#: broken between the Engine and a command — is not expected, and is allowed to
#: reach the phase boundary where it closes the claim gate and marks the cycle
#: untrusted, because a phase that is behaving in a way nobody predicted must not
#: go on supplying admission evidence.
CANDIDATE_FAILURES = (DurableControlError, sqlite3.Error)


class PhaseRecorder:
    """Mutable accounting owned by exactly one Engine phase in one cycle.

    A phase calls ``examine`` as it advances its scan cursor and ``act`` immediately
    before starting each command or physical call. The Engine renders the final
    PhaseOutcome through ``outcome``; phase implementations do not construct that
    report themselves.

    Args:
        phase: Engine phase whose counters and blockers are being recorded.
        budget: Separate scan and action limits assigned to this phase.
        deadline: Cycle-wide soft deadline checked before starting each action, or
            None when this phase is not time-bounded.

    Example:
        P5 can report ``examined=1`` and ``acted=0`` after inspecting a READY chapter
        Run whose adapter is unavailable; the failed candidate is isolated and the
        cycle remains trusted."""

    __slots__ = (
        "_phase",
        "_budget",
        "_deadline",
        "_examined",
        "_acted",
        "_exhausted",
        "_skipped",
        "_failures",
        "_untrusted",
        "_handoff",
        "_blockers",
    )

    def __init__(
        self,
        phase: Phase,
        budget: PhaseBudget,
        deadline: CycleDeadline | None = None,
    ) -> None:
        """Start one phase's counters with its scan/action budgets and shared deadline.

    Args:
        phase: Phase id reported in the resulting PhaseOutcome.
        budget: Maximum candidate examinations and issued actions for this phase.
        deadline: Cycle soft deadline checked by ``may_act``, or None for a
            count-only recorder.

    Returns:
        None; counters start at zero and no work is marked examined or acted.

    Example:
        Engine creates a P5_ADMIT recorder using that phase's budget and current
        CycleDeadline before passing it to the admission implementation."""
        self._phase = phase
        self._budget = budget
        self._deadline = deadline
        self._examined = 0
        self._acted = 0
        self._exhausted = True
        self._skipped = False
        self._failures: list[CandidateFailure] = []
        self._untrusted: str | None = None
        self._handoff: tuple[str, ...] = ()
        self._blockers: dict[tuple[BlockerKind, str], Blocker] = {}

    @property
    def phase(self) -> Phase:
        """Return the Engine phase recorded by this object.

    Returns:
        Phase id assigned at construction.

    Example:
        ``recorder.phase`` is P5_ADMIT for the chapter Run claim scan and is copied
        into the eventual PhaseOutcome."""
        return self._phase

    @property
    def actions_left(self) -> int:
        """Return the remaining command/physical-action slots.

    Returns:
        Non-negative remainder of the action budget after calls to ``act``.

    Example:
        With a P5 action limit of 2, after one claim starts,
        ``recorder.actions_left`` is 1; scanning a rejected adapter does not decrement it."""
        return max(self._budget.action_limit - self._acted, 0)

    def may_act(self) -> bool:
        """Report whether another action may start within the action budget and deadline.

    The check occurs between candidates. False leaves the next candidate unexamined
    and lets the phase report backlog, rather than starting work after its cycle
    soft deadline.

    Returns:
        True when an action slot remains and the optional cycle deadline has not expired.

    Example:
        After two P5 claims use a two-action budget, ``may_act()`` is False and the
        next READY chapter Run remains for the next cycle."""
        if self.actions_left == 0:
            return False
        return self._deadline is None or not self._deadline.expired()

    def examine(self, count: int = 1) -> None:
        """Record candidate rows inspected, including rows rejected by a gate.

    Args:
        count: Number of rows the cursor advanced over; defaults to one candidate.

    Returns:
        None; the examined total increases by ``count`` independently of actions.

    Example:
        P5 examines an unavailable-adapter Run, calls ``examine()``, and advances its
        cursor while leaving the action count unchanged."""
        self._examined += count

    def act(self, count: int = 1) -> None:
        """Record an action immediately before starting its command or physical call.

    Args:
        count: Number of actions being issued; defaults to one.

    Returns:
        None; the action total is consumed even if the command subsequently fails.

    Example:
        Just before calling ``open_claim_run`` for a READY chapter Run, P5 calls
        ``act()``; a PreconditionFailed result still used that action slot."""
        self._acted += count

    def note_backlog(self) -> None:
        """Mark that immediately actionable work remains for a later cycle.

    Returns:
        ``None``; the outcome records backlog so the Driver starts another cycle rather
        than sleeping for an unrelated wake. A full scan page or next-generation probe
        can leave backlog as well as an exhausted action budget.

    Example:
        If P5 uses its last action while a second READY chapter Run remains eligible,
        it calls ``note_backlog()`` for that Run."""
        self._exhausted = False

    def skip(self) -> None:
        """Record that this phase did not run in the current cycle.

    Skipping is not a failure and does not make the overall cycle untrusted; the
    Engine reports the host state and claim gate that caused the skip.

    Returns:
        None; the rendered outcome has its skipped flag set.

    Example:
        When the host is DRAINING, P5 calls ``skip()`` and issues no new chapter Run claim."""
        self._skipped = True
        self._untrusted = None
        self._failures.clear()

    def fail_candidate(
        self, subject: str, error: BaseException, *, deferred: bool = False
    ) -> None:
        """Isolate one expected candidate failure and continue scanning.

    Args:
        subject: Durable identity of the rejected Run, Attempt, Wait or Group.
        error: Expected persistence/backend exception for this candidate.
        deferred: Whether a retry instant was persisted for this same candidate.

    Returns:
        None; a CandidateFailure is appended without marking the whole phase untrusted.

    Example:
        A busy SQLite claim for ``run-novel7-ch12`` is recorded with deferred=True
        only when its retry time was committed; later candidates may still be processed."""
        self._failures.append(
            CandidateFailure(
                phase=self._phase,
                subject=subject,
                error=f"{error}",
                deferred=deferred,
            )
        )

    def note_blocker(self, blocker: Blocker) -> None:
        """Record one typed obligation that this host cannot resolve by itself.

    Args:
        blocker: Typed kind, subject and detail for the external dependency.

    Returns:
        None; duplicate ``(kind, subject)`` entries are deduplicated, retaining the first.

    Example:
        P5 records ADAPTER_UNAVAILABLE for ``run-novel7-ch12-export`` when this host
        has no registered binding for its persisted adapter id/version."""
        self._blockers.setdefault((blocker.kind, blocker.subject), blocker)

    def note_handoff(self, identifiers: tuple[str, ...]) -> None:
        """Record ids this phase committed for a later phase in this same cycle.

    Args:
        identifiers: Ordered Run or Group identities produced by this phase.

    Returns:
        None; the identities are carried into the PhaseOutcome for same-cycle handoff.

    Example:
        After P4 moves ``run-novel7-ch12-export`` to READY, it records that id so P5
        can reconsider the newly claimable Run without waiting for another scan cycle."""
        self._handoff = identifiers

    def fail_phase(self, error: BaseException | str) -> None:
        """Record an unexpected phase-wide failure whose judgement cannot be trusted.

    The Engine closes the claim gate when this occurs; the recorder preserves the
    failure detail and does not erase already persisted obligations other phases may
    still safely advance.

    Args:
        error: Unexpected exception or diagnostic string explaining the unsafe phase.

    Returns:
        None; the outcome records an untrusted phase failure.

    Example:
        If P6 observes a projection/version mismatch, the Engine records that phase
        failure and does not use its report as evidence to admit another chapter Run."""
        self._untrusted = f"{error}"

    def outcome(self) -> PhaseOutcome:
        """Freeze the counters and typed reasons accumulated by this phase.

    Returns:
        Immutable PhaseOutcome with examined/acted totals, backlog/skip state,
        isolated failures, phase-wide untrusted failure, handoff ids and blockers.

    Example:
        An unavailable chapter adapter can yield ``examined=1``, ``acted=0`` and one
        ADAPTER_UNAVAILABLE blocker, which P6 includes in the CycleReport."""
        return PhaseOutcome(
            phase=self._phase,
            examined=self._examined,
            acted=self._acted,
            exhausted=self._exhausted,
            skipped=self._skipped,
            failures=tuple(self._failures),
            untrusted_failure=self._untrusted,
            handoff=self._handoff,
            blockers=tuple(self._blockers.values()),
        )


# --------------------------------------------------------------------------- #
# Closing a scan
# --------------------------------------------------------------------------- #


def close_scan(
    scan: StreamScan,
    page: Page[CandidateT],
    recorder: PhaseRecorder,
    *,
    probe: Callable[[ScanWindow], bool] | None,
) -> None:
    """Advance a stream cursor and report whether immediate work remains.

    An unfinished current generation is backlog. When the generation closes, an
    optional probe checks whether its next generation already contains eligible
    work; without that probe the Driver could sleep while due work is already stored.

    Args:
        scan: StreamScan whose examined cursor and completion state are updated.
        page: Candidate page read under the generation's scan window.
        recorder: PhaseRecorder receiving backlog/examination accounting.
        probe: Optional next-generation predicate, used after a full generation closes.

    Returns:
        ``None``; an unfinished generation marks the recorder as backlogged, and a
        completed generation marks backlog only when the optional probe finds work.

    Example:
        A full P4 retry-expiry page marks backlog; after the last page, a probe can
        find a retry that became due during this cycle and keep the Driver in NOW."""
    probe_window = scan.finish(page)
    if probe_window is None:
        recorder.note_backlog()
        return
    if probe is not None and probe(probe_window):
        recorder.note_backlog()


def next_generation_holds(
    page: Page[CandidateT], is_obligation: Callable[[CandidateT], bool]
) -> bool:
    """Decide whether a next-generation probe warrants an immediate cycle.

    Args:
        page: Probe page fetched outside the current generation's membership horizon.
        is_obligation: Actual phase gate for whether a candidate requires action now.

    Returns:
        True if any candidate passes the gate, or the probe page is full and may hide
        a later eligible candidate; otherwise False.

    Example:
        A probe containing a due chapter retry returns True; a page containing only
        future-due retries returns False when the page is exhausted."""
    if not page.exhausted:
        return True
    return any(is_obligation(candidate) for candidate in page.candidates)


# --------------------------------------------------------------------------- #
# Two lanes, one budget
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class LaneOutcome:
    """Summary of how the shared action budget served P4 handoffs and P5 scan candidates.

    Attributes:
        contended: Whether both lanes had eligible work at a shared action slot.
        leftover: Direct-handoff Run ids still queued when the loop stopped; stale ids
            are discarded before each action decision.
        scan_stopped_on_work: Whether an eligible scanned candidate remained when the
            loop stopped for budget/deadline.

    Example:
        With one action slot and both lanes ready, the chosen lane acts and the other
        lane is reported as leftover/backlog for a later cycle."""

    contended: bool
    leftover: tuple[str, ...]
    scan_stopped_on_work: bool


def run_two_lanes(
    *,
    recorder: PhaseRecorder,
    scan: StreamScan,
    direct: Sequence[str],
    candidates: Sequence[CandidateT],
    direct_first: bool,
    direct_is_eligible: Callable[[str], bool],
    scan_is_eligible: Callable[[CandidateT], bool],
    act_direct: Callable[[str], None],
    act_scan: Callable[[CandidateT], None],
) -> LaneOutcome:
    """Share one action budget fairly between direct handoffs and the current scan page.

    An empty lane never consumes a slot. When both have eligible candidates, the
    starting lane alternates after each contested action; stale direct ids and scan
    rows rejected by their gates are discarded/examined without consuming actions.

    Args:
        recorder: Phase accounting and shared action budget.
        scan: Stream cursor/accounting advanced for scanned candidates.
        direct: Ordered Run ids handed from an earlier phase this cycle.
        candidates: Candidate page in the scan stream's stable query order.
        direct_first: Which eligible lane receives the first contested action.
        direct_is_eligible: Recheck whether a handoff Run is still eligible.
        scan_is_eligible: Recheck whether a scanned candidate is eligible.
        act_direct: Command callback for an eligible handoff Run id.
        act_scan: Command callback for an eligible page candidate.

    Returns:
        LaneOutcome with contention, remaining eligible handoffs and scan backlog.

    Example:
        P4 hands off a chapter export Run while P5's scan also finds a READY Run.
        With one action slot, ``direct_first=True`` services the handoff; the scan
        candidate remains unexamined for the next pass, preserving its cursor position."""
    queue = deque(direct)
    index = 0
    direct_turn = direct_first
    contended = False

    def next_eligible_scan() -> bool:
        """Advance over rejected scan candidates and leave the cursor on the next eligible row.

    Returns:
        True when a candidate passes ``scan_is_eligible``; otherwise False after the
        page is exhausted. Rejected rows increment examined count, not action count.

    Example:
        A stale non-READY chapter Run is skipped and examined; the next READY Run is
        left at ``index`` for the action callback."""
        nonlocal index
        while index < len(candidates) and not scan_is_eligible(candidates[index]):
            scan.examined_one()
            recorder.examine()
            index += 1
        return index < len(candidates)

    def next_eligible_direct() -> bool:
        """Discard stale direct handoffs and retain the next READY Run at the queue head.

    Returns:
        True when an eligible direct Run remains; False when all queued ids are stale.

    Example:
        If another path already claimed ``run-novel7-ch12-export``, its stale id is
        removed before the loop decides whether the direct lane competes for a slot."""
        while queue and not direct_is_eligible(queue[0]):
            queue.popleft()
        return bool(queue)

    while True:
        has_direct = next_eligible_direct()
        has_scan = next_eligible_scan()
        if not has_direct and not has_scan:
            break
        if not recorder.may_act():
            recorder.note_backlog()
            break
        if has_direct and has_scan:
            contended = True
            take_direct = direct_turn
            direct_turn = not direct_turn
        else:
            take_direct = has_direct
        recorder.act()
        if take_direct:
            act_direct(queue.popleft())
        else:
            candidate = candidates[index]
            index += 1
            scan.examined_one()
            recorder.examine()
            act_scan(candidate)
    return LaneOutcome(
        contended=contended,
        leftover=tuple(queue),
        scan_stopped_on_work=index < len(candidates),
    )
