"""What one cycle observed, changed, and wants the Driver to do next.

A report is a projection, never a second truth. Every count in it comes from a
read of the authoritative tables taken inside the cycle; nothing is accumulated
from memory across ticks except the two fairness aids the design explicitly
permits (scan cursors and the no-progress counter), and neither of those appears
in a guarantee.

The one rule that governs this module: "I could not look" and "there is nothing
to do" must never render as the same disposition.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

from durable_control.model.reconciliation import ReconciliationCloser
from durable_control.persistence.queries.progress import ProgressSnapshot


class Phase(enum.StrEnum):
    """Named stages in one Engine tick; their enum values follow fixed P0 through P6 order.

Example:
    A READY chapter Run released by P4 is considered for a new Worker during
    ``Phase.P5_ADMIT``.
    """

    P0_BOUNDARY = "P0_BOUNDARY"
    P1_REFRESH = "P1_REFRESH"
    P2_INTENT = "P2_INTENT"
    P3_PHYSICAL = "P3_PHYSICAL"
    P4_SETTLE = "P4_SETTLE"
    P5_ADMIT = "P5_ADMIT"
    P6_REPORT = "P6_REPORT"


class HostState(enum.StrEnum):
    """Lifecycle state of the Engine host, independent of each novel-writing Run.

Example:
    A host can be ``HostState.DRAINING`` while it finishes a chapter Worker already
    claimed; that state prevents new admission but does not cancel the Run.
    """

    NEW = "NEW"
    RUNNING = "RUNNING"
    DRAINING = "DRAINING"
    CLOSED = "CLOSED"


class Disposition(enum.StrEnum):
    """Driver instruction chosen from the cycle projection.

The priority is NOW, LATER, BLOCKED, IDLE; DEGRADED overrides them when classification
is untrusted so a failed read can never look like an idle novel workspace.

Example:
    A chapter export awaiting editor approval yields ``Disposition.BLOCKED`` and the
    Driver waits for outside input instead of ticking continuously.
    """

    NOW = "NOW"
    LATER = "LATER"
    BLOCKED = "BLOCKED"
    IDLE = "IDLE"
    DEGRADED = "DEGRADED"


class BlockerKind(enum.StrEnum):
    """Closed categories for work that cannot progress without outside action or host repair.

Example:
    An open author-approval Wait for ``run-novel7-ch12-export`` is classified as
    ``BlockerKind.HUMAN_WAIT``; a missing exact adapter binding uses
    ``BlockerKind.ADAPTER_UNAVAILABLE``.
    """

    OPEN_RECONCILIATION = "OPEN_RECONCILIATION"
    HUMAN_WAIT = "HUMAN_WAIT"
    INTERVENTION_REQUIRED = "INTERVENTION_REQUIRED"
    UNTRUSTED_PROJECTION = "UNTRUSTED_PROJECTION"
    PHASE_UNTRUSTED = "PHASE_UNTRUSTED"
    NO_DURABLE_PROGRESS = "NO_DURABLE_PROGRESS"
    #: Run-level: this host has no Adapter matching the Run's exact binding and
    #: capability digest. Reported before claim; nothing is written (AD03).
    ADAPTER_UNAVAILABLE = "ADAPTER_UNAVAILABLE"
    #: Host-level: this host's containment backend cannot prove a containment
    #: EMPTY, so it admits nothing. One per host, not one per Run: the cause is
    #: the host, and another host could run the same Runs (goal section 4.2).
    CONTAINMENT_CANNOT_PROVE_EMPTY = "CONTAINMENT_CANNOT_PROVE_EMPTY"
    #: Integrity fault: an archived session holds an OPEN reconciliation. The
    #: archive gate makes this unreachable; seen anyway, it is reported and the
    #: cycle is DEGRADED — never presented as waiting for a future turn (Q17).
    ARCHIVED_SESSION_OPEN_OBLIGATION = "ARCHIVED_SESSION_OPEN_OBLIGATION"
    #: Integrity fault: a Run is still not TERMINAL in an archived session. The
    #: archive gate makes this unreachable too; seen anyway, the cycle is
    #: DEGRADED, because such a Run could still open an obligation (Q17).
    ARCHIVED_SESSION_LIVE_RUN = "ARCHIVED_SESSION_LIVE_RUN"
    #: Integrity fault: a Run holds a retry arrangement whose source Handler
    #: reported an uncertain effect (Q23 R16 makes this unreachable); its claim is
    #: always refused, so it would sit READY forever. The cycle is DEGRADED.
    REPORTED_EFFECT_RETRY = "REPORTED_EFFECT_RETRY"


@dataclass(frozen=True, slots=True)
class Blocker:
    """Typed, host-visible reason that durable work cannot proceed automatically.

Args:
    kind: Category distinguishing editor input, reconciliation, host capability or
        integrity blockers.
    subject: Stable durable id needing action, such as a Run and its Wait id.
    detail: Human-readable explanation; consumers display it but do not parse it.
    closer: Reconciliation actor allowed to discharge an OPEN reconciliation, or None
        for a human Wait and other blocker kinds.

Example:
    ``Blocker(BlockerKind.HUMAN_WAIT, "run-novel7-ch12-export:wait-editor-approval",
    "chapter export awaits editor approval")`` identifies the specific editor decision
    that keeps that Run blocked.
    """

    kind: BlockerKind
    subject: str
    detail: str = ""
    closer: ReconciliationCloser | None = None


@dataclass(frozen=True, slots=True)
class CandidateFailure:
    """Expected error isolated to one scanned candidate; it leaves other candidates runnable.

Args:
    phase: Engine phase that encountered the candidate, such as P5 admission.
    subject: Stable Run or other durable candidate id.
    error: Diagnostic retained for the report; it is not a durable result payload.
    deferred: True only when a persisted retry instant means the failure is not immediate
        backlog.

Example:
    If launch of ``run-novel7-ch12-export`` fails and a retry is persisted for
    ``31_000_000``, the candidate failure is reported with ``deferred=True``; P5 continues
    scanning other READY chapters.
    """

    phase: Phase
    subject: str
    error: str
    deferred: bool = False


@dataclass(frozen=True, slots=True)
class PhaseOutcome:
    """Immutable accounting snapshot for one phase of a cycle.

Args:
    phase: Phase whose counters and findings are captured.
    examined: Number of candidate positions inspected, including gate rejections.
    acted: Number of actions started under the phase budget.
    exhausted: Whether all scan streams reached their generation end.
    skipped: Whether host state or a closed claim gate prevented the phase from running.
    failures: Candidate-local failures that did not stop the phase.
    untrusted_failure: Phase-level error that makes the projection untrusted, or None.
    handoff: Durable ids committed for a later phase in this same tick.
    blockers: Typed host/system blockers discovered by this phase.

Example:
    P5 that examined one export Run but cannot resolve its captured adapter records
    ``examined=1``, ``acted=0`` and an ADAPTER_UNAVAILABLE blocker; it does not record a
    candidate failure because no claim was attempted.
    """

    phase: Phase
    examined: int = 0
    acted: int = 0
    exhausted: bool = True
    skipped: bool = False
    failures: tuple[CandidateFailure, ...] = ()
    untrusted_failure: str | None = None
    handoff: tuple[str, ...] = ()
    blockers: tuple["Blocker", ...] = ()

    @property
    def has_backlog(self) -> bool:
        """Report whether this phase left immediate work or an immediately retryable candidate.

Returns:
    True when a scan ended early or a non-deferred candidate failed; False when all work
    was examined or remaining failures already have persisted retry instants.

Example:
    If P5 hits its action limit with another eligible chapter Run behind the cursor,
    ``outcome.has_backlog`` is True; a launch failure scheduled for a later retry alone
    does not make it True.
        """
        return not self.exhausted or any(
            not failure.deferred for failure in self.failures
        )


@dataclass(frozen=True, slots=True)
class CycleReport:
    """Projection of one tick's observations and writes; it is not another source of truth.

Args:
    cycle_now_us: Single timestamp used for this tick's deadline comparisons and writes.
    host_state: Host lifecycle at the cycle boundary.
    disposition: Driver action selected from trusted projection categories.
    trusted: Whether phase results and P6 projection can safely classify the cycle.
    activity_version: P6 version passed into the wake lost-notification check, or None
        when P6 could not be trusted.
    entry_activity_version: P0 activity version before phase writes, or None if unreadable.
    durable_progress: Whether durable state advanced during this tick.
    immediate_backlog: Whether runnable work remains now, independent of disposition.
    next_wakeup_at_us: Earliest persisted due time, or None when no timed work is known.
    claim_allowed: Whether P5 was permitted to create new claims.
    snapshot: Authoritative P6 progress projection read from storage for this report.
    phases: Outcomes of executed phases, in P0-to-P6 order.
    blockers: Typed reasons the host cannot make progress without outside action.
    failures: Candidate-local errors isolated during phase scans.
    categories: All present disposition categories before priority selects one result.
    waived_effects: Waived reconciliation records whose effect remains unknown.

Example:
    In a tick where ``run-novel7-ch12-export`` waits for editor approval, the real
    ``harness.tick()`` report has BLOCKED disposition and a HUMAN_WAIT blocker; its
    P6 snapshot and phase outcomes describe that same tick rather than an accumulated
    in-memory summary.
    """

    cycle_now_us: int
    host_state: HostState
    disposition: Disposition
    trusted: bool
    activity_version: int | None
    entry_activity_version: int | None
    durable_progress: bool
    immediate_backlog: bool
    next_wakeup_at_us: int | None
    claim_allowed: bool
    snapshot: ProgressSnapshot
    phases: tuple[PhaseOutcome, ...] = ()
    blockers: tuple[Blocker, ...] = ()
    failures: tuple[CandidateFailure, ...] = field(default=())
    categories: frozenset[Disposition] = frozenset()
    waived_effects: tuple[Blocker, ...] = ()

    def phase(self, phase: Phase) -> PhaseOutcome:
        """Return the recorded outcome for one phase that ran in this cycle.

Args:
    phase: Phase whose accounting to inspect, for example P6_REPORT.

Returns:
    Immutable PhaseOutcome for that phase, including its findings and handoffs.

Raises:
    KeyError: When the requested phase did not run and therefore has no outcome.

Example:
    After ``report = harness.tick()``, ``report.phase(Phase.P6_REPORT)`` returns the
    projection phase outcome used by that report's disposition.
        """
        for outcome in self.phases:
            if outcome.phase is phase:
                return outcome
        raise KeyError(f"{phase} did not run in this cycle")

    def blockers_of(self, kind: BlockerKind) -> tuple[Blocker, ...]:
        """Filter the report's blockers by their typed category, preserving discovery order.

Args:
    kind: BlockerKind to retain, e.g. HUMAN_WAIT for author/editor decisions.

Returns:
    Tuple of matching Blocker records; an empty tuple means this report found no blocker
    of that category.

Example:
    ``report.blockers_of(BlockerKind.HUMAN_WAIT)`` returns the approval Wait for
    ``run-novel7-ch12-export`` while leaving reconciliation and adapter blockers available
    through the unfiltered report.
        """
        return tuple(blocker for blocker in self.blockers if blocker.kind is kind)
