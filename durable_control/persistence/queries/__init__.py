"""Read-only projections that tell the Engine what is currently owed.

Every query here has an independent scan limit, an independent stable total-order
cursor, and — where candidates are time-ordered — a horizon, so one phase's long
backlog cannot consume another phase's scan window. A cursor is a process-local
fairness optimisation, never recovery truth: losing it may repeat a scan, but it
can never lose an obligation.

Nothing in this package writes.
"""

from durable_control.persistence.queries.engine_phases import (
    CancellationMemberCandidate,
    ClaimCandidate,
    GroupCandidate,
    LeaseExpiryCandidate,
    ResidueCandidate,
    RetryExpiryCandidate,
    TerminalObligationCandidate,
    WaitDeadlineCandidate,
    cancellation_members_to_progress,
    claimable_runs,
    expiring_leases,
    expiring_retry_arrangements,
    expiring_startups,
    finalize_residue,
    groups_to_stop_or_observe,
    local_host_groups,
    runs_with_terminal_obligations,
    waits_past_deadline,
)
from durable_control.persistence.queries.inbox import (
    NotificationCandidate,
    ReconciliationCandidate,
    open_reconciliations,
    pending_notifications,
)
from durable_control.persistence.queries.paging import Page, ScanWindow
from durable_control.persistence.queries.progress import ProgressSnapshot, read_progress

__all__ = [
    "CancellationMemberCandidate",
    "ClaimCandidate",
    "GroupCandidate",
    "LeaseExpiryCandidate",
    "NotificationCandidate",
    "Page",
    "ProgressSnapshot",
    "ReconciliationCandidate",
    "ResidueCandidate",
    "RetryExpiryCandidate",
    "ScanWindow",
    "TerminalObligationCandidate",
    "WaitDeadlineCandidate",
    "cancellation_members_to_progress",
    "claimable_runs",
    "expiring_leases",
    "expiring_retry_arrangements",
    "expiring_startups",
    "finalize_residue",
    "groups_to_stop_or_observe",
    "local_host_groups",
    "open_reconciliations",
    "pending_notifications",
    "read_progress",
    "runs_with_terminal_obligations",
    "waits_past_deadline",
]
