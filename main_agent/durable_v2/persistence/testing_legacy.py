"""Test fixtures for legacy durable databases, frozen so they outlive the legacy package.

The phase-6 startup classifier and the retirement tool are tested on databases
written by the legacy durable schema. Building those through the legacy package
would stop working when it is deleted, so its DDL is kept here verbatim as test
data (copied from the last legacy ``DURABLE_RUNTIME_SCHEMA_SQL``), together with
helpers that insert legacy rows directly. Nothing here is imported by
production code.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from main_agent.persistence.schema import RUN_CONTINUATION_SCHEMA_SQL
from main_agent.session_store import SessionStore

#: The last legacy durable schema, verbatim.
LEGACY_DURABLE_SCHEMA_SQL = """
-- Logical execution identity and the admission gate for owned child creation.
CREATE TABLE IF NOT EXISTS durable_runs (
    run_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    root_run_id TEXT NOT NULL,
    parent_run_id TEXT,
    turn_id TEXT,
    task_id TEXT,
    kind TEXT NOT NULL,
    state TEXT NOT NULL,
    input_json TEXT NOT NULL,
    input_digest TEXT NOT NULL,
    priority INTEGER NOT NULL,
    effect_class TEXT NOT NULL,
    idempotency_key TEXT,
    ready_at REAL,
    pending_waits INTEGER NOT NULL DEFAULT 0,
    barrier_generation INTEGER NOT NULL DEFAULT 0,
    current_attempt_id TEXT,
    current_attempt_number INTEGER NOT NULL DEFAULT 0,
    lease_epoch INTEGER NOT NULL DEFAULT 0,
    checkpoint_ref TEXT,
    result_ref TEXT,
    error_json TEXT NOT NULL DEFAULT '{}',
    verdict_kind TEXT,
    verdict_at REAL,
    recovery_policy_json TEXT NOT NULL,
    retry_budget_used INTEGER NOT NULL DEFAULT 0 CHECK(retry_budget_used >= 0),
    admission_state TEXT NOT NULL DEFAULT 'open',
    active_cancellation_id TEXT,
    restarted_from TEXT,
    restart_checkpoint_ref TEXT,
    version INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(session_id),
    FOREIGN KEY(parent_run_id) REFERENCES durable_runs(run_id),
    FOREIGN KEY(restarted_from) REFERENCES durable_runs(run_id),
    CHECK((verdict_kind IS NULL AND verdict_at IS NULL)
       OR (verdict_kind IN ('completed', 'failed') AND verdict_at IS NOT NULL)),
    CHECK(state != 'finalizing' OR (verdict_kind IS NOT NULL AND admission_state = 'closed')),
    CHECK(state NOT IN ('completed', 'failed') OR verdict_kind IS NOT NULL),
    CHECK(state NOT IN ('completed', 'failed', 'cancelled') OR current_attempt_id IS NULL)
);
CREATE INDEX IF NOT EXISTS idx_durable_dispatch
    ON durable_runs(state, ready_at, priority, created_at);
CREATE INDEX IF NOT EXISTS idx_durable_session
    ON durable_runs(session_id, turn_id, state);
CREATE INDEX IF NOT EXISTS idx_durable_task
    ON durable_runs(session_id, task_id, state);

CREATE TABLE IF NOT EXISTS durable_attempts (
    attempt_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    attempt_number INTEGER NOT NULL,
    state TEXT NOT NULL,
    lease_owner TEXT NOT NULL,
    lease_epoch INTEGER NOT NULL,
    lease_expires_at REAL NOT NULL,
    started_at REAL NOT NULL,
    heartbeat_at REAL NOT NULL,
    finished_at REAL,
    outcome_kind TEXT,
    result_ref TEXT,
    checkpoint_ref TEXT,
    retry_requested INTEGER NOT NULL DEFAULT 0,
    error_json TEXT NOT NULL DEFAULT '{}',
    finalized_at REAL,
    execution_reason TEXT NOT NULL,
    recovery_decision_id TEXT,
    retry_ordinal INTEGER,
    UNIQUE(run_id, attempt_number),
    FOREIGN KEY(run_id) REFERENCES durable_runs(run_id),
    FOREIGN KEY(recovery_decision_id) REFERENCES durable_recovery_decisions(recovery_decision_id),
    CHECK(execution_reason IN ('initial', 'continuation', 'recovery_retry', 'reconciled_continuation')),
    CHECK((execution_reason = 'recovery_retry' AND recovery_decision_id IS NOT NULL AND retry_ordinal > 0)
       OR (execution_reason = 'reconciled_continuation' AND recovery_decision_id IS NOT NULL AND retry_ordinal IS NULL)
       OR (execution_reason IN ('initial', 'continuation') AND recovery_decision_id IS NULL AND retry_ordinal IS NULL))
);
CREATE INDEX IF NOT EXISTS idx_durable_lease
    ON durable_attempts(state, lease_expires_at);

-- Lifecycle ownership is separate from dependency Wait edges.
CREATE TABLE IF NOT EXISTS durable_run_ownership (
    owner_run_id TEXT NOT NULL,
    owned_run_id TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    edge_policy TEXT NOT NULL DEFAULT 'cascade',
    created_at REAL NOT NULL,
    released_at REAL,
    release_evidence_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY(owner_run_id) REFERENCES durable_runs(run_id),
    FOREIGN KEY(owned_run_id) REFERENCES durable_runs(run_id)
);
CREATE INDEX IF NOT EXISTS idx_durable_owned_by
    ON durable_run_ownership(owner_run_id, state, created_at);

-- A cancellation operation, its caller retries, and its cutoff snapshot.
CREATE TABLE IF NOT EXISTS durable_cancellations (
    cancellation_id TEXT PRIMARY KEY,
    target_run_id TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL,
    primary_cause_json TEXT NOT NULL,
    requested_by TEXT NOT NULL,
    cutoff_at REAL NOT NULL,
    mode TEXT NOT NULL,
    grace_deadline REAL NOT NULL,
    lease_owner TEXT,
    lease_epoch INTEGER NOT NULL DEFAULT 0,
    lease_expires_at REAL,
    diagnostics_json TEXT NOT NULL DEFAULT '{}',
    completed_at REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    FOREIGN KEY(target_run_id) REFERENCES durable_runs(run_id)
);
CREATE INDEX IF NOT EXISTS idx_durable_cancellation_work
    ON durable_cancellations(state, grace_deadline, updated_at);

CREATE TABLE IF NOT EXISTS durable_cancellation_requests (
    request_id TEXT PRIMARY KEY,
    cancellation_id TEXT,
    target_run_id TEXT NOT NULL,
    cause_json TEXT NOT NULL,
    requested_by TEXT NOT NULL,
    mode TEXT NOT NULL,
    grace_deadline REAL NOT NULL,
    accepted INTEGER NOT NULL,
    disposition TEXT NOT NULL,
    created_at REAL NOT NULL,
    FOREIGN KEY(cancellation_id) REFERENCES durable_cancellations(cancellation_id),
    FOREIGN KEY(target_run_id) REFERENCES durable_runs(run_id)
);

CREATE TABLE IF NOT EXISTS durable_cancellation_members (
    cancellation_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    depth INTEGER NOT NULL,
    state TEXT NOT NULL,
    effective_mode TEXT NOT NULL,
    grace_deadline REAL NOT NULL,
    attempt_id_at_cutoff TEXT,
    execution_group_id TEXT,
    delegated_cancellation_id TEXT,
    drained_at REAL,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY(cancellation_id, run_id),
    FOREIGN KEY(cancellation_id) REFERENCES durable_cancellations(cancellation_id),
    FOREIGN KEY(run_id) REFERENCES durable_runs(run_id),
    FOREIGN KEY(attempt_id_at_cutoff) REFERENCES durable_attempts(attempt_id),
    FOREIGN KEY(delegated_cancellation_id) REFERENCES durable_cancellations(cancellation_id)
);
CREATE INDEX IF NOT EXISTS idx_durable_cancel_member_work
    ON durable_cancellation_members(cancellation_id, state, depth DESC);
CREATE INDEX IF NOT EXISTS idx_durable_cancel_member_run
    ON durable_cancellation_members(run_id, state);

-- Physical Worker/descendant containment and restartable Reaper fencing.
CREATE TABLE IF NOT EXISTS durable_execution_groups (
    execution_group_id TEXT PRIMARY KEY,
    attempt_id TEXT NOT NULL UNIQUE,
    run_id TEXT NOT NULL,
    host_instance_id TEXT NOT NULL,
    slot_id INTEGER NOT NULL,
    slot_generation INTEGER NOT NULL,
    backend_kind TEXT NOT NULL,
    containment_ref TEXT NOT NULL,
    state TEXT NOT NULL,
    desired_stop TEXT,
    exit_code INTEGER,
    exit_evidence_json TEXT NOT NULL DEFAULT '{}',
    reaper_owner TEXT,
    reaper_epoch INTEGER NOT NULL DEFAULT 0,
    reaper_lease_expires_at REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    exited_at REAL,
    reaped_at REAL,
    FOREIGN KEY(attempt_id) REFERENCES durable_attempts(attempt_id),
    FOREIGN KEY(run_id) REFERENCES durable_runs(run_id)
);
CREATE INDEX IF NOT EXISTS idx_durable_execution_reap
    ON durable_execution_groups(state, host_instance_id, updated_at);

-- Evidence that prevents unsafe replay after a lost Worker outcome.
-- One row is one occurrence of uncertainty, not one business effect: the same
-- effect intent may become uncertain again under a later Attempt, and that new
-- occurrence needs its own open reconciliation while earlier evidence stays
-- immutable.
CREATE TABLE IF NOT EXISTS durable_recovery_blockers (
    blocker_id TEXT PRIMARY KEY,
    effect_intent_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    source_attempt_id TEXT NOT NULL,
    checkpoint_ref TEXT,
    state TEXT NOT NULL,
    reason_json TEXT NOT NULL,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    resolution_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    resolved_at REAL,
    UNIQUE(effect_intent_id, source_attempt_id),
    FOREIGN KEY(run_id) REFERENCES durable_runs(run_id),
    FOREIGN KEY(source_attempt_id) REFERENCES durable_attempts(attempt_id)
);
CREATE INDEX IF NOT EXISTS idx_durable_recovery_blocker
    ON durable_recovery_blockers(effect_intent_id, state);
CREATE INDEX IF NOT EXISTS idx_durable_recovery_blocker_run
    ON durable_recovery_blockers(run_id, state);

-- One recovery decision per source Attempt; retries consume the Run budget only
-- when a replacement Attempt is actually claimed.
CREATE TABLE IF NOT EXISTS durable_recovery_decisions (
    recovery_decision_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    source_attempt_id TEXT NOT NULL UNIQUE,
    -- Handler re-execution eligibility is persisted so a later human approval
    -- cannot grant a retry the failing execution never qualified for.
    source_retryable INTEGER NOT NULL DEFAULT 1,
    action TEXT NOT NULL,
    resolved_action TEXT,
    state TEXT NOT NULL,
    failure_class TEXT NOT NULL,
    policy_version INTEGER NOT NULL,
    retry_ordinal INTEGER,
    ready_at REAL,
    deadline_at REAL,
    reason_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    decided_at REAL,
    applied_at REAL,
    claimed_at REAL,
    expired_at REAL,
    FOREIGN KEY(run_id) REFERENCES durable_runs(run_id),
    FOREIGN KEY(source_attempt_id) REFERENCES durable_attempts(attempt_id),
    CHECK(policy_version > 0),
    CHECK(retry_ordinal IS NULL OR retry_ordinal > 0),
    CHECK(action IN ('retry', 'fail', 'require_decision', 'require_reconciliation')),
    -- An exhausted action may escalate rather than fail, so a resolved decision
    -- can also carry `require_decision` for the bounded sweep to publish.
    CHECK(resolved_action IS NULL
          OR resolved_action IN ('retry', 'fail', 'require_decision')),
    CHECK(state IN ('pending', 'approved', 'denied', 'applied', 'claimed', 'expired'))
);
CREATE INDEX IF NOT EXISTS idx_durable_recovery_decision_work
    ON durable_recovery_decisions(state, ready_at, created_at);

CREATE TABLE IF NOT EXISTS durable_restart_requests (
    request_id TEXT PRIMARY KEY,
    predecessor_run_id TEXT NOT NULL,
    new_run_id TEXT NOT NULL UNIQUE,
    checkpoint_ref TEXT,
    owner_run_id TEXT,
    created_at REAL NOT NULL,
    FOREIGN KEY(predecessor_run_id) REFERENCES durable_runs(run_id),
    FOREIGN KEY(new_run_id) REFERENCES durable_runs(run_id),
    FOREIGN KEY(owner_run_id) REFERENCES durable_runs(run_id)
);

-- Dependency barriers that wake a waiting logical Run.
CREATE TABLE IF NOT EXISTS durable_waits (
    wait_id TEXT PRIMARY KEY,
    waiter_run_id TEXT NOT NULL,
    barrier_generation INTEGER NOT NULL,
    kind TEXT NOT NULL,
    target_id TEXT,
    state TEXT NOT NULL,
    join_mode TEXT NOT NULL,
    deadline_at REAL,
    precondition_json TEXT NOT NULL DEFAULT '{}',
    human_purpose_json TEXT,
    result_ref TEXT,
    created_at REAL NOT NULL,
    settled_at REAL,
    FOREIGN KEY(waiter_run_id) REFERENCES durable_runs(run_id),
    CHECK(human_purpose_json IS NULL OR kind = 'human')
);
CREATE INDEX IF NOT EXISTS idx_durable_waiter
    ON durable_waits(waiter_run_id, barrier_generation, state);
CREATE INDEX IF NOT EXISTS idx_durable_wait_target
    ON durable_waits(kind, target_id, state);
CREATE INDEX IF NOT EXISTS idx_durable_wait_deadline
    ON durable_waits(state, deadline_at);

CREATE TABLE IF NOT EXISTS durable_results (
    result_ref TEXT PRIMARY KEY,
    result_digest TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

-- Append-only control-plane evidence; events never decide lifecycle state.
CREATE TABLE IF NOT EXISTS durable_control_events (
    event_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    run_id TEXT NOT NULL,
    attempt_id TEXT,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    occurred_at REAL NOT NULL,
    FOREIGN KEY(run_id) REFERENCES durable_runs(run_id)
);
CREATE INDEX IF NOT EXISTS idx_durable_events
    ON durable_control_events(run_id, event_seq);
"""


def legacy_database(path: Path) -> Path:
    """Build a legacy durable database: Session and continuation schemas plus the legacy tables.

    Args:
        path: Temporary SQLite file path for the legacy schema, e.g.
            ``Path("tmp/novel-17.sqlite3")``.

    Returns:
        The same path after creating the legacy session and continuation tables.

    Example:
        ``legacy_database(tmp_path / "novel-17.sqlite3")`` creates the database
        file that a retirement test can pass to the migration service.
    """
    store = SessionStore(path)
    connection = sqlite3.connect(store.path)
    try:
        connection.executescript(RUN_CONTINUATION_SCHEMA_SQL)
        connection.executescript(LEGACY_DURABLE_SCHEMA_SQL)
    finally:
        connection.close()
    return store.path


#: A legacy database written by the legacy runtime itself (generated on
#: 2026-09-24 before its deletion): ``session-1`` has turn ``turn-1`` paused on a
#: tool permission, its MainAgent Run ``waiting`` with an open suspension and a
#: ``waiting_approval`` journal row; ``session-2`` has one finished turn.
PAUSED_TURN_DUMP = Path(__file__).with_name("fixtures") / "legacy_paused_turn.sql"
#: Identities in that dump.
PAUSED_SESSION = "session-1"
PAUSED_TURN = "turn-1"
FINISHED_SESSION = "session-2"


def legacy_database_with_paused_turn(path: Path) -> Path:
    """Materialise the frozen legacy dump into a WAL database file.

    Args:
        path: Temporary SQLite file path; missing parent directories are created.
            For the chapter-12 retirement fixture, use
            ``tmp_path / "novel-17-paused.sqlite3"``.

    Returns:
        The same path after materializing the frozen database with a paused
        chapter turn and its legacy continuation rows.

    Example:
        ``legacy_database_with_paused_turn(tmp_path / "novel-17-paused.sqlite3")``
        provides the unresolved-turn database used by retirement recovery tests.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(PAUSED_TURN_DUMP.read_text(encoding="utf-8"))
    finally:
        connection.close()
    return path


__all__ = [
    "FINISHED_SESSION",
    "LEGACY_DURABLE_SCHEMA_SQL",
    "PAUSED_SESSION",
    "PAUSED_TURN",
    "PAUSED_TURN_DUMP",
    "legacy_database",
    "legacy_database_with_paused_turn",
]
