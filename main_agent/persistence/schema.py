"""Persistence-owned schemas for MainAgent and Agent continuations."""

SESSION_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    current_revision INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS session_events (
    event_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    actor TEXT NOT NULL,
    turn_id TEXT,
    task_id TEXT,
    agent_run_id TEXT,
    tool_call_id TEXT,
    correlation_id TEXT,
    schema_version INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    UNIQUE(session_id, revision),
    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
);
CREATE INDEX IF NOT EXISTS idx_session_events_turn
    ON session_events(session_id, turn_id, revision);
CREATE INDEX IF NOT EXISTS idx_session_events_task
    ON session_events(session_id, task_id, revision);
CREATE TABLE IF NOT EXISTS session_snapshots (
    session_id TEXT PRIMARY KEY,
    revision INTEGER NOT NULL,
    state_json TEXT NOT NULL,
    state_digest TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
);
CREATE TABLE IF NOT EXISTS trace_events (
    trace_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    turn_id TEXT,
    task_id TEXT,
    agent_run_id TEXT,
    tool_call_id TEXT,
    correlation_id TEXT,
    phase TEXT,
    status TEXT,
    payload_json TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
);
CREATE INDEX IF NOT EXISTS idx_trace_session
    ON trace_events(session_id, trace_seq);
CREATE INDEX IF NOT EXISTS idx_trace_run
    ON trace_events(session_id, agent_run_id, trace_seq);
"""


RUN_CONTINUATION_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS agent_run_checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    root_run_id TEXT NOT NULL,
    parent_run_id TEXT,
    agent_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    checkpoint_digest TEXT NOT NULL,
    checkpoint_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(run_id, version),
    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
);
CREATE INDEX IF NOT EXISTS idx_run_checkpoint_current
    ON agent_run_checkpoints(session_id, run_id, version DESC);
CREATE TABLE IF NOT EXISTS runtime_suspensions (
    suspension_id TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    subject_digest TEXT NOT NULL,
    decision_json TEXT,
    created_at TEXT NOT NULL,
    decided_at TEXT,
    PRIMARY KEY(suspension_id, checkpoint_id),
    FOREIGN KEY(checkpoint_id) REFERENCES agent_run_checkpoints(checkpoint_id),
    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_one_open_suspension_per_run
    ON runtime_suspensions(run_id) WHERE status = 'open';
CREATE TABLE IF NOT EXISTS tool_execution_journal (
    execution_id TEXT PRIMARY KEY,
    suspension_id TEXT,
    checkpoint_id TEXT,
    journal_seq INTEGER,
    session_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    tool_call_id TEXT NOT NULL,
    state TEXT NOT NULL,
    idempotency TEXT NOT NULL,
    version INTEGER NOT NULL,
    outcome_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CONSTRAINT tool_effect_anchor CHECK (
        (suspension_id IS NOT NULL AND checkpoint_id IS NOT NULL)
        OR (journal_seq IS NOT NULL AND journal_seq > 0)
    ),
    CHECK ((suspension_id IS NULL) = (checkpoint_id IS NULL)),
    FOREIGN KEY(checkpoint_id) REFERENCES agent_run_checkpoints(checkpoint_id),
    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
);
CREATE INDEX IF NOT EXISTS idx_execution_recovery
    ON tool_execution_journal(session_id, state, updated_at);
"""
