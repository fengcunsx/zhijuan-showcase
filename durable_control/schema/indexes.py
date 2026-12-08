"""Indexes backing the Engine's P0-P6 queries and the design's uniqueness rules.

Each scanning index exists to make one phase's candidate query use a stable total
order without a full table scan; ``test_db20_*`` proves each one is actually
chosen by asserting on ``EXPLAIN QUERY PLAN``. The partial unique indexes are
constraints, not optimisations: they are the only place that "one non-delegated
ACTIVE member per Run" and "one idempotency key per scope" are enforced.
"""

from __future__ import annotations

#: The version-5 indexes; never edited (see ``ddl.BASE_DDL_STATEMENTS``).
BASE_INDEX_STATEMENTS: tuple[str, ...] = (
    # Constraint: one Run per (scope, key) among the keyed Runs only.
    """
    CREATE UNIQUE INDEX uq_runs_idempotency
        ON durable_runs(idempotency_scope, idempotency_key)
        WHERE idempotency_key IS NOT NULL
    """,
    # Constraint: one accepted submission identity per Wait kind.
    """
    CREATE UNIQUE INDEX uq_waits_submission
        ON durable_waits(kind, accepted_submission_id)
        WHERE accepted_submission_id IS NOT NULL
    """,
    # Constraint: a Run is controlled by at most one non-delegated ACTIVE member.
    """
    CREATE UNIQUE INDEX uq_members_active_non_delegated
        ON durable_cancellation_members(run_id)
        WHERE state = 'ACTIVE' AND delegated_cancellation_id IS NULL
    """,
    # P1: reconcile the Groups this host is responsible for.
    """
    CREATE INDEX idx_groups_host_reconcile
        ON durable_execution_groups(host_instance_id, stage, execution_group_id)
    """,
    # P2: Attempts whose startup handshake deadline has arrived.
    """
    CREATE INDEX idx_attempts_startup_expiry
        ON durable_attempts(stage, startup_deadline_at_us, attempt_id)
    """,
    # P2: Attempts whose lease has expired.
    """
    CREATE INDEX idx_attempts_lease_expiry
        ON durable_attempts(stage, lease_expires_at_us, attempt_id)
    """,
    # P2: cancellation members to advance, deepest first within a retry instant.
    """
    CREATE INDEX idx_members_active_progress
        ON durable_cancellation_members(state, retry_at_us, cancellation_id, depth, run_id)
    """,
    # P3: Groups with a stop intent or an observation still to take.
    """
    CREATE INDEX idx_groups_stop_and_reap
        ON durable_execution_groups(stage, desired_stop, retry_at_us, execution_group_id)
    """,
    # P4: defensive residue sweep over Groups and Attempts by stage.
    """
    CREATE INDEX idx_groups_stage_residue
        ON durable_execution_groups(stage, execution_group_id)
    """,
    """
    CREATE INDEX idx_attempts_stage_residue
        ON durable_attempts(stage, attempt_id)
    """,
    # P4: OPEN Waits whose deadline has arrived.
    """
    CREATE INDEX idx_waits_open_deadline
        ON durable_waits(state, deadline_at_us, wait_id)
    """,
    # P4: Runs holding a retry arrangement past its recovery deadline.
    """
    CREATE INDEX idx_runs_retry_expiry
        ON durable_runs(recovery_deadline_at_us, run_id)
        WHERE retry_source_attempt_id IS NOT NULL
    """,
    # P4: Runs that still owe terminal obligations.
    """
    CREATE INDEX idx_runs_terminal_obligations
        ON durable_runs(stage, updated_at_us, run_id)
    """,
    # P5: READY Runs in claim order.
    """
    CREATE INDEX idx_runs_claim_order
        ON durable_runs(stage, priority DESC, created_at_us, run_id)
    """,
    # Notification hook: a recipient's pending inbox in stable order.
    """
    CREATE INDEX idx_notifications_inbox
        ON durable_notifications(recipient_run_id, state, created_order, notification_id)
    """,
    # Reconciliation: open occurrences, and lookup by effect identity.
    """
    CREATE INDEX idx_reconciliations_open
        ON durable_reconciliations(state, created_at_us, reconciliation_id)
    """,
    """
    CREATE INDEX idx_reconciliations_effect
        ON durable_reconciliations(effect_intent_id, state)
    """,
    # Aggregation of one Wait round from its members alone.
    """
    CREATE INDEX idx_waits_round
        ON durable_waits(waiter_run_id, generation, state, wait_id)
    """,
    # Ownership traversal of a LIVE scope, and the cycle check that walks it.
    """
    CREATE INDEX idx_ownership_owner
        ON durable_run_ownership(owner_run_id, state, owned_run_id)
    """,
    # Every Group of one Run, for the "all Groups REAPED" terminal gate.
    """
    CREATE INDEX idx_groups_by_run
        ON durable_execution_groups(run_id, stage, execution_group_id)
    """,
    # Every Attempt of one Run, for the "all Attempts FINALIZED" claim gate.
    """
    CREATE INDEX idx_attempts_by_run
        ON durable_attempts(run_id, stage, attempt_id)
    """,
    # Audit lookup by subject.
    """
    CREATE INDEX idx_events_by_run
        ON durable_control_events(run_id, event_seq)
    """,
)


#: What version 6 adds (Q23): replay lookups by the deciding session event.
V6_INDEX_STATEMENTS: tuple[str, ...] = (
    # A human decision's replay finds its disposition by the event id.
    """
    CREATE INDEX idx_reconciliations_by_decision_event
        ON durable_reconciliations(decision_event_id)
    """,
    """
    CREATE INDEX idx_reconciliation_conflicts_by_submitter
        ON durable_reconciliation_conflicts(submitter_kind, submitter_ref)
    """,
)

#: What version 7 adds (Q24 §5.3): the host probe's scan of due remote-stop
#: doubts. Partial, so it holds only the rows the probe can ever want.
V7_INDEX_STATEMENTS: tuple[str, ...] = (
    """
    CREATE INDEX idx_reconciliations_probe_due
        ON durable_reconciliations(probe_due_at_us, reconciliation_id)
        WHERE state = 'OPEN' AND reason_code = 'REMOTE_UNCONFIRMED'
    """,
)

#: Every index a fresh installation of the current version creates.
INDEX_STATEMENTS: tuple[str, ...] = (
    BASE_INDEX_STATEMENTS + V6_INDEX_STATEMENTS + V7_INDEX_STATEMENTS
)
