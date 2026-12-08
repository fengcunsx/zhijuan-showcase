"""The 16 authoritative tables of the durable control plane.

Every enumeration column carries a ``CHECK`` generated from the closed Python
enum, so the two cannot drift. Every combination the design calls illegal *and*
expressible in one row is rejected here rather than by a later sweep. Cross-row
rules deliberately stay out: they belong to the narrow commands, which can see
more than one row inside a transaction.

History is retained: every foreign key is ``ON DELETE RESTRICT`` and no
lifecycle cascade exists, so a completed object cannot take its evidence with it.

Thirteen of the tables hold lifecycle state. The fourteenth,
``durable_command_receipts``, holds submission receipts and is explicitly not a
second lifecycle truth; see ADR-0029. Version 6 adds two audit tables for the
human decision channel (Q23): ``durable_reconciliation_waivers`` and
``durable_reconciliation_conflicts``. Neither is lifecycle state: a waiver
leaves its obligation OPEN, and a conflict record changes nothing.
"""

from __future__ import annotations

from durable_control.model.enums import (
    Acceptance,
    AttemptStage,
    BackendKind,
    BackoffKind,
    CancellationMode,
    CancellationState,
    CompletionDelivery,
    DesiredStop,
    ExecutionReason,
    FailureAction,
    CancellationCapability,
    CheckpointCapability,
    EffectKind,
    GroupStage,
    JoinMode,
    NotificationState,
    NotificationType,
    Observation,
    OrphanAction,
    OutcomeKind,
    OwnershipState,
    ReconciliationCapability,
    ReconciliationClosedBy,
    ReconciliationConflictKind,
    ReconciliationReason,
    ReconciliationResolutionKind,
    ReconciliationState,
    ReconciliationTargetKind,
    RequestDisposition,
    ResultKind,
    RetryReason,
    RetrySafety,
    RunKind,
    RunStage,
    SealReason,
    StopReason,
    StorageKind,
    SuppressionReason,
    TerminalReason,
    Verdict,
    WaitCancelReason,
    WaitConclusion,
    WaitKind,
    WaitResolutionKind,
    WaitState,
    WaitSubmissionSource,
    check_values,
)
from durable_control.schema.frozen_v6 import V5_DDL_STATEMENTS, V6_ADDED_DDL_STATEMENTS

TABLE_NAMES: tuple[str, ...] = (
    "durable_runtime_meta",
    "durable_results",
    "durable_runs",
    "durable_attempts",
    "durable_execution_groups",
    "durable_waits",
    "durable_run_ownership",
    "durable_cancellation_requests",
    "durable_cancellations",
    "durable_cancellation_members",
    "durable_reconciliations",
    "durable_notifications",
    "durable_command_receipts",
    "durable_control_events",
    "durable_reconciliation_waivers",
    "durable_reconciliation_conflicts",
)


_META = """
-- Schema version and the activity version that closes the lost-wakeup race.
CREATE TABLE durable_runtime_meta (
    singleton_id INTEGER PRIMARY KEY CHECK(singleton_id = 1),
    schema_version INTEGER NOT NULL CHECK(schema_version > 0),
    activity_version INTEGER NOT NULL CHECK(activity_version >= 0),
    created_at_us INTEGER NOT NULL,
    updated_at_us INTEGER NOT NULL
)
"""


_RESULTS = f"""
-- Immutable typed bodies. Lifecycle rows cite these; they never copy a body.
CREATE TABLE durable_results (
    result_ref TEXT PRIMARY KEY,
    result_kind TEXT NOT NULL CHECK(result_kind IN {check_values(ResultKind)}),
    storage_kind TEXT NOT NULL CHECK(storage_kind IN {check_values(StorageKind)}),
    result_digest TEXT NOT NULL,
    byte_count INTEGER NOT NULL CHECK(byte_count >= 0),
    payload_json TEXT,
    external_ref TEXT,
    created_at_us INTEGER NOT NULL,
    UNIQUE(result_kind, result_digest),
    CHECK(
        (storage_kind = 'INLINE' AND payload_json IS NOT NULL AND external_ref IS NULL)
     OR (storage_kind = 'EXTERNAL' AND external_ref IS NOT NULL AND payload_json IS NULL)
    )
)
"""


_RUNS = f"""
-- The logical task: current stage, execution position, wait round and verdict.
CREATE TABLE durable_runs (
    run_id TEXT PRIMARY KEY,
    candidacy_version INTEGER NOT NULL CHECK(candidacy_version > 0),
    session_id TEXT NOT NULL CHECK(length(session_id) > 0),
    root_run_id TEXT NOT NULL,
    created_by_run_id TEXT,
    turn_id TEXT,
    -- Revision of the UserMessageReceived this root MAIN_AGENT Run was verified
    -- against at creation (rework D4); only create_run writes it.
    turn_origin_revision INTEGER,
    task_id TEXT,
    kind TEXT NOT NULL CHECK(kind IN {check_values(RunKind)}),

    input_json TEXT NOT NULL,
    input_digest TEXT NOT NULL CHECK(length(input_digest) > 0),
    idempotency_scope TEXT NOT NULL CHECK(length(idempotency_scope) > 0),
    idempotency_key TEXT,

    adapter_id TEXT NOT NULL CHECK(length(adapter_id) > 0),
    adapter_version TEXT NOT NULL CHECK(length(adapter_version) > 0),
    capability_digest TEXT NOT NULL CHECK(length(capability_digest) > 0),
    authorization_ref TEXT NOT NULL CHECK(length(authorization_ref) > 0),

    -- Immutable snapshot of the trusted safety contract (core model 17.2/17.3;
    -- ruling Q5.2). capability_digest checks it; recovery reads it.
    cap_retry_safety TEXT NOT NULL CHECK(cap_retry_safety IN {check_values(RetrySafety)}),
    cap_effect_kind TEXT NOT NULL CHECK(cap_effect_kind IN {check_values(EffectKind)}),
    cap_cancellation TEXT NOT NULL
        CHECK(cap_cancellation IN {check_values(CancellationCapability)}),
    cap_reconciliation TEXT NOT NULL
        CHECK(cap_reconciliation IN {check_values(ReconciliationCapability)}),
    cap_checkpoint TEXT NOT NULL CHECK(cap_checkpoint IN {check_values(CheckpointCapability)}),

    stage TEXT NOT NULL CHECK(stage IN {check_values(RunStage)}),
    version INTEGER NOT NULL CHECK(version > 0),
    priority INTEGER NOT NULL,
    created_at_us INTEGER NOT NULL,
    updated_at_us INTEGER NOT NULL,
    terminal_at_us INTEGER,

    current_attempt_id TEXT,
    execution_epoch INTEGER NOT NULL CHECK(execution_epoch >= 0),
    checkpoint_ref TEXT,

    recovery_policy_version INTEGER NOT NULL CHECK(recovery_policy_version > 0),
    failure_action TEXT NOT NULL CHECK(failure_action IN {check_values(FailureAction)}),
    orphan_action TEXT NOT NULL CHECK(orphan_action IN {check_values(OrphanAction)}),
    max_retries INTEGER NOT NULL CHECK(max_retries >= 0),
    backoff_kind TEXT NOT NULL CHECK(backoff_kind IN {check_values(BackoffKind)}),
    backoff_base_us INTEGER NOT NULL CHECK(backoff_base_us >= 0),
    backoff_max_us INTEGER NOT NULL CHECK(backoff_max_us >= backoff_base_us),
    recovery_deadline_at_us INTEGER,
    retry_budget_used INTEGER NOT NULL CHECK(retry_budget_used >= 0),

    retry_source_attempt_id TEXT,
    retry_not_before_at_us INTEGER,
    retry_reason_code TEXT CHECK(retry_reason_code IS NULL
        OR retry_reason_code IN {check_values(RetryReason)}),
    retry_reason_ref TEXT,

    wait_generation INTEGER NOT NULL CHECK(wait_generation >= 0),
    wait_join_mode TEXT CHECK(wait_join_mode IS NULL
        OR wait_join_mode IN {check_values(JoinMode)}),
    wait_acceptance TEXT CHECK(wait_acceptance IS NULL
        OR wait_acceptance IN {check_values(Acceptance)}),
    wait_conclusion TEXT CHECK(wait_conclusion IS NULL
        OR wait_conclusion IN {check_values(WaitConclusion)}),
    wait_winner_wait_id TEXT,
    wait_result_ref TEXT,
    wait_resolved_at_us INTEGER,

    completion_delivery TEXT NOT NULL
        CHECK(completion_delivery IN {check_values(CompletionDelivery)}),
    completion_recipient_run_id TEXT,

    verdict TEXT CHECK(verdict IS NULL OR verdict IN {check_values(Verdict)}),
    verdict_at_us INTEGER,
    result_ref TEXT,
    terminal_reason_code TEXT CHECK(terminal_reason_code IS NULL
        OR terminal_reason_code IN {check_values(TerminalReason)}),

    -- How long a confirmable remote stop may stay unconfirmed before the Run
    -- ends FAILURE / REMOTE_STOP_UNCONFIRMED; frozen from the policy at creation
    -- (Q24 S5, S10). Present exactly for a REMOTE_CONFIRMABLE Run.
    policy_remote_stop_window_us INTEGER,

    -- Pure computation cannot forbid replay.
    CHECK(cap_effect_kind <> 'NONE' OR cap_retry_safety = 'SAFE_REPLAY'),
    -- Budget never exceeds the policy that authorised it.
    CHECK(retry_budget_used <= max_retries),
    -- READY and TERMINAL hold no execution position.
    CHECK(stage NOT IN ('READY', 'TERMINAL') OR current_attempt_id IS NULL),
    -- The verdict triple is wholly absent or wholly present.
    CHECK(
        (verdict IS NULL AND verdict_at_us IS NULL AND terminal_reason_code IS NULL)
     OR (verdict IS NOT NULL AND verdict_at_us IS NOT NULL
         AND terminal_reason_code IS NOT NULL)
    ),
    -- A verdict exists exactly in FINALIZING and TERMINAL.
    CHECK(
        (stage IN ('FINALIZING', 'TERMINAL') AND verdict IS NOT NULL)
     OR (stage NOT IN ('FINALIZING', 'TERMINAL') AND verdict IS NULL)
    ),
    -- terminal_at_us exists exactly in TERMINAL.
    CHECK(
        (stage = 'TERMINAL' AND terminal_at_us IS NOT NULL)
     OR (stage <> 'TERMINAL' AND terminal_at_us IS NULL)
    ),
    -- The pending retry arrangement is wholly absent or wholly present.
    CHECK(
        (retry_source_attempt_id IS NULL AND retry_not_before_at_us IS NULL
         AND retry_reason_code IS NULL AND retry_reason_ref IS NULL)
     OR (retry_source_attempt_id IS NOT NULL AND retry_not_before_at_us IS NOT NULL
         AND retry_reason_code IS NOT NULL AND retry_reason_ref IS NOT NULL)
    ),
    -- A claimable arrangement never coexists with an accepted verdict.
    CHECK(retry_source_attempt_id IS NULL
          OR (verdict IS NULL AND stage IN ('RUNNING', 'READY'))),
    -- The wait round configuration is wholly absent or wholly present.
    CHECK(
        (wait_generation = 0 AND wait_join_mode IS NULL AND wait_acceptance IS NULL
         AND wait_conclusion IS NULL)
     OR (wait_generation > 0 AND wait_join_mode IS NOT NULL AND wait_acceptance IS NOT NULL
         AND wait_conclusion IS NOT NULL)
    ),
    -- A Run that has never suspended carries no trace of a round at all.
    CHECK(wait_generation > 0
          OR (wait_winner_wait_id IS NULL AND wait_result_ref IS NULL
              AND wait_resolved_at_us IS NULL)),
    -- PENDING carries no outcome of the round.
    CHECK(wait_conclusion IS NULL OR wait_conclusion <> 'PENDING'
          OR (wait_winner_wait_id IS NULL AND wait_result_ref IS NULL
              AND wait_resolved_at_us IS NULL)),
    -- A settled round always binds a result and a resolved instant.
    CHECK(wait_conclusion IS NULL OR wait_conclusion = 'PENDING'
          OR (wait_result_ref IS NOT NULL AND wait_resolved_at_us IS NOT NULL)),
    -- Only a satisfied ANY round records a winner; ALL never does.
    CHECK(wait_winner_wait_id IS NULL
          OR (wait_join_mode = 'ANY' AND wait_conclusion = 'SATISFIED')),
    CHECK(NOT (wait_join_mode = 'ANY' AND wait_conclusion = 'SATISFIED')
          OR wait_winner_wait_id IS NOT NULL),
    -- Delivery mode and recipient agree, and a run never notifies itself.
    CHECK(
        (completion_delivery = 'NONE' AND completion_recipient_run_id IS NULL)
     OR (completion_delivery = 'NOTIFY' AND completion_recipient_run_id IS NOT NULL
         AND completion_recipient_run_id <> run_id)
    ),
    CHECK(created_by_run_id IS NULL OR created_by_run_id <> run_id),
    CHECK(turn_origin_revision IS NULL
          OR (kind = 'MAIN_AGENT' AND created_by_run_id IS NULL AND turn_id IS NOT NULL
              AND turn_origin_revision > 0)),
    -- A confirmable remote stop always has a positive window. NULL is tested
    -- explicitly: SQLite accepts a CHECK whose expression is NULL (Q24 S20).
    CHECK(cap_cancellation <> 'REMOTE_CONFIRMABLE'
          OR (policy_remote_stop_window_us IS NOT NULL AND policy_remote_stop_window_us > 0)),
    CHECK(cap_cancellation = 'REMOTE_CONFIRMABLE' OR policy_remote_stop_window_us IS NULL),

    -- Session identity is enforced, not assumed: the durable tables are
    -- installed into the same control database as the Session schema.
    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE RESTRICT,
    FOREIGN KEY(root_run_id) REFERENCES durable_runs(run_id) ON DELETE RESTRICT,
    FOREIGN KEY(created_by_run_id) REFERENCES durable_runs(run_id) ON DELETE RESTRICT,
    FOREIGN KEY(completion_recipient_run_id) REFERENCES durable_runs(run_id)
        ON DELETE RESTRICT,
    FOREIGN KEY(checkpoint_ref) REFERENCES durable_results(result_ref) ON DELETE RESTRICT,
    FOREIGN KEY(result_ref) REFERENCES durable_results(result_ref) ON DELETE RESTRICT,
    FOREIGN KEY(wait_result_ref) REFERENCES durable_results(result_ref) ON DELETE RESTRICT,
    -- The current Attempt must be an Attempt of this very Run. Deferred because
    -- claim_run writes the Run row and the Attempt row in the same transaction.
    FOREIGN KEY(run_id, current_attempt_id) REFERENCES durable_attempts(run_id, attempt_id)
        ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED,
    FOREIGN KEY(run_id, retry_source_attempt_id)
        REFERENCES durable_attempts(run_id, attempt_id)
        ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED
)
"""


_ATTEMPTS = f"""
-- One execution authorisation: its fence, its immutable basis, and its seal.
CREATE TABLE durable_attempts (
    attempt_id TEXT PRIMARY KEY,
    candidacy_version INTEGER NOT NULL CHECK(candidacy_version > 0),
    run_id TEXT NOT NULL,
    attempt_number INTEGER NOT NULL CHECK(attempt_number > 0),
    run_execution_epoch INTEGER NOT NULL CHECK(run_execution_epoch > 0),

    execution_reason TEXT NOT NULL
        CHECK(execution_reason IN {check_values(ExecutionReason)}),
    source_attempt_id TEXT,
    retry_ordinal INTEGER CHECK(retry_ordinal IS NULL OR retry_ordinal > 0),
    execution_basis_json TEXT NOT NULL,
    execution_basis_digest TEXT NOT NULL CHECK(length(execution_basis_digest) > 0),

    stage TEXT NOT NULL CHECK(stage IN {check_values(AttemptStage)}),
    claimed_at_us INTEGER NOT NULL,
    started_at_us INTEGER,
    sealed_at_us INTEGER,
    finalized_at_us INTEGER,

    startup_deadline_at_us INTEGER NOT NULL,
    worker_id TEXT NOT NULL CHECK(length(worker_id) > 0),
    lease_epoch INTEGER NOT NULL CHECK(lease_epoch > 0),
    lease_expires_at_us INTEGER NOT NULL,
    heartbeat_at_us INTEGER NOT NULL,
    first_heartbeat_at_us INTEGER,

    outcome_kind TEXT CHECK(outcome_kind IS NULL
        OR outcome_kind IN {check_values(OutcomeKind)}),
    seal_reason TEXT CHECK(seal_reason IS NULL OR seal_reason IN {check_values(SealReason)}),
    result_ref TEXT,
    checkpoint_ref TEXT,
    error_json TEXT NOT NULL DEFAULT '{{}}',
    reconciliation_id TEXT,

    UNIQUE(run_id, attempt_number),
    UNIQUE(run_id, run_execution_epoch),
    -- Lets the Run's composite foreign keys prove an Attempt belongs to it.
    UNIQUE(run_id, attempt_id),

    -- A retry origin exists exactly for RECOVERY_RETRY.
    CHECK(
        (execution_reason = 'RECOVERY_RETRY' AND source_attempt_id IS NOT NULL
         AND retry_ordinal IS NOT NULL)
     OR (execution_reason <> 'RECOVERY_RETRY' AND source_attempt_id IS NULL
         AND retry_ordinal IS NULL)
    ),
    -- CLAIMED and RUNNING carry no seal facts at all. This includes the
    -- references: a pre-seal Attempt that stored a result, a checkpoint or a
    -- reconciliation would be a fact the model layer cannot see.
    CHECK(stage NOT IN ('CLAIMED', 'RUNNING')
          OR (outcome_kind IS NULL AND seal_reason IS NULL AND sealed_at_us IS NULL
              AND result_ref IS NULL AND checkpoint_ref IS NULL
              AND reconciliation_id IS NULL)),
    -- SEALED and FINALIZED carry a complete seal.
    CHECK(stage NOT IN ('SEALED', 'FINALIZED')
          OR (outcome_kind IS NOT NULL AND seal_reason IS NOT NULL
              AND sealed_at_us IS NOT NULL)),
    CHECK(stage <> 'RUNNING' OR started_at_us IS NOT NULL),
    CHECK(stage <> 'CLAIMED' OR started_at_us IS NULL),
    CHECK(
        (stage = 'FINALIZED' AND finalized_at_us IS NOT NULL)
     OR (stage <> 'FINALIZED' AND finalized_at_us IS NULL)
    ),
    CHECK(source_attempt_id IS NULL OR source_attempt_id <> attempt_id),

    FOREIGN KEY(run_id) REFERENCES durable_runs(run_id) ON DELETE RESTRICT,
    -- A recovery source must be an Attempt of the same Run.
    FOREIGN KEY(run_id, source_attempt_id) REFERENCES durable_attempts(run_id, attempt_id)
        ON DELETE RESTRICT,
    FOREIGN KEY(result_ref) REFERENCES durable_results(result_ref) ON DELETE RESTRICT,
    FOREIGN KEY(checkpoint_ref) REFERENCES durable_results(result_ref) ON DELETE RESTRICT,
    -- Deferred: seal_attempt writes the Attempt and its reconciliation together.
    FOREIGN KEY(reconciliation_id) REFERENCES durable_reconciliations(reconciliation_id)
        ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED
)
"""


_EXECUTION_GROUPS = f"""
-- The physical containment of exactly one Attempt: intent, observation, fence.
CREATE TABLE durable_execution_groups (
    execution_group_id TEXT PRIMARY KEY,
    candidacy_version INTEGER NOT NULL CHECK(candidacy_version > 0),
    attempt_id TEXT NOT NULL UNIQUE,
    run_id TEXT NOT NULL,

    host_instance_id TEXT NOT NULL CHECK(length(host_instance_id) > 0),
    backend_kind TEXT NOT NULL CHECK(backend_kind IN {check_values(BackendKind)}),
    containment_ref TEXT NOT NULL CHECK(length(containment_ref) > 0),
    slot_id TEXT,
    slot_generation INTEGER NOT NULL DEFAULT 0 CHECK(slot_generation >= 0),

    stage TEXT NOT NULL CHECK(stage IN {check_values(GroupStage)}),
    created_at_us INTEGER NOT NULL,
    tracking_at_us INTEGER,
    reaped_at_us INTEGER,

    desired_stop TEXT NOT NULL CHECK(desired_stop IN {check_values(DesiredStop)}),
    grace_deadline_at_us INTEGER,
    stop_reason_code TEXT CHECK(stop_reason_code IS NULL
        OR stop_reason_code IN {check_values(StopReason)}),

    observation TEXT NOT NULL CHECK(observation IN {check_values(Observation)}),
    observation_evidence_json TEXT,
    observation_digest TEXT,
    observed_at_us INTEGER,

    reaper_owner TEXT,
    reaper_epoch INTEGER NOT NULL DEFAULT 0 CHECK(reaper_epoch >= 0),
    reaper_lease_expires_at_us INTEGER,

    root_exit_code INTEGER,
    root_exited_at_us INTEGER,
    last_error_json TEXT NOT NULL DEFAULT '{{}}',
    retry_at_us INTEGER,
    updated_at_us INTEGER NOT NULL,

    -- REAPED requires a proven EMPTY containment; nothing else has a reaped instant.
    CHECK(
        (stage = 'REAPED' AND reaped_at_us IS NOT NULL AND observation = 'EMPTY'
         AND observation_evidence_json IS NOT NULL AND observation_digest IS NOT NULL
         AND observed_at_us IS NOT NULL)
     OR (stage <> 'REAPED' AND reaped_at_us IS NULL)
    ),
    -- Evidence, digest and instant are one group: wholly absent or wholly
    -- present. Absent means no sample has ever been taken, which is the initial
    -- UNKNOWN. A recorded UNKNOWN is a real observation and carries its
    -- evidence like any other; LIVE and EMPTY can never be claimed without it.
    CHECK(
        (observation_evidence_json IS NULL AND observation_digest IS NULL
         AND observed_at_us IS NULL)
     OR (observation_evidence_json IS NOT NULL AND observation_digest IS NOT NULL
         AND observed_at_us IS NOT NULL)
    ),
    CHECK(observation = 'UNKNOWN' OR observation_evidence_json IS NOT NULL),
    -- A stop intent always states its reason, and NONE carries no deadline.
    CHECK(
        (desired_stop = 'NONE' AND stop_reason_code IS NULL
         AND grace_deadline_at_us IS NULL)
     OR (desired_stop <> 'NONE' AND stop_reason_code IS NOT NULL)
    ),
    CHECK(stage <> 'TRACKING' OR tracking_at_us IS NOT NULL),
    -- The Reaper fence is whole or absent; half a fence must not exist. An
    -- absent fence is only ever the initial state, because the epoch is never
    -- reset and the owner is never cleared (ADR-0029).
    CHECK(
        (reaper_owner IS NULL AND reaper_epoch = 0
         AND reaper_lease_expires_at_us IS NULL)
     OR (reaper_owner IS NOT NULL AND reaper_epoch > 0
         AND reaper_lease_expires_at_us IS NOT NULL)
    ),

    FOREIGN KEY(run_id) REFERENCES durable_runs(run_id) ON DELETE RESTRICT,
    -- Group, Attempt and Run identities must agree.
    FOREIGN KEY(run_id, attempt_id) REFERENCES durable_attempts(run_id, attempt_id)
        ON DELETE RESTRICT
)
"""


_WAITS = f"""
-- One member condition of one Wait generation. The rule lives on the waiter Run.
CREATE TABLE durable_waits (
    wait_id TEXT PRIMARY KEY,
    candidacy_version INTEGER NOT NULL CHECK(candidacy_version > 0),
    waiter_run_id TEXT NOT NULL,
    generation INTEGER NOT NULL CHECK(generation > 0),
    participant_key TEXT NOT NULL CHECK(length(participant_key) > 0),

    kind TEXT NOT NULL CHECK(kind IN {check_values(WaitKind)}),
    condition_json TEXT NOT NULL,
    condition_digest TEXT NOT NULL CHECK(length(condition_digest) > 0),
    target_run_id TEXT,
    deadline_at_us INTEGER,

    state TEXT NOT NULL CHECK(state IN {check_values(WaitState)}),
    created_at_us INTEGER NOT NULL,
    resolved_at_us INTEGER,

    resolution_kind TEXT CHECK(resolution_kind IS NULL
        OR resolution_kind IN {check_values(WaitResolutionKind)}),
    resolution_json TEXT,
    result_ref TEXT,
    submission_source TEXT CHECK(submission_source IS NULL
        OR submission_source IN {check_values(WaitSubmissionSource)}),
    accepted_submission_id TEXT,
    cancel_reason_code TEXT CHECK(cancel_reason_code IS NULL
        OR cancel_reason_code IN {check_values(WaitCancelReason)}),

    -- One round has a fixed member set: no duplicates, no later additions.
    UNIQUE(waiter_run_id, generation, participant_key),

    CHECK(
        (kind = 'CHILD_RUN' AND target_run_id IS NOT NULL)
     OR (kind <> 'CHILD_RUN' AND target_run_id IS NULL)
    ),
    CHECK(kind <> 'TIMER' OR deadline_at_us IS NOT NULL),
    CHECK(target_run_id IS NULL OR target_run_id <> waiter_run_id),
    CHECK(state <> 'OPEN' OR (resolved_at_us IS NULL AND resolution_kind IS NULL
          AND result_ref IS NULL AND accepted_submission_id IS NULL
          AND submission_source IS NULL AND cancel_reason_code IS NULL)),
    CHECK(state <> 'RESOLVED' OR (resolved_at_us IS NOT NULL AND resolution_kind IS NOT NULL
          AND resolution_json IS NOT NULL AND result_ref IS NOT NULL
          AND submission_source IS NOT NULL AND accepted_submission_id IS NOT NULL
          AND cancel_reason_code IS NULL)),
    CHECK(state <> 'CANCELLED' OR (resolved_at_us IS NOT NULL
          AND cancel_reason_code IS NOT NULL AND resolution_kind IS NULL
          AND resolution_json IS NULL AND result_ref IS NULL
          AND submission_source IS NULL AND accepted_submission_id IS NULL)),

    FOREIGN KEY(waiter_run_id) REFERENCES durable_runs(run_id) ON DELETE RESTRICT,
    FOREIGN KEY(target_run_id) REFERENCES durable_runs(run_id) ON DELETE RESTRICT,
    FOREIGN KEY(result_ref) REFERENCES durable_results(result_ref) ON DELETE RESTRICT
)
"""


_OWNERSHIP = f"""
-- One lifecycle responsibility edge. The primary key is the child: one owner.
CREATE TABLE durable_run_ownership (
    owned_run_id TEXT PRIMARY KEY,
    owner_run_id TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN {check_values(OwnershipState)}),
    created_at_us INTEGER NOT NULL,
    released_at_us INTEGER,
    release_evidence_json TEXT,
    release_evidence_digest TEXT,

    CHECK(owned_run_id <> owner_run_id),
    CHECK(
        (state = 'LIVE' AND released_at_us IS NULL AND release_evidence_json IS NULL
         AND release_evidence_digest IS NULL)
     OR (state = 'RELEASED' AND released_at_us IS NOT NULL
         AND release_evidence_json IS NOT NULL AND release_evidence_digest IS NOT NULL)
    ),

    FOREIGN KEY(owned_run_id) REFERENCES durable_runs(run_id) ON DELETE RESTRICT,
    FOREIGN KEY(owner_run_id) REFERENCES durable_runs(run_id) ON DELETE RESTRICT
)
"""


_CANCELLATION_REQUESTS = f"""
-- One caller request and its stable receipt. Immutable after creation.
CREATE TABLE durable_cancellation_requests (
    request_id TEXT PRIMARY KEY,
    request_digest TEXT NOT NULL CHECK(length(request_digest) > 0),
    requested_by TEXT NOT NULL CHECK(length(requested_by) > 0),
    target_run_id TEXT NOT NULL,
    requested_mode TEXT NOT NULL CHECK(requested_mode IN {check_values(CancellationMode)}),
    requested_deadline_at_us INTEGER,
    cause_json TEXT NOT NULL,
    cause_digest TEXT NOT NULL,
    disposition TEXT NOT NULL CHECK(disposition IN {check_values(RequestDisposition)}),
    cancellation_id TEXT,
    created_at_us INTEGER NOT NULL,

    CHECK(
        (disposition = 'ALREADY_TERMINAL' AND cancellation_id IS NULL)
     OR (disposition <> 'ALREADY_TERMINAL' AND cancellation_id IS NOT NULL)
    ),

    FOREIGN KEY(target_run_id) REFERENCES durable_runs(run_id) ON DELETE RESTRICT,
    FOREIGN KEY(cancellation_id) REFERENCES durable_cancellations(cancellation_id)
        ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED
)
"""


_CANCELLATIONS = f"""
-- One merged operation over one ownership scope. At most one per target.
CREATE TABLE durable_cancellations (
    cancellation_id TEXT PRIMARY KEY,
    target_run_id TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL CHECK(state IN {check_values(CancellationState)}),
    root_mode TEXT NOT NULL CHECK(root_mode IN {check_values(CancellationMode)}),
    root_grace_deadline_at_us INTEGER,
    primary_request_id TEXT NOT NULL,
    cause_json TEXT NOT NULL,
    cause_digest TEXT NOT NULL,
    accepted_at_us INTEGER NOT NULL,
    updated_at_us INTEGER NOT NULL,
    completed_at_us INTEGER,
    version INTEGER NOT NULL CHECK(version > 0),

    CHECK(
        (state = 'ACTIVE' AND completed_at_us IS NULL)
     OR (state = 'COMPLETED' AND completed_at_us IS NOT NULL)
    ),

    FOREIGN KEY(target_run_id) REFERENCES durable_runs(run_id) ON DELETE RESTRICT,
    FOREIGN KEY(primary_request_id)
        REFERENCES durable_cancellation_requests(request_id)
        ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED
)
"""


_CANCELLATION_MEMBERS = f"""
-- One Run's share of a cancellation scope, with its fixed cutoff identities.
CREATE TABLE durable_cancellation_members (
    cancellation_id TEXT NOT NULL,
    candidacy_version INTEGER NOT NULL CHECK(candidacy_version > 0),
    run_id TEXT NOT NULL,
    depth INTEGER NOT NULL CHECK(depth >= 0),
    cutoff_attempt_id TEXT,
    cutoff_execution_group_id TEXT,
    delegated_cancellation_id TEXT,
    effective_mode TEXT NOT NULL CHECK(effective_mode IN {check_values(CancellationMode)}),
    effective_grace_deadline_at_us INTEGER,
    state TEXT NOT NULL CHECK(state IN {check_values(CancellationState)}),
    completed_at_us INTEGER,
    completion_evidence_json TEXT,
    completion_evidence_digest TEXT,
    last_error_json TEXT NOT NULL DEFAULT '{{}}',
    last_evidence_json TEXT NOT NULL DEFAULT '{{}}',
    retry_at_us INTEGER,
    intervention_required INTEGER NOT NULL DEFAULT 0
        CHECK(intervention_required IN (0, 1)),

    PRIMARY KEY(cancellation_id, run_id),

    CHECK(delegated_cancellation_id IS NULL
          OR delegated_cancellation_id <> cancellation_id),
    CHECK(
        (state = 'ACTIVE' AND completed_at_us IS NULL
         AND completion_evidence_json IS NULL AND completion_evidence_digest IS NULL)
     OR (state = 'COMPLETED' AND completed_at_us IS NOT NULL
         AND completion_evidence_json IS NOT NULL
         AND completion_evidence_digest IS NOT NULL)
    ),

    FOREIGN KEY(cancellation_id) REFERENCES durable_cancellations(cancellation_id)
        ON DELETE RESTRICT,
    FOREIGN KEY(run_id) REFERENCES durable_runs(run_id) ON DELETE RESTRICT,
    FOREIGN KEY(run_id, cutoff_attempt_id)
        REFERENCES durable_attempts(run_id, attempt_id) ON DELETE RESTRICT,
    FOREIGN KEY(cutoff_execution_group_id)
        REFERENCES durable_execution_groups(execution_group_id) ON DELETE RESTRICT,
    FOREIGN KEY(delegated_cancellation_id)
        REFERENCES durable_cancellations(cancellation_id) ON DELETE RESTRICT
)
"""


_RECONCILIATIONS = f"""
-- One uncertain-effect occurrence. It blocks unsafe recovery; it grants nothing.
CREATE TABLE durable_reconciliations (
    reconciliation_id TEXT PRIMARY KEY,
    effect_intent_id TEXT NOT NULL CHECK(length(effect_intent_id) > 0),
    run_id TEXT NOT NULL,
    source_attempt_id TEXT NOT NULL,
    target_kind TEXT NOT NULL CHECK(target_kind IN {check_values(ReconciliationTargetKind)}),
    target_identity_json TEXT NOT NULL,
    target_identity_digest TEXT NOT NULL CHECK(length(target_identity_digest) > 0),
    -- The session stream's revision when the obligation opened: a user turn may
    -- close it only if its message is strictly later (rework D4).
    opened_at_session_revision INTEGER NOT NULL CHECK(opened_at_session_revision >= 0),
    state TEXT NOT NULL CHECK(state IN {check_values(ReconciliationState)}),
    reason_code TEXT NOT NULL CHECK(reason_code IN {check_values(ReconciliationReason)}),
    reason_ref TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    evidence_digest TEXT NOT NULL,
    resolution_kind TEXT CHECK(resolution_kind IS NULL
        OR resolution_kind IN {check_values(ReconciliationResolutionKind)}),
    resolution_json TEXT,
    resolution_digest TEXT,
    submitted_by TEXT,
    created_at_us INTEGER NOT NULL,
    resolved_at_us INTEGER,
    version INTEGER NOT NULL CHECK(version > 0),
    -- Which authority closed it (Q23 design §2.3); set exactly when RESOLVED.
    closed_by_kind TEXT
        CHECK(closed_by_kind IS NULL OR closed_by_kind IN {check_values(ReconciliationClosedBy)}),
    decision_event_id TEXT CHECK(decision_event_id IS NULL OR length(decision_event_id) > 0),
    -- Q24: the absolute instant after which an unconfirmed confirmable remote
    -- stop ends its Run FAILURE, written in the registering seal and never
    -- changed (trigger); and the host probe's schedule, lease and generation.
    remote_stop_deadline_at_us INTEGER,
    probe_due_at_us INTEGER,
    probe_lease_until_us INTEGER,
    probe_generation INTEGER NOT NULL DEFAULT 0 CHECK(probe_generation >= 0),
    probe_count INTEGER NOT NULL DEFAULT 0 CHECK(probe_count >= 0),
    last_probe_json TEXT,

    -- One row per occurrence, not per effect kind.
    UNIQUE(effect_intent_id, source_attempt_id),

    CHECK(
        (state = 'OPEN' AND resolution_kind IS NULL AND resolution_json IS NULL
         AND resolution_digest IS NULL AND submitted_by IS NULL AND resolved_at_us IS NULL)
     OR (state = 'RESOLVED' AND resolution_kind IS NOT NULL AND resolution_json IS NOT NULL
         AND resolution_digest IS NOT NULL AND submitted_by IS NOT NULL
         AND resolved_at_us IS NOT NULL)
    ),
    -- Only a remote-stop doubt carries a deadline or a probe schedule.
    CHECK(reason_code = 'REMOTE_UNCONFIRMED'
          OR (remote_stop_deadline_at_us IS NULL AND probe_due_at_us IS NULL
              AND probe_lease_until_us IS NULL AND probe_generation = 0
              AND probe_count = 0 AND last_probe_json IS NULL)),

    FOREIGN KEY(run_id) REFERENCES durable_runs(run_id) ON DELETE RESTRICT,
    FOREIGN KEY(run_id, source_attempt_id)
        REFERENCES durable_attempts(run_id, attempt_id) ON DELETE RESTRICT
)
"""


_NOTIFICATIONS = f"""
-- The three-state delivery inbox. Suppression never impersonates consumption.
CREATE TABLE durable_notifications (
    notification_id TEXT PRIMARY KEY,
    source_run_id TEXT NOT NULL,
    recipient_run_id TEXT NOT NULL,
    notification_type TEXT NOT NULL
        CHECK(notification_type IN {check_values(NotificationType)}),
    source_terminal_version INTEGER NOT NULL CHECK(source_terminal_version > 0),
    verdict TEXT NOT NULL CHECK(verdict IN {check_values(Verdict)}),
    result_ref TEXT,
    state TEXT NOT NULL CHECK(state IN {check_values(NotificationState)}),
    created_order INTEGER NOT NULL UNIQUE CHECK(created_order > 0),
    created_at_us INTEGER NOT NULL,
    consumed_at_us INTEGER,
    suppressed_at_us INTEGER,
    suppression_reason_code TEXT CHECK(suppression_reason_code IS NULL
        OR suppression_reason_code IN {check_values(SuppressionReason)}),
    context_commit_ref TEXT,

    UNIQUE(source_run_id, recipient_run_id, notification_type),
    CHECK(source_run_id <> recipient_run_id),
    CHECK(state <> 'PENDING' OR (consumed_at_us IS NULL AND suppressed_at_us IS NULL
          AND suppression_reason_code IS NULL AND context_commit_ref IS NULL)),
    CHECK(state <> 'CONSUMED' OR (consumed_at_us IS NOT NULL
          AND context_commit_ref IS NOT NULL AND suppressed_at_us IS NULL
          AND suppression_reason_code IS NULL)),
    CHECK(state <> 'SUPPRESSED' OR (suppressed_at_us IS NOT NULL
          AND suppression_reason_code IS NOT NULL AND consumed_at_us IS NULL
          AND context_commit_ref IS NULL)),

    FOREIGN KEY(source_run_id) REFERENCES durable_runs(run_id) ON DELETE RESTRICT,
    FOREIGN KEY(recipient_run_id) REFERENCES durable_runs(run_id) ON DELETE RESTRICT,
    FOREIGN KEY(result_ref) REFERENCES durable_results(result_ref) ON DELETE RESTRICT
)
"""


_RECEIPTS = """
-- Submission receipts: identity, conflict detection, and the first return value.
--
-- This table is NOT a second lifecycle truth. The authoritative tables remain
-- the only source of current state; a receipt exists so that a caller which lost
-- the response can replay its request and receive the original result with zero
-- writes, long after the Run itself has moved on. Recomputing that from current
-- rows is impossible, because later commands overwrite them (ADR-0029).
--
-- An architecture test forbids any query or scheduling module from reading it.
CREATE TABLE durable_command_receipts (
    command_kind TEXT NOT NULL CHECK(length(command_kind) > 0),
    submission_identity TEXT NOT NULL CHECK(length(submission_identity) > 0),
    content_digest TEXT NOT NULL CHECK(length(content_digest) > 0),
    result_json TEXT NOT NULL,
    result_digest TEXT NOT NULL CHECK(length(result_digest) > 0),
    applied_activity_version INTEGER NOT NULL CHECK(applied_activity_version > 0),
    created_at_us INTEGER NOT NULL,

    PRIMARY KEY(command_kind, submission_identity)
)
"""


_EVENTS = """
-- Append-only audit, committed with the transition it describes. Never a queue.
CREATE TABLE durable_control_events (
    event_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    event_type TEXT NOT NULL,
    run_id TEXT NOT NULL,
    attempt_id TEXT,
    execution_group_id TEXT,
    cancellation_id TEXT,
    aggregate_version INTEGER NOT NULL CHECK(aggregate_version > 0),
    payload_json TEXT NOT NULL,
    payload_digest TEXT NOT NULL,
    occurred_at_us INTEGER NOT NULL,

    FOREIGN KEY(run_id) REFERENCES durable_runs(run_id) ON DELETE RESTRICT,
    FOREIGN KEY(attempt_id) REFERENCES durable_attempts(attempt_id) ON DELETE RESTRICT,
    FOREIGN KEY(execution_group_id)
        REFERENCES durable_execution_groups(execution_group_id) ON DELETE RESTRICT,
    FOREIGN KEY(cancellation_id) REFERENCES durable_cancellations(cancellation_id)
        ON DELETE RESTRICT
)
"""


# --------------------------------------------------------------------------- #
# Version 6 added the Q23 audit tables. Version 7 (Q24) rebuilds durable_runs and
# durable_reconciliations: SQLite cannot change a CHECK, and both gained enum
# members. A fresh database runs DDL_STATEMENTS; an upgraded one ends with the
# same stored text because the upgrade recreates the two tables from exactly
# _RUNS and _RECONCILIATIONS (durable_control.schema.upgrades). Every other table
# keeps its version-6 text, which frozen_v6 holds literally.
# --------------------------------------------------------------------------- #

#: A conflict is recorded only for an execution or a person (Q23 design §5.3); a
#: probe never records one. Pinned to the version-6 members so the table keeps
#: its version-6 text while ReconciliationClosedBy grows.
_CONFLICT_SUBMITTERS = "('OWNER_EXECUTION','SESSION_AGENT_EXECUTION','HUMAN_DECISION')"

_WAIVERS = """
-- A person knowingly stopped reconciling one obligation (Q23 design W2). The
-- obligation stays OPEN: its effect is still unknown. One row per obligation,
-- never updated or deleted (triggers); it survives a later RESOLVED.
CREATE TABLE durable_reconciliation_waivers (
    reconciliation_id TEXT PRIMARY KEY,
    decision_event_id TEXT NOT NULL UNIQUE CHECK(length(decision_event_id) > 0),
    principal_actor TEXT NOT NULL CHECK(length(principal_actor) > 0),
    risk_notice_id TEXT NOT NULL CHECK(length(risk_notice_id) > 0),
    risk_notice_digest TEXT NOT NULL CHECK(length(risk_notice_digest) > 0),
    reason TEXT NOT NULL CHECK(length(trim(reason)) > 0),
    answer_digest TEXT NOT NULL CHECK(length(answer_digest) > 0),
    waived_at_us INTEGER NOT NULL,

    FOREIGN KEY(reconciliation_id)
        REFERENCES durable_reconciliations(reconciliation_id) ON DELETE RESTRICT
)
"""


_CONFLICTS = f"""
-- An authenticated submission that lost (Q23 design §5.3): committed, never
-- rolled back with the refusal it produced. Append-only (triggers).
CREATE TABLE durable_reconciliation_conflicts (
    reconciliation_id TEXT NOT NULL,
    submitter_kind TEXT NOT NULL
        CHECK(submitter_kind IN {_CONFLICT_SUBMITTERS}),
    -- A person: the EffectDecisionSubmitted event id. An execution: run/attempt.
    submitter_ref TEXT NOT NULL CHECK(length(submitter_ref) > 0),
    principal_actor TEXT,
    content_digest TEXT NOT NULL CHECK(length(content_digest) > 0),
    kind TEXT NOT NULL CHECK(kind IN {check_values(ReconciliationConflictKind)}),
    prevailing_ref TEXT NOT NULL CHECK(length(prevailing_ref) > 0),
    recorded_at_us INTEGER NOT NULL,

    PRIMARY KEY(reconciliation_id, submitter_kind, submitter_ref, content_digest),
    CHECK((submitter_kind = 'HUMAN_DECISION') = (principal_actor IS NOT NULL)),

    FOREIGN KEY(reconciliation_id)
        REFERENCES durable_reconciliations(reconciliation_id) ON DELETE RESTRICT
)
"""



#: Version 5's table statements, as old databases store them.
BASE_DDL_STATEMENTS: tuple[str, ...] = V5_DDL_STATEMENTS

#: What version 6 added after version 5, as old databases store it.
V6_DDL_STATEMENTS: tuple[str, ...] = V6_ADDED_DDL_STATEMENTS

#: The two tables version 7 rebuilds, by name, with their current statements.
V7_REBUILT_TABLES: dict[str, str] = {
    "durable_runs": _RUNS,
    "durable_reconciliations": _RECONCILIATIONS,
}

#: Every statement a fresh installation of the current version executes.
DDL_STATEMENTS: tuple[str, ...] = (
    _META,
    _RESULTS,
    _RUNS,
    _ATTEMPTS,
    _EXECUTION_GROUPS,
    _WAITS,
    _OWNERSHIP,
    _CANCELLATION_REQUESTS,
    _CANCELLATIONS,
    _CANCELLATION_MEMBERS,
    _RECONCILIATIONS,
    _NOTIFICATIONS,
    _RECEIPTS,
    _EVENTS,
    _WAIVERS,
    _CONFLICTS,
)

# Frozen version-7 Attempt definition for offline upgrade verification.
V7_ATTEMPTS = _ATTEMPTS.replace("    first_heartbeat_at_us INTEGER,\n", "")
V7_DDL_STATEMENTS: tuple[str, ...] = tuple(
    V7_ATTEMPTS if statement == _ATTEMPTS else statement for statement in DDL_STATEMENTS
)
V8_REBUILT_TABLES: dict[str, str] = {"durable_attempts": _ATTEMPTS}
