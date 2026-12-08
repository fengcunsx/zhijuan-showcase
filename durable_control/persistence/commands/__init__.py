"""The 20 narrow unit-of-work commands: the only writers of control state.

Each module holds one command in two forms: ``open_<name>`` opens its own short
``BEGIN IMMEDIATE`` transaction, and ``<name>_participant`` joins the caller's.
The participant never commits, never rolls back, and never nests a transaction,
which is what lets a child's terminal publication and a parent's Barrier progress
land in one commit.

Two facts about the set as a whole are load-bearing:

* ``terminalize_run`` is the single publication and release entry point shared by
  success, final failure and cancellation. ``reap_and_finalize`` calls its
  participant; it never copies its SQL.
* ``claim_run`` is the only way any Attempt is created — initial, continuation,
  startup recovery, failure retry and orphan replacement alike.
"""

from durable_control.persistence.commands.append_journal_batch import (
    JournalSubmission,
    JournalResult,
    append_journal_batch_participant,
    open_append_journal_batch,
)
from durable_control.persistence.commands.publish_background_tool import (
    BackgroundToolChildFactory,
    BackgroundToolChildPlan,
    PublishBackgroundToolRequest,
    PublishBackgroundToolResult,
    background_tool_run_id,
    open_publish_background_tool,
    publish_background_tool_participant,
)
from durable_control.persistence.commands.base import (
    CommandDisposition,
    CommandOutcome,
)
from durable_control.persistence.commands.cancel_wait_generation import (
    WithdrawalSubmission,
    CancelRoundResult,
    cancel_wait_generation_participant,
    open_cancel_wait_generation,
)
from durable_control.persistence.commands.claim_reaper import (
    ReaperLease,
    claim_reaper_participant,
    open_claim_reaper,
)
from durable_control.persistence.commands.claim_run import (
    ClaimRunRequest,
    ClaimRunResult,
    claim_run_participant,
    open_claim_run,
)
from durable_control.persistence.commands.consume_notifications import (
    ConsumeSubmission,
    ConsumeResult,
    consume_notifications_participant,
    open_consume_notifications,
)
from durable_control.persistence.commands.create_run import (
    CreateRunRequest,
    CreateRunResult,
    create_run_participant,
    open_create_run,
)
from durable_control.persistence.commands.expire_retry_arrangement import (
    ExpirySubmission,
    ExpireRetryResult,
    expire_retry_arrangement_participant,
    open_expire_retry_arrangement,
)
from durable_control.persistence.commands.heartbeat_attempt import (
    HeartbeatResult,
    heartbeat_attempt_participant,
    open_heartbeat_attempt,
)
from durable_control.persistence.commands.progress_cancellation import (
    CompletionSubmission,
    CompleteMember,
    ExpireRemoteStop,
    ProgressRequest,
    ProgressResult,
    RecordBlocked,
    open_progress_cancellation,
    progress_cancellation_participant,
)
from durable_control.persistence.commands.reap_and_finalize import (
    ReapRequest,
    ReapResult,
    SystemSeal,
    open_reap_and_finalize,
    reap_and_finalize_participant,
)
from durable_control.persistence.commands.record_group_observation import (
    ObservationResult,
    open_record_group_observation,
    record_group_observation_participant,
)
from durable_control.persistence.commands.request_cancel import (
    CancelRequest,
    CancelRequestResult,
    open_request_cancel,
    request_cancel_participant,
)
from durable_control.persistence.commands.request_group_stop import (
    GroupStopResult,
    open_request_group_stop,
    request_group_stop_participant,
)
from durable_control.persistence.commands.seal_attempt import (
    AcceptVerdict,
    ArrangeRetry,
    EnterCancelling,
    ReconciliationSpec,
    ReturnToAdmission,
    SealAttemptRequest,
    SealAttemptResult,
    SealFacts,
    SystemAuthority,
    WorkerAuthority,
    open_seal_attempt,
    seal_attempt_participant,
)
from durable_control.persistence.commands.settle_wait import (
    SettleWaitResult,
    open_settle_wait,
    settle_wait_participant,
)
from durable_control.persistence.commands.submit_reconciliation import (
    ReconciliationResult,
    ReconciliationSubmission,
    open_submit_reconciliation,
    submit_reconciliation_participant,
)
from durable_control.persistence.commands.decide_reconciliation import (
    decide_reconciliation_participant,
    open_decide_reconciliation,
)
from durable_control.persistence.reconciliation_authority import (
    HumanDecision,
    OwnerExecution,
    SessionAgentExecution,
)
from durable_control.persistence.commands.suspend_with_waits import (
    SuspendRequest,
    SuspendResult,
    open_suspend_with_waits,
    suspend_with_waits_participant,
)
from durable_control.persistence.commands.terminalize_run import (
    TerminalizeRequest,
    TerminalizeResult,
    open_terminalize_run,
    terminalize_run_participant,
)
from durable_control.persistence.commands.worker_ready import (
    ReadySubmission,
    WorkerReadyResult,
    open_worker_ready,
    worker_ready_participant,
)

#: Every unit-of-work command, in the order the design lists them. The
#: architecture test asserts this tuple has exactly 20 entries and that each name
#: has both an ``open_*`` and a ``*_participant`` form. The nineteenth,
#: ``decide_reconciliation``, is the Q23 human decision channel (ADR-0029 §19 as
#: revised); it is replayed from the disposition its session event names, not
#: from a receipt.
#: The twentieth command, append_journal_batch, publishes application journal
#: records under the current RUNNING Worker's fence (ADR-0032).
UNIT_OF_WORK_COMMANDS: tuple[str, ...] = (
    "create_run",
    "suspend_with_waits",
    "settle_wait",
    "cancel_wait_generation",
    "claim_run",
    "worker_ready",
    "heartbeat_attempt",
    "seal_attempt",
    "request_group_stop",
    "claim_reaper",
    "record_group_observation",
    "reap_and_finalize",
    "request_cancel",
    "progress_cancellation",
    "terminalize_run",
    "consume_notifications",
    "submit_reconciliation",
    "expire_retry_arrangement",
    "decide_reconciliation",
    "append_journal_batch",
)

from durable_control.persistence.commands import cancel_wait_generation as cancel_wait_generation_module
from durable_control.persistence.commands import claim_run as claim_run_module
from durable_control.persistence.commands import consume_notifications as consume_notifications_module
from durable_control.persistence.commands import create_run as create_run_module
from durable_control.persistence.commands import expire_retry_arrangement as expire_retry_arrangement_module
from durable_control.persistence.commands import progress_cancellation as progress_cancellation_module
from durable_control.persistence.commands import reap_and_finalize as reap_and_finalize_module
from durable_control.persistence.commands import request_cancel as request_cancel_module
from durable_control.persistence.commands import seal_attempt as seal_attempt_module
from durable_control.persistence.commands import settle_wait as settle_wait_module
from durable_control.persistence.commands import submit_reconciliation as submit_reconciliation_module
from durable_control.persistence.commands import suspend_with_waits as suspend_with_waits_module
from durable_control.persistence.commands import terminalize_run as terminalize_run_module
from durable_control.persistence.commands import worker_ready as worker_ready_module
from durable_control.persistence.commands import append_journal_batch as append_journal_batch_module

#: Every receipt-backed command's submission contract, keyed by command kind.
#:
#: The registry is production state, not a test fixture, so the acceptance
#: matrix reads the same declaration the commands compare against. A test-side
#: copy could fall behind the code it is meant to constrain, and the round that
#: let it fall behind would be the round that stopped catching anything.
SUBMISSION_CONTRACTS = {
    contract.command_kind: contract
    for contract in (
        append_journal_batch_module.CONTRACT,
        cancel_wait_generation_module.CONTRACT,
        claim_run_module.CONTRACT,
        consume_notifications_module.CONTRACT,
        create_run_module.CONTRACT,
        expire_retry_arrangement_module.CONTRACT,
        progress_cancellation_module.CONTRACT,
        reap_and_finalize_module.CONTRACT,
        request_cancel_module.CONTRACT,
        seal_attempt_module.CONTRACT,
        settle_wait_module.CONTRACT,
        submit_reconciliation_module.CONTRACT,
        suspend_with_waits_module.CONTRACT,
        terminalize_run_module.CONTRACT,
        worker_ready_module.CONTRACT,
    )
}


__all__ = [
    "JournalSubmission",
    "JournalResult",
    "BackgroundToolChildFactory",
    "BackgroundToolChildPlan",
    "PublishBackgroundToolRequest",
    "PublishBackgroundToolResult",
    "background_tool_run_id",
    "open_append_journal_batch",
    "append_journal_batch_participant",
    "open_publish_background_tool",
    "publish_background_tool_participant",
    "HumanDecision",
    "decide_reconciliation_participant",
    "open_decide_reconciliation",
    "ReadySubmission",
    "CompletionSubmission",
    "ExpirySubmission",
    "ConsumeSubmission",
    "WithdrawalSubmission",
    "SUBMISSION_CONTRACTS",
    "AcceptVerdict",
    "ArrangeRetry",
    "CancelRequest",
    "CancelRequestResult",
    "CancelRoundResult",
    "ClaimRunRequest",
    "ClaimRunResult",
    "CommandDisposition",
    "CommandOutcome",
    "CompleteMember",
    "ExpireRemoteStop",
    "ProgressRequest",
    "RecordBlocked",
    "ConsumeResult",
    "CreateRunRequest",
    "CreateRunResult",
    "EnterCancelling",
    "ExpireRetryResult",
    "GroupStopResult",
    "HeartbeatResult",
    "ObservationResult",
    "ProgressResult",
    "ReapRequest",
    "ReapResult",
    "ReaperLease",
    "OwnerExecution",
    "ReconciliationResult",
    "ReconciliationSpec",
    "SessionAgentExecution",
    "ReturnToAdmission",
    "ReconciliationSubmission",
    "SealAttemptRequest",
    "SealAttemptResult",
    "SealFacts",
    "SettleWaitResult",
    "SuspendRequest",
    "SuspendResult",
    "SystemAuthority",
    "SystemSeal",
    "TerminalizeRequest",
    "TerminalizeResult",
    "UNIT_OF_WORK_COMMANDS",
    "WorkerAuthority",
    "WorkerReadyResult",
    "cancel_wait_generation_participant",
    "claim_reaper_participant",
    "claim_run_participant",
    "consume_notifications_participant",
    "create_run_participant",
    "expire_retry_arrangement_participant",
    "heartbeat_attempt_participant",
    "open_cancel_wait_generation",
    "open_claim_reaper",
    "open_claim_run",
    "open_consume_notifications",
    "open_create_run",
    "open_expire_retry_arrangement",
    "open_heartbeat_attempt",
    "open_progress_cancellation",
    "open_reap_and_finalize",
    "open_record_group_observation",
    "open_request_cancel",
    "open_request_group_stop",
    "open_seal_attempt",
    "open_settle_wait",
    "open_submit_reconciliation",
    "open_suspend_with_waits",
    "open_terminalize_run",
    "open_worker_ready",
    "progress_cancellation_participant",
    "reap_and_finalize_participant",
    "record_group_observation_participant",
    "request_cancel_participant",
    "request_group_stop_participant",
    "seal_attempt_participant",
    "settle_wait_participant",
    "submit_reconciliation_participant",
    "suspend_with_waits_participant",
    "terminalize_run_participant",
    "worker_ready_participant",
]
