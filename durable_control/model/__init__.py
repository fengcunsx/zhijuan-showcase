"""Closed model types for the durable control plane.

Nothing in this subpackage may import ``sqlite3`` or contain SQL: these are pure
domain values whose ``__post_init__`` expresses the *row-local* invariants of the
design. Cross-row rules (Attempt FINALIZED implies Group REAPED, one owner per
Run, one non-delegated ACTIVE cancellation Member per Run) live in the DDL and in
the commands, not here, because a single value cannot observe another row.
"""

from durable_control.model import enums
from durable_control.model.attempt import Attempt
from durable_control.model.barrier import BarrierConclusion, evaluate_barrier
from durable_control.model.cancellation import (
    Cancellation,
    CancellationMember,
    CancellationRequest,
)
from durable_control.model.event import ControlEvent
from durable_control.model.evidence import (
    CompletionEvidence,
    Evidence,
    ObservationEvidence,
    ReleaseEvidence,
    ResolutionEvidence,
    canonical_json,
    digest_of,
)
from durable_control.model.execution_group import ExecutionGroup
from durable_control.model.notification import Notification
from durable_control.model.ownership import Ownership
from durable_control.model.reconciliation import Reconciliation
from durable_control.model.result import StoredResult
from durable_control.model.run import RecoveryPolicy, Run, RetryArrangement, WaitRound
from durable_control.model.wait import Wait

__all__ = [
    "Attempt",
    "BarrierConclusion",
    "Cancellation",
    "CancellationMember",
    "CancellationRequest",
    "CompletionEvidence",
    "ControlEvent",
    "Evidence",
    "ExecutionGroup",
    "Notification",
    "ObservationEvidence",
    "Ownership",
    "Reconciliation",
    "RecoveryPolicy",
    "ReleaseEvidence",
    "ResolutionEvidence",
    "RetryArrangement",
    "Run",
    "StoredResult",
    "Wait",
    "WaitRound",
    "canonical_json",
    "digest_of",
    "enums",
    "evaluate_barrier",
]
