"""Host-owned request for a tool to wait for a human candidate decision."""
from dataclasses import dataclass


@dataclass(frozen=True)
class HumanReviewRequest:
    """Immutable candidate approval binding; the suspension publisher owns writes.

    Args:
        approval_id: Stable, digest-bound business approval identity.
        candidate_digest: Candidate being shown to the user.
        task_id: Task owning the candidate.

    Returns:
        Request intent consumed by ToolRuntime and AgentRunner.

    Raises:
        None: Construction performs no I/O or validation.

    Transactions:
        No transaction is opened. The application records approval evidence;
        the existing suspension publisher atomically parks the Run.
    """
    approval_id: str
    candidate_digest: str
    task_id: str
