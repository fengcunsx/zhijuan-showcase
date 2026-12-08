"""Immutable output recovery declarations, independent of workflow and storage."""

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Protocol

HARD_CHECK_REJECTION_LIMIT = 3


@dataclass(frozen=True)
class OutputRetryPolicy:
    """Bound three independent in-Run recovery budgets; omitted means no retry.

    Token limits govern truncation only. Schema and empty-response corrections
    use the current output allocation and never restart already executed tools.

    Args:
        truncation_retries: Number of allowed truncation corrections.
        empty_retries: Number of allowed empty-response corrections.
        malformed_retries: Number of allowed structured-format corrections.
        base_tokens: Initial maximum completion allocation.
        ceiling_tokens: Maximum expanded completion allocation.
        budget_factor: Multiplier for each truncation correction.
        recovery_prompt: Trusted correction instruction, granting no authority.

    Returns:
        An immutable declaration for the TaskBrief identity.

    Raises:
        ValueError: A retry count is invalid or token limits are inconsistent.

    Transactions:
        Construction is pure. The caller owns Run input persistence; this type
        never reads or writes a transaction or changes an existing Run.
    """

    truncation_retries: int = 0
    empty_retries: int = 0
    malformed_retries: int = 0
    base_tokens: int = 32768
    ceiling_tokens: int = 32768
    budget_factor: int = 2
    recovery_prompt: str = "Return a complete structured result using subagent.submit_result."

    def __post_init__(self) -> None:
        """Validate construction without I/O; invalid limits raise ValueError."""
        if (any(type(v) is not int or v < 0 for v in
                (self.truncation_retries, self.empty_retries, self.malformed_retries))
                or not 0 < self.base_tokens <= self.ceiling_tokens or self.budget_factor < 1):
            raise ValueError("invalid output retry declaration")

    def to_dict(self) -> dict[str, Any]:
        """Export limits for the immutable TaskBrief digest without I/O.

        Args:
            None.

        Returns:
            A fresh JSON-compatible declaration mapping.

        Raises:
            None.

        Transactions:
            Pure export; the caller owns persistence.
        """
        return asdict(self)


@dataclass(frozen=True)
class SubmissionAssessment:
    """Trusted assessment; uncommittable output can never use the review override."""

    committable: bool
    evidence: Mapping[str, Any]


class SubmissionGate(Protocol):
    """Check a proposal before collection without effects.

    Args:
        None. Implementations receive their trusted policy at construction.

    Returns:
        A port whose assess method returns trusted commit/review evidence.

    Raises:
        None at the protocol boundary; implementations document invalid policy.

    Transactions:
        Assessment owns no transaction. The runner persists its evidence and
        correction count with the corresponding Tool result.
    """

    def assess(self, payload: Mapping[str, Any]) -> SubmissionAssessment:
        """Assess a proposal without accepting or writing it.

        Args:
            payload: Actual submitted structured content, not claimed checks.

        Returns:
            Whether the content is committable and its deterministic evidence.

        Raises:
            ValueError: Implementation policy is malformed.

        Transactions:
            Pure computation; caller persists the result atomically with progress.
        """
        ...
