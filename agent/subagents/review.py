"""Optional host review port; the generic collector never owns workflow storage."""
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Mapping, Protocol, TypedDict, NotRequired

from agent.mailbox import MailboxControl, ToolQuestion


class ReviewAuthority(StrEnum):
    """Immutable authority declared before a child Run is created."""
    USER = 'user'
    MAIN_AGENT = 'main_agent'


class ReviewCandidate(TypedDict):
    """Host-owned review evidence shared by publication, display and reply guards.

    Authority is copied from immutable input. Candidate digest binds every check
    and human decision; counters describe the current user revision only. These
    fields are not parameters accepted from the model's submit_result schema.
    """
    task_id: str
    candidate_digest: str
    review_authority: str
    revision_count: int
    main_agent_returns: int
    main_agent_reasons: NotRequired[list[str]]
    title: str
    text_chars: int
    hard_checks: dict[str, Any]
    checks: dict[str, Any]


class SubmissionReview(Protocol):
    """Publish a candidate and inspect it before returning suspension intent."""

    def bind_mailbox(self, port: MailboxControl) -> None:
        """Bind a Worker capability without opening storage.

        Args:
            port: The current Attempt's fenced mailbox command capability.

        Returns:
            None; later calls must use this port only.

        Raises:
            RuntimeError: An implementation refuses cross-Attempt sharing.

        Transactions:
            No transaction during binding; the port owns command transactions.
        """
        ...

    async def submit(self, result: Mapping[str, Any], run_id: str, call_id: str) -> ToolQuestion:
        """Prepare review under application-owned persistence.

        Args:
            result: Host-validated structured candidate, including hard evidence.
            run_id: Immutable executor identity injected by ToolRuntime.
            call_id: Exact submit_result call identity injected by ToolRuntime.

        Returns:
            Host review intent; request and wait are still unpublished.

        Raises:
            Exception: Candidate persistence or inspection fails.

        Transactions:
            Application ports own candidate/check writes; the runner's existing
            suspension publisher owns request, wait and journal publication.
        """
        ...


@dataclass(frozen=True)
class ReviewCallArguments:
    """Inject trusted identities and preserve fenced port binding.

    Args:
        review: The per-executor application review port.

    Returns:
        An immutable argument preparation/binding adapter.

    Raises:
        None at construction.

    Transactions:
        No storage; application review owns later candidate/check writes.
    """
    review: SubmissionReview

    def __call__(self, arguments, context):
        """Add host identities after model argument validation.

        Args:
            arguments: Validated submit_result fields.
            context: ToolRuntime's trusted call identity.

        Returns:
            New handler arguments with Run and ToolCall identity attached.

        Raises:
            TypeError: Arguments are not a mapping.

        Transactions:
            Pure preparation; no writes or publication.
        """
        return {**arguments, '_run_id': context.run_id, '_call_id': context.tool_call_id}

    def bind_mailbox(self, port: MailboxControl) -> None:
        """Forward the current Worker capability to the review owner.

        Args:
            port: Attempt-fenced mailbox command port.

        Returns:
            None after binding the application adapter.

        Raises:
            RuntimeError: The adapter is already bound to another Attempt.

        Transactions:
            No I/O during binding.
        """
        self.review.bind_mailbox(port)
