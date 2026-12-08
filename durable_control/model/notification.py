"""The Notification: a three-state inbox row for background completion delivery."""

from __future__ import annotations

from dataclasses import dataclass

from durable_control.errors import InvariantViolation
from durable_control.model.enums import (
    NotificationState,
    NotificationType,
    SuppressionReason,
    Verdict,
)


@dataclass(frozen=True, slots=True)
class Notification:
    """Durable terminal completion offered by a child Run to a recipient Run.

        A notification is not considered consumed when read: PENDING becomes CONSUMED only in
        the same commit that updates recipient context. SUPPRESSED records an explicit reason
        and never impersonates delivery.

        Args:
            notification_id: Stable inbox identity for the child completion.
            source_run_id: Terminal Run that produced the notification.
            recipient_run_id: Parent/owner Run receiving it; must differ from source.
            notification_type: Closed completion event semantic.
            source_terminal_version: Terminal row version whose result is being delivered.
            verdict: Source Run's immutable terminal verdict.
            result_ref: Optional immutable result body published by the source.
            state: PENDING, CONSUMED or SUPPRESSED lifecycle.
            created_order: Positive order within the recipient's inbox.
            created_at_us: Creation instant in the shared clock domain.
            consumed_at_us: Consumption instant only for CONSUMED.
            suppressed_at_us: Suppression instant only for SUPPRESSED.
            suppression_reason: Explicit reason only for SUPPRESSED.
            context_commit_ref: Recipient context transaction only for CONSUMED.

        Example:
            A completed chapter research child creates a PENDING notification for its planner
            parent. When the MainAgent next consumes it, context commit ref is stored with the
            notification in one transaction; if the parent already terminated, it is SUPPRESSED.
    """

    notification_id: str
    source_run_id: str
    recipient_run_id: str
    notification_type: NotificationType
    source_terminal_version: int
    verdict: Verdict
    result_ref: str | None
    state: NotificationState
    created_order: int
    created_at_us: int
    consumed_at_us: int | None
    suppressed_at_us: int | None
    suppression_reason: SuppressionReason | None
    context_commit_ref: str | None

    def __post_init__(self) -> None:
        """Run the identity and lifecycle field checks for an immutable inbox row.

            Raises:
                InvariantViolation: An identity is missing, source equals recipient, an ordering or
                    terminal version is non-positive, or state-specific fields disagree.

            Returns:
                None after both row-local validation phases pass.

            Example:
                A CONSUMED chapter completion with consumed_at_us and context_commit_ref and no
                suppression details is valid; mixing suppression time into it is rejected.
        """
        self._check_identity()
        self._check_state_fields()

    def _check_identity(self) -> None:
        """Require distinct source and recipient Runs and positive durable ordering fields.

            Raises:
                InvariantViolation: Notification/source/recipient id is empty, a Run notifies itself,
                    terminal version is not positive, or recipient order is below one.

            Returns:
                None when the completion can be uniquely addressed and ordered in the inbox.

            Example:
                Research child ``run-research-ch12`` may notify planner ``run-outline-ch12`` at
                order 1; the same Run id in both fields is rejected.
        """
        if not self.notification_id or not self.source_run_id or not self.recipient_run_id:
            raise InvariantViolation("a notification needs its identity, source and recipient")
        if self.source_run_id == self.recipient_run_id:
            raise InvariantViolation("a run cannot notify itself")
        if self.source_terminal_version <= 0:
            raise InvariantViolation("a notification needs the source terminal version")
        if self.created_order <= 0:
            raise InvariantViolation("created_order starts at 1")

    def _check_state_fields(self) -> None:
        """Enforce the mutually exclusive fields for pending, consumed and suppressed rows.

            Raises:
                InvariantViolation: PENDING has terminal details; CONSUMED lacks its commit reference
                    or carries suppression fields; SUPPRESSED lacks reason/time or carries consumption.

            Returns:
                None when fields match the immutable lifecycle state.

            Example:
                A late research result for terminal parent ``run-outline-ch12`` may be SUPPRESSED
                with its reason/time and no context commit ref; it cannot be marked CONSUMED.
        """
        if self.state is NotificationState.PENDING:
            if self.consumed_at_us is not None or self.suppressed_at_us is not None:
                raise InvariantViolation("a PENDING notification has no terminal instant")
            if self.context_commit_ref is not None or self.suppression_reason is not None:
                raise InvariantViolation("a PENDING notification has no terminal detail")
            return
        if self.state is NotificationState.CONSUMED:
            if self.consumed_at_us is None or self.context_commit_ref is None:
                raise InvariantViolation("a CONSUMED notification binds a context commit")
            if self.suppressed_at_us is not None or self.suppression_reason is not None:
                raise InvariantViolation("a CONSUMED notification was not suppressed")
            return
        if self.suppressed_at_us is None or self.suppression_reason is None:
            raise InvariantViolation("a SUPPRESSED notification needs its instant and reason")
        if self.context_commit_ref is not None or self.consumed_at_us is not None:
            raise InvariantViolation("suppression never impersonates consumption")
