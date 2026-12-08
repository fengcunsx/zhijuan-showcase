"""The append-only control event, committed with the transition it describes."""

from __future__ import annotations

from dataclasses import dataclass

from durable_control.errors import InvariantViolation
from durable_control.model.enums import EventType


@dataclass(frozen=True, slots=True)
class ControlEvent:
    """Append-only audit fact committed atomically with the state transition it describes.

        Events explain state after the fact; scheduling reads authoritative lifecycle rows instead.
        The transition and its event share one transaction. Routine heartbeat renewal does not
        emit one.

        Args:
            event_seq: Database sequence assigned on insert, or None before persistence.
            event_id: Stable idempotency identity of this event.
            event_type: Closed transition category.
            run_id: Aggregate Run whose state changed.
            attempt_id: Related Attempt, when the transition is Attempt-scoped.
            execution_group_id: Related physical containment Group, if involved.
            cancellation_id: Related cancellation operation, if involved.
            aggregate_version: Positive Run version after this transition.
            payload_json: Canonical details for audit/replay diagnostics.
            payload_digest: Digest binding the event payload.
            occurred_at_us: Positive instant in the injected clock domain.

        Example:
            Creating ``run-novel7-ch12`` writes its READY Run and a RUN_CREATED event at aggregate
            version 1 in the same transaction; rollback leaves neither visible.
    """

    event_seq: int | None
    event_id: str
    event_type: EventType
    run_id: str
    attempt_id: str | None
    execution_group_id: str | None
    cancellation_id: str | None
    aggregate_version: int
    payload_json: str
    payload_digest: str
    occurred_at_us: int

    def __post_init__(self) -> None:
        """Validate row-local identity, digest, aggregate version and event time.

            Raises:
                InvariantViolation: Event or Run identity/digest is empty, aggregate version is below
                    one, or the event instant is non-positive.

            Returns:
                None when the event is internally well-formed; transaction ownership and atomicity are
                supplied by the command that appends it.

            Example:
                RUN_CREATED for ``run-novel7-ch12`` at aggregate version 1 and positive cycle time
                passes; a version 0 event is rejected before insertion.
        """
        if not self.event_id or not self.run_id:
            raise InvariantViolation("an event needs its identity and subject run")
        if not self.payload_digest:
            raise InvariantViolation("an event needs a payload digest")
        if self.aggregate_version <= 0:
            raise InvariantViolation("aggregate versions start at 1")
        if self.occurred_at_us <= 0:
            raise InvariantViolation("an event needs the instant it occurred")
