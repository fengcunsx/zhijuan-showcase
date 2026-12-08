"""The three cancellation records: request receipt, operation, and per-Run member."""

from __future__ import annotations

from dataclasses import dataclass

from durable_control.errors import InvariantViolation
from durable_control.model.enums import (
    CancellationMode,
    CancellationState,
    RequestDisposition,
)
from durable_control.model.evidence import CompletionEvidence

_MODE_STRENGTH = {CancellationMode.GRACEFUL: 0, CancellationMode.FORCE: 1}


def mode_strengthens(current: CancellationMode, proposed: CancellationMode) -> bool:
    """Report whether a cancellation request preserves or strengthens the persisted mode.

        Args:
            current: Existing operation mode.
            proposed: Mode requested by the new submission.

        Returns:
            True if the proposal is at least as strong; False if it weakens the operation.

        Example:
            FORCE strengthens GRACEFUL; a later GRACEFUL request cannot weaken an active FORCE cancellation.
    """
    return _MODE_STRENGTH[proposed] >= _MODE_STRENGTH[current]


def tightened_deadline(current: int | None, proposed: int | None) -> int | None:
    """Return the earlier grace deadline, treating None as unbounded.

        Args:
            current: Persisted deadline in Unix microseconds, or None.
            proposed: New requested deadline, or None.

        Returns:
            Earlier concrete deadline, or None when neither request bounds grace.

        Example:
            Combining a 12-second existing deadline and a 5-second request keeps the 5-second deadline.
    """
    if current is None:
        return proposed
    if proposed is None:
        return current
    return min(current, proposed)


@dataclass(frozen=True, slots=True)
class CancellationRequest:
    """Immutable caller cancellation request and idempotency receipt.

        Replaying request_id with the same digest returns this receipt; different content conflicts.

        Attributes:
            request_id: Stable identity of the caller submission.
            request_digest: Digest of the immutable request content.
            requested_by: Principal that requested cancellation.
            target_run_id: Run the request targets.
            requested_mode: GRACEFUL or FORCE.
            requested_deadline_at_us: Optional grace deadline.
            cause_json: Canonical explanation of the request.
            cause_digest: Digest of the canonical cause.
            disposition: Accepted, joined, or already terminal outcome.
            cancellation_id: Operation id when the request joined/created one; None if already terminal.
            created_at_us: Request instant.

        Example:
            The user's cancellation of run-chapter-12 is identified by one request id and replays to the same receipt.
    """

    request_id: str
    request_digest: str
    requested_by: str
    target_run_id: str
    requested_mode: CancellationMode
    requested_deadline_at_us: int | None
    cause_json: str
    cause_digest: str
    disposition: RequestDisposition
    cancellation_id: str | None
    created_at_us: int

    def __post_init__(self) -> None:
        """Enforce request identity and disposition/reference consistency.

            Raises:
                InvariantViolation: If identity fields are empty or the disposition disagrees with cancellation_id presence.

            Returns:
                ``None``.
            Example:
                An ALREADY_TERMINAL request has no cancellation id; an accepted request must name its operation.
        """
        if not self.request_id or not self.request_digest:
            raise InvariantViolation("a request needs its identity and digest")
        if not self.requested_by or not self.target_run_id:
            raise InvariantViolation("a request needs a requester and a target")
        wants_operation = self.disposition is not RequestDisposition.ALREADY_TERMINAL
        if wants_operation != (self.cancellation_id is not None):
            raise InvariantViolation("only an accepted or joined request names a cancellation")


@dataclass(frozen=True, slots=True)
class Cancellation:
    """One merged cancellation operation over a Run ownership scope.

        ACTIVE has no completion instant; COMPLETED has one. Commands only strengthen root mode and tighten grace deadlines; a partial unique index limits each target to one active operation.

        Attributes:
            cancellation_id: Operation identity.
            target_run_id: Root Run whose ownership scope is cancelled.
            state: ACTIVE or COMPLETED.
            root_mode: Strongest requested mode for the scope.
            root_grace_deadline_at_us: Tightened grace deadline, when bounded.
            primary_request_id: First accepted request.
            cause_json: Canonical cause body.
            cause_digest: Cause digest.
            accepted_at_us: Creation instant.
            updated_at_us: Last operation update instant.
            completed_at_us: Completion instant only after COMPLETED.
            version: Positive optimistic concurrency version.

        Example:
            A FORCE request for run-chapter-12 can strengthen an existing GRACEFUL scope; completion records a timestamp.
    """

    cancellation_id: str
    target_run_id: str
    state: CancellationState
    root_mode: CancellationMode
    root_grace_deadline_at_us: int | None
    primary_request_id: str
    cause_json: str
    cause_digest: str
    accepted_at_us: int
    updated_at_us: int
    completed_at_us: int | None
    version: int

    def __post_init__(self) -> None:
        """Enforce cancellation identity, positive version and state/completion consistency.

            Raises:
                InvariantViolation: If ids are empty, version is non-positive, or completed_at_us disagrees with state.

            Returns:
                ``None``.
            Example:
                ACTIVE has no completion timestamp; COMPLETED must carry one.
        """
        if not self.cancellation_id or not self.target_run_id:
            raise InvariantViolation("a cancellation needs its identity and target")
        if self.version <= 0:
            raise InvariantViolation("a cancellation version starts at 1")
        is_completed = self.state is CancellationState.COMPLETED
        if is_completed != (self.completed_at_us is not None):
            raise InvariantViolation("completed_at_us exists exactly in COMPLETED")


@dataclass(frozen=True, slots=True)
class CancellationMember:
    """One Run's obligation inside a cancellation scope.

        ACTIVE has no completion evidence; COMPLETED has both timestamp and typed evidence. A delegated member points to a different cancellation operation.

        Attributes:
            cancellation_id: Operation owning this member.
            run_id: Run being stopped.
            depth: Distance from cancellation target in ownership tree.
            cutoff_attempt_id: Attempt whose execution must stop, if one was active.
            cutoff_execution_group_id: Physical Group captured for stop/reap.
            delegated_cancellation_id: Separate operation handling this member, if any.
            effective_mode: Strongest mode applied to this Run.
            effective_grace_deadline_at_us: Tightened effective grace deadline.
            state: ACTIVE or COMPLETED.
            completed_at_us: Completion instant iff completed.
            completion_evidence: Verified no-further-work proof iff completed.
            last_error_json: Latest progress error.
            last_evidence_json: Latest physical-stop evidence.
            retry_at_us: Backoff instant for next progress attempt.
            intervention_required: Whether host/user action is required.

        Example:
            Cancelling run-chapter-12 captures its active Attempt and Group; the member completes only after the Group is reaped and outgoing ownership is settled.
    """

    cancellation_id: str
    run_id: str
    depth: int
    cutoff_attempt_id: str | None
    cutoff_execution_group_id: str | None
    delegated_cancellation_id: str | None
    effective_mode: CancellationMode
    effective_grace_deadline_at_us: int | None
    state: CancellationState
    completed_at_us: int | None
    completion_evidence: CompletionEvidence | None
    last_error_json: str
    last_evidence_json: str
    retry_at_us: int | None
    intervention_required: bool

    def __post_init__(self) -> None:
        """Enforce member identity, depth, delegation and completion-field invariants.

            Raises:
                InvariantViolation: If ids are empty, depth is negative, delegation points to itself, or completion fields disagree with state.

            Returns:
                ``None``.
            Example:
                A completed chapter member must carry both completion timestamp and verified CompletionEvidence; an active member carries neither.
        """
        if not self.cancellation_id or not self.run_id:
            raise InvariantViolation("a member needs its cancellation and run identities")
        if self.depth < 0:
            raise InvariantViolation("scope depth must not be negative")
        if self.delegated_cancellation_id == self.cancellation_id:
            raise InvariantViolation("a member cannot delegate to its own cancellation")
        is_completed = self.state is CancellationState.COMPLETED
        if is_completed != (self.completed_at_us is not None):
            raise InvariantViolation("completed_at_us exists exactly in COMPLETED")
        if is_completed != (self.completion_evidence is not None):
            raise InvariantViolation("completion evidence exists exactly in COMPLETED")
