"""The Wait: one member condition of one Barrier round."""

from __future__ import annotations

from dataclasses import dataclass

from durable_control.errors import InvariantViolation
from durable_control.model.enums import (
    WaitCancelReason,
    WaitKind,
    WaitResolutionKind,
    WaitState,
    WaitSubmissionSource,
)

_SOURCE_FOR_KIND = {
    WaitKind.CHILD_RUN: WaitSubmissionSource.CHILD_TERMINAL,
    WaitKind.HUMAN: WaitSubmissionSource.HUMAN,
    WaitKind.TIMER: WaitSubmissionSource.TIMER,
    WaitKind.EXTERNAL: WaitSubmissionSource.EXTERNAL,
}

_RESOLUTIONS_FOR_KIND = {
    WaitKind.CHILD_RUN: frozenset(
        {
            WaitResolutionKind.CHILD_SUCCESS,
            WaitResolutionKind.CHILD_FAILURE,
            WaitResolutionKind.CHILD_CANCELLED,
        }
    ),
    WaitKind.HUMAN: frozenset(
        {
            WaitResolutionKind.HUMAN_APPROVED,
            WaitResolutionKind.HUMAN_REJECTED,
            WaitResolutionKind.DEADLINE_EXCEEDED,
        }
    ),
    WaitKind.TIMER: frozenset({WaitResolutionKind.TIMER_ELAPSED}),
    WaitKind.EXTERNAL: frozenset(
        {
            WaitResolutionKind.EXTERNAL_ACCEPTED,
            WaitResolutionKind.EXTERNAL_REJECTED,
            WaitResolutionKind.DEADLINE_EXCEEDED,
        }
    ),
}


def submission_source_for(kind: WaitKind) -> WaitSubmissionSource:
    """Return the only authenticated source allowed to resolve this Wait kind.

    Args:
        kind: Condition kind; ``CHILD_RUN`` identifies a Run-completion Wait.

    Returns:
        The single source the settle command accepts for that kind.

    Example:
        ``submission_source_for(WaitKind.CHILD_RUN)`` returns
        ``WaitSubmissionSource.CHILD_TERMINAL``; a caller cannot resolve that
        Wait through the HUMAN source.
    """
    return _SOURCE_FOR_KIND[kind]


def resolution_allowed_for(kind: WaitKind, resolution: WaitResolutionKind) -> bool:
    """Report whether a resolution is a legal answer for a Wait kind.

    Args:
        kind: Wait condition whose closed answer union is checked.
        resolution: Proposed answer from an authenticated submission.

    Returns:
        ``True`` when the answer belongs to that kind's closed union, so a
        successful HTTP post cannot be recorded as a human approval.

    Example:
        ``resolution_allowed_for(WaitKind.HUMAN,
        WaitResolutionKind.HUMAN_APPROVED)`` returns ``True``; proposing
        ``CHILD_SUCCESS`` for the same HUMAN Wait returns ``False``.
    """
    return resolution in _RESOLUTIONS_FOR_KIND[kind]


@dataclass(frozen=True, slots=True)
class WaitResolution:
    """A definite answer accepted for one Wait.

        ``RESOLVED`` means an answer arrived, not that it was favourable; the
        acceptance rule of the round decides whether it satisfies anything.

    Attributes:
        kind: Definite answer from this Wait kind's closed resolution union.
        resolution_json: Canonical answer details submitted by the authenticated
            source, for example ``'{"by": "alice"}'`` on a human approval.
        result_ref: Stable reference naming the immutable result body published by
            the accepted submission.
        submission_source: Authenticated route that supplied the answer; it must
            be the source associated with the Wait kind.
        accepted_submission_id: Idempotency identity of the accepted submission.
        resolved_at_us: Positive acceptance instant in Unix microseconds.

    Example:
        The contract-matrix HUMAN approval answer is represented by
        ``WaitResolution(kind=WaitResolutionKind.HUMAN_APPROVED,
        resolution_json='{"by": "alice"}', result_ref="decision",
        submission_source=WaitSubmissionSource.HUMAN,
        accepted_submission_id="sub-1", resolved_at_us=1)``. This value records
        the accepted body and source; it does not itself decide whether an ALL or
        ANY round is satisfied.
    """

    kind: WaitResolutionKind
    resolution_json: str
    result_ref: str
    submission_source: WaitSubmissionSource
    accepted_submission_id: str
    resolved_at_us: int

    def __post_init__(self) -> None:
        """Reject an answer without a result body or a submission identity.

        Raises:
            InvariantViolation: If the result reference or submission identity is
            empty, or the resolved instant is not positive.

        Returns:
            ``None`` after the result reference, accepted submission id and
            positive timestamp validate.

        Example:
            The ``sub-1`` HUMAN approval above is valid; an empty result
            reference or timestamp 0 raises ``InvariantViolation``.
        """
        if not self.result_ref:
            raise InvariantViolation("a resolved wait needs a result reference")
        if not self.accepted_submission_id:
            raise InvariantViolation("a resolved wait needs the accepted submission identity")
        if self.resolved_at_us <= 0:
            raise InvariantViolation("a resolved wait needs the instant it was accepted")


@dataclass(frozen=True, slots=True)
class WaitWithdrawal:
    """A recorded decision to stop waiting without receiving an answer.

        Withdrawing a Wait is not cancelling its target, and it carries no submission
        identity: nothing was submitted.

    Attributes:
        reason: Why the waiter stopped waiting without receiving an answer.
        resolved_at_us: Positive instant the withdrawal took effect.

    Example:
        A pending HUMAN approval withdrawn because its Run was cancelled carries
        ``WaitWithdrawal(reason=WaitCancelReason.PARENT_CANCELLED,
        resolved_at_us=1)``. No accepted
        submission id exists because no answer was received.
    """

    reason: WaitCancelReason
    resolved_at_us: int

    def __post_init__(self) -> None:
        """Reject a withdrawal without the instant it took effect.

        Raises:
            InvariantViolation: If the instant is not positive.

        Returns:
            ``None`` after validating the positive withdrawal instant.

        Example:
        ``WaitWithdrawal(WaitCancelReason.PARENT_CANCELLED, 1)`` is valid; a zero
        instant is rejected with ``InvariantViolation``.
        """
        if self.resolved_at_us <= 0:
            raise InvariantViolation("a withdrawn wait needs the instant it was closed")


@dataclass(frozen=True, slots=True)
class Wait:
    """One member of a Wait generation, owned by the waiter Run.

        Invariants enforced here are row-local only:
        * OPEN carries neither a resolution nor a withdrawal; the two terminal
        states carry exactly one of them.
        * ``CHILD_RUN`` names a target Run and no other kind does.
        * ``TIMER`` carries a deadline that is its condition; for other kinds a
        deadline means a timeout.
        * A resolution belongs to the closed answer union of the Wait's kind.

        The aggregation rule of the round lives on the waiter Run, never here: there
        is no per-member copy of ``join_mode`` and no authoritative pending count.

    Attributes:
        wait_id: Stable identity of this member within the Wait round.
        waiter_run_id: Run that owns and aggregates the round.
        generation: Positive sequence number of this round on the waiter Run.
        participant_key: Caller-stable name distinguishing this participant.
        kind: Condition type determining its target, deadline and legal source.
        condition_json: Canonical condition body whose digest is persisted beside it.
        condition_digest: Digest of the condition body, used to detect changed replay.
        target_run_id: Required only for ``CHILD_RUN``; child target being awaited.
        deadline_at_us: Timer condition instant or a timeout deadline for another kind.
        state: OPEN while awaiting; RESOLVED or CANCELLED after one immutable outcome.
        created_at_us: Persisted creation instant.
        resolution: Accepted answer present exactly when state is RESOLVED.
        withdrawal: Cancellation reason present exactly when state is CANCELLED.

    Example:
        A CHILD_RUN Wait created by the command helpers has
        ``wait_id="wait-1"``, ``waiter_run_id="parent"``, ``generation=1``,
        ``kind=WaitKind.CHILD_RUN`` and a different ``target_run_id``. It starts OPEN with
        neither resolution nor withdrawal; the round's ALL/ANY aggregation stays
        on the waiter Run.
    """

    wait_id: str
    waiter_run_id: str
    generation: int
    participant_key: str
    kind: WaitKind
    condition_json: str
    condition_digest: str
    target_run_id: str | None
    deadline_at_us: int | None
    state: WaitState
    created_at_us: int
    resolution: WaitResolution | None
    withdrawal: WaitWithdrawal | None

    def __post_init__(self) -> None:
        """Enforce every row-local Wait invariant.

        Raises:
            InvariantViolation: If identity, condition or lifecycle fields are
            inconsistent.

        Returns:
            ``None`` after all identity, condition and lifecycle invariants pass.

        Example:
            An OPEN ``WaitKind.CHILD_RUN`` Wait with a distinct target is valid; a CHILD_RUN
            without a target or an OPEN Wait carrying a resolution is rejected.
        """
        self._check_identity()
        self._check_condition()
        self._check_lifecycle()

    def _check_identity(self) -> None:
        """Reject empty identities and a non-positive generation.

        Raises:
            InvariantViolation: Wait, waiter or participant identity is empty, generation is non-positive, or the condition digest is empty.

        Returns:
            ``None`` when the wait, waiter and participant identities are present,
            the generation is positive, and the condition digest is nonempty.

        Example:
            The test Wait id ``"parent:CHILD_RUN:child"`` has a nonempty owner
            and participant and generation 1; generation 0 raises
            ``InvariantViolation``.
        """
        if not self.wait_id or not self.waiter_run_id or not self.participant_key:
            raise InvariantViolation("a wait needs wait, waiter and participant identities")
        if self.generation <= 0:
            raise InvariantViolation("wait generations start at 1")
        if not self.condition_digest:
            raise InvariantViolation("a wait needs a condition digest")

    def _check_condition(self) -> None:
        """Reject a target or deadline that does not match the Wait kind.

        Raises:
            InvariantViolation: CHILD_RUN target presence does not match the kind, the Wait targets its own waiter, or a TIMER has no deadline.

        Returns:
            ``None`` when target and deadline fields match the Wait kind.

        Example:
            A ``WaitKind.TIMER`` Wait with a deadline is valid; a CHILD_RUN Wait without a
            target or a Wait targeting its own waiter raises
            ``InvariantViolation``.
        """
        is_child = self.kind is WaitKind.CHILD_RUN
        if is_child != (self.target_run_id is not None):
            raise InvariantViolation("only CHILD_RUN waits name a target run")
        if self.target_run_id == self.waiter_run_id:
            raise InvariantViolation("a run cannot wait on itself")
        if self.kind is WaitKind.TIMER and self.deadline_at_us is None:
            raise InvariantViolation("a TIMER wait needs a deadline")

    def _check_lifecycle(self) -> None:
        """Reject a state that disagrees with the resolution and withdrawal fields.

        Raises:
            InvariantViolation: A Wait carries both outcomes, lacks the outcome required by its terminal state, resolves with an answer/source invalid for its kind, or is OPEN with an outcome.

        Returns:
            ``None`` when lifecycle fields contain exactly the outcome allowed
            by the state.

        Example:
            An OPEN Wait has neither outcome; a RESOLVED HUMAN Wait must carry a
            legal ``WaitSubmissionSource.HUMAN`` answer and cannot also carry a withdrawal.
        """
        if self.resolution is not None and self.withdrawal is not None:
            raise InvariantViolation("a wait is either answered or withdrawn, never both")
        if self.state is WaitState.OPEN:
            if self.resolution is not None or self.withdrawal is not None:
                raise InvariantViolation("an OPEN wait has no outcome")
            return
        if self.state is WaitState.RESOLVED:
            if self.resolution is None:
                raise InvariantViolation("a RESOLVED wait needs its answer")
            if not resolution_allowed_for(self.kind, self.resolution.kind):
                raise InvariantViolation(
                    f"{self.resolution.kind} is not a legal answer for a {self.kind} wait"
                )
            if self.resolution.submission_source is not submission_source_for(self.kind):
                raise InvariantViolation(
                    f"{self.resolution.submission_source} may not resolve a {self.kind} wait"
                )
            return
        if self.withdrawal is None:
            raise InvariantViolation("a CANCELLED wait needs its withdrawal reason")
