"""The Barrier: a pure evaluator over one Wait generation.

There is no Barrier table and no Barrier repository. A round is
``(waiter_run_id, generation)``; its rule lives on the Run and its members live
in ``durable_waits``. This module turns those member facts into the round's
conclusion, and does nothing else: no SQL, no clock, no mutation.
"""

from __future__ import annotations

from dataclasses import dataclass

from durable_control.errors import InvariantViolation
from durable_control.model.enums import (
    Acceptance,
    JoinMode,
    WaitConclusion,
    WaitResolutionKind,
    WaitState,
    resolution_counts_as_success,
)


@dataclass(frozen=True, slots=True)
class BarrierMember:
    """One Wait member fact projected from a durable_waits row.

        Attributes:
            wait_id: Stable identity of the member in its round.
            state: Current member state.
            resolution: Typed answer when resolved, otherwise None.
            result_ref: Immutable result body reference when supplied.
            resolved_at_us: Acceptance instant for stable winner ordering, otherwise None.

        Example:
            A completed chapter-extraction child contributes a RESOLVED member with its result reference; an OPEN child has no resolution or result.
    """

    wait_id: str
    state: WaitState
    resolution: WaitResolutionKind | None
    result_ref: str | None
    resolved_at_us: int | None

    def __post_init__(self) -> None:
        """Require a typed answer exactly when the member state is RESOLVED.

            Raises:
                InvariantViolation: If a resolved member has no resolution or a non-resolved member carries one.

            Returns:
                ``None``.
            Example:
                An OPEN chapter child with no answer passes; an OPEN child carrying SUCCESS is rejected.
        """
        if (self.state is WaitState.RESOLVED) != (self.resolution is not None):
            raise InvariantViolation("a member answer exists exactly in RESOLVED")

    @property
    def is_success(self) -> bool:
        """Report whether this resolved answer satisfies the SUCCESS acceptance rule.

            Returns:
                True when the resolution counts as successful; False for missing or non-success resolutions.

            Example:
                A chapter child resolved with SUCCESS returns True; a returned FAILURE returns False.
        """
        return self.resolution is not None and resolution_counts_as_success(self.resolution)


@dataclass(frozen=True, slots=True)
class BarrierConclusion:
    """Evaluated outcome of one Wait round.

        An UNSATISFIED round is returned to the waiter for continuation; it does not fail the waiter by itself.

        Attributes:
            conclusion: PENDING, SATISFIED, UNSATISFIED or CANCELLED aggregate state.
            winner_wait_id: Winning member for a satisfied ANY round, otherwise None.
            selected_result_refs: Ordered result references selected by the round.

        Example:
            An ANY/ANY_RESULT round that selects the first successful chapter child records that Wait id and its result reference.
    """

    conclusion: WaitConclusion
    winner_wait_id: str | None
    selected_result_refs: tuple[str, ...]

    @property
    def is_settled(self) -> bool:
        """Report whether this round has a terminal aggregate conclusion.

            Returns:
                False only for PENDING; True for SATISFIED, UNSATISFIED or CANCELLED.

            Example:
                A Wait round with an unanswered chapter child is not settled; one whose accepted condition is decided is settled.
        """
        return self.conclusion is not WaitConclusion.PENDING


def _ordered_answers(members: tuple[BarrierMember, ...]) -> tuple[BarrierMember, ...]:
    """Sort resolved members by acceptance time and then Wait id.

        Args:
            members: All members of one Wait generation, in any input order.

        Returns:
            Tuple of RESOLVED members in deterministic selection order.

        Example:
            When two chapter children resolve in one transaction at the same timestamp, Wait id breaks the tie consistently.
    """
    answered = [member for member in members if member.state is WaitState.RESOLVED]
    return tuple(sorted(answered, key=lambda member: (member.resolved_at_us or 0, member.wait_id)))


def evaluate_barrier(
    join_mode: JoinMode,
    acceptance: Acceptance,
    members: tuple[BarrierMember, ...],
) -> BarrierConclusion:
    """Evaluate one Wait generation from its persisted member facts.

        No database, clock or mutation is used; the aggregate is reconstructed from the members each time.

        Args:
            join_mode: ALL or ANY child aggregation rule.
            acceptance: ANY_RESULT or SUCCESS result requirement.
            members: Every member of this generation.

        Returns:
            BarrierConclusion with conclusion, optional ANY winner and selected result references.

        Raises:
            InvariantViolation: If the round has no members.

        Example:
            In an ANY/SUCCESS round, the first successful chapter child satisfies the round and its Wait id becomes the winner even if another child remains open.
    """
    if not members:
        raise InvariantViolation("a wait round must have at least one member")
    if any(member.state is WaitState.CANCELLED for member in members):
        return BarrierConclusion(WaitConclusion.CANCELLED, None, ())
    answered = _ordered_answers(members)
    all_answered = len(answered) == len(members)
    if join_mode is JoinMode.ANY:
        return _evaluate_any(acceptance, answered, all_answered)
    return _evaluate_all(acceptance, answered, all_answered)


def _evaluate_any(
    acceptance: Acceptance,
    answered: tuple[BarrierMember, ...],
    all_answered: bool,
) -> BarrierConclusion:
    """Evaluate an ANY round using members in their stable resolution order.

        Args:
            acceptance: Whether any result or only a successful result qualifies.
            answered: Resolved members ordered by resolution instant and Wait id.
            all_answered: Whether every member has a resolution.

        Returns:
            SATISFIED with first qualifying winner, UNSATISFIED when all answered without a qualifier, otherwise PENDING.

        Example:
            ANY/SUCCESS remains PENDING after one failed chapter child while another is open; a later successful child satisfies it.
    """
    qualifying = [
        member
        for member in answered
        if acceptance is Acceptance.ANY_RESULT or member.is_success
    ]
    if qualifying:
        winner = qualifying[0]
        refs = (winner.result_ref,) if winner.result_ref else ()
        return BarrierConclusion(WaitConclusion.SATISFIED, winner.wait_id, refs)
    if all_answered:
        return BarrierConclusion(WaitConclusion.UNSATISFIED, None, ())
    return BarrierConclusion(WaitConclusion.PENDING, None, ())


def _evaluate_all(
    acceptance: Acceptance,
    answered: tuple[BarrierMember, ...],
    all_answered: bool,
) -> BarrierConclusion:
    """Evaluate an ALL round; ALL never records a single winner.

        Args:
            acceptance: Whether any result is enough or every result must succeed.
            answered: Resolved members in deterministic order.
            all_answered: Whether every member has a resolution.

        Returns:
            SATISFIED with all selected result references, UNSATISFIED after a disqualifying result, or PENDING.

        Example:
            ALL/SUCCESS becomes UNSATISFIED as soon as a chapter child fails, while ALL/ANY_RESULT waits until every child returns.
    """
    if acceptance is Acceptance.SUCCESS:
        if any(not member.is_success for member in answered):
            return BarrierConclusion(WaitConclusion.UNSATISFIED, None, ())
    if not all_answered:
        return BarrierConclusion(WaitConclusion.PENDING, None, ())
    refs = tuple(member.result_ref for member in answered if member.result_ref)
    return BarrierConclusion(WaitConclusion.SATISFIED, None, refs)
