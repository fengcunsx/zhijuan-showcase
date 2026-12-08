"""The Ownership edge: one parent's lifecycle responsibility for one child."""

from __future__ import annotations

from dataclasses import dataclass

from durable_control.errors import InvariantViolation
from durable_control.model.enums import OwnershipState
from durable_control.model.evidence import ReleaseEvidence


@dataclass(frozen=True, slots=True)
class Ownership:
    """One child-to-owner edge governing a Run's lifetime and cancellation scope.

        Attributes:
            owned_run_id: Child Run identity.
            owner_run_id: Parent Run identity that owns and may cancel the child.
            root_run_id: Root Run inherited by the child.
            state: LIVE until the child's own terminal transaction releases the edge.
            created_at_us: Edge creation instant.
            released_at_us: Release instant, or None while LIVE.
            release_evidence: Typed terminal proof, present exactly after release.

        Example:
            A chapter extraction child has a LIVE edge to its planner Run until its terminal result commits.
    """

    owned_run_id: str
    owner_run_id: str
    state: OwnershipState
    created_at_us: int
    released_at_us: int | None
    release_evidence: ReleaseEvidence | None

    def __post_init__(self) -> None:
        """Enforce valid identities and the paired release state/evidence fields.

            Raises:
                InvariantViolation: If owner and child are the same, identity fields are empty, or RELEASED state disagrees with release timestamp/evidence.

            Returns:
                ``None``.
            Example:
                The chapter-12 child edge remains LIVE without evidence; changing it to RELEASED requires terminal release evidence and a timestamp.
        """
        if not self.owned_run_id or not self.owner_run_id:
            raise InvariantViolation("an ownership edge needs both endpoints")
        if self.owned_run_id == self.owner_run_id:
            raise InvariantViolation("a run cannot own itself")
        if self.state is OwnershipState.LIVE:
            if self.released_at_us is not None or self.release_evidence is not None:
                raise InvariantViolation("a LIVE ownership edge has not been released")
            return
        if self.released_at_us is None or self.release_evidence is None:
            raise InvariantViolation("a RELEASED edge needs its release instant and evidence")
