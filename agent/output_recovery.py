"""Optional host policy for empty model output; no implicit recovery budget."""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class EmptyOutputRecovery(Protocol):
    """Expose a host-owned correction policy without owning storage.

    Args:
        None. Implementations bind an immutable policy at construction.

    Returns:
        A correction port consumed by the runner only for empty output.

    Raises:
        None at protocol construction.

    Transactions:
        The runner owns journal publication, including the mutated small state.
    """

    def recover(self, state: dict[str, Any]) -> str | None:
        """Spend a declared empty-output correction in caller-owned state.

        Args:
            state: Current/restored mutable Agent domain state.

        Returns:
            Trusted correction text, or None when no budget remains.

        Raises:
            ValueError: A persisted counter cannot be interpreted by the policy.

        Transactions:
            No I/O. Runner commits the transition before another model call;
            uncommitted transitions are reconstructed from the previous batch.
        """
        ...
