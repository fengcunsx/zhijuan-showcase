"""Optional host-owned correction budget, independent of ordinary work rounds."""
from typing import Any, Mapping, Protocol


class IterationExtension(Protocol):
    """Authorize bounded extra model rounds from checkpointed domain state.

    Implementations must enforce the restricted purpose of these rounds at their
    tool boundary. The runner owns iteration counting; this port cannot reset it
    or alter durable Run lifecycle, deadlines, or checkpoint ownership.
    """

    max_extra_iterations: int

    def permits(self, state: Mapping[str, Any]) -> bool:
        """Check whether another correction round is authorized.

        Args:
            state: Host-owned domain state restored from the current checkpoint.

        Returns:
            Whether the runner may enter this round beyond its ordinary budget.
            The absolute extra-round ceiling still applies independently.
        """
        ...
