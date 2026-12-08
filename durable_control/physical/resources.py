"""Host-owned Worker budgets and kernel accounting, independent of Run lifecycle."""
from dataclasses import dataclass


@dataclass(frozen=True)
class WorkerLimits:
    """One host-wide budget, configured through DurableHostConfig.

    Memory rounds four times the cross-platform K3 maximum up to 64 MiB.
    processes limits Windows Job active processes, defaulting to 32.
    linux_tasks limits Linux pids.max, which includes threads; its default 512
    is a fork-bomb guardrail with room for production thread pools, not a
    four-times multiplier of the scripted Worker sample. None explicitly
    disables the corresponding limit for profiling only.
    Invalid nonpositive or noninteger limits raise ValueError at construction.
    """
    memory_bytes: int | None = 2752 * 1024**2
    processes: int | None = 32
    linux_tasks: int | None = 512

    def __post_init__(self) -> None:
        for value in (self.memory_bytes, self.processes, self.linux_tasks):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError('Worker limits must be positive integers or None')


@dataclass(frozen=True)
class ResourceUsage:
    """Memory peak in bytes, current process count, and kernel pids peak if present."""
    memory_peak: int
    active_processes: int
    pids_peak: int | None = None
