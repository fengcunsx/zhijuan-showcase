"""Host-owned sandbox contracts, independent of application and OS adapters."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Protocol


class ResultStatus(str, Enum):
    COMPLETED = "completed"
    TIMED_OUT = "timed_out"
    OOM_KILLED = "oom_killed"
    PIDS_EXHAUSTED = "pids_exhausted"
    SANDBOX_ERROR = "sandbox_error"


@dataclass(frozen=True)
class SandboxProfile:
    """Trusted host limits; requests may shorten the deadline, never raise it."""
    name: str
    default_timeout_ms: int
    max_timeout_ms: int
    output_bytes: int
    memory_bytes: int
    pids: int
    cpu_quota: int = 100_000
    cpu_period: int = 100_000

    def __post_init__(self) -> None:
        if self.name not in {"python", "shell"}:
            raise ValueError("unknown sandbox profile")
        if min(self.default_timeout_ms, self.max_timeout_ms, self.output_bytes,
               self.memory_bytes, self.pids, self.cpu_quota, self.cpu_period) <= 0:
            raise ValueError("sandbox limits must be positive")
        if self.default_timeout_ms > self.max_timeout_ms:
            raise ValueError("default timeout exceeds host ceiling")


PYTHON_PROFILE = SandboxProfile("python", 5_000, 10_000, 100_000, 512 * 1024**2, 32)
SHELL_PROFILE = SandboxProfile("shell", 30_000, 60_000, 200_000, 1024**3, 128)


@dataclass(frozen=True)
class SandboxRequest:
    """One authorized invocation; writable_subdir is supplied by trusted approval code.

    Paths in cwd/writable_subdir are workspace-relative. Only the shell profile
    permits a writable subdirectory. Approval itself belongs to the caller;
    this kernel validates and enforces the supplied scope on every invocation.
    """
    execution_id: str
    argv: tuple[str, ...]
    workspace: str
    profile: SandboxProfile = PYTHON_PROFILE
    cwd: str = "."
    timeout_ms: int | None = None
    writable_subdir: str | None = None
    env: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class SandboxResult:
    """Final bounded output; sandbox_error never implies the command ran safely."""
    status: ResultStatus
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    truncated: bool = False
    reason: str = ""
    removed_entries: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        value = asdict(self)
        value['removed_entries'] = list(self.removed_entries)
        return value


@dataclass(frozen=True)
class SandboxStatus:
    """Capability snapshot; an unavailable backend never executes user argv."""
    backend: str
    available: bool
    reason: str = ""
    checks: tuple[str, ...] = ()


class SandboxHandle(Protocol):
    """Volatile launcher handle. Recovery must use tombstones, never PID adoption."""
    @property
    def pid(self) -> int: ...
    def poll(self) -> SandboxResult | None: ...
    def wait(self, timeout_s: float | None = None) -> SandboxResult | None: ...
    def stop(self) -> SandboxResult: ...


class SandboxExecutor(Protocol):
    """Execution port; no concrete OS or application dependency crosses this seam."""
    def status(self) -> SandboxStatus: ...
    def run(self, request: SandboxRequest) -> SandboxResult: ...
    def start(self, request: SandboxRequest) -> SandboxHandle: ...


class CgroupControl(Protocol):
    """Budget owner port shared by native delegation and root WSL supervision."""
    def kill(self) -> None: ...
    def events(self, name: str) -> dict[str, int]: ...


@dataclass(frozen=True)
class LaunchPlan:
    """Validated Linux paths and immutable request consumed by the launcher."""
    request: SandboxRequest
    workspace: str
    cwd: str
    writable: str | None
    masks: tuple[tuple[str, bool], ...] = field(default_factory=tuple)
