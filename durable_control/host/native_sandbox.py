"""Public, database-free containment port for the host's native sandbox probe."""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol
from uuid import uuid4

from durable_control.physical.linux_cgroup import LinuxCgroupPlatform
from durable_control.physical.platform import PlatformError
from durable_control.physical.selection import host_platform


class NativeSandboxUnavailable(RuntimeError):
    """The selected host platform cannot provide or reclaim a native probe tree."""


class ProbeContainment(Protocol):
    """Temporary delegation whose child must be assigned before receiving input."""

    @property
    def root(self) -> Path:
        """Containment parent available to the trusted probe launcher."""
        ...

    def assign(self, pid: int) -> None:
        """Move the waiting probe process to worker/ before it starts probing."""
        ...


@dataclass(frozen=True)
class _CgroupProbe:
    platform: LinuxCgroupPlatform
    identity: str

    @property
    def root(self) -> Path:
        return self.platform.delegated_root / self.identity

    def assign(self, pid: int) -> None:
        self.platform.assign(self.identity, pid)


@contextmanager
def native_probe_containment() -> Iterator[ProbeContainment]:
    """Lease a disposable worker leaf from the durable host's selected platform.

    No database or Run is created. The host remains outside the tree. The caller
    starts a trusted launcher waiting for stdin, assigns it, then sends input.
    On context exit the entire tree is killed, observed EMPTY and released.

    Raises:
        NativeSandboxUnavailable: The host is degraded, controllers are missing,
            assignment fails, or cleanup cannot establish EMPTY within 5 seconds.
    """
    platform = host_platform()
    if not isinstance(platform, LinuxCgroupPlatform):
        raise NativeSandboxUnavailable('durable_host_not_cgroup_v2')
    probe = _CgroupProbe(platform, 'contain-sandbox-probe-' + uuid4().hex)
    try:
        try:
            platform.create(probe.identity)
            yield probe
        finally:
            _reclaim(platform, probe.identity)
    except (OSError, PlatformError) as error:
        raise NativeSandboxUnavailable('host_cgroup_probe_failed:' + str(error)) from error


def _reclaim(platform: LinuxCgroupPlatform, identity: str) -> None:
    platform.terminate(identity)
    deadline = time.monotonic() + 5
    while platform.member_count(identity):
        if time.monotonic() >= deadline:
            raise PlatformError('probe containment remains populated')
        time.sleep(0.01)
    platform.release(identity)
