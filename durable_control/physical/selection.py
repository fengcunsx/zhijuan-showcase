"""Which containment platform a host uses, decided once.

A host uses the strongest technology it has: a Windows Job Object on Windows, a
delegated cgroup v2 subtree on Linux when one is configured, otherwise a POSIX
process group — which cannot prove EMPTY, so a host that ends up with it admits
no work (goal section 4.2). There is no switch to pretend otherwise.

The Worker process calls :func:`platform_for` with the backend kind its launch
spec names, so it checks its own membership with the same technology the
supervisor used to place it.
"""

from __future__ import annotations

import os
from pathlib import Path

from durable_control.model.enums import BackendKind
from durable_control.physical.platform import ContainmentPlatform, PlatformError
from durable_control.physical.resources import WorkerLimits

#: Environment variable naming the delegated cgroup v2 directory.
CGROUP_ROOT_VARIABLE = "DURABLE_CONTROL_CGROUP_ROOT"


def host_platform(*, limits: WorkerLimits = WorkerLimits()) -> ContainmentPlatform:
    """Return the strongest containment platform this host offers.

    Returns:
        A platform selected from this host's OS and configuration: Windows
        Job Object on Windows, Linux cgroup v2 when its delegated root is set,
        or the non-empty-proof POSIX process-group fallback.

    Example:
        With ``DURABLE_CONTROL_CGROUP_ROOT`` pointing at the delegated cgroup
        subtree on Linux, this returns ``LinuxCgroupPlatform``; without that
        configuration it returns a process-group platform whose capability
        prevents new admissions.
    """
    if os.name == "nt":
        return platform_for(BackendKind.JOB_OBJECT, limits=limits)
    try:
        return platform_for(BackendKind.CGROUP_V2, limits=limits)
    except PlatformError:
        return platform_for(BackendKind.PROCESS_GROUP_DEGRADED)


def platform_for(kind: BackendKind, *, limits: WorkerLimits = WorkerLimits()) -> ContainmentPlatform:
    """Return the platform implementing one backend kind.

    Args:
        kind: Requested process-containment technology, typically carried by
            the Worker launch spec.

    Returns:
        Matching platform implementation, configured for the current process.

    Raises:
        PlatformError: If this host cannot provide it.

    Example:
        ``platform_for(BackendKind.PROCESS_GROUP_DEGRADED)`` returns
        ``PosixProcessGroupPlatform``; requesting ``CGROUP_V2`` without the
        configured delegated-root variable raises ``PlatformError``.
    """
    if kind is BackendKind.JOB_OBJECT:
        from durable_control.physical.windows_job import WindowsJobPlatform

        return WindowsJobPlatform(limits=limits)
    if kind is BackendKind.CGROUP_V2:
        from durable_control.physical.linux_cgroup import LinuxCgroupPlatform

        configured = os.environ.get(CGROUP_ROOT_VARIABLE)
        if not configured:
            raise PlatformError(f"{CGROUP_ROOT_VARIABLE} does not name a delegated cgroup")
        return LinuxCgroupPlatform(Path(configured), limits=limits)
    if kind is BackendKind.PROCESS_GROUP_DEGRADED:
        from durable_control.physical.posix_group import PosixProcessGroupPlatform

        return PosixProcessGroupPlatform()
    raise PlatformError(f"{kind} is not a process containment")
