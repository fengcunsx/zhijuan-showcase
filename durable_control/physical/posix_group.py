"""POSIX process-group containment: explicitly unable to prove EMPTY.

A member can call ``setsid()`` and leave its process group, and nothing stops a
process from joining another group, so "no process answers for this group"
never excludes a survivor or a late join (precheck C.2). This platform therefore
declares ``proves_empty = False``; the backend never turns its answers into
``EMPTY``, and P5 on such a host claims nothing and reports
``CONTAINMENT_CANNOT_PROVE_EMPTY`` instead. There is no degraded mode.

It still exists so that Groups a host already holds can be *stopped* and
observed as ``LIVE`` or ``UNKNOWN``.
"""

from __future__ import annotations

import os
import signal
import threading
from collections.abc import Callable

from durable_control.engine.backends import BackendCapabilities
from durable_control.model.enums import BackendKind
from durable_control.physical.platform import ContainmentHold, PlatformError

GroupSignal = Callable[[int, int], None]


class _NoHold:
    """A process group needs no hold; it cannot be reached reliably anyway.

    Example:
        The POSIX implementation returns this token for ``contain-novel7-ch12``;
        closing it does not alter the process group or turn an unknown
        membership result into proof of emptiness.
    """

    def release(self) -> None:
        """Nothing to release.

        Returns:
            ``None``; this platform has no OS handle to release.

        Example:
            The backend may release a POSIX containment after an EMPTY result;
            this no-op object has no persistent kernel reference to drop.
        """


def _default_killpg(pgid: int, signum: int) -> None:
    """Signal a process group.

    Args:
        pgid: Process-group id, which is the Worker pid because it starts in a
            new session.
        signum: Signal number; ``0`` probes for group existence without sending
            a terminating signal, while SIGKILL requests termination.

    Returns:
        ``None`` after the OS handles the signal request.

    Example:
        The platform calls ``_default_killpg(4821, 0)`` to probe whether the
        chapter Worker process group still answers; it uses SIGKILL for FORCE.
    """
    killpg = getattr(os, "killpg")
    killpg(pgid, signum)


class PosixProcessGroupPlatform:
    """:class:`~durable_control.physical.platform.ContainmentPlatform` that cannot prove EMPTY.

        The group id of a containment is its Worker's pid (the Worker is started in
        a new session). The mapping lives only in memory: after a restart the group
        is unknown, which is honest, because it was never provable.

    Attributes:
        capabilities: ``proves_empty`` is ``False``.
        absent_means_empty: ``False``.

    Args:
        killpg: Injectable process-group signaling function; tests supply a
            callback that records ``(pgid, signum)`` without signaling the host.

    Example:
        Production uses ``os.killpg``. The acceptance test injects a recorder,
        assigns the chapter Worker's pid to ``contain-novel7-ch12``, and proves
        that a successful probe still cannot authorize EMPTY.
    """

    absent_means_empty = False

    def __init__(self, *, killpg: GroupSignal = _default_killpg) -> None:
        """Prepare the in-memory group map.

        Args:
            killpg: Function receiving process-group id and signal number. It is
                injected so signaling behavior can be tested on non-POSIX hosts.

        Returns:
            ``None`` after initializing the in-memory reference map and lock.

        Example:
            The platform advertises ``PROCESS_GROUP_DEGRADED`` with
            ``proves_empty=False`` regardless of which signal callback is
            injected.
        """
        self.capabilities = BackendCapabilities(
            backend_kind=BackendKind.PROCESS_GROUP_DEGRADED,
            proves_empty=False,
            platform_verified=False,
        )
        self._killpg = killpg
        self._groups: dict[str, int] = {}
        self._lock = threading.Lock()

    def create(self, containment_ref: str) -> None:
        """Nothing to create; a group exists once its leader starts.

        Args:
            containment_ref: T1-persisted label; a POSIX process group needs no
                resource before its Worker process starts.

        Returns:
            ``None``; creation is intentionally a no-op.

        Example:
            Calling create for ``contain-novel7-ch12`` leaves the in-memory
            group map untouched until the spawner assigns the Worker pid.
        """
        del containment_ref

    def assign(self, containment_ref: str, pid: int) -> None:
        """Remember the group a Worker leads.

        Args:
            containment_ref: Persisted reference that later lookups use.
            pid: New Worker pid; the process is started in a fresh session and
                serves as the process-group id.

        Returns:
            ``None`` after mapping the containment reference to the Worker pid.

        Example:
            Assigning pid 4821 stores ``_groups["contain-novel7-ch12"] = 4821``
            so later stop and observe calls use the same group id.
        """
        with self._lock:
            self._groups[containment_ref] = pid

    def member_count(self, containment_ref: str) -> int | None:
        """Probe whether anything still answers for the group.

        Args:
            containment_ref: Persisted reference mapped to the process-group id.

        Returns:
            ``1`` if ``killpg(pgid, 0)`` succeeds, ``0`` for
            ``ProcessLookupError``, or ``None`` when this host has no mapping.
            None of these values proves descendant emptiness because a member
            may leave the group or a process may join late.

        Raises:
            PlatformError: If the probe failed for another reason.

        Example:
            After assigning pid 4821, a successful probe returns 1; if the group
            has disappeared it returns 0, which the backend classifies UNKNOWN
            because ``proves_empty`` is false.
        """
        with self._lock:
            pgid = self._groups.get(containment_ref)
        if pgid is None:
            return None
        try:
            self._killpg(pgid, 0)
        except ProcessLookupError:
            return 0
        except OSError as error:
            raise PlatformError(f"cannot probe group {pgid}: {error}") from error
        return 1

    def terminate(self, containment_ref: str) -> None:
        """Send SIGKILL to the group.

        Args:
            containment_ref: Reference whose stored group receives SIGKILL.

        Raises:
            PlatformError: If the signal could not be sent.

        Returns:
            ``None`` if no group was assigned or the group already exited;
            otherwise after SIGKILL is requested. It does not prove exit.

        Example:
            A FORCE stop for ``contain-novel7-ch12`` sends SIGKILL to its pid as
            the group id; a later observation still reports UNKNOWN if the
            platform cannot prove emptiness.
        """
        with self._lock:
            pgid = self._groups.get(containment_ref)
        if pgid is None:
            return
        try:
            self._killpg(pgid, getattr(signal, "SIGKILL", 9))
        except ProcessLookupError:
            return
        except OSError as error:
            raise PlatformError(f"cannot kill group {pgid}: {error}") from error

    def release(self, containment_ref: str) -> None:
        """Forget the group.

        Args:
            containment_ref: Key to remove from this host's process-group map.

        Returns:
            ``None`` after forgetting the mapping; this host can no longer probe
            or signal the group through this instance.

        Example:
            After a terminal cleanup releases ``contain-novel7-ch12``, the
            reference no longer resolves to pid 4821 in this process.
        """
        with self._lock:
            self._groups.pop(containment_ref, None)

    def contains_current_process(self, containment_ref: str) -> bool:
        """Report whether the caller leads its own process group.

        Args:
            containment_ref: Launch reference, unused because a process-group
                leader can only inspect its own group, not look up a label.

        Returns:
            ``True`` only when ``os.getpgrp()`` equals the caller's pid; this
            confirms it leads a group but does not associate it with the supplied
            reference.

        Example:
            A Worker started as a new session leader returns true; a launcher
            outside that group returns false and must not proceed as a contained
            Worker.
        """
        del containment_ref
        getpgrp = getattr(os, "getpgrp", None)
        return getpgrp is not None and getpgrp() == os.getpid()

    def hold(self, containment_ref: str) -> ContainmentHold:
        """Return a no-op hold.

        Args:
            containment_ref: Reference ignored by the process-group backend;
                there is no named kernel handle to retain.

        Returns:
            No-op ``_NoHold`` whose ``release`` method also does nothing.

        Example:
            The Worker runtime can hold ``contain-novel7-ch12`` for its lifetime
            uniformly with other platforms, although the returned POSIX hold
            retains no kernel object.
        """
        del containment_ref
        return _NoHold()
