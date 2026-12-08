"""One host per control database per process, shared by reference count (ruling Q19).

An Engine claims every READY Run in its database, whichever session it belongs
to, so a process needs one host per database, not one per session runtime.
Several runtimes of one process that open the same database therefore share a
host; the last one to release it drains and closes it.

This is in-memory deduplication only. It is not a lock, it is not persisted, and
it says nothing about other processes: those run hosts of their own, which the
claim compare-and-swap and the Reaper fence already make safe.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

from durable_control.host.host import DurableHost, DurableHostConfig


class HostConfigConflict(ValueError):
    """A process already hosts this database using different Worker reconstruction settings.

The pool permits sharing only when the registry entry and canonical application context
match; the conflict occurs before the second runtime acquires a lease.

Example:
    A runtime requests the same database path with a different ``module:factory`` entry;
    ``acquire_host`` raises HostConfigConflict instead of silently sharing the first host.
    """


@dataclass
class _Entry:
    """Mutable pool record for one shared host and its outstanding runtime leases.

Args:
    host: DurableHost created for the resolved database path.
    references: Number of HostLease objects that have not been released.

Example:
    The first ``acquire_host`` call inserts an entry with ``references=1``; a second
    compatible runtime increments that same entry to 2.
    """
    host: DurableHost
    references: int


_LOCK = threading.Lock()
_HOSTS: dict[Path, _Entry] = {}


class HostLease:
    """Reference held by one runtime to the process-local shared host.

Args:
    key: Resolved database path used as the pool identity.
    host: Shared DurableHost that the lease exposes to the runtime.

Example:
    Two runtimes for ``workspace/control.sqlite`` share the same host; releasing the
    first lease leaves it serving, while releasing the second closes and removes it.
    """

    def __init__(self, key: Path, host: DurableHost) -> None:
        """Bind this lease to its pool key and shared host.

Args:
    key: Resolved database path whose reference count this lease decrements once.
    host: Shared host returned to the owning runtime.

Returns:
    None. The lease begins unreleased; ``release`` is idempotent for this instance.

Example:
    ``acquire_host`` constructs the lease after incrementing or creating the database's
    pool entry; repeated release calls do not decrement its reference twice.
        """
        self._key = key
        self.host = host
        self._released = False

    def release(self, *, timeout_s: float = 30.0) -> bool:
        """Release this runtime's host reference; the final lease drains and closes the host.

Args:
    timeout_s: Bound supplied to host close if this is the last reference.

Returns:
    True when another lease still shares the host or final close proves it CLOSED; False
    when the last release leaves the host DRAINING without durable quiescence proof.
    A repeated release on the same lease returns True without changing the count.

Example:
    With two runtimes sharing one database, the first ``lease.release()`` returns True
    and keeps the host; the last release asks the host to drain its current chapter Runs.
        """
        with _LOCK:
            if self._released:
                return True
            self._released = True
            entry = _HOSTS[self._key]
            entry.references -= 1
            if entry.references > 0:
                return True
            del _HOSTS[self._key]
        return entry.host.close(timeout_s=timeout_s)


def acquire_host(config: DurableHostConfig) -> HostLease:
    """Acquire this process's host for the resolved control database, sharing compatible requests.

Args:
    config: Full host configuration; only ``registry_entry`` and application context must
        match an existing host because its Workers are rebuilt from those values.

Returns:
    HostLease referencing the new or shared started host.

Raises:
    HostConfigConflict: An existing host for the resolved path uses a different registry
        entry or application context.

Example:
    The first novel runtime for ``workspace/control.sqlite`` starts the host; a second
    runtime with the same settings receives a lease to that same host, while a different
    worker registry is refused.
    """
    key = Path(config.database_path).resolve()
    with _LOCK:
        entry = _HOSTS.get(key)
        if entry is not None:
            running = entry.host.config
            if (
                running.registry_entry != config.registry_entry
                or running.application_context_json != config.application_context_json
            ):
                raise HostConfigConflict(
                    f"a host for {key} already runs with a different registry entry or "
                    "application context"
                )
            entry.references += 1
            return HostLease(key, entry.host)
        host = DurableHost(config)
        host.start()
        _HOSTS[key] = _Entry(host, 1)
        return HostLease(key, host)


__all__ = ["HostConfigConflict", "HostLease", "acquire_host"]
