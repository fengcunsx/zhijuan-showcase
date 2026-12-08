"""Finite, resource-capped waits for optional Adapter observations."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")
MAX_INFLIGHT_CALLS = 8
_CALL_SLOTS = threading.BoundedSemaphore(MAX_INFLIGHT_CALLS)


def timed_adapter_call(
    function: Callable[[str], T], argument: str, *, timeout_s: float,
) -> T | None:
    """Return the Adapter observation within the bound, or ``None`` when it is unavailable.

A timeout does not stop a misbehaving Adapter call; it may finish later in a
daemon thread. The process-wide semaphore caps outstanding calls, and the caller
must treat ``None`` as no evidence, never as proof of remote stop. An Adapter
that itself returns ``None`` is indistinguishable from a timeout or failure.

Args:
    function: Adapter query for the exact persisted target, such as
        ``adapter.query_remote_stop``.
    argument: Canonical identity of that target, taken from the durable
        obligation rather than caller-supplied prose.
    timeout_s: Positive maximum wait in seconds. Cancellation polling uses no
        more than the remaining grace and caps each query at one second.

Returns:
    The Adapter's value if it arrives before the timeout, including its own
    ``None``. Returns ``None`` when timeout is non-positive, capacity is
    saturated, the Adapter raises, the worker thread cannot start, or the wait
    expires.

Example:
    A remote-stop query that reports ``STOPPED`` for the persisted chapter
    target returns that finding. If the query is still running after 0.5 seconds,
    the caller receives ``None`` and leaves the stop unconfirmed; the daemon call
    may finish later but that value is not consumed by this invocation.
    """
    slots = _CALL_SLOTS
    if timeout_s <= 0 or not slots.acquire(blocking=False):
        return None
    result: queue.Queue[T | None] = queue.Queue(maxsize=1)

    def run() -> None:
        """Execute one Adapter observation and publish its value for the waiting caller.

The nested worker is daemonized so a hung provider call cannot block process
shutdown. Its semaphore slot is released when the call finishes, including
when the Adapter raises; the outer wait may already have timed out, in which
case this late value is not consumed as evidence.

Returns:
    ``None`` after publishing the observation or the failure sentinel to the
    outer call's queue.

Example:
    If the chapter export status query raises, this worker puts ``None`` in the
    queue and releases its slot; ``timed_adapter_call`` returns no evidence.
        """
        try:
            result.put(function(argument))
        except Exception:  # noqa: BLE001 - an Adapter failure proves nothing
            result.put(None)
        finally:
            slots.release()

    try:
        threading.Thread(target=run, name="adapter-observation", daemon=True).start()
    except RuntimeError:
        slots.release()
        return None
    try:
        return result.get(timeout=timeout_s)
    except queue.Empty:
        return None
