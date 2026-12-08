"""``python -m durable_control.worker``: one Worker process.

The protocol channel is a private duplicate of the original stdout. Standard
output is then pointed at standard error, so nothing a Handler prints — nor any
process it starts — can corrupt the channel.

The process ends with ``os._exit`` after flushing its streams, not by returning
to the interpreter. The stop listener is a daemon thread blocked reading stdin;
interpreter finalization cannot take that reader's lock and aborts the process
(``Fatal Python error: _enter_buffered_busy``, seen on Windows with Python 3.14),
which replaced every Worker's exit code with a crash status. Everything a Worker
owes the host is already in the database or flushed on the channel by then.
"""

from __future__ import annotations

import io
import os
import sys

from durable_control.physical.selection import platform_for
from durable_control.ports import SystemClock
from durable_control.worker.runtime import run_worker


def main() -> int:
    """Prepare the Worker JSON-line channels, run it, and return its exit status.

    Handler and child-process stdout is redirected to stderr so it cannot corrupt
    the private protocol channel. The module entrypoint flushes both streams before
    calling ``os._exit`` because a daemon thread may still be blocked on stdin.

    Returns:
        Integer status returned by ``run_worker`` after protocol output is flushed.

    Example:
        A launched chapter-export Worker reads its LAUNCH/GATE messages from stdin,
        writes READY/DONE on the duplicated stdout channel, and ``main`` returns the
        runtime's final exit status without mixing Handler prints into those lines.
    """
    channel = io.TextIOWrapper(
        os.fdopen(os.dup(sys.stdout.fileno()), "wb"), encoding="utf-8", line_buffering=True
    )
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    inbound = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8")
    code = int(run_worker(inbound, channel, platform_for=platform_for, clock=SystemClock()))
    channel.flush()
    sys.stderr.flush()
    return code


if __name__ == "__main__":
    os._exit(main())
