"""The line protocol between a local supervisor and one Worker process.

One JSON object per line, over the Worker's stdin (supervisor to Worker) and
stdout (Worker to supervisor). The channel is volatile by design: nothing on it
is a fact. Every fact the Worker establishes it commits itself, through its own
narrow commands, and the supervisor's only authoritative act — T2 — is also a
command (core model 16.4, 14.8: "旧 supervisor 内存通信不是恢复前提").

Supervisor to Worker:

* ``launch`` — the :class:`~durable_control.launch.WorkerLaunchSpec`, sent only
  after the Worker has been placed in its containment;
* ``gate`` — T2 has **committed**; the Handler may run;
* ``abort`` — T2 was refused; exit without calling the Handler;
* ``stop`` — a graceful stop was requested.

Worker to supervisor:

* ``ready`` — first heartbeat committed, ``prepare`` done, waiting for the gate;
* ``rejected`` — the second check refused the execution; the Worker sealed it
  (``ADAPTER_REJECTED`` or ``PREPARE_REFUSED``, by the reason's scope) and is
  exiting. The body is ``{"reason": <RejectionReason>, "detail": ...}``;
* ``done`` — the Worker submitted its outcome and is exiting.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass
from typing import IO


class ToWorker(enum.StrEnum):
    """Closed set of protocol messages sent from supervisor to Worker.

    Example:
        After T2 commits, the supervisor sends
        ``Message(ToWorker.GATE).encode()``; its protocol kind is ``"gate"``.
    """

    LAUNCH = "launch"
    GATE = "gate"
    ABORT = "abort"
    STOP = "stop"


class FromWorker(enum.StrEnum):
    """Closed set of protocol messages sent from Worker to supervisor.

    Example:
        When the Worker's first heartbeat and prepare have completed, it sends
        ``Message(FromWorker.READY).encode()``, producing a ``"ready"`` line.
    """

    READY = "ready"
    REJECTED = "rejected"
    DONE = "done"


@dataclass(frozen=True, slots=True)
class Message:
    """One JSON-line envelope exchanged between a supervisor and Worker.

    Attributes:
        kind: Protocol discriminator from ``ToWorker`` or ``FromWorker``. For
            example, ``"gate"`` tells a prepared Worker that T2 committed.
        body: Message-specific text payload. ``"rejected"`` carries the refusal
            reason and detail; ``"done"`` carries the Worker outcome envelope;
            bodyless messages use the default empty string.

    Example:
        ``Message(FromWorker.READY).encode()`` produces the READY line the
        supervisor reads after prepare and the Worker's first heartbeat.
    """

    kind: str
    body: str = ""

    def encode(self) -> str:
        """Render the message as one JSON line.

        Returns:
            Compact JSON object followed by exactly one newline. A READY message
            encodes to ``'{"kind":"ready","body":""}\\n'``.

        Example:
            ``Message(FromWorker.READY).encode()`` returns the exact line
            ``'{"kind":"ready","body":""}\\n'`` consumed by the supervisor's
            protocol reader.
        """
        return json.dumps({"kind": self.kind, "body": self.body}, separators=(",", ":")) + "\n"

    @classmethod
    def decode(cls, line: str) -> Message:
        """Parse one JSON-line envelope.

        Args:
            line: One supervisor/Worker JSON message, with or without its trailing
                newline. For example, the Worker READY handshake is
                ``'{"kind":"ready","body":""}\\n'``.

        Returns:
            Parsed ``Message`` with string ``kind`` and ``body``. The READY envelope
            becomes ``Message(kind="ready", body="")``. Unknown string kinds are
            preserved for the supervisor to handle.

        Raises:
            ValueError: If JSON is malformed, the top-level value is not an object,
                or ``kind`` is not a string. Unknown string kinds are preserved.

        Example:
            ``Message.decode('{"kind":"ready","body":""}\\n')`` returns
            ``Message(kind="ready", body="")``, allowing the supervisor to
            distinguish READY from REJECTED and DONE.
        """
        data = json.loads(line)
        if not isinstance(data, dict) or not isinstance(data.get("kind"), str):
            raise ValueError(f"not a protocol message: {line!r}")
        return cls(kind=data["kind"], body=str(data.get("body", "")))


def send(stream: IO[str], message: Message) -> None:
    """Write one message and flush.

    Args:
        stream: Writable text end of the Worker channel, normally the child's
            stdin. A ``StringIO`` captures the encoded protocol line.
        message: Protocol envelope to send. The supervisor sends GATE after T2
            commits to release the prepared Worker.

    Returns:
        ``None`` after the encoded message line is written and flushed.

    Raises:
        OSError: If writing or flushing the channel fails.

    Example:
        ``import io``; then ``channel = io.StringIO()`` followed by
        ``send(channel, Message(ToWorker.GATE))`` leaves
        ``channel.getvalue() == '{"kind":"gate","body":""}\\n'``. This is
        the same JSON-line envelope the supervisor writes to a child's stdin.
    """
    stream.write(message.encode())
    stream.flush()


def receive(stream: IO[str]) -> Message | None:
    """Read one message from the channel.

    Args:
        stream: Readable text end of the Worker channel, normally the child's
            stdout. A ``StringIO`` can supply a captured protocol line.

    Returns:
        Decoded ``Message``, or ``None`` when the Worker closed stdout. A READY
        line becomes ``Message(kind="ready", body="")``.

    Raises:
        ValueError: If a non-empty line is malformed or does not contain a string
            message kind.

    Example:
        After ``import io``, ``receive(io.StringIO('{"kind":"ready","body":""}\\n'))`` returns
        ``Message(kind="ready", body="")``; the supervisor can then wait for
        the committed T2 result before sending GATE.
    """
    line = stream.readline()
    if not line:
        return None
    return Message.decode(line)
