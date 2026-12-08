"""Optional read-only inbox capability; journal submission owns consumption."""

from typing import Protocol, TypedDict, runtime_checkable
from dataclasses import dataclass
from typing import Any, NotRequired


class MailboxCommandFields(TypedDict, total=False):
    """Application command operands; identity is injected outside model arguments."""

    arguments: dict[str, Any]
    tool: str


class MailboxRequest(MailboxCommandFields):
    """Version-one wire envelope used by the explicitly fenced mailbox port.

    Operation is one of status/check_ask/send/reply/verify. The application
    participant rejects other values; durable treats its body as opaque.
    """

    operation: str
    call_id: NotRequired[str]


class MailItem(TypedDict):
    kind: str
    id: str
    created_at_us: int
    content: str


class MailSelection(TypedDict):
    kind: str
    id: str
    record_id: str


@runtime_checkable
class MailboxSource(Protocol):
    """Preview current recipient mail under the Attempt fence, never consume."""
    def read_mailbox(self) -> str: ...


@runtime_checkable
class MailboxControl(Protocol):
    """Fenced application commands; JSON encodes a MailboxRequest envelope."""

    def mailbox_command(self, command_json: str) -> str: ...


@runtime_checkable
class MailboxPortConsumer(Protocol):
    """Explicit binding retained when a host decorates a Tool's handler/policy."""

    def bind_mailbox(self, port: MailboxControl) -> None: ...


@dataclass(frozen=True)
class ToolQuestion:
    """Validated intent only; publication belongs to the suspension transaction."""

    request_id: str
    question: str
    allowed: tuple[str, ...]
    context: dict[str, Any]


def mail_identity(run_id: str, call_id: str) -> str:
    """Derive a stable, unambiguous mailbox identity for one logical ToolCall."""
    from agent.run_state import content_digest
    return 'mail:' + content_digest([run_id, call_id])
