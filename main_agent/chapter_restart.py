"""Trusted call identity and fenced mailbox binding for chapter replacement."""
from dataclasses import dataclass
from typing import Any, Protocol

from agent.mailbox import MailboxControl
from agent.tools import ToolCallContext


class RestartMailboxConsumer(Protocol):
    """Per-Run backend accepting only the current Worker's mailbox port."""
    def bind_restart_mailbox(self, port: MailboxControl) -> None:
        """Accept the Attempt's authority without starting any lifecycle effect.

        Args:
            port: Current fenced Worker command port.

        Returns:
            None after retaining the port for restart commands.

        Raises:
            RuntimeError: An incompatible Attempt was already bound.

        Transactions:
            Binding performs no I/O; subsequent commands own transactions.
        """
        ...


@dataclass(frozen=True)
class RestartCallArguments:
    """Preserve Worker authority independently of tool-handler decorators."""
    backend: RestartMailboxConsumer

    def __call__(self, arguments: dict[str, Any], context: ToolCallContext) -> dict[str, Any]:
        """Attach trusted call identity to validated restart arguments.

        Args:
            arguments: Schema-validated task and reason.
            context: Current host tool-call identity.

        Returns:
            Arguments including the host call ID, unavailable in model schema.

        Raises:
            None: This is a pure mapping operation.

        Transactions:
            No I/O; the bound backend owns subsequent writes.
        """
        return {**arguments, '_call_id': context.tool_call_id}

    def bind_mailbox(self, port: MailboxControl) -> None:
        """Bind the current fenced Worker port before execution or recovery.

        Args:
            port: Current Attempt's mailbox authority.

        Returns:
            None after binding.

        Raises:
            RuntimeError: The backend rejects a conflicting Attempt binding.

        Transactions:
            No transaction is opened; commands later use the injected fence.
        """
        self.backend.bind_restart_mailbox(port)
