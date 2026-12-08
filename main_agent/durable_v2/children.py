"""Adapt a narrow internal Worker suspension to the generic Agent child port."""

import json
from typing import Protocol, runtime_checkable

from agent.agent_types import AgentResult
from agent.children import ChildrenStatus
from agent.journal import BackgroundToolPublisher, JournalSink
from agent.mailbox import MailboxControl, MailboxSource
from durable_control.adapters.contract import Suspended


@runtime_checkable
class InternalSuspender(Protocol):
    """Optional registered Worker capability, distinct from ordinary AdapterPorts."""

    def try_internal_suspend(self, suspended: Suspended) -> bool: ...


@runtime_checkable
class ChildrenWorkerPorts(InternalSuspender, JournalSink, MailboxControl, MailboxSource, Protocol):
    """Complete optional capability required by the parent boundary adapter."""

    @property
    def children_enabled(self) -> bool: ...


class ChildrenJournalSink:
    """Delegate journal operations while translating only the internal boundary."""

    def __init__(self, ports: ChildrenWorkerPorts):
        """Bind one Attempt's narrow ports; do not read or mutate its state.

        Args:
            ports: Registered fenced journal/mailbox/internal-publication ports.
        """
        self.ports = ports
        # Keep this optional capability structural at the adapter boundary.
        # Assign the method only when the registered Worker actually exposes
        # it; otherwise the journal sink must not claim BackgroundToolPublisher
        # and the Runner will return a typed unavailable result before staging
        # an acknowledgement.
        if isinstance(ports, BackgroundToolPublisher):
            self.publish_background_tool = ports.publish_background_tool

    def append_journal_batch(self, batch_json: str) -> None:
        """Delegate the normal fenced journal transaction unchanged."""
        self.ports.append_journal_batch(batch_json)

    def read_mailbox(self) -> str:
        """Keep the optional inbox capability explicit for runtime Protocol checks."""
        return self.ports.read_mailbox()

    def mailbox_command(self, command_json: str) -> str:
        """Delegate trusted identity and fencing to the current Worker."""
        return self.ports.mailbox_command(command_json)

    def children_status(self) -> ChildrenStatus:
        """Read current children through the Attempt-fenced application port."""
        value = json.loads(self.ports.mailbox_command('{"operation":"children_status"}'))
        return ChildrenStatus(tuple(value['children']), value['pending_decisions'], value['pending_completions'])

    def try_suspend_children(self, result: AgentResult) -> bool:
        """Reuse the normal Agent outcome encoding and Worker suspension command."""
        from main_agent.durable_v2.agent import agent_suspension
        checkpoint = result.output['checkpoint']
        return self.ports.try_internal_suspend(agent_suspension(result, checkpoint['run_id']))
