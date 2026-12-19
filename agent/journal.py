"""Required write boundary for accepted Agent state, independent of hooks."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Protocol, runtime_checkable

from agent.run_state import canonical_json, content_digest
from agent.mailbox import MailSelection

if TYPE_CHECKING:
    from agent.agent_types import RunState
    from agent.runner_host import AgentRunnerHost

LayoutOperation = Literal["append", "replace", "clear"]
JournalAction = Literal[
    "run_started", "context_synchronized", "context_prepared", "model", "tool",
    "approved_tool", "final_reply", "suspend", "finalizing", "cancelled", "end",
]


class JournalRecordView(Protocol):
    """Read-only transcript fields required by the journal's content encoder."""

    @property
    def message(self) -> dict[str, Any]: ...

    @property
    def pinned(self) -> bool: ...

    @property
    def kind(self) -> str: ...


class JournalWriteError(RuntimeError):
    """Persistence failed; the runner must stop before any further effect."""


class ConversationJournal(Protocol):
    """Receive every transcript mutation before it becomes visible in memory."""

    def change(self, operation: LayoutOperation, records: tuple[JournalRecordView, ...]) -> None:
        """Stage immutable records and the ordered append/replace/clear operation."""
        ...


class JournalSink(Protocol):
    """Durably commit a batch; errors must propagate to the runner."""

    def append_journal_batch(self, batch_json: str) -> None:
        """Commit one canonical batch in the owning Worker's fenced transaction."""
        ...


@dataclass(frozen=True)
class BackgroundToolLaunch:
    """Authorized child input paired with the parent's staged acknowledgement."""

    run_id: str
    receipt: Mapping[str, Any]


@runtime_checkable
class BackgroundToolPublisher(Protocol):
    """Commit a child Run and its parent acknowledgement under one fence."""

    def publish_background_tool(self, receipt_json: str, batch_json: str) -> None:
        """Return only after both the child and journal batch are accepted."""
        ...


@runtime_checkable
class WorkerJournalSink(JournalSink, Protocol):
    """Optional restricted Worker capability used to bind a durable Agent."""

    @property
    def journal_enabled(self) -> bool:
        """Whether the trusted registration supplies application publication."""
        ...

    def journal_head(self) -> int:
        """Return the last accepted sequence of this Worker's Run."""
        ...

    def read_journal_checkpoint(self, reference_json: str) -> str:
        """Resolve this Run's suspension reference without exposing SQL."""
        ...


@runtime_checkable
class JournalAgent(Protocol):
    """Configured ReAct host that can bind a restricted durable journal sink."""

    def bind_run_journal(self, sink: JournalSink, seq: int) -> None:
        """Bind the sink before invoke/resume; include the initial transcript layout."""
        ...


class TransientConversationJournal:
    """Explicit transcript port for standalone Agents without durable execution."""

    def change(self, operation: LayoutOperation, records: tuple[JournalRecordView, ...]) -> None:
        """Accept a standalone in-memory transcript change."""


def _same_json_value(left: Any, right: Any) -> bool:
    """Compare snapshots without conflating JSON numbers with booleans."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_json_value(value, right[key]) for key, value in left.items())
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_same_json_value(a, b) for a, b in zip(left, right))
    return left == right


@dataclass
class HistoryRecordCache:
    """Position-indexed IDs with isolated snapshots to detect replacement/mutation.

    Only changed or appended values are encoded and hashed. Prefix validation
    remains linear in references, as does writing each batch's reference list.
    """

    values: list[Any] = field(default_factory=list)
    ids: list[str] = field(default_factory=list)

    def references(self, values: list[Any], encode: Callable[[Any], str]) -> list[str]:
        """Reuse validated positions; handle truncation and same-length edits."""
        for index, value in enumerate(values):
            if index < len(self.values) and _same_json_value(value, self.values[index]):
                continue
            snapshot, record_id = deepcopy(value), encode(value)
            if index < len(self.values):
                self.values[index], self.ids[index] = snapshot, record_id
            else:
                self.values.append(snapshot)
                self.ids.append(record_id)
        del self.values[len(values):]
        del self.ids[len(values):]
        return list(self.ids)


@dataclass
class RunJournal:
    """Collect transcript writes and atomically publish complete runner state.

    Content identity is a digest of its kind, pin and JSON body within one Run.
    Replacing a record with changed content therefore never edits its old row.
    Pending data is retained on failure and the port becomes permanently failed.

    Args:
        sink: Injected transaction-owning journal sink.
        extra_state: Owned component snapshot provider; called at commit time.
    """

    sink: JournalSink
    extra_state: Callable[[], Mapping[str, Any]] = dict
    seq: int = 0
    operations: list[dict[str, Any]] = field(default_factory=list)
    records: dict[str, dict[str, Any]] = field(default_factory=dict)
    known: set[str] = field(default_factory=set)
    failed: bool = False
    anchor_turn_id: str | None = None
    last_compress_count: int = 0
    request_tool_view_id: str | None = None
    history_caches: dict[str, HistoryRecordCache] = field(default_factory=dict)
    mailbox: list[MailSelection] = field(default_factory=list)

    def receive_mail(self, host: AgentRunnerHost, state: RunState) -> None:
        """Stage a complete inbox batch only between tool batches.

        Consumption joins the ensuing journal transaction. A failed commit
        poisons this journal; no model or effect may run on staged-only mail.
        """
        from agent.mailbox import MailboxSource
        if state.pending_tool_calls or not isinstance(self.sink, MailboxSource):
            return
        from agent.mailbox import MailboxControl
        if isinstance(self.sink, MailboxControl):
            host.state['pending_decisions'] = json.loads(self.sink.mailbox_command('{"operation":"sync_inbox"}'))
        items = json.loads(self.sink.read_mailbox())
        for item in items:
            host.cm.add_user(item['content'])
            self.mailbox.append({'kind': item['kind'], 'id': item['id'],
                                 'record_id': self.operations[-1]['ids'][-1]})

    def change(self, operation: LayoutOperation, records: tuple[JournalRecordView, ...]) -> None:
        """Snapshot a mutation before Conversation applies it; never run hooks."""
        self._require_live()
        try:
            if operation in {"replace", "clear"}:
                self.history_caches.clear()
            ids = [self._record(record.kind, record.message, record.pinned) for record in records]
            self.operations.append({"op": operation, "ids": ids})
        except Exception as error:
            self.failed = True
            raise JournalWriteError("journal staging failed") from error

    def _require_live(self) -> None:
        if self.failed:
            raise JournalWriteError("journal already failed")

    def _record(self, kind: str, body: Any, pinned: bool = False) -> str:
        value = json.loads(json.dumps({"kind": kind, "pinned": pinned, "body": body}, ensure_ascii=False))
        record_id = content_digest(value)
        if record_id not in self.known:
            self.records[record_id] = {"record_id": record_id, **value}
        return record_id

    def commit(
        self,
        host: AgentRunnerHost,
        state: RunState,
        next_step: JournalAction,
        checkpoint: Mapping[str, Any] | None = None,
        *,
        background: BackgroundToolLaunch | None = None,
    ) -> None:
        """Publish one accepted boundary before model/tool execution.

        Args:
            host: Agent owning context and serializable domain state.
            state: Current RunState, including pending calls and counters.
            next_step: Named next runner action, persisted with the batch.
            checkpoint: Existing suspended checkpoint, used only to capture its
                identity and current/remaining calls; its transcript is not copied.
            background: Authorized child whose acknowledgement this batch contains.
                The sink publishes the child in the same transaction as the batch.

        Raises:
            JournalWriteError: Serialization or durable commit failed. No pending
                data is discarded and this Run cannot continue through this port.

        Returns:
            None after durable acceptance; only then advances the local sequence
            and clears pending records and layout operations.
        """
        self._require_live()
        try:
            body = canonical_json(self._batch(host, state, next_step, checkpoint))
            self._publish_batch(body, background)
        except Exception as error:
            self.failed = True
            raise JournalWriteError("journal commit failed") from error
        self.seq += 1
        self.known.update(self.records)
        self.records.clear()
        self.operations.clear()
        self.mailbox.clear()
        self.last_compress_count = host.cm.compress_count

    def _publish_batch(self, body: str, background: BackgroundToolLaunch | None) -> None:
        if background is None:
            self.sink.append_journal_batch(body)
            return
        if not isinstance(self.sink, BackgroundToolPublisher):
            raise JournalWriteError("journal sink cannot publish a background Tool")
        self.sink.publish_background_tool(canonical_json(dict(background.receipt)), body)

    def stage_suspension(self, host, state, checkpoint) -> dict[str, Any]:
        """Freeze the final batch for publication by the outer suspension transaction.

        No sequence is acknowledged and no pending writes are cleared. The runner
        must return immediately; a crash before the outer commit replays from the
        last accepted tool boundary, never from an orphan suspension batch.
        """
        self._require_live()
        return json.loads(json.dumps(self._batch(host, state, 'suspend', checkpoint)))

    def _batch(self, host: AgentRunnerHost, state: RunState, next_step: JournalAction, checkpoint: Mapping[str, Any] | None) -> dict[str, Any]:
        small = self._state(host, state)
        if self.mailbox:
            small['received_mailbox'] = list(self.mailbox)
        if checkpoint is not None:
            for key in ("checkpoint_id", "version", "schema_version", "tool_view_id", "current_tool_call", "remaining_tool_calls", "suspension"):
                small[key] = checkpoint[key]
        if self.anchor_turn_id is not None and host.cm.compress_count > self.last_compress_count:
            small["compaction_anchor"] = {"summary_record_id": small["context"]["summary_record_id"],
                "compress_count": host.cm.compress_count, "turn_id": self.anchor_turn_id}
        small["state_digest"] = content_digest(small)
        following = {"action": next_step}
        if next_step in {"tool", "approved_tool"} and state.pending_tool_calls:
            following["tool_call_id"] = state.pending_tool_calls[0]["id"]
        return {"run_id": state.run_id, "seq": self.seq + 1,
                "records": list(self.records.values()), "layout": self.operations,
                "state": small, "next_step": following, **({'mailbox': list(self.mailbox)} if self.mailbox else {})}

    def _state(self, host: AgentRunnerHost, state: RunState) -> dict[str, Any]:
        invocation = state.invocation
        extra = dict(self.extra_state())
        if "tool_projection" in extra:
            owned = dict(extra["tool_projection"])
            projection = dict(owned["projection"])
            projection["messages"] = self._history("projection_history", projection["messages"])
            owned["projection"] = projection
            extra["tool_projection"] = owned
        return {
            "recovery_format": 1,
            "after_tool_pending": state.after_tool_pending,
            "approval_resolution": state.approval_resolution,
            "terminal_result": ({"status": state.terminal_result.status, "answer": state.terminal_result.answer,
                "error": ({"code": state.terminal_result.error.code, "message": state.terminal_result.error.message,
                           "phase": state.terminal_result.error.phase, "retryable": state.terminal_result.error.retryable,
                           "cause_type": state.terminal_result.error.cause_type}
                          if state.terminal_result.error is not None else None),
                "output": {key: value for key, value in state.terminal_result.output.items()
                           if key not in {"model_turns", "tool_calls"}}} if state.terminal_result is not None else None),
            "run_id": state.run_id, "root_run_id": state.root_run_id,
            "parent_run_id": state.parent_run_id, "agent_id": host.profile.agent_id,
            "invocation": {"invocation_id": invocation.invocation_id,
                           "session_id": invocation.session_id,
                           "message": invocation.message.to_provider_dict(),
                           "mode": invocation.mode, "metadata": dict(invocation.metadata)},
            "iteration": state.iteration, "phase": state.phase,
            "tool_view_id": self.request_tool_view_id or host.runner_tool_view().id,
            "context": {"summary_record_id": self._record("summary", host.cm.summary), "compress_count": host.cm.compress_count,
                        "last_compress_tokens": host.cm._last_compress_tokens,
                        "last_rebuilt_owned_tokens": host.cm.last_rebuilt_owned_tokens},
            "domain_state": dict(host.state), "usage": state.usage.to_dict(),
            "model_calls": state.model_calls,
            "model_turns": self._history("model_turn", state.model_turns),
            "tool_calls": self._history("tool_call", state.tool_calls),
            "pending_tool_calls": state.pending_tool_calls,
            "truncation_retries": state.truncation_retries,
            "progress_guard": state.progress_guard.to_dict(),
            "checkpoint_version": state.checkpoint_version,
            "suspension": state.suspension.to_dict() if state.suspension is not None else None,
            "current_tool_call": {}, "remaining_tool_calls": [],
            **extra,
        }

    def _history(self, kind: str, values: list[Any]) -> list[str]:
        return self.history_caches.setdefault(kind, HistoryRecordCache()).references(
            values, lambda value: self._record(kind, value))
