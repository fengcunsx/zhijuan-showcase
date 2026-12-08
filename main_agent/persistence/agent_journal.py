"""Application journal rows and session anchors, written in one fenced transaction."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from durable_control.errors import IdempotencyConflict, PreconditionFailed
from durable_control.ports import LifecycleWaitAnswer
from durable_control.model.evidence import digest_of
from main_agent.events import EventType, SessionEventDraft
from main_agent.persistence.session_events import SessionEventLog
from main_agent.persistence.journal_checkpoint import materialize_checkpoint
from main_agent.persistence.mailbox import read_mailbox, consume_mailbox

from main_agent.persistence.mailbox_commands import mailbox_command
from main_agent.persistence.children import settle_children


JOURNAL_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS agent_records (
    run_id TEXT NOT NULL, record_id TEXT NOT NULL,
    kind TEXT NOT NULL, pinned INTEGER NOT NULL, body_json TEXT NOT NULL,
    created_at INTEGER NOT NULL, PRIMARY KEY(run_id, record_id)
);
CREATE TABLE IF NOT EXISTS agent_batches (
    run_id TEXT NOT NULL, seq INTEGER NOT NULL CHECK(seq > 0),
    attempt_id TEXT NOT NULL, fence_json TEXT NOT NULL,
    layout_json TEXT NOT NULL, state_json TEXT NOT NULL,
    next_step_json TEXT NOT NULL, created_at INTEGER NOT NULL,
    PRIMARY KEY(run_id, seq)
);
"""


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class AgentJournalPublisher:
    """Append immutable rows and optional compaction events without committing.

    Args:
        events: Session event participant bound to the same database.
    """

    def __init__(self, events: SessionEventLog):
        self.events = events

    def mailbox_command(self, connection, *, run_id, command_json, now_us, answer):
        """Enlist application mailbox writes without opening another transaction."""
        return mailbox_command(connection, run_id=run_id, command_json=command_json,
            now_us=now_us, answer=answer)

    def complete_transaction(
        self, connection: sqlite3.Connection, answer: LifecycleWaitAnswer,
    ) -> None:
        """Observe terminal/ask facts before the caller commits their transaction.

        Args:
            connection: Original transaction; this participant never commits it.
            answer: Narrow existing settle_wait bridge on that same connection.

        Returns:
            None after checking the open internal waits.

        Raises:
            sqlite3.Error: Persistence fails; the entire original transaction
                must roll back. Answer-port exceptions also propagate unchanged.
        """
        settle_children(connection, answer)

    def journal_head(self, connection: sqlite3.Connection, run_id: str) -> int:
        """Return the accepted Run-local sequence using the caller's connection."""
        return int(connection.execute(
            "SELECT COALESCE(MAX(seq), 0) FROM agent_batches WHERE run_id = ?", (run_id,)
        ).fetchone()[0])

    def read_journal_checkpoint(self, connection: sqlite3.Connection, run_id: str, reference_json: str) -> str:
        """Materialize only the calling Worker's Run partition on this snapshot."""
        value = json.loads(reference_json)
        if value["run_id"] != run_id:
            raise PreconditionFailed("journal checkpoint belongs to another Run")
        return _json(materialize_checkpoint(connection, value).to_dict())

    def read_mailbox(self, connection: sqlite3.Connection, run_id: str) -> str:
        """Preview pending mail; the fenced Worker owns the read snapshot."""
        return _json(read_mailbox(connection, run_id))

    def publish_journal_batch(
        self, connection: sqlite3.Connection, *, session_id: str, run_id: str,
        seq: int, attempt_id: str, fence_json: str, batch_json: str, now_us: int,
    ) -> None:
        """Validate then insert a contiguous batch and its optional session anchor.

        Raises:
            PreconditionFailed: Run/sequence or record/layout references are invalid.
            IdempotencyConflict: An immutable record ID is reused with changed content.

        The Worker owns this transaction. Neither rows nor anchor can commit alone.

        Args:
            connection: Worker's existing write transaction; never committed here.
            session_id: Session owning the fenced Run and optional anchor event.
            run_id: Run partition for immutable content and sequential batches.
            seq: Next contiguous batch number, starting at one.
            attempt_id: Attempt that passed the Worker's fence check.
            fence_json: Full checked execution identity retained for audit.
            batch_json: Canonical content, ordered layout operations and state.
            now_us: Injected timestamp shared by records, batch and anchor event.

        Returns:
            None after all rows are staged on connection; the command owns commit.
        """
        batch = json.loads(batch_json)
        self._validate(connection, run_id, seq, batch)
        consume_mailbox(connection, run_id, seq, batch, now_us)
        self._write_records(connection, run_id, batch["records"], now_us)
        self._validate_references(connection, run_id, batch)
        connection.execute(
            "INSERT INTO agent_batches VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, seq, attempt_id, fence_json, _json(batch["layout"]),
             _json(batch["state"]), _json(batch["next_step"]), now_us))
        self._write_anchor(connection, session_id, run_id, batch, now_us)

    def _validate(self, connection: sqlite3.Connection, run_id: str, seq: int, batch: dict) -> None:
        if batch["run_id"] != run_id or batch["seq"] != seq:
            raise PreconditionFailed("journal ownership mismatch")
        if seq != self.journal_head(connection, run_id) + 1:
            raise PreconditionFailed("journal sequence is not contiguous")
        for operation in batch["layout"]:
            if operation["op"] not in {"append", "replace", "clear"}:
                raise PreconditionFailed("unknown journal layout operation")
            if operation["op"] == "clear" and operation["ids"]:
                raise PreconditionFailed("clear requires an empty layout")

    @staticmethod
    def _write_records(connection: sqlite3.Connection, run_id: str, records: list, now_us: int) -> None:
        for record in records:
            expected = (record["kind"], int(record["pinned"]), _json(record["body"]))
            old = connection.execute(
                "SELECT kind, pinned, body_json FROM agent_records WHERE run_id=? AND record_id=?",
                (run_id, record["record_id"])).fetchone()
            if old is not None:
                if tuple(old) != expected:
                    raise IdempotencyConflict(record["record_id"],
                        stored_digest=digest_of(_json(tuple(old))), submitted_digest=digest_of(_json(expected)))
                continue
            connection.execute("INSERT INTO agent_records VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, record["record_id"], *expected, now_us))

    @staticmethod
    def _validate_references(connection: sqlite3.Connection, run_id: str, batch: dict) -> None:
        ids = [identifier for operation in batch["layout"] for identifier in operation["ids"]]
        ids.extend(batch["state"]["model_turns"])
        ids.extend(batch["state"]["tool_calls"])
        summary_id = batch["state"].get("context", {}).get("summary_record_id")
        if summary_id is not None:
            ids.append(summary_id)
        projection = batch["state"].get("tool_projection", {}).get("projection", {})
        ids.extend(projection.get("messages", []))
        for identifier in ids:
            if connection.execute("SELECT 1 FROM agent_records WHERE run_id=? AND record_id=?",
                                  (run_id, identifier)).fetchone() is None:
                raise PreconditionFailed("journal references an absent record")

    def _write_anchor(self, connection: sqlite3.Connection, session_id: str, run_id: str, batch: dict, now_us: int) -> None:
        anchor = batch["state"].get("compaction_anchor")
        if anchor is None:
            return
        row = connection.execute("SELECT body_json FROM agent_records WHERE run_id=? AND record_id=?",
            (run_id, anchor["summary_record_id"])).fetchone()
        if row is None:
            raise PreconditionFailed("compaction summary record is missing")
        self.events.append_many_participant(connection, session_id, (SessionEventDraft(
            event_type=EventType.CONTEXT_COMPACTED,
            payload={"anchor_summary": json.loads(row[0])}, actor="context-runtime",
            event_id=f"context-compacted:{run_id}:{anchor['compress_count']}",
            occurred_at=datetime.fromtimestamp(now_us / 1_000_000, timezone.utc).isoformat(),
            turn_id=anchor["turn_id"], agent_run_id=run_id),))
