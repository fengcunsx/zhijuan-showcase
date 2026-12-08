"""Persistence for interruptible Agent checkpoints and suspension decisions."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

from agent.run_state import RunCheckpoint, SuspensionDecision
from agent.journal_checkpoint import is_journal_checkpoint
from agent.suspension_policies import suspension_policy
from control_plane import TransactionParticipant
from main_agent.continuation_models import StoredSuspension
from .schema import RUN_CONTINUATION_SCHEMA_SQL
from .effects import ToolEffectJournal
from .journal_checkpoint import materialize_checkpoint
from .primitives import RevisionConflict, SessionNotFound, utc_now

if TYPE_CHECKING:
    from main_agent.session_store import SessionStore


def _json(value: Any) -> str:
    """Serialize a value as stable JSON for checkpoint and decision storage.

    Args:
        value: JSON-compatible checkpoint payload or decision mapping. For example, ``{"chapter_id": "ch.00012", "world_id": "W0"}``.

    Returns:
        Compact JSON text with Unicode preserved and mapping keys sorted; the example mapping serializes as ``'{"chapter_id":"ch.00012","world_id":"W0"}'``.

    Example:
        ``_json({"world_id": "W0", "chapter_id": "ch.00012"})`` returns the same canonical text regardless of mapping insertion order."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class AgentContinuationStore:
    """Persist versioned Agent checkpoints and their open/decided suspension rows through the SessionStore database.

    The store initializes the continuation schema during construction. Each save/decision operation owns one database transaction unless the caller uses ``suspension_publication`` to enlist publication in a larger transaction.

    Example:
        After creating the host ``SessionStore`` for a novel session, ``continuations = AgentContinuationStore(sessions)`` makes checkpoint reads and writes available to ``RunCoordinator``."""

    def __init__(self, sessions: SessionStore) -> None:
        """Initialize continuation tables and the tool-effect journal on the SessionStore database.

        Args:
            sessions: Host SessionStore whose database already contains the host session row referenced by run invocations; schema initialization and the effect journal share this database.

        Returns:
            None. Subsequent saves use ``sessions.database`` for atomic checkpoint, suspension, and effect-journal writes.

        Example:
            ``continuations = AgentContinuationStore(sessions)`` initializes the continuation schema before a chapter-12 extraction is suspended."""

        self.sessions = sessions
        from .effect_migration import ensure_effect_schema
        ensure_effect_schema(sessions.database)
        self.sessions.database.initialize(RUN_CONTINUATION_SCHEMA_SQL)
        self.effects = ToolEffectJournal(sessions.database)

    def load_recovery(self, run_id: str):
        """Materialize one latest Run position within a store-owned read snapshot.

        Raises on missing, corrupt or incompatible journal data. The transaction
        closes before the caller hydrates an Agent or invokes a verifier.
        """
        from .journal_checkpoint import materialize_recovery
        with self.sessions.database.transaction(immediate=False) as connection:
            return materialize_recovery(connection, run_id)

    def save_suspension(self, checkpoint: RunCheckpoint) -> StoredSuspension:
        """Persist a new checkpoint and open suspension in one store-owned transaction.

        Args:
            checkpoint: Complete durable Agent Run snapshot. Its invocation must identify an existing host session; ``version`` must be exactly one greater than the latest stored version for that run.

        Returns:
            A ``StoredSuspension`` with the supplied checkpoint and status ``"open"``. For the chapter-12 alias-review pause, the returned checkpoint retains the pending write ToolCall and approval suspension ID.

        Raises:
            SessionNotFound: The invocation's host session does not exist.
            RevisionConflict: The checkpoint ID has different content, its version is not the next run version, or that run already has an open suspension.

        Example:
            When ``checkpoint`` is the chapter-12 candidate-review snapshot, ``stored = continuations.save_suspension(checkpoint)`` commits both rows; ``stored.status`` is ``"open"`` and ``stored.checkpoint.checkpoint_id`` identifies that snapshot."""
        with self.sessions.database.transaction() as connection:
            return self._save_suspension(connection, checkpoint)

    def suspension_publication(
        self, checkpoint: RunCheckpoint
    ) -> TransactionParticipant:
        """Create a transaction participant that publishes this checkpoint when the caller's wider transaction applies.

        Args:
            checkpoint: Complete durable Run snapshot to publish as an open suspension, with its host session and next-version identity already assigned.

        Returns:
            A ``TransactionParticipant`` whose ``apply(connection)`` performs the same checkpoint/suspension inserts on the caller's SQLite connection; no transaction is started until that participant is applied.

        Example:
            The run coordinator can enlist ``continuations.suspension_publication(checkpoint)`` beside its other session writes, then commit once so the chapter-12 suspension and host projection become visible atomically."""

        return _SuspensionPublication(self, checkpoint)

    def _save_suspension(
        self, connection: sqlite3.Connection, checkpoint: RunCheckpoint,
        *, stored: Mapping[str, Any] | None = None,
    ) -> StoredSuspension:
        """Insert one checkpoint and open suspension using the caller's existing SQLite transaction.

        Args:
            connection: Active SQLite connection owned by the caller's transaction; this method neither commits nor closes it.
            checkpoint: Complete Run snapshot whose invocation resolves to an existing host session and whose version is next for its logical run.

        Returns:
            The persisted snapshot as ``StoredSuspension(checkpoint=checkpoint, status="open")``. Tool-permission suspensions also prepare their Tool effect in this same transaction.

        Raises:
            SessionNotFound: The resolved host session row is absent.
            RevisionConflict: Reusing a checkpoint ID with different digest, skipping a run version, or opening a second suspension for one run.

        Example:
            ``participant.apply(connection)`` calls this with the chapter-12 checkpoint; the caller then commits, making the checkpoint, suspension, and applicable prepared effect visible together."""

        raw = dict(stored) if stored is not None else checkpoint.to_dict()
        metadata = dict(checkpoint.invocation.get("metadata") or {})
        session_id = str(
            metadata.get("host_session_id") or checkpoint.invocation["session_id"]
        )
        now = utc_now()
        if connection.execute(
            "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone() is None:
            raise SessionNotFound(session_id)
        duplicate = connection.execute(
            "SELECT checkpoint_json FROM agent_run_checkpoints WHERE checkpoint_id = ?",
            (checkpoint.checkpoint_id,),
        ).fetchone()
        if duplicate is not None:
            existing = materialize_checkpoint(connection, json.loads(duplicate["checkpoint_json"]))
            if existing.digest != checkpoint.digest:
                raise RevisionConflict("checkpoint_id reused with different content")
            return self._load_by_checkpoint_conn(connection, checkpoint.checkpoint_id)
        latest = connection.execute(
            "SELECT MAX(version) AS version FROM agent_run_checkpoints WHERE run_id = ?",
            (checkpoint.run_id,),
        ).fetchone()
        latest_version = int(latest["version"] or 0)
        if checkpoint.version != latest_version + 1:
            raise RevisionConflict(
                f"run {checkpoint.run_id!r} checkpoint version is {latest_version}, "
                f"cannot save {checkpoint.version}"
            )
        if connection.execute(
            "SELECT 1 FROM runtime_suspensions WHERE run_id = ? AND status = 'open'",
            (checkpoint.run_id,),
        ).fetchone() is not None:
            raise RevisionConflict(
                f"run {checkpoint.run_id!r} already has an open suspension"
            )
        connection.execute(
            """
            INSERT INTO agent_run_checkpoints(
                checkpoint_id, session_id, run_id, root_run_id, parent_run_id,
                agent_id, version, checkpoint_digest, checkpoint_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                checkpoint.checkpoint_id,
                session_id,
                checkpoint.run_id,
                checkpoint.root_run_id,
                checkpoint.parent_run_id,
                checkpoint.agent_id,
                checkpoint.version,
                checkpoint.digest,
                _json(raw),
                now,
            ),
        )
        suspension = checkpoint.suspension
        connection.execute(
            """
            INSERT INTO runtime_suspensions(
                suspension_id, checkpoint_id, session_id, run_id, kind,
                status, subject_digest, created_at
            ) VALUES (?, ?, ?, ?, ?, 'open', ?, ?)
            """,
            (
                suspension.suspension_id,
                checkpoint.checkpoint_id,
                session_id,
                checkpoint.run_id,
                suspension.kind,
                suspension.subject_digest,
                now,
            ),
        )
        if suspension_policy(suspension.kind).journals_tool_effect:
            current = checkpoint.current_tool_call
            self.effects.prepare_conn(
                connection,
                execution_id=suspension.suspension_id,
                suspension_id=suspension.suspension_id,
                checkpoint_id=checkpoint.checkpoint_id,
                session_id=session_id,
                run_id=checkpoint.run_id,
                tool_call_id=str(current["id"]),
                idempotency=str(current.get("idempotency") or "unknown"),
            )
        return StoredSuspension(checkpoint=checkpoint, status="open")

    def load_open(self, run_id: str) -> StoredSuspension | None:
        """Load the one currently open suspension for a logical Agent Run.

        Args:
            run_id: Stable logical Run ID, such as ``"run-tcjbf-ch12"``; it is not a checkpoint or suspension ID.

        Returns:
            The open ``StoredSuspension`` including its reconstructed checkpoint and any recorded decision, or ``None`` if this run has no row with status ``"open"``. The lookup uses a read connection and does not alter the suspension.

        Example:
            After the chapter-12 alias candidate is awaiting host approval, ``open_item = continuations.load_open("run-tcjbf-ch12")`` returns status ``"open"``; after its decision is committed, the same lookup returns ``None``."""

        with self.sessions.database.connect() as connection:
            row = connection.execute(
                """
                SELECT checkpoint_id FROM runtime_suspensions
                WHERE run_id = ? AND status = 'open'
                """,
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            return self._load_by_checkpoint_conn(connection, str(row["checkpoint_id"]))

    def load_checkpoint(self, checkpoint_id: str) -> StoredSuspension:
        """Load the suspension record joined to a specific persisted checkpoint identity.

        Args:
            checkpoint_id: Exact checkpoint ID stored in ``agent_run_checkpoints``; for example, the host-approved snapshot ID ``"checkpoint-ch12-v3"``.

        Returns:
            ``StoredSuspension`` containing the validated ``RunCheckpoint``, its current status, and the decoded decision mapping when decided.

        Raises:
            KeyError: No suspension row is joined to this checkpoint ID.
            ValueError: The serialized checkpoint digest does not match the digest stored beside it.

        Example:
            ``stored = continuations.load_checkpoint("checkpoint-ch12-v3")`` lets the host confirm which chapter-12 suspension the user's decision refers to; ``stored.checkpoint.version`` remains ``3``."""

        with self.sessions.database.connect() as connection:
            return self._load_by_checkpoint_conn(connection, checkpoint_id)

    def load_latest(self, run_id: str) -> StoredSuspension | None:
        """Load the highest-version checkpoint and its suspension state for a logical Run.

        Args:
            run_id: Stable logical Run ID, such as ``"run-tcjbf-ch12"``.

        Returns:
            The ``StoredSuspension`` attached to the greatest checkpoint version, whether open or already decided; returns ``None`` when this run has never saved a checkpoint.

        Example:
            After the chapter-12 approval closes version 3 and the resumed extraction saves version 4, ``latest = continuations.load_latest("run-tcjbf-ch12")`` returns version 4 even though it is not an open suspension."""

        with self.sessions.database.connect() as connection:
            row = connection.execute(
                """
                SELECT checkpoint_id FROM agent_run_checkpoints
                WHERE run_id = ? ORDER BY version DESC LIMIT 1
                """,
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            return self._load_by_checkpoint_conn(connection, str(row["checkpoint_id"]))

    @staticmethod
    def _load_by_checkpoint_conn(
        connection: sqlite3.Connection,
        checkpoint_id: str,
    ) -> StoredSuspension:
        """Reconstruct and integrity-check a checkpoint while reusing the caller's connection.

        Args:
            connection: Existing SQLite connection; this helper does not open, commit, or close a transaction.
            checkpoint_id: Exact checkpoint identity used to join its suspension state.

        Returns:
            A ``StoredSuspension`` with the decoded RunCheckpoint, persisted status, and decision mapping (or ``None`` before a decision).

        Raises:
            KeyError: The checkpoint has no persisted suspension row.
            ValueError: Checkpoint deserialization fails validation or its calculated digest differs from the stored digest.

        Example:
            ``continuations.load_checkpoint("checkpoint-ch12-v3")`` returns version 3 after this helper verifies the saved digest before exposing the pending chapter-12 ToolCall."""

        row = connection.execute(
            """
            SELECT c.checkpoint_json, c.checkpoint_digest, s.status, s.decision_json
            FROM agent_run_checkpoints c
            JOIN runtime_suspensions s ON s.checkpoint_id = c.checkpoint_id
            WHERE c.checkpoint_id = ?
            """,
            (checkpoint_id,),
        ).fetchone()
        if row is None:
            raise KeyError(checkpoint_id)
        checkpoint = materialize_checkpoint(connection, json.loads(row["checkpoint_json"]))
        if checkpoint.digest != str(row["checkpoint_digest"]):
            raise ValueError("stored run checkpoint digest mismatch")
        decision = json.loads(row["decision_json"]) if row["decision_json"] else None
        return StoredSuspension(checkpoint, str(row["status"]), decision)

    def publish_checkpoint_payload(self, connection: sqlite3.Connection, value: Mapping[str, Any], run_id: str) -> None:
        """Validate a full/reference payload and publish on the suspension transaction.

        The enclosing Worker owns commit. Invalid references fail before inserts;
        the original compact reference, including its seq, is stored atomically
        with the suspension and waits. Legacy embedded payloads remain readable.
        """
        if is_journal_checkpoint(value):
            head = connection.execute("SELECT MAX(seq) FROM agent_batches WHERE run_id=?", (run_id,)).fetchone()[0]
            if value["seq"] != head:
                raise ValueError("suspension must reference the final journal batch")
        checkpoint = materialize_checkpoint(connection, value)
        if checkpoint.run_id != run_id:
            raise ValueError("checkpoint belongs to another Run")
        self._save_suspension(connection, checkpoint, stored=value)
        from main_agent.persistence.mailbox_commands import publish_question
        row = connection.execute('SELECT MAX(created_at) FROM agent_batches WHERE run_id=?', (run_id,)).fetchone()
        publish_question(connection, checkpoint, int(row[0] or 0))

    def materialize_checkpoint_json(self, payload_json: str) -> str:
        """Read a full checkpoint on one snapshot for host-side boundary queries."""
        with self.sessions.database.transaction(immediate=False) as connection:
            return _json(materialize_checkpoint(connection, json.loads(payload_json)).to_dict())

    def decide(self, decision: SuspensionDecision) -> StoredSuspension:
        """Record a version-bound suspension decision and authorize any journaled tool effect atomically.

        Args:
            decision: Host decision naming the expected checkpoint ID/version and suspension ID; its kind must be in that suspension's allowed decisions.

        Returns:
            A ``StoredSuspension`` with status ``"decided"`` and the serialized decision. Repeating the identical decision is idempotent and returns the already-decided record.

        Raises:
            KeyError: The expected checkpoint is not stored.
            RevisionConflict: Suspension/checkpoint identity or version is stale, a different decision already won, or the conditional status update loses a race.
            ValueError: The requested decision kind is not allowed for the checkpoint's suspension.

        Example:
            For the chapter-12 alias-review checkpoint at version 3, deciding ``"approve"`` against its exact suspension and checkpoint IDs returns status ``"decided"`` and authorizes its prepared write effect in the same transaction."""

        with self.sessions.database.transaction() as connection:
            stored = self._load_by_checkpoint_conn(
                connection, decision.expected_checkpoint_id
            )
            checkpoint = stored.checkpoint
            if decision.suspension_id != checkpoint.suspension.suspension_id:
                raise RevisionConflict("decision targets another suspension")
            if decision.expected_checkpoint_version != checkpoint.version:
                raise RevisionConflict("stale suspension decision")
            if decision.kind not in checkpoint.suspension.allowed_decisions:
                raise ValueError("decision is not allowed for this suspension")
            decision_json = _json(decision.to_dict())
            if stored.status != "open":
                if stored.decision is not None and _json(stored.decision) == decision_json:
                    return stored
                raise RevisionConflict("suspension was already decided")
            updated = connection.execute(
                """
                UPDATE runtime_suspensions
                SET status = 'decided', decision_json = ?, decided_at = ?
                WHERE checkpoint_id = ? AND status = 'open'
                """,
                (decision_json, utc_now(), checkpoint.checkpoint_id),
            )
            if updated.rowcount != 1:
                raise RevisionConflict("suspension decision lost a version race")
            if suspension_policy(
                checkpoint.suspension.kind
            ).journals_tool_effect:
                self.effects.authorize_conn(
                    connection,
                    checkpoint.suspension.suspension_id,
                    approved=decision.kind == "approve",
                    decision=decision.kind,
                )
            return StoredSuspension(checkpoint, "decided", decision.to_dict())


@dataclass(frozen=True)
class _SuspensionPublication:
    """Enlist one checkpoint suspension publication in a caller-owned transaction.

    Attributes:
        repository: AgentContinuationStore that owns the continuation schema and effect journal.
        checkpoint: RunCheckpoint to insert when ``apply`` is called.

    Args:
        repository: The store that will write the checkpoint on the supplied connection.
        checkpoint: Complete snapshot representing the open suspension.

    Example:
        ``publication = continuations.suspension_publication(checkpoint)`` creates a participant; it does not write anything until the transaction coordinator calls ``publication.apply(connection)``."""
    repository: AgentContinuationStore
    checkpoint: RunCheckpoint

    def apply(self, connection: sqlite3.Connection) -> None:
        """Publish the participant's checkpoint and suspension on the supplied transaction connection.

        Args:
            connection: Active SQLite connection owned by the enclosing transaction. The caller controls commit/rollback.

        Returns:
            None. Applying delegates to the repository's transactional insert path; the checkpoint and its open suspension become durable only if the caller commits.

        Example:
            The session transaction coordinator calls ``publication.apply(connection)`` before committing the chapter-12 turn projection; a rollback leaves neither the checkpoint nor its suspension published."""
        self.repository._save_suspension(connection, self.checkpoint)
