"""Durable state machine for Tool effects that require approval."""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Mapping, Callable

from .continuation_mapping import execution_from_row
from main_agent.continuation_models import ExecutionRecord, ExecutionState
from control_plane import ControlDatabase
from .primitives import RevisionConflict, utc_now


def _json(value: Any) -> str:
    """Serialize journal outcome data as deterministic compact JSON.

    Args:
        value: JSON-serializable outcome; for a chapter write, ``{"chapter_id": "ch.00012", "decision": "approved"}`` records its chapter and approval result.

    Returns:
        Unicode-preserving JSON text with sorted keys and no optional spaces, such as ``'{"chapter_id":"ch.00012","decision":"approved"}'``.

    Example:
        ``_json({"decision": "approved", "chapter_id": "ch.00012"})`` produces the same canonical text regardless of insertion order.
    """
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class EffectRecoveryRefused(RuntimeError):
    """Raised when recovery claims an execution it is not authorized to recover.

    The journal raises this when the row belongs to a different Run or is idempotent and therefore must be replayed. Missing rows use ``KeyError``; invalid state/version transitions use ``RevisionConflict``.

    Example:
        If ``exec-7`` belongs to ``run-8``, ``journal.recover_started("exec-7", run_id="run-9")`` raises this error without changing the row.
    """


class ToolEffectJournal:
    """Persist approval-gated Tool effect transitions in the host ControlDatabase.

    Connection-taking methods join a caller-owned transaction so a pending approval row can be published atomically with its checkpoint. Public transition methods open their own transaction and compare both expected state and version before writing.

    Example:
        For an approved chapter Tool call, ``journal.mark_started("exec-ch12-4")`` changes that record from ``AUTHORIZED`` to ``EXECUTION_STARTED`` before the handler runs.
    """

    def __init__(self, database: ControlDatabase, *, now: Callable[[], str] = utc_now) -> None:
        """Retain the ControlDatabase that owns effect journal rows.

        Args:
            database: Host database with the continuation schema, including ``tool_execution_journal``; construction does not initialize that schema.

        Returns:
            ``None``; later reads and state transitions use this database.

        Example:
            ``journal = ToolEffectJournal(session_store.database)`` shares persistence with the host session and continuation records.
        """
        self.database = database
        self._now = now

    def find_call(self, run_id: str, tool_call_id: str) -> ExecutionRecord | None:
        """Find the existing approval or ordinary marker for exactly one Run call."""
        with self.database.connect() as connection:
            rows = connection.execute("SELECT * FROM tool_execution_journal WHERE run_id=? AND tool_call_id=? ORDER BY rowid DESC",
                                      (run_id, tool_call_id)).fetchall()
        # Editing an approval retires its old FAILED marker while retaining the
        # provider call ID. Only the surviving lifecycle may authorize recovery.
        live = [row for row in rows if row["state"] != ExecutionState.FAILED.value]
        if len(live) > 1:
            raise EffectRecoveryRefused("ambiguous effect identity for Run tool call")
        selected = live or rows
        return execution_from_row(selected[0]) if selected else None

    def unfinished_in_session(self, session_id: str) -> tuple[ExecutionRecord, ...]:
        """Read started and uncertain effects for the exact Session, without changing them."""
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM tool_execution_journal WHERE session_id=? AND state IN (?, ?) ORDER BY rowid",
                (session_id, ExecutionState.EXECUTION_STARTED.value, ExecutionState.UNCERTAIN.value),
            ).fetchall()
        return tuple(execution_from_row(row) for row in rows)

    def begin_inline(self, *, execution_id: str, session_id: str, run_id: str,
                     tool_call_id: str, journal_seq: int, contract: Mapping[str, Any]) -> ExecutionRecord:
        """Insert an ordinary start marker against a committed batch, before effects.

        Duplicate identities must have identical ownership and effect metadata.
        The transaction owns both the anchor check and insert; no tool code runs
        inside it. Approval rows are updated separately and retain their anchors.
        """
        if journal_seq <= 0:
            raise ValueError("effect marker requires a committed journal sequence")
        with self.database.transaction() as connection:
            if not connection.execute("SELECT 1 FROM agent_batches WHERE run_id=? AND seq=?", (run_id, journal_seq)).fetchone():
                raise ValueError("effect marker journal anchor does not exist")
            old = connection.execute("SELECT * FROM tool_execution_journal WHERE execution_id=?", (execution_id,)).fetchone()
            if old is not None:
                record = execution_from_row(old)
                if (record.session_id, record.run_id, record.tool_call_id, record.outcome.get("effect_contract")) != (session_id, run_id, tool_call_id, contract):
                    raise RevisionConflict("effect execution identity has different content")
                return record
            now = self._now()
            connection.execute("INSERT INTO tool_execution_journal "
                "(execution_id,session_id,run_id,tool_call_id,state,idempotency,version,outcome_json,created_at,updated_at,journal_seq) "
                "VALUES (?,?,?,?,?,'non_idempotent',1,?,?,?,?)",
                (execution_id, session_id, run_id, tool_call_id, ExecutionState.EXECUTION_STARTED.value,
                 _json({"effect_contract": dict(contract)}), now, now, journal_seq))
        return self.get(execution_id)

    def attach_contract(self, execution: ExecutionRecord, contract: Mapping[str, Any]) -> ExecutionRecord:
        """Persist pre-effect verification metadata while preserving approval identity."""
        return self._transition(execution.execution_id, expected=execution.state, next_state=execution.state,
                                outcome={"effect_contract": dict(contract)})

    def mark_uncertain(self, execution: ExecutionRecord) -> ExecutionRecord:
        """Mark an ordinary or verified effect unknown, regardless of idempotency."""
        if execution.state is ExecutionState.UNCERTAIN:
            return execution
        return self._transition(execution.execution_id, expected=ExecutionState.EXECUTION_STARTED,
                                next_state=ExecutionState.UNCERTAIN,
                                outcome={"reason": "unverified_tool_effect", "agent_review": True})

    def prepare_conn(
        self,
        connection: sqlite3.Connection,
        *,
        execution_id: str,
        suspension_id: str,
        checkpoint_id: str,
        session_id: str,
        run_id: str,
        tool_call_id: str,
        idempotency: str,
    ) -> None:
        """Insert the initial approval-waiting row on a caller-owned connection.

        This method does not open, commit, or roll back a transaction. The caller can
        atomically store this row with the checkpoint and suspension that expose the
        pending Tool call.

        Args:
            connection: Open SQLite connection whose transaction owns the insert.
            execution_id: Stable prepared execution identity, e.g. ``"exec-ch12-4"``.
            suspension_id: Approval suspension identity, e.g. ``"susp-ch12-4"``.
            checkpoint_id: Checkpoint containing the prepared call, e.g. ``"cp-ch12-9"``.
            session_id: Owning host session, e.g. ``"session-novel-3"``.
            run_id: Agent Run that issued the Tool call, e.g. ``"run-ch12"``.
            tool_call_id: Model call ID within the Run, e.g. ``"call-4"``.
            idempotency: Effect replay policy stored with the row, such as ``"idempotent"`` or ``"non_idempotent"``.

        Returns:
            ``None`` after inserting a version-1 ``WAITING_APPROVAL`` row with an empty outcome mapping and timestamps.

        Example:
            In the transaction publishing ``susp-ch12-4``, ``journal.prepare_conn(connection, execution_id="exec-ch12-4", suspension_id="susp-ch12-4", checkpoint_id="cp-ch12-9", session_id="session-novel-3", run_id="run-ch12", tool_call_id="call-4", idempotency="non_idempotent")`` creates its matching journal row.
        """
        now = utc_now()
        connection.execute(
            """
            INSERT INTO tool_execution_journal(
                execution_id, suspension_id, checkpoint_id, session_id,
                run_id, tool_call_id, state, idempotency, version,
                outcome_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, '{}', ?, ?)
            """,
            (
                execution_id,
                suspension_id,
                checkpoint_id,
                session_id,
                run_id,
                tool_call_id,
                ExecutionState.WAITING_APPROVAL.value,
                idempotency,
                now,
                now,
            ),
        )

    def authorize_conn(
        self,
        connection: sqlite3.Connection,
        execution_id: str,
        *,
        approved: bool,
        decision: str,
    ) -> ExecutionRecord:
        """Record an approval decision and transition a pending execution on the caller's connection.

        Args:
            connection: Open connection whose transaction also owns approval publication.
            execution_id: Journal row to decide, e.g. ``"exec-ch12-4"``.
            approved: True moves to ``AUTHORIZED``; false moves to ``FAILED``.
            decision: Value stored at outcome key ``decision``, such as ``"approved"`` or ``"rejected"``.

        Returns:
            Updated ``ExecutionRecord`` in ``AUTHORIZED`` or ``FAILED`` with an incremented version and the decision merged into its outcome.

        Raises:
            KeyError: The execution ID is absent.
            RevisionConflict: The row is not ``WAITING_APPROVAL`` or its state/version compare-and-swap loses a race.

        Example:
            Within the approval transaction, ``journal.authorize_conn(connection, "exec-ch12-4", approved=True, decision="approved")`` returns its authorized record.
        """
        return self._transition_conn(
            connection,
            execution_id,
            expected=ExecutionState.WAITING_APPROVAL,
            next_state=(ExecutionState.AUTHORIZED if approved else ExecutionState.FAILED),
            outcome={"decision": decision},
        )

    def mark_started(self, execution_id: str) -> ExecutionRecord:
        """Move an approved effect to execution-started state in a journal-owned transaction.

        Args:
            execution_id: Approved execution to start, e.g. ``"exec-ch12-4"``.

        Returns:
            Updated ``ExecutionRecord`` in ``EXECUTION_STARTED`` with version incremented once.

        Raises:
            KeyError: The execution ID is absent.
            RevisionConflict: The row is not ``AUTHORIZED`` or its state/version compare-and-swap loses a race.

        Example:
            After approval, ``journal.mark_started("exec-ch12-4")`` returns the started record before the handler executes.
        """
        return self._transition(
            execution_id,
            expected=ExecutionState.AUTHORIZED,
            next_state=ExecutionState.EXECUTION_STARTED,
        )

    def mark_finished(
        self,
        execution_id: str,
        *,
        succeeded: bool,
        outcome: Mapping[str, Any] | None = None,
    ) -> ExecutionRecord:
        """Record a terminal result for an execution that has started.

        Args:
            execution_id: Running effect identity, e.g. ``"exec-ch12-4"``.
            succeeded: True selects ``SUCCEEDED``; false selects ``FAILED``.
            outcome: Optional fields merged over the stored outcome, such as ``{"chapter_id": "ch.00012", "written": True}``.

        Returns:
            Updated ``ExecutionRecord`` in the selected terminal state with one version increment and the merged outcome mapping.

        Raises:
            KeyError: The execution ID is absent.
            RevisionConflict: The row is not ``EXECUTION_STARTED`` or its state/version compare-and-swap loses a race.

        Example:
            ``journal.mark_finished("exec-ch12-4", succeeded=True, outcome={"chapter_id": "ch.00012", "written": True})`` returns a ``SUCCEEDED`` record carrying those fields.
        """
        return self._transition(
            execution_id,
            expected=ExecutionState.EXECUTION_STARTED,
            next_state=ExecutionState.SUCCEEDED if succeeded else ExecutionState.FAILED,
            outcome=outcome,
        )

    def reconcile(
        self,
        execution_id: str,
        *,
        effect_confirmed: bool | None,
        outcome: Mapping[str, Any] | None = None,
        expected_version: int | None = None,
    ) -> ExecutionRecord:
        """Resolve an uncertain effect after a probe or operator confirms its result.

        Args:
            execution_id: ``UNCERTAIN`` execution identity, e.g. ``"exec-ch12-4"``.
            effect_confirmed: True selects ``SUCCEEDED``, False selects ``FAILED``,
                and None retains ``UNCERTAIN`` while storing the human decision.
            outcome: Optional reconciliation evidence merged into the stored mapping, e.g. ``{"chapter_id": "ch.00012", "evidence": "workspace_receipt"}``.
            expected_version: Version observed before collecting the evidence.

        Returns:
            Updated ``ExecutionRecord`` with terminal state and incremented version.

        Raises:
            KeyError: The execution ID is absent.
            RevisionConflict: The row is not ``UNCERTAIN`` or its compare-and-swap loses a race.

        Example:
            ``journal.reconcile("exec-ch12-4", effect_confirmed=True, outcome={"chapter_id": "ch.00012", "evidence": "workspace_receipt"})`` returns ``SUCCEEDED`` after the write is confirmed.
        """
        next_state = {
            True: ExecutionState.SUCCEEDED,
            False: ExecutionState.FAILED,
            None: ExecutionState.UNCERTAIN,
        }[effect_confirmed]
        return self._transition(
            execution_id,
            expected=ExecutionState.UNCERTAIN,
            next_state=next_state,
            outcome=outcome,
            expected_version=expected_version,
        )

    def recover_started(self, execution_id: str, *, run_id: str) -> ExecutionRecord:
        """Mark one interrupted non-idempotent started effect uncertain during Run recovery.

        Recovery is restricted to this execution; it never sweeps other rows in the Run
        or session. In one database transaction it checks ownership and replay policy,
        then transitions ``EXECUTION_STARTED`` to ``UNCERTAIN``. An already-uncertain
        row is returned unchanged, so concurrent recovery does not bump its version.

        Args:
            execution_id: The one effect being resumed, e.g. ``"exec-ch12-4"``.
            run_id: Run being recovered; it must own the row, e.g. ``"run-ch12"``.

        Returns:
            The matching ``ExecutionRecord`` in ``UNCERTAIN``; an already-uncertain row retains its current version.

        Raises:
            KeyError: The execution ID is absent.
            EffectRecoveryRefused: The row belongs to another Run or is idempotent and should be replayed.
            RevisionConflict: The row has another state or the version race is lost.

        Example:
            ``journal.recover_started("exec-ch12-4", run_id="run-ch12")`` makes only this interrupted write uncertain; other journal rows remain untouched.
        """
        with self.database.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM tool_execution_journal WHERE execution_id = ?",
                (execution_id,),
            ).fetchone()
            if row is None:
                raise KeyError(execution_id)
            if str(row["run_id"]) != run_id:
                raise EffectRecoveryRefused(
                    f"execution {execution_id!r} belongs to Run {row['run_id']!r}, not {run_id!r}"
                )
            if str(row["idempotency"]) == "idempotent":
                raise EffectRecoveryRefused(
                    f"execution {execution_id!r} is idempotent; it is replayed, not recovered"
                )
            if str(row["state"]) == ExecutionState.UNCERTAIN.value:
                return execution_from_row(row)
            return self._transition_conn(
                connection,
                execution_id,
                expected=ExecutionState.EXECUTION_STARTED,
                next_state=ExecutionState.UNCERTAIN,
                outcome={"reason": "process_recovery_without_durable_result"},
            )

    def get(self, execution_id: str) -> ExecutionRecord:
        """Load one persisted execution record without changing its state.

        Args:
            execution_id: Journal identity to load, e.g. ``"exec-ch12-4"``.

        Returns:
            ``ExecutionRecord`` containing current state, version, replay policy, owner IDs, and decoded outcome mapping.

        Raises:
            KeyError: The execution ID is absent.

        Example:
            After ``journal.mark_started("exec-ch12-4")``, ``journal.get("exec-ch12-4").state`` is ``ExecutionState.EXECUTION_STARTED``.
        """
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT * FROM tool_execution_journal WHERE execution_id = ?",
                (execution_id,),
            ).fetchone()
        if row is None:
            raise KeyError(execution_id)
        return execution_from_row(row)

    def _transition(
        self,
        execution_id: str,
        *,
        expected: ExecutionState,
        next_state: ExecutionState,
        outcome: Mapping[str, Any] | None = None,
        expected_version: int | None = None,
    ) -> ExecutionRecord:
        """Apply an expected-state transition in a journal-owned database transaction.

        The update compares state and version, merges supplied outcome keys over the
        stored JSON object, and increments the version exactly once.

        Args:
            execution_id: Journal identity to update, e.g. ``"exec-ch12-4"``.
            expected: Required current state, e.g. ``ExecutionState.AUTHORIZED``.
            next_state: State to persist, e.g. ``ExecutionState.EXECUTION_STARTED``.
            outcome: Optional fields merged into the outcome object.
            expected_version: If supplied, reject evidence based on an older row.

        Returns:
            Updated ``ExecutionRecord`` containing the new state, incremented version, and merged outcome.

        Raises:
            KeyError: The execution ID is absent.
            RevisionConflict: The current state differs from ``expected`` or the compare-and-swap loses a version race.

        Example:
            ``journal._transition("exec-ch12-4", expected=ExecutionState.AUTHORIZED, next_state=ExecutionState.EXECUTION_STARTED)`` returns the incremented started record.
        """
        with self.database.transaction() as connection:
            return self._transition_conn(
                connection,
                execution_id,
                expected=expected,
                next_state=next_state,
                outcome=outcome,
                expected_version=expected_version,
            )

    @staticmethod
    def _transition_conn(
        connection: sqlite3.Connection,
        execution_id: str,
        *,
        expected: ExecutionState,
        next_state: ExecutionState,
        outcome: Mapping[str, Any] | None = None,
        expected_version: int | None = None,
    ) -> ExecutionRecord:
        """Apply an expected-state transition on a caller-owned connection.

        This helper does not begin or commit a transaction. Its conditional update
        compares state and version; supplied outcome fields overwrite matching keys in
        the existing JSON object.

        Args:
            connection: Open connection whose transaction owns this change.
            execution_id: Journal identity to update, e.g. ``"exec-ch12-4"``.
            expected: Required current state, e.g. ``ExecutionState.WAITING_APPROVAL``.
            next_state: State to persist, e.g. ``ExecutionState.AUTHORIZED``.
            outcome: Optional fields merged into the stored outcome, e.g. ``{"decision": "approved"}``.
            expected_version: If supplied, the snapshot version required before updating.

        Returns:
            Updated ``ExecutionRecord`` with next state, incremented version, and merged outcome.

        Raises:
            KeyError: The execution ID is absent.
            RevisionConflict: State does not equal ``expected`` or the compare-and-swap update affects no row.

        Example:
            During approval publication, ``ToolEffectJournal._transition_conn(connection, "exec-ch12-4", expected=ExecutionState.WAITING_APPROVAL, next_state=ExecutionState.AUTHORIZED, outcome={"decision": "approved"})`` returns the record while leaving commit ownership to the caller.
        """
        row = connection.execute(
            "SELECT * FROM tool_execution_journal WHERE execution_id = ?",
            (execution_id,),
        ).fetchone()
        if row is None:
            raise KeyError(execution_id)
        if str(row["state"]) != expected.value:
            raise RevisionConflict(
                f"execution {execution_id!r} is {row['state']}, expected {expected.value}"
            )
        if expected_version is not None and int(row["version"]) != expected_version:
            raise RevisionConflict("execution was updated after observation")
        now = utc_now()
        version = int(row["version"]) + 1
        merged = json.loads(row["outcome_json"] or "{}")
        merged.update(dict(outcome or {}))
        updated = connection.execute(
            """
            UPDATE tool_execution_journal
            SET state = ?, version = ?, outcome_json = ?, updated_at = ?
            WHERE execution_id = ? AND version = ? AND state = ?
            """,
            (
                next_state.value,
                version,
                _json(merged),
                now,
                execution_id,
                int(row["version"]),
                expected.value,
            ),
        )
        if updated.rowcount != 1:
            raise RevisionConflict("execution transition lost a version race")
        return ExecutionRecord(
            execution_id=execution_id,
            session_id=str(row["session_id"]),
            run_id=str(row["run_id"]),
            tool_call_id=str(row["tool_call_id"]),
            state=next_state,
            idempotency=str(row["idempotency"]),
            version=version,
            outcome=merged,
        )
