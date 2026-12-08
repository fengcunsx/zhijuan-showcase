"""Persistence-owned row decoders for Tool-effect records."""

from __future__ import annotations

import json
import sqlite3

from main_agent.continuation_models import ExecutionRecord, ExecutionState


def execution_from_row(row: sqlite3.Row) -> ExecutionRecord:
    """Decode a persisted Tool-effect row into its typed journal record.

    Args:
        row: Row selected from ``tool_execution_journal``. It must contain the
            execution, session, Run, Tool-call, state, idempotency, version, and
            outcome columns; for example, the row for chapter write
            ``exec-ch12-4`` after approval.

    Returns:
        ``ExecutionRecord`` with IDs and enum state decoded from the row,
        ``version`` converted to ``int``, and ``outcome_json`` parsed to a
        mapping. A missing/invalid column, invalid state, or malformed outcome
        JSON propagates its ``sqlite3``/``KeyError``/``ValueError`` decoding
        error; this mapper does not repair corrupt rows.

    Example:
        After ``ToolEffectJournal.get("exec-ch12-4")`` selects the approved
        chapter-write row, this mapper returns an ``ExecutionRecord`` whose
        ``execution_id`` is ``"exec-ch12-4"``, ``state`` is
        ``ExecutionState.AUTHORIZED``, and ``outcome`` contains the approval
        decision.
    """
    return ExecutionRecord(
        execution_id=str(row["execution_id"]),
        session_id=str(row["session_id"]),
        run_id=str(row["run_id"]),
        tool_call_id=str(row["tool_call_id"]),
        state=ExecutionState(str(row["state"])),
        idempotency=str(row["idempotency"]),
        version=int(row["version"]),
        outcome=json.loads(row["outcome_json"] or "{}"),
    )
