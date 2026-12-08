"""Read journal references on the caller's SQLite snapshot; no effects or writes."""

import json
import sqlite3
from typing import Any, Mapping

from agent.journal_checkpoint import is_journal_checkpoint
from agent.run_state import RunCheckpoint


def materialize_checkpoint(connection: sqlite3.Connection, value: Mapping[str, Any]) -> RunCheckpoint:
    """Rebuild a suspended RunCheckpoint, retaining legacy embedded compatibility.

    Raises:
        ValueError: A batch is absent, noncontiguous, not a suspension, or its
            materialized digest/identity differs from the immutable reference.
        KeyError: Required checkpoint fields or referenced content are absent.

    The connection belongs to the caller. No model, tool, sync, compression or
    rebuild executes, and batches after the referenced sequence are ignored.
    """
    if not is_journal_checkpoint(value):
        return RunCheckpoint.from_dict(value)
    run_id, seq = str(value["run_id"]), int(value["seq"])
    rows = _suspension_batches(connection, run_id, seq)
    records = _records(connection, run_id)
    return _checkpoint(value, json.loads(rows[-1][2]), _layout(rows), records)


def _suspension_batches(connection: sqlite3.Connection, run_id: str, seq: int) -> list:
    rows = connection.execute(
        "SELECT seq, layout_json, state_json, next_step_json FROM agent_batches "
        "WHERE run_id=? AND seq<=? ORDER BY seq", (run_id, seq)).fetchall()
    if seq <= 0 or len(rows) != seq or any(row[0] != index for index, row in enumerate(rows, 1)):
        raise ValueError("journal checkpoint batches are missing")
    if json.loads(rows[-1][3])["action"] != "suspend":
        raise ValueError("journal reference is not a suspension")
    return rows


def _layout(rows: list) -> list[str]:
    layout: list[str] = []
    for row in rows:
        for operation in json.loads(row[1]):
            if operation["op"] == "append":
                layout.extend(operation["ids"])
            elif operation["op"] in {"replace", "clear"}:
                layout = list(operation["ids"])
            else:
                raise ValueError("unknown journal layout operation")
    return layout


def _records(connection: sqlite3.Connection, run_id: str) -> dict:
    return {row[0]: (row[1], bool(row[2]), json.loads(row[3])) for row in connection.execute(
        "SELECT record_id, kind, pinned, body_json FROM agent_records WHERE run_id=?", (run_id,))}


def _checkpoint(reference: Mapping[str, Any], state: dict[str, Any], layout: list[str], records: dict) -> RunCheckpoint:
    def body(identifier):
        return records[identifier][2]

    raw = {key: state[key] for key in (
        "run_id", "root_run_id", "parent_run_id", "agent_id", "invocation", "iteration", "phase",
        "tool_view_id", "current_tool_call", "remaining_tool_calls", "domain_state", "usage",
        "model_calls", "truncation_retries", "suspension", "version", "schema_version", "checkpoint_id", "progress_guard")}
    raw["conversation"] = [{"kind": records[key][0], "pinned": records[key][1], "message": body(key)} for key in layout]
    raw["context"] = dict(state["context"])
    raw["context"]["summary"] = body(raw["context"].pop("summary_record_id"))
    raw["model_turns"] = [body(key) for key in state["model_turns"]]
    raw["tool_calls"] = [body(key) for key in state["tool_calls"]]
    runtime = {"pending_tool_calls": state["pending_tool_calls"], "submission_result": state["submission_result"]}
    for key in ("hard_check_rejections", "hard_check_evidence"):
        if key in state:
            runtime[key] = state[key]
    if "process_handles" in state:
        runtime["process_handles"] = state["process_handles"]
    for key in ("after_tool_pending", "approval_resolution"):
        if key in state:
            runtime[key] = state[key]
    if "tool_projection" in state:
        owned = state["tool_projection"]
        owned["projection"]["messages"] = [body(key) for key in owned["projection"]["messages"]]
        runtime["tool_projection"] = owned
    raw["runtime_state"] = runtime
    checkpoint = RunCheckpoint.from_dict(raw)
    materialized = checkpoint.to_dict()
    for key in ("run_id", "checkpoint_id", "version", "suspension", "current_tool_call", "remaining_tool_calls", "digest"):
        if materialized[key] != reference[key]:
            raise ValueError("journal checkpoint reference mismatch")
    return checkpoint


def materialize_recovery(connection: sqlite3.Connection, run_id: str):
    """Resolve latest contiguous batches without inventing a suspended checkpoint.

    The caller owns the read snapshot. Every referenced record is hash-checked;
    missing, corrupt or unsupported state raises before any model/tool effect.
    """
    from agent.recovery import RecoverySnapshot
    from agent.run_state import content_digest
    rows = connection.execute("SELECT seq,layout_json,state_json,next_step_json FROM agent_batches WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
    if not rows or any(row[0] != index for index, row in enumerate(rows, 1)):
        raise ValueError("journal recovery batches are missing")
    state = json.loads(rows[-1][2])
    if "state_digest" in state and content_digest({key: value for key, value in state.items() if key != "state_digest"}) != state["state_digest"]:
        raise ValueError("corrupt journal state digest")
    if state["run_id"] != run_id:
        raise ValueError("journal state belongs to another Run")
    records = _records(connection, run_id)
    def body(identifier):
        kind, pinned, value = records[identifier]
        if content_digest({"kind": kind, "pinned": pinned, "body": value}) != identifier:
            raise ValueError("corrupt journal record")
        return value
    state["conversation"] = tuple({"kind": records[key][0], "pinned": records[key][1], "message": body(key)} for key in _layout(rows))
    state["context"]["summary"] = body(state["context"].pop("summary_record_id"))
    for key in ("model_turns", "tool_calls"):
        state[key] = tuple(body(identifier) for identifier in state[key])
    runtime = {"pending_tool_calls": state["pending_tool_calls"], "submission_result": state["submission_result"]}
    for key in ("hard_check_rejections", "hard_check_evidence"):
        if key in state:
            runtime[key] = state[key]
    if "tool_projection" in state:
        projection = state["tool_projection"]
        projection["projection"]["messages"] = [body(key) for key in projection["projection"]["messages"]]
        runtime["tool_projection"] = projection
    runtime["process_handles"] = state.get("process_handles", [])
    runtime["terminal_result"] = state.get("terminal_result")
    runtime["after_tool_pending"] = state.get("after_tool_pending", False)
    runtime["approval_resolution"] = state.get("approval_resolution", False)
    state["runtime_state"] = runtime
    return RecoverySnapshot.from_state(state, json.loads(rows[-1][3]), rows[-1][0])
