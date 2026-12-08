"""Author question projection over durable Wait and result rows."""

import json
import sqlite3
from contextlib import closing

from agent.user_question import USER_QUESTION_KIND
from control_plane.database import ControlDatabase
from durable_control.model.enums import WaitState
from main_agent.user_questions import AuthorQuestion


def read_author_questions(database: ControlDatabase, session_id: str) -> tuple[AuthorQuestion, ...]:
    """Return the session's current and historical questions in creation order."""
    with closing(database.connect()) as connection:
        rows = connection.execute(
            """
            SELECT w.condition_json, w.state, w.waiter_run_id, r.turn_id,
                   result.payload_json
            FROM durable_runs r
            JOIN durable_waits w ON w.waiter_run_id = r.run_id
            LEFT JOIN durable_results result ON result.result_ref = w.result_ref
            WHERE r.session_id = ? AND r.kind = 'MAIN_AGENT' AND w.kind = 'HUMAN'
              AND json_extract(w.condition_json, '$.kind') = ?
            ORDER BY w.created_at_us, w.waiter_run_id, w.generation
            """,
            (session_id, USER_QUESTION_KIND),
        ).fetchall()
    return tuple(_project_question(row) for row in rows)


def _project_question(row: sqlite3.Row) -> AuthorQuestion:
    condition = json.loads(row["condition_json"])
    state = WaitState(row["state"])
    answer = json.loads(row["payload_json"])["payload"]["answer"] if state is WaitState.RESOLVED else None
    return AuthorQuestion(
        question_id=condition["request_id"],
        run_id=row["waiter_run_id"],
        turn_id=row["turn_id"],
        question=condition["question"],
        options=tuple(condition["options"]),
        status="pending" if state is WaitState.OPEN else "answered" if state is WaitState.RESOLVED else "cancelled",
        answer=answer,
    )
