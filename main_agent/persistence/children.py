"""Application-owned child boundary queries and transactional wait observations."""

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from agent.run_state import content_digest, canonical_json
from durable_control.ports import LifecycleWaitAnswer, CheckpointPublicationDeferred


@dataclass(frozen=True)
class ChildrenState:
    """One connection's snapshot; pending questions take precedence over waiting."""

    children: tuple[str, ...]
    pending_decisions: bool
    pending_completions: bool

    @property
    def may_wait(self) -> bool:
        """Whether an internal wait is useful on precisely this snapshot."""
        return bool(self.children) and not self.pending_decisions and not self.pending_completions


def children_state(connection: sqlite3.Connection, run_id: str) -> ChildrenState:
    """Read direct same-session children and mail on the caller's transaction.

    Args:
        connection: Caller-owned snapshot; this function never commits or writes.
        run_id: Parent whose direct children and pending mail are inspected.

    Returns:
        Stable child ordering and flags that prevent an obsolete internal wait.

    Raises:
        sqlite3.Error: Required application/control tables cannot be read.
    """
    children = tuple(row[0] for row in connection.execute(
        "SELECT c.run_id FROM durable_runs c JOIN durable_runs p "
        "ON p.run_id=c.created_by_run_id WHERE p.run_id=? "
        "AND c.session_id=p.session_id AND c.stage<>'TERMINAL' ORDER BY c.run_id",
        (run_id,),
    ))
    questions = connection.execute(
        "SELECT 1 FROM agent_mailbox WHERE recipient_run_id=? "
        "AND kind='decision_request' AND state='PENDING' LIMIT 1", (run_id,)
    ).fetchone()
    completions = connection.execute(
        "SELECT 1 FROM durable_notifications WHERE recipient_run_id=? "
        "AND state='PENDING' LIMIT 1", (run_id,)
    ).fetchone()
    return ChildrenState(children, questions is not None, completions is not None)


def check_children_checkpoint(
    connection: sqlite3.Connection, run_id: str, payload: dict[str, Any],
) -> None:
    """Reject an obsolete internal suspension before publishing its staged batch.

    The caller owns the Worker-fenced suspension transaction. Raising the named
    deferral rolls back the entire command and lets the same Agent reach its
    next safe point. A changed active set must be checkpointed afresh as well.

    Args:
        connection: Original fenced suspension transaction, owned by the caller.
        run_id: Current Worker's parent Run identity.
        payload: Proposed checkpoint payload with a sorted children list.

    Returns:
        None when the proposed wait still matches this transaction's snapshot.

    Raises:
        CheckpointPublicationDeferred: Mail arrived or the active set changed.
        KeyError: The proposed checkpoint lacks its required children field.
        sqlite3.Error: The snapshot cannot be read.
    """
    state = children_state(connection, run_id)
    if not state.may_wait or list(state.children) != payload['children']:
        raise CheckpointPublicationDeferred('child boundary changed; return to the next safe point')


def settle_children(connection: sqlite3.Connection, answer: LifecycleWaitAnswer) -> None:
    """Answer only internal waits made actionable by terminal children or ask.

    Runs before the original transaction commits: terminal publication including
    notification, or ask publication including its Wait, rolls back with this
    answer if any write fails. Ordinary messages and other waits do not qualify.
    No Run is claimed or Worker started here.

    Args:
        connection: Original caller-owned transaction; never committed here.
        answer: Existing settle_wait participant using that same connection.

    Returns:
        None after answering at most one signal per open internal wait.

    Raises:
        sqlite3.Error: A query or answer write fails; the caller must roll back.
        ValueError: A persisted wait condition is invalid JSON.
    """
    if connection.execute("SELECT 1 FROM sqlite_master WHERE name='agent_mailbox'").fetchone() is None:
        return
    waits = connection.execute(
        "SELECT w.* FROM durable_waits w JOIN durable_runs r "
        "ON r.run_id=w.waiter_run_id "
        "WHERE w.state='OPEN' AND w.kind='EXTERNAL' AND w.generation=r.wait_generation "
        "AND r.stage='WAITING' "
        "AND json_extract(w.condition_json,'$.kind')='children_active'"
    ).fetchall()
    for wait in waits:
        condition = json.loads(wait['condition_json'])
        for child in condition['children']:
            signal = _child_signal(connection, wait['waiter_run_id'], child)
            if signal is None:
                continue
            identity, now_us = signal
            answer_id = 'children:' + content_digest([wait['wait_id'], identity])
            answer(
                wait['wait_id'], answer_id,
                canonical_json({'decision': 'respond', 'payload': {}}), now_us,
            )
            break


def _child_signal(
    connection: sqlite3.Connection, parent: str, child: str,
) -> tuple[str, int] | None:
    """Read one eligible signal without mutating the caller-owned transaction.

    Args:
        connection: Same snapshot as the open parent wait.
        parent: Expected creator and recipient of the signal.
        child: Direct same-session child named by that wait.

    Returns:
        Stable identity and event timestamp, or None for a non-actionable child.

    Raises:
        sqlite3.Error: A required persisted relation cannot be read.
    """
    row = connection.execute(
        "SELECT c.stage,c.terminal_at_us,c.version FROM durable_runs c "
        "JOIN durable_runs p ON p.run_id=c.created_by_run_id "
        "WHERE c.run_id=? AND p.run_id=? AND c.session_id=p.session_id",
        (child, parent),
    ).fetchone()
    if row is None:
        return None
    if row['stage'] == 'TERMINAL':
        return f'{child}:terminal:{row["version"]}', row['terminal_at_us']
    request = connection.execute(
        "SELECT message_id,created_at_us FROM agent_mailbox WHERE sender_run_id=? "
        "AND recipient_run_id=? AND kind='decision_request' "
        "AND state='PENDING' ORDER BY message_id LIMIT 1", (child, parent),
    ).fetchone()
    return (request['message_id'], request['created_at_us']) if request else None
