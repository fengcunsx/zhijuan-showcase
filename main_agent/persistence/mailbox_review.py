"""Review authorization on the mailbox command's caller-owned SQL transaction."""
from dataclasses import dataclass
import json
from agent.decision_requests import CHAPTER_REVIEW_RETURN_LIMIT
import sqlite3
from typing import Any
from agent.subagents.review import ReviewCandidate


@dataclass(frozen=True)
class ReviewAnswer:
    """Host-derived evidence used before answering the original wait.

    Args:
        refusal: Actionable refusal text, or None when authorized.
        user_words: Verbatim reason from the exact user decision event.
        source: Trusted decision provenance, never supplied by model arguments.

    Returns:
        Immutable authorization result; no request has been consumed yet.

    Raises:
        None at construction.

    Transactions:
        In-memory evidence only; the caller owns the later atomic answer.
    """
    refusal: str | None = None
    user_words: str = ''
    source: str = 'main_agent'


def task_review_returns(connection: sqlite3.Connection, session: str, task: str, revision: int) -> tuple[str, ...]:
    """Read parent return reasons across executor replacements in one user round.

    Args:
        connection: Caller-owned application read snapshot.
        session: Owning session ID.
        task: Draft Task ID, independent of the executor Run.
        revision: User revision number.

    Returns:
        Ordered MainAgent return reasons, excluding user decisions and close.

    Raises:
        ValueError: Persisted mailbox evidence is malformed.
        sqlite3.DatabaseError: The read cannot be completed.

    Transactions:
        Read-only participant; never opens, commits or rolls back a transaction.
    """
    rows = connection.execute("SELECT body_json FROM agent_mailbox WHERE session_id=? AND kind='decision_request' AND json_extract(body_json,'$.request.context.chapter_review.task_id')=? ORDER BY rowid", (session, task))
    reasons = []
    for row in rows:
        body = json.loads(row[0])
        review, answer = body['request']['context']['chapter_review'], body.get('answer', {})
        if review['revision_count'] == revision and answer.get('decision') == 'revise' and answer.get('review_source') == 'main_agent':
            reasons.append(str(answer.get('message', '')))
    return tuple(reasons)


def review_history(connection: sqlite3.Connection, run_id: str, revision: int) -> dict[str, Any]:
    """Read committed decisions without spending a budget or advancing a Run.

    Args:
        connection: Existing fenced caller transaction.
        run_id: Executor whose review requests are counted.
        revision: Current user revision number, independent of parent returns.

    Returns:
        Per-round parent return count and whether a prior revise allows resubmission.

    Raises:
        ValueError: Persisted review data is malformed.

    Transactions:
        Read-only participant; caller owns commit/rollback.
    """
    returned, may_resubmit, reasons = 0, False, []
    for row in connection.execute("""SELECT m.body_json FROM agent_mailbox m
        JOIN durable_waits w ON w.wait_id=json_extract(m.body_json,'$.wait_id')
        WHERE m.sender_run_id=? AND m.kind='decision_request' ORDER BY w.generation,m.message_id""", (run_id,)):
        body = json.loads(row[0])
        review = body['request'].get('context', {}).get('chapter_review')
        if not review:
            continue
        answer = body.get('answer', {})
        may_resubmit = answer.get('decision') == 'revise'
        if review['revision_count'] == revision and answer.get('decision') == 'revise' and answer.get('review_source') == 'main_agent':
            returned += 1
            reasons.append(str(answer.get("message", "")))
    run = connection.execute('SELECT session_id,task_id FROM durable_runs WHERE run_id=?', (run_id,)).fetchone()
    if run is not None and run[1]:
        reasons = list(task_review_returns(connection, run[0], run[1], revision))
        returned = len(reasons)
    return {'main_agent_returns': returned, 'main_agent_reasons': reasons, 'may_resubmit': may_resubmit}


def authorize_review_reply(connection: sqlite3.Connection, row, body: dict, decision: str, *, host: bool = False) -> ReviewAnswer:
    """Authorize a review decision against exact trusted user approval events.

    Args:
        connection: Caller-owned fenced transaction used for mailbox/wait writes.
        row: Pending persisted decision request row.
        body: Its decoded host request, never model-supplied authority.
        decision: Requested allowed decision.
        host: True only from the separate unexposed host cancellation entry.

    Returns:
        Refusal guidance, or the exact user words and decision provenance.

    Raises:
        ValueError: Persisted authority/evidence is malformed.

    Transactions:
        Reads the same snapshot before the caller atomically answers the wait.
    """
    review = body['request'].get('context', {}).get('chapter_review')
    if review is None:
        return ReviewAnswer()
    if decision == 'close':
        if host or review['review_authority'] == 'main_agent':
            return ReviewAnswer(source='host' if host else 'main_agent')
        return ReviewAnswer('此审阅需要用户决定；close 只能由 chapter.draft.restart 或取消任务的宿主入口发出。请等待用户，或用 revise 转述已记录的拒绝。')
    if review['review_authority'] == 'main_agent':
        return ReviewAnswer()
    if review['review_authority'] != 'user':
        raise ValueError('unknown review authority')
    return _authorize_user_review(connection, row, review, decision)


def _authorize_user_review(connection, row, review: ReviewCandidate, decision):
    requested, decided = _user_decision(connection, row['session_id'], review)
    digest = review['candidate_digest'][:12]
    if decision == 'approve':
        if decided is not None and decided['approved'] is True:
            return ReviewAnswer(user_words=str(decided.get('reason', '')), source='user')
        action = '用户的决定是拒绝，请用 revise 并附上理解。' if decided else '请先用 task.request_approval 请用户审阅，取得确切批准后再用 approve。'
        return ReviewAnswer(f"{row['message_id']} 需要用户批准，但候选 {digest} 没有用户批准记录；" + action)
    if decided is not None:
        if decided['approved'] is False:
            return ReviewAnswer(user_words=str(decided.get('reason', '')), source='user')
        return ReviewAnswer(f'候选 {digest} 已被用户批准，请用 approve 转述；不能改成 revise。')
    if requested:
        return ReviewAnswer(f'候选 {digest} 已请用户审阅；MainAgent 不能再打回，请等待用户决定后转述。')
    count = review_history(connection, row['sender_run_id'], review['revision_count'])['main_agent_returns']
    if count >= CHAPTER_REVIEW_RETURN_LIMIT:
        return ReviewAnswer('本修改轮 MainAgent 已打回两次；请用 task.request_approval 请用户审阅，不能继续自行打回。')
    return ReviewAnswer()


def _user_decision(connection, session, review: ReviewCandidate):
    approvals, decisions = set(), {}
    for row in connection.execute("SELECT event_type,payload_json FROM session_events WHERE session_id=? AND event_type IN ('ApprovalRequested','ApprovalDecided') ORDER BY revision", (session,)):
        payload = json.loads(row[1])
        if row[0] == 'ApprovalRequested':
            identity = payload.get('identity', {})
            if (payload.get('kind') == 'acceptance' and payload.get('task_id') == review['task_id']
                    and identity.get('capability_id') == 'task.accept' and identity.get('subject_digest') == review['candidate_digest']):
                approvals.add(payload['approval_id'])
        elif payload.get('approval_id') in approvals:
            decisions[payload['approval_id']] = payload
    return bool(approvals), next(reversed(decisions.values()), None)
