"""Application mailbox write sets enlisted in a fenced Worker transaction."""

import json
import sqlite3
from typing import Any

from agent.mailbox import MailboxRequest, mail_identity
from agent.subagents.review import ReviewCandidate
from agent.run_state import RunCheckpoint, canonical_json, content_digest
from durable_control.ports import MailboxWaitAnswer

from main_agent.persistence.journal_checkpoint import materialize_checkpoint
from dataclasses import asdict
from main_agent.persistence.children import children_state
from main_agent.persistence.mailbox_review import authorize_review_reply, review_history

LEGACY_GUIDANCE = '这个等待不是由 agent.ask 发起的，请由用户在宿主恢复或审批入口处理；agent.send 只发通知，不回答等待。'


def install_mailbox_lifecycle(connection: sqlite3.Connection) -> None:
    """Install application-owned observers without altering durable tables.

    Args:
        connection: Caller transaction with application and durable tables.

    Returns:
        None; observers preserve pending reviews across TaskAccepted only.

    Raises:
        sqlite3.DatabaseError: Trigger installation cannot be persisted.

    Transactions:
        Caller owns the transaction, including replacement of the application
        task observer. This function never commits or opens a connection.

    Application mail retirement joins every Run cancellation/terminal transaction,
    including engine-originated closure. It never changes durable state. Legacy
    application-only databases defer installation until the journal is composed.
    """
    if connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='durable_runs'").fetchone() is None:
        return
    connection.execute("""CREATE TRIGGER IF NOT EXISTS app_mailbox_run_closed
        AFTER UPDATE OF stage ON durable_runs WHEN NEW.stage IN ('CANCELLING','TERMINAL')
        BEGIN
          UPDATE agent_mailbox SET state='WITHDRAWN',reason='requester cancelled or closed'
            WHERE sender_run_id=NEW.run_id AND kind='decision_request' AND state='PENDING';
          UPDATE agent_mailbox SET state='UNDELIVERED',reason='recipient ended before receiving'
            WHERE recipient_run_id=NEW.run_id AND kind='message' AND state='PENDING';
        END""")
    connection.execute('DROP TRIGGER IF EXISTS app_mailbox_task_closed')
    connection.execute("""CREATE TRIGGER app_mailbox_task_closed
        AFTER INSERT ON session_events WHEN NEW.event_type IN ('TaskCancelled','TaskAccepted','TaskFailed')
        BEGIN
          UPDATE agent_mailbox SET state='WITHDRAWN',reason='task cancelled or closed'
            WHERE kind='decision_request' AND state='PENDING'
              AND (NEW.event_type!='TaskAccepted' OR json_extract(body_json,'$.request.context.chapter_review') IS NULL)
              AND sender_run_id IN
              (SELECT run_id FROM durable_runs WHERE session_id=NEW.session_id AND task_id=NEW.task_id);
        END""")


def maintain_mailbox(connection: sqlite3.Connection, run_id: str) -> None:
    """Retire mail for closed recipients and requests for cancelled/closed senders.

    Caller owns the transaction. The predicates are monotone and idempotent;
    no notification is consumed and no wait is answered here.
    """
    connection.execute("""UPDATE agent_mailbox SET state='UNDELIVERED',reason='recipient ended before receiving'
        WHERE (sender_run_id=? OR recipient_run_id=?) AND kind='message' AND state='PENDING' AND recipient_run_id IN
        (SELECT run_id FROM durable_runs WHERE stage IN ('TERMINAL','CANCELLING'))""", (run_id, run_id))
    connection.execute("""UPDATE agent_mailbox SET state='WITHDRAWN',reason='requester cancelled or closed'
        WHERE (sender_run_id=? OR recipient_run_id=?) AND kind='decision_request' AND state='PENDING' AND sender_run_id IN
        (SELECT run_id FROM durable_runs WHERE stage IN ('TERMINAL','CANCELLING'))""", (run_id, run_id))
    connection.execute("""UPDATE agent_mailbox SET state='WITHDRAWN',reason='decision wait already closed'
        WHERE (sender_run_id=? OR recipient_run_id=?) AND kind='decision_request' AND state='PENDING' AND NOT EXISTS
        (SELECT 1 FROM durable_waits w JOIN durable_runs r ON r.run_id=w.waiter_run_id
         WHERE w.wait_id=json_extract(agent_mailbox.body_json,'$.wait_id')
         AND w.waiter_run_id=agent_mailbox.sender_run_id AND w.state='OPEN'
         AND w.generation=r.wait_generation)""", (run_id, run_id))


def mailbox_command(connection: sqlite3.Connection, *, run_id: str, command_json: str,
                    now_us: int, answer: MailboxWaitAnswer) -> str:
    """Validate an application operation and apply its write set without commit.

    Args:
        connection: Existing transaction under the calling Worker's fence.
        run_id: Current authorized caller, supplied by the Worker port.
        command_json: Typed mailbox operation and model-validated arguments.
        now_us: Injected transaction timestamp.
        answer: Existing durable wait-answer participant on this connection.

    Returns:
        JSON receipt/query data, or actionable expected refusal without effects.

    Raises:
        ValueError: Command shape or stored identity/content is incompatible.
        sqlite3.DatabaseError: A storage write/read fails.

    Transactions:
        Caller owns commit/rollback of mailbox and wait changes together.

    Expected model refusals are explicit result data, so ToolEffectControl can
    persist a definite no-effect receipt rather than inventing uncertainty.
    Unexpected storage/answer exceptions propagate and roll back the transaction.
    """
    command: MailboxRequest = json.loads(command_json)
    operation = command['operation']
    if operation != 'verify':
        install_mailbox_lifecycle(connection)
        maintain_mailbox(connection, run_id)
    if operation == 'sync_inbox':
        pending = _pending(connection, run_id)
        if any(item.get("context", {}).get("chapter_review") for item in pending):
            _relay_accepted_reviews(connection, run_id, now_us, answer, pending)
            pending = _pending(connection, run_id)
        return canonical_json(pending)
    if operation == 'status':
        return canonical_json(_pending(connection, run_id))
    if operation == 'children_status':
        return canonical_json(asdict(children_state(connection, run_id)))
    if operation == 'review_status':
        return canonical_json(review_history(connection, run_id, int(command.get('arguments', {}).get('revision', 0))))
    if operation == 'check_ask':
        sender = _run(connection, run_id)
        parent = _run(connection, sender['created_by_run_id']) if sender else None
        valid = (sender is not None and sender['kind'] == 'SUBAGENT' and parent is not None
                 and parent['kind'] in ('MAIN_AGENT', 'SUBAGENT')
                 and parent['session_id'] == sender['session_id'] and parent['stage'] not in ('TERMINAL', 'CANCELLING', 'FINALIZING')
                 and not _task_closed(connection, sender))
        return canonical_json({'accepted': bool(valid), 'message': '' if valid else 'agent.ask 只能由有活动父任务的子任务调用；无父任务时请交给宿主用户处理。'})
    if operation == 'restart_close':
        return _restart_close(connection, run_id, command, now_us, answer)
    if operation == 'verify':
        return canonical_json(_verified(connection, run_id, command))
    if operation not in {'send', 'reply'}:
        raise ValueError('unsupported mailbox operation')
    call_id = str(command.get('call_id', ''))
    if not call_id:
        raise ValueError('mailbox requires a host ToolCall identity')
    arguments = command.get('arguments', {})
    result = (_send(connection, run_id, call_id, arguments, now_us) if operation == 'send'
              else _reply(connection, run_id, call_id, arguments, now_us, answer))
    return canonical_json(result)


def _relay_accepted_reviews(connection, run_id, now_us, answer, pending):
    """Relay only accepted exact user reviews inside the parent's fenced transaction.

    The request was bound to a submitted candidate when its wait was created.
    Check the latest submitted digest and TaskAccepted again. _reply verifies
    the user decision, owner, wait generation and request before consuming it.
    Replaying the sync after a crash skips already consumed requests.
    """
    for request in pending:
        review = request.get("context", {}).get("chapter_review")
        if not review or review.get("review_authority") != "user":
            continue
        child = _run(connection, request["sender_run_id"])
        if not child or child["task_id"] != review["task_id"]:
            continue
        events = connection.execute(
            "SELECT event_type, payload_json FROM session_events WHERE session_id=? AND task_id=? "
            "AND event_type IN ('TaskAccepted','TaskCandidateSubmitted','TaskFailed','TaskCancelled') "
            "ORDER BY revision DESC LIMIT 2", (child["session_id"], child["task_id"])).fetchall()
        if len(events) != 2 or events[0][0] != "TaskAccepted" or events[1][0] != "TaskCandidateSubmitted":
            continue
        if json.loads(events[1][1]).get("candidate_digest") != review["candidate_digest"]:
            continue
        identity = request["request_id"]
        _reply(connection, run_id, "host-approval:" + identity,
               {"request_id": identity, "decision": "approve", "message": "作者已批准这份候选稿。"},
               now_us, answer)


def _restart_close(connection, run_id, command, now_us, answer):
    """Authorize a host replacement before atomically withdrawing the old review."""
    arguments = command.get('arguments', {})
    rows = connection.execute("SELECT * FROM agent_mailbox WHERE recipient_run_id=? AND sender_run_id=? AND kind='decision_request'", (run_id, arguments['agent_run_id'])).fetchall()
    for row in reversed(rows):
        body = json.loads(row['body_json'])
        review = body['request'].get('context', {}).get('chapter_review')
        if not review or review['task_id'] != arguments['task_id']:
            continue
        if body.get('answer', {}).get('decision') == 'close':
            return canonical_json(body['answer']['receipt'])
        authorization = authorize_review_reply(connection, row, body, 'revise')
        if authorization.refusal or authorization.source != 'user':
            return canonical_json(_refused('Restart requires the exact recorded user rejection. Request review first, then relay revise or request chapter.draft.restart.'))
        return canonical_json(close_review(connection, parent_run_id=run_id, call_id=str(command.get('call_id', '')),
            request_id=row['message_id'], reason=authorization.user_words, now_us=now_us, answer=answer))
    return canonical_json(_refused('No pending executor review exists; inspect the old executor status before restarting.'))


def _run(connection, run_id):
    return connection.execute('SELECT * FROM durable_runs WHERE run_id=?', (run_id,)).fetchone()


def close_review(connection: sqlite3.Connection, *, parent_run_id: str, call_id: str,
                 request_id: str, reason: str, now_us: int, answer: MailboxWaitAnswer) -> dict:
    """Withdraw an executor review from a trusted host cancellation/restart entry.

    Args:
        connection: Caller-owned transaction enclosing the host action.
        parent_run_id: Original recipient; not a replacement MainAgent Run.
        call_id: Stable host action identity for idempotent replay.
        request_id: Exact pending host review request.
        reason: Host-recorded cancellation/restart reason.
        now_us: Injected transaction timestamp.
        answer: Existing durable wait participant, never a Worker launcher.

    Returns:
        Existing reply receipt or actionable refusal; accepted close is WITHDRAWN.

    Raises:
        Exception: Storage or wait-answer errors roll back with the caller.

    Transactions:
        No commit. The caller atomically withdraws the request and answers its wait.
        This entry is not exposed as a model mailbox operation.
    """
    row = connection.execute('SELECT body_json FROM agent_mailbox WHERE message_id=?', (request_id,)).fetchone()
    if row is None or not json.loads(row[0])['request'].get('context', {}).get('chapter_review'):
        return _refused('找不到宿主章节审阅请求；请核对原 request_id。')
    return _reply(connection, parent_run_id, call_id, {'request_id': request_id, 'decision': 'close', 'message': reason},
                  now_us, answer, host=True)


def _refused(message):
    return {'accepted': False, 'message': message}


def _task_closed(connection, run):
    return connection.execute("SELECT 1 FROM session_events WHERE session_id=? AND task_id=? AND event_type IN ('TaskCancelled','TaskAccepted','TaskFailed') LIMIT 1",
        (run['session_id'], run['task_id'])).fetchone() is not None


def _pending(connection, run_id):
    return [{'request_id': row['message_id'], 'sender_run_id': row['sender_run_id'],
             **json.loads(row['body_json'])['request']} for row in connection.execute(
        "SELECT * FROM agent_mailbox WHERE recipient_run_id=? AND kind='decision_request' AND state='PENDING' ORDER BY created_at_us,message_id", (run_id,))]


def _send(connection, run_id, call_id, arguments, now_us):
    sender, target = _run(connection, run_id), _run(connection, arguments['target'])
    if (sender is None or target is None or sender['kind'] not in ('MAIN_AGENT', 'SUBAGENT')
        or target['kind'] not in ('MAIN_AGENT', 'SUBAGENT') or sender['session_id'] != target['session_id']) or not (
        target['created_by_run_id'] == run_id or sender['created_by_run_id'] == target['run_id']):
        return _refused('agent.send 只允许同会话的直接父子通信；请使用自己的父任务或亲自创建的子 Run 编号。')
    message = arguments['message']
    if not isinstance(message, str) or not message.strip() or len(message) > 20000:
        return _refused('message 必须是 1 到 20000 字符的非空通知。')
    identity = mail_identity(run_id, call_id)
    existing = connection.execute('SELECT * FROM agent_mailbox WHERE message_id=?', (identity,)).fetchone()
    body = {'version': 1, 'message': message}
    if existing is not None:
        saved = json.loads(existing['body_json'])
        if existing['recipient_run_id'] != target['run_id'] or saved['message'] != message:
            raise ValueError('mail identity reused with different content')
        return saved['receipt']
    if target['stage'] in ('TERMINAL', 'CANCELLING'):
        return {'accepted': False, 'status': 'undelivered', 'message': '对方已结束或正在取消，信未送达；需要继续工作请重新派发。'}
    if _legacy_wait(connection, target):
        return _refused(LEGACY_GUIDANCE)
    receipt = {'accepted': True, 'status': 'queued', 'message_id': identity, 'target': target['run_id']}
    body['receipt'] = receipt
    connection.execute("INSERT INTO agent_mailbox(message_id,session_id,sender_run_id,recipient_run_id,kind,body_json,created_at_us) VALUES (?,?,?,?,'message',?,?)",
        (identity, sender['session_id'], run_id, target['run_id'], canonical_json(body), now_us))
    return receipt


def _legacy_wait(connection, run):
    if run['stage'] != 'WAITING' or not run['checkpoint_ref']:
        return False
    row = connection.execute('SELECT checkpoint_json FROM agent_run_checkpoints WHERE run_id=? ORDER BY version DESC LIMIT 1', (run['run_id'],)).fetchone()
    if row is None:
        return False
    checkpoint = materialize_checkpoint(connection, json.loads(row[0]))
    return checkpoint.suspension.kind not in {'agent_decision', 'tool_execution', 'children_active'} and 'respond' in checkpoint.suspension.allowed_decisions


def _reply(connection, run_id, call_id, arguments, now_us, answer, *, host=False):
    row = connection.execute("SELECT * FROM agent_mailbox WHERE message_id=? AND kind='decision_request'", (arguments['request_id'],)).fetchone()
    if row is None:
        return _refused('找不到真实的 decision_request。请从 <pending_decisions> 复制 request_id；' + LEGACY_GUIDANCE)
    if row['recipient_run_id'] != run_id:
        return _refused('此请求不属于当前父任务；只能回答自己的 pending_decisions。')
    body = json.loads(row['body_json'])
    answer_id = mail_identity(run_id, call_id)
    previous = body.get('answer')
    if previous and previous['answer_id'] == answer_id:
        if previous['decision'] != arguments['decision'] or previous['message'] != arguments['message']:
            raise ValueError('reply identity reused with different answer')
        return previous['receipt']
    if row['state'] != 'PENDING':
        return _refused('请求已被回答或撤回；请读取最新 pending_decisions，不要重复回答。')
    requester, parent = _run(connection, row['sender_run_id']), _run(connection, run_id)
    if requester is None or parent is None or requester['created_by_run_id'] != run_id or requester['session_id'] != parent['session_id']:
        return _refused('请求方不是当前任务的直接子任务；拒绝回答。')
    decision = arguments['decision']
    allowed = body['request']['allowed']
    if decision not in allowed:
        return _refused('decision 必须是以下值之一：' + ' / '.join(allowed))
    wait = connection.execute("SELECT * FROM durable_waits WHERE wait_id=? AND state='OPEN' AND waiter_run_id=? AND generation=? AND kind='EXTERNAL'",
        (body['wait_id'], requester['run_id'], requester['wait_generation'])).fetchone()
    if wait is None or requester['stage'] != 'WAITING':
        return _refused('对应等待已关闭；请刷新 pending_decisions，或由用户在恢复入口处理。')
    authorization = authorize_review_reply(connection, row, body, decision, host=host)
    if authorization.refusal:
        return _refused(authorization.refusal)
    seq = int(connection.execute('SELECT COALESCE(MAX(seq),0) FROM agent_batches WHERE run_id=?', (run_id,)).fetchone()[0])
    if seq <= 0:
        raise ValueError('reply requires a committed calling journal batch')
    receipt = {'accepted': True, 'status': 'answered', 'request_id': row['message_id'], 'decision': decision}
    body['answer'] = {'answer_id': answer_id, 'decision': decision, 'message': arguments['message'], 'receipt': receipt}
    payload = {'message': arguments['message'], 'request_id': row['message_id']}
    if body['request'].get('context', {}).get('chapter_review'):
        body['answer']['review_source'] = authorization.source
        payload.update(user_words=authorization.user_words, interpretation=arguments['message'])
    answer(body['wait_id'], answer_id, canonical_json({'decision': decision, 'payload': payload}))
    state = 'WITHDRAWN' if decision == 'close' and body['request'].get('context', {}).get('chapter_review') else 'CONSUMED'
    connection.execute("UPDATE agent_mailbox SET state=?,body_json=?,consumed_at_us=?,consumed_journal_seq=? WHERE message_id=? AND state='PENDING'",
        (state, canonical_json(body), now_us, seq, row['message_id']))
    return receipt


def _verified(connection, run_id, command):
    operation, arguments = command['tool'], command['arguments']
    identity = mail_identity(run_id, command['call_id'])
    key = identity if operation == 'send' else arguments['request_id']
    row = connection.execute('SELECT * FROM agent_mailbox WHERE message_id=?', (key,)).fetchone()
    if row is None:
        return None
    body = json.loads(row['body_json'])
    if operation == 'send' and row['sender_run_id'] == run_id and row['recipient_run_id'] == arguments['target'] and body['message'] == arguments['message']:
        return body['receipt']
    if operation == 'reply':
        saved = body.get('answer', {})
        if not saved or saved.get('answer_id') != identity:
            return None
        if row['recipient_run_id'] == run_id and saved.get('answer_id') == identity and saved.get('decision') == arguments['decision'] and saved.get('message') == arguments['message']:
            return saved['receipt']
    raise ValueError('mailbox effect identity/content mismatch')


def publish_question(connection: sqlite3.Connection, checkpoint: RunCheckpoint, now_us: int) -> None:
    """Publish an ask or host submission review within its suspension transaction.

    Args:
        connection: Caller-owned fenced suspension transaction.
        checkpoint: Materialized checkpoint with exact ToolCall/runtime evidence.
        now_us: Injected transaction timestamp.

    Returns:
        None; non-decision suspension kinds are ignored.

    Raises:
        ValueError: Parent is inactive or request/authority/candidate differs.
        sqlite3.DatabaseError: Publication cannot be persisted.

    Transactions:
        Does not commit. The same caller publishes the wait, checkpoint and
        staged increment; exceptions roll back all four together.
    """
    if checkpoint.suspension.kind != 'agent_decision':
        return
    install_mailbox_lifecycle(connection)
    sender = _run(connection, checkpoint.run_id)
    parent = _run(connection, sender['created_by_run_id']) if sender else None
    if (parent is None or parent['session_id'] != sender['session_id'] or parent['stage'] in ('TERMINAL', 'CANCELLING', 'FINALIZING')
        or _task_closed(connection, sender)):
        raise ValueError('ask parent is no longer active')
    current = checkpoint.current_tool_call
    identity = mail_identity(checkpoint.run_id, str(current['id']))
    if identity != checkpoint.suspension.suspension_id or current['name'] not in {'agent.ask', 'subagent.submit_result'}:
        raise ValueError('ask request is not bound to its ToolCall')
    arguments = (_review_question(connection, sender, checkpoint) if current['name'] == 'subagent.submit_result'
                 else _question_arguments(current['arguments']))
    if current['name'] == 'agent.ask' and arguments.get('context', {}).get('chapter_review'):
        raise ValueError('chapter_review is reserved for host submission requests')
    expected = {'request_id': identity, 'question': arguments['question'],
        'allowed': arguments['allowed'], 'context': arguments.get('context') or {}}
    if (content_digest(expected) != checkpoint.suspension.subject_digest
        or list(checkpoint.suspension.allowed_decisions) != expected['allowed']
        or dict(checkpoint.suspension.payload) != {key: expected[key] for key in ('question', 'allowed', 'context')}):
        raise ValueError('ask request differs from its checkpoint-bound arguments')
    body = {'version': 1, 'request': dict(checkpoint.suspension.payload),
            'wait_id': f'{checkpoint.run_id}:{identity}'}
    connection.execute("INSERT INTO agent_mailbox(message_id,session_id,sender_run_id,recipient_run_id,kind,body_json,created_at_us) VALUES (?,?,?,?,'decision_request',?,?)",
        (identity, sender['session_id'], checkpoint.run_id, parent['run_id'], canonical_json(body), now_us))


def _review_question(connection, sender, checkpoint):
    arguments = dict(checkpoint.suspension.payload)
    review: ReviewCandidate = arguments.get('context', {}).get('chapter_review', {})
    brief = json.loads(sender['input_json']).get('task_brief', {})
    candidate = connection.execute("SELECT payload_json FROM session_events WHERE session_id=? AND task_id=? AND event_type='TaskCandidateSubmitted' AND actor='chapter-draft-host' ORDER BY revision DESC LIMIT 1",
        (sender['session_id'], sender['task_id'])).fetchone()
    persisted = json.loads(candidate[0]) if candidate else {}
    if (not brief.get('review_authority') or review.get('review_authority') != brief['review_authority']
            or review.get('task_id') != sender['task_id'] or review.get('candidate_digest') != persisted.get('candidate_digest')
            or arguments.get('allowed') != ['approve', 'revise', 'close']
            or persisted.get('candidate', {}).get('result') != dict(checkpoint.runtime_state).get('submission_result')):
        raise ValueError('review request differs from immutable authority or recorded candidate')
    return arguments


def _question_arguments(value: Any) -> dict[str, Any]:
    """Decode the provider-neutral argument union without changing the transcript.

    Args:
        value: Original ToolCall arguments, either a JSON string or a mapping.

    Returns:
        Object used only for the checkpoint-bound request/digest comparison.
        The checkpoint retains its original serialized arguments for recovery.

    Raises:
        ValueError: Arguments are invalid JSON or do not decode to an object.
    """
    decoded = json.loads(value) if isinstance(value, str) else value
    if not isinstance(decoded, dict):
        raise ValueError('agent.ask arguments must be a JSON object with question, allowed and context')
    return decoded
