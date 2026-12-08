"""Application-owned mailbox readers and connection-scoped consumption."""

import json
from types import SimpleNamespace
import sqlite3
from collections import Counter
from collections.abc import Mapping
from html import escape
from typing import Any
from durable_control.errors import PreconditionFailed
from durable_control.caller.api import read_open_child_reconciliations
from agent.mailbox import MailItem
from main_agent.child_reconciliation import child_reconciliation_summaries
from main_agent.tool_result_projection import (
    bounded_tool_result_json,
    project_tool_result,
)

MAX_BACKGROUND_TOOL_RESULT_CHARS = 4000

MAILBOX_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS agent_mailbox (
 message_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
 sender_run_id TEXT NOT NULL, recipient_run_id TEXT NOT NULL,
 kind TEXT NOT NULL CHECK(kind IN ('message','decision_request')),
 body_json TEXT NOT NULL,
 state TEXT NOT NULL DEFAULT 'PENDING' CHECK(state IN ('PENDING','CONSUMED','UNDELIVERED','WITHDRAWN')),
 created_at_us INTEGER NOT NULL,
 consumed_at_us INTEGER, consumed_journal_seq INTEGER CHECK(consumed_journal_seq > 0), reason TEXT,
 CHECK(state != 'CONSUMED' OR (consumed_at_us IS NOT NULL AND consumed_journal_seq IS NOT NULL)),
 FOREIGN KEY(session_id) REFERENCES sessions(session_id)
);
CREATE INDEX IF NOT EXISTS idx_agent_mailbox_recipient
 ON agent_mailbox(recipient_run_id,state,kind,created_at_us,message_id);
CREATE INDEX IF NOT EXISTS idx_agent_mailbox_sender
 ON agent_mailbox(sender_run_id,state,kind,created_at_us,message_id);
"""


def read_mailbox(connection: sqlite3.Connection, run_id: str) -> list[MailItem]:
    """Return pending completion/message envelopes in stable creation order.

    Reads no full result bodies and consumes nothing. The owning Worker checks
    its fence; consumption later rechecks each item in the journal transaction.
    """
    items = _messages(connection, run_id) + _completions(connection, run_id) + _undelivered(connection, run_id)
    return sorted(items, key=lambda item: (item['created_at_us'], item['kind'], item['id']))


def _messages(connection, run_id) -> list[MailItem]:
    items: list[MailItem] = []
    for row in connection.execute("SELECT * FROM agent_mailbox WHERE recipient_run_id=? AND kind='message' AND state='PENDING'", (run_id,)):
        body = json.loads(row['body_json'])
        sender = row['sender_run_id']
        content = (f'<agent_message from="{escape(str(body.get("agent", sender)), quote=True)}" '
                   f'run="{escape(sender, quote=True)}">{escape(str(body["message"]))}</agent_message>')
        items.append({'kind': 'message', 'id': row['message_id'], 'created_at_us': row['created_at_us'], 'content': content})
    return items


def _completions(connection, run_id) -> list[MailItem]:
    items: list[MailItem] = []
    for row in connection.execute(
        """
        SELECT n.*, r.task_id, r.input_json, r.kind AS run_kind,
               r.created_by_run_id, r.completion_delivery,
               r.completion_recipient_run_id, r.terminal_reason_code
          FROM durable_notifications n
          JOIN durable_runs r ON r.run_id = n.source_run_id
         WHERE n.recipient_run_id = ? AND n.state = 'PENDING'
        """,
        (run_id,),
    ):
        source, task = row['source_run_id'], row['task_id'] or ''
        try:
            identity = json.loads(row['input_json'])
        except (TypeError, ValueError):
            identity = {}
        if not isinstance(identity, Mapping):
            identity = {}
        agent = str(identity.get('definition_id') or identity.get('agent_id') or 'subagent')
        verdict = str(row['verdict'])
        status = {'SUCCESS': '成功结束', 'FAILURE': '失败结束', 'CANCELLED': '已取消'}.get(verdict, '已结束')
        if _is_background_tool(row, run_id):
            result = _background_tool_result(connection, row)
            receipt = identity.get('prepared_tool')
            receipt = receipt if isinstance(receipt, Mapping) else {}
            tool = str(receipt.get('tool_name') or receipt.get('capability_id') or '工具')[:120]
            body = escape(
                bounded_tool_result_json(
                    result, max_chars=MAX_BACKGROUND_TOOL_RESULT_CHARS
                ),
                quote=False,
            )
            content = (
                f'<background_completion run="{escape(source, quote=True)}" '
                f'kind="TOOL" task="{escape(task, quote=True)}" '
                f'verdict="{escape(str(row["verdict"]), quote=True)}">\n'
                f'后台工具 {escape(tool)}{status}。用 run.result({escape(source)}) 查询状态或详情。\n'
                f'bounded_result={body}\n</background_completion>'
            )
        else:
            brief = identity.get('task_brief')
            brief = brief if isinstance(brief, Mapping) else {}
            goal = str(brief.get('goal') or '').strip()[:240]
            goal_text = f'任务目标：{escape(goal)}。' if goal else ''
            content = (
                f'<background_completion run="{escape(source, quote=True)}" '
                f'agent="{escape(agent, quote=True)}" '
                f'task="{escape(task, quote=True)}" '
                f'verdict="{escape(str(row["verdict"]), quote=True)}">\n'
                f'子任务{status}。{goal_text}\n'
                f'用 run.result({escape(source)}) 查看详情。\n'
                f'旧工具集可用 agent.result({escape(source)})。\n'
                f'</background_completion>'
            )
        summaries = child_reconciliation_summaries(
            read_open_child_reconciliations(connection, run_id, source),
            run=SimpleNamespace(kind=row['run_kind'], input_json=row['input_json']),
        )
        if summaries:
            body = escape(json.dumps(summaries, ensure_ascii=False, separators=(',', ':')), quote=False)
            content = (content.removesuffix('</background_completion>')
                       + f'原操作仍有待核验事项。请先检查目标，再决定是否重试写入。\n'
                         f'reconciliations={body}\n</background_completion>')
        items.append({'kind': 'notification', 'id': row['notification_id'], 'created_at_us': row['created_at_us'], 'content': content})
    return items


def _is_background_tool(row: sqlite3.Row, recipient_run_id: str) -> bool:
    """Require the persisted direct-child/NOTIFY identity before showing Tool data."""
    return (
        str(row['run_kind']) == 'TOOL'
        and str(row['created_by_run_id'] or '') == recipient_run_id
        and str(row['completion_delivery']) == 'NOTIFY'
        and str(row['completion_recipient_run_id'] or '') == recipient_run_id
    )


def _background_tool_result(connection: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    """Resolve one terminal Tool notification to a public, bounded ToolResult."""
    verdict = str(row['verdict'])
    reason = str(row['terminal_reason_code'] or verdict)
    body = _read_business_result(connection, row)
    return project_tool_result(body, verdict=verdict, terminal_reason=reason)


def _read_business_result(connection: sqlite3.Connection, row: sqlite3.Row) -> Any:
    """Resolve a notification's terminal evidence to its business result body."""
    reference = row['result_ref']
    if reference is None:
        return None
    stored = connection.execute(
        'SELECT result_kind, payload_json FROM durable_results WHERE result_ref=?',
        (str(reference),),
    ).fetchone()
    if stored is None:
        return None
    try:
        body = json.loads(str(stored['payload_json']))
    except (TypeError, ValueError):
        return None
    if str(stored['result_kind']) != 'EVIDENCE':
        return body
    if not isinstance(body, dict) or body.get('run_id') != str(row['source_run_id']):
        return None
    if body.get('terminal_version') != int(row['source_terminal_version']):
        return None
    if body.get('verdict') != str(row['verdict']):
        return None
    business_ref = body.get('result_ref')
    if not isinstance(business_ref, str) or not business_ref:
        return None
    business = connection.execute(
        'SELECT result_kind, payload_json FROM durable_results WHERE result_ref=?',
        (business_ref,),
    ).fetchone()
    if business is None or str(business['result_kind']) not in {'RUN_OUTPUT', 'RUN_ERROR'}:
        return None
    try:
        return json.loads(str(business['payload_json']))
    except (TypeError, ValueError):
        return None




def _undelivered(connection, run_id) -> list[MailItem]:
    return [{'kind': 'undelivered', 'id': row['message_id'], 'created_at_us': row['created_at_us'],
             'content': f'<agent_message_undelivered id="{escape(row["message_id"], quote=True)}" target="{escape(row["recipient_run_id"], quote=True)}">信未送达：对方已结束或取消。需要继续工作请重新派发。</agent_message_undelivered>'}
            for row in connection.execute("SELECT * FROM agent_mailbox WHERE sender_run_id=? AND state='UNDELIVERED' AND consumed_journal_seq IS NULL", (run_id,))]


def consume_mailbox(connection: sqlite3.Connection, run_id: str, seq: int, batch: dict, now_us: int) -> None:
    """Validate transcript coverage and consume ordinary mail on caller's transaction.

    Raises:
        PreconditionFailed: A selection is stale, duplicated, changed, belongs
            to another Run, or has no matching appended user-message record.
    """
    selected = batch.get('mailbox', [])
    if not selected:
        return
    _validate_selection(connection, run_id, batch, selected)
    for item in selected:
        if item['kind'] == 'message':
            connection.execute("UPDATE agent_mailbox SET state='CONSUMED',consumed_at_us=?,consumed_journal_seq=? WHERE message_id=? AND recipient_run_id=? AND state='PENDING'", (now_us, seq, item['id'], run_id))
        elif item['kind'] == 'undelivered':
            connection.execute("UPDATE agent_mailbox SET consumed_at_us=?,consumed_journal_seq=? WHERE message_id=? AND sender_run_id=? AND state='UNDELIVERED' AND consumed_journal_seq IS NULL", (now_us, seq, item['id'], run_id))


def _validate_selection(connection, run_id, batch, selected):
    if batch['state'].get('received_mailbox') != selected:
        raise PreconditionFailed('mailbox selections must be retained in this batch state')
    pending = {(item['kind'], item['id']): item for item in read_mailbox(connection, run_id)}
    records = {item['record_id']: item for item in batch['records']}
    appended = Counter()
    for operation in batch['layout']:
        if operation['op'] in {'replace', 'clear'}:
            appended.clear()
        else:
            appended.update(operation['ids'])
    needed = Counter(item['record_id'] for item in selected)
    if needed - appended or len({(item['kind'], item['id']) for item in selected}) != len(selected):
        raise PreconditionFailed('mailbox requires unique selections and matching conversation appends')
    for item in selected:
        original = pending.get((item['kind'], item['id']))
        record = records.get(item['record_id'])
        if record is None:
            stored = connection.execute('SELECT body_json FROM agent_records WHERE run_id=? AND record_id=?', (run_id, item['record_id'])).fetchone()
            record = {'body': json.loads(stored[0])} if stored else None
        if original is None or record is None or record['body'] != {'role': 'user', 'content': original['content']}:
            raise PreconditionFailed('mailbox selection changed or its journal message is missing')
