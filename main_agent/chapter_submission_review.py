"""Application adapter for executor candidate publication and inspection."""
import json
from typing import Any, Mapping, Protocol

from agent.execution import ExecutionPolicyError
from agent.mailbox import MailboxControl, ToolQuestion, mail_identity
from agent.run_state import canonical_json
from agent.subagents.models import TaskBrief
from agent.subagents.review import ReviewCandidate
from agent.decision_requests import CHAPTER_REVIEW_RETURN_LIMIT
from main_agent.acceptance import CandidateEnvelope
from main_agent.chapter_draft_backend import DraftEvents
from main_agent.events import EventType


class CandidateInspector(Protocol):
    """Once-per-digest host soft-check and projection port."""
    async def inspect_candidate(self, task_id: str) -> dict:
        """Inspect the persisted candidate once and materialize its host evidence.

        Args:
            task_id: Existing verifying chapter task.

        Returns:
            Hard/soft advisory projection bound to the current candidate digest.

        Raises:
            Exception: Evidence or projection storage is unavailable.

        Transactions:
            Implementation owns short event writes, never network I/O in SQL;
            persisted start without outcome becomes interrupted on recovery.
        """
        ...


class ChapterSubmissionReview:
    """Record and inspect a candidate before returning unpublished intent.

    Args:
        store: Session event port, owning short append transactions.
        inspector: Existing once-per-digest host soft-check/projection port.
        brief: Immutable executor input with declared review authority.

    Returns:
        A per-executor adapter, bound to a fenced Worker before use.

    Raises:
        ValueError: Review authority is absent.

    Transactions:
        Soft-check I/O holds no transaction. Request/wait/journal publication
        belongs to the runner's existing ask suspension publisher.
    """
    def __init__(self, store: DraftEvents, inspector: CandidateInspector, brief: TaskBrief):
        if brief.review_authority is None:
            raise ValueError('review authority is required')
        self.store, self.inspector, self.brief = store, inspector, brief
        self.port: MailboxControl | None = None

    def bind_mailbox(self, port: MailboxControl) -> None:
        """Bind the current fenced Worker capability.

        Args:
            port: Attempt-owned mailbox command port.

        Returns:
            None; subsequent commands use this capability only.

        Raises:
            RuntimeError: The adapter was shared across Attempts.

        Transactions:
            No I/O at binding; commands own their normal fenced transactions.
        """
        if self.port is not None and self.port is not port:
            raise RuntimeError('review adapter cannot be shared across attempts')
        self.port = port

    async def submit(self, result: Mapping[str, Any], run_id: str, call_id: str) -> ToolQuestion:
        """Record, inspect once, and return an exact review request.

        Args:
            result: Host-validated structured candidate and hard evidence.
            run_id: Trusted executor identity injected by ToolRuntime.
            call_id: Trusted original submit_result call identity.

        Returns:
            Unpublished ToolQuestion binding this call to its candidate.

        Raises:
            ExecutionPolicyError: Parent or resubmission authorization is absent.
            Exception: Candidate/soft-check persistence fails before suspension.

        Transactions:
            Candidate/check ports own independent commits, outside network I/O.
            Request, wait and journal are subsequently committed together.
        """
        check = self._command('check_ask')
        if not check['accepted']:
            raise ExecutionPolicyError('review_parent_unavailable', check['message'])
        task = self.store.load_state(self.brief.session_id).tasks[self.brief.task_id]
        history = self._command('review_status', arguments={'revision': task.revision_count})
        candidate = self._candidate(result, task)
        self._record(candidate, task, run_id, call_id, history)
        evidence = await self.inspector.inspect_candidate(task.task_id)
        current = self.store.load_state(self.brief.session_id).tasks[task.task_id]
        return self._question(result, candidate, current, history, evidence, run_id, call_id)

    def _question(self, result, candidate, current, history, evidence, run_id, call_id):
        assert self.brief.review_authority is not None
        review: ReviewCandidate = {'task_id': current.task_id, 'candidate_digest': candidate.digest,
            'review_authority': self.brief.review_authority.value, 'revision_count': current.revision_count,
            'main_agent_returns': history['main_agent_returns'], 'main_agent_reasons': list(history.get('main_agent_reasons', ())), 'title': str(result['payload']['title']),
            'text_chars': result['host_checks']['text_chars'], 'hard_checks': dict(result['host_checks']), 'checks': evidence}
        request_id = mail_identity(run_id, call_id)
        question = self._review_instructions(evidence, request_id, current.task_id)
        return ToolQuestion(request_id, question, ('approve', 'revise', 'close'), {'chapter_review': review})

    def _review_instructions(self, evidence, request_id, task_id):
        assert self.brief.review_authority is not None
        path = evidence.get('readable_copy', {}).get('path')
        read = (f'候选稿可读副本：{path}。用 fs.read(path={json.dumps(path, ensure_ascii=False)}) 一次读完全文；'
                '省略 offset 和 limit，不要用小 limit 反复预览。' if path else
                '宿主尚未提供可读副本路径；请核对宿主检查证据，不要猜测文件路径。')
        if self.brief.review_authority.value == 'user':
            return (read + f'读完后二选一：打回给 executor（agent.reply(request_id="{request_id}", decision="revise", message=理由)，本轮最多 {CHAPTER_REVIEW_RETURN_LIMIT} 次），'
                    f'或请用户审阅（task.request_approval(task_id="{task_id}")）。'
                    '用户决定后用 agent.reply 转述；没有同一候选的用户批准记录，不能 approve。')
        return read + '请审阅后用 agent.reply 回答。'

    def _command(self, operation, **values):
        if self.port is None:
            raise ExecutionPolicyError('review_port_missing', '宿主未绑定审阅信箱；请恢复原 executor，不能把交稿当作完成。')
        return json.loads(self.port.mailbox_command(canonical_json({'operation': operation, **values})))

    def _candidate(self, result, task):
        return CandidateEnvelope(task_id=task.task_id, task_brief_digest=self.brief.digest,
            acceptance_spec_digest=task.acceptance_spec_digest, result=dict(result),
            artifact_ids=tuple(result.get('artifact_ids', ())), claimed_checks=tuple(result.get('claimed_checks', ())),
            self_assessment=dict(result.get('self_assessment', {})), remaining_risks=tuple(result.get('remaining_risks', ())))

    def _record(self, candidate, task, run_id, call_id, history):
        if task.candidate_digest == candidate.digest:
            return
        if task.status.value != 'running' and not history['may_resubmit']:
            raise ExecutionPolicyError('review_resubmit_forbidden', '原候选尚未获 revise 决定；请等待审阅，不要重复交稿。')
        if task.status.value == 'ready':
            self._append(EventType.TASK_CLAIMED, {'assignee': run_id}, run_id, call_id + ':claim')
            self._append(EventType.TASK_STARTED, {}, run_id, call_id + ':start')
        self._append(EventType.TASK_CANDIDATE_SUBMITTED, {'candidate': candidate.to_dict(),
            'candidate_digest': candidate.digest, 'output_artifact_ids': list(candidate.artifact_ids),
            'review_resubmission': task.status.value == 'verifying'}, run_id, call_id)

    def _append(self, kind, payload, run_id, call_id):
        state = self.store.load_state(self.brief.session_id)
        self.store.append(self.brief.session_id, kind, payload, actor='chapter-draft-host',
            task_id=self.brief.task_id, agent_run_id=run_id, turn_id=state.session.active_turn_id,
            event_id=mail_identity(run_id, call_id) + ':candidate')
