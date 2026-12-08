"""Foreground wiring for approved novel commits and retry-only model intent."""
from dataclasses import asdict
import json
from pathlib import Path

from agent.tools import ToolBinding, ToolDefinition, ToolPolicy
from agent.execution import ExecutionPolicyError
from main_agent.builtin_tools import ArtifactBackend, ControlContext
from main_agent.chapter_draft_backend import draft_origin
from main_agent.novel_commit import NovelCommitCoordinator, NovelCommitStatus


class NovelCommitApplication:
    """Own admission/audit in the foreground; all execution remains a durable root."""
    def __init__(self, root: Path, store, coordinator: NovelCommitCoordinator, novel_id: str):
        self.root, self.store, self.coordinator, self.novel_id = root, store, coordinator, novel_id

    async def approved(self, session: str, task_id: str) -> str | None:
        """Start only a host chapter; publish one idempotent foreground start notice."""
        if draft_origin(self.store, session, task_id) is None:
            return None
        status = self.coordinator.start(session, task_id)
        return self._announce(status)

    def _announce(self, status: NovelCommitStatus) -> str:
        """Publish the foreground start audit, including after an interrupted hook.

        Artifact identity is bound to the exact Run. Repeated startup scans do
        not append another event, and the background adapter never calls here.
        """
        session, task_id = status.source_session, status.draft_task_id
        if status.status == 'dependency_unavailable':
            return f'宿主说明：第 {status.chapter} 章已批准，' + status.message
        if status.status in {'failed', 'unknown'}:
            action = '可以说“重试入库”，保留原批准正文。' if status.status == 'failed' else '请先核对效果，不要重发。'
            return f'第 {status.chapter} 章已批准，提交状态 {status.status}：{status.message}；' + action
        task = self.store.load_state(session).tasks[task_id]
        turn = self.store.load_state(session).session.active_turn_id or task.last_touched_turn_id
        data = {'chapter': status.chapter, 'request_digest': status.request_digest, 'execution_id': status.run_id}
        notice = f'第 {status.chapter} 章已批准，入库已开始（后台入库中）；执行 {status.run_id}。'
        ArtifactBackend(self.root, store=self.store, context=ControlContext(session, turn, actor='chapter-commit-host')).publish(
            json.dumps(data, ensure_ascii=False), kind='chapter-commit-started', summary=notice,
            artifact_id='novel-start-' + status.run_id, producer_task_id=task_id)
        current = '入库已完成。' if status.status == 'completed' else '后台入库中。'
        return notice + current + '提交状态以宿主最新注入为准；不要调用 chapter.commit.request，除非已知失败后重试。'

    async def recover(self) -> tuple[str, ...]:
        """Repair missing hooks and return per-draft diagnostics for host display.

        A failed start audit is also isolated: the Run may already be admitted,
        so its identity remains intact and no unrelated draft is abandoned.
        """
        recovery = self.coordinator.recover(self.novel_id)
        diagnostics = list(recovery.diagnostics)
        for status in recovery.started:
            try:
                self._announce(status)
            except Exception as error:
                diagnostics.append(self.coordinator.recovery_diagnostic(status.source_session, status.draft_task_id, error))
        return tuple(item.line() for item in diagnostics)

    def snapshot(self):
        return self.coordinator.snapshot()

    def has_active_commit(self) -> bool:
        """Report whether a canonical chapter still owns the Workspace write boundary."""
        return any(status.active for status in self.coordinator.query.statuses())

    def binding(self, context) -> ToolBinding:
        """Expose only retry of an already indexed, known failed approved request."""
        async def retry(draft_task_id: str):
            return self.retry(context.session_id, draft_task_id)
        return ToolBinding('chapter.commit.request', ToolDefinition('chapter.commit.request',
            'Retry a known failed approved chapter commit only. Approval starts the first commit automatically; never pass content overrides.',
            {'type': 'object', 'properties': {'draft_task_id': {'type': 'string', 'minLength': 1}},
             'required': ['draft_task_id'], 'additionalProperties': False}), retry,
            ToolPolicy(possible_effects=frozenset({'metadata'}), default_risk='low'), provider='chapter-commit-host')

    def retry(self, caller_session: str, draft_id: str) -> dict:
        """Retry the same approved request through canonical admission and publish its audit.

        Raises:
            ExecutionPolicyError: The request, caller or observed outcome does not permit retry.
        """
        status = self._retry(caller_session, draft_id)
        return {**asdict(status), 'message': self._announce(status)}

    def _retry(self, caller_session: str, draft_id: str) -> NovelCommitStatus:
        """Keep the original approval scope even when a new novel session retries."""
        caller = self.store.load_state(caller_session).session
        matching = [item for item in self.coordinator.query.records.all()
                    if item.request['draft_task_id'] == draft_id
                    and item.request['chapter_request']['novel_id'] == self.novel_id]
        if caller.novel_id != self.novel_id or len(matching) != 1:
            raise ExecutionPolicyError('novel_commit_retry_only',
                '本小说没有唯一匹配的宿主已批准提交记录；首次请先审阅并批准候选，由宿主自动启动。已知失败后使用状态注入中的草稿任务 ID 重试，不能重建正文。')
        return self.coordinator.start(matching[0].request['session_id'], draft_id, retry=True)
