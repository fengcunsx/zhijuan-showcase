"""Foreground wiring for approved novel commits and retry-only model intent."""
from dataclasses import asdict
import json
from pathlib import Path

from agent.tools import ToolBinding, ToolDefinition, ToolPolicy
from agent.execution import ExecutionPolicyError
from main_agent.events import EventType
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
        notice = f'第 {status.chapter} 章正文已批准，已提交后台入库请求，执行 {status.run_id}。'
        ArtifactBackend(self.root, store=self.store, context=ControlContext(session, turn, actor='chapter-commit-host')).publish(
            json.dumps(data, ensure_ascii=False), kind='chapter-commit-started', summary=notice,
            artifact_id='novel-start-' + status.run_id, producer_task_id=task_id)
        return notice + '结果以最新状态为准。仅在已知失败后使用 chapter.commit.request 重试。'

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

    def model_snapshot(self, chapter: int | None = None) -> list[dict]:
        """Return bounded novel metadata without reloading conversation history.

        Exact chapter queries filter before truncation. No operation here may
        admit a new Run, probe dependencies or grant a retry.
        """
        states = self.coordinator.query.statuses(novel_id=self.novel_id)
        blocked = any(item.active for item in states)
        relevant = (item for item in states if chapter is None or item.chapter == chapter)
        latest = sorted(relevant, key=lambda item: (item.active, item.chapter, item.attempt))[-3:]
        return [self._observation(item, blocked) for item in latest]

    def _observation(self, item: NovelCommitStatus, blocked: bool) -> dict:
        data = dict(chapter=item.chapter, draft_task_id=item.draft_task_id,
                    run_id=item.run_id, attempt=item.attempt, phase=item.phase,
                    status=item.status, approval="approved", recovery_hint=item.recovery_hint,
                    can_retry=not blocked and item.status in {"failed", "dependency_unavailable"}
                              and item.budget_used < 3)
        if item.message:
            key = "last_attempt_error" if item.status == "running" else "message"
            data[key] = self.coordinator.sanitize(item.message)[:240]
        return data

    def status_binding(self) -> ToolBinding:
        """Expose the same read-only novel projection to active conversations."""
        def read(chapter: int | None = None):
            try:
                return {"chapter_commits": self.model_snapshot(chapter)}
            except Exception:
                raise ExecutionPolicyError("chapter_status_unavailable",
                    "暂时无法核实入库状态，请勿根据文件或旧消息推测。") from None
        return ToolBinding("chapter.commit.status", ToolDefinition("chapter.commit.status",
            "Read chapter commit status for a chapter or recent novel commits. Empty means no matching record.",
            {"type": "object", "properties": {"chapter": {"type": "integer", "minimum": 1}},
             "additionalProperties": False}), read,
            ToolPolicy(possible_effects=frozenset({"read"}), default_risk="low"), provider="chapter-commit-host")

    def approval_reply(self, session: str, turn: str) -> str | None:
        """Own the approval acknowledgement, keeping live progress in the host UI.

        Scope by exact session and acceptance turn. Only a terminal observation
        is described as an outcome. Other turns retain their original answer.
        """
        approved = [event.task_id for event in self.store.events(session)
                    if event.turn_id == turn and event.event_type == EventType.TASK_ACCEPTED
                    and event.task_id and draft_origin(self.store, session, event.task_id)]
        if not approved:
            return None
        try:
            states = self.coordinator.query.statuses(novel_id=self.novel_id)
        except Exception:
            states = ()
        lines = []
        for task in approved:
            match = next((item for item in states if item.source_session == session
                          and item.draft_task_id == task), None)
            if match is None:
                lines.append("正文已批准。暂时无法核实入库结果，请查看入库记录。")
                continue
            lines.append(self._acknowledge(match, any(item.active for item in states)))
        return "\n".join(lines)

    def _acknowledge(self, item: NovelCommitStatus, blocked: bool) -> str:
        start = f"第 {item.chapter} 章正文已批准。"
        if item.status == "completed":
            return start + "章节入库已完成。"
        if item.status in ("failed", "dependency_unavailable"):
            detail = self._observation(item, blocked)
            reason = str(detail.get("message", "请查看入库记录。"))
            action = "处理后可以重试入库。" if detail["can_retry"] else "请核对入库记录。"
            outcome = "依赖不可用，入库尚未启动。" if item.status == "dependency_unavailable" else "入库失败，已保留批准稿。"
            return start + outcome + reason + " " + action
        if item.status == "unknown":
            return start + "入库结果待核对，请勿重复提交。"
        return start + "已提交后台入库请求，进度和结果见入库状态。"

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
