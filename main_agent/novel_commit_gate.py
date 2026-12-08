"""Per-call novel consistency guard and metadata-only host notifications."""
from dataclasses import replace
import inspect
from pathlib import Path
import re
from typing import Protocol

from agent.execution import ExecutionPolicyError
from main_agent.novel_commit import NovelCommitStatus


class CommitStatusReader(Protocol):
    """Read current novel state without granting mutation authority."""
    def statuses(self) -> tuple[NovelCommitStatus, ...]: ...


class NovelCommitGate:
    """Read durable/journal truth on every invocation, including recursive fs reads."""
    def __init__(self, root: Path, query: CommitStatusReader):
        self.root, self.query = root.resolve(), query

    def active(self):
        return next((status for status in self.query.statuses() if status.active), None)

    def refuse(self, status) -> None:
        raise ExecutionPolicyError('chapter_commit_in_progress',
            f'第 {status.chapter} 章后台入库中，暂不可读；阶段 {status.phase}；预计剩余时间未知。'
            '可以读已批准的候选/drafts 副本、前面已入库章节、设定和大纲，或继续不查数据的对话；请等待宿主完成通知后重试。')

    def require_idle(self) -> None:
        """Deny new drafting and all graph/project-memory mutation while committing."""
        status = self.active()
        if status:
            self.refuse(status)

    def readable(self, path: Path) -> bool:
        """Guard content reads, including search, separately from listing metadata."""
        status = self.active()
        if status is None:
            return True
        try:
            relative = path.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return True  # The filesystem's ordinary scope still rejects it.
        if relative.split('/')[0] not in {'chapters', 'summaries'}:
            return True
        return not any(int(value) == status.chapter for value in re.findall(r'(?:ch\.|^|/)(\d+)(?=[./]|$)', relative))

    def annotation(self, path: Path) -> str | None:
        """Return a fresh metadata restriction without reading chapter content.

        Args:
            path: Resolved path checked against static filesystem scope by caller.

        Returns:
            The temporary lock label, or None after canonical completion.

        Raises:
            Exception: The authoritative commit-state reader fails.

        Transactions:
            Query ports own read snapshots; this method never opens a write.
        """
        return None if self.readable(path) else "入库中，暂不可读"

    def check(self, path: Path) -> None:
        """Give an actionable direct-read refusal; broad traversal uses readable()."""
        if not self.readable(path):
            status = self.active()
            if status:
                self.refuse(status)

    def wrap(self, binding):
        """Enforce before approval and again inside the handler; no policy is widened."""
        capability = binding.capability_id
        def guard(arguments):
            status = self.active()
            if status is None:
                return
            if capability == 'chapter.draft.start' or capability.startswith(('graph.', 'memory.graph.')):
                self.refuse(status)
            if capability.startswith(('memory.', 'workspace.author.')) and binding.policy.possible_effects.intersection({'write', 'execute'}):
                self.refuse(status)
            if capability in {'workspace.chapter.read', 'workspace.context.read', 'workspace.summary.read'} and (
                    arguments.get('chapter') is None or int(arguments['chapter']) >= status.chapter):
                self.refuse(status)
        original = binding.handler
        def assess(arguments, context):
            guard(arguments)
            return binding.policy.assess(arguments, context)
        async def async_invoke(**arguments):
            guard(arguments)
            value = original(**arguments)
            return await value if inspect.isawaitable(value) else value
        def sync_invoke(**arguments):
            guard(arguments)
            return original(**arguments)
        return replace(binding, handler=async_invoke if inspect.iscoroutinefunction(original) else sync_invoke,
                       policy=replace(binding.policy, analyzer=assess))


class NovelCommitNotices:
    """CLI-local deduplication; truth is always recomputed from commit records."""
    def __init__(self):
        self.seen = {}

    def drain(self, snapshot) -> tuple[str, ...]:
        lines = []
        for status in snapshot:
            key = status.get('request_digest') or status['run_id']
            current = (status['status'], status['phase'], status['message'])
            if self.seen.get(key) == current:
                continue
            self.seen[key] = current
            chapter = status['chapter']
            if status['status'] == 'completed':
                text = f'宿主通知：第 {chapter} 章入库完成。'
            elif status['status'] == 'dependency_unavailable':
                text = f"宿主说明：第 {chapter} 章已批准，{status['message']}"
            elif status['status'] == 'failed':
                text = f"宿主通知：第 {chapter} 章入库失败：{status['message']}；可以说“重试入库”，保留原批准正文。"
            elif status['status'] == 'unknown':
                text = f"宿主通知：第 {chapter} 章结果未知：{status['message']}；请先核对提交效果，不要重发。"
            else:
                text = f"宿主进度：第 {chapter} 章后台入库中；阶段 {status['phase']}。"
            lines.append(text)
        return tuple(lines)
