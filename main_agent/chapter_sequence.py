"""Host chapter numbering over the canonical journal read port."""
from typing import Protocol, Callable, Mapping, Any

from agent.execution import ExecutionPolicyError


class FinalizedChapters(Protocol):
    """Read only active FINALIZED journals; storage owns recovery and locking."""

    def finalized_chapters(self, novel_id: str) -> tuple[tuple[int, int, str], ...]: ...


class ChapterNumbering(Protocol):
    """Host boundary for journal-backed volume and exact request guards."""

    def volume(self, chapter: int) -> int: ...
    def require_next(self, chapter: int, volume: int | None = None, key: str | None = None) -> None: ...
    def require_commit(self, data: Mapping[str, Any]) -> None: ...
    def request_key(self, data: Mapping[str, Any], /) -> str: ...


class ChapterSequence:
    """Validate new writes without blocking exact finalized request replays.

    This read guard is not a writer lock. Callers repeat it immediately before
    execution; the orchestrator retains ownership of journal identity/conflicts.
    """

    def __init__(self, journals: FinalizedChapters, novel_id: str | Callable[[], str],
                 request_key: Callable[[Mapping[str, Any]], str]):
        """Bind read/fingerprint ports; lazy session identity permits catalog assembly."""
        self.journals, self._novel_id = journals, novel_id
        self.request_key = request_key

    @property
    def novel_id(self) -> str:
        """Resolve session identity only when checking; catalog assembly has no session."""
        return self._novel_id() if callable(self._novel_id) else self._novel_id

    def require_commit(self, data: Mapping[str, Any]) -> None:
        """Allow the next chapter or an exact replay using the canonical identity port."""
        if data['novel_id'] != self.novel_id:
            raise ExecutionPolicyError('chapter_sequence_scope_mismatch', '请求小说与宿主 journal 范围不一致；请检查宿主配置，不能覆盖小说身份。')
        self.require_next(data['chapter'], data['volume'], self.request_key(data))

    def volume(self, chapter: int) -> int:
        """Continue the latest finalized volume; no finalized history starts at 1."""
        records = self.journals.finalized_chapters(self.novel_id)
        exact = [volume for volume, number, _ in records if number == chapter]
        return max(exact) if exact else max(records, default=(1, 0, ''), key=lambda row: (row[0], row[1]))[0]

    def require_next(self, chapter: int, volume: int | None = None, key: str | None = None) -> None:
        """Reject gaps and rewrites, allowing only an explicitly bound exact replay.

        Raises:
            ExecutionPolicyError: Requested chapter is not max FINALIZED + 1 in
                its volume. FAILED and incomplete journals never advance it.
        """
        volume = self.volume(chapter) if volume is None else volume
        records = [row for row in self.journals.finalized_chapters(self.novel_id) if row[0] == volume]
        if key is not None and any(number == chapter and old_key == key for _, number, old_key in records):
            return
        latest = max((number for _, number, _ in records), default=0)
        if chapter != latest + 1:
            raise ExecutionPolicyError('chapter_sequence_required',
                f'本小说第 {volume} 卷已入库到第 {latest} 章，下一章只能写第 {latest + 1} 章；改写已入库章节目前不支持。')
