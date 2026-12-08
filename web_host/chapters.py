"""Read-only adapter over chapter files and canonical orchestration journals."""
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from orchestration.journal import ChapterJournalStore
from web_host.contracts import HostError
from workspace.chapter_store import ChapterStore
from workspace.vfs import NovelVFS


class WorkspaceChapters:
    """Read prose through ChapterStore, deriving completion only from FINALIZED.

    JournalStore.load performs recovery writes, so this adapter reads the atomic
    journal JSON directly. A pending replacement fails closed until host recovery.
    """

    def __init__(self, root: Path, novel: str) -> None:
        """Bind filesystem read facades; do not initialize a workspace or database."""
        self.store = ChapterStore(NovelVFS(root))
        self.journals = ChapterJournalStore(root)
        self.novel = novel

    def list(self) -> list[dict[str, Any]]:
        """List stored chapter metadata with canonical status; perform no writes."""
        return [self._metadata(chapter, volume) for volume, chapter in self._chapter_slots()]

    def change_log_chapters(self) -> list[int]:
        """List published or legacy chapter numbers without reading chapter prose.

        An active saga may have written a prose file before its memory becomes
        authoritative. Skip those slots and any awaiting journal replacement.
        Legacy slots without a journal can still have valid stored extracts.
        """
        chapters = set()
        for volume, chapter in self._chapter_slots():
            try:
                journal = self._journal(chapter, volume)
            except HostError:
                continue
            if journal is None or journal.get('phase') == 'FINALIZED':
                chapters.add(chapter)
        return sorted(chapters, reverse=True)

    def _chapter_slots(self):
        for volume in self.store.list_volumes():
            for chapter in self.store.list_chapters(volume):
                yield volume, chapter

    def _metadata(self, chapter: int, volume: int) -> dict[str, Any]:
        meta = {key: value for key, value in asdict(self.store.read_meta(chapter, volume)).items()
                if key in {'chapter', 'volume', 'title', 'word_count', 'committed_at'}}
        journal = self._journal(chapter, volume)
        meta['status'] = "completed" if journal and journal.get('phase') == 'FINALIZED' else "unverified"
        return meta

    def _journal(self, chapter: int, volume: int) -> dict[str, Any] | None:
        path = self.journals.path_for(self.novel, volume, chapter)
        if path.with_name(path.name + '.supersede').exists():
            raise HostError(409, '章节记录等待宿主恢复，暂不可读')
        journal = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        if journal and (journal['novel_id'], journal['volume'], journal['chapter']) != (self.novel, volume, chapter):
            raise ValueError("journal slot identity mismatch")
        return journal

    def read(self, number: int) -> dict[str, Any]:
        """Return stored prose with its verified or unverified completion status.

        Supersede recovery or ambiguous chapter numbers raise HostError(409). No graph data,
        recovery, schema initialization or lock-file write occurs on these reads.
        """
        matches = [meta for meta in self.list() if meta['chapter'] == number]
        if not matches:
            raise FileNotFoundError("章节不存在")
        if len(matches) != 1:
            raise HostError(409, "章号对应多个卷，请检查章节编号")
        meta = matches[0]
        return {**meta, 'text': self.store.read(number, meta['volume'])}
