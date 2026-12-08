"""Application adapters joining immutable chapter bodies and durable review receipts."""

from copy import deepcopy
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
from agent.evidence_ports import quote_originals

from orchestration.journal_transaction import atomic_bytes, journal_lock
from workspace.sentence_evidence import ChapterBodySource, SEGMENTER_VERSION, segment_chapter


class WorkspaceBodies:
    """Read only committed chapter files under an injected, novel-scoped VFS."""

    def __init__(self, chapters):
        self.chapters = chapters

    def read_body(self, chapter: int, revision: str) -> str:
        """Return exact body; revision verification belongs to SentenceEvidence."""
        for volume in self.chapters.list_volumes():
            if chapter in self.chapters.list_chapters(volume):
                return self.chapters.read(chapter, volume)
        raise FileNotFoundError(f"chapter {chapter} is unavailable for evidence")


class SentenceEvidence:
    """Resolve immutable bodies through a source port; never use a stale fallback."""

    def __init__(self, source: ChapterBodySource, *, committed: Callable[[int], bool] | None = None):
        self.source, self.committed = source, committed

    def read_chapter(self, chapter: int) -> str:
        """Return body text from a committed chapter in this workspace."""
        if self.committed is None or not self.committed(chapter):
            raise ValueError(f"第 {chapter} 章未提交")
        return self.source.read_body(chapter, "")

    def reference(self, chapter: int, sentences: list[int]) -> dict:
        """Bind requested numbers to an available chapter's canonical body revision.

        The owning extraction accepts only earlier chapters. The source exposes
        immutable chapter files; absent chapters fail before a graph write.
        """
        if self.committed is None or not self.committed(chapter):
            raise ValueError(f"第 {chapter} 章未提交（缺少已提交抽取）；请改用已提交章节或本章 [sN]")
        try:
            index = segment_chapter(chapter, self.source.read_body(chapter, ""))
        except FileNotFoundError as exc:
            raise ValueError(f"第 {chapter} 章未提交或不可读；请改用已提交章节或本章 [sN]") from exc
        return _index_reference(index, sentences)

    def resolve(self, reference: dict, context: int = 0) -> list[dict]:
        """Return quoted sentences (optionally bounded neighbors) at exact revision.

        Raises:
            ValueError: Revision, rules, sentence range or context is invalid.
            FileNotFoundError: The requested chapter body is unavailable.
        """
        if reference["segmenter_version"] != SEGMENTER_VERSION:
            raise ValueError("evidence rule/context mismatch; exact source required")
        index = segment_chapter(reference["chapter"], self.source.read_body(reference["chapter"], reference["revision"]))
        return quote_originals(index, reference, context)


class FileReviewReceipts:
    """Persist model-call claims outside chapter Git rollback, under one request key."""

    def __init__(self, root: Path, request_key: str):
        self.directory = root / ".novelagi" / "evidence-reviews"
        self.request_key = request_key

    def _path(self, identity: str) -> Path:
        # Flat names retain the full digest while avoiding two 64-char path levels.
        digest = hashlib.sha256(json.dumps([self.request_key, identity], separators=(",", ":")).encode()).hexdigest()
        return self.directory / f"{digest}.json"

    def claim(self, identity: str) -> dict | None:
        """Atomically claim once or return a completed result; pending fails closed."""
        path = self._path(identity)
        with journal_lock(path):
            if path.exists():
                record = json.loads(path.read_text(encoding="utf-8"))
                if record["state"] != "completed":
                    raise RuntimeError("evidence review outcome uncertain; automatic model replay refused")
                return deepcopy(record["result"])
            atomic_bytes(path, b'{"state":"pending"}\n')
        return None

    def complete(self, identity: str, result: dict) -> None:
        """Publish the strict result without deleting the durable pending claim on failure."""
        path = self._path(identity)
        with journal_lock(path):
            if not path.exists() or json.loads(path.read_text(encoding="utf-8"))["state"] != "pending":
                raise RuntimeError("evidence review receipt is not pending")
            atomic_bytes(path, (json.dumps({"state": "completed", "result": result}, ensure_ascii=False)+"\n").encode())


class WorkspaceOriginals:
    """Lazy application source; assembly never opens an actual workspace or graph."""

    def __init__(self, root: str | None):
        self.root = root

    def reference(self, chapter: int, sentences: list[int]) -> dict:
        """Resolve numbers lazily from this novel's committed chapter files."""
        return self._source().reference(chapter, sentences)

    def read_chapter(self, chapter: int) -> str:
        return self._source().read_chapter(chapter)

    def _source(self):
        if not self.root:
            raise ValueError("graph originals require a novel-scoped workspace; configure workspace before reading facts")
        from workspace import WorkspaceManager
        workspace = WorkspaceManager(self.root)
        return SentenceEvidence(WorkspaceBodies(workspace.chapters), committed=lambda chapter: chapter in workspace.extracts.list_extracts())

    def resolve(self, reference: dict, context: int = 0) -> list[dict]:
        """Resolve originals when called; missing scope is an actionable read failure.

        Raises:
            ValueError: The manifest did not bind a novel-scoped workspace.
            FileNotFoundError: The requested original is absent in that workspace.
        """
        return self._source().resolve(reference, context)


def _index_reference(index, sentences):
    if not isinstance(sentences, list) or not sentences or any(type(n) is not int or not 1 <= n <= len(index.sentences) for n in sentences):
        raise ValueError(f"第 {index.chapter} 章编号越界；有效范围 s1–s{len(index.sentences)}，请修改 sentences")
    return {"chapter": index.chapter, "revision": index.revision,
            "segmenter_version": index.segmenter_version, "sentences": sentences}
