"""Apply background project notes through the existing atomic notebook owner."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from main_agent.dreaming import DreamingInputChanged, DreamingPublication
from main_agent.dreaming_state import PendingDreamingBatch, WikiInputFile
from orchestration.journal_transaction import atomic_bytes
from orchestration.workspace_mutation import workspace_mutation
from workspace.memory_doc_store import MemoryIndexLimit, MemoryRevisionConflict, ProjectMemoryEntry


_HOME = "memory/memory.md"


class NotebookWriter(Protocol):
    """Expose the notebook owner's indexed, revision-checked mutation port."""

    def revision(self) -> str: ...
    def list_entries(self, *, load_topics: bool = True) -> tuple[ProjectMemoryEntry, ...]: ...
    def upsert_inline_entries(
        self, entries: Sequence[ProjectMemoryEntry], *, expected_revision: str,
    ) -> str: ...


class DreamingNoteWriter:
    """Publish a planned batch or report why the author-owned entries were kept.

    A single atomic notebook replacement is the write boundary. The per-note
    operation identity permits replay if the process exited after replacement
    but before publishing the receipt. No raw Session or Graph writer is used.
    """

    def __init__(
        self, root: Path, novel: str, notebook: NotebookWriter,
        read_wiki: Callable[[str], WikiInputFile | None], chapter_is_active: Callable[[], bool] = lambda: False,
    ) -> None:
        self._root, self._novel, self._notebook, self._read_wiki = root, novel, notebook, read_wiki
        self._chapter_is_active = chapter_is_active

    def publish(
        self, pending: PendingDreamingBatch, verify_input: Callable[[], None],
    ) -> DreamingPublication:
        """Recheck the live versions, commit notes together, and publish an author receipt."""
        plan = pending.plan
        operation = _operation_id(self._novel, plan)
        receipt = self._root / ".novelagi" / "author_writes" / f"{operation}.json"
        report = list(plan["report"])
        with workspace_mutation(self._root):
            if self._chapter_is_active():
                return DreamingPublication("章节入库尚未结束，本批计划已保留。", deferred=True)
            previous = self._read_receipt(receipt, operation)
            if previous is not None:
                return previous
            current = {entry.entry_id: entry for entry in self._notebook.list_entries(load_topics=False)}
            entries = self._prepare_entries(plan, operation, current, report)
            if self._already_applied(entries, current):
                return self._finish(receipt, operation, report, written=None)

            verify_input()
            expected = plan["expected_revision"]
            if self._notebook.revision() != expected:
                raise DreamingInputChanged("project notebook changed after consolidation read it")
            if not entries:
                return DreamingPublication("\n".join(report))
            try:
                self._notebook.upsert_inline_entries(entries, expected_revision=expected)
            except MemoryRevisionConflict as error:
                raise DreamingInputChanged("project notebook changed before publication") from error
            except MemoryIndexLimit:
                report.append("项目记忆笔记已到容量上限，本批候选仍待整理。")
                return DreamingPublication("\n".join(report), deferred=True)
            return self._finish(receipt, operation, report, written=self._read_wiki(_HOME))

    def _prepare_entries(
        self, plan: Mapping[str, Any], operation: str, current: dict[str, ProjectMemoryEntry],
        report: list[str],
    ) -> tuple[ProjectMemoryEntry, ...]:
        entries = []
        equivalent = {(entry.kind, entry.content, entry.canonical_ref) for entry in current.values()
                      if entry.source.get("operation_id") != operation}
        for item in plan["candidates"]:
            entry_id, content = item["entry_id"], item["content"].strip()
            previous = current.get(entry_id)
            if previous is not None and (previous.topic_path or previous.source.get("type") != "dreaming"):
                report.append(f"保留已有笔记 {entry_id}，后台整理没有覆盖它。")
                continue
            if len(content) > 800 or len(content.splitlines()) != 1:
                report.append(f"候选 {entry_id} 超过后台单条笔记的长度，留待前台整理。")
                continue
            canonical = item.get("canonical_ref")
            if not isinstance(canonical, str) or not canonical.startswith(f"workspace://{self._novel}/"):
                canonical = None
            identity = (item["kind"], content, canonical)
            if identity in equivalent:
                continue
            equivalent.add(identity)
            entries.append(ProjectMemoryEntry(
                entry_id, item["kind"], content,
                {"type": "dreaming", "operation_id": operation, "novel_id": self._novel,
                 "evidence": [plan["sources"][source] for source in item["source_ids"]]},
                plan["created_at"], canonical,
            ))
        return tuple(entries)

    @staticmethod
    def _already_applied(
        entries: tuple[ProjectMemoryEntry, ...], current: dict[str, ProjectMemoryEntry],
    ) -> bool:
        return bool(entries) and all(current.get(entry.entry_id) == entry for entry in entries)

    def _finish(
        self, receipt: Path, operation: str, report: list[str], written: WikiInputFile | None,
    ) -> DreamingPublication:
        result = DreamingPublication("\n".join(report), {_HOME: written} if written else {})
        payload = {
            "operation_id": operation, "novel_id": self._novel,
            "result": {"revision": self._notebook.revision(), "report": result.report,
                       "written_wiki": {path: asdict(file) for path, file in result.written_wiki.items()}},
        }
        atomic_bytes(receipt, json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        return result

    def _read_receipt(self, receipt: Path, operation: str) -> DreamingPublication | None:
        try:
            record = json.loads(receipt.read_bytes())
        except FileNotFoundError:
            return None
        if record["operation_id"] != operation or record["novel_id"] != self._novel:
            raise ValueError("Dreaming receipt identity mismatch")
        result = record["result"]
        return DreamingPublication(
            result["report"], {path: WikiInputFile(**file) for path, file in result["written_wiki"].items()},
        )


def _operation_id(novel: str, plan: Mapping[str, Any]) -> str:
    values = [novel, plan["operation_id"], plan["expected_revision"], plan["candidates"]]
    return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
