"""Durable, rebuildable per-world prompt windows for MemoryAgent."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from agent.chapter_log import changes_by_world, render_chapter_log
from orchestration.journal import ChapterJournalStore

_CACHE_VERSION = 4


def _safe_id(value: str) -> str:
    """Sanitize a novel ID for use as a JSON filename component.

    Args:
        value: Novel ID string; e.g. ``"novel/a"``.

    Returns:
        Filename-safe string; e.g. ``"novel_a"``.

    Raises:
        ValueError: If the input is empty or sanitizes to an empty string.

    Example:
        ``safe = _safe_id("novel/a")``."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", value)
    if not safe:
        raise ValueError("novel_id must not be empty")
    return safe


def _chapter_order(item: dict) -> tuple[str, int, str]:
    """Return a key that sorts numeric chapter suffixes naturally.

    Args:
        item: Mapping with an optional ``chapter`` field; e.g. ``{"chapter": "ch.2"}``.

    Returns:
        Tuple ``(prefix: str, number: int, original: str)``; e.g.
        ``("ch.", 2, "ch.2")``.

    Example:
        ``items.sort(key=_chapter_order)``."""
    chapter = str(item.get("chapter", ""))
    match = re.search(r"^(.*?)(\d+)$", chapter)
    if match:
        return match.group(1), int(match.group(2)), chapter
    return chapter, -1, chapter


class MemorySessionStore:
    """Cache recent chapter context by world and rebuild it from Workspace truth.

    Args:
        workspace: One novel's WorkspaceManager. The store reads committed chapters, extracts, and corrections, and writes only the derived cache under that Workspace's ``.novelagi`` directory.

    Example:
        ``workspace = WorkspaceManager(Path("novels/tcjbf")); store = MemorySessionStore(workspace); items = store.load("tcjbf", ("W0",), "W0")`` supplies the current W0 chapter window to the scoped MemoryAgent."""

    def __init__(self, workspace, *, journal: ChapterJournalStore | None = None):
        """Bind the cache to a WorkspaceManager and its control directory.

        Args:
            journal: Chapter scope authority. Defaults to the Workspace journal.
            workspace: WorkspaceManager exposing ``vfs``, ``chapters``, ``extracts``, and ``corrections`` for one novel.

        Returns:
            None. Cache files are placed under ``.novelagi/memory_sessions``.

        Example:
            ``store = MemorySessionStore(workspace)``."""
        self.workspace = workspace
        self.journal = journal or ChapterJournalStore(workspace.vfs.root)
        self.root = Path(workspace.vfs.root).resolve() / ".novelagi" / "memory_sessions"

    def _path(self, novel_id: str) -> Path:
        """Build the JSON cache path for a novel ID.

        Args:
            novel_id: Novel tenancy key sanitized for the filename, such as ``"tcjbf"``.

        Returns:
            Path under ``.novelagi/memory_sessions``. The ``tcjbf`` novel maps to a file named ``tcjbf.json``.

        Example:
            ``store._path("tcjbf").name`` evaluates to ``"tcjbf.json"``."""
        return self.root / f"{_safe_id(novel_id)}.json"

    def _latest_chapter(self) -> int:
        """Return the newest committed chapter, using zero for an empty Workspace.

        Args:
            None; reads the bound Workspace chapter store.

        Returns:
            The latest one-based chapter number, or ``0`` when no chapters are stored.

        Example:
            If ``tcjbf`` has committed chapters through chapter 12,
            ``store._latest_chapter()`` returns ``12``; a new empty novel returns ``0``."""
        return self.workspace.chapters.latest_chapter() or 0

    def load(
        self,
        novel_id: str,
        active_world_ids: tuple[str, ...],
        primary_world_id: str,
    ) -> list[dict]:
        """Load selected world windows, rebuilding stale or malformed cache data.

        Args:
            novel_id: Novel scope used for cache and correction revision, such as ``"tcjbf"``.
            active_world_ids: Ordered world ID tuple to include; e.g. ``("W0", "W1")``.
            primary_world_id: Fallback world ID for legacy records; e.g. ``"W0"``.

        Returns:
            Chapter item dictionaries deduplicated across selected worlds and sorted
            by chapter. Each item has ``chapter``, ``text``, ``log``, and selected
            ``world_ids``. Shared prose appears once with the selected world logs.

        Example:
            After chapter 12's extract is corrected, ``items = store.load("tcjbf", ("W0",), "W0")`` rebuilds if the cached correction revision is stale, then returns selected W0 items in chapter order."""
        path = self._path(novel_id)
        payload = None
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                payload = None
        if (
            not isinstance(payload, dict)
            or payload.get("version") != _CACHE_VERSION
            or payload.get("novel_id") != novel_id
            or int(payload.get("last_chapter", -1)) != self._latest_chapter()
            or payload.get("correction_revision", "")
            != self.workspace.corrections.revision(novel_id)
        ):
            payload = self.rebuild(novel_id, primary_world_id)

        merged = {}
        worlds = payload.get("worlds", {})
        for world_id in dict.fromkeys(active_world_ids):
            for item in worlds.get(world_id, []):
                key = (item.get("chapter"), item.get("text"))
                current = merged.get(key)
                if current is None:
                    merged[key] = {**item, "world_ids": [world_id]}
                    continue
                current["world_ids"].append(world_id)
                current["log"] = "\n".join(filter(None, (current["log"], item["log"])))
        return sorted(merged.values(), key=_chapter_order)

    def save(self, novel_id: str, window: list[dict], *, primary_world_id: str = "W0") -> dict:
        """Persist the supplied bounded window, partitioned by its world IDs.

        Args:
            novel_id: Novel scope; e.g. ``"tcjbf"``.
            primary_world_id: Scope fallback when rebuilding a mixed-world window.
            window: Chapter item dictionaries with ``world_ids`` lists; for example,
                ``[{"chapter": "ch.00012", "text": "秦始皇下令焚书。", "log": "已记录李斯提出的焚书主张", "world_ids": ["W0"]}]``.

        Returns:
            Persisted payload mapping with version, novel ID, latest chapter,
            correction revision, and per-world chapter-item lists. For the input
            above, ``worlds["W0"]`` contains that chapter item.

        Example:
            ``payload = store.save("tcjbf", [{"chapter": "ch.00012", "text": "秦始皇下令焚书。", "log": "已记录李斯的主张", "world_ids": ["W0"]}])`` writes the versioned cache with the current correction revision."""
        if any(len(set(item.get("world_ids", []))) > 1 for item in window):
            # The combined prompt text cannot be split back into trusted
            # world-specific changes. Rebuild from the underlying records.
            return self.rebuild(novel_id, primary_world_id)
        worlds: dict[str, list[dict]] = {}
        for item in window:
            for world_id in dict.fromkeys(item.get("world_ids", [])):
                worlds.setdefault(world_id, []).append({**item, "world_ids": [world_id]})
        payload = {
            "version": _CACHE_VERSION,
            "novel_id": novel_id,
            "last_chapter": self._latest_chapter(),
            "correction_revision": self.workspace.corrections.revision(novel_id),
            "worlds": worlds,
        }
        self._write(novel_id, payload)
        return payload

    def rebuild(self, novel_id: str, primary_world_id: str) -> dict:
        """Reconstruct the latest 15 chapter windows from committed Workspace data.

        Args:
            novel_id: Novel scope for effective corrections; e.g. ``"tcjbf"``.
            primary_world_id: Fallback world ID for changes without one; e.g. ``"W0"``.

        Returns:
            Versioned payload mapping with the current chapter/revision markers and
            per-world lists reconstructed from the latest 15 committed chapters.
            Committed chapter journals supply their own scope, including chapters
            with no extract changes. Chapters without journals use extract worlds
            and the supplied fallback primary.

        Example:
            ``payload = store.rebuild("tcjbf", "W0")`` reconstructs context from the latest 15 committed chapters and effective correction records."""
        chapters = self.workspace.chapters.list_chapters()[-15:]
        worlds: dict[str, list[dict]] = {}
        for chapter in chapters:
            volume = next(
                (
                    candidate
                    for candidate in self.workspace.chapters.list_volumes()
                    if chapter in self.workspace.chapters.list_chapters(candidate)
                ),
                None,
            )
            if volume is None:
                continue
            text = self.workspace.chapters.read(chapter, volume)
            changes = self.workspace.corrections.effective_records(
                chapter,
                self.workspace.extracts,
                novel_id=novel_id,
            )
            record = self.journal.load(novel_id, volume, chapter) or {}
            chapter_primary = record.get("primary_world_id") or primary_world_id
            scoped_changes = changes_by_world(changes, chapter_primary)
            for world_id in record.get("active_world_ids", ()):
                scoped_changes.setdefault(world_id, [])
            if not scoped_changes:
                scoped_changes[chapter_primary] = []
            for world_id, items in scoped_changes.items():
                entry = {
                    "chapter": f"ch.{chapter}",
                    "text": text,
                    "log": render_chapter_log(f"ch.{chapter}", items, (world_id,)),
                    "has_text": True,
                    "world_ids": [world_id],
                }
                worlds.setdefault(world_id, []).append(entry)
        payload = {
            "version": _CACHE_VERSION,
            "novel_id": novel_id,
            "last_chapter": self._latest_chapter(),
            "correction_revision": self.workspace.corrections.revision(novel_id),
            "worlds": worlds,
        }
        self._write(novel_id, payload)
        return payload

    def _write(self, novel_id: str, payload: dict) -> None:
        """Atomically serialize a cache payload to its novel-specific JSON path.

        Args:
            novel_id: Novel ID selecting the cache file; e.g. ``"novel-a"``.
            payload: JSON-serializable versioned cache mapping, including novel ID,
            last chapter, correction revision, and per-world chapter lists.

        Returns:
            None. A temporary sibling is replaced into the target path.

        Raises:
            OSError: If directory creation, writing, or replacement fails.

        Example:
            ``store.save("tcjbf", [{"chapter": "ch.00012", "text": "秦始皇下令焚书。", "log": "已记录李斯的主张", "world_ids": ["W0"]}])`` calls ``_write`` with the generated versioned payload, which is atomically replaced at ``.novelagi/memory_sessions/tcjbf.json``."""
        path = self._path(novel_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        try:
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temporary, path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
