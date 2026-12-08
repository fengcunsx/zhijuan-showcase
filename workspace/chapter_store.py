"""ChapterStore — commit, read, and list chapter files.

Each chapter file = YAML frontmatter (ChapterMeta fields) + Markdown body.
"""

import frontmatter
from datetime import datetime
from io import BytesIO, TextIOWrapper
from typing import Any, cast

from workspace.vfs import NovelVFS
from workspace.dataclasses import ChapterMeta


class ChapterStore:
    """Persist chapter prose and frontmatter through one novel-scoped VFS.

    The store writes each chapter once and preserves the prose's edge whitespace
    that python-frontmatter otherwise strips. Serialization trims trailing LF;
    parsing handles body line endings. ``canonical_body`` predicts this stored
    form without touching the VFS.

    Args:
        vfs: Novel VFS used for chapter paths and UTF-8 files; e.g. ``vfs=vfs``.

    Example:
        The orchestrator creates ``ChapterStore(vfs)`` and uses ``commit(12, 1, text, title="雨夜旧钥匙")`` before extraction; a later ``read(12, 1)`` returns the exact committed prose."""

    def __init__(self, vfs: NovelVFS):
        """Bind chapter reads and writes to a novel's VFS.

        Args:
            vfs: Novel-scoped VFS that owns chapter path resolution; pass the ``vfs`` already held by the novel's ``WorkspaceManager``.

        Returns:
            ``None``. The instance stores the VFS for subsequent chapter operations.

        Example:
            ``store = ChapterStore(vfs)`` makes chapter 12 resolve through ``chapters/vol001/0012.md`` under that novel root."""
        self._vfs = vfs

    # ── Write ─────────────────────────────────────────────────

    def commit(self, chapter: int, volume: int, text: str,
               title: str = "", committed_at: str = "") -> ChapterMeta:
        """Create a chapter prose file and persist its frontmatter metadata.

        Args:
            chapter: Positive chapter number; e.g. ``chapter=12``.
            volume: Positive containing volume; e.g. ``volume=1``.
            text: Full prose body; e.g. ``text="林越在雨夜找到旧钥匙，决定返回旧城。"``.
            title: Optional display title; e.g. ``title="雨夜旧钥匙"``.
            committed_at: Optional ISO-8601 commit timestamp, such as ``"2026-10-08T09:30:00+08:00"``; empty text selects the current time.

        Returns:
            ``ChapterMeta`` with chapter, volume, title, body character count, commit time, and leading-newline count. Chapter 12 in volume 1 returns metadata naming those numbers and the supplied title.

        Raises:
            FileExistsError: If that chapter path already exists; committed prose is not overwritten.

        Example:
            Committing chapter 12 writes ``chapters/vol001/0012.md`` and stores the supplied prose under frontmatter. If the prose begins with two blank lines, metadata records that count so ``read(12, 1)`` restores them exactly."""
        vpath = self._vfs.chapter_path(chapter, volume)
        if self._vfs.exists(vpath):
            raise FileExistsError(f"Chapter {chapter} already exists: {vpath!r}")
        meta = ChapterMeta(
            chapter=chapter, volume=volume, title=title,
            committed_at=committed_at or datetime.now().isoformat(),
        )
        self._vfs.write_text(vpath, self._serialize_body(text, meta))
        return meta

    @classmethod
    def canonical_body(cls, text: str) -> str:
        """Predict exactly what committing then reading this prose will return.

        Uses the same serializer and parser as commit/read, including trailing
        LF trimming, frontmatter line endings and preserved edge whitespace.
        Chapter metadata does not affect the returned body. This method performs
        no file operations, clock reads or mutations to an existing chapter.

        Args:
            text: Approved source prose, with its original whitespace intact.

        Returns:
            The persisted body representation used for exact approval comparison,
            not an alternative identity for the approval request itself.
        """
        serialized = cls._serialize_body(text, ChapterMeta(1, 1))
        return cls._parse_body(cls._text_readback(serialized))

    @staticmethod
    def _text_readback(serialized: str) -> str:
        """Apply the VFS's default UTF-8 text-stream boundary without file effects.

        TextIOWrapper uses the same platform write newline translation and
        universal read newline handling as Path.write_text/read_text. Running
        those defaults in memory avoids inventing a second normalization rule.
        """
        with TextIOWrapper(BytesIO(), encoding="utf-8") as stream:
            stream.write(serialized)
            stream.seek(0)
            return stream.read()

    @classmethod
    def _serialize_body(cls, text: str, meta: ChapterMeta) -> str:
        """Encode prose and populate its metadata through the shared write codec."""
        text = text.rstrip("\n")
        meta.word_count = len(text)
        meta.leading_newlines = len(text) - len(text.lstrip("\n"))
        return frontmatter.dumps(cls._prose_post(text, meta))

    @staticmethod
    def _prose_post(text: str, meta: ChapterMeta) -> frontmatter.Post:
        """Preserve edge whitespace that frontmatter would silently strip.

        The parser controls body line endings; explicit prefix/suffix metadata
        retains edge whitespace, including Chinese indentation.
        """
        prefix_length = len(text) - len(text.lstrip())
        remainder = text[prefix_length:]
        body = remainder.rstrip()
        meta.leading_whitespace = text[:prefix_length]
        meta.trailing_whitespace = remainder[len(body):]
        return frontmatter.Post(body, **meta.__dict__)

    # ── Read ──────────────────────────────────────────────────

    def read(self, chapter: int, volume: int) -> str:
        """Read a chapter's prose body and restore recorded leading blank lines.

        Args:
            chapter: Chapter number; e.g. ``chapter=12``.
            volume: Containing volume number; e.g. ``volume=1``.

        Returns:
            Complete chapter body in the store's canonical representation.
            New files preserve edge whitespace; older files restore the
            legacy leading-newline count without requiring migration.

        Raises:
            FileNotFoundError: If the chapter file is absent.
            ValueError: If explicit edge-whitespace metadata is not textual.

        Example:
            After committing chapter 12 in volume 1, ``store.read(12, 1)`` returns the exact prose string, including its original leading blank lines, for the extraction/orchestration step."""
        vpath = self._vfs.chapter_path(chapter, volume)
        return self._parse_body(self._vfs.read_text(vpath))

    @staticmethod
    def _parse_body(raw: str) -> str:
        """Decode persisted prose, rejecting non-text edge-whitespace metadata."""
        post = frontmatter.loads(raw)
        prefix = post.metadata.get("leading_whitespace")
        if prefix is not None:
            suffix = post.metadata.get("trailing_whitespace", "")
            if not isinstance(prefix, str) or not isinstance(suffix, str):
                raise ValueError("chapter edge whitespace metadata must be strings")
            return prefix + post.content + suffix
        leading_newlines = int(cast(Any, post.metadata.get("leading_newlines", 0) or 0))
        return "\n" * leading_newlines + post.content

    def read_meta(self, chapter: int, volume: int) -> ChapterMeta:
        """Read typed metadata from a chapter's frontmatter.

        Args:
            chapter: Chapter number; e.g. ``chapter=12``.
            volume: Containing volume number; e.g. ``volume=1``.

        Returns:
            ``ChapterMeta`` populated from the stored frontmatter, including chapter/volume/title, word count, commit time, and preserved leading-newline count.

        Raises:
            FileNotFoundError: If the chapter file is absent.
            TypeError: If frontmatter fields cannot initialize ``ChapterMeta``.

        Example:
            After the orchestrator commits chapter 12 as ``"雨夜旧钥匙"``, ``store.read_meta(12, 1)`` returns metadata for chapter 12 without reading it as a summary or graph extract."""
        vpath = self._vfs.chapter_path(chapter, volume)
        raw = self._vfs.read_text(vpath)
        # The external YAML decoder types metadata values as object. Preserve
        # the existing dataclass-constructor contract at this decoding boundary.
        return ChapterMeta(**cast(Any, frontmatter.loads(raw).metadata))

    # ── List ──────────────────────────────────────────────────

    def list_chapters(self, volume: int | None = None) -> list[int]:
        """List stored chapter numbers, optionally limited to one volume.

        Args:
            volume: Optional one-based volume number; ``None`` searches all volumes.

        Returns:
            Sorted ``list[int]``. With chapter files 1, 2, and 12 in volume 1, returns ``[1, 2, 12]``.

        Example:
            During volume-1 completion checking, ``store.list_chapters(volume=1)`` returns only that volume's committed chapter numbers."""
        if volume is not None:
            vpaths = self._vfs.list_dir(
                f"chapters/vol{volume:03d}", "[0-9][0-9][0-9][0-9].md"
            )
            result: list[int] = []
            for vp in vpaths:
                stem = vp.rsplit("/", 1)[-1]
                result.append(int(stem.replace(".md", "")))
            return sorted(result)
        result = []
        for vol in self.list_volumes():
            result.extend(self.list_chapters(vol))
        return sorted(result)

    def list_volumes(self) -> list[int]:
        """List the volume numbers with chapter directories in this workspace.

        Returns:
            Sorted ``list[int]``; for directories ``vol001`` and ``vol012``, returns ``[1, 12]``.

        Example:
            The workspace manager uses ``store.list_volumes()`` to find the latest volume before refreshing the novel's current-state counters."""
        return self._vfs.list_volumes()

    def latest_chapter(self) -> int | None:
        """Return the greatest chapter number found across stored volumes.

        Returns:
            Greatest chapter as ``int``, or ``None`` when no chapter file is present. If volume 1 has chapter 12 and volume 2 has chapter 50, returns ``50``.

        Example:
            ``store.latest_chapter()`` supplies the current chapter counter; a newly initialized workspace returns ``None`` until the first prose file is committed."""
        chapters = self.list_chapters()
        return chapters[-1] if chapters else None

    def chapter_count(self, volume: int | None = None) -> int:
        """Count stored chapter files across all volumes or within one volume.

        Args:
            volume: Optional one-based volume filter; e.g. ``volume=1``.

        Returns:
            Nonnegative ``int`` count. If volume 1 contains chapters 1, 2, and 12, ``chapter_count(1)`` returns ``3``; the unfiltered form includes chapters from every volume.

        Example:
            The memory refresh step uses ``chapter_count()`` to set the aggregate ``total_chapters`` counter after a chapter commit."""
        return len(self.list_chapters(volume))
