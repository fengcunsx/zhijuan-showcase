"""SummaryStore — read and write chapter summaries, volume summaries, and overview."""

import frontmatter

from workspace.vfs import NovelVFS
from workspace.dataclasses import ChapterSummaryMeta, EntityMention, VolumeSummaryMeta


class SummaryStore:
    """Read and write chapter, volume, and novel-wide human-readable summary projections.

    Chapter summary frontmatter stores chapter/volume identity plus resolved entity
    mentions and storyline IDs. The Markdown body holds prose used to prepare later
    chapters.

    Args:
        vfs (NovelVFS): Novel-scoped VFS for summary paths. For the ``tcjbf`` novel,
        pass the same VFS used by its ``WorkspaceManager``.

    Example:
        After chapter 12 extraction resolves 林越 and advances ``missing-sister``,
        the orchestrator calls
        ``store.commit_chapter_summary(12, 1, "林越在旧宅找到陌生钥匙，开始追查旧码头。", title="旧宅来客", entities=[EntityMention("entity-linyue", "林越")], storylines_touched=["missing-sister"])``.
        A later chapter-context read uses that committed Markdown and metadata."""

    def __init__(self, vfs: NovelVFS):
        """Bind summary files to the workspace VFS.

        Args:
            vfs: Novel VFS used for chapter, volume, and overview summary paths; pass the existing VFS from this novel's ``WorkspaceManager``.

        Returns:
            ``None``. All summary paths are resolved through this VFS.

        Example:
            ``store = SummaryStore(vfs)`` reads chapter 12's summary from ``summaries/chapter/0012.md`` under the novel root."""
        self._vfs = vfs

    # ── Chapter summaries ────────────────────────────────────

    def commit_chapter_summary(
        self, chapter: int, volume: int, text: str,
        entities: list[EntityMention] | None = None,
        storylines_touched: list[str] | None = None,
        title: str = "", committed_at: str = "",
    ) -> None:
        """Create one chapter summary with entity and storyline metadata.

        Args:
            chapter: Summarized chapter; e.g. ``chapter=12``.
            volume: Containing volume; e.g. ``volume=1``.
            text: Markdown summary body; e.g. ``text="林越在雨夜找到旧钥匙，决定返回旧城。"``.
            entities: Optional graph mentions for entities resolved from this chapter, such as ``[EntityMention("entity-linyue", "林越")]``.
            storylines_touched: Optional storyline IDs advanced or referenced, such as ``["missing-sister"]``.
            title: Optional summary heading; e.g. ``title="雨夜旧钥匙"``.
            committed_at: Optional ISO-8601 commit timestamp, such as ``"2026-10-08T09:30:00+08:00"``.

        Returns:
            ``None`` after writing the Markdown body and typed summary frontmatter to the chapter's summary path.

        Raises:
            FileExistsError: If a summary file for that chapter already exists.

        Example:
            After chapter 12's prose and extraction are committed, ``store.commit_chapter_summary(12, 1, "林越在旧宅找到陌生钥匙，开始追查旧码头。", [EntityMention("entity-linyue", "林越")], ["missing-sister"], title="旧宅来客", committed_at="2026-10-08T09:30:00+08:00")`` creates the context projection for later chapters."""
        vpath = self._vfs.chapter_summary_path(chapter)
        if self._vfs.exists(vpath):
            raise FileExistsError(f"Chapter summary {chapter} already exists: {vpath!r}")
        text = text.rstrip("\n")
        meta = ChapterSummaryMeta(
            chapter=chapter, volume=volume, title=title,
            entities=entities or [],
            storylines_touched=storylines_touched or [],
        )
        post = frontmatter.Post(text, **_dataclass_to_metadata(meta))
        self._vfs.write_text(vpath, frontmatter.dumps(post))

    def read_chapter_summary(self, chapter: int) -> tuple[ChapterSummaryMeta, str]:
        """Read the typed metadata and Markdown body for one chapter summary.

        Args:
            chapter: Chapter whose summary is requested; e.g. ``chapter=12``.

        Returns:
            Tuple ``(ChapterSummaryMeta, str)`` containing chapter/volume/title/entity/storyline metadata and the summary body.

        Raises:
            FileNotFoundError: If that chapter's summary file does not exist.

        Example:
            After chapter 12 is summarized, ``meta, body = read_chapter_summary(12)`` returns the typed reference to volume 1 and the prose summary used when building chapter 13 context."""
        vpath = self._vfs.chapter_summary_path(chapter)
        raw = self._vfs.read_text(vpath)
        post = frontmatter.loads(raw)
        return _metadata_to_dataclass(post.metadata, ChapterSummaryMeta), post.content

    def read_chapter_summary_text(self, chapter: int) -> str:
        """Read only the Markdown body of a chapter summary.

        Args:
            chapter: Chapter whose summary body is requested; e.g. ``chapter=12``.

        Returns:
            Summary body as ``str`` without frontmatter.

        Raises:
            FileNotFoundError: If the chapter summary does not exist.

        Example:
            ``read_chapter_summary_text(12)`` returns only ``"林越在雨夜找到旧钥匙，决定返回旧城。"`` for the chapter-12 summary, so context code can rank summaries without carrying metadata fields."""
        vpath = self._vfs.chapter_summary_path(chapter)
        raw = self._vfs.read_text(vpath)
        return frontmatter.loads(raw).content

    def read_chapter_summary_meta(self, chapter: int) -> ChapterSummaryMeta:
        """Read only typed frontmatter for one chapter summary.

        Args:
            chapter: Chapter whose metadata is requested; e.g. ``chapter=12``.

        Returns:
            ``ChapterSummaryMeta`` with the stored chapter, volume, title, entity mentions, and touched storyline IDs.

        Raises:
            FileNotFoundError: If the chapter summary does not exist.

        Example:
            The chapter-context builder uses ``read_chapter_summary_meta(12)`` when it needs chapter-12's volume/entity references without loading its Markdown body."""
        vpath = self._vfs.chapter_summary_path(chapter)
        raw = self._vfs.read_text(vpath)
        return _metadata_to_dataclass(
            frontmatter.loads(raw).metadata, ChapterSummaryMeta
        )

    def list_chapter_summaries(self) -> list[int]:
        """List chapter numbers whose summary Markdown files exist.

        Returns:
            Sorted ``list[int]``; summary files for chapters 8, 11, and 12 yield ``[8, 11, 12]``.

        Example:
            Preparing chapter 13, WorkspaceManager uses this list to select only summaries strictly earlier than 13."""
        vpaths = self._vfs.list_dir("summaries/chapter", "[0-9][0-9][0-9][0-9].md")
        result: list[int] = []
        for vp in vpaths:
            stem = vp.rsplit("/", 1)[-1]
            result.append(int(stem.replace(".md", "")))
        return sorted(result)

    def read_range(self, start: int, end: int) -> list[tuple[int, str]]:
        """Read summary bodies for an inclusive chapter-number range.

        Args:
            start: First chapter included; e.g. ``start=12``.
            end: Last chapter included; e.g. ``end=12``.

        Returns:
            Ordered summary body records for chapters in the inclusive range that have summary files.

        Example:
            ``read_range(8, 12)`` supplies the volume-summary workflow with available chapter summaries from chapters 8 through 12, in chapter order."""
        result: list[tuple[int, str]] = []
        for ch in self.list_chapter_summaries():
            if start <= ch <= end:
                result.append((ch, self.read_chapter_summary_text(ch)))
        return result

    # ── Volume summaries ─────────────────────────────────────

    def commit_volume_summary(self, meta: VolumeSummaryMeta, body: str) -> None:
        """Write or replace a volume summary and its typed metadata.

        Args:
            meta: Volume summary metadata identifying the volume and inclusive source range, such as ``VolumeSummaryMeta(1, "旧城篇", (1, 12), status="written", entities=[EntityMention("entity-linyue", "林越")], storylines_touched=["missing-sister"])``.
            body: Markdown summary text; e.g. ``body="林越在雨夜找到旧钥匙，决定返回旧城。"``.

        Returns:
            ``None`` after writing the volume summary projection.

        Example:
            Once volume 1's chapter range is complete, the summarization workflow writes its consolidated events through ``commit_volume_summary(meta, body)``; later chapter context reads the stored volume summary."""
        vpath = self._vfs.volume_summary_path(meta.volume)
        body = body.rstrip("\n")
        post = frontmatter.Post(body, **_dataclass_to_metadata(meta))
        self._vfs.write_text(vpath, frontmatter.dumps(post))

    def read_volume_summary(self, volume: int) -> tuple[VolumeSummaryMeta, str]:
        """Read a volume summary's typed metadata and body.

        Args:
            volume: One-based volume number; e.g. ``volume=1``.

        Returns:
            Tuple ``(VolumeSummaryMeta, str)`` with the volume metadata and Markdown summary.

        Raises:
            FileNotFoundError: If the volume summary is absent.

        Example:
            While preparing chapter 13 in volume 1, ``read_volume_summary(1)`` returns the volume-level recap alongside the recent chapter summaries."""
        vpath = self._vfs.volume_summary_path(volume)
        raw = self._vfs.read_text(vpath)
        post = frontmatter.loads(raw)
        return _metadata_to_dataclass(post.metadata, VolumeSummaryMeta), post.content

    def list_volume_summaries(self) -> list[int]:
        """List volume numbers whose summary files exist.

        Returns:
            Sorted ``list[int]``; volume summary files for volumes 1 and 3 return ``[1, 3]``.

        Example:
            Memory refresh checks ``list_volume_summaries()`` to know which volume-level recaps are available in the workspace."""
        vpaths = self._vfs.list_dir("summaries/volume", "vol[0-9][0-9][0-9].md")
        result: list[int] = []
        for vp in vpaths:
            stem = vp.rsplit("/", 1)[-1]
            result.append(int(stem.replace("vol", "").replace(".md", "")))
        return sorted(result)

    # ── Overview ─────────────────────────────────────────────

    def commit_overview(self, text: str) -> None:
        """Replace the novel-wide overview summary body.

        Args:
            text: Complete overview Markdown; e.g. ``text="林越在雨夜找到旧钥匙，决定返回旧城。"``.

        Returns:
            ``None`` after the overview file is written.

        Example:
            After consolidating several volume summaries, the memory workflow calls ``commit_overview(text)`` to refresh ``summaries/overview.md`` for later context reads."""
        self._vfs.write_text(self._vfs.overview_path(), text)

    def read_overview(self) -> str:
        """Read the novel-wide overview Markdown body.

        Returns:
            Overview text as ``str``.

        Raises:
            FileNotFoundError: If the overview file is not initialized.

        Example:
            A planning step reads ``read_overview()`` before constructing chapter context so the model receives the durable whole-novel recap."""
        return self._vfs.read_text(self._vfs.overview_path())


def _dataclass_to_metadata(dc) -> dict:
    """Convert typed summary metadata to frontmatter-safe fields.

    Args:
        dc: ``ChapterSummaryMeta`` or ``VolumeSummaryMeta`` dataclass to serialize. A chapter-12 metadata object may include ``EntityMention("entity-linyue", "林越")``; a volume object may include ``chapter_range=(1, 12)``.

    Returns:
        Mapping containing serializable primitive/list values suitable for YAML frontmatter. Tuple-valued chapter ranges are represented in the frontmatter-safe form expected by the corresponding dataclass reader.

    Example:
        Committing chapter 12 converts its ``ChapterSummaryMeta`` before ``frontmatter.dumps`` so entity and storyline references persist with the prose summary."""
    d = {}
    for field_name, field_value in dc.__dict__.items():
        if field_name == "entities":
            d[field_name] = [
                e.__dict__ if isinstance(e, EntityMention) else e for e in field_value
            ]
        elif field_name == "chapter_range" and field_value is not None:
            d[field_name] = list(field_value)
        else:
            d[field_name] = field_value
    return d


def _metadata_to_dataclass(metadata: dict, cls):
    """Restore typed summary metadata from parsed frontmatter.

    Args:
        metadata: Parsed frontmatter mapping with fields required by the selected summary dataclass; for example, chapter 12 metadata has ``chapter=12``, ``volume=1``, and ``entities=[{"uid": "entity-linyue", "name": "林越"}]``.
        cls: ``ChapterSummaryMeta`` for chapter files or ``VolumeSummaryMeta`` for volume files; nested entity mappings become ``EntityMention`` instances and list chapter ranges become tuples.

    Returns:
        Instance of ``cls`` with nested ``entities`` dictionaries converted to
        ``EntityMention`` objects. For ``VolumeSummaryMeta``, a JSON list in
        ``chapter_range`` becomes a two-integer tuple.

    Example:
        ``_metadata_to_dataclass({"chapter": 12, "volume": 1, "title": "旧宅来客", "entities": [{"uid": "entity-linyue", "name": "林越"}], "storylines_touched": ["missing-sister"]}, ChapterSummaryMeta)``
        returns ``ChapterSummaryMeta(chapter=12, volume=1, title="旧宅来客", entities=[EntityMention(uid="entity-linyue", name="林越")], storylines_touched=["missing-sister"])``.
        For a volume frontmatter mapping with ``chapter_range=[1, 12]``,
        ``_metadata_to_dataclass({"volume": 1, "title": "旧城篇", "chapter_range": [1, 12], "status": "written", "entities": [{"uid": "entity-linyue", "name": "林越"}], "storylines_touched": ["missing-sister"], "word_count": 52000}, VolumeSummaryMeta)``
        restores ``chapter_range=(1, 12)`` and the same typed entity mention."""
    md = dict(metadata)
    if "entities" in md:
        md["entities"] = [
            EntityMention(**e) if isinstance(e, dict) else e for e in md["entities"]
        ]
    if "chapter_range" in md and isinstance(md["chapter_range"], list):
        md["chapter_range"] = tuple(md["chapter_range"])
    return cls(**md)
