"""WorkspaceManager — per-novel workspace orchestrator.

Assembles all stores and exposes cross-store coordination operations.
Does NOT hold a reference to the graph MemorySystem — graph ops are the caller's responsibility.
"""

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
from time import sleep
from typing import Callable

from yaml import YAMLError

from graphMemory.models.merge_projection import NOVEL_MERGE_SCOPE, merged_reference_maps
from workspace.vfs import NovelVFS
from workspace.chapter_store import ChapterStore
from workspace.summary_store import SummaryStore
from workspace.extract_store import ExtractStore
from workspace.correction_store import CorrectionStore
from workspace.foreshadowing_store import ForeshadowingStore
from workspace.wiki_repair import StructuredWikiRepair
from workspace.storyline_store import StorylineStore
from workspace.outline_store import OutlineStore
from workspace.settings_store import SettingsStore
from workspace.author_documents import AuthorDocumentStore
from workspace.memory_doc_store import MemoryDocStore
from workspace.author_files import AuthorFileStore
from workspace.dataclasses import ChapterMeta, MemoryDocState


def _publish_tree(source: Path, destination: Path, *, wait: Callable[[float], None]) -> None:
    """Retry short Windows sharing violations without replacing another writer.

    A recently removed empty directory may still be held by an open handle.
    Retry only the final rename. On a competing destination or persistent
    permission failure propagate the original OS error for caller cleanup.
    """
    for delay in (0.02, 0.05, 0.1, 0.2, None):
        try:
            source.rename(destination)
            return
        except PermissionError as error:
            if delay is None or getattr(error, "winerror", None) not in {5, 32} or destination.exists():
                raise
            wait(delay)


@dataclass(frozen=True)
class _WorkspaceRollbackPlan:
    """Immutable inventory of file projections and outline state affected by rollback.

    The plan resolves every target before deletion starts. Chapter/extract/summary pairs retain their chapter number alongside the absolute path so the public report can identify removed projections; volume summaries are tracked separately.

    Attributes:
        chapter_files: ``(chapter, absolute_path)`` pairs for prose files to remove; shape ``tuple[tuple[int, Path], ...]``. Rolling back from chapter 12 can include ``(12, manager.vfs.resolve("chapters/vol001/0012.md"))``.
        extract_files: Chapter/path pairs for raw extraction files; shape ``tuple[tuple[int, Path], ...]``; e.g. chapter 12's ``extracts/0012.json``.
        summary_files: Chapter/path pairs for chapter summaries; shape ``tuple[tuple[int, Path], ...]``; e.g. ``summaries/chapter/0012.md``.
        volume_summary_files: Absolute paths to affected volume summaries; shape ``tuple[Path, ...]``; e.g. the summary for a volume containing chapter 12.
        outline_statuses_reverted: Number of written volume outline statuses that rollback reopens; shape ``int``.

    Example:
        Planning a rollback from chapter 12 records its chapter file, extract, and summary paths before any are deleted; it also includes the volume summary and count of written outline volumes whose range starts at or after 12.

    Args:
        chapter_files: Pre-resolved chapter prose deletion targets with chapter numbers; shape ``tuple[tuple[int, Path], ...]``.
        extract_files: Pre-resolved extract deletion targets with chapter numbers; shape ``tuple[tuple[int, Path], ...]``.
        summary_files: Pre-resolved chapter-summary targets with chapter numbers; shape ``tuple[tuple[int, Path], ...]``.
        volume_summary_files: Pre-resolved volume-summary targets; shape ``tuple[Path, ...]``.
        outline_statuses_reverted: Count of written outline statuses covered by the rollback; shape ``int``."""

    chapter_files: tuple[tuple[int, Path], ...]
    extract_files: tuple[tuple[int, Path], ...]
    summary_files: tuple[tuple[int, Path], ...]
    volume_summary_files: tuple[Path, ...]
    outline_statuses_reverted: int


class WorkspaceManager:
    """Coordinate the filesystem-backed stores for one novel workspace.

    This is the application-facing owner for chapters, summaries, extracts, corrections, foreshadowing, storylines, outlines, settings, and the human-readable memory document. It does not own a GraphMemory connection; callers coordinate graph mutations separately.

    Args:
        workspace_root: Root path for one novel; e.g. ``workspace_root=Path("novels/tcjbf")``.

    Attributes:
        vfs: Novel-scoped VFS that constrains virtual paths to the workspace root.
        chapters: Chapter prose and frontmatter store.
        summaries: Chapter and volume summary store.
        extracts: Immutable per-chapter ChangeRecord store.
        corrections: Append-only correction store.
        foreshadowing: Foreshadowing lifecycle store.
        storylines: Storyline state and beat store.
        outline: Book/volume outline store.
        settings: World and settings store.
        author_documents: Typed, revision-guarded author document facade over
            settings categories, world descriptions and book/volume outlines.
        memory: Human-readable memory document store.

    Example:
        The chapter-writing composition creates ``WorkspaceManager(Path("novels/tcjbf"))`` and passes it to the orchestration layer; that manager can commit chapter 12 to ``chapters/vol001/0012.md`` while graph writes remain explicitly owned by GraphMemory services."""

    def __init__(self, workspace_root: str | Path):
        """Construct the VFS and the stores scoped to one novel root.

        Args:
            workspace_root: Filesystem root for this novel; e.g. ``workspace_root=Path("novels/tcjbf")``.

        Returns:
            ``None``. Store facades are available as attributes on the constructed manager.

        Example:
            ``manager = WorkspaceManager(Path("novels/tcjbf"))`` creates its chapter, summary, extraction, correction, foreshadowing, storyline, outline, settings, and memory stores over the same VFS root."""
        self.vfs = NovelVFS(workspace_root)
        self.chapters = ChapterStore(self.vfs)
        self.summaries = SummaryStore(self.vfs)
        self.extracts = ExtractStore(self.vfs)
        self.corrections = CorrectionStore(self.vfs)
        self.foreshadowing = ForeshadowingStore(self.vfs)
        self.wiki_repair = StructuredWikiRepair(self.vfs)
        self.storylines = StorylineStore(self.vfs)
        self.outline = OutlineStore(self.vfs)
        self.settings = SettingsStore(self.vfs)
        self.author_documents = AuthorDocumentStore(self)
        self.author_files = AuthorFileStore(self.vfs)
        self.memory = MemoryDocStore(self.vfs)

    # ══════════════════════════════════════════════════════════
    #  Workspace lifecycle
    # ══════════════════════════════════════════════════════════

    def init_workspace(self, novel_title: str = "") -> None:
        """Create the workspace layout and optionally set its display title.

        Args:
            novel_title: Optional title written into memory frontmatter; e.g. ``novel_title="林越"``.

        Returns:
            ``None``. Required directories and missing starter files are initialized; existing documents remain intact. When a title is supplied, the memory frontmatter is updated while its human-authored body is preserved.

        Example:
            ``manager.init_workspace("雨夜行记")`` creates the new novel's standard folders and sets ``novel_title``; running it again does not replace an editor-authored outline or memory body."""
        root = self.vfs.root
        if not root.exists() or not any(root.iterdir()):
            self._publish_new(novel_title)
            return
        self._initialize_files(novel_title)

    def _publish_new(self, title: str) -> None:
        """Publish one validated tree by same-parent rename, never merge with a competing writer.

        An explicitly supplied empty directory is removed only after staging
        succeeds. Restore an empty destination on a failed Windows rename.
        """
        from tempfile import TemporaryDirectory

        root = self.vfs.root
        root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root.parent, prefix=".novel-init-") as scratch:
            staged = WorkspaceManager(Path(scratch) / "tree")
            staged._initialize_files(title)
            staged._require_valid()
            empty = root.exists()
            if empty:
                root.rmdir()
            try:
                _publish_tree(staged.vfs.root, root, wait=sleep)
            except OSError:
                if empty:
                    root.mkdir(exist_ok=True)
                raise

    def _initialize_files(self, novel_title: str) -> None:
        self.vfs.init_workspace()
        if novel_title:
            state = self.memory.read_state() or MemoryDocState()
            state.novel_title = novel_title
            self.memory.inject_state(state)

    def validate_workspace(self) -> list[str]:
        """Report required workspace directories and template files that are missing.

        Returns:
            ``list[str]`` of human-readable missing paths. An initialized workspace returns ``[]``; if the world registry is missing, one entry is ``"missing file: settings/worlds.yaml"``.

        Example:
            Immediately after ``manager.init_workspace()``, ``manager.validate_workspace()`` returns ``[]``. If ``settings/worlds.yaml`` is later removed, the result names that file so workspace setup can be repaired."""
        return [f"missing {kind}: {relative}" for kind, relative in self._layout()
                if not self._has_entry(kind, relative)]

    def _layout(self):
        for directory in ("memory", "outline", "foreshadowing", "settings", "storylines",
                          "chapters", "summaries/chapter", "summaries/volume", "extracts"):
            yield "directory", directory
        for name in (self.vfs.memory_path(), self.vfs.outline_path(), self.vfs.foreshadowing_path(),
                     self.vfs.settings_index_path(), self.vfs.worlds_path(), self.vfs.next_chapter_plan_path()):
            yield "file", name

    def _has_entry(self, kind: str, name: str) -> bool:
        path = self.vfs.root
        for part in Path(name).parts:
            path = path / part
            if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                raise ValueError(f"工作区必要路径不能经过链接：{name}")
        return path.is_dir() if kind == "directory" else path.is_file()

    def _require_valid(self) -> None:
        issues = self.validate_workspace()
        if issues:
            raise ValueError(f"工作区不完整：{issues}")

    def _check_repair_sources(self) -> None:
        """Refuse directory repair on unreadable novel metadata, without rewriting it."""
        if self.memory.read_state() is None:
            raise ValueError("无法识别 memory/memory.md 的小说信息，未自动修复目录。")
        for name in (self.vfs.worlds_path(), self.vfs.foreshadowing_path()):
            try:
                rows = self.vfs.read_yaml(name)
            except (YAMLError, UnicodeError) as error:
                raise ValueError(f"工作区文件无法解析，请核对 {name}。") from error
            if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                raise ValueError(f"工作区文件结构异常，请核对 {name}。")

    def open_existing(self) -> None:
        """Recognize an existing novel before creating missing empty directories.

        Raises:
            ValueError: Required files or parent types are wrong. Preflight all
                paths before writing. Never replace files or recreate templates.
        """
        missing = []
        for kind, name in self._layout():
            if self._has_entry(kind, name):
                continue
            target = self.vfs.root / name
            if kind == "file" or target.exists() or (target.parent.exists() and not target.parent.is_dir()):
                raise ValueError(f"目录不是完整的小说工作区，请核对 {name}，未自动改写文件。")
            missing.append(name)
        if missing:
            self._check_repair_sources()
        for name in missing:
            self.vfs.ensure_dir(name)
        self._require_valid()

    # ══════════════════════════════════════════════════════════
    #  Chapter commit steps (called by upper agent loop)
    # ══════════════════════════════════════════════════════════

    def step_commit_text(self, chapter: int, volume: int,
                         text: str, title: str = "") -> ChapterMeta:
        """Commit chapter prose and its metadata through ChapterStore.

        Args:
            chapter: Positive chapter number; e.g. ``chapter=12``.
            volume: Positive containing volume; e.g. ``volume=1``.
            text: Full chapter prose; e.g. ``text="林越在雨夜找到旧钥匙，决定返回旧城。"``.
            title: Optional chapter title; e.g. ``title="雨夜旧钥匙"``.

        Returns:
            ``ChapterMeta`` describing the committed text, including chapter/volume/title, body word count, commit timestamp, and preserved leading-newline count. For the example, ``chapter=12``, ``volume=1``, and ``title="雨夜旧钥匙"``.

        Raises:
            FileExistsError: If that chapter file already exists; this step does not overwrite committed prose.

        Example:
            ``meta = manager.step_commit_text(12, 1, "林越在雨夜找到旧钥匙，决定返回旧城。", "雨夜旧钥匙")`` commits the chapter body and returns its metadata for the later extraction/summary steps."""
        return self.chapters.commit(chapter, volume, text, title=title)

    def step_commit_extract(self, chapter: int, records: list) -> None:
        """Persist one chapter's raw ChangeRecord extraction increment.

        Args:
            chapter: Chapter whose graph extraction was produced; e.g. ``chapter=12``.
            records: Decoded ``ChangeRecord`` instances for that chapter.

        Returns:
            ``None``. ExtractStore stores one immutable raw extract file for the chapter with stable per-record sequence/identity envelopes.

        Raises:
            FileExistsError: If an extract for the chapter already exists.

        Example:
            ``from graphMemory.models.change_records import EntityCreated``
            ``manager.step_commit_extract(12, [EntityCreated(novel_id="tcjbf", uid="entity-linyue", name="林越", type="人物", world_id="W0", summary="调查旧城谜案的记者。")])`` stores chapter 12's newly extracted entity as an immutable raw record; later corrections are layered over that extract."""
        self.extracts.commit(chapter, records)

    def sync_novel_merge_references(self, changes, *, novel_id: str) -> tuple[tuple[str, ...], list[dict]]:
        """Bind effective extracts and Wiki structured references to a novel merge.

        The caller owns the same Workspace checkpoint as the triggering graph
        mutation. A failure leaves rollback to that caller.

        Returns:
            Merge evidence paths and the Wiki receipts of rewritten references.
        """
        paths = self.corrections.record_novel_merges(changes, novel_id=novel_id)
        if not paths:
            return (), []
        references = merged_reference_maps(self.corrections.novel_merges(novel_id), "")[NOVEL_MERGE_SCOPE]
        return paths, self.wiki_repair.rebind_entity_uids(references.resolve_entity)

    def step_commit_summary(self, chapter: int, volume: int,
                            text: str, entities: list,
                            storylines_touched: list[str] | None = None,
                            title: str = "") -> None:
        """Commit a chapter summary with stable entity and storyline references.

        Args:
            chapter: Chapter summarized; e.g. ``chapter=12``.
            volume: Containing volume; e.g. ``volume=1``.
            text: Markdown summary body; e.g. ``text="林越在雨夜找到旧钥匙，决定返回旧城。"``.
            entities: EntityMention references, each carrying a stable graph UID and display name; e.g. ``[EntityMention("entity-linyue", "林越")]``.
            storylines_touched: Optional storyline IDs advanced in this chapter; e.g. ``["romance_lc_lmt"]``.
            title: Optional summary title; e.g. ``title="雨夜旧钥匙"``.

        Returns:
            ``None`` after the chapter summary and its entity/storyline references have been committed.

        Raises:
            FileExistsError: If this chapter summary already exists.

        Example:
            ``from workspace.dataclasses import EntityMention``
            ``manager.step_commit_summary(12, 1, "林越在雨夜找到旧钥匙，决定返回旧城。", [EntityMention("entity-linyue", "林越")], ["romance_lc_lmt"], "雨夜旧钥匙")`` writes chapter 12's summary with UID-based entity metadata and the touched storyline ID."""
        self.summaries.commit_chapter_summary(
            chapter=chapter, volume=volume, text=text, title=title,
            entities=entities, storylines_touched=storylines_touched,
        )

    def step_advance_storylines(self, chapter: int,
                                updates: list[dict]) -> None:
        """Append current-chapter beats to the named storyline records.

        Args:
            chapter: Commit chapter assigned to each new beat; e.g. ``chapter=12``.
            updates: List of mappings containing ``storyline_id``, ``new_beats`` (``StorylineBeat`` objects), and optional replacement ``current_state``, ``open_hook``, or ``status``; e.g. one ``romance_lc_lmt`` update with a chapter beat.

        Returns:
            ``None``. Each update is delegated to StorylineStore and rewrites that storyline's projection.

        Example:
            ``from workspace.dataclasses import StorylineBeat``
            ``manager.step_advance_storylines(12, [{"storyline_id": "romance_lc_lmt", "new_beats": [StorylineBeat(12, "林越决定返回旧城核实钥匙来历")], "current_state": "林越带着旧钥匙返回旧城。"}])`` appends that beat and updates only the named storyline."""
        for u in updates:
            self.storylines.advance(
                storyline_id=u["storyline_id"],
                new_beats=u["new_beats"],
                commit_chapter=chapter,
                current_state=u.get("current_state"),
                open_hook=u.get("open_hook"),
                status=u.get("status"),
            )

    def step_update_foreshadowing(self, chapter: int,
                                  add: list | None = None,
                                  pay: list[str] | None = None,
                                  abandon: list[tuple[str, str]] | None = None,
                                  ) -> None:
        """Apply clue additions, payments, and abandonments for one chapter.

        Args:
            chapter: Chapter where a clue is paid or abandoned; e.g. ``chapter=12``.
            add: Optional new ``Foreshadow`` records.
            pay: Optional list of clue IDs resolved by this chapter; e.g. ``pay=["forge_skill"]``.
            abandon: Optional ``(id, reason)`` pairs.

        Returns:
            ``None``. Existing matching clues are updated; missing IDs in payment/abandonment lists are skipped.

        Example:
            Chapter 55 pays the ``forge_skill`` clue planted in chapter 52 with ``step_update_foreshadowing(55, pay=["forge_skill"])``; the clue store records chapter 55 as its payoff chapter."""
        for fs in (add or []):
            self.foreshadowing.add(fs)
        for fs_id in (pay or []):
            if self.foreshadowing.get(fs_id):
                self.foreshadowing.pay(fs_id, chapter)
        for fs_id, reason in (abandon or []):
            if self.foreshadowing.get(fs_id):
                self.foreshadowing.abandon(fs_id, chapter, reason)

    def step_update_outline(self, chapter: int, volume: int) -> None:
        """Mark a complete volume as written and clear the next-chapter plan.

        Args:
            chapter: Current chapter accepted for the orchestration step contract; e.g. ``chapter=12``.
            volume: Volume whose outline status is checked; e.g. ``volume=1``.

        Returns:
            ``None``. The volume becomes ``written`` only if its outline range exists and every chapter in that range is stored. The next-chapter plan is cleared by this step regardless of whether the volume was complete.

        Example:
            After the final chapter in volume 1 is committed, ``step_update_outline(12, 1)`` marks volume 1 written when its full range is present and clears the plan that applied before the commit."""
        if self._is_volume_complete(volume):
            try:
                self.outline.update_status("volume", "written", volume=volume)
            except ValueError:
                pass
        self.outline.write_next_plan("")

    def step_sync_worlds(self, worlds: list) -> None:
        """Replace the Workspace world registry with the supplied world definitions.

        Args:
            worlds: World objects or mappings accepted by SettingsStore; for a single-world novel, use a mapping with ``world_id="W0"``, its label, and description.

        Returns:
            ``None``. SettingsStore projects the values to its world-registry schema and persists them in ``settings/worlds.yaml``.

        Example:
            For a single-world novel, ``step_sync_worlds([{"world_id": "W0", "label": "主世界", "description": "单线小说的主世界"}])`` replaces the registry with the primary world definition used by Workspace reads."""
        self.settings.sync_worlds(worlds)

    def step_refresh_memory(self, chapter: int) -> None:
        """Recompute Workspace counters and inject them into memory frontmatter.

        Args:
            chapter: Chapter associated with the caller's commit step; e.g. ``chapter=12``.

        Returns:
            ``None``. MemoryDocStore refreshes managed frontmatter counters and timestamp while preserving the human-authored body of ``memory/memory.md``.

        Example:
            After chapter 12 prose, extraction, and summary are committed, ``step_refresh_memory(12)`` updates current chapter/volume and story counts from the stores without replacing the author's memory notes."""
        state = self.get_current_state()
        self.memory.inject_state(state)

    # ══════════════════════════════════════════════════════════
    #  Rollback (file layer only)
    # ══════════════════════════════════════════════════════════

    def rollback_files_to(self, chapter: int) -> dict:
        """Remove Workspace chapter projections at or after a chapter boundary.

        The manager resolves the entire deletion plan before the first filesystem change, then removes prose/extract/summary/volume-summary files, rolls back structured stores, clears the next-chapter plan, and verifies that every planned file is absent. Graph-memory state is outside this method's ownership.

        Args:
            chapter: First chapter to remove from Workspace projections; e.g. ``chapter=12``.

        Returns:
            Report mapping with ``chapters_removed``, ``extracts_removed``, ``summaries_removed``, ``foreshadows_reverted``, ``storyline_beats_removed``, and ``outline_statuses_reverted``. If chapter 12 prose/extract/summary are present, their chapter number appears in the corresponding lists.

        Raises:
            OSError: If a planned filesystem mutation fails.
            RuntimeError: If a planned deletion target remains after rollback.

        Example:
            ``manager.rollback_files_to(12)`` removes chapter 12 and later Workspace projections, reopens affected outline volumes, and returns the per-store removal report. The full target set is resolved before the method starts deleting files."""
        plan = self._plan_file_rollback(chapter)
        report: dict = {
            "chapters_removed": [],
            "extracts_removed": [],
            "summaries_removed": [],
            "foreshadows_reverted": 0,
            "storyline_beats_removed": 0,
            "outline_statuses_reverted": 0,
        }
        self._remove_rollback_files(plan, report)
        self._rollback_structured_stores(chapter, plan, report)
        self._verify_rollback_files_removed(plan)
        return report

    def _plan_file_rollback(self, chapter: int) -> _WorkspaceRollbackPlan:
        """Resolve every Workspace file target for a rollback before mutating anything.

        Args:
            chapter: First chapter included in the rollback boundary; e.g. ``chapter=12``.

        Returns:
            Immutable ``_WorkspaceRollbackPlan`` with chapter/extract/summary ``(chapter, Path)`` pairs, affected volume-summary paths, and the count of written outline statuses to reopen. Paths are absolute and already checked through the workspace VFS.

        Example:
            If chapter 12 has prose, an extraction, and a summary, ``manager._plan_file_rollback(12)`` includes their resolved paths before ``rollback_files_to`` calls ``unlink``; a directory-discovery error therefore occurs before any file is removed."""
        volumes = self.chapters.list_volumes()
        affected_volumes: set[int] = set()
        for vol in volumes:
            for ch in self.chapters.list_chapters(vol):
                if ch >= chapter:
                    affected_volumes.add(vol)
                    break
        chapter_files: list[tuple[int, Path]] = []
        for ch in self.chapters.list_chapters():
            if ch >= chapter:
                for vol in volumes:
                    vpath = self.vfs.chapter_path(ch, vol)
                    if self.vfs.exists(vpath):
                        chapter_files.append((ch, self.vfs.resolve(vpath)))
                        break
        extract_files = tuple(
            (ch, self.vfs.resolve(self.vfs.extract_path(ch)))
            for ch in self.extracts.list_extracts()
            if ch >= chapter
        )
        summary_files = tuple(
            (ch, self.vfs.resolve(self.vfs.chapter_summary_path(ch)))
            for ch in self.summaries.list_chapter_summaries()
            if ch >= chapter
        )
        volume_summary_files: list[Path] = []
        for vol in affected_volumes:
            vpath = self.vfs.volume_summary_path(vol)
            if self.vfs.exists(vpath):
                volume_summary_files.append(self.vfs.resolve(vpath))
        outline_statuses_reverted = sum(
            1
            for node in self.outline.parse_nodes()
            if node.level == "volume"
            and node.chapter_range
            and node.status == "written"
            and node.chapter_range[0] >= chapter
        )
        return _WorkspaceRollbackPlan(
            chapter_files=tuple(chapter_files),
            extract_files=extract_files,
            summary_files=summary_files,
            volume_summary_files=tuple(volume_summary_files),
            outline_statuses_reverted=outline_statuses_reverted,
        )

    @staticmethod
    def _remove_rollback_files(plan: _WorkspaceRollbackPlan, report: dict) -> None:
        """Delete the file projections listed by a previously resolved rollback plan.

        This helper updates only the corresponding file-list fields in ``report`` as each unlink succeeds; structured foreshadowing/storyline/outline rollback is performed by the next phase.

        Args:
            plan: Immutable preflighted inventory returned by ``_plan_file_rollback(chapter)``; chapter/extract/summary pairs contain a chapter number and its resolved absolute path.
            report: Mutable rollback report initialized by ``rollback_files_to`` with removal lists for chapters, extracts, summaries, foreshadows, and storyline beats.

        Returns:
            ``None``. The report's matching chapter lists contain each chapter whose file unlink succeeded.

        Raises:
            OSError: If unlinking a planned file fails; earlier successful unlinks remain reflected in the report.

        Example:
            Removing a plan containing chapter 12's prose and extract appends ``12`` to ``report["chapters_removed"]`` and ``report["extracts_removed"]`` after each respective file is removed."""
        for chapter, path in plan.chapter_files:
            path.unlink()
            report["chapters_removed"].append(chapter)
        for chapter, path in plan.extract_files:
            path.unlink()
            report["extracts_removed"].append(chapter)
        for chapter, path in plan.summary_files:
            path.unlink()
            report["summaries_removed"].append(chapter)
        for path in plan.volume_summary_files:
            path.unlink()

    def _rollback_structured_stores(
        self,
        chapter: int,
        plan: _WorkspaceRollbackPlan,
        report: dict,
    ) -> None:
        """Roll back structured Workspace stores after planned files are removed.

        The method rolls foreshadowing and storyline state back to the same chapter boundary, reopens completed outline volumes covered by the plan, records that count, and clears the optional next-chapter plan.

        Args:
            chapter: First chapter retained by the Workspace rollback; e.g. ``chapter=12``.
            plan: Immutable inventory returned by ``_plan_file_rollback(chapter)``, including the number of completed outline statuses covered by this rollback.
            report: Mutable rollback report already populated with successful file removals; this helper fills structured-store counts in the same mapping.

        Returns:
            ``None``. The structured stores and report are updated in place.

        Example:
            During rollback to chapter 12, the helper calls ``rollback_to(12)`` on foreshadowing/storylines and clears ``outline/next_chapter_plan.md`` after deleting chapter files."""
        self.foreshadowing.rollback_to(chapter)
        self.storylines.rollback_to(chapter)
        report["outline_statuses_reverted"] = plan.outline_statuses_reverted
        self.outline.rollback_statuses(chapter)
        self.outline.write_next_plan("")

    @staticmethod
    def _verify_rollback_files_removed(plan: _WorkspaceRollbackPlan) -> None:
        """Verify that no file named by the completed rollback plan remains on disk.

        Args:
            plan: Preflighted deletion inventory; all paths in ``chapter_files``, ``extract_files``, ``summary_files``, and ``volume_summary_files`` must already have been removed.

        Returns:
            ``None`` when every planned chapter, extract, summary, and volume-summary path is absent.

        Raises:
            RuntimeError: If any target still exists; the message lists the remaining absolute paths.

        Example:
            After removing the ``chapters/vol001/0012.md`` projection and its extract/summary, verification returns ``None``. If the chapter path still exists, it raises ``RuntimeError`` rather than reporting a successful rollback."""
        planned_paths = (
            *(path for _chapter, path in plan.chapter_files),
            *(path for _chapter, path in plan.extract_files),
            *(path for _chapter, path in plan.summary_files),
            *plan.volume_summary_files,
        )
        remaining = [str(path) for path in planned_paths if path.exists()]
        if remaining:
            raise RuntimeError(f"rollback left planned files in place: {remaining}")

    # ══════════════════════════════════════════════════════════
    #  Query helpers (cross-store aggregation)
    # ══════════════════════════════════════════════════════════

    def get_current_state(self) -> MemoryDocState:
        """Derive the current aggregate counters used in memory frontmatter.

        Returns:
            ``MemoryDocState`` containing novel title, latest chapter, greatest stored volume, total chapter count, world/storyline/foreshadowing counts, and an update timestamp. For an empty workspace, chapter/volume/total counts are zero and an empty world registry is represented as one primary world.

        Example:
            After chapters 1 through 12 are stored in volume 1 and one world is configured, ``get_current_state()`` reports ``current_chapter=12``, ``current_volume=1``, ``total_chapters=12``, and ``active_worlds=1``; ``step_refresh_memory`` injects that snapshot into the memory frontmatter."""
        current_chapter = self.chapters.latest_chapter() or 0
        volumes = self.chapters.list_volumes()
        current_volume = max(volumes) if volumes else 0
        total_chapters = self.chapters.chapter_count()

        worlds = self.settings.read_worlds()
        active_worlds = len(worlds) if worlds else 1

        active_sl = self.storylines.list_by_status("active")
        dormant_sl = self.storylines.query_dormant(current_chapter)

        open_fs = self.foreshadowing.query(status="open")
        overdue_fs = self.foreshadowing.query_overdue(current_chapter)

        existing = self.memory.read_state()
        novel_title = existing.novel_title if existing else ""

        return MemoryDocState(
            novel_title=novel_title,
            current_chapter=current_chapter,
            current_volume=current_volume,
            total_chapters=total_chapters,
            active_worlds=active_worlds,
            active_storylines=len(active_sl),
            dormant_storylines=len(dormant_sl),
            open_foreshadows=len(open_fs),
            overdue_foreshadows=len(overdue_fs),
            last_updated=datetime.now().isoformat(),
        )

    def get_chapter_context(self, chapter: int,
                            recent_count: int = 5) -> dict:
        """Assemble legacy cross-store context for the chapter about to be written.

        Args:
            chapter: Upcoming chapter whose preceding summaries and current planning state are read; e.g. ``chapter=12``.
            recent_count: Maximum number of preceding chapter summaries; e.g. ``recent_count=5``.

        Returns:
            Mapping with ``recent_summaries``, ``volume_summary``, ``active_storylines``, ``open_foreshadows``, ``overdue_foreshadows``, ``current_outline``, ``next_plan``, and ``worlds``. For chapter 12, the recent-summary entries have ``(chapter_number, summary_text)`` shape and are strictly earlier than 12.

        Example:
            ``manager.get_chapter_context(12, recent_count=5)`` supplies chapter 12's writer with up to the five preceding summaries plus the containing volume's outline, active storyline beats, open/overdue clues, next-plan text, and world registry."""

        all_sums = self.summaries.list_chapter_summaries()
        recent = [ch for ch in all_sums if ch < chapter][-recent_count:]
        recent_summaries = [(ch, self.summaries.read_chapter_summary_text(ch))
                           for ch in recent]

        volume = self._infer_volume_for_chapter(chapter)
        volume_summary = None
        if volume is not None:
            vol_sums = self.summaries.list_volume_summaries()
            if volume in vol_sums:
                _, vs_body = self.summaries.read_volume_summary(volume)
                volume_summary = vs_body

        active_sl_data: list[dict] = []
        for m in self.storylines.list_by_status("active"):
            try:
                _, state, beats = self.storylines.load(m.id)
                active_sl_data.append({
                    "meta": m, "current_state": state, "beats": beats,
                })
            except Exception:
                pass

        open_fs = self.foreshadowing.query(status="open")
        overdue_fs = self.foreshadowing.query_overdue(chapter)

        outline_text = ""
        if volume is not None:
            node = self.outline.get_volume_outline(volume)
            if node:
                outline_text = node.content

        next_plan = self.outline.read_next_plan()
        # The Graph/YAML world directory remains the authority for which worlds
        # exist and for their structural metadata.  ``read_world_descriptions``
        # only supplies the effective Wiki prose; an orphan Markdown file must
        # not silently become a selectable world in the legacy context API.
        world_directory = self.settings.read_worlds()
        descriptions = self.settings.read_world_descriptions()
        worlds = []
        for row in world_directory:
            if not isinstance(row, dict):
                continue
            world_id = row.get("world_id", row.get("id"))
            if not isinstance(world_id, str) or not world_id:
                continue
            projected = dict(row)
            projected["description"] = descriptions.get(
                world_id, str(row.get("description") or "")
            )
            worlds.append(projected)

        return {
            "recent_summaries": recent_summaries,
            "volume_summary": volume_summary,
            "active_storylines": active_sl_data,
            "open_foreshadows": open_fs,
            "overdue_foreshadows": overdue_fs,
            "current_outline": outline_text,
            "next_plan": next_plan or "",
            "worlds": worlds,
        }

    def get_memory_section(
        self,
        section: str,
        *,
        chapter: int | None = None,
        settings_categories: list[str] | None = None,
        storyline_ids: list[str] | None = None,
        recent_count: int = 5,
        max_items: int = 20,
        max_chars_per_section: int = 12_000,
    ) -> dict:
        """Read exactly one bounded Workspace source without touching unrelated stores.

        Args:
            section: Supported source key: ``"settings"``, ``"outline"``, ``"summaries"``, ``"storylines"``, ``"foreshadowing"``, or ``"next_plan"``; for example, ``section="settings"``.
            chapter: Optional exclusive upper bound for summary selection; e.g. ``chapter=12``.
            settings_categories: Optional list of settings selectors; plain
                names read category files (for example
                ``["characters", "places"]``), while
                ``"characters/<stable-id>"`` or ``"character:<id>"`` reads a
                per-character Markdown profile.
            storyline_ids: Optional list of storyline IDs; e.g. ``storyline_ids=["romance_lc_lmt"]``.
            recent_count: Number of recent summaries, from 1 through 20; e.g. ``recent_count=5``.
            max_items: Collection item cap, from 1 through 50; e.g. ``max_items=5``.
            max_chars_per_section: Per-section character bound, from 256 through 50,000; e.g. ``max_chars_per_section=12_000``.

        Returns:
            Mapping containing the requested ``section``, its section-specific ``value``, sorted ``missing_optional_sources``, and aggregate ``truncated`` flag. A selected ``settings`` read returns only requested category records rather than also reading summaries/outline/storylines.

        Raises:
            ValueError: If the section is unsupported, chapter is nonpositive, or a count/character bound is outside its documented range.

        Example:
            ``manager.get_memory_section("settings", settings_categories=["characters", "characters/shen-yan"])`` returns the bounded legacy category and selected character profile without invoking the optional next-plan or summary readers. ``manager.get_memory_section("summaries", chapter=12, recent_count=5)`` selects only summaries before chapter 12."""
        if chapter is not None and chapter <= 0:
            raise ValueError("chapter must be positive")
        if not 1 <= recent_count <= 20:
            raise ValueError("recent_count must be between 1 and 20")
        if not 1 <= max_items <= 50:
            raise ValueError("max_items must be between 1 and 50")
        if not 256 <= max_chars_per_section <= 50_000:
            raise ValueError("max_chars_per_section must be between 256 and 50000")

        allowed = {"settings", "outline", "summaries", "storylines", "foreshadowing", "next_plan"}
        if section not in allowed:
            raise ValueError(f"unsupported memory section: {section}")
        readers = {
            "settings": lambda: self._read_settings_section(
                settings_categories, max_items, max_chars_per_section
            ),
            "outline": lambda: (
                self._bounded_section_text(
                    self.outline.read_raw(), "outline", max_chars_per_section
                ),
                [],
                False,
            ),
            "next_plan": lambda: self._read_next_plan_section(
                max_chars_per_section
            ),
            "summaries": lambda: self._read_summaries_section(
                chapter, recent_count, max_chars_per_section
            ),
            "storylines": lambda: self._read_storylines_section(
                storyline_ids, max_items, max_chars_per_section
            ),
            "foreshadowing": lambda: self._read_foreshadowing_section(
                max_items, max_chars_per_section
            ),
        }
        value, missing, truncated = readers[section]()

        items = value if isinstance(value, list) else [value]
        return {
            "section": section,
            "value": value,
            "missing_optional_sources": sorted(set(missing)),
            "truncated": truncated or any(item.get("truncated", False) for item in items),
        }

    @staticmethod
    def _bounded_section_text(text, name: str, max_chars: int) -> dict:
        """Create a revision-bound text record and truncate only its returned content.

        The revision hashes the full original text, so a consumer can compare source identity even when the prompt-facing content is capped.

        Args:
            text: Source text to expose; e.g. ``text="林越在雨夜找到旧钥匙，决定返回旧城。"``.
            name: Stable source label; e.g. ``name="林越"``.
            max_chars: Maximum characters returned in ``content``.

        Returns:
            Mapping with ``name``, bounded ``content``, SHA-256 ``revision`` of the full original text, and ``truncated``. For a short chapter summary, ``content`` is unchanged and ``truncated`` is ``False``.

        Example:
            ``_bounded_section_text("林越在第11章找到旧钥匙。", "chapter:11", 12_000)`` returns the full short summary with ``truncated=False`` and a SHA-256 revision of its source text; a longer outline is capped while its revision still identifies the uncapped source."""
        original = str(text or "")
        material = original
        if len(material) > max_chars:
            material = material[: max_chars - 1] + "…"
        return {
            "name": name,
            "content": material,
            "revision": hashlib.sha256(original.encode("utf-8")).hexdigest(),
            "truncated": len(material) < len(original),
        }

    def _read_settings_section(
        self,
        settings_categories: list[str] | None,
        max_items: int,
        max_chars: int,
    ) -> tuple[list[dict], list[str], bool]:
        """Read selected settings categories and optional character profiles.

        Args:
            settings_categories: Explicit category names, or ``None`` to use
                the first available categories up to ``max_items``.  A
                selector of ``characters/<id>`` or ``character:<id>`` reads a
                split per-character profile by stable ID, title, or Graph UID.
            max_items: Maximum category records; e.g. ``max_items=5``.
            max_chars: Maximum returned characters per category; e.g. ``max_chars=12_000``.

        Returns:
            Tuple ``(records, missing, truncated)`` where records are bounded
            section mappings, missing contains labels such as
            ``"settings:characters"``, and truncated reports whether the
            requested result exceeded the item cap. A missing requested item is
            reported rather than replaced by another category.

        Example:
            Requesting ``["characters", "characters/shen-yan"]`` returns the
            legacy category plus the selected split profile; if the profile is
            absent, ``missing`` contains ``"settings:characters/shen-yan"``.
        """
        available = self.settings.list_categories()
        requested = settings_categories
        if requested is None:
            requested = available[:max_items]
            truncated = len(available) > len(requested)
        else:
            truncated = len(requested) > max_items
            requested = requested[:max_items]
        missing: list[str] = []
        value = []
        for selector in requested:
            if selector in available:
                value.append(
                    self._bounded_section_text(
                        self.settings.read_category(selector), selector, max_chars
                    )
                )
                continue

            character_selector = _character_selector(selector)
            if character_selector is None:
                missing.append(f"settings:{selector}")
                continue
            matches = self.settings.find_character_documents(character_selector)
            if not matches:
                missing.append(f"settings:{selector}")
                continue
            for document in matches:
                if len(value) >= max_items:
                    truncated = True
                    break
                value.append(
                    self._bounded_section_text(
                        self.settings.read_character_document(document.item_id),
                        document.path,
                        max_chars,
                    )
                )
        return value, missing, truncated

    def _read_next_plan_section(self, max_chars: int) -> tuple[dict, list[str], bool]:
        """Read the optional next-chapter plan as one bounded text record.

        Args:
            max_chars: Maximum returned plan characters; e.g. ``max_chars=12_000``.

        Returns:
            Tuple ``(plan, missing, truncated)``. ``plan`` always has ``name="next_plan"``, ``content``, full-source ``revision``, and ``truncated``; if the file is absent, ``content`` is empty and ``missing`` is ``["next_plan"]``.

        Example:
            When a new novel has no next-plan file, ``_read_next_plan_section(12_000)`` returns the empty plan record plus ``["next_plan"]``. Once the author writes a chapter-13 direction, the same read returns its bounded content and an empty missing list."""
        try:
            raw = self.outline.read_next_plan()
        except FileNotFoundError:
            raw = None
        missing = ["next_plan"] if raw is None else []
        return self._bounded_section_text(raw or "", "next_plan", max_chars), missing, False

    def _read_summaries_section(
        self,
        chapter: int | None,
        recent_count: int,
        max_chars: int,
    ) -> tuple[list[dict], list[str], bool]:
        """Read the latest chapter summaries strictly before the requested chapter.

        Args:
            chapter: Optional exclusive upper chapter bound; e.g. ``chapter=12``.
            recent_count: Maximum number of summaries; e.g. ``recent_count=5``.
            max_chars: Maximum returned characters per summary; e.g. ``max_chars=12_000``.

        Returns:
            Tuple ``(summaries, missing, truncated)``. Each summary record contains ``name="chapter:<n>"``, bounded ``content``, full-source ``revision``, ``truncated``, and integer ``chapter``; ``missing`` is empty because absent summaries are simply not listed.

        Example:
            If summaries 8 through 11 exist, ``_read_summaries_section(12, 2, 12_000)`` returns chapter 10 and 11 records, never chapter 12, with ``missing=[]`` and ``truncated=False`` when both fit the bound."""
        chapters = self.summaries.list_chapter_summaries()
        eligible = [
            item for item in chapters if chapter is None or item < chapter
        ][-recent_count:]
        value = []
        for item in eligible:
            payload = self._bounded_section_text(
                self.summaries.read_chapter_summary_text(item),
                f"chapter:{item}",
                max_chars,
            )
            payload["chapter"] = item
            value.append(payload)
        return value, [], False

    def _read_storylines_section(
        self,
        storyline_ids: list[str] | None,
        max_items: int,
        max_chars: int,
    ) -> tuple[list[dict], list[str], bool]:
        """Read selected storylines or the active storyline set as bounded projections.

        Args:
            storyline_ids: Explicit IDs, or ``None`` to select active storylines.
            max_items: Maximum storylines and recent beats included; e.g. ``max_items=5``.
            max_chars: Maximum serialized characters per storyline; e.g. ``max_chars=12_000``.

        Returns:
            Tuple ``(records, missing, truncated)``. Each record contains its storyline ID as ``name``, digest-bound serialized ``content``, ``revision``, ``truncated``, and a ``data`` mapping with ``meta``, ``current_state``, and recent ``beats``. Requested IDs not found are named in ``missing``.

        Example:
            Asking for ``["romance_lc_lmt"]`` returns that line's current state and its recent beats for the chapter agent; requesting a removed ID returns ``"storyline:<id>"`` in ``missing`` rather than substituting a different active line."""
        lines = self.storylines.list_lines()
        missing: list[str] = []
        if storyline_ids is not None:
            allowed_ids = set(storyline_ids[:max_items])
            lines = [line for line in lines if line.id in allowed_ids]
            missing.extend(
                f"storyline:{item}"
                for item in allowed_ids - {line.id for line in lines}
            )
            truncated = len(storyline_ids) > max_items
        else:
            lines = [line for line in lines if line.status == "active"][:max_items]
            truncated = False
        value = []
        for line in lines:
            meta, state, beats = self.storylines.load(line.id)
            data = {
                "meta": meta.__dict__, "current_state": state,
                "beats": [beat.__dict__ for beat in beats[-max_items:]],
            }
            item = self._bounded_section_text(
                json.dumps(data, ensure_ascii=False, sort_keys=True), line.id, max_chars
            )
            item["data"] = data
            value.append(item)
        return value, missing, truncated

    def _read_foreshadowing_section(
        self,
        max_items: int,
        max_chars: int,
    ) -> tuple[dict, list[str], bool]:
        """Read a bounded list of currently open foreshadowing records.

        Args:
            max_items: Maximum open records to include; e.g. ``max_items=5``.
            max_chars: Maximum serialized record text; e.g. ``max_chars=12_000``.

        Returns:
            Tuple ``(record, missing, truncated)``. The record has ``name="open"``, bounded JSON ``content``, a digest ``revision``, ``truncated``, and a ``data`` list of open foreshadowing dictionaries; ``missing`` is empty.

        Example:
            If the registry contains an open ``forge_skill`` clue planted in chapter 52, the chapter-55 context includes that clue in ``record["data"]`` until a payment or abandonment changes its status."""
        foreshadows = [
            item.__dict__ for item in self.foreshadowing.query(status="open")[:max_items]
        ]
        value = self._bounded_section_text(
            json.dumps(foreshadows, ensure_ascii=False, sort_keys=True),
            "open",
            max_chars,
        )
        value["data"] = foreshadows
        return value, [], False

    # ══════════════════════════════════════════════════════════
    #  Internal helpers
    # ══════════════════════════════════════════════════════════

    def _is_volume_complete(self, volume: int) -> bool:
        """Check whether every chapter in an outlined volume range is stored.

        Args:
            volume: One-based volume number; e.g. ``volume=1``.

        Returns:
            ``True`` only when the outline has a chapter range and every number in that inclusive range is present in the volume's chapter files; otherwise ``False``.

        Example:
            If volume 1 is outlined as chapters 1–12, it returns ``True`` after chapter files 1 through 12 are present and ``False`` while any one of those chapter files is missing."""
        node = self.outline.get_volume_outline(volume)
        if node is None or node.chapter_range is None:
            return False
        start, end = node.chapter_range
        existing = set(self.chapters.list_chapters(volume))
        expected = set(range(start, end + 1))
        return expected.issubset(existing)

    def _infer_volume_for_chapter(self, chapter: int) -> int | None:
        """Find the outlined volume containing a chapter, falling back to the latest stored volume.

        Args:
            chapter: Chapter number being queried; e.g. ``chapter=12``.

        Returns:
            Matching outlined volume number as ``int``; if no outline range contains the chapter, returns the greatest stored volume number; returns ``None`` when the workspace has no stored volumes.

        Example:
            With an outline range of chapters 1–12 for volume 1, querying chapter 12 returns ``1``. If no range covers chapter 12 but volumes 1 and 2 already contain chapters, the fallback is ``2``."""
        for node in self.outline.parse_nodes():
            if node.level == "volume" and node.chapter_range:
                start, end = node.chapter_range
                if start <= chapter <= end:
                    return node.volume
        # fallback: use latest volume
        volumes = self.chapters.list_volumes()
        return max(volumes) if volumes else None


def _character_selector(selector: str) -> str | None:
    """Return a character lookup selector encoded in settings context input.

    Category names remain unchanged: ``"characters"`` still means the legacy
    category file.  Split profiles use either ``"characters/<id>"`` (the
    workspace-relative spelling shown to agents) or ``"character:<id>"`` (the
    compact spelling convenient in a chapter brief).
    """
    if not isinstance(selector, str):
        return None
    value = selector.strip()
    if value.startswith("characters/") and value[len("characters/"):].strip():
        return value[len("characters/"):].strip()
    if value.startswith("character:") and value[len("character:"):].strip():
        return value[len("character:"):].strip()
    return None
