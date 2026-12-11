"""NovelVFS — virtual file system for per-novel workspace path management."""

import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4

import yaml

from workspace.dataclasses import MemoryDocState

_MEMORY_TEMPLATE = """---
novel_title: ""
current_chapter: 0
current_volume: 0
total_chapters: 0
active_worlds: 1
active_storylines: 0
dormant_storylines: 0
open_foreshadows: 0
overdue_foreshadows: 0
last_updated: ""
---
"""

_OUTLINE_TEMPLATE = "# 全书构思\n\n"

_SETTINGS_INDEX_TEMPLATE = "[]\n"

_NEXT_PLAN_TEMPLATE = (
    "# 近期写作计划\n\n## 下一章\n\n（待填写）\n\n## 后续方向\n\n（待填写）\n"
)

_WriteObserver = Callable[[Path, Path], None]
_write_observer: ContextVar[tuple[Path, _WriteObserver] | None] = ContextVar(
    "workspace_write_observer", default=None,
)


class NovelVFS:
    """Map workspace-relative paths to a resolved per-novel root and perform file IO.

    The VFS is the storage boundary for chapter prose, settings, outlines, summaries,
    extraction records, corrections, and human-readable memory. Store classes pass
    virtual paths through this object rather than constructing filesystem paths
    independently.

    Args:
        workspace_root: Root directory for one novel; e.g. ``workspace_root=Path("novels/tcjbf")``.

    Attributes:
        root: Canonical absolute root used to constrain all virtual paths.

    Example:
        ``vfs = NovelVFS(Path("novels/tcjbf"))``; ``vfs.chapter_path(50, 1)`` then returns ``"chapters/vol001/0050.md"`` beneath that novel root."""

    def __init__(self, workspace_root: str | Path):
        """Resolve and retain the trusted root for one novel workspace.

        Args:
            workspace_root: Existing or not-yet-created root path; e.g. ``workspace_root=Path("novels/tcjbf")``.

        Returns:
            ``None``. The canonical absolute path is available through ``root``.

        Example:
            ``vfs = NovelVFS(Path("novels/tcjbf"))`` creates a VFS rooted at that novel's directory; later virtual paths such as ``chapters/vol001/0001.md`` are resolved beneath it."""
        self._root = Path(workspace_root).resolve()

    @property
    def root(self) -> Path:
        """Return the canonical absolute directory for this novel workspace.

        Returns:
            A resolved ``Path``. For a VFS created from ``Path("novels/tcjbf")``, the result is the absolute path ending in ``novels/tcjbf``.

        Example:
            ``NovelVFS(Path("novels/tcjbf")).root.name == "tcjbf"``."""

        return self._root

    # ── 3.2 Path mapping ──────────────────────────────────────

    def resolve(self, virtual_path: str) -> Path:
        """Resolve a workspace-relative path and enforce the novel-root boundary.

                Args:
                    virtual_path: Relative file or directory path using slash or backslash separators; e.g. ``"chapters/vol001/0012.md"``.

                Returns:
                    Absolute ``Path`` beneath the canonical workspace root. For a VFS rooted at ``novels/tcjbf``, chapter 12 resolves beneath that root at ``chapters/vol001/0012.md``.

                Raises:
                    ValueError: If the normalized path would escape the workspace root, such as ``"../../../etc/passwd"``.

                Example:
                    ``vfs.resolve("chapters\\vol001\\0012.md")`` normalizes the Windows separators and selects the same chapter file as ``vfs.resolve("chapters/vol001/0012.md")``."""
        normalized = virtual_path.replace("\\", "/")
        full = (self._root / normalized).resolve()
        try:
            full.relative_to(self._root)
        except ValueError:
            raise ValueError(
                f"Path {virtual_path!r} escapes workspace root {str(self._root)!r}"
            )
        return full

    def virtual(self, absolute_path: str | Path) -> str:
        """Convert an absolute path inside the workspace to a slash-separated virtual path.

        Args:
            absolute_path: Absolute workspace file or directory; e.g. ``absolute_path=Path("novels/tcjbf")``.

        Returns:
            Workspace-relative path as ``str`` with forward slashes; e.g. ``"chapters/vol001/0050.md"``.

        Raises:
            ValueError: If the path is outside the workspace root.

        Example:
            After resolving ``"chapters/vol001/0050.md"``, converting that absolute path back with ``vfs.virtual(path)`` returns the original virtual path."""
        abs_path = Path(absolute_path).resolve()
        try:
            rel = abs_path.relative_to(self._root)
        except ValueError:
            raise ValueError(
                f"Path {str(abs_path)!r} is not within workspace {str(self._root)!r}"
            )
        return rel.as_posix()

    # ── 3.3 Path builders ─────────────────────────────────────

    def chapter_path(self, chapter: int, volume: int) -> str:
        """Build the virtual path used to store one chapter's prose and frontmatter.

        Args:
            chapter: One-based chapter number; e.g. ``chapter=12``.
            volume: One-based containing volume; e.g. ``volume=1``.

        Returns:
            Virtual Markdown path as ``str``; chapter 50 in volume 1 maps to ``"chapters/vol001/0050.md"``.

        Example:
            ``vfs.chapter_path(50, 1)`` returns ``"chapters/vol001/0050.md"``, the path ``ChapterStore`` uses when committing chapter 50."""
        return f"chapters/vol{volume:03d}/{chapter:04d}.md"

    def chapter_summary_path(self, chapter: int) -> str:
        """Build the virtual path for a chapter summary.

        Args:
            chapter: One-based chapter number; e.g. ``chapter=12``.

        Returns:
            Virtual Markdown path as ``str``; chapter 50 maps to ``"summaries/chapter/0050.md"``.

        Example:
            After committing chapter 50, ``vfs.chapter_summary_path(50)`` selects its summary file at ``summaries/chapter/0050.md``."""
        return f"summaries/chapter/{chapter:04d}.md"

    def volume_summary_path(self, volume: int) -> str:
        """Build the virtual path for a volume summary.

        Args:
            volume: One-based volume number; e.g. ``volume=1``.

        Returns:
            Virtual Markdown path as ``str``; volume 2 maps to ``"summaries/volume/vol002.md"``.

        Example:
            ``vfs.volume_summary_path(2)`` returns the storage path used for the second volume's summary."""
        return f"summaries/volume/vol{volume:03d}.md"

    def overview_path(self) -> str:
        """Return the virtual path for the novel-wide overview summary.

        Returns:
            ``str`` equal to ``"summaries/overview.md"``.

        Example:
            The memory refresh workflow writes the accumulated novel overview to ``vfs.overview_path()``."""
        return "summaries/overview.md"

    def extract_path(self, chapter: int) -> str:
        """Build the virtual path for one chapter's immutable extraction records.

        Args:
            chapter: One-based chapter number; e.g. ``chapter=12``.

        Returns:
            Virtual JSON path as ``str``; chapter 50 maps to ``"extracts/0050.json"``.

        Example:
            When extraction for chapter 50 is committed, ``vfs.extract_path(50)`` identifies its record file."""
        return f"extracts/{chapter:04d}.json"

    def correction_path(self, correction_id: str) -> str:
        """Build the virtual path for one append-only correction record.

        Args:
            correction_id: Stable correction identifier; e.g. ``correction_id="change-ch0012-01"``.

        Returns:
            Virtual JSON path as ``str``; ``"chg-abc"`` maps to ``"corrections/chg-abc.json"``.

        Example:
            Persisting correction ``chg-abc`` uses ``vfs.correction_path("chg-abc")`` so it remains separate from the original extraction."""
        return f"corrections/{correction_id}.json"

    def storyline_path(self, storyline_id: str) -> str:
        """Build the virtual Markdown path for a storyline.

        Args:
            storyline_id: Stable storyline identifier; e.g. ``storyline_id="missing-sister"``.

        Returns:
            Virtual Markdown path as ``str``; the example maps to ``"storylines/romance_lc_lmt.md"``.

        Example:
            ``vfs.storyline_path("romance_lc_lmt")`` selects the storyline file updated after a chapter commit."""
        return f"storylines/{storyline_id}.md"

    def settings_index_path(self) -> str:
        """Return the virtual path for the settings category index.

        Returns:
            ``str`` equal to ``"settings/index.md"``.

        Example:
            ``SettingsStore`` reads this path to enumerate categories before opening a category file."""
        return "settings/index.md"

    def settings_category_path(self, category: str) -> str:
        """Build the virtual path for one worldbuilding settings category.

        Args:
            category: Settings category filename stem; e.g. ``category="characters"``.

        Returns:
            Virtual Markdown path as ``str``; ``"characters"`` maps to ``"settings/characters.md"``.

        Example:
            When an entity's character profile is refreshed, ``vfs.settings_category_path("characters")`` identifies the category document."""
        return f"settings/{category}.md"

    def settings_characters_path(self) -> str:
        """Return the virtual directory containing per-character setting files.

        Returns:
            ``str`` equal to ``"settings/characters"``.  The directory is
            optional for legacy workspaces; callers may create it lazily.

        Example:
            ``vfs.settings_characters_path()`` is the directory enumerated by
            ``SettingsStore.list_character_documents()``.
        """
        return "settings/characters"

    def settings_character_path(self, character_id: str) -> str:
        """Build the virtual path for one stable author-side character ID.

        Args:
            character_id: One filename-safe logical ID, such as
                ``"shen-yan"``.  Validation belongs to ``SettingsStore`` so
                this path helper remains a pure path formatter.

        Returns:
            ``str`` equal to ``"settings/characters/<character_id>.md"``.

        Example:
            ``vfs.settings_character_path("shen-yan")`` selects the Markdown
            profile without exposing an absolute filesystem path.
        """
        return f"{self.settings_characters_path()}/{character_id}.md"

    def settings_world_documents_path(self) -> str:
        """Return the virtual directory containing per-world descriptions.

        Returns:
            ``str`` equal to ``"settings/worlds"``.  ``worlds.yaml`` remains
            the legacy/structural registry; this directory stores optional
            long descriptions keyed by Graph ``world_id``.

        Example:
            ``vfs.settings_world_documents_path()`` is used to enumerate Wiki
            descriptions without treating a Markdown file as a new Graph world.
        """
        return "settings/worlds"

    def settings_world_description_path(self, world_id: str) -> str:
        """Build the virtual path for one Graph-world long description.

        Args:
            world_id: One filename-safe Graph world ID, such as ``"W0"``.

        Returns:
            ``str`` equal to ``"settings/worlds/<world_id>.md"``.

        Example:
            ``vfs.settings_world_description_path("W1")`` identifies the
            authorial text for the Graph world ``W1``.
        """
        return f"{self.settings_world_documents_path()}/{world_id}.md"

    def worlds_path(self) -> str:
        """Return the virtual path for the novel's world registry.

        Returns:
            ``str`` equal to ``"settings/worlds.yaml"``.

        Example:
            ``SettingsStore.read_worlds()`` loads the per-novel world list from this path; a single-world novel uses world ID ``W0``."""
        return "settings/worlds.yaml"

    def memory_path(self) -> str:
        """Return the virtual path for the human-readable memory document.

        Returns:
            ``str`` equal to ``"memory/memory.md"``.

        Example:
            ``MemoryDocStore`` reads and atomically replaces this Markdown/frontmatter document during memory refresh."""
        return "memory/memory.md"

    def outline_path(self) -> str:
        """Return the virtual path for the novel's full outline.

        Returns:
            ``str`` equal to ``"outline/outline.md"``.

        Example:
            ``WorkspaceManager`` initializes this file with the outline template when creating a new novel workspace."""
        return "outline/outline.md"

    def next_chapter_plan_path(self) -> str:
        """Return the virtual path for the optional next-chapter plan.

        Returns:
            ``str`` equal to ``"outline/next_chapter_plan.md"``.

        Example:
            A writing session can read this path to provide the planned direction for the next chapter; an absent file remains an optional plan."""
        return "outline/next_chapter_plan.md"

    def foreshadowing_path(self) -> str:
        """Return the virtual path for the foreshadowing registry.

        Returns:
            ``str`` equal to ``"foreshadowing/foreshadowing.yaml"``.

        Example:
            ``ForeshadowingStore`` loads this registry; an entry can retain ``id="forge_skill"``, ``status="open"``, and ``planted_chapter=52``."""
        return "foreshadowing/foreshadowing.yaml"

    # ── 3.4 Directory operations ──────────────────────────────

    def list_dir(self, virtual_dir: str, pattern: str = "*") -> list[str]:
        """List matching immediate entries as workspace-relative virtual paths.

        Args:
            virtual_dir: Workspace-relative directory; e.g. ``virtual_dir="chapters/vol001"``.
            pattern: ``Path.glob`` filename pattern.

        Returns:
            Sorted ``list[str]`` of virtual paths. A missing directory returns ``[]``; if chapters 1 and 12 exist, the result is ``["chapters/vol001/0001.md", "chapters/vol001/0012.md"]``.

        Example:
            ``vfs.list_dir("chapters/vol001", "[0-9][0-9][0-9][0-9].md")`` returns the stored chapter files for volume 1 in lexical order."""
        abs_dir = self.resolve(virtual_dir)
        if not abs_dir.is_dir():
            return []
        return sorted(self.virtual(p) for p in abs_dir.glob(pattern))

    def exists(self, virtual_path: str) -> bool:
        """Check whether a workspace-relative file or directory currently exists.

        Args:
            virtual_path: Workspace-relative target; e.g. ``virtual_path="chapters/vol001/0012.md"``.

        Returns:
            ``True`` for an existing target and ``False`` for a missing target. Both files and directories count as existing.

        Example:
            Immediately after ``init_workspace()``, ``vfs.exists("settings/worlds.yaml")`` is ``True``; ``vfs.exists("phantom/chapter.md")`` is ``False``."""
        return self.resolve(virtual_path).exists()

    def ensure_dir(self, virtual_path: str) -> None:
        """Create a workspace-relative directory and any missing parents.

        Args:
            virtual_path: Workspace-relative directory; e.g. ``virtual_path="summaries/chapter"``.

        Returns:
            ``None``. The directory exists after the call; existing directories are unchanged.

        Example:
            ``vfs.ensure_dir("chapters/vol012")`` creates the volume directory for chapter files without failing if it already exists."""
        self.resolve(virtual_path).mkdir(parents=True, exist_ok=True)

    # ── 3.5 File IO ───────────────────────────────────────────

    def read_text(self, virtual_path: str) -> str:
        """Read a UTF-8 text file inside the novel workspace.

                Args:
                    virtual_path: Workspace-relative regular file; e.g. ``"chapters/vol001/0012.md"``.

                Returns:
                    Decoded file contents as ``str``.

                Raises:
                    FileNotFoundError: If the resolved path does not name a regular file.

                Example:
                    After ``WorkspaceManager.init_workspace()`` creates the outline, ``vfs.read_text("outline/outline.md")`` returns its Markdown template."""
        target = self.resolve(virtual_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {virtual_path!r}")
        return target.read_text(encoding="utf-8")

    def write_text(self, virtual_path: str, content: str, *, newline: str | None = None) -> None:
        """Atomically replace a UTF-8 text file, creating parent directories as needed.

                Args:
                    virtual_path: Workspace-relative target; e.g. ``"chapters/vol001/0012.md"``.
                    content: Complete prose or Markdown text to persist; e.g. ``"Chapter 12: Lin Yue finds an old key in the rain."``.
                    newline: Text I/O newline policy. Pass ``""`` to write a patch's exact line endings.

                Returns:
                    ``None``. The target is replaced through a sibling temporary file, so readers do not observe a partially written body.

                Example:
                    ``vfs.write_text("chapters/vol001/0012.md", "Chapter 12: Lin Yue finds an old key in the rain.")`` stores the complete chapter text; ``ChapterStore`` uses this VFS path when committing prose."""
        target = self.resolve(virtual_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write(target, lambda p: p.write_text(content, encoding="utf-8", newline=newline))

    def read_yaml(self, virtual_path: str) -> dict | list:
        """Load a UTF-8 YAML mapping or list from a workspace file using the safe loader.

        Args:
            virtual_path: Workspace-relative YAML file; e.g. ``virtual_path="foreshadowing/foreshadowing.yaml"``.

        Returns:
            Parsed YAML ``dict | list``. The initialized foreshadowing registry is an empty list; after adding an entry it can contain ``[{"id": "forge_skill", "status": "open", "planted_chapter": 52}]``.

        Raises:
            FileNotFoundError: If the path does not name a regular file.

        Example:
            After ``init_workspace()``, ``vfs.read_yaml("foreshadowing/foreshadowing.yaml")`` returns ``[]``; after saving the forge-skill clue, it returns the corresponding record list."""
        target = self.resolve(virtual_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {virtual_path!r}")
        with open(target, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def write_yaml(self, virtual_path: str, data: dict | list) -> None:
        """Atomically serialize YAML data as readable UTF-8 text.

        Args:
            virtual_path: Workspace-relative YAML target; e.g. ``virtual_path="foreshadowing/foreshadowing.yaml"``.
            data: YAML-serializable mapping or list; e.g. ``data=[]``.

        Returns:
            ``None``. Parent directories are created and replacement uses a sibling temporary file.

        Example:
            ``vfs.write_yaml("foreshadowing/foreshadowing.yaml", [{"id": "forge_skill", "status": "open", "planted_chapter": 52}])`` persists the open clue registry; reading it back yields the same list."""
        target = self.resolve(virtual_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write(target, lambda p: _dump_yaml(p, data))

    def read_json(self, virtual_path: str) -> dict | list:
        """Load a UTF-8 JSON object or array from a workspace file.

        Args:
            virtual_path: Workspace-relative JSON file; e.g. ``virtual_path="extracts/0050.json"``.

        Returns:
            Decoded JSON ``dict | list``. An extraction payload may be a list of entity records such as ``[{"uid": "abc123", "name": "方正", "type": "人物"}]``.

        Raises:
            FileNotFoundError: If the target is not a regular file.
            json.JSONDecodeError: If the file contents are malformed JSON.

        Example:
            After ``write_json("extracts/0050.json", {"records": []})``, reading that path returns ``{"records": []}`` as a Python dictionary."""
        target = self.resolve(virtual_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {virtual_path!r}")
        with open(target, "r", encoding="utf-8") as f:
            return json.load(f)

    def write_json(self, virtual_path: str, data: dict | list) -> None:
        """Atomically serialize JSON data as indented UTF-8 text without escaping non-ASCII characters.

        Args:
            virtual_path: Workspace-relative target; e.g. ``virtual_path="extracts/0050.json"``.
            data: JSON-serializable mapping or record list; e.g. ``data=[{"uid": "entity-linyue", "name": "Lin Yue", "type": "character"}]``.

        Returns:
            ``None``. Parent directories are created; the completed file replaces the prior target atomically.

        Example:
            ``vfs.write_json("extracts/0050.json", [{"uid": "abc123", "name": "方正", "type": "人物"}])`` preserves the Chinese entity name directly; ``read_json`` returns the same record list."""
        target = self.resolve(virtual_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write(
            target,
            lambda p: p.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            ),
        )

    # ── 3.6 Numbering helpers ─────────────────────────────────

    def list_volumes(self) -> list[int]:
        """List numeric volume directories under ``chapters``.

        Returns:
            Sorted ``list[int]`` of volume numbers. A workspace containing ``chapters/vol001`` and ``chapters/vol012`` returns ``[1, 12]``; nonnumeric directories such as ``chapters/volDraft`` are ignored.

        Example:
            After chapter files have created ``chapters/vol001`` and ``chapters/vol012``, ``vfs.list_volumes()`` returns ``[1, 12]`` for the workspace's available volumes."""
        chapters_dir = self.resolve("chapters")
        if not chapters_dir.is_dir():
            return []
        vols = []
        for d in sorted(chapters_dir.iterdir()):
            if d.is_dir() and d.name.startswith("vol"):
                try:
                    vols.append(int(d.name[3:]))
                except ValueError:
                    pass
        return vols

    def list_chapters(self, volume: int | None = None) -> list[int]:
        """List stored four-digit chapter Markdown filenames, optionally within one volume.

        Args:
            volume: Optional volume filter; e.g. ``volume=1``.

        Returns:
            Sorted ``list[int]`` of chapter numbers. If volume 1 contains ``0001.md`` and ``0012.md``, ``list_chapters(1)`` returns ``[1, 12]``; the no-filter form merges chapter numbers across volumes.

        Example:
            For a workspace with chapters 1 and 12 in volume 1 and chapter 50 in volume 2, ``vfs.list_chapters(volume=1)`` returns ``[1, 12]`` and ``vfs.list_chapters()`` returns ``[1, 12, 50]``."""
        if volume is not None:
            vol_dir = self.resolve(f"chapters/vol{volume:03d}")
            if not vol_dir.is_dir():
                return []
            chapters = []
            for f in sorted(vol_dir.glob("[0-9][0-9][0-9][0-9].md")):
                try:
                    chapters.append(int(f.stem))
                except ValueError:
                    pass
            return chapters
        chapters: list[int] = []
        for vol in self.list_volumes():
            chapters.extend(self.list_chapters(vol))
        return sorted(chapters)

    def latest_chapter(self) -> int | None:
        """Return the greatest stored chapter number across all volumes.

        Returns:
            Greatest chapter number as ``int``, or ``None`` when no chapter file exists. A workspace whose files are chapter 12 in volume 1 and chapter 50 in volume 2 returns ``50``.

        Example:
            Before the first chapter is committed, ``vfs.latest_chapter() is None``. After chapter 50 is stored, it returns ``50`` even if the most recently written file is chapter 12."""
        all_chapters = self.list_chapters()
        return all_chapters[-1] if all_chapters else None

    @staticmethod
    def chapter_to_timestamp(chapter: int) -> str:
        """Format a chapter number as the narrative timestamp used by graph-memory records.

        Args:
            chapter: One-based chapter number; e.g. ``chapter=12``.

        Returns:
            Five-digit ``ch.`` timestamp as ``str``; chapter 50 becomes ``"ch.00050"``.

        Example:
            ``NovelVFS.chapter_to_timestamp(50)`` produces ``"ch.00050"`` for an extraction first revealed in chapter 50."""
        return f"ch.{chapter:05d}"

    @staticmethod
    def timestamp_to_chapter(timestamp: str) -> int:
        """Parse a chapter number from its timestamp representation.

        Args:
            timestamp: Integer chapter text, optionally prefixed by ``ch.``.

        Returns:
            Parsed chapter number as ``int``; ``"ch.00050"`` becomes ``50``.

        Raises:
            ValueError: If the text after trimming the optional prefix is not an integer.

        Example:
            ``NovelVFS.timestamp_to_chapter("ch.00050")`` returns ``50`` so chapter metadata can use its numeric chapter field."""
        s = timestamp.strip()
        if s.startswith("ch."):
            s = s[3:]
        return int(s)

    # ── 3.7 Workspace init ────────────────────────────────────

    def init_workspace(self) -> None:
        """Create the workspace directory structure and initialize missing template files.

        Existing template files are preserved, so calling this again does not overwrite novel-specific content.

        Returns:
            ``None``. Required directories and absent starter files are present afterward.

        Example:
            On a new novel root, ``vfs.init_workspace()`` creates ``memory/memory.md``, ``outline/outline.md``, ``settings/worlds.yaml``, the empty foreshadowing registry, and chapter/summary directories. Calling it after an editor has populated ``outline/outline.md`` preserves that outline."""
        dirs = [
            "memory",
            "memory/topics",
            "outline",
            "foreshadowing",
            "settings",
            # Optional split setting directories.  Existing workspaces do not
            # require these directories and are never migrated by init.
            "settings/characters",
            "settings/worlds",
            "storylines",
            "chapters",
            "summaries/chapter",
            "summaries/volume",
            "extracts",
            "corrections",
        ]
        for d in dirs:
            self.ensure_dir(d)

        templates = [
            (self.memory_path(), _MEMORY_TEMPLATE),
            (self.outline_path(), _OUTLINE_TEMPLATE),
            (self.next_chapter_plan_path(), _NEXT_PLAN_TEMPLATE),
            (self.foreshadowing_path(), "[]\n"),
            (self.settings_index_path(), _SETTINGS_INDEX_TEMPLATE),
            (self.worlds_path(), "[]\n"),
        ]
        for vpath, content in templates:
            target = self.resolve(vpath)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")

    # ── Internal ──────────────────────────────────────────────

    @contextmanager
    def observe_atomic_writes(self, observer: _WriteObserver) -> Iterator[None]:
        """Observe replacements by this task in this workspace before publishing them.

        Args:
            observer: Callback receiving the destination and complete temporary file.

        Yields:
            Control with the callback bound to the current execution context. A
            callback failure aborts the replacement and removes the temporary file.
        """
        token = _write_observer.set((self.root, observer))
        try:
            yield
        finally:
            _write_observer.reset(token)

    def _atomic_write(self, target: Path, write_fn) -> None:
        """Write to a sibling temporary file and replace the destination only after the writer completes.

        Args:
            target: Resolved destination inside the workspace; e.g. ``target=Path("novels/tcjbf/memory/memory.md").resolve()``.
            write_fn: Callback that writes to the supplied sibling temporary path; e.g. ``write_fn=lambda temp: temp.write_text("title: tcjbf\\n", encoding="utf-8")``.

        Returns:
            ``None``. The destination contains the completed payload after success; the temporary sibling is cleaned up if writing or replacement fails.

        Example:
            ``write_text("memory/memory.md", frontmatter)`` delegates to this helper, so a memory refresh either exposes the full new document or retains the old file rather than leaving a partial frontmatter/body."""
        tmp = target.with_name(f".{uuid4().hex}.tmp")
        try:
            write_fn(tmp)
            scoped_observer = _write_observer.get()
            if scoped_observer is not None and scoped_observer[0] == self.root:
                scoped_observer[1](target, tmp)
            os.replace(tmp, target)
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise


def _dump_yaml(path: Path, data: dict | list) -> None:
    """Write a mapping or list as readable UTF-8 YAML with insertion order preserved.

    Args:
        path: Destination filesystem path already resolved by the VFS; e.g. ``path=Path("novels/tcjbf")``.
        data: YAML-serializable mapping or list; e.g. ``data=[]``.

    Returns:
        ``None``. The file is written in UTF-8 and non-ASCII text remains readable.

    Example:
        The VFS atomic writer passes its temporary sibling path and the foreshadowing record list here; the final ``foreshadowing/foreshadowing.yaml`` retains the ``forge_skill`` ID and its ``open`` status."""
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
