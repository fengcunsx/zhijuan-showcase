"""Filesystem adapter for bounded chapter input revisions and readable copies."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import re
import frontmatter
from statistics import median
from typing import Any, Protocol

from agent.execution import ExecutionPolicyError
from main_agent.acceptance import content_digest
from main_agent.chapter_draft import ChapterBrief
from main_agent.chapter_review import StoryAnchor
from main_agent.chapter_sequence import ChapterNumbering


@dataclass(frozen=True)
class DraftInputs:
    """Exact source hashes and host-measured default chapter length."""

    revisions: dict[str, str]
    default_chars: int
    max_chars: int = 6000
    min_chars: int = 1000

    @property
    def digest(self) -> str:
        return content_digest(self.revisions)


class DraftWorkspace(Protocol):
    """Only source snapshots and host copy writes; no canonical mutations."""

    def snapshot(self, draft_paths: tuple[str, ...] = ()) -> DraftInputs: ...
    def write_copy(self, chapter: int, content: str) -> dict[str, Any]: ...
    def read_scopes(self, draft_paths: tuple[str, ...] = ()) -> tuple[str, ...]: ...
    def validate_brief(self, brief: ChapterBrief) -> None: ...
    def committed_chapters(self) -> tuple[int, ...]: ...
    def review_text(self, chapter: int) -> tuple[str, str]: ...
    def story_anchor(self, chapter: int) -> StoryAnchor: ...
    def require_next(self, chapter: int, volume: int | None = None, key: str | None = None) -> None: ...


class CopyWriter(Protocol):
    """Injected filesystem port owns path/symlink checks and atomic writes."""

    def write(self, path: str, content: str, *, overwrite: bool = False) -> dict: ...


class LocalDraftWorkspace:
    """Hash only known novel source directories, excluding control and secrets.

    File-count and byte caps fail closed instead of silently dropping sources.
    The writer is the same scope-enforcing filesystem port used by the host.
    """

    SOURCE_DIRS = ("chapters", "summaries", "outline", "settings", "storylines", "foreshadowing", "memory")

    def __init__(self, root: Path, writer: CopyWriter, sequence: ChapterNumbering | None = None) -> None:
        """Bind source/copy ports; missing numbering configuration fails closed on writes."""
        self.root, self.writer = root.resolve(), writer
        self.sequence = sequence

    def require_next(self, chapter: int, volume: int | None = None, key: str | None = None) -> None:
        """Require an injected journal guard before creating drafting/commit metadata."""
        if self.sequence is None:
            raise ExecutionPolicyError('chapter_sequence_unavailable', '宿主尚未配置 journal 章号检查；请修复运行时配置后重试。')
        self.sequence.require_next(chapter, volume, key)

    def require_commit(self, data) -> None:
        """Recheck exact canonical replay or next chapter before preparing its service."""
        if self.sequence is None:
            raise ExecutionPolicyError('chapter_sequence_unavailable', '请修复宿主 journal 章号检查配置。')
        self.sequence.require_commit(data)

    def snapshot(self, draft_paths: tuple[str, ...] = ()) -> DraftInputs:
        """Bind the complete local read set, including directory membership.

        Returns:
            Source hashes and median of up to three most recent chapter lengths,
            or 2000 characters when no previous chapter exists.

        Raises:
            ExecutionPolicyError: Symlinks leave the workspace, a hidden source
                is found, or the 512-file / 8 MiB snapshot ceiling is exceeded.
        """
        revisions, lengths = self._capture_sources()
        for relative in draft_paths:
            revisions[relative] = hashlib.sha256(self._draft_path(relative).read_bytes()).hexdigest()
        low, high = self._bounds(revisions)
        return DraftInputs(revisions, max(low, min(high, self._default_length(lengths))), high, low)

    def _bounds(self, revisions: dict[str, str]) -> tuple[int, int]:
        """Read per-novel limits only from the already bounded source snapshot.

        Raises:
            ExecutionPolicyError: The JSON object or integer length bounds are invalid.
        """
        relative = "settings/drafting.json"
        if relative not in revisions:
            return 1000, 6000
        raw = (self.root / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != revisions[relative]:
            raise ExecutionPolicyError("draft_settings_changed", "settings/drafting.json changed during snapshot; retry brief confirmation.")
        try:
            value = json.loads(raw)
            maximum = value.get("max_chars", 6000) if isinstance(value, dict) else None
            minimum = value.get("min_chars", 1000) if isinstance(value, dict) else None
            if type(minimum) is not int or type(maximum) is not int or not 200 <= minimum <= maximum <= 20000:
                raise ValueError("invalid bound")
        except (ValueError, UnicodeError):
            raise ExecutionPolicyError("draft_settings_invalid",
                'Set settings/drafting.json to a JSON object with integers 200 <= min_chars <= max_chars <= 20000 (default min_chars=1000 requires max_chars >= 1000), for example {"min_chars": 500, "max_chars": 6000}; no source was changed.') from None
        return minimum, maximum

    def committed_chapters(self) -> tuple[int, ...]:
        """Return only chapter numbers backed by canonical chapter files."""
        return tuple(sorted({int(path.stem) for path in (self.root / "chapters").rglob("*.md") if path.stem.isdecimal()}))

    def commit_volume(self, chapter: int) -> int:
        """Resolve volume from finalized journals, never partially published prose."""
        if self.sequence is None:
            raise ExecutionPolicyError('chapter_sequence_unavailable', '宿主尚未配置 journal 卷号检查；请修复运行时配置。')
        return self.sequence.volume(chapter)

    def validate_brief(self, brief: ChapterBrief) -> None:
        """Reject nonexistent committed chapters and unverifiable premise quotations.

        Uncommitted drafts never satisfy a chapter premise. Draft references
        are validated separately and remain labelled as intent, not fact.
        """
        available = self.committed_chapters()
        if any(chapter not in available for chapter in brief.consult_chapters):
            raise ExecutionPolicyError("draft_uncommitted_chapter", f"consult_chapters may include only committed chapter numbers: {list(available)}; drafts are not prior events")
        for premise in brief.premises:
            paths = [p for p in (self.root / "chapters").rglob("*.md") if p.stem.isdecimal() and int(p.stem) == premise.chapter]
            if premise.chapter >= brief.chapter or not paths or not any(premise.quote in p.read_text(encoding="utf-8") for p in paths):
                raise ExecutionPolicyError("draft_premise_unverified", "Each premise must quote exact text from a committed preceding chapter; remove invented or uncommitted premises")
        for reference in brief.draft_references:
            self._draft_path(reference.path)

    def _draft_path(self, relative: str) -> Path:
        path = self.root / relative
        if (not relative.startswith("drafts/") or ".." in Path(relative).parts or path.suffix != ".md"
                or not path.resolve().is_relative_to((self.root / "drafts").resolve()) or path.is_symlink() or not path.is_file()):
            raise ExecutionPolicyError("draft_reference_scope", "Reference an existing relative drafts/*.md path inside the workspace, without symlinks or parent traversal")
        return path

    @staticmethod
    def _default_length(lengths: list[tuple[str, int]]) -> int:
        default = int(median([length for _, length in sorted(lengths)[-3:]])) if lengths else 2000
        return max(200, min(20000, default))

    def _capture_sources(self) -> tuple[dict[str, str], list[tuple[str, int]]]:
        revisions: dict[str, str] = {}
        lengths: list[tuple[str, int]] = []
        total = 0
        for directory in self.SOURCE_DIRS:
            base = self.root / directory
            if base.is_symlink() or not base.resolve().is_relative_to(self.root):
                raise ExecutionPolicyError("draft_source_scope", "Novel source directories must remain inside the workspace without symlinks")
            for path in sorted(base.rglob("*")) if base.exists() else ():
                if path.is_symlink() or not path.resolve().is_relative_to(self.root):
                    raise ExecutionPolicyError("draft_source_scope", "Remove symlinks from chapter source directories before retrying")
                if not path.is_file():
                    continue
                if any(part.startswith(".") for part in path.relative_to(self.root).parts):
                    continue
                if path.suffix.lower() not in {".md", ".json", ".txt", ".yaml", ".yml"}:
                    continue
                total += path.stat().st_size
                if len(revisions) >= 512 or total > 8 * 1024 * 1024:
                    raise ExecutionPolicyError("draft_source_limit", "Draft inputs exceed 512 files or 8 MiB; narrow the novel sources before retrying")
                raw = path.read_bytes()
                resource = path.relative_to(self.root).as_posix()
                revisions[resource] = hashlib.sha256(raw).hexdigest()
                if directory == "chapters":
                    lengths.append((resource, len(re.sub(r"\s", "", raw.decode("utf-8")))))
        return revisions, lengths

    def write_copy(self, chapter: int, content: str) -> dict[str, Any]:
        """Atomically replace only drafts/<chapter>.md through the injected writer."""
        return self.writer.write(f"drafts/{chapter:04d}.md", content, overwrite=True)

    def review_text(self, chapter: int) -> tuple[str, str]:
        """Read the latest preceding committed chapter tail and bounded settings.

        A missing chapter is labelled explicitly; uncommitted drafts cannot fill
        the gap. Existing snapshot limits and symlink checks run before reading.
        """
        revisions, _ = self._capture_sources()
        previous = [(int(Path(path).stem), path) for path in revisions if path.startswith("chapters/")
                    and Path(path).stem.isdecimal() and int(Path(path).stem) < chapter]
        if previous:
            number, path = max(previous)
            tail = f"来源：{path}（第{number}章，最近已提交前章；目标章为{chapter}）\n" + self._chapter_prose(path)[-3000:]
        else:
            tail = "没有已提交前章；不得用未提交草稿补充。"
        settings = "\n".join(path + "\n" + (self.root / path).read_text(encoding="utf-8")[:2000]
                             for path in sorted(revisions) if path.startswith("settings/"))[:8000]
        return tail, settings or "未提供已提交设定。"

    def story_anchor(self, chapter: int) -> StoryAnchor:
        """Choose the last explicit date in reveal order, excluding draft files.

        Calendar values are not sorted: a later revealed flashback can have an
        earlier date. Unknown is preserved rather than substituted with host time.
        """
        revisions, _ = self._capture_sources()
        paths = sorted((int(Path(path).stem), path) for path in revisions if path.startswith("chapters/")
                       and Path(path).stem.isdecimal() and int(Path(path).stem) < chapter)
        date = re.compile(r"(?P<y>\d{4})(?:年|[-/])(?P<m>\d{1,2})(?:月|[-/])(?P<d>\d{1,2})日?")
        anchor = StoryAnchor()
        for _, path in paths:
            text = self._chapter_prose(path)
            for match in date.finditer(text):
                if 1 <= int(match["m"]) <= 12 and 1 <= int(match["d"]) <= 31:
                    anchor = StoryAnchor(f'{match["y"]}-{int(match["m"]):02d}-{int(match["d"]):02d}', path, match[0])
        return anchor

    def _chapter_prose(self, path: str) -> str:
        """Exclude storage metadata from narrative context and story-time scans.

        Paths have already passed the source snapshot's scope/symlink checks.
        Plain-text fixtures remain supported by frontmatter's no-header parser.
        """
        return frontmatter.loads((self.root / path).read_text(encoding="utf-8")).content

    def read_scopes(self, draft_paths: tuple[str, ...] = ()) -> tuple[str, ...]:
        """Return read scopes; registered capabilities remain the authority ceiling."""
        return tuple(f"filesystem:{(self.root / name).as_posix()}/*" for name in self.SOURCE_DIRS) + tuple(
            f"filesystem:{(self.root / name).as_posix()}#read" for name in self.SOURCE_DIRS
        ) + tuple(f"filesystem:{self._draft_path(path).as_posix()}#read" for path in draft_paths) + (
            f"filesystem:{self.root.as_posix()}#read",
            "domain:novel_workspace", "domain:graph_memory", "domain:cross_session_memory",
        )
