"""Safe author-facing ordinary text files in a novel Workspace.

The typed Workspace stores remain the owners of chapters, settings, outlines,
memory, summaries, storylines and foreshadowing.  This module provides the
smaller seam needed for ordinary author documents that do not have one of
those schemas.  It deliberately keeps path policy, UTF-8 bounds, CAS checks,
and atomic file operations together so Web, MainAgent and background readers
do not each invent a slightly different file boundary.
"""

from __future__ import annotations

import hashlib
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from workspace.vfs import NovelVFS


AUTHOR_TEXT_SUFFIXES = frozenset({".md", ".txt", ".yaml", ".yml", ".json", ".csv", ".toml"})
AUTHOR_FILE_MAX_BYTES = 512 * 1024
AUTHOR_FILE_SEARCH_LIMIT = 300

# These paths have their own semantic owners or are application control/data
# planes.  They may not be modified through ordinary author-file tools.  The
# managed Wiki roots remain readable so one shared read filter can serve
# author-facing browsers and Dreaming evidence collection.
AUTHOR_MANAGED_ROOTS = frozenset({
    "chapters",
    "memory",
    "settings",
    "outline",
    "storylines",
    "foreshadowing",
    "summaries",
})
AUTHOR_PROTECTED_ROOTS = frozenset({
    ".git",
    ".novelagi",
    "chapters",
    "drafts",
    "extracts",
    "corrections",
    "node_modules",
    "__pycache__",
})
# Dreaming/session evidence should not treat prose drafts or committed chapter
# text as project-memory evidence.  Callers can pass this set to ``list``,
# ``search`` and ``read`` without duplicating path rules.
AUTHOR_GIT_INTAKE_EXCLUDED_ROOTS = frozenset({
    "chapters",
    "drafts",
    "extracts",
    "corrections",
})

_RESERVED_FILENAME_RE = re.compile(
    r"^(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)",
    re.IGNORECASE,
)
_PRIVATE_DIRECTORIES = frozenset({"extracts", "corrections", "node_modules", "__pycache__"})
_PRIVATE_STEMS = frozenset({"credentials", "secrets"})


class AuthorFileError(RuntimeError):
    """Base error for ordinary author-file validation and storage failures."""


class AuthorFileValidationError(AuthorFileError, ValueError):
    """Raised when a path or UTF-8 document payload violates the interface."""


class AuthorFileNotFound(AuthorFileError, LookupError):
    """Raised when an author-file read or move source does not exist."""

    def __init__(self, path: str) -> None:
        self.path = path
        super().__init__(f"author file not found: {path!r}")


class AuthorFileProtectedPath(AuthorFileValidationError):
    """Raised when an ordinary tool targets a managed or control-plane path."""

    def __init__(self, path: str, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"author file path is protected ({reason}): {path!r}")


class AuthorFileConflict(AuthorFileError):
    """Raised when a file changed or a create/move destination is occupied."""

    def __init__(
        self,
        path: str,
        expected_revision: str | None,
        actual_revision: str | None,
        *,
        reason: str,
    ) -> None:
        self.path = path
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        self.reason = reason
        super().__init__(
            f"author file conflict ({reason}): path={path!r}, "
            f"expected={expected_revision!r}, actual={actual_revision!r}"
        )


@dataclass(frozen=True, slots=True)
class AuthorFileEntry:
    """One author-visible directory entry.

    ``managed`` identifies an existing typed Wiki owner.  A managed entry can
    be read through this module, but its ordinary write capability is false.
    ``revision`` is present for files and omitted for directories.
    """

    path: str
    name: str
    kind: Literal["file", "directory"]
    managed: bool
    writable: bool
    revision: str | None = None
    size: int | None = None


@dataclass(frozen=True, slots=True)
class AuthorFileDocument:
    """A bounded UTF-8 document and its content revision."""

    path: str
    name: str
    text: str
    revision: str
    size: int
    managed: bool
    writable: bool


@dataclass(frozen=True, slots=True)
class AuthorFileMatch:
    """One bounded text-search match."""

    path: str
    name: str
    snippet: str
    revision: str
    managed: bool


@dataclass(frozen=True, slots=True)
class AuthorFileReceipt:
    """Result of a revision-aware create/edit/move operation."""

    operation: Literal["create", "edit", "move"]
    path: str
    destination: str | None
    revision_before: str | None
    revision_after: str
    changed: bool
    size: int


class AuthorFilePolicy:
    """Validate author-visible paths against one trusted Workspace root.

    The policy is intentionally independent of Web, MainAgent and Dreaming.
    ``validate_read`` permits managed Wiki paths by default, while
    ``validate_write`` permits only ordinary non-reserved files.  Every
    existing path component is checked with ``lstat`` so symlinks and Windows
    junctions cannot widen the trusted Workspace scope.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    @staticmethod
    def private_component(name: str) -> bool:
        """Identify hidden, infrastructure, and credential paths at any depth."""
        normalized = name.casefold()
        return (normalized.startswith(".") or normalized in _PRIVATE_DIRECTORIES
                or normalized.split(".")[0] in _PRIVATE_STEMS)

    @staticmethod
    def normalize(path: str, *, allow_empty: bool = False) -> str:
        """Normalize a strict POSIX workspace path without resolving it.

        Args:
            path: Workspace-relative path using ``/`` separators.
            allow_empty: Whether the empty string is accepted as the root
                directory selector for list/search.

        Returns:
            The same canonical path string.

        Raises:
            AuthorFileValidationError: If the path is absolute, contains a
                Windows separator/drive, traversal/control markers, or a
                reserved filename component.
        """
        if not isinstance(path, str):
            raise AuthorFileValidationError("path must be a string")
        if not path:
            if allow_empty:
                return ""
            raise AuthorFileValidationError("path must not be empty")
        if path != path.strip() or "\\" in path or ":" in path:
            raise AuthorFileValidationError("path must be a canonical relative POSIX path")
        relative = PurePosixPath(path)
        if relative.is_absolute() or relative.as_posix() != path or not relative.parts:
            raise AuthorFileValidationError("path must be a canonical relative POSIX path")
        for part in relative.parts:
            if part in {"", ".", ".."} or any(ord(char) < 32 for char in part):
                raise AuthorFileValidationError("path contains a traversal or control component")
            if part != part.rstrip(". ") or _RESERVED_FILENAME_RE.match(part):
                raise AuthorFileValidationError("path contains an unsafe filename component")
        return path

    @staticmethod
    def _root_name(path: str) -> str:
        return path.split("/", 1)[0].casefold()

    @classmethod
    def is_managed(cls, path: str) -> bool:
        """Return whether the path belongs to a typed Workspace owner."""
        return cls._root_name(path) in AUTHOR_MANAGED_ROOTS

    @classmethod
    def is_protected(cls, path: str) -> bool:
        """Return whether the path belongs to a control or excluded root."""
        return cls._root_name(path) in AUTHOR_PROTECTED_ROOTS

    def validate_read(
        self,
        path: str,
        *,
        allow_empty: bool = False,
        include_managed: bool = True,
        exclude_roots: Iterable[str] = (),
        directory: bool | None = None,
        allow_prose: bool = False,
    ) -> tuple[str, Path]:
        """Validate and resolve one author-visible path for reading/listing.

        Args:
            path: Canonical relative file/directory path.
            allow_empty: Permit the Workspace root for a directory listing.
            include_managed: Include typed Wiki roots such as ``settings`` and
                ``memory``.  Managed paths remain read-only in this module.
            exclude_roots: Additional top-level roots to omit, for example
                ``AUTHOR_GIT_INTAKE_EXCLUDED_ROOTS`` for Dreaming intake.
            directory: ``True`` requires a directory, ``False`` requires a
                regular file, and ``None`` accepts either.
            allow_prose: Permit the existing chapter and draft browser roots.

        Returns:
            Canonical virtual path and an absolute path beneath ``root``.

        Raises:
            AuthorFileNotFound: If the target or a required directory is
                missing, or the target is not the requested kind.
            AuthorFileProtectedPath: If a control, symlink or excluded path is
                encountered.
        """
        normalized = self.normalize(path, allow_empty=allow_empty)
        if normalized:
            root_name = self._root_name(normalized)
            excluded = {str(item).casefold().strip("/") for item in exclude_roots}
            protected = root_name in AUTHOR_PROTECTED_ROOTS and not (
                allow_prose and root_name in {"chapters", "drafts"}
            )
            if protected or root_name in excluded:
                raise AuthorFileProtectedPath(normalized, "protected or excluded root")
            if not include_managed and root_name in AUTHOR_MANAGED_ROOTS:
                raise AuthorFileProtectedPath(normalized, "managed Wiki root")
        target = self._checked_path(normalized, allow_missing=False)
        if directory is True and not target.is_dir():
            raise AuthorFileNotFound(normalized)
        if directory is False and not target.is_file():
            raise AuthorFileNotFound(normalized)
        if directory is None and not target.exists():
            raise AuthorFileNotFound(normalized)
        return normalized, target

    def validate_write(self, path: str, *, allow_missing: bool = True) -> tuple[str, Path]:
        """Validate an ordinary author-file write target.

        Managed stores and control/excluded roots are never writable through
        this interface.  Missing parents are accepted, but any existing
        parent must be a real directory and not a link.
        """
        normalized = self.normalize(path)
        root_name = self._root_name(normalized)
        if root_name in AUTHOR_PROTECTED_ROOTS:
            raise AuthorFileProtectedPath(normalized, "protected root")
        if root_name in AUTHOR_MANAGED_ROOTS:
            raise AuthorFileProtectedPath(normalized, "managed Wiki owner")
        self._validate_text_suffix(normalized)
        target = self._checked_path(normalized, allow_missing=allow_missing)
        if target.exists() and not target.is_file():
            raise AuthorFileValidationError("author file target must be a regular file")
        return normalized, target

    def _checked_path(self, normalized: str, *, allow_missing: bool) -> Path:
        candidate = self.root / normalized
        cursor = self.root
        parts = PurePosixPath(normalized).parts if normalized else ()
        if any(self.private_component(part) for part in parts):
            raise AuthorFileProtectedPath(normalized, "hidden or private path")
        for index, part in enumerate(parts):
            cursor = cursor / part
            if self._linked(cursor):
                raise AuthorFileProtectedPath(normalized, "symbolic link or junction")
            exists = cursor.exists()
            if not exists:
                if allow_missing:
                    break
                raise AuthorFileNotFound(normalized)
            if index < len(parts) - 1 and not cursor.is_dir():
                raise AuthorFileNotFound(normalized)
        try:
            resolved = candidate.resolve(strict=False)
            resolved.relative_to(self.root)
        except (OSError, ValueError) as error:
            raise AuthorFileProtectedPath(normalized, "workspace escape") from error
        if not allow_missing and not resolved.exists():
            raise AuthorFileNotFound(normalized)
        return resolved

    @staticmethod
    def _linked(path: Path) -> bool:
        try:
            metadata = path.lstat()
        except FileNotFoundError:
            return False
        return stat.S_ISLNK(metadata.st_mode) or (
            getattr(metadata, "st_reparse_tag", 0) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)
        )

    @staticmethod
    def _validate_text_suffix(path: str) -> None:
        suffix = Path(path).suffix.casefold()
        if suffix not in AUTHOR_TEXT_SUFFIXES:
            raise AuthorFileValidationError(
                f"unsupported author text extension: {suffix or '<none>'}"
            )


class AuthorFileStore:
    """Read and mutate ordinary author documents through a safe VFS seam.

    The store does not acquire the application writer lock itself.  The
    MainAgent author adapter owns the lock, effect receipt and idle gate around
    a complete ToolCall; direct callers such as Dreaming should use the same
    ``workspace_mutation`` context before invoking a write.
    """

    def __init__(self, vfs: NovelVFS) -> None:
        self.vfs = vfs
        self.policy = AuthorFilePolicy(vfs.root)

    def validate_write(self, path: str, *, allow_missing: bool = True) -> tuple[str, Path]:
        """Check an ordinary write target when the host assesses a tool call."""
        return self.policy.validate_write(path, allow_missing=allow_missing)

    def list(
        self,
        path: str = "",
        *,
        include_managed: bool = True,
        exclude_roots: Iterable[str] = (),
    ) -> list[AuthorFileEntry]:
        """List safe immediate children beneath an author-visible directory."""
        normalized, directory = self.policy.validate_read(
            path,
            allow_empty=True,
            include_managed=include_managed,
            exclude_roots=exclude_roots,
            directory=True,
        )
        entries: list[AuthorFileEntry] = []
        for child in sorted(directory.iterdir(), key=lambda item: (item.is_file(), item.name.casefold())):
            child_path = child.relative_to(self.vfs.root).as_posix()
            try:
                child_normalized, checked = self.policy.validate_read(
                    child_path,
                    include_managed=include_managed,
                    exclude_roots=exclude_roots,
                    directory=None,
                )
            except (AuthorFileError, OSError):
                continue
            is_file = checked.is_file()
            if is_file:
                try:
                    self.policy._validate_text_suffix(child_normalized)
                    with checked.open("rb") as stream:
                        raw = stream.read(AUTHOR_FILE_MAX_BYTES + 1)
                except (AuthorFileError, OSError):
                    continue
                if len(raw) > AUTHOR_FILE_MAX_BYTES:
                    continue
                revision = _revision(raw)
                size = len(raw)
            else:
                revision, size = None, None
            managed = self.policy.is_managed(child_normalized)
            entries.append(AuthorFileEntry(
                child_normalized,
                checked.name,
                "file" if is_file else "directory",
                managed,
                not managed and not self.policy.is_protected(child_normalized),
                revision,
                size,
            ))
        return entries

    def read(
        self,
        path: str,
        *,
        include_managed: bool = True,
        exclude_roots: Iterable[str] = (),
        preserve_line_endings: bool = False,
    ) -> AuthorFileDocument:
        """Read a bounded UTF-8 document and its byte revision.

        The internal exact-text mode preserves line endings and a UTF-8 BOM for
        patch compilation and compare-and-swap. Tool reads use the normalized text.
        """
        normalized, target = self.policy.validate_read(
            path,
            include_managed=include_managed,
            exclude_roots=exclude_roots,
            directory=False,
        )
        self.policy._validate_text_suffix(normalized)
        with target.open("rb") as stream:
            raw = stream.read(AUTHOR_FILE_MAX_BYTES + 1)
        if len(raw) > AUTHOR_FILE_MAX_BYTES:
            raise AuthorFileValidationError(
                f"author file exceeds {AUTHOR_FILE_MAX_BYTES} bytes: {normalized!r}"
            )
        try:
            text = (raw.decode("utf-8") if preserve_line_endings
                    else raw.decode("utf-8-sig").replace("\r\n", "\n"))
        except UnicodeDecodeError as error:
            raise AuthorFileValidationError("author file is not valid UTF-8") from error
        if "\x00" in text:
            raise AuthorFileValidationError("author file is not plain text")
        managed = self.policy.is_managed(normalized)
        return AuthorFileDocument(
            normalized,
            target.name,
            text,
            _revision(raw),
            len(raw),
            managed,
            not managed,
        )

    def search(
        self,
        query: str,
        path: str = "",
        *,
        include_managed: bool = True,
        exclude_roots: Iterable[str] = (),
        limit: int = AUTHOR_FILE_SEARCH_LIMIT,
    ) -> list[AuthorFileMatch]:
        """Search path names and UTF-8 text below a safe directory.

        Search is literal and case-insensitive.  It returns bounded snippets,
        not complete documents; callers can use ``read`` when more context is
        needed.
        """
        if not isinstance(query, str) or not query.strip():
            raise AuthorFileValidationError("search query must not be empty")
        if not isinstance(limit, int) or limit < 1 or limit > AUTHOR_FILE_SEARCH_LIMIT:
            raise AuthorFileValidationError(
                f"search limit must be between 1 and {AUTHOR_FILE_SEARCH_LIMIT}"
            )
        normalized, directory = self.policy.validate_read(
            path,
            allow_empty=True,
            include_managed=include_managed,
            exclude_roots=exclude_roots,
            directory=True,
        )
        needle = query.casefold()
        matches: list[AuthorFileMatch] = []
        pending = [directory]
        while pending and len(matches) < limit:
            current = pending.pop()
            for child in sorted(current.iterdir(), key=lambda item: item.name.casefold()):
                if child.is_dir():
                    child_path = child.relative_to(self.vfs.root).as_posix()
                    try:
                        self.policy.validate_read(
                            child_path,
                            include_managed=include_managed,
                            exclude_roots=exclude_roots,
                            directory=True,
                        )
                    except (AuthorFileError, OSError):
                        continue
                    pending.append(child)
                    continue
                if not child.is_file():
                    continue
                child_path = child.relative_to(self.vfs.root).as_posix()
                try:
                    self.policy.validate_read(
                        child_path,
                        include_managed=include_managed,
                        exclude_roots=exclude_roots,
                        directory=False,
                    )
                    self.policy._validate_text_suffix(child_path)
                    with child.open("rb") as stream:
                        raw = stream.read(AUTHOR_FILE_MAX_BYTES + 1)
                    if len(raw) > AUTHOR_FILE_MAX_BYTES:
                        continue
                    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
                except (AuthorFileError, OSError, UnicodeDecodeError):
                    continue
                if "\x00" in text:
                    continue
                if needle not in child_path.casefold() and needle not in text.casefold():
                    continue
                snippet = _snippet(text, needle)
                matches.append(AuthorFileMatch(
                    child_path,
                    child.name,
                    snippet,
                    _revision(raw),
                    self.policy.is_managed(child_path),
                ))
                if len(matches) >= limit:
                    break
        return matches

    def create(self, path: str, content: str) -> AuthorFileReceipt:
        """Create one ordinary document; existing files are never overwritten."""
        normalized, target = self.policy.validate_write(path, allow_missing=True)
        text = _validate_content(content)
        if target.exists():
            current = self.read(normalized, include_managed=False)
            raise AuthorFileConflict(normalized, None, current.revision, reason="target exists")
        target.parent.mkdir(parents=True, exist_ok=True)
        self.vfs.write_text(normalized, text)
        updated = self.read(normalized, include_managed=False)
        return AuthorFileReceipt("create", normalized, None, None, updated.revision, True, updated.size)

    def edit(
        self,
        path: str,
        expected_revision: str,
        old_text: str,
        new_text: str,
        *,
        preserve_line_endings: bool = False,
    ) -> AuthorFileReceipt:
        """Replace one ordinary document after exact revision and text checks.

        With preserve_line_endings, the compiled patch supplies the exact line
        endings. Existing full-text callers use the host text I/O policy.
        """
        normalized, _ = self.policy.validate_write(path, allow_missing=False)
        current = self.read(normalized, include_managed=False, preserve_line_endings=preserve_line_endings)
        if current.revision != expected_revision:
            raise AuthorFileConflict(
                normalized, expected_revision, current.revision, reason="revision mismatch"
            )
        if current.text != old_text:
            raise AuthorFileConflict(
                normalized, expected_revision, current.revision, reason="old_text mismatch"
            )
        text = _validate_content(new_text)
        if old_text == text:
            return AuthorFileReceipt(
                "edit", normalized, None, current.revision, current.revision, False, current.size
            )
        self.vfs.write_text(normalized, text, newline="" if preserve_line_endings else None)
        updated = self.read(normalized, include_managed=False)
        return AuthorFileReceipt(
            "edit", normalized, None, current.revision, updated.revision, True, updated.size
        )

    def move(
        self,
        path: str,
        destination: str,
        expected_revision: str,
    ) -> AuthorFileReceipt:
        """Move/rename one ordinary document without overwriting its destination."""
        source, source_target = self.policy.validate_write(path, allow_missing=False)
        target, target_path = self.policy.validate_write(destination, allow_missing=True)
        if source == target:
            raise AuthorFileValidationError("move destination must differ from source")
        current = self.read(source, include_managed=False)
        if current.revision != expected_revision:
            raise AuthorFileConflict(
                source, expected_revision, current.revision, reason="revision mismatch"
            )
        if target_path.exists():
            actual = None
            try:
                actual = self.read(target, include_managed=False).revision
            except AuthorFileError:
                pass
            raise AuthorFileConflict(target, None, actual, reason="destination exists")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        source_target.replace(target_path)
        return AuthorFileReceipt(
            "move", source, target, current.revision, current.revision, True, current.size
        )


def _validate_content(content: str) -> str:
    if not isinstance(content, str):
        raise AuthorFileValidationError("author file content must be a string")
    raw = content.encode("utf-8")
    if len(raw) > AUTHOR_FILE_MAX_BYTES:
        raise AuthorFileValidationError(
            f"author file exceeds {AUTHOR_FILE_MAX_BYTES} bytes"
        )
    if "\x00" in content:
        raise AuthorFileValidationError("author file content must be plain text")
    return content


def _revision(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _snippet(text: str, needle: str, *, radius: int = 120) -> str:
    index = text.casefold().find(needle)
    if index < 0:
        return text[: radius * 2].strip()
    start = max(0, index - radius)
    end = min(len(text), index + len(needle) + radius)
    snippet = text[start:end].strip()
    if start:
        snippet = "…" + snippet
    if end < len(text):
        snippet += "…"
    return snippet
