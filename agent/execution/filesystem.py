"""Workspace-scoped filesystem backend used by MainAgent builtin tools."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Iterable, Protocol, runtime_checkable

from agent.execution.errors import ExecutionPolicyError, bounded_text


class FilesystemReadGuard(Protocol):
    """Dynamic consistency checks, separate from static filesystem authority."""
    def check(self, path: Path) -> None: ...
    def readable(self, path: Path) -> bool: ...


@runtime_checkable
class FilesystemEntryAnnotations(Protocol):
    """Supply metadata-only visibility for temporarily unreadable entries."""

    def annotation(self, path: Path) -> str | None:
        """Describe a listed entry without reading its content.

        Args:
            path: Resolved path already inside the static read scope.

        Returns:
            Current temporary read restriction, or None when unrestricted.

        Raises:
            Exception: Reading authoritative guard state fails; callers fail closed.

        Transactions:
            The provider owns read snapshots; no effect or write is authorized.
        """
        ...


def _inside(path: Path, roots: tuple[Path, ...]) -> bool:
    """Check whether a resolved workspace path is inside an allowed root.

    Args:
        path: ``Path`` candidate such as ``/workspace/novel7/drafts/ch.00012.md``.
        roots: ``tuple[Path, ...]`` configured roots, e.g.
            ``(Path("/workspace/novel7/drafts"),)``.

    Returns:
        ``bool`` that is ``True`` for the chapter draft beneath ``drafts`` and
        ``False`` for a sibling such as ``/workspace/secrets.env``.

    Example:
        ``_inside(Path("/workspace/novel7/drafts/ch.00012.md"), (Path("/workspace/novel7/drafts"),))`` returns ``True``.
    """
    return any(path == root or root in path.parents for root in roots)


class FilesystemBackend:
    """Provide bounded file operations scoped to explicit workspace roots.

    Args:
        workspace_root: Existing ``str | Path`` for one novel's workspace;
            every read/write scope must be beneath it.
        read_roots: ``Iterable[str | Path]`` directories visible to tools,
            e.g. the novel's ``chapters`` and ``outline`` directories.
        excluded_read_roots: Subtrees hidden inside those read roots; resolved
            aliases into them are hidden too. Write scopes are independent.
        write_roots: ``Iterable[str | Path]`` writable directories, e.g. only
            the novel's ``drafts`` directory.
        max_read_bytes: ``int`` per-read byte ceiling, e.g. ``8`` in the
            bounded-read acceptance case.
        max_write_bytes: ``int`` per-write byte ceiling, e.g. ``100`` for a
            small workspace edit.
        max_results: ``int`` cap for listing/search results, e.g. ``50``.

    Raises:
        ValueError: If root or limits are invalid, or a scope escapes the workspace.

    Example:
        Scope one novel's chapter sources for reading and its draft folder for
        edits; the workspace directories already exist when the backend starts::

            workspace = Path("/srv/novels/novel7")
            backend = FilesystemBackend(
                workspace,
                read_roots=(workspace / "chapters", workspace / "outline"),
                write_roots=(workspace / "drafts",),
                max_read_bytes=1_000_000,
                max_write_bytes=100_000,
                max_results=100,
            )
            assert backend.resource("drafts/ch.00012.md", write=True).endswith("#write")
    """

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        read_roots: Iterable[str | Path] = (),
        excluded_read_roots: Iterable[str | Path] = (),
        write_roots: Iterable[str | Path] = (),
        max_read_bytes: int = 1_000_000,
        max_write_bytes: int = 1_000_000,
        max_results: int = 500,
        read_guard: FilesystemReadGuard | None = None,
    ) -> None:
        """Resolve roots and validate workspace and resource limits.

        Args:
            workspace_root: Existing directory containing this novel's files.
            read_roots: Directories inside the workspace that tools may read.
            excluded_read_roots: Subtrees hidden from direct and recursive reads,
                including aliases resolving into them. Does not affect writes.
            write_roots: Directories inside the workspace that tools may modify.
            max_read_bytes: Positive byte cap for each read.
            max_write_bytes: Positive byte cap for each write.
            max_results: Positive cap for listing and search results.
            read_guard: Optional per-call consistency guard. Direct reads raise
                its actionable refusal; traversal filters unreadable entries.

        Returns:
            ``None`` after storing the resolved workspace and validated scopes.
            Construction performs no file writes.

        Raises:
            ValueError: If the workspace does not exist or a limit or scope is
                invalid.

        Example:
            A chapter workspace configures ``chapters`` and ``outline`` as read
            roots and ``drafts`` as a write root; tools are then confined to those
            subdirectories.
        """
        root = Path(workspace_root).resolve()
        if not root.is_dir():
            raise ValueError("workspace_root must be an existing directory")
        if min(max_read_bytes, max_write_bytes, max_results) <= 0:
            raise ValueError("filesystem limits must be positive")
        self.workspace_root = root
        self.read_guard = read_guard
        self.read_roots = self._roots(read_roots or (root,))
        self.excluded_read_roots = self._roots(excluded_read_roots)
        self.write_roots = self._roots(write_roots)
        self.max_read_bytes = max_read_bytes
        self.max_write_bytes = max_write_bytes
        self.max_results = max_results

    def _roots(self, values: Iterable[str | Path]) -> tuple[Path, ...]:
        """Resolve roots and reject any outside the workspace directory.

        Args:
            values: ``Iterable[str | Path]`` roots for this novel, such as
                ``(workspace / "chapters", workspace / "drafts")``.

        Returns:
            ``tuple[Path, ...]`` absolute roots after resolution. For the
            example, both directories remain beneath ``workspace_root``.

        Raises:
            ValueError: If any resolved root escapes the workspace.

        Example:
            ``roots = backend._roots((workspace / "chapters", workspace / "drafts"))``
        """
        roots = tuple(Path(value).resolve() for value in values)
        for root in roots:
            if not _inside(root, (self.workspace_root,)):
                raise ValueError(f"filesystem root escapes workspace: {root}")
        return roots

    def resolve(self, value: str, *, write: bool = False, must_exist: bool = False) -> Path:
        """Resolve a path and enforce the selected operation scope.

        Args:
            value: ``str`` path relative to the novel root, e.g.
                ``"chapters/ch.00012.md"``.
            write: ``bool`` selecting the draft write scope; pass ``True`` for
                ``"drafts/ch.00012.md"`` and ``False`` for a chapter source.
            must_exist: ``bool`` requiring the path to exist, e.g. ``True``
                before reading an existing chapter.

        Returns:
            Absolute ``Path`` beneath the selected roots, e.g.
            ``workspace / "chapters/ch.00012.md"`` for a read.

        Raises:
            ExecutionPolicyError: If the path is invalid, out of scope, or missing.

        Example:
            ``source = backend.resolve("chapters/ch.00012.md", must_exist=True)``
        """
        if not isinstance(value, str) or not value.strip():
            raise ExecutionPolicyError("invalid_path", "path must be non-empty text")
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = self.workspace_root / candidate
        resolved = candidate.resolve(strict=False)
        if not write and self.read_guard is not None:
            self.read_guard.check(resolved)
        roots = self.write_roots if write else self.read_roots
        if not roots or not _inside(resolved, roots) or (not write and not self._readable(resolved)):
            raise ExecutionPolicyError(
                "path_outside_scope",
                self._scope_message(write=write),
            )
        if must_exist and not resolved.exists():
            raise ExecutionPolicyError("path_not_found", "requested path does not exist")
        return resolved

    def _scope_message(self, *, write: bool) -> str:
        """Explain configured scope using workspace-relative labels only.

        Returns:
            A denial diagnostic without the rejected path or external absolute
            paths. Read exclusions are reported as configured, not invented.
            This formats existing policy and performs no I/O or authorization.
        """
        action = "写入" if write else "读取"
        roots = self.write_roots if write else self.read_roots
        message = ("resolved path is outside the permitted filesystem scope; "
                   f"只允许{action}：{self._root_labels(roots)}（相对于工作区）")
        if not write and self.excluded_read_roots:
            message += f"；不可读：{self._root_labels(self.excluded_read_roots)}"
        return message

    def _root_labels(self, roots: tuple[Path, ...]) -> str:
        """Format already-validated roots; ./ denotes the workspace itself."""
        return ", ".join(self._relative(root).rstrip("/") + "/" for root in roots) or "（无允许目录）"

    def _readable(self, resolved: Path) -> bool:
        """Apply the same read scope to direct paths and traversal results.

        Args:
            resolved: Canonical absolute path, with symlinks already resolved.

        Returns:
            Whether the path is allowed and outside every excluded subtree.
            Write authorization remains governed solely by write_roots.
        """
        return (_inside(resolved, self.read_roots) and not _inside(resolved, self.excluded_read_roots)
                and (self.read_guard is None or self.read_guard.readable(resolved)))

    def _listed(self, resolved: Path) -> bool:
        if not _inside(resolved, self.read_roots) or _inside(resolved, self.excluded_read_roots):
            return False
        return isinstance(self.read_guard, FilesystemEntryAnnotations) or self._readable(resolved)

    def _entry_annotation(self, resolved: Path) -> dict[str, str]:
        if isinstance(self.read_guard, FilesystemEntryAnnotations):
            text = self.read_guard.annotation(resolved)
            if text:
                return {"read_status": text}
        return {}

    def resource(self, value: str, *, write: bool = False) -> str:
        """Build a canonical capability resource string for a scoped path.

        Args:
            value: ``str`` chapter or draft path inside this novel workspace.
            write: ``bool`` operation kind; ``True`` builds a draft-write
                resource and ``False`` builds a source-read resource.

        Returns:
            Canonical ``str`` capability key, e.g.
            ``"filesystem:/srv/novels/novel7/drafts/ch.00012.md#write"``.

        Example:
            ``resource = backend.resource("drafts/ch.00012.md", write=True)``
        """
        path = self.resolve(value, write=write)
        mode = "write" if write else "read"
        return f"filesystem:{path.as_posix()}#{mode}"

    def read(self, path: str, *, offset: int = 0, limit: int | None = None) -> dict:
        """Read a bounded byte range from an allowed regular file.

        Args:
            path: ``str`` existing chapter path under a read root, e.g.
                ``"write/first.txt"`` in the bounded-read acceptance case.
            offset: Non-negative ``int`` byte offset; ``0`` reads from the
                beginning of that file.
            limit: Positive ``int | None`` byte cap, clamped to the configured
                maximum; ``4`` returns a four-byte preview in the test.

        Returns:
            ``dict[str, str | int | bool]`` with ``path``, ``content``,
            ``offset``, ``bytes``, and ``truncated``. Reading the test's
            ``"alpha"`` file with ``limit=4`` returns
            ``{"path": "write/first.txt", "content": "alph", "offset": 0, "bytes": 4, "truncated": True}``.

        Raises:
            ExecutionPolicyError: If scope, file kind, path, or range is invalid.

        Example:
            ``preview = backend.read("write/first.txt", limit=4)`` returns the four-byte preview and marks it truncated.
        """
        target = self.resolve(path, must_exist=True)
        if not target.is_file():
            raise ExecutionPolicyError("not_a_file", "requested path is not a file")
        if offset < 0 or (limit is not None and limit <= 0):
            raise ExecutionPolicyError("invalid_range", "offset/limit is invalid")
        requested = min(limit or self.max_read_bytes, self.max_read_bytes)
        with target.open("rb") as stream:
            stream.seek(offset)
            raw = stream.read(requested + 1)
        content, truncated = bounded_text(raw, requested)
        return {
            "path": self._relative(target),
            "content": content,
            "offset": offset,
            "bytes": min(len(raw), requested),
            "truncated": truncated,
        }

    def metadata(self, path: str) -> dict:
        """Return metadata for an existing scoped path.

        Args:
            path: ``str`` existing scoped chapter directory or file, e.g.
                ``"write"`` for the test directory.

        Returns:
            ``dict[str, str | int]`` containing relative ``path``, ``kind``,
            byte ``size``, and filesystem ``modified_ns``. For the test's
            ``write/first.txt`` it reports ``kind="file"`` and ``size=5``.

        Example:
            ``metadata = backend.metadata("write/first.txt")``
        """
        target = self.resolve(path, must_exist=True)
        stat = target.stat()
        return {
            "path": self._relative(target),
            "kind": "directory" if target.is_dir() else "file",
            "size": stat.st_size,
            "modified_ns": stat.st_mtime_ns,
        }

    def list(self, path: str = ".", *, recursive: bool = False, limit: int = 100) -> dict:
        """List scoped directory entries with a result limit.

        Args:
            path: ``str`` existing scoped directory, e.g. ``"write"`` in the
                workspace-bound test.
            recursive: ``bool``; ``False`` lists direct entries while ``True``
                descends into chapter subdirectories.
            limit: Positive ``int`` requested cap, clamped to ``max_results``;
                ``1`` returns at most one entry and reports truncation if more exist.

        Returns:
            ``dict[str, Any]`` with ``entries``, effective ``limit``, and
            ``truncated``; each entry contains its relative ``path`` and
            ``kind``. With first.txt and second.txt and ``limit=1``, the result
            contains the sorted first entry and ``truncated=True``.

        Example:
            ``listing = backend.list("write", limit=1)`` returns one sorted file entry and indicates that the other file was omitted.
        """
        target = self.resolve(path, must_exist=True)
        if not target.is_dir():
            raise ExecutionPolicyError("not_a_directory", "requested path is not a directory")
        bound = self._limit(limit)
        iterator = target.rglob("*") if recursive else target.iterdir()
        entries = []
        for item in sorted(iterator, key=lambda value: value.as_posix()):
            resolved = item.resolve(strict=False)
            if not self._listed(resolved):
                continue
            entries.append({
                "path": self._relative(resolved),
                "kind": "directory" if resolved.is_dir() else "file",
                **self._entry_annotation(resolved),
            })
            if len(entries) > bound:
                break
        return {"entries": entries[:bound], "limit": bound, "truncated": len(entries) > bound}

    def glob(self, pattern: str, *, path: str = ".", limit: int = 100) -> dict:
        """Match a relative glob beneath a scoped directory.

        Args:
            pattern: ``str`` relative glob without parent traversal, e.g.
                ``"ch.*.md"`` for chapter markdown files.
            path: ``str`` existing scoped root, e.g. ``"chapters"``.
            limit: Positive ``int`` cap clamped to ``max_results``; e.g.
                ``20`` chapter paths for a search panel.

        Returns:
            ``dict[str, Any]`` with sorted relative ``matches``, effective
            ``limit``, and ``truncated``. For one matching file the shape is
            ``{"matches": ["chapters/ch.00012.md"], "limit": 20, "truncated": False}``.

        Raises:
            ExecutionPolicyError: If the pattern or root is invalid.

        Example:
            ``matches = backend.glob("ch.*.md", path="chapters", limit=20)``
        """
        if not pattern or Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            raise ExecutionPolicyError("invalid_pattern", "glob pattern must be relative and scoped")
        target = self.resolve(path, must_exist=True)
        if not target.is_dir():
            raise ExecutionPolicyError("not_a_directory", "glob root is not a directory")
        bound = self._limit(limit)
        matches = []
        annotations = {}
        for item in sorted(target.glob(pattern), key=lambda value: value.as_posix()):
            resolved = item.resolve(strict=False)
            if not self._listed(resolved):
                continue
            matches.append(self._relative(resolved))
            annotation = self._entry_annotation(resolved)
            if annotation:
                annotations[self._relative(resolved)] = annotation["read_status"]
            if len(matches) > bound:
                break
        return {"matches": matches[:bound], "limit": bound, "truncated": len(matches) > bound,
                **({"annotations": {path: annotations[path] for path in matches[:bound] if path in annotations}} if annotations else {})}

    def grep(
        self,
        pattern: str,
        *,
        path: str = ".",
        glob: str = "*",
        regex: bool = False,
        case_sensitive: bool = False,
        limit: int = 100,
    ) -> dict:
        """Search scoped, bounded UTF-8 text files for a pattern.

        Args:
            pattern: ``str`` literal or regex to find in chapter text, e.g.
                ``"Lin Yue"`` when tracing a revealed alias.
            path: ``str`` scoped chapter directory, e.g. ``"chapters"``.
            glob: ``str`` relative filename filter, e.g. ``"ch.*.md"``.
            regex: ``bool``; keep ``False`` for the literal alias search.
            case_sensitive: ``bool``; ``False`` finds the alias regardless of
                capitalization.
            limit: Positive ``int`` match cap, e.g. ``20`` results for a
                chapter-research call.

        Returns:
            ``dict[str, Any]`` with ``matches`` entries containing relative
            ``path``, one-based ``line``, and bounded matching ``text``, plus
            ``limit`` and ``truncated``. A match for the alias identifies the
            chapter file and exact line containing it.

        Example:
            ``hits = backend.grep("Lin Yue", path="chapters", glob="ch.*.md", limit=20)``
        """
        target = self.resolve(path, must_exist=True)
        bound = self._limit(limit)
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            matcher = re.compile(pattern if regex else re.escape(pattern), flags)
        except re.error as exc:
            raise ExecutionPolicyError("invalid_pattern", f"invalid search pattern: {exc}") from exc
        candidates = (target,) if target.is_file() else target.rglob(glob)
        matches = []
        for candidate in sorted(candidates, key=lambda value: value.as_posix()):
            resolved = candidate.resolve(strict=False)
            if not resolved.is_file() or not self._readable(resolved):
                continue
            try:
                raw = resolved.read_bytes()
            except OSError:
                continue
            if len(raw) > self.max_read_bytes or b"\0" in raw:
                continue
            for line_number, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
                if matcher.search(line):
                    snippet, _ = bounded_text(line, 2_000)
                    matches.append({
                        "path": self._relative(resolved),
                        "line": line_number,
                        "text": snippet,
                    })
                    if len(matches) >= bound:
                        return {"matches": matches, "limit": bound, "truncated": True}
        return {"matches": matches, "limit": bound, "truncated": False}

    def write(self, path: str, content: str, *, overwrite: bool = False) -> dict:
        """Atomically write UTF-8 text to an allowed write path.

        Args:
            path: ``str`` under a write root, e.g. ``"drafts/ch.00012.md"``.
            content: ``str`` UTF-8 chapter draft content to persist.
            overwrite: ``bool``; pass ``True`` only when replacing an existing
                draft; otherwise an existing target is rejected.

        Returns:
            ``dict[str, str | int]`` receipt with workspace-relative ``path``,
            UTF-8 ``bytes`` written, and the content's SHA-256 digest.

        Raises:
            ExecutionPolicyError: If scope, size, or overwrite rules reject the write.

        Example:
            ``receipt = backend.write("drafts/ch.00012.md", "Lin finds the brass key.\\n")`` stores the UTF-8 draft and returns its byte count and digest.
        """
        target, raw = self._prepare_write(path, content, overwrite=overwrite)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write(target, raw)
        return self._write_result(target, raw)

    def _prepare_write(self, path, content, *, overwrite=False):
        """Shared write preflight for execution and verification capture."""
        target = self.resolve(path, write=True)
        raw = content.encode("utf-8")
        if len(raw) > self.max_write_bytes:
            raise ExecutionPolicyError("output_too_large", "write exceeds configured byte limit")
        if target.exists() and not overwrite:
            raise ExecutionPolicyError("path_exists", "target exists and overwrite is false")
        return target, raw

    def edit(self, path: str, old_text: str, new_text: str, *, count: int = 1) -> dict:
        """Replace exactly ``count`` occurrences in an allowed UTF-8 file.

        Args:
            path: ``str`` existing draft under a write root, e.g.
                ``"write/first.txt"`` in the acceptance case.
            old_text: Non-empty ``str`` exact text expected once, e.g. ``"alpha"``.
            new_text: ``str`` replacement, e.g. ``"omega"`` for the test edit.
            count: Positive ``int`` expected number of matches; the test uses ``1``.

        Returns:
            ``dict[str, str | int]`` receipt with ``path``, ``bytes``,
            ``sha256``, and ``replacements``. Replacing ``"alpha"`` with
            ``"omega"`` returns ``replacements=1`` and writes five bytes.

        Raises:
            ExecutionPolicyError: If file, match count, scope, encoding, or size is invalid.

        Example:
            ``receipt = backend.edit("write/first.txt", "alpha", "omega")`` returns ``receipt["replacements"] == 1`` and changes the file content to ``"omega"``.
        """
        target = self.resolve(path, write=True, must_exist=True)
        if not target.is_file() or not old_text or count <= 0:
            raise ExecutionPolicyError("invalid_edit", "edit requires a file, old_text, and positive count")
        raw = target.read_bytes()
        if len(raw) > self.max_read_bytes:
            raise ExecutionPolicyError("input_too_large", "file exceeds configured read limit")
        text = raw.decode("utf-8")
        occurrences = text.count(old_text)
        if occurrences != count:
            raise ExecutionPolicyError(
                "edit_match_mismatch",
                f"expected {count} exact matches but found {occurrences}",
            )
        updated = text.replace(old_text, new_text, count)
        encoded = updated.encode("utf-8")
        if len(encoded) > self.max_write_bytes:
            raise ExecutionPolicyError("output_too_large", "edited file exceeds configured byte limit")
        self._atomic_write(target, encoded)
        result = self._write_result(target, encoded)
        result["replacements"] = count
        return result

    def apply_patch(self, patches: list[dict]) -> dict:
        """Preflight and atomically apply a set of exact text replacements.

        Args:
            patches: Non-empty ``list[dict]`` of exact edits, each containing
                ``path``, ``old_text``, and ``new_text`` with optional positive
                ``count``. The acceptance case supplies two workspace files and
                gives the second a missing old string.

        Returns:
            ``dict[str, list[dict[str, str | int]]]`` with successful per-file
            receipts under ``"files"``. No receipt is returned on preflight
            failure because the method raises before changing any target.

        Raises:
            ExecutionPolicyError: If any target or patch is invalid; no file is
            replaced until all targets pass preflight.

        Example:
            The test's second target lacks the requested old text; the call
            raises ``edit_match_mismatch`` and leaves the first file unchanged::

                patches = [
                    {"path": "write/first.txt", "old_text": "alpha", "new_text": "changed"},
                    {"path": "write/second.txt", "old_text": "missing", "new_text": "changed"},
                ]
                try:
                    backend.apply_patch(patches)
                except ExecutionPolicyError as error:
                    assert error.code == "edit_match_mismatch"
                assert backend.read("write/first.txt")["content"] == "alpha"
        """
        prepared = self._prepare_patch(patches)
        # All targets and matches are validated before the first mutation.
        results = []
        for target, encoded, count in prepared:
            self._atomic_write(target, encoded)
            item = self._write_result(target, encoded)
            item["replacements"] = count
            results.append(item)
        return {"files": results}

    def _prepare_patch(self, patches):
        """Validate every target before either verification capture or mutation."""
        if not patches:
            raise ExecutionPolicyError("invalid_patch", "patches must not be empty")
        prepared: list[tuple[Path, bytes, int]] = []
        seen: set[Path] = set()
        for patch in patches:
            target = self.resolve(str(patch.get("path", "")), write=True, must_exist=True)
            if target in seen:
                raise ExecutionPolicyError("duplicate_patch_target", "each patch target must be unique")
            seen.add(target)
            old = patch.get("old_text")
            new = patch.get("new_text")
            count = patch.get("count", 1)
            if not isinstance(old, str) or not isinstance(new, str) or not old or not isinstance(count, int) or count <= 0:
                raise ExecutionPolicyError("invalid_patch", "patch entries require text and positive count")
            raw = target.read_bytes()
            if len(raw) > self.max_read_bytes:
                raise ExecutionPolicyError("input_too_large", "patch input exceeds configured limit")
            text = raw.decode("utf-8")
            occurrences = text.count(old)
            if occurrences != count:
                raise ExecutionPolicyError(
                    "edit_match_mismatch",
                    f"expected {count} exact matches in {self._relative(target)} but found {occurrences}",
                )
            encoded = text.replace(old, new, count).encode("utf-8")
            if len(encoded) > self.max_write_bytes:
                raise ExecutionPolicyError("output_too_large", "patch output exceeds configured limit")
            prepared.append((target, encoded, count))
        return prepared

    def prepare_effect(self, operation, arguments):
        """Describe before/expected file states using execution's same preflight.

        No target is written. Each snapshot stores only relative paths, digests
        and deterministic receipts, never file content. Missing files are distinct
        from empty files. Multi-target verification is conservative on mixtures.
        """
        from hashlib import sha256
        if operation == "fs.write":
            target, raw = self._prepare_write(**arguments)
            planned = [(target, raw, None)]
        else:
            patches = arguments["patches"] if operation == "fs.apply_patch" else [arguments]
            planned = self._prepare_patch(patches)
        targets, results = [], []
        for target, raw, count in planned:
            before = sha256(target.read_bytes()).hexdigest() if target.exists() else None
            receipt = self._write_result(target, raw)
            if count is not None:
                receipt["replacements"] = count
            results.append(receipt)
            targets.append({"path": self._relative(target), "before": before, "after": sha256(raw).hexdigest()})
        return {"targets": targets, "result": {"files": results} if operation == "fs.apply_patch" else results[0]}

    def verify_effect(self, snapshot):
        """Read all targets; partial patches or changed targets are UNKNOWN."""
        from hashlib import sha256
        from agent.tool_effects import EffectVerification, VerificationState
        states = []
        for item in snapshot["targets"]:
            target = self.resolve(item["path"], write=True)
            digest = sha256(target.read_bytes()).hexdigest() if target.exists() else None
            states.append("done" if digest == item["after"] else "not_done" if digest == item["before"] else "unknown")
        state = (VerificationState.DONE if all(item == "done" for item in states) else
                 VerificationState.NOT_DONE if all(item == "not_done" for item in states) else VerificationState.UNKNOWN)
        return EffectVerification(state, snapshot["result"] if state is VerificationState.DONE else None)

    def _limit(self, value: int) -> int:
        """Validate and clamp a requested result limit.

        Args:
            value: Positive ``int`` requested by a list/search tool; ``800`` is
                capped at a backend configured with ``max_results=500``.

        Returns:
            ``int`` count clamped to ``max_results``; ``_limit(800)`` returns
            ``500`` when that is the configured ceiling.

        Raises:
            ExecutionPolicyError: If ``value`` is not positive.

        Example:
            ``limit = backend._limit(800)``
        """
        if value <= 0:
            raise ExecutionPolicyError("invalid_limit", "limit must be positive")
        return min(value, self.max_results)

    def _relative(self, path: Path) -> str:
        """Format a path relative to the workspace when possible.

        Args:
            path: Resolved ``Path`` under this novel workspace, e.g.
                ``workspace / "write/first.txt"``.

        Returns:
            POSIX-style relative ``str`` when contained, e.g.
            ``"write/first.txt"``; paths outside the workspace remain absolute.

        Example:
            ``relative = backend._relative(workspace / "write/first.txt")`` returns ``"write/first.txt"``.
        """
        try:
            return path.relative_to(self.workspace_root).as_posix()
        except ValueError:
            return path.as_posix()

    @staticmethod
    def _atomic_write(target: Path, raw: bytes) -> None:
        """Write bytes through a sibling temporary file, then replace atomically.

        Args:
            target: Destination ``Path`` for an already-authorized workspace write.
            raw: Encoded bytes to publish at the destination.

        Returns:
            ``None`` after replacing ``target`` with the complete byte payload. A
            failure before replacement leaves the old contents and propagates the
            filesystem error.

        Example:
            After a draft edit is validated, writing ``b"omega"`` atomically
            replaces the target; reading it afterward returns those five bytes.
        """
        descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        except Exception:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise

    def _write_result(self, target: Path, raw: bytes) -> dict:
        """Build the common write receipt mapping.

        Args:
            target: ``Path`` successfully written under the workspace, e.g.
                ``workspace / "write/first.txt"``.
            raw: Persisted ``bytes`` used to calculate the receipt, e.g.
                ``b"omega"`` after the test edit.

        Returns:
            ``dict[str, str | int]`` with relative ``path``, exact ``bytes``
            length, and hexadecimal ``sha256`` digest; for ``b"omega"`` the
            receipt path is ``"write/first.txt"`` and byte count is ``5``.

        Example:
            ``receipt = backend._write_result(workspace / "write/first.txt", b"omega")`` returns a digest that matches the stored file content.
        """
        return {
            "path": self._relative(target),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
