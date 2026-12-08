"""Collect exact changes between Dreaming's bounded Wiki worktree snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import unified_diff
import hashlib
import os
from pathlib import Path
import subprocess
from typing import Callable, Iterable

from main_agent.dreaming_state import WikiInputFile
from workspace.author_files import (
    AUTHOR_FILE_MAX_BYTES, AUTHOR_GIT_INTAKE_EXCLUDED_ROOTS, AUTHOR_TEXT_SUFFIXES,
    AuthorFileError, AuthorFilePolicy,
)


_SAMPLE_CHARS = 12_000
_PATCH_CHARS = 32_000


@dataclass(frozen=True, slots=True)
class WikiInputChange:
    """Identify the exact before and after revision behind a bounded diff."""

    path: str
    diff: str
    before_digest: str | None
    after_digest: str | None


class DreamingWiki:
    """Read Git's Wiki file set without advancing HEAD or touching the index.

    Git supplies tracked files and ordinary untracked files. The comparison is
    against the last successfully integrated snapshot, so two successive edits
    to a dirty file also produce the correct delta. A fresh Workspace with no
    Git repository can still supply its authored files.
    """

    def __init__(self, root: Path, redact: Callable[[str], str]) -> None:
        self.root = root.resolve()
        self._redact = redact
        self._policy = AuthorFilePolicy(self.root)

    def capture(self) -> dict[str, WikiInputFile]:
        """Return visible Wiki texts and content identities as a read-only snapshot."""
        snapshot: dict[str, WikiInputFile] = {}
        for name in sorted(set(self._paths())):
            file = self.read(name)
            if file is not None:
                snapshot[name] = file
        return snapshot

    def read(self, name: str) -> WikiInputFile | None:
        """Return a single visible text revision, or None for a missing or unsupported file."""
        file = self._read_full_text(name)
        if file is None:
            return None
        digest, body = file
        return WikiInputFile(digest, self._redact(body[:_SAMPLE_CHARS]))

    def read_text(self, name: str) -> str:
        """Read visible UTF-8 text for a bounded document lookup."""
        file = self._read_full_text(name)
        if file is None:
            raise FileNotFoundError(name)
        return self._redact(file[1])

    def _read_full_text(self, name: str) -> tuple[str, str] | None:
        path = self._visible_file(name)
        if path is None:
            return None
        try:
            with path.open("rb") as stream:
                data = stream.read(AUTHOR_FILE_MAX_BYTES + 1)
            if len(data) > AUTHOR_FILE_MAX_BYTES or b"\0" in data:
                return None
            body = data.decode("utf-8-sig")
        except (FileNotFoundError, UnicodeDecodeError):
            return None
        return hashlib.sha256(data).hexdigest(), body

    def _paths(self) -> Iterable[str]:
        if not (self.root / ".git").exists():
            for base, directories, files in os.walk(self.root):
                directories[:] = [
                    name for name in directories
                    if not self._policy.private_component(name) and self._visible_directory(Path(base) / name)
                ]
                for name in files:
                    yield (Path(base) / name).relative_to(self.root).as_posix()
            return
        env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
        result = subprocess.run(
            ["git", "-C", str(self.root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            env=env, capture_output=True, check=True, timeout=15,
        )
        yield from (os.fsdecode(name) for name in result.stdout.split(b"\0") if name)

    def _visible_file(self, name: str) -> Path | None:
        if Path(name).suffix.casefold() not in AUTHOR_TEXT_SUFFIXES:
            return None
        try:
            return self._policy.validate_read(name, exclude_roots=AUTHOR_GIT_INTAKE_EXCLUDED_ROOTS,
                                              directory=False)[1]
        except AuthorFileError:
            return None

    def _visible_directory(self, path: Path) -> bool:
        try:
            self._policy.validate_read(path.relative_to(self.root).as_posix(),
                                       exclude_roots=AUTHOR_GIT_INTAKE_EXCLUDED_ROOTS, directory=True)
        except AuthorFileError:
            return False
        return True


class CapturedWikiRead:
    """Expose only the captured Wiki's visible paths to model-callable reads."""

    def __init__(self, wiki: DreamingWiki, paths: tuple[str, ...]) -> None:
        self._wiki, self._paths = wiki, paths

    def list_documents(self, *, prefix: str = "", limit: int = 64) -> tuple[dict[str, str], ...]:
        """Return a small list of project Wiki paths below the given prefix."""
        return tuple({"path": path} for path in self._matching_paths(prefix)[:max(0, min(limit, 64))])

    def search_documents(
        self, query: str, *, prefix: str = "", limit: int = 16,
    ) -> tuple[dict[str, str], ...]:
        """Search path names and a bounded portion of visible document contents."""
        term = query.strip().casefold()
        max_results = max(0, min(limit, 16))
        if not term or not max_results:
            return ()
        matches = []
        for name in self._matching_paths(prefix)[:128]:
            file = self._wiki.read(name)
            if file is None:
                continue
            at = file.text.casefold().find(term)
            if at >= 0 or term in name.casefold():
                matches.append({"path": name, "excerpt": file.text[max(0, at - 40):max(0, at) + 160]})
                if len(matches) == max_results:
                    break
        return tuple(matches)

    def read_document(self, path: str, *, offset: int = 0, limit: int = 12_000) -> dict:
        """Return one scoped text range plus a marker when more content is available."""
        if path not in self._paths:
            raise FileNotFoundError(path)
        body = self._wiki.read_text(path)
        start = max(0, offset)
        end = start + min(max(1, limit), _SAMPLE_CHARS)
        return {"path": path, "text": body[start:end], "has_more": end < len(body)}

    def _matching_paths(self, prefix: str) -> tuple[str, ...]:
        normalized = prefix.strip("/")
        return tuple(path for path in self._paths
                     if not normalized or path == normalized or path.startswith(normalized + "/"))


def wiki_delta(before: dict[str, WikiInputFile], after: dict[str, WikiInputFile]) -> str:
    """Render a bounded unified diff, including changes outside saved text samples."""
    return "\n".join(change.diff for change in wiki_changes(before, after))


def wiki_changes(
    before: dict[str, WikiInputFile], after: dict[str, WikiInputFile],
) -> tuple[WikiInputChange, ...]:
    """Return per-path differences with stable identities for the agent's evidence."""
    changes = []
    remaining = _PATCH_CHARS
    for path in sorted(before.keys() | after.keys()):
        old, new = before.get(path), after.get(path)
        if old == new:
            continue
        difference = "\n".join(unified_diff(
            old.text.splitlines() if old else [], new.text.splitlines() if new else [],
            fromfile=f"a/{path}" if old else "/dev/null",
            tofile=f"b/{path}" if new else "/dev/null",
            lineterm="",
        ))[:min(remaining, 3_900)]
        if not difference:
            difference = f"Changed Wiki file: {path} (no difference in the retained text sample)"
        changes.append(WikiInputChange(
            path, difference, old.digest if old else None, new.digest if new else None,
        ))
        remaining = max(0, remaining - len(difference) - 1)
    return tuple(changes)
