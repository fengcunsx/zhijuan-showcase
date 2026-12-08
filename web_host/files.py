"""Read author files from the workspace bound to this Web host."""

import codecs
from pathlib import Path
from typing import Any

from web_host.contracts import HostError
from workspace.author_files import (
    AUTHOR_FILE_MAX_BYTES, AUTHOR_FILE_SEARCH_LIMIT, AUTHOR_TEXT_SUFFIXES,
    AuthorFileError, AuthorFilePolicy,
)


_TEXT = AUTHOR_TEXT_SUFFIXES
_PREVIEW_BYTES = AUTHOR_FILE_MAX_BYTES
_SEARCH_LIMIT = AUTHOR_FILE_SEARCH_LIMIT


class WorkspaceFiles:
    """Expose a read-only file browser without opening internal project data.

    Paths are canonical relative author paths. Symbolic links and Windows
    junctions are excluded so changing projects cannot widen the read scope.
    """

    def __init__(self, root: Path) -> None:
        self._root = root.resolve()
        self._paths = AuthorFilePolicy(self._root)

    def entries(self, path: str = "", query: str = "") -> dict[str, Any]:
        """List direct children, or search supported files below the directory."""
        directory = self._resolve(path, directory=True)
        term = query.strip().casefold()
        if term:
            matches = []
            for entry in self._walk(directory):
                if term not in entry["path"].casefold():
                    continue
                matches.append(entry)
                if len(matches) > _SEARCH_LIMIT:
                    return {"path": path, "entries": matches[:_SEARCH_LIMIT], "truncated": True}
            return {"path": path, "entries": matches, "truncated": False}
        return {"path": path, "entries": self._children(directory), "truncated": False}

    def read(self, path: str) -> dict[str, Any]:
        """Read a bounded UTF-8 preview; binary and internal files are absent."""
        file = self._resolve(path, directory=False)
        with file.open("rb") as stream:
            content = stream.read(_PREVIEW_BYTES + 1)
        truncated = len(content) > _PREVIEW_BYTES
        try:
            if truncated:
                text = codecs.getincrementaldecoder("utf-8-sig")().decode(content[:_PREVIEW_BYTES])
            else:
                text = content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise HostError(415, "此文件无法按 UTF-8 预览") from error
        if "\x00" in text:
            raise HostError(415, "此文件无法作为纯文本预览")
        return {"path": path, "name": file.name, "text": text.replace("\r\n", "\n"),
                "truncated": truncated}

    def _resolve(self, path: str, *, directory: bool) -> Path:
        try:
            _, resolved = self._paths.validate_read(
                path, allow_empty=directory, directory=directory, allow_prose=True,
            )
        except AuthorFileError as error:
            raise FileNotFoundError(path) from error
        if not directory and resolved.suffix.lower() not in _TEXT:
            raise FileNotFoundError(path)
        return resolved

    def _children(self, directory: Path) -> list[dict[str, Any]]:
        entries = []
        for child in directory.iterdir():
            path = child.relative_to(self._root).as_posix()
            folder = child.is_dir()
            try:
                self._resolve(path, directory=folder)
            except FileNotFoundError:
                continue
            if folder or child.is_file() and child.suffix.lower() in _TEXT:
                entries.append({"name": child.name, "path": path,
                                "kind": "directory" if folder else "file"})
        return sorted(entries, key=lambda item: (item["kind"] == "file", item["name"].casefold()))

    def _walk(self, directory: Path):
        pending = [directory]
        while pending:
            for entry in self._children(pending.pop()):
                if entry["kind"] == "directory":
                    pending.append(self._root / entry["path"])
                else:
                    yield entry
