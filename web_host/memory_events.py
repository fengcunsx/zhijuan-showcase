"""Read post-commit memory revisions across Web and worker processes.

The Web host does not watch individual Wiki files.  Instead, the writer publishes
an atomic receipt after an author-facing Wiki operation has committed.  This
module turns those receipts into the same invalidation token used by finalized
chapter and repair journals, so an already-open Wiki can refresh without
exposing the receipt body (which may contain author-facing metadata).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable


class MemoryRevisionUnavailable(RuntimeError):
    """Raised when an on-disk committed-memory journal cannot be read safely."""


class WorkspaceMemoryRevision:
    """Read committed chapter, repair, and author-document identities.

    The Web host polls the durable saga receipts and the atomic author-write
    receipts.  Only finalized chapter/repair records and completed author
    receipts for this novel contribute to the revision.  File metadata is used
    to reuse already parsed identities, so polling reads changed documents only.

    Author receipts are deliberately reduced to an operation ID plus a stable
    version identity (or a digest of the result when an older receipt has no
    named version field).  Their result is never returned to the Web layer.
    """

    _CHAPTER_NAME = re.compile(r"^(?P<novel>[A-Za-z0-9_.-]+)--v(?P<volume>\d{4,})--ch(?P<chapter>\d{6,})\.json$")
    _AUTHOR_NAME = re.compile(r"^(?P<operation_id>[0-9a-f]{64})\.json$")

    def __init__(self, root: Path, novel_id: str) -> None:
        """Bind one resolved Workspace root and novel tenant."""
        if not isinstance(novel_id, str) or not novel_id.strip():
            raise ValueError("memory revision requires a novel_id")
        self.root = Path(root).resolve()
        self.novel_id = novel_id
        self._novel_filename = re.sub(r"[^A-Za-z0-9_.-]", "_", novel_id)
        self._cache: dict[Path, tuple[tuple[int, int, int], str | None]] = {}

    def __call__(self) -> str:
        """Return the deterministic token for current finalized identities.

        Raises:
            MemoryRevisionUnavailable: If a matching active journal is malformed
                or disappears during its atomic replacement.
        """
        payload = json.dumps(["workspace-memory-v2", self.novel_id, self.identities()])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def identities(self) -> tuple[str, ...]:
        """Return sorted committed identities for this novel.

        The author-write directory is an append-only receipt directory.  A
        receipt is included only after its writer has published a successful
        outcome; definite pre-write refusals and temporary files are ignored. A
        malformed matching receipt fails closed, just like a malformed active
        chapter journal.
        """
        control = self.root / ".novelagi"
        chapters = control / "journals"
        repairs = control / "memory_repairs"
        author_writes = control / "author_writes"
        receipts = {}
        for path in chapters.glob(f"{self._novel_filename}--v*--ch*.json"):
            match = self._CHAPTER_NAME.fullmatch(path.name)
            if match is None or match.group("novel") != self._novel_filename:
                continue
            expected = (int(match.group("volume")), int(match.group("chapter")))
            receipts[path] = self._receipt(
                path, lambda: self._chapter_identity(path, expected),
            )
        for path in repairs.glob("*.json"):
            receipts[path] = self._receipt(path, lambda: self._repair_identity(path))
        for path in author_writes.glob("*.json"):
            if self._AUTHOR_NAME.fullmatch(path.name) is None:
                # Non-receipt JSON files are not part of the author-write
                # protocol.  In particular, do not let a hand-written backup
                # file prevent the Web host from serving the current Wiki.
                continue
            receipts[path] = self._receipt(path, lambda: self._author_identity(path))
        self._cache = receipts
        return tuple(sorted(identity for _, identity in receipts.values() if identity is not None))

    def _receipt(self, path: Path, parse: Callable[[], str | None]) -> tuple[tuple[int, int, int], str | None]:
        stat = path.stat()
        stamp = stat.st_ino, stat.st_mtime_ns, stat.st_size
        previous = self._cache.get(path)
        if previous is not None and previous[0] == stamp:
            return previous
        return stamp, parse()

    def _chapter_identity(self, path: Path, expected: tuple[int, int]) -> str | None:
        record = self._read_record(path)
        actual = (record.get("volume"), record.get("chapter"))
        if (record.get("novel_id"), actual) != (self.novel_id, expected):
            raise MemoryRevisionUnavailable(f"chapter journal identity mismatch: {path.name}")
        if record.get("phase") != "FINALIZED":
            return None
        key = record.get("idempotency_key")
        if not isinstance(key, str) or not key:
            raise MemoryRevisionUnavailable(f"finalized chapter journal has no idempotency key: {path.name}")
        return f"chapter:{expected[0]}:{expected[1]}:{key}"

    def _repair_identity(self, path: Path) -> str | None:
        record = self._read_record(path)
        if record.get("phase") != "FINALIZED":
            return None
        request = record.get("request")
        if not isinstance(request, dict) or request.get("novel_id") != self.novel_id:
            return None
        key = record.get("correction_id")
        if not isinstance(key, str) or not key:
            raise MemoryRevisionUnavailable(f"finalized repair journal has no correction id: {path.name}")
        return f"repair:{key}:{path.stem}"

    def _author_identity(self, path: Path) -> str | None:
        """Return the safe identity of one completed author-write receipt.

        The author writer creates ``.novelagi/author_writes/<64hex>.json`` only
        after the domain mutation has committed.  The receipt contract keeps
        the novel and operation identity at the top level and puts the
        operation result (including its document-version identity) below
        ``result``.  We intentionally retain no result text in the revision;
        only a scalar version or a canonical digest is used.

        Raises:
            MemoryRevisionUnavailable: If a current-novel receipt is malformed
                or its operation identity does not match its filename.
        """
        record = self._read_record(path)
        if record.get("novel_id") != self.novel_id:
            return None
        match = self._AUTHOR_NAME.fullmatch(path.name)
        if match is None:  # Defensive; identities() filters before dispatch.
            return None
        operation_id = record.get("operation_id")
        expected = match.group("operation_id")
        if operation_id != expected:
            raise MemoryRevisionUnavailable(
                f"author receipt operation identity mismatch: {path.name}"
            )
        if isinstance(record.get("rejection"), dict) and "result" not in record:
            return None
        result = record.get("result")
        if not isinstance(result, dict):
            raise MemoryRevisionUnavailable(
                f"author receipt has no result object: {path.name}"
            )

        version = self._author_version_identity(record, result)
        return f"author:{operation_id}:{version}"

    @staticmethod
    def _author_version_identity(record: dict[str, Any], result: dict[str, Any]) -> str:
        """Select a non-content version identity or hash the safe result.

        The first releases used both ``version`` and ``revision`` names.  The
        fallback digest keeps those receipts observable without requiring the
        Web host to know the shape of every author-document result.
        """
        for mapping in (record, result):
            for key in (
                "version_identity",
                "revision_after",
                "after_revision",
                "document_version",
                "version",
                "revision",
            ):
                candidate = mapping.get(key)
                if isinstance(candidate, (str, int)) and str(candidate):
                    return str(candidate)
        encoded = json.dumps(
            result,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @staticmethod
    def _read_record(path: Path) -> dict[str, Any]:
        """Read one active JSON file without invoking recovery or mutation."""
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise MemoryRevisionUnavailable(
                f"cannot read memory journal {path.name}"
            ) from error
        if not isinstance(value, dict):
            raise MemoryRevisionUnavailable(
                f"memory journal is not an object: {path.name}"
            )
        return value
