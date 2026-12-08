"""Atomic durable journal for one chapter slot."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from orchestration.journal_transaction import JournalReplacement, journal_lock


def utc_now() -> str:
    """Return the current timezone-aware UTC timestamp in ISO format.

    Args:
        None.

    Returns:
        ISO-8601 UTC timestamp string; e.g. ``"2026-10-08T00:00:00+00:00"``.

    Example:
        ``timestamp = utc_now()``."""
    return datetime.now(timezone.utc).isoformat()


def _safe_novel(novel_id: str) -> str:
    """Replace filename-unsafe novel ID characters with underscores.

    Args:
        novel_id: Novel identifier; e.g. ``"novel/a"``.

    Returns:
        Sanitized filename component; e.g. ``"novel_a"``.

    Raises:
        ValueError: If the input is empty or sanitizes to an empty string.

    Example:
        ``filename_id = _safe_novel("novel/a")``."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", novel_id)
    if not safe:
        raise ValueError("novel_id must not be empty")
    return safe


class ChapterJournalStore:
    """Persist the latest control-plane saga record for each novel chapter slot.

    The JSON journal stores replay evidence such as the request key, phase, ordered
    events, and report. Raw chapter prose remains in Workspace chapter files and is
    not copied into the journal.

    Args:
        workspace_root: Resolved root of one novel Workspace, for example
            ``Path("novels/tcjbf")``; records are stored below its
            ``.novelagi/journals`` directory.

    Returns:
        A store that maps ``(novel_id, volume, chapter)`` slots to JSON files and
        atomically replaces each saved record.

    Example:
        ``store = ChapterJournalStore(Path("novels/tcjbf")); path = store.path_for("tcjbf", 1, 12)``
        selects the control journal for volume 1, chapter 12, without writing the
        chapter text into that journal."""

    def __init__(self, workspace_root: str | Path):
        """Bind the journal directory to one per-novel Workspace.

        Args:
            workspace_root: Workspace root containing this novel's chapter files, such
                as ``Path("novels/tcjbf")``.

        Returns:
            None. The resolved root and its ``.novelagi/journals`` control directory
            are retained on the store.

        Example:
            ``store = ChapterJournalStore(Path("novels/tcjbf")); store.path_for("tcjbf", 1, 12).parent.name``
            is ``"journals"`` for chapter 12's saga record."""
        self.root = Path(workspace_root).resolve()
        self.directory = self.root / ".novelagi" / "journals"

    def path_for(self, novel_id: str, volume: int, chapter: int) -> Path:
        """Build the deterministic journal filename for a novel chapter slot.

        Args:
            novel_id: Novel ID used in the chapter journal filename; for the current story, ``"tcjbf"``.
            volume: One-based volume number; chapter 12 is in volume ``1`` in this example.
            chapter: One-based chapter number; use ``12`` for the chapter-12 journal.

        Returns:
            JSON ``Path`` below ``<workspace>/.novelagi/journals``. For ``tcjbf``, volume 1, chapter 12, the filename is ``tcjbf--v0001--ch000012.json``.

        Example:
            ``path = store.path_for("tcjbf", 1, 12)`` gives ``path.name == "tcjbf--v0001--ch000012.json"``."""
        return self.directory / f"{_safe_novel(novel_id)}--v{volume:04d}--ch{chapter:06d}.json"

    def load(self, novel_id: str, volume: int, chapter: int) -> dict | None:
        """Load a chapter journal JSON object when its file exists.

        Args:
            novel_id: Novel identifier; e.g. ``"novel-a"``.
            volume: Volume number; e.g. ``1``.
            chapter: Chapter number; e.g. ``12``.

        Returns:
            Decoded version-2 journal mapping or ``None`` when the chapter slot has
            no saved attempt. A present record includes its novel/chapter identity,
            idempotency key, current phase/status, ordered events, and report value.

        Raises:
            json.JSONDecodeError: If an existing journal is malformed.

        Example:
            ``record = store.load("tcjbf", 1, 12)`` returns the saved chapter-12 saga mapping, or ``None`` before its first attempt."""
        path = self.path_for(novel_id, volume, chapter)
        with journal_lock(path):
            JournalReplacement(self.root, path).recover()
            if not path.is_file():
                return None
            return json.loads(path.read_text(encoding="utf-8"))

    def finalized_chapters(self, novel_id: str) -> tuple[tuple[int, int, str], ...]:
        """Read active finalized identities, recovering pending swaps through load.

        Chapter files and archived generations are deliberately excluded. Invalid
        journals raise rather than silently permitting a gap. Each read uses the
        existing slot lock; this enumeration does not acquire a novel writer lock.
        """
        records = []
        for path in sorted(self.directory.glob(f'{_safe_novel(novel_id)}--v*--ch*.json')):
            match = re.fullmatch(re.escape(_safe_novel(novel_id)) + r'--v(\d+)--ch(\d+)\.json', path.name)
            if match is None:
                continue
            volume, chapter = (int(part) for part in match.groups())
            record = self.load(novel_id, volume, chapter)
            if record and (record['novel_id'], record['volume'], record['chapter']) != (novel_id, volume, chapter):
                raise ValueError('journal slot identity mismatch')
            if record and record['phase'] == 'FINALIZED':
                records.append((record['volume'], record['chapter'], record['idempotency_key']))
        return tuple(records)

    def supersede(self, previous: dict, replacement: dict) -> None:
        """Replace one positively rolled-back generation, preserving its exact bytes.

        The orchestrator owns eligibility and the single chapter writer. This
        storage transaction owns intent recovery, snapshot validation, the archive
        and atomic active publication; ordinary loads recover an interrupted swap.
        """
        path = self.path_for(previous['novel_id'], previous['volume'], previous['chapter'])
        replacement['updated_at'] = utc_now()
        with journal_lock(path):
            JournalReplacement(self.root, path).commit(previous, replacement)

    def save(self, record: dict) -> None:
        """Atomically replace the durable record for a chapter slot and refresh its timestamp.

        Args:
            record: Journal mapping with ``novel_id``, ``volume``, and ``chapter``
                keys. The orchestrator also persists fields such as ``idempotency_key``,
                ``phase``, ``events``, and ``report``; this minimal example shows the
                required slot identity.

        Returns:
            None. A JSON sibling is fully written and then replaced into the slot path;
            ``updated_at`` is set to the current timezone-aware UTC timestamp.

        Raises:
            KeyError: If one of the three chapter-slot identity keys is missing.
            OSError: If creating the control directory or replacing the journal fails.

        Example:
            ``store.save({"novel_id": "tcjbf", "volume": 1, "chapter": 12, "idempotency_key": "tcjbf-ch12-request-1", "phase": "PREPARED", "events": [], "report": None})``
            persists chapter 12's initial saga state; a subsequent ``load("tcjbf", 1, 12)``
            reads that mapping with ``updated_at`` added."""
        path = self.path_for(record["novel_id"], record["volume"], record["chapter"])
        with journal_lock(path):
            JournalReplacement(self.root, path).recover()
            self._save_record(path, record)

    @staticmethod
    def _save_record(path: Path, record: dict) -> None:
        """Publish a fully serialized active journal while holding its metadata lock."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(record)
        payload["updated_at"] = utc_now()
        # Replace a fully written sibling file so a process crash cannot leave a
        # half-serialized JSON record masquerading as the latest durable state.
        temporary = path.with_name(path.name + ".tmp")
        try:
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            os.replace(temporary, path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
