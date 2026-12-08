"""Novel-scoped session presentation metadata and safe lifecycle actions.

The durable MainAgent event stream owns session identity, conversation history,
turns, and recovery evidence.  A display title is host presentation metadata,
so it is kept in a small workspace-local JSON document rather than being
invented as a second durable session event.  Archival, when the runtime exposes
its archive port, still goes through the durable archive gate before this
metadata is marked hidden.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4


class SessionMetadataError(RuntimeError):
    """The host-local session metadata cannot be read or persisted."""


class SessionMetadataStore:
    """Persist novel-scoped session titles and archive visibility.

    The file is presentation state only.  It never replaces the durable
    ``SessionStore`` and never contains messages, turns, tool effects, or
    recovery checkpoints.  Writes use a same-directory temporary file followed
    by ``os.replace`` so a process interruption cannot leave a half-written
    metadata document.

    Args:
        workspace: Novel workspace root.  Metadata is written below
            ``.novelagi/chat/session-metadata.json``.

    Invariants:
        Session IDs remain keys owned by the durable SessionStore.  A metadata
        row is usable only for the novel ID stored in that row; another novel
        cannot rename or hide it through this host.
    """

    _VERSION = 1

    def __init__(self, workspace: Path) -> None:
        self.path = Path(workspace).resolve() / ".novelagi" / "chat" / "session-metadata.json"
        self._lock = RLock()

    def title(self, novel_id: str, session_id: str) -> str | None:
        """Return a session title, or ``None`` when no custom title exists."""
        with self._lock:
            row = self._row(novel_id, session_id)
            value = row.get("title") if row else None
            return value if isinstance(value, str) else None

    def is_archived(self, novel_id: str, session_id: str) -> bool:
        """Return host-local archive visibility for a novel-owned session."""
        with self._lock:
            row = self._row(novel_id, session_id)
            return bool(row and row.get("archived", False))

    def is_hidden(self, novel_id: str, session_id: str) -> bool:
        """Read reversible Web visibility independently of durable archival."""
        with self._lock:
            row = self._row(novel_id, session_id)
            return bool(row and row.get("hidden"))

    def set_hidden(self, novel_id: str, session_id: str, hidden: bool) -> None:
        """Change visibility without changing the durable session or its waits."""
        with self._lock:
            document = self._read()
            rows = document["sessions"]
            row = rows.get(session_id, {})
            if row.get("novel_id", novel_id) != novel_id:
                raise SessionMetadataError("session metadata belongs to another novel")
            rows[session_id] = {**row, "novel_id": novel_id, "hidden": hidden}
            self._write(document)

    def rename(self, novel_id: str, session_id: str, title: str) -> None:
        """Atomically set a non-empty display title for one novel session.

        Args:
            novel_id: Novel tenancy key used to prevent cross-novel writes.
            session_id: Immutable durable session ID.
            title: Already validated, trimmed user-facing title.

        Raises:
            SessionMetadataError: Metadata cannot be read or written, or an
                existing row belongs to another novel.
        """
        with self._lock:
            document = self._read()
            rows = document["sessions"]
            row = rows.get(session_id)
            if row is not None and row.get("novel_id") != novel_id:
                raise SessionMetadataError("session metadata belongs to another novel")
            rows[session_id] = {
                **(row or {}),
                "novel_id": novel_id,
                "title": title,
                "archived": bool(row and row.get("archived", False)),
            }
            self._write(document)

    def archive(self, novel_id: str, session_id: str) -> None:
        """Mark one session hidden while retaining its durable event stream."""
        with self._lock:
            document = self._read()
            rows = document["sessions"]
            row = rows.get(session_id)
            if row is not None and row.get("novel_id") != novel_id:
                raise SessionMetadataError("session metadata belongs to another novel")
            rows[session_id] = {
                "novel_id": novel_id,
                "title": row.get("title") if row else None,
                "archived": True,
            }
            self._write(document)

    def _row(self, novel_id: str, session_id: str) -> dict[str, Any] | None:
        row = self._read()["sessions"].get(session_id)
        if row is None or row.get("novel_id") != novel_id:
            return None
        return row

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"version": self._VERSION, "sessions": {}}
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise SessionMetadataError(f"cannot read session metadata: {self.path}") from error
        if not isinstance(value, dict) or value.get("version") != self._VERSION:
            raise SessionMetadataError("unsupported session metadata format")
        rows = value.get("sessions")
        if not isinstance(rows, dict):
            raise SessionMetadataError("invalid session metadata rows")
        return {"version": self._VERSION, "sessions": rows}

    def _write(self, document: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(
                json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            os.replace(temporary, self.path)
        except (OSError, UnicodeError) as error:
            raise SessionMetadataError(f"cannot write session metadata: {self.path}") from error
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
