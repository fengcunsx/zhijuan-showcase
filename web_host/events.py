"""Append-only transcript queries and independent SSE subscriber queues."""
import asyncio
import json
from pathlib import Path
from typing import Any

from main_agent.chat_security import SecretRedactor
from web_host.approval_copy import project_record


class SessionEvents:
    """Sequence a session's persisted JSONL records; broadcast after append only."""

    def __init__(self, path: Path, session: str, redactor: SecretRedactor) -> None:
        """Bind a transcript; historical sequence counts only this session's rows."""
        self.path, self.session, self.redactor = path, session, redactor
        self.subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self.sequence = len(self.history())

    def history(self, after: int = 0) -> list[dict[str, Any]]:
        """Read safe persisted records, assigning stable one-based session ordinals."""
        rows = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                record = project_record(json.loads(self.redactor.redact(line)))
                if record.get('session') == self.session:
                    rows.append({'seq': len(rows) + 1, 'record': record})
        return rows[after:]

    def recorded(self, record: dict[str, Any]) -> None:
        """Publish the journal's sanitized row using the next history ordinal."""
        self.sequence += 1
        self.publish({'type': 'record', 'seq': self.sequence, 'record': project_record(record)})

    def publish(self, event: dict[str, Any]) -> None:
        """Give every subscriber its own event; a slow client never blocks work."""
        safe = json.loads(self.redactor.redact(json.dumps(event, ensure_ascii=False)))
        for queue in tuple(self.subscribers):
            queue.put_nowait(safe)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        """Register before returning the queue; caller removes it on disconnect."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.subscribers.add(queue)
        return queue
