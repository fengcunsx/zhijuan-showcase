"""Injected read ports and immutable host configuration."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class HostSettings:
    """Bind one process to a novel and exact local HTTP port."""

    workspace: Path
    novel: str
    model: str
    permission_mode: str = "ask"
    port: int = 8765
    version: str = "0.1.0"


class ChapterReader(Protocol):
    """Expose committed chapter metadata/prose without a write capability."""

    def list(self) -> list[dict[str, Any]]: ...
    def read(self, number: int) -> dict[str, Any]: ...
    def change_log_chapters(self) -> list[int]: ...


class NovelMemoryReader(Protocol):
    """Read the effective memory exposed by one host-bound novel."""

    def changes(self, chapter: int) -> dict[str, Any]: ...
    def wiki_entries(self) -> dict[str, Any]: ...
    def wiki_document(self, path: str) -> dict[str, Any]: ...
    def entity(self, uid: str, world_id: str) -> dict[str, Any]: ...


class HostError(Exception):
    """Expected HTTP refusal; diagnostic text still requires redaction."""

    def __init__(self, status: int, message: str, code: str = "") -> None:
        super().__init__(message)
        self.status, self.code = status, code
