"""Composition seam binding host numbering to canonical journal and request identity."""
from pathlib import Path
from typing import Callable
from main_agent.chapter_sequence import ChapterSequence
from orchestration.journal import ChapterJournalStore
from orchestration.models import ChapterRequest
from orchestration.orchestrator import _idempotency_key


def chapter_sequence(root: Path, novel_id: str | Callable[[], str]) -> ChapterSequence:
    """Use the orchestrator's existing fingerprint; never duplicate its hash algorithm."""
    root = root.resolve()
    def key(data):
        return _idempotency_key(root, ChapterRequest(**{k: v for k, v in data.items() if k != 'derivation'}))
    return ChapterSequence(ChapterJournalStore(root), novel_id, key)
