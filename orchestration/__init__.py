"""Canonical R5 single-chapter production orchestration.

Use :class:`ChapterOrchestrator` as the composition root for importing approved
chapter prose into the filesystem Workspace and Neo4j graph as one recoverable
operation.  Requests, derivation hints, state phases, and structured reports are
project-owned contracts exported from this package.

The package deliberately does not generate prose.  A drafting agent may supply a
``ChapterRequest`` later, while this layer continues to own approval, persistence,
verification, idempotency, and crash recovery.
"""

from orchestration.models import (
    ChapterDerivation,
    ChapterEvent,
    ChapterPhase,
    ChapterReport,
    ChapterRequest,
)
from orchestration.orchestrator import (
    ChapterConflictError,
    ChapterOrchestrator,
)
from orchestration.memory_repair import MemoryRepairOrchestrator, MemoryRepairReport

__all__ = [
    "ChapterDerivation",
    "ChapterEvent",
    "ChapterPhase",
    "ChapterReport",
    "ChapterRequest",
    "ChapterConflictError",
    "ChapterOrchestrator",
    "MemoryRepairOrchestrator",
    "MemoryRepairReport",
]
