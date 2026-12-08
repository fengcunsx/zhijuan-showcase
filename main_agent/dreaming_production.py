"""Bind Dreaming to the canonical Session log, provider, and Workspace notebook."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Any, Callable

from main_agent.dreaming import DreamingInputs, DreamingPolicy, DreamingPorts, DreamingWorker
from main_agent.dreaming_service import DurableDreamingScheduler
from main_agent.dreaming_consolidation import (
    ConsolidationInput, DreamingConsolidator, SessionMemoryArtifact, WikiChangeArtifact,
)
from main_agent.dreaming_note_writer import DreamingNoteWriter
from main_agent.dreaming_state import DreamingStateFile
from main_agent.dreaming_wiki import CapturedWikiRead, DreamingWiki
from main_agent.models import SessionState
from main_agent.runtime_config import RuntimeProviders
from main_agent.session_history import SessionHistoryReader
from main_agent.session_store import SessionStore
from main_agent.durable_v2.gateway import DurableGateway
from workspace import WorkspaceManager


def build_dreaming(
    store: SessionStore, providers: RuntimeProviders, *,
    policy: DreamingPolicy = DreamingPolicy(),
    clock: Callable[[], datetime] | None = None,
    chapter_is_active: Callable[[], bool] | None = None,
) -> DreamingWorker:
    """Compose background maintenance without creating an interactive Session.

    The host must supply its normal novel memory scope. No live resources open
    until a worker scan selects eligible input, and the caller owns start/close.
    """
    scope = providers.memory_scope
    if scope is None or not scope.novel_id:
        raise ValueError("Dreaming needs a bound novel Workspace")
    from main_agent.dreaming_extract import build_extractor

    root = Path(scope.workspace_id)
    redact = providers.draft_sanitize or (lambda text: text)
    current_time = clock or (lambda: datetime.now(timezone.utc))
    active_commit = chapter_is_active or (lambda: False)
    wiki = DreamingWiki(root, redact)
    memory = WorkspaceManager(root).memory
    history = SessionHistoryReader(store)
    extractor = build_extractor(providers.main_gateway("dreaming-extract"), redact=redact)
    consolidation_gateway = providers.main_gateway("dreaming-consolidate")
    writer = DreamingNoteWriter(root, scope.novel_id, memory, wiki.read, active_commit)

    async def extract(state: SessionState) -> dict[str, Any] | None:
        evidence = await asyncio.to_thread(history.completed_turn_evidence, scope, state)
        return await extractor(scope, state.session, evidence)

    async def plan(inputs: DreamingInputs) -> dict[str, Any]:
        created_at = current_time().isoformat()
        source = ConsolidationInput(
            novel_id=scope.novel_id,
            workspace_id=hashlib.sha256(scope.workspace_id.encode("utf-8")).hexdigest()[:24],
            memory_index=memory.read_index(),
            session_artifacts=tuple(_session_artifact(item) for item in inputs.artifacts),
            wiki_changes=tuple(WikiChangeArtifact(
                change.path, change.diff, change.before_digest, change.after_digest,
            ) for change in inputs.wiki_changes),
            now=created_at,
            wiki_paths=frozenset(inputs.wiki_paths),
        )
        consolidator = DreamingConsolidator(
            consolidation_gateway, redact=redact, wiki_reader=CapturedWikiRead(wiki, inputs.wiki_paths),
        )
        result = await consolidator.propose(source, run_id=inputs.batch_id)
        if result.plan is None:
            raise RuntimeError("Dreaming consolidation failed: " + (result.error or result.status))
        return {
            **result.plan.to_dict(), "created_at": created_at,
            "sources": _provenance(source, inputs.artifacts),
        }

    state = DreamingStateFile(root, scope.principal_id, scope.project_id, scope.novel_id)
    ports = DreamingPorts(store, wiki.capture, extract, plan, writer.publish, current_time, active_commit)
    return DreamingWorker(scope, state, ports, policy)


def build_durable_dreaming(
    store: SessionStore,
    providers: RuntimeProviders,
    gateway: DurableGateway,
    *,
    policy: DreamingPolicy = DreamingPolicy(),
    clock: Callable[[], datetime] | None = None,
) -> DurableDreamingScheduler:
    """Compose the host scheduler that submits durable Dreaming SERVICE Runs.

    The scheduler itself opens no model client and performs no extraction.  A
    Worker reconstructs ``build_dreaming`` from the provider manifest after the
    durable Run is claimed. A control-plane Session stays independent of
    author chats and their lifecycle. Its novel scope is carried by the
    immutable Run input.
    """
    scope = providers.memory_scope
    if scope is None or not scope.novel_id:
        raise ValueError("Dreaming needs a bound novel Workspace")
    root = Path(scope.workspace_id)
    state = DreamingStateFile(root, scope.principal_id, scope.project_id, scope.novel_id)
    session_id = _maintenance_session(store, scope, state.path.stem)
    return DurableDreamingScheduler(
        scope=scope,
        state=state,
        gateway=gateway,
        session_id=session_id,
        policy=policy,
        clock=clock or (lambda: datetime.now(timezone.utc)),
    )


def _maintenance_session(store: SessionStore, scope: MemoryScope, scope_key: str) -> str:
    """Provide a stable durable owner without creating a novel chat."""
    session_id = f"dreaming-host-{scope_key}"
    profile = {"generate_memories": False, "host_service": "dreaming.batch"}
    if session_id not in store.session_ids():
        store.create_session(session_id=session_id, principal_id=scope.principal_id,
                             project_id=scope.project_id, workspace_id=scope.workspace_id,
                             permission_profile=profile, event_id=f"create:{session_id}")
    current = store.load_state(session_id).session
    if (current.principal_id, current.project_id, current.workspace_id, current.novel_id, current.permission_profile) != (
            scope.principal_id, scope.project_id, scope.workspace_id, None, profile):
        raise ValueError("Dreaming maintenance Session does not match its Workspace scope")
    return session_id


def _session_artifact(values: dict[str, Any]) -> SessionMemoryArtifact:
    source_session = "s." + hashlib.sha256(values["session_id"].encode("utf-8")).hexdigest()[:24]
    return SessionMemoryArtifact(
        values["artifact_id"], source_session, values["revision_from"],
        values["revision_to"], values["summary"], tuple(values["source_ids"]),
        world_ids=tuple(values.get("world_ids", ())),
    )


def _provenance(
    source: ConsolidationInput, artifacts: tuple[dict[str, Any], ...],
) -> dict[str, Any]:
    result = {}
    for artifact, raw in zip(source.session_artifacts, artifacts, strict=True):
        summary = {
            "session_id": raw["session_id"], "revisions": [artifact.revision_from, artifact.revision_to],
            "world_ids": list(artifact.world_ids),
        }
        result[artifact.artifact_id] = summary
        for source_id in artifact.source_ids:
            result[source_id] = {**summary, **raw.get("sources", {}).get(source_id, {})}
    for wiki in source.wiki_changes:
        result[wiki.evidence_id] = {"wiki_path": wiki.path, "before": wiki.before_digest,
                                   "after": wiki.after_digest}
    return result
