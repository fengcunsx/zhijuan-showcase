"""Scoped live Neo4j smoke for the approved memory-repair workflow.

The fixture uses a unique novel_id and deletes only nodes owned by that novel.
It never calls an LLM and never clears the shared development database.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.memory_edit_agent import MemoryEditAgent, request_digest
from agent.providers.fake import ScriptedModelGateway
from graphMemory.memory_system import MemorySystem
from graphMemory.models.correction_records import CorrectionOperation, MemoryEditRequest, MemoryPatch
from orchestration.memory_repair import MemoryRepairOrchestrator
from workspace import WorkspaceManager


class NoopEmbedder:
    """Test embedder that returns no vectors for the live repair fixture.

    Example:
        ``embedder = NoopEmbedder()``."""

    def embed(self, text):
        """Return no embedding for one text input.

        Args:
            text: Text to embed; e.g. ``"人物描述"``.

        Returns:

            ``None``; this smoke validates correction flow, not vector search.

        Example:
            ``vector = embedder.embed("人物描述")``."""
        return None

    def embed_batch(self, texts):
        """Return one ``None`` placeholder per batch input.

        Args:
            texts: Iterable of input strings; e.g. ``["甲", "乙"]``.

        Returns:

            List of matching length filled with ``None``; e.g. ``[None, None]``.

        Example:
            ``vectors = embedder.embed_batch(["甲", "乙"])``."""
        return [None for _ in texts]


def _cleanup(memory, novel_id: str) -> int:
    """Delete the disposable memory-repair tenant scope.

    Args:
        memory: GraphMemory system exposing the administration port; e.g. ``memory=memory``.
        novel_id: Disposable tenant identifier to remove; e.g. ``novel_id="tcjbf"``.

    Returns:

        Number of graph nodes deleted.

    Example:
        ``removed = _cleanup(memory, disposable_novel_id)``."""

    return memory.admin.delete_novel(novel_id, confirm_novel_id=novel_id)


def main() -> dict:
    """Run the disposable, tenant-scoped memory correction smoke workflow.

    Returns:
        A result mapping with ``ok``, ``novel_id``, ``uid``, ``status``, ``phase``,
        ``correction_id``, ``evidence_bundle_id``, and ``graph_changes``. A successful
        run has ``ok is True`` and ``status == "completed"``; the tenant is removed in
        ``finally`` before this mapping is returned.

    Raises:
        AssertionError: Graph readback, effective extracts, or cleanup evidence does
            not match the correction.

    Example:
        ``result = main()`` returns the completed correction report; callers can check
        ``result["ok"] is True`` and ``result["status"] == "completed"``.
    """
    novel_id = "memory-repair-smoke-" + uuid4().hex
    memory = MemorySystem(embedder=NoopEmbedder())
    report = None
    removed = 0
    try:
        with tempfile.TemporaryDirectory(prefix="novelagi-memory-repair-") as root:
            workspace = WorkspaceManager(Path(root))
            workspace.init_workspace("Memory repair live smoke")
            prose = "林弦进入青丘山。"
            workspace.step_commit_text(1, 1, prose)

            with memory.session() as graph:
                graph.writer.create_world("W0", novel_id=novel_id)
                created = graph.writer.add_entity(
                    "林玄",
                    "人物",
                    summary="名字被错误抽取的角色",
                    novel_id=novel_id,
                    world_id="W0",
                )
                uid = created["data"]["uid"]
                workspace.step_commit_extract(1, list(created["changes"]))
                request = MemoryEditRequest(
                    novel_id=novel_id,
                    instruction="根据第一章正文把林玄修正为林弦",
                    correction_type="extraction_error",
                    target_uids=(uid,),
                    target_chapters=(1,),
                )
                planner = MemoryEditAgent(
                    graph.reader,
                    workspace,
                    request,
                    llm=ScriptedModelGateway([]),
                )
                bundle = planner.build_evidence_bundle()

            original = next(
                item
                for item in workspace.extracts.read_stored(1)
                if item.payload.get("uid") == uid
            )
            replacement = dict(original.payload)
            replacement["name"] = "林弦"
            patch = MemoryPatch(
                patch_id="live-rename-" + uuid4().hex,
                novel_id=novel_id,
                reason_kind="extraction_error",
                request_digest=request_digest(request),
                evidence_bundle=bundle,
                operations=(CorrectionOperation(
                    operation_id="rename-extracted-entity",
                    op="entity.set_name",
                    origin_chapter=1,
                    effective_chapter=1,
                    target_change_ids=(original.change_id,),
                    target_uid=uid,
                    world_id="W0",
                    arguments={"uid": uid, "name": "林弦"},
                    before={"name": "林玄"},
                    after={"name": "林弦"},
                    replacement_records=(replacement,),
                ),),
            )
            report = MemoryRepairOrchestrator(workspace, memory).execute(
                request, patch, approved=True
            )
            if report.status != "completed":
                raise AssertionError(f"repair did not complete: {report}")

            with memory.session() as graph:
                renamed = graph.reader.search(
                    "林弦", novel_id=novel_id, world_id="W0"
                )
                recalled = graph.reader.recall(
                    uid, novel_id=novel_id, world_id="W0"
                )
            with memory.inspector.session(novel_id) as session:
                stale_exact_count = session.run(
                    "MATCH (entity:Entity {novel_id: $novel_id, name: $name}) "
                    "RETURN count(entity) AS count",
                    novel_id=novel_id,
                    name="林玄",
                ).single()["count"]
            effective = workspace.corrections.effective_records(
                1, workspace.extracts, novel_id=novel_id
            )
            correction = workspace.corrections.read(report.correction_id)
            if renamed["match"]["uid"] != uid:
                raise AssertionError("renamed entity was not found by exact name")
            if recalled["entity"]["name"] != "林弦" or stale_exact_count != 0:
                raise AssertionError("graph entity name was not corrected exactly")
            if not any(getattr(change, "name", "") == "林弦" for change in effective):
                raise AssertionError("effective extract does not contain corrected name")
            if correction.evidence_bundle_digest != bundle.bundle_id:
                raise AssertionError("correction did not retain evidence bundle identity")
            return {
                "ok": True,
                "novel_id": novel_id,
                "uid": uid,
                "status": report.status,
                "phase": report.phase,
                "correction_id": report.correction_id,
                "evidence_bundle_id": bundle.bundle_id,
                "graph_changes": report.graph_changes,
            }
    finally:
        try:
            removed = _cleanup(memory, novel_id)
        finally:
            memory.close()
        if report is not None and report.status == "completed":
            print(json.dumps({"cleanup_nodes": removed}, ensure_ascii=False))


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2))
