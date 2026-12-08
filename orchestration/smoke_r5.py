"""Live R5 smoke: DeepSeek V4 Flash + local Neo4j + temporary Workspace.

The disposable novel scope is cleaned before and after the smoke fixture.
No credential values are printed.
"""

import asyncio
import json
import os
import shutil
import stat
import sys
import uuid
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.smoke_memory import DeterministicSmokeEmbedder
from graphMemory.memory_system import MemorySystem
from orchestration import ChapterDerivation, ChapterRequest, ChapterOrchestrator
from workspace import WorkspaceManager


FIXTURE = (
    "【现实世界 W0】林弦在海城公寓醒来，他的现实身体仍然虚弱。"
    "随后林弦穿过界门。"
    "【修仙世界 W1】同一个林弦出现在青丘山，他的修仙身体已被灵气强化。"
    "珂珂在青丘山正式拜林弦为师，林弦收下这名弟子。"
)
TEMP_ROOT = Path(__file__).resolve().parents[1] / ".tmp"
TEST_NOVEL_ID = f"r5-smoke-{uuid.uuid4().hex}"


def _graph_node_count(memory: MemorySystem) -> int:
    """Return the total Neo4j node count without mutating graph state.

    Args:
        memory: Memory system whose driver owns the read session; e.g. ``memory=memory``.

    Returns:

        Number of nodes currently stored in Neo4j.

    Example:
        ``count = _graph_node_count(memory)``."""
    return memory.admin.database_node_count()


def _cleanup_scope(memory: MemorySystem, novel_id: str) -> None:
    """Delete one disposable novel scope and verify that it is empty.

    Args:
        memory: Memory system whose graph contains the disposable scope; e.g. ``memory=memory``.
        novel_id: Exact disposable novel identifier generated in ``TEST_NOVEL_ID``.

    Returns:

        None. The administrative delete is scoped by the same confirmation ID.

    Example:
        ``_cleanup_scope(memory, TEST_NOVEL_ID)`` deletes the run's generated
        ``r5-smoke-<uuid hex>`` scope and confirms deletion with that same ID."""
    memory.admin.delete_novel(novel_id, confirm_novel_id=novel_id)


def _remove_readonly(function, path, _error):
    """Make a read-only Git file writable when ``shutil.rmtree`` invokes its error callback.

    Args:
        function: Failed filesystem operation supplied by the callback; for a read-only object file this is commonly ``os.remove``.
        path: Path of the failed Git object inside a temporary Workspace fixture, such as ``tmp_path / ".git" / "objects" / "ab" / "cdef"``.
        _error: Original ``(exception_type, exception, traceback)`` tuple from ``shutil.rmtree``; this callback uses it only to match the callback contract.

    Returns:
        ``None``. The callback grants owner write permission and invokes the original operation once; any second failure propagates to the cleanup caller.

    Example:
        After ``main`` resolves its disposable ``novelagi-r5-<uuid>`` Workspace
        beneath ``TEMP_ROOT``, it calls
        ``shutil.rmtree(resolved, onerror=_remove_readonly)``. If removal of a
        read-only Git object fails, ``shutil`` invokes
        ``_remove_readonly(os.remove, path, error_info)``; the callback grants
        owner write permission and retries ``os.remove(path)``."""
    os.chmod(path, stat.S_IWRITE)
    function(path)


async def main():
    """Run the disposable R5 orchestration smoke scenario.

    Returns:

        None. The scenario raises when graph, workspace, or cleanup invariants
        fail.

    Example:
        ``asyncio.run(main())``."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    workspace_root = TEMP_ROOT / f"novelagi-r5-{uuid.uuid4().hex}"
    workspace_root.mkdir()
    print(f"[smoke] workspace={workspace_root.name}", flush=True)
    memory = MemorySystem(embedder=DeterministicSmokeEmbedder())
    before_nodes = _graph_node_count(memory)
    try:
        _cleanup_scope(memory, TEST_NOVEL_ID)
        print("[smoke] disposable novel scope cleaned", flush=True)
        workspace = WorkspaceManager(workspace_root)
        workspace.init_workspace("R5 disposable fixture")
        orchestrator = ChapterOrchestrator(
            workspace,
            memory,
            failure_injector=lambda phase: print(
                f"[smoke] phase={phase.value}", flush=True
            ),
        )
        report = await orchestrator.execute(
            ChapterRequest(
                novel_id=TEST_NOVEL_ID,
                chapter=1,
                volume=1,
                text=FIXTURE,
                title="青丘山拜师",
                primary_world_id="W0",
                active_world_ids=("W0", "W1"),
                approved=True,
                derivation=ChapterDerivation(
                    summary="林弦在青丘山遇见珂珂，并正式收她为徒。",
                ),
            ),
            verbose=True,
        )
        with memory.inspector.session(TEST_NOVEL_ID) as session:
            graph_counts = session.run(
                """
                MATCH (entity:Entity {novel_id: $novel_id})
                WITH count(entity) AS entities, collect(entity.name) AS entity_names
                MATCH ()-[edge]->()
                WHERE edge.novel_id = $novel_id AND NOT type(edge) = 'HAS_ALIAS'
                RETURN entities, entity_names, count(edge) AS edges
                """,
                novel_id=TEST_NOVEL_ID,
            ).single()
            world_ids = session.run(
                "MATCH (world:World {novel_id: $novel_id}) "
                "RETURN collect(world.local_world_id) AS world_ids",
                novel_id=TEST_NOVEL_ID,
            ).single()["world_ids"]
            lin_xian_count = session.run(
                "MATCH (entity:Entity {novel_id: $novel_id, name: '林弦'}) "
                "RETURN count(entity) AS count",
                novel_id=TEST_NOVEL_ID,
            ).single()["count"]
        evidence = {
            "status": report.status,
            "phase": report.phase,
            "graph_changes": report.graph_changes,
            "workspace_outputs": list(report.workspace_outputs),
            "verification": report.verification,
            "usage": report.usage,
            "graph_readback": dict(graph_counts) if graph_counts else {},
            "world_ids": sorted(world_ids),
            "lin_xian_identity_count": lin_xian_count,
            "commit_marker": bool(
                memory.get_orchestration_commit(
                    novel_id,
                    report.idempotency_key,
                )
            ),
        }
        print(json.dumps(evidence, ensure_ascii=False, indent=2))
        if report.status != "completed" or not evidence["commit_marker"]:
            raise SystemExit(1)
        stored_names = set(evidence["graph_readback"].get("entity_names", []))
        if not {"林弦", "珂珂"}.issubset(stored_names):
            raise AssertionError(f"UTF-8 entity readback failed: {stored_names!r}")
        if evidence["world_ids"] != ["W0", "W1"]:
            raise AssertionError(f"multi-world readback failed: {evidence['world_ids']!r}")
        if evidence["lin_xian_identity_count"] != 1:
            raise AssertionError("cross-world identity split: expected one 林弦 UID")
    finally:
        try:
            _cleanup_scope(memory, TEST_NOVEL_ID)
            after_nodes = _graph_node_count(memory)
            print(
                f"[smoke] scoped cleanup complete; pre-existing nodes "
                f"before={before_nodes}, after={after_nodes}",
                flush=True,
            )
            if after_nodes != before_nodes:
                raise AssertionError(
                    f"pre-existing node count changed: {before_nodes} -> {after_nodes}"
                )
        finally:
            memory.close()
        resolved = workspace_root.resolve()
        if resolved.parent == TEMP_ROOT.resolve() and resolved.name.startswith(
            "novelagi-r5-"
        ):
            shutil.rmtree(resolved, onerror=_remove_readonly)
        try:
            TEMP_ROOT.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    asyncio.run(main())
