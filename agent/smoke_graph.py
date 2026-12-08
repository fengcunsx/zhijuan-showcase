"""Live smoke — MemoryAgent stack end-to-end against real Neo4j.

Exercises: MemorySystem init (Neo4j connect + BGE-M3 load) → GraphToolLayer over
real reader/writer → ReactAgent (direct DeepSeek) drives real search/add_entity/
add_fact → changes siphoned → fresh read confirms persistence.

Does NOT touch langchain/pipeline (detect_timeline etc.) — that path is deferred.
NOTE: first run downloads BGE-M3 (~2GB) and writes test entities (林弦/珂珂) to
the graph — clear the DB before the A/B baseline (which needs an empty graph).

Run:  python agent/smoke_graph.py     (Neo4j must be running)
"""
import os
import sys
import json
import asyncio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graphMemory.memory_system import MemorySystem
from agent.graph_tools import GraphToolLayer, changes_to_dicts
from agent.react_agent import ReactAgent
from agent.tools import AgentProfile

SYSTEM = """你是记忆维护 agent，负责把设定写进知识图谱。
规则：
- 创建任何实体前，必须先 search 确认图里没有，避免重复创建。
- 人物用 add_entity(type=人物)，summary 写清身份。
- 建关系用 add_fact，source_uid/target_uid 用 search 或 add_entity 返回的 uid。
每步先在 content 输出 State/Pending/Thought，再调用工具；全部写完后直接回复完成情况，不再调用任何工具。
"""


async def main():
    """
    Run the live GraphToolLayer smoke against the ``graph-smoke`` tenant.

    The function opens ``MemorySystem``, ensures primary world ``W0`` exists, gives
    ``ReactAgent`` the graph tool capabilities, and asks it to persist the supplied
    林弦/珂珂 cultivation facts. It prints the Agent answer and resulting graph changes,
    then closes the memory connection even if invocation fails.

    Returns:
        ``None`` after the live Neo4j walkthrough finishes. Connection, provider, or graph write errors propagate after cleanup.

    Example:
        ``asyncio.run(main())`` runs the chapter-memory tool walkthrough and writes the example facts under novel id ``graph-smoke`` in world ``W0``.
    """
    print("[1] MemorySystem() — connect Neo4j + load BGE-M3 (first run downloads ~2GB)...")
    memory = MemorySystem()
    print("[2] connected + embedder loaded OK")
    try:
        with memory.session() as m:
            layer = GraphToolLayer(
                m.reader, m.writer, novel_id="graph-smoke",
                primary_world_id="W0",
            )
            created = layer.ensure_world(label="主线", description="烟雾测试主线")
            print(f"[2.5] ensure_world W0: {'created' if created else 'already exists'}")
            profile = AgentProfile(
                agent_id="mem-smoke",
                default_capabilities=frozenset(layer.capabilities.capability_ids()),
            )
            agent = ReactAgent(
                system_prompt=SYSTEM,
                capabilities=layer.capabilities,
                profile=profile,
                name="mem-smoke",
                world_id="W0",
            )

            print("[3] running agent task against live Neo4j...\n")
            result = await agent.invoke(agent.create_invocation(
                "把这条设定写进记忆：林弦是金丹期修士，隐居青丘山；"
                "他有一个记名弟子叫珂珂，练气三层。"
            ))

            print("\n=== agent answer ===\n", result.answer)

            changes = layer.drain_changes()
            print(f"\n=== siphoned changes ({len(changes)}): "
                  f"{[type(c).__name__ for c in changes]} ===")
            print(json.dumps(changes_to_dicts(changes), ensure_ascii=False, indent=1)[:1500])

            print("\n=== confirm persistence: fresh search 林弦 / 珂珂 ===")
            for q in ("林弦", "珂珂"):
                r = m.reader.search(q, novel_id="graph-smoke", world_id="W0")
                match = r.get("match")
                print(f"  {q}: match={match.get('uid') if match else None} "
                      f"name={match.get('name') if match else None} "
                      f"| candidates={len(r.get('candidates', []))}")
    finally:
        memory.close()
    print("\n[OK] live smoke complete")


if __name__ == "__main__":
    asyncio.run(main())
