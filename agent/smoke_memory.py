"""Live smoke — MemoryAgent extracts one real chapter end-to-end.

Clears the graph (test data is disposable), invokes MemoryAgent on
天才俱乐部 ch.1, and reports what landed. This is the first real end-to-end test of
the form-C loop: inventory → search-judge-write → coverage gate.

Run:  python agent/smoke_memory.py          (Neo4j must be running)
      python agent/smoke_memory.py 3        (chapter number, default 1)
      python agent/smoke_memory.py fixture  (short deterministic live fixture)
"""
import os
import sys
import json
import asyncio
import hashlib
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from graphMemory.memory_system import MemorySystem
from graphMemory import config
from agent.llm import FLASH
from agent.memory_agent import MemoryAgent
from agent.graph_tools import changes_to_dicts

TXT_DIR = r"E:\agent\novelWorkspace\story\tcjbf\txt"
SMOKE_NOVEL_ID = "memory-smoke"


class DeterministicSmokeEmbedder:
    """
    Offline deterministic embedder used by the live MemoryAgent extraction smoke.

    It keeps exact-name, alias, and BM25 paths real while replacing only the
    model-backed dense fallback; its vectors test storage and dimension plumbing,
    not semantic similarity quality.

    Args:
        dimensions: Number of float coordinates in each vector. Defaults to ``config.EMBEDDING_DIMENSIONS``.

    Example:
        ``embedder = DeterministicSmokeEmbedder(dimensions=384)`` creates a smoke embedder whose one-character vectors have 384 coordinates.
    """

    def __init__(self, dimensions=config.EMBEDDING_DIMENSIONS):
        """
        Store the vector dimension used by the deterministic smoke embedder.

        Args:
            dimensions: Coordinate count used to allocate each output vector; defaults to ``config.EMBEDDING_DIMENSIONS``.

        Returns:
            ``None``. The value is stored as ``self.dimensions``; this initializer does not perform a dimension check.

        Example:
            ``embedder = DeterministicSmokeEmbedder(dimensions=384)`` stores ``384`` for subsequent ``embed`` calls.
        """
        self.dimensions = dimensions

    def embed(self, text):
        """
        Return a deterministic, unit-length vector for one string.

        Args:
            text: Text whose Unicode characters are hashed into coordinates. Empty text uses a single space as the deterministic fallback input.

        Returns:
            A list of ``self.dimensions`` floats. Each character contributes +1 or -1 to a SHA-256-selected coordinate, and the resulting vector is normalized by its Euclidean norm (an all-zero result stays zero).

        Example:
            ``vector = DeterministicSmokeEmbedder(dimensions=384).embed("林")`` returns 384 floats with exactly one nonzero coordinate of either ``1.0`` or ``-1.0``.
        """
        values = [0.0] * self.dimensions
        for token in text or " ":
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            values[index] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        return [value / norm for value in values]

    def embed_batch(self, texts):
        """
        Embed each input string independently and preserve input order.

        Args:
            texts: Iterable of text strings; each string is passed once to ``embed``.

        Returns:
            A list with one normalized ``self.dimensions``-float vector per input text; an empty iterable returns an empty list.

        Example:
            ``vectors = DeterministicSmokeEmbedder(dimensions=384).embed_batch(["林", "弦"])`` returns two 384-float vectors in that order.
        """
        return [self.embed(text) for text in texts]


def wipe(memory, novel_id):
    """
    Delete the disposable smoke-test novel and report how many graph nodes were removed.

    Args:
        memory: Connected ``MemorySystem`` exposing the graph administration port.
        novel_id: Disposable tenant id passed both as the deletion target and as ``confirm_novel_id``; the helper must not be pointed at a production novel.

    Returns:
        ``None``. The node count returned by ``memory.admin.delete_novel`` is printed in the ``[0] tenant graph wiped`` status line.

    Example:
        ``wipe(memory, SMOKE_NOVEL_ID)`` deletes only the configured ``"memory-smoke"`` tenant and prints the removed-node count.
    """

    removed = memory.admin.delete_novel(
        novel_id,
        confirm_novel_id=novel_id,
    )
    print(f"[0] tenant graph wiped ({removed} nodes)")


async def main():
    """Run the selected chapter through the offline MemoryAgent smoke workflow.

    Returns:
        ``None`` after printing the extraction status, window/gate counters,
        created changes, and persistence readback.

    Example:
        In the async entry point, ``await main()`` runs the chapter extraction and
        prints the resulting graph readback; the coroutine has no return payload.
    """

    ch = sys.argv[1] if len(sys.argv) > 1 else "1"
    if ch == "fixture":
        text = (
            "林弦在青丘山遇见珂珂。珂珂正式拜林弦为师，林弦收下这名弟子。"
        )
        chapter_id = "ch.smoke"
    else:
        text = open(os.path.join(TXT_DIR, f"{ch}.txt"), encoding="utf-8").read()
        chapter_id = f"ch.{ch}"

    print(f"[1] MemorySystem() ... (chapter {ch}, {len(text)} chars)")
    memory = MemorySystem(embedder=DeterministicSmokeEmbedder())
    print("[2] connected")
    try:
        wipe(memory, SMOKE_NOVEL_ID)
        with memory.session() as m:
            ma = MemoryAgent(
                m.reader,
                m.writer,
                novel_id=SMOKE_NOVEL_ID,
                primary_world_id="W0",
                model=FLASH,
                max_iterations=30,
            )
            print("[3] extracting...\n")
            invocation = ma.create_invocation(
                text,
                mode="extract",
                metadata={"chapter_id": chapter_id},
            )
            result = await ma.invoke(invocation)

            changes = result.output["changes"]
            kinds = {}
            for c in changes:
                kinds[type(c).__name__] = kinds.get(type(c).__name__, 0) + 1
            print("\n=== result ===")
            print(f"status: {result.status}")
            print(f"window_committed: {result.output['window_committed']}")
            print(f"window_policy: {result.output['window_policy']}")
            print(f"gate_retries: {result.output['gate_retries']}")
            print(f"changes ({len(changes)}): {kinds}")
            print(f"inventory pending: "
                  f"{ {k: len(v) for k, v in (ma.state.get('pending') or {}).items()} }")

            print("\n=== created entities ===")
            for c in changes:
                if type(c).__name__ == "EntityCreated":
                    al = [a['name'] if isinstance(a, dict) else a for a in (c.aliases or [])]
                    print(f"  {c.type:<3} {c.name}  别名{al}  — {c.summary[:40]}")
            print("\n=== created edges ===")
            for c in changes:
                if type(c).__name__ == "EdgeCreated":
                    print(f"  {c.source_uid[:6]} -{c.relation}({c.role})-> {c.target_uid[:6]}")

            print("\n=== persistence readback ===")
            for query in ("林弦", "珂珂", "青丘山", "珂珂拜师林弦"):
                found = m.reader.search(
                    query, novel_id="memory-smoke", world_id="W0"
                ).get("match")
                print(
                    f"  {query}: "
                    f"{found.get('uid') if found else 'NOT_FOUND'}"
                )

            print(f"\n=== agent final answer (head) ===\n{result.answer[:500]}")
    finally:
        memory.close()
    print("\n[OK] memory smoke complete")


if __name__ == "__main__":
    asyncio.run(main())
