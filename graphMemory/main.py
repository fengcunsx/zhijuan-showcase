"""Small, explicitly scoped Graph Memory bootstrap and demo.

The production graph API is exposed through ``MemorySystem``.  The demo keeps
the novel and world identifiers visible at every read and write so it cannot
silently address another novel in a shared Neo4j database.
"""

from __future__ import annotations

import sys

from graphMemory.memory_system import MemorySystem


DEMO_NOVEL_ID = "demo-novel"
DEMO_WORLD_ID = "W0"


def init_db() -> None:
    """Initialize graph indexes through the canonical system entry point.

    The function closes the temporary ``MemorySystem`` and prints
    ``[OK] Database indexes ensured.`` after initialization.

    Returns:
        ``None`` after closing the temporary ``MemorySystem`` and printing the success message.

    Example:
        ``init_db()`` initializes the configured Neo4j indexes, prints ``[OK] Database indexes ensured.``, and returns ``None``.
    """
    memory = MemorySystem()
    memory.close()
    print("[OK] Database indexes ensured.")


def demo(*, novel_id: str = DEMO_NOVEL_ID, world_id: str = DEMO_WORLD_ID) -> None:
    """Create and query a minimal entity in an explicit novel/world scope.

    Args:
        novel_id: Novel namespace used by every demo operation; defaults to
            ``"demo-novel"``.
        world_id: Local world-line identifier used by the graph operations; defaults
            to ``"W0"``.

    The function creates the world and ``示例角色``, searches for the entity, recalls
    its snapshot, prints the match/entity mapping, and closes ``MemorySystem``.

    Returns:
        ``None`` after creating/searching/recalling the scoped demo entity, printing the match and snapshot, and closing ``MemorySystem`` in ``finally``.

    Example:
        ``demo(novel_id="demo-novel", world_id="W0")`` creates the demo entity in ``W0``, prints its search match and recalled snapshot, then returns ``None``.
    """
    memory = MemorySystem()
    try:
        with memory.session() as session:
            session.writer.create_world(world_id, novel_id=novel_id)
            created = session.writer.add_entity(
                "示例角色",
                "人物",
                summary="A scoped demo entity.",
                novel_id=novel_id,
                world_id=world_id,
            )
            uid = created["data"]["uid"]
            match = session.reader.search(
                "示例角色", novel_id=novel_id, world_id=world_id
            )
            snapshot = session.reader.recall(
                uid, novel_id=novel_id, world_id=world_id
            )
            print({"match": match.get("match"), "entity": snapshot["entity"]})
    finally:
        memory.close()


def main(argv: list[str] | None = None) -> int:
    """Run the scoped ``init`` or ``demo`` command.

    Args:
        argv: Optional list of command strings; ``None`` uses ``sys.argv[1:]``.

    Returns:
        ``0`` after ``init`` or ``demo`` completes.

    Raises:
        SystemExit: The first argument is not ``"init"`` or ``"demo"``.

    Example:
        ``main(["init"])`` prints ``[OK] Database indexes ensured.`` and returns
        ``0``; ``main(["demo"])`` runs the scoped graph demo and also returns ``0``.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    command = args[0] if args else "demo"
    if command == "init":
        init_db()
    elif command == "demo":
        demo()
    else:
        raise SystemExit("Usage: python -m graphMemory.main [init|demo]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
