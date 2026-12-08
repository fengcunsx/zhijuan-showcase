"""Explicit maintenance operations over a scoped graph context."""

from typing import Any, Protocol



class CollisionRepairPort(Protocol):
    """Define the collision-repair capability consumed by ``MemoryAgent``.

    Example:
        ``item = CollisionRepairPort()``"""

    def repair_collisions(
        self,
        llm: Any,
        *,
        merge_changes: list,
        entity_uid_map: dict[str, str],
        world_id: str,
        chapter_summary: str,
        novel_id: str,
    ) -> dict:
        """Repair entity collisions within one novel scope.

        Args:
            llm: Configured model client used to judge entity identity, duplicate edges and the surviving entity summary.
            merge_changes: ChangeRecord objects from the preceding graph merge/name update; the collision pass checks name/alias changes and skips unrelated change types.
            entity_uid_map: Mapping from each relevant display name to its resolved entity UID; e.g. ``{"林掌柜": "uid-linye-01"}``.
            world_id: Storage world containing the changed entities; e.g. ``world_id="W0"``.
            chapter_summary: Current chapter summary used as evidence when regenerating a merged entity summary; e.g. ``"第12章林越在青石巷追问旧钥匙来历。"``.
            novel_id: Novel tenant that owns every inspected entity; e.g. ``novel_id="tcjbf"``.

        Returns:

            Structured merge results and emitted change records.

        Example:
            ``result = maintenance.repair_collisions(judge_llm, merge_changes=chapter_change_records, entity_uid_map={"林掌柜": "uid-linye-01"}, world_id="W0", chapter_summary="第12章林越在青石巷追问旧钥匙来历。", novel_id="tcjbf")`` returns the merge and UID-remap report for the novel-scoped post-merge collision check."""

        ...


class GraphMaintenance:
    """Run graph maintenance with explicit query and embedding dependencies.

    Args:
        context: Graph read/write context shared with the owning MemorySystem session; it preserves that session and transaction boundary.
        embedder: Embedding service used when maintenance merges survivors and refreshes their vector representation; it may be ``None`` when embedding is disabled.

    Example:
        ``with memory.session() as graph: result = graph.maintenance.repair_collisions(judge_llm, merge_changes=change_records, entity_uid_map={"林掌柜": "uid-linye-01"}, world_id="W0", chapter_summary="第12章林越在青石巷追问旧钥匙来历。", novel_id="tcjbf")`` runs collision repair through the session-bound facade."""

    def __init__(self, context: Any, embedder: Any) -> None:
        """Bind one maintenance facade to its graph dependencies.

        Args:
            context: Graph read/write context shared with the owning MemorySystem session; it preserves that session and transaction boundary.
            embedder: Embedding service used when maintenance merges survivors and refreshes their vector representation; it may be ``None`` when embedding is disabled.

        Returns:

            ``None`` value

        Example:
            ``context = DirectWriteContext(session, DirectWritePlanExecutor(driver, embedder)); maintenance = GraphMaintenance(context, embedder)`` binds maintenance to the same chapter-scoped graph context used by MemorySystem."""

        self._context = context
        self._embedder = embedder

    def repair_collisions(
        self,
        llm: Any,
        *,
        merge_changes: list,
        entity_uid_map: dict[str, str],
        world_id: str,
        chapter_summary: str,
        novel_id: str,
    ) -> dict:
        """Detect, judge, and merge entity collisions in one tenant.

        Args:
            llm: Configured model client used to judge entity identity, duplicate edges and the surviving entity summary.
            merge_changes: ChangeRecord objects from the preceding graph merge/name update; the collision pass checks name/alias changes and skips unrelated change types.
            entity_uid_map: Mapping from each relevant display name to its resolved entity UID; e.g. ``{"林掌柜": "uid-linye-01"}``.
            world_id: Storage world containing the changed entities; e.g. ``world_id="W0"``.
            chapter_summary: Current chapter summary used as evidence when regenerating a merged entity summary; e.g. ``"第12章林越在青石巷追问旧钥匙来历。"``.
            novel_id: Novel tenant that owns every inspected entity; e.g. ``novel_id="tcjbf"``.

        Returns:

            Structured merge results and emitted change records.

        Example:
            ``result = maintenance.repair_collisions(judge_llm, merge_changes=chapter_change_records, entity_uid_map={"林掌柜": "uid-linye-01"}, world_id="W0", chapter_summary="第12章林越在青石巷追问旧钥匙来历。", novel_id="tcjbf")`` returns the merge and UID-remap report for the novel-scoped post-merge collision check."""

        # Read-only MemorySystem users must not import the repair-only LLM stack.
        from graphMemory.agent.post_merge_dedup import post_edge_re_dedup

        return post_edge_re_dedup(
            self._context,
            llm,
            merge_changes=merge_changes,
            entity_uid_map=entity_uid_map,
            world_id=world_id,
            chapter_summary=chapter_summary,
            novel_id=novel_id,
            embedder=self._embedder,
        )
