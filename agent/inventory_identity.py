"""Host-owned inventory alignment and identity comparison over a scoped snapshot."""

from collections.abc import Callable
from copy import deepcopy

from graphMemory.extraction import GraphSnapshot


class SnapshotIdentities:
    """Exact UID/name/alias identity, without semantic-search promotion or effects."""

    def __init__(self, cells: GraphSnapshot):
        self.cells = cells

    def names(self, uid: str) -> set[str]:
        """Return canonical name and every stored alias for one scoped entity."""
        cell = self.cells.get("entity:" + uid)
        names = {cell.properties.get("name", "")} if cell else set()
        names.update(c.properties.get("name", "") for c in self.cells.values()
                     if c.kind == "alias" and c.owner == uid)
        return names - {""}

    def resolve(self, ref: str) -> str | None:
        """Return an exact unambiguous identity; missing/ambiguous references fail."""
        if "entity:" + str(ref) in self.cells:
            return ref
        matches = {c.uid for c in self.cells.values() if c.kind == "entity" and ref in self.names(c.uid)}
        return next(iter(matches)) if len(matches) == 1 else None


class InventoryIdentities:
    """One alignment table shared by graph references and coverage.

    Snapshots are injected from the open chapter transaction. New entities retain
    a surface identity until a successful write supplies their graph identity.
    """

    def __init__(self, snapshot: Callable[[], GraphSnapshot]):
        self.snapshot = snapshot
        self.alignments: dict[str, str] = {}

    def align(self, pending: dict) -> dict:
        """Validate all entity alignments atomically before publishing the table.

        Raises:
            ValueError: Existing identities are absent/ambiguous, or a new surface
                collides with an exact stored name/alias. No partial table survives.
        """
        result, table = self._validate_entities(pending, self.snapshot())
        self.alignments = table
        return result

    def align_split(self, pending: dict, baseline: GraphSnapshot) -> dict:
        """Validate S2 entities against chapter-start conflicts, then bind live UIDs.

        Existing references resolve in the current transaction. A new name/alias
        may not collide with the immutable chapter baseline; an entity created
        during this chapter can supply its UID without becoming a conflict.
        Raises:
            ValueError: Baseline conflict, invalid alignment or ambiguous live name.
                No partial table is published on failure.
        """
        result, table = self._validate_entities(pending, baseline)
        self._bind_created(result, table)
        self.alignments = table
        return result

    def bind_created(self, pending: dict) -> dict:
        """Refresh S2's already validated entity rows without revalidating alignment.

        Only previously unbound new entities acquire live UIDs. Existing bindings
        remain stable even after retraction; coverage owns existence checks.
        """
        result = deepcopy(pending)
        table = {row["surface"]: row.get("entity_uid") or "new:" + row["surface"]
                 for row in result.get("entities", [])}
        self._bind_created(result, table)
        self.alignments = table
        return result

    def _validate_entities(self, pending, conflicts):
        result, table = deepcopy(pending), dict(self.alignments)
        identities = SnapshotIdentities(self.snapshot())
        prior = SnapshotIdentities(conflicts)
        for row in result.get("entities", []):
            surface = row["surface"]
            mode = row.get("alignment")
            if mode == "existing":
                uid = identities.resolve(row.get("existing_ref", ""))
                if uid is None:
                    raise ValueError("已有实体不存在或不唯一；alignment=existing 必须给准确 existing_ref（规范名或 uid），请先查图")
                table[surface] = uid
                row["entity_uid"] = uid
            elif mode == "new":
                if any(surface in prior.names(c.uid) for c in prior.cells.values() if c.kind == "entity"):
                    raise ValueError("新实体称呼与已有名称/别名相同；请改为 alignment=existing 并给 existing_ref，不要重复创建")
                table[surface] = "new:" + surface
            else:
                raise ValueError("每个实体必须声明 alignment=new 或 existing；已有实体另填 existing_ref（uid 或规范名）")
        return result, table

    def _bind_created(self, pending, table):
        current = SnapshotIdentities(self.snapshot())
        for row in pending.get("entities", []):
            if row["alignment"] != "new" or not table[row["surface"]].startswith("new:"):
                continue
            row.pop("entity_uid", None)
            row.pop("canonical_name", None)
            matches = {cell.uid for cell in current.cells.values() if cell.kind == "entity"
                       and row["surface"] in current.names(cell.uid)}
            if len(matches) > 1:
                raise ValueError("本章同名称/别名对应多个实体；请先确认唯一 uid，再登记 alignment=existing")
            if matches:
                uid = next(iter(matches))
                row["entity_uid"] = uid
                table[row["surface"]] = uid

    def existing_aliases(self) -> dict[str, str]:
        return {surface: uid for surface, uid in self.alignments.items() if not uid.startswith("new:")}
