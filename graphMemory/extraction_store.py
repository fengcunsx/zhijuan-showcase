"""Same-transaction graph adapter for assertion patches and extraction preimages."""

from copy import deepcopy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphMemory.middleware.transaction import GraphWriteContext

from graphMemory.extraction import GraphCell, GraphSnapshot, changed_cells, ExtractionConsistencyError
from graphMemory.models.dataclasses import AssertionPatch, WritePlan
from graphMemory.tools.write_tools import delete_entity, delete_fact, delete_alias, delete_property


class TransactionExtractionStore:
    """Read and patch one tenant through an explicitly supplied chapter write context."""

    def __init__(self, context: "GraphWriteContext", novel_id: str):
        self.context, self.novel_id = context, novel_id

    def snapshot(self) -> GraphSnapshot:
        """Read semantic cells inside the context's existing transaction, without commits."""
        return self._read_cells()

    def _read_cells(self) -> GraphSnapshot:
        cells = {}
        queries = {
            "entity": "MATCH (n:Entity {novel_id: $novel_id}) RETURN properties(n) AS props, n.uid AS uid, '' AS owner",
            "alias": "MATCH (e:Entity {novel_id: $novel_id})-[:HAS_ALIAS]->(n:Alias {novel_id: $novel_id}) RETURN properties(n) AS props, n.uid AS uid, e.uid AS owner",
            "property": "MATCH (e:Entity {novel_id: $novel_id})-[:HAS_HISTORY]->(n:PropHistory {novel_id: $novel_id}) RETURN properties(n) AS props, n.property_uid AS uid, e.uid AS owner",
            "fact": "MATCH (s:Entity {novel_id: $novel_id})-[r]->(t:Entity {novel_id: $novel_id}) WHERE r.novel_id = $novel_id RETURN properties(r) AS props, r.uid AS uid, s.uid AS source, t.uid AS target, type(r) AS relation",
        }
        for kind, query in queries.items():
            for row in self.context.run(query, novel_id=self.novel_id).data():
                props = {k: deepcopy(v) for k, v in row["props"].items()
                         if k not in {"created_at", "updated_at"} and "embedding" not in k}
                cell = GraphCell(kind, row["uid"], props, row.get("owner", ""),
                                 row.get("source", ""), row.get("target", ""), row.get("relation", ""))
                cells[cell.key] = cell
        return cells

    def patch(self, before: GraphSnapshot, after: GraphSnapshot) -> None:
        """Apply only changed properties; structural deletions use the existing writer."""
        self._patch_properties(before, after)

    def _patch_properties(self, before: GraphSnapshot, after: GraphSnapshot) -> None:
        plan = WritePlan(batch_id="extraction-assertions")
        for key in sorted(changed_cells(before, after)):
            if key not in before or key not in after:
                raise ExtractionConsistencyError("assertion patch cannot create/delete graph objects")
            old, new = before[key], after[key]
            updates = {k: deepcopy(new.properties.get(k)) for k in old.properties.keys() | new.properties.keys()
                       if old.properties.get(k) != new.properties.get(k)}
            if updates:
                plan.assertion_ops.append(AssertionPatch(new.kind, new.uid, self.novel_id, updates))
        if plan.assertion_ops:
            self.context.execute_write_plan(plan)

    def delete_created(self, cells: list[GraphCell]) -> None:
        """Reuse hard-delete plans; the caller has already checked ownership/dependencies."""
        self._delete_created(cells)

    def _delete_created(self, cells: list[GraphCell]) -> None:
        for cell in sorted(cells, key=lambda c: {"fact": 0, "alias": 1, "property": 2, "entity": 3}[c.kind]):
            if cell.kind == "fact":
                delete_fact(self.context, cell.uid, novel_id=self.novel_id)
            elif cell.kind == "alias":
                delete_alias(self.context, cell.owner, cell.properties["name"], novel_id=self.novel_id)
            elif cell.kind == "property":
                for version in range(int(cell.properties.get("ver", 0)), 0, -1):
                    arr = cell.properties[f"v{version}"]
                    delete_property(self.context, cell.owner, cell.properties["canonical_key"],
                                    novel_id=self.novel_id, world_id=cell.properties["world_id"],
                                    story_from=int(arr[1]), property_uid=cell.uid)
            else:
                delete_entity(self.context, cell.uid, novel_id=self.novel_id)

    def delete_versions(self, before: GraphCell, after: GraphCell) -> None:
        """Hard-delete added versions before the caller restores precise old boundaries."""
        for version in range(after.properties["ver"], before.properties.get("ver", 0), -1):
            arr = after.properties[f"v{version}"]
            delete_property(self.context, after.owner, after.properties["canonical_key"],
                            novel_id=self.novel_id, world_id=after.properties["world_id"],
                            story_from=int(arr[1]), property_uid=after.uid)


def execute_assertion_patch(tx, operation: AssertionPatch) -> None:
    """Apply one scoped property patch; a missing object is a consistency failure."""
    if operation.kind == "fact":
        query = "MATCH ()-[n {uid: $uid, novel_id: $novel_id}]->() SET n += $updates RETURN count(n) AS count"
    else:
        label, identity = {"entity": ("Entity", "uid"), "alias": ("Alias", "uid"),
                           "property": ("PropHistory", "property_uid")}[operation.kind]
        query = f"MATCH (n:{label} {{{identity}: $uid, novel_id: $novel_id}}) SET n += $updates RETURN count(n) AS count"
    row = tx.run(query, uid=operation.uid, novel_id=operation.novel_id, updates=operation.updates).single()
    if not row or row["count"] != 1:
        raise ExtractionConsistencyError(f"assertion target missing or duplicated: {operation.kind}:{operation.uid}")
