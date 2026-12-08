"""Keep correction annotations inside the existing graph transaction."""

from copy import deepcopy
from dataclasses import asdict, dataclass, replace

from agent.memory_edit_agent import validate_repair_cognition
from graphMemory.extraction import Assertion, ExtractionStore, GraphSnapshot, changed_cells, stamp_assertions
from graphMemory.extraction_identity import preserve_merge_assertions
from graphMemory.models.change_records import EdgeUpdated, EntitiesMerged
from graphMemory.models.correction_records import CorrectionOperation
from graphMemory.utils.helpers import normalize_chapter


@dataclass(frozen=True)
class RepairCognition:
    """Apply only the annotations owned by one repair operation."""

    operation: CorrectionOperation
    store: ExtractionStore | None = None
    before: GraphSnapshot | None = None
    assertion: Assertion | None = None

    @classmethod
    def prepare(cls, writer, operation, request):
        """Capture the transaction preimage only for text annotations or identity migration."""
        assertion = validate_repair_cognition(operation, request)
        factory = getattr(writer, "extraction_store", None)
        text_edit = any(key in operation.arguments for key in ("summary", "name", "description", "role"))
        if factory is None or not (operation.cognition or text_edit or operation.op == "entity.merge"):
            return cls(operation)
        store = factory(request.novel_id)
        return cls(operation, store, store.snapshot(), assertion)

    def apply(self, changes) -> None:
        """Patch affected statement parts and reflect them in emitted change records."""
        if self.store is None or self.before is None:
            return
        after = self.store.snapshot()
        operation = self.operation
        if operation.op == "entity.merge":
            merged = [change for change in changes if isinstance(change, EntitiesMerged)]
            self.store.patch(after, preserve_merge_assertions(self.before, after, merged))
            return
        desired = (stamp_assertions(self.before, after, self.assertion, operation.op, changes)
                   if self.assertion is not None else deepcopy(after))
        _update_text_annotations(self.before, desired, self.assertion,
                                 author=operation.cognition.get("author_correction") is True)
        if operation.op == "fact.update" and operation.cognition:
            self._label_fact(desired, changes)
        self.store.patch(after, desired)
        affected = changed_cells(self.before, desired)
        for change in changes:
            uid = getattr(change, "uid", "") or getattr(change, "entity_uid", "")
            if not uid:
                continue
            cells = [cell for key, cell in desired.items() if key in affected and uid in (cell.uid, cell.owner)]
            if cells:
                change.graph_projection = [asdict(cell) for cell in cells]
            if self.assertion is not None:
                change.assertion = asdict(self.assertion)

    def _label_fact(self, desired, changes) -> None:
        """Apply an explicit classification even when the text is already correct."""
        op = self.operation
        uid = op.arguments["uid"]
        cell = desired.get("fact:" + uid)
        if cell is None or self.before is None:
            raise ValueError("认知修订目标关系在图中不存在")
        first = min(filter(None, cell.properties.get("revealed_at") or []),
                    default=cell.properties.get("valid_from") or "")
        if first and normalize_chapter(first) != normalize_chapter(f"ch.{op.effective_chapter}"):
            raise ValueError("仅可在关系原揭示章修正认知状态；后来证实的事实请新增独立关系")
        for key in ("status", "speaker", "addressee", "evidence", "text_status"):
            cell.properties.pop(key, None)
        if self.assertion is not None:
            cell.properties.update(self.assertion.properties())
        if not changes and cell != self.before.get(cell.key):
            changes.append(EdgeUpdated(
                novel_id=cell.properties.get("novel_id", ""), uid=uid,
                source_uid=cell.source, target_uid=cell.target, relation=cell.relation,
                new_role=cell.properties.get("role", ""), new_description=cell.properties.get("description", ""),
                revealed_at=f"ch.{op.effective_chapter}", world_id=op.world_id,
            ))


def project_repair_cognition(operation: CorrectionOperation, changes: list) -> CorrectionOperation:
    """Attach the authoritative annotation to matching effective extract records."""
    projections = {
        getattr(change, "uid", "") or getattr(change, "entity_uid", ""): change
        for change in changes if getattr(change, "graph_projection", None)
    }
    records = []
    for record in operation.replacement_records:
        uid = record.get("uid") or record.get("entity_uid")
        change = projections.get(uid)
        if change is None:
            records.append(record)
            continue
        value = {**record, "graph_projection": change.graph_projection}
        if operation.cognition or change.assertion:
            value["assertion"] = change.assertion
        records.append(value)
    return replace(operation, replacement_records=tuple(records))


def _update_text_annotations(before, after, assertion: Assertion | None, *, author: bool) -> None:
    """Clear stale review markers when the corresponding text is replaced."""
    for key in changed_cells(before, after):
        cell = after.get(key)
        if cell is None:
            continue
        previous = before[key].properties if key in before else {}
        parts = {"description": "", "role": ""} if cell.kind == "fact" else {"summary": "summary_"}
        if cell.kind == "entity" and cell.properties.get("type") == "事件":
            parts["name"] = ""
        for field, prefix in parts.items():
            if cell.properties.get(field) == previous.get(field):
                continue
            cell.properties.pop("name_status" if field == "name" else "text_status", None)
            cell.properties.pop(prefix + "evidence", None)
            if author:
                for suffix in ("status", "speaker", "addressee"):
                    cell.properties.pop(prefix + suffix, None)
            elif assertion is not None:
                cell.properties.update(assertion.properties(prefix))
