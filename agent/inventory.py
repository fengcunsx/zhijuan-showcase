"""Chapter inventory sequencing and atomic identity publication, without model review."""

from collections.abc import Callable
from copy import deepcopy
from enum import Enum
from typing import Protocol

from agent.inventory_identity import InventoryIdentities, SnapshotIdentities
from graphMemory.extraction import ChapterCognition, ChapterEvidence, GraphSnapshot
from graphMemory.scope import NovelWorldScope


class InventoryMode(str, Enum):
    """Select one combined inventory or entity alignment followed by assertions."""

    SINGLE = "single"
    SPLIT = "split"

    @property
    def instruction(self) -> str:
        if self == self.SPLIT:
            return "\n本次采用 split：先 record_entities 只登记实体和对齐；成功后看状态区 alignment_table，再 record_inventory 只登记 relations/events/updates，不传 entities。第二步名字必须是对齐表规范名或图中已有实体的规范名。"
        return "\n本次采用 single：一次 record_inventory 同时登记 entities/relations/events/updates。"


class InventoryLog(Protocol):
    """Read the current transaction projection and append metadata-only audit rows."""

    expected: GraphSnapshot
    baseline: GraphSnapshot
    operations: list[dict]


class InventoryController:
    """Validate metadata using injected scope and transaction-local snapshots.

    Inventory publication changes no graph data. Validation failures publish neither
    partial alignment nor partial coverage rows. The chapter owner resets this state.
    """

    def __init__(self, state: dict, scope: NovelWorldScope,
                 evidence: Callable[[], ChapterCognition | ChapterEvidence | None],
                 log: Callable[[], InventoryLog | None], mode: InventoryMode,
                 aliases: dict[str, str]):
        self.state, self.scope, self.evidence, self.log = state, scope, evidence, log
        self.mode, self.aliases = mode, aliases
        self.entities_recorded = False
        self.recorded = False
        self._completion_reminded = False

    def reset(self) -> None:
        """Clear all chapter-local sequencing, alignment and coverage metadata."""
        self.entities_recorded = self.recorded = False
        self._completion_reminded = False
        self.aliases.clear()
        self.state.pop("alignment_table", None)
        self.state.pop("inventory_step", None)
        self.state.pop("inventory_revisions", None)

    def record_entities(self, entities: list[dict]) -> dict:
        """Publish or replace S2's first step before the second step is recorded.

        Repeated calls validate names against the immutable chapter baseline and
        bind entities already created in this transaction. Publication is atomic.

        Raises:
            ValueError: Wrong mode, completed inventory, invalid identity or evidence.
        """
        if self.mode != InventoryMode.SPLIT or self.recorded:
            raise ValueError("record_entities 只用于 split 第一步；盘点完成后请继续落库或结束，不要重新盘点")
        incoming = self._normalize(entities=entities)
        identities, aligned = self._align_entities(incoming)
        self._publish(identities, aligned, "record_entities")
        self.entities_recorded = True
        self.state["inventory_step"] = "请进行第二步 record_inventory：只登记 relations/events/updates，使用 alignment_table 的 canonical_name"
        return {"ok": True, "alignment_table": self.state["alignment_table"], "next": "record_inventory"}

    def record(self, entities=None, relations=None, events=None, updates=None) -> dict:
        """Publish one validated inventory; split never accepts an entities argument.

        The checklist measures coverage and imposes no graph-write admission rule.
        Raises:
            ValueError: Step order, duplicate successful call or invalid row/name.
        """
        self._check_step(entities)
        incoming = self._normalize(entities=entities, relations=relations, events=events, updates=updates)
        identities, aligned = self._align(incoming)
        self._publish(identities, aligned, "record_inventory")
        self.recorded = True
        self.state["inventory_step"] = "盘点完成；按规范名落库，清单外有依据的内容也可补写"
        return {"ok": True, "recorded": {key: len(rows) for key, rows in self.state["pending"].items()},
                "alignment_table": self.state["alignment_table"]}

    def prepare_revision(self, corrected: dict) -> dict:
        """Validate a copied relation against the current chapter's canonical names.

        Clearing an old edge binding forces coverage to recheck the corrected
        endpoints. Invalid references raise ValueError before state changes.
        """
        if not self.recorded:
            raise ValueError("请先完成本章盘点")
        corrected.pop("covered_uid", None)
        if not corrected.get("withdrawn"):
            aligned = {"entities": deepcopy(self.state["pending"]["entities"]),
                       "relations": [corrected], "events": [], "updates": []}
            self._canonicalize(aligned, self._require_log())
        return corrected

    def _check_step(self, entities):
        if self.recorded:
            raise ValueError("本章清单已登记；不要重复盘点，请继续落库和覆盖自检")
        if self.mode == InventoryMode.SPLIT:
            if not self.entities_recorded:
                raise ValueError("split 必须先调用 record_entities 完成实体对齐，再调用 record_inventory")
            if entities is not None:
                raise ValueError("split 第二步只接受 relations/events/updates；不要传 entities，请使用 alignment_table 的规范名")

    def _normalize(self, **buckets):
        result = {key: [] for key in ("entities", "relations", "events", "updates")}
        binding = self.evidence()
        if binding is None:
            raise ValueError("盘点前必须由宿主开启本章抽取")
        for key, rows in buckets.items():
            for row in rows or []:
                if "withdrawn" in row or "covered_uid" in row:
                    raise ValueError("盘点不可直接指定撤回或覆盖结果")
                item = deepcopy(row)
                if key == "entities" and item.get("type") == "事件":
                    raise ValueError("entities 不接受 type=事件；请放 events，提供 name、participants、status")
                assertion = binding.bind(
                    item.get("evidence"), item.get("status"), item.get("speaker", ""), item.get("addressee", "")
                )
                if isinstance(binding, ChapterCognition):
                    item.pop("evidence", None)
                item.update(status=assertion.status, speaker=assertion.speaker, addressee=assertion.addressee)
                item["world_id"] = self.scope.require_active(item.get("world_id"))
                result[key].append(item)
        return result

    def _require_log(self):
        log = self.log()
        if log is None:
            raise ValueError("请由宿主先开始本章事务，再盘点")
        return log

    def _align_entities(self, incoming):
        log = self._require_log()
        identities = InventoryIdentities(lambda: log.expected)
        aligned = identities.align_split(incoming, log.baseline)
        return identities, self._canonicalize(aligned, log)

    def _align(self, incoming):
        log = self._require_log()
        identities = InventoryIdentities(lambda: log.expected)
        if self.mode == InventoryMode.SPLIT:
            incoming["entities"] = self.state.get("pending", {}).get("entities", [])
            aligned = identities.bind_created(incoming)
        else:
            aligned = identities.align(incoming)
        return identities, self._canonicalize(aligned, log)

    def _canonicalize(self, aligned, log):
        exact = SnapshotIdentities(log.expected)
        names = {row["surface"]: self._canonical_entity_name(row, log.expected) for row in aligned["entities"]}
        canonical_names = set(names.values())
        for row in aligned["entities"]:
            row["canonical_name"] = names[row["surface"]]
        def canonical(ref):
            uid = exact.resolve(ref)
            if self.mode == InventoryMode.SPLIT and ref not in canonical_names and not (
                    uid and log.expected["entity:" + uid].properties["name"] == ref):
                raise ValueError("第二步名字不在对齐表或已有实体规范名中；请先查看 alignment_table，使用 canonical_name；不能用泛称或未登记新名称")
            return names.get(ref, log.expected["entity:" + uid].properties["name"] if uid else ref)
        for row in aligned["relations"]:
            row["subj"], row["obj"] = canonical(row["subj"]), canonical(row["obj"])
        for row in aligned["events"]:
            row["participants"] = [canonical(ref) for ref in row.get("participants", [])]
        for row in aligned["updates"]:
            row["target"] = canonical(row["target"])
        return aligned

    def _canonical_entity_name(self, row, snapshot):
        if row["alignment"] == "existing" or self.mode == InventoryMode.SPLIT:
            cell = snapshot.get("entity:" + row.get("entity_uid", ""))
            if cell is not None:
                return cell.properties["name"]
            return row.get("canonical_name", row["surface"])
        return row["surface"]

    def _publish(self, identities, aligned, operation):
        self.aliases.clear()
        self.aliases.update(identities.existing_aliases())
        self.state["pending"] = aligned
        self.state["alignment_table"] = [{key: row[key] for key in
            ("surface", "canonical_name", "alignment", "entity_uid") if key in row} for row in aligned["entities"]]
        log = self.log()
        assert log is not None
        log.operations.append({"operation": operation, "mode": self.mode.value,
                               "alignment_table": deepcopy(self.state["alignment_table"]), "inventory": deepcopy(aligned)})

    def completion_reminder(self) -> str | None:
        """Remind once per S2 chapter without requiring inventory to finish the run.

        S1 always returns None. The owner combines this with coverage feedback so
        both reminders can be presented on the same completion attempt.
        """
        missing = self._missing_steps()
        if not missing or self._completion_reminded:
            return None
        self._completion_reminded = True
        return ("split 盘点尚未完成（仅提醒一次）；缺少 " + "、".join(missing)
                + "。可补齐；再次宣布写完即接受，缺失步骤和答复会记入审计。")

    def audit_incomplete(self, model_answer: str) -> None:
        """Record missing S2 steps when the owner accepts completion after reminders.

        This appends metadata only; it never publishes a fabricated checklist or
        modifies the graph. The chapter owner owns commit and rollback.
        """
        missing = self._missing_steps()
        if missing:
            self._require_log().operations.append({"operation": "inventory_step_incomplete",
                "missing_steps": missing, "model_answer": model_answer})

    def _missing_steps(self):
        if self.mode != InventoryMode.SPLIT or self.recorded:
            return []
        return (["record_entities"] if not self.entities_recorded else []) + ["record_inventory"]
