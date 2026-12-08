"""Chapter-local assertion evidence and mutation ownership, without storage effects.

The injected store reads the *open chapter transaction*. Neither evidence nor the
operation ledger contains chapter prose. IDs identify first effects, not their
eventual payload; the extract envelope separately authenticates final content.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
from typing import Any, Callable, Protocol

from graphMemory.models.change_records import EntityCreated, EntityUpdated, EdgeCreated, EdgeUpdated, EntitiesMerged


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class EvidenceReference:
    """An immutable body/rules binding; sentences are one-based and non-contiguous."""

    chapter: int
    revision: str
    sentences: tuple[int, ...]
    segmenter_version: str


@dataclass(frozen=True)
class Assertion:
    """One statement's references and cognitive identity, independent of its object."""

    references: tuple[EvidenceReference, ...]
    status: str
    speaker: str = ""
    addressee: str = ""

    def properties(self, prefix: str = "") -> dict:
        properties = {prefix + "status": self.status, prefix + "speaker": self.speaker,
                      prefix + "addressee": self.addressee}
        if self.references:
            properties[prefix + "evidence"] = canonical([asdict(r) for r in self.references])
        return properties


@dataclass(frozen=True)
class InferredReading:
    """Distinguish inferred interpretations of the same edge by their actual text.

    This is domain identity, not a deduplication toggle. Exact repeated inferred
    text still deduplicates; a distinct reading remains a separate assertion.
    Evidence and speaker validation belong to the chapter assertion binder.
    """

    description: str
    status: str = "inferred"
    speaker: str = ""
    addressee: str = ""


@dataclass(frozen=True)
class ChapterCognition:
    """Bind new statements to the chapter transaction without sentence citations."""

    chapter: int

    def bind(self, evidence, status, speaker="", addressee="") -> Assertion:
        return bind_cognition(status, speaker, addressee)


@dataclass(frozen=True)
class ChapterEvidence:
    """Host-bound current chapter, body/rules revision and valid sentence range."""

    chapter: int
    revision: str
    segmenter_version: str
    sentence_count: int
    catalog: EvidenceCatalog | None = None

    def bind(self, evidence, status, speaker="", addressee="") -> Assertion:
        return bind_assertion(self.chapter, self.revision, self.segmenter_version,
                              self.sentence_count, evidence, status, speaker, addressee, self.catalog)


class EvidenceCatalog(Protocol):
    """Bind sentence numbers only to available immutable, committed chapter bodies."""

    def reference(self, chapter: int, sentences: list[int]) -> dict: ...


def bind_assertion(chapter: int, revision: str, version: str, count: int,
                   evidence: list, status: str, speaker: str = "", addressee: str = "",
                   catalog: EvidenceCatalog | None = None) -> Assertion:
    """Bind current and committed prior references before any graph effect.

    At least one sentence belongs to this chapter; the aggregate bound is ten.
    Prior revisions come exclusively from the injected read-only catalog.

    Raises:
        ValueError: A reference/state is invalid, with actionable model feedback.
    """
    references = _bind_references(chapter, revision, version, count, evidence, catalog)
    return replace(bind_cognition(status, speaker, addressee), references=references)


def bind_cognition(status: str, speaker: str = "", addressee: str = "") -> Assertion:
    """Validate the narrative kind and speaker independently of its source."""
    if status not in COGNITIVE_STATUSES:
        raise ValueError("status 只能为 narrated、claimed 或 inferred；请根据正文判断")
    if not isinstance(speaker, str) or not isinstance(addressee, str):
        raise ValueError("speaker 和 addressee 必须是字符串")
    if status == "claimed" and not speaker.strip():
        raise ValueError("claimed 必须提供 speaker，记录是谁的说法")
    if status != "claimed" and (speaker or addressee):
        raise ValueError(f"{status} 不带 speaker/addressee；角色说法请使用 claimed")
    return Assertion((), status, speaker.strip(), addressee.strip())


MAX_EVIDENCE_SENTENCES = 10
COGNITIVE_STATUSES = ("narrated", "claimed", "inferred")


def _bind_references(chapter, revision, version, count, evidence, catalog):
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("evidence 必须至少引用一句本章 [sN]；历史补充用 {chapter, sentences}，合计最多 10 句")
    groups = {}
    for entry in evidence:
        if type(entry) is int:
            target, numbers = chapter, [entry]
        elif isinstance(entry, dict) and set(entry) == {"chapter", "sentences"}:
            target, numbers = entry["chapter"], entry["sentences"]
        else:
            raise ValueError("evidence 只接受本章整数编号或 {chapter: 1, sentences: [2]}；请照抄 [sN]")
        if type(target) is not int or not 1 <= target <= chapter:
            raise ValueError(f"evidence 只能引用本章 {chapter} 或更早的已提交章节；不得引用未来章节")
        if not isinstance(numbers, list) or not numbers or any(type(n) is not int or n < 1 for n in numbers):
            raise ValueError("evidence.sentences 必须为非空正整数编号列表；请照抄对应章 [sN]")
        groups.setdefault(target, []).extend(numbers)
    if chapter not in groups:
        raise ValueError(f"evidence 缺少本章 {chapter} 原句；至少补一句本章 [sN]")
    if sum(map(len, groups.values())) > MAX_EVIDENCE_SENTENCES:
        raise ValueError("evidence 合计最多 10 句；保留至少一句本章原文，删去多余引用")
    refs = []
    for target, numbers in groups.items():
        if len(set(numbers)) != len(numbers):
            raise ValueError("evidence 同章编号不能重复；请去掉重复 [sN]")
        if target == chapter:
            if any(n > count for n in numbers):
                raise ValueError(f"evidence 越界；本章有效范围 s1–s{count}，请照抄本章 [sN] 标签")
            ref = EvidenceReference(chapter, revision, tuple(numbers), version)
        else:
            if catalog is None:
                raise ValueError("历史章节未提交或原文未配置；请只引用本章，或选择已提交章节")
            bound = catalog.reference(target, numbers)
            ref = EvidenceReference(bound["chapter"], bound["revision"], tuple(bound["sentences"]), bound["segmenter_version"])
        refs.append(ref)
    return tuple(refs)


def assertion_schema(*, cognitive: bool = True, ending: bool = False) -> dict:
    """Return fresh schema fields shared by inventory and graph tools."""
    result = {"evidence": {"type": "array", "items": {"oneOf": [
        {"type": "integer", "minimum": 1},
        {"type": "object", "properties": {"chapter": {"type": "integer", "minimum": 1},
         "sentences": {"type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 1}},
         "required": ["chapter", "sentences"], "additionalProperties": False}]},
        "minItems": 1, "maxItems": MAX_EVIDENCE_SENTENCES, "uniqueItems": True,
        "description": "至少一句本章 [sN]；历史补充用 {chapter, sentences}；合计最多 10 句"}}
    if cognitive:
        result.update({"status": {"type": "string", "enum": ["narrated"] if ending else list(COGNITIVE_STATUSES)},
                       "speaker": {"type": "string", "description": "claimed 必填：说话人"},
                       "addressee": {"type": "string", "description": "claimed 可选：听话人"}})
    return result


@dataclass(frozen=True)
class GraphCell:
    """A tenant-scoped semantic object; metadata clocks/vectors are excluded."""

    kind: str
    uid: str
    properties: dict
    owner: str = ""
    source: str = ""
    target: str = ""
    relation: str = ""

    @property
    def key(self) -> str:
        return self.kind + ":" + self.uid


GraphSnapshot = dict[str, GraphCell]


class ExtractionStore(Protocol):
    """Explicit port for same-transaction snapshots, patches and existing hard deletes."""

    def snapshot(self) -> GraphSnapshot: ...
    def patch(self, before: GraphSnapshot, after: GraphSnapshot) -> None: ...
    def delete_created(self, cells: list[GraphCell]) -> None: ...
    def delete_versions(self, before: GraphCell, after: GraphCell) -> None: ...


@dataclass
class Mutation:
    """One successful tool effect and its inverse, owned by this extraction only."""

    change_ids: tuple[str, ...]
    tool: str
    before: GraphSnapshot
    after: GraphSnapshot
    changes: list[Any]
    active: bool = True
    effect_keys: dict[str, set[str]] = field(default_factory=dict)
    retracted: set[str] = field(default_factory=set)
    property_outcomes: list[dict] = field(default_factory=list)

    def keys(self) -> set[str]:
        active = set().union(*(keys for identity, keys in self.effect_keys.items() if identity not in self.retracted))
        removed = set().union(*(self.effect_keys[identity] for identity in self.retracted))
        return active - removed


class ExtractionConsistencyError(RuntimeError):
    """The transaction's semantic state differs from the chapter's recorded effects."""


@dataclass(frozen=True)
class TextAnnotation:
    """A review label for current prose; preserves the object, text and citations."""

    key: str
    field: str
    reason: str


@dataclass(frozen=True)
class SummaryEvidenceTarget:
    """An explicitly supplied summary may receive citations without changing text."""

    uid: str


def changed_cells(before: GraphSnapshot, after: GraphSnapshot) -> set[str]:
    return {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}


def _summary_evidence(old: str, current: str) -> str:
    references = json.loads(old or "[]")
    for ref in json.loads(current):
        if ref not in references:
            references.append(ref)
    return canonical(references)


def stamp_assertions(before: GraphSnapshot, after: GraphSnapshot, assertion: Assertion,
                     tool: str, changes: list | None = None,
                     summary_target: SummaryEvidenceTarget | None = None) -> GraphSnapshot:
    """Attach evidence only to changed assertion parts; preserve untouched provenance."""
    stamped = deepcopy(after)
    targets = changed_cells(before, after)
    if summary_target is not None:
        targets.add("entity:" + summary_target.uid)
    if tool == "update_fact":
        targets |= {"fact:" + c.uid for c in changes or ()}
    for key in sorted(targets, key=lambda item: (item.startswith("fact:"), item)):
        cell = stamped.get(key)
        if cell is None:
            continue
        previous = before[key].properties if key in before else {}
        props = cell.properties
        if cell.kind == "fact":
            if tool == "end_fact":
                props.update(assertion.properties("end_"))
            elif tool == "update_fact":
                _set_text_provenance(props, assertion, "")
            else:
                props.update(assertion.properties())
                if cell.relation == "PARTICIPATED_IN":
                    event = stamped.get("entity:" + cell.target)
                    if event:
                        for field_name in ("status", "speaker", "addressee"):
                            props[field_name] = event.properties.get(field_name, props[field_name])
        elif cell.kind == "alias":
            props.update(assertion.properties())
        elif cell.kind == "entity":
            if key not in before:
                props.update(assertion.properties())
                if assertion.references:
                    props["origin_evidence"] = assertion.properties()["evidence"]
            if props.get("summary") != previous.get("summary") or (summary_target is not None and summary_target.uid == cell.uid):
                props.update(assertion.properties("summary_"))
                _set_text_provenance(props, assertion, "summary_")
                if assertion.references:
                    props["summary_evidence"] = _summary_evidence(previous.get("summary_evidence", ""), assertion.properties()["evidence"])
                if props.get("type") == "事件":
                    props.update(assertion.properties())
            if props.get("name") != previous.get("name") and props.get("type") == "事件":
                props.update(assertion.properties())
        elif cell.kind == "property":
            for name, arr in list(props.items()):
                if not (name.startswith("v") and name[1:].isdigit() and isinstance(arr, list)):
                    continue
                old_arr = previous.get(name)
                if old_arr == arr:
                    continue
                if old_arr is None or old_arr[:2] + old_arr[3:] != arr[:2] + arr[3:]:
                    props.update(assertion.properties(name + "_"))
                if len(arr) > 2 and arr[2] and (not old_arr or old_arr[2] != arr[2]):
                    if assertion.status != "narrated":
                        raise ExtractionConsistencyError("non-narrated property write closed a historical version")
                    props.update(assertion.properties(name + "_end_"))
    return stamped


def _set_text_provenance(props: dict, assertion: Assertion, prefix: str) -> None:
    """Invalidate the prior text's review and retain only applicable references."""
    props.pop("text_status", None)
    key = prefix + "evidence"
    if assertion.references:
        props[key] = assertion.properties()["evidence"]
    else:
        props.pop(key, None)


class ChapterChangeLog:
    """Own chapter-local changes and verify every final effect through an injected port.

    The store must be bound to one uncommitted chapter transaction. The caller
    owns rollback for unexpected effect/annotation errors; this class never commits.
    """

    def __init__(self, store: ExtractionStore, novel_id: str, chapter: int, attempt_id: str):
        self.store = store
        self.novel_id, self.chapter, self.attempt_id = novel_id, chapter, attempt_id
        self.baseline = store.snapshot()
        self.expected = deepcopy(self.baseline)
        self.mutations: list[Mutation] = []
        self.operations: list[dict] = []
        self.sequence = 0

    def apply(self, tool: str, assertion: Assertion, action: Callable[[], tuple[dict, list]],
              summary_target: SummaryEvidenceTarget | None = None) -> dict:
        """Execute one validated tool, assign immutable IDs, stamp and record its effects.

        Returns:
            Original result augmented with current change IDs. No new effect is
            registered for a genuine writer no-op.

        Raises:
            ExtractionConsistencyError: An earlier unrecorded mutation is observed.
        """
        if tool in {"end_fact", "end_property_version"} and assertion.status != "narrated":
            raise ValueError("结束操作只能依据 narrated；claimed/inferred 请另记断言，不能结束历史状态")
        before = self.store.snapshot()
        if before != self.expected:
            raise ExtractionConsistencyError("unrecorded graph mutation before tool")
        result, changes = action()
        after = self.store.snapshot()
        if tool == "update_fact" and changes:
            original = before.get("fact:" + changes[0].uid)
            if original:
                assertion = replace(assertion, status=original.properties.get("status", "narrated"),
                                    speaker=original.properties.get("speaker", ""),
                                    addressee=original.properties.get("addressee", ""))
        stamped = stamp_assertions(before, after, assertion, tool, changes, summary_target)
        if summary_target is not None and changed_cells(after, stamped) and not changes:
            cell = stamped["entity:" + summary_target.uid]
            changes = [EntityUpdated(novel_id=self.novel_id, uid=cell.uid, name=cell.properties["name"])]
            result = {**result, "status": "updated", "evidence_updated": True}
        self.store.patch(after, stamped)
        return self._record(tool, assertion, before, stamped, result, changes)

    def apply_identity_merge(self, survivor_uid: str, absorbed_uid: str,
                             action: Callable[[], tuple[dict, list]]) -> dict:
        """Record a Writer identity merge without inventing chapter assertions.

        The injected store and Writer share the caller-owned open transaction.
        Existing assertion properties are preserved; a merge receipt authenticates
        structural migrations and deletions. The caller rolls back on any error.

        Args:
            survivor_uid: Identity retained by the Writer.
            absorbed_uid: Identity retired by the Writer.
            action: Trusted Writer call returning its outcome and typed changes.

        Returns:
            The Writer outcome augmented with this ledger's immutable change IDs.

        Raises:
            ExtractionConsistencyError: The preimage is stale, the authoritative
                receipt is absent, or a changed cell is outside the declared merge.
        """
        before = self.store.snapshot()
        if before != self.expected:
            raise ExtractionConsistencyError("unrecorded graph mutation before identity merge")
        result, changes = action()
        after = self.store.snapshot()
        self._validate_identity_merge(before, after, changes, survivor_uid, absorbed_uid)
        from graphMemory.extraction_identity import preserve_merge_assertions
        receipts = [change for change in changes if isinstance(change, EntitiesMerged)]
        preserved = preserve_merge_assertions(before, after, receipts)
        self.store.patch(after, preserved)
        return self._record("merge_entities", None, before, preserved, result, changes)

    @staticmethod
    def _validate_identity_merge(before, after, changes, survivor_uid, absorbed_uid):
        """Require a matching receipt and limit its effect closure to those identities."""
        receipts = [c for c in changes if isinstance(c, EntitiesMerged)]
        if not receipts or any(c.survivor_uid != survivor_uid or c.absorbed_uid != absorbed_uid
                               for c in receipts):
            raise ExtractionConsistencyError("identity merge has no matching authoritative receipt")
        identities = {survivor_uid, absorbed_uid}
        slots = {uid for c in receipts for uid in (*c.property_uid_remaps, *c.property_uid_remaps.values())}
        edges = {uid for c in receipts for uid in (*c.edge_uid_remaps, *c.edge_uid_remaps.values())}
        for c in receipts:
            for edge in [*c.new_edges, *c.retired_edges]:
                identities.update(str(edge.get(k, "")) for k in ("source_uid", "target_uid"))
        for key in changed_cells(before, after):
            cells = [snapshot[key] for snapshot in (before, after) if key in snapshot]
            if any((cell.kind == "entity" and cell.uid in identities)
                   or (cell.kind in {"alias", "property"} and (cell.owner in identities or cell.uid in slots))
                   or (cell.kind == "fact" and (cell.uid in edges or cell.source in identities or cell.target in identities))
                   for cell in cells):
                continue
            raise ExtractionConsistencyError("identity merge changed an unrelated graph cell")

    def _record(self, tool, assertion, before, after, result, changes):
        ids = []
        for change in changes:
            uid = getattr(change, "uid", "") or getattr(change, "entity_uid", "")
            kind = "fact" if type(change).__name__.startswith("Edge") else "entity"
            if uid and kind + ":" + uid not in after:
                raise ExtractionConsistencyError("writer declared a change whose target does not exist")
            self.sequence += 1
            identity = canonical([self.novel_id, self.chapter, self.attempt_id, self.sequence])
            change.change_id = "chg-" + hashlib.sha256(identity.encode()).hexdigest()
            change.origin_sequence = self.sequence
            if assertion is not None:
                change.assertion = asdict(assertion)
            ids.append(change.change_id)
        if changed_cells(before, after) and not changes:
            raise ExtractionConsistencyError("graph effect has no change record")
        effects = self._effect_ownership(changes, before, after)
        data = result.get("data") or {}
        outcomes = [{**deepcopy(item), "uid": data.get("uid", "")} for item in data.get("property_outcomes", ())]
        delta = changed_cells(before, after)
        preimage = {key: deepcopy(before[key]) for key in delta if key in before}
        postimage = {key: deepcopy(after[key]) for key in delta if key in after}
        self.mutations.append(Mutation(tuple(ids), tool, preimage, postimage, deepcopy(changes),
                                       effect_keys=effects, property_outcomes=outcomes))
        self.expected = deepcopy(after)
        self.operations.append({"operation": tool, "change_ids": ids, "assertion": asdict(assertion) if assertion is not None else {},
                                "changes": [asdict(c) for c in changes],
                                "effects": self._effect_audit(before, after)})
        return {**result, "change_ids": ids}

    @staticmethod
    def _effect_audit(before, after):
        return [{"key": key, "before": asdict(before[key]) if key in before else None,
                 "after": asdict(after[key]) if key in after else None}
                for key in sorted(changed_cells(before, after))]

    def property_outcomes(self) -> list[dict]:
        """Project only active outcomes whose values still agree with final slot state."""
        outcomes = []
        for mutation in self.mutations:
            if not mutation.active:
                continue
            for item in mutation.property_outcomes:
                key = "property:" + item.get("property_uid", "")
                cell = self.expected.get(key)
                if cell is None:
                    continue
                originally_touched = changed_cells(mutation.before, mutation.after)
                if key in originally_touched and key not in mutation.keys():
                    continue
                arr = cell.properties.get(f"v{cell.properties.get('ver', 0)}")
                if not arr or ("values" in item and item["values"] != arr[4:]):
                    continue
                if item.get("status") == "invalidated" and not arr[2]:
                    continue
                outcomes.append(deepcopy(item))
        return outcomes

    def _effect_ownership(self, changes, before, after):
        delta = changed_cells(before, after)
        effects = {}
        for change in changes:
            uid = getattr(change, "uid", "") or getattr(change, "entity_uid", "")
            if isinstance(change, EntitiesMerged):
                keys = set(delta)
            elif type(change).__name__.startswith("Edge"):
                keys = {"fact:" + uid} & delta
            elif getattr(change, "property_uid", ""):
                keys = {"property:" + change.property_uid} & delta
            else:
                keys = {k for k in delta if k == "entity:" + uid or (after.get(k) or before[k]).owner == uid}
                cell = after.get("entity:" + uid)
                if isinstance(change, EntityCreated) and cell and cell.properties.get("type") == "事件":
                    keys |= {k for k in delta if k in after and after[k].relation == "PARTICIPATED_IN" and after[k].target == uid}
            effects[change.change_id] = keys
        return effects

    def retract(self, change_id: str) -> dict:
        """Undo only this extraction's write; refuse dependencies before any deletion.

        An event and the participant edges created by the same call are one
        statement. Restoring preimages also restores exact prior version ends.

        Raises:
            ValueError: ID is historical/unknown or later writes still reference it.
        """
        if any(mutation.tool == "merge_entities" and change_id in mutation.change_ids
               for mutation in self.mutations):
            raise ValueError("实体归并需要章节回滚或专用修订流程，不能撤回单条断言")
        return self._retract_owned(change_id)

    def mark_unverified(self, annotation: TextAnnotation) -> None:
        """Label owned current prose in the caller's uncommitted transaction.

        Text, evidence, identity and dependents are preserved. Both the graph
        snapshot and the net log receive the same marker. Historical untouched
        prose is rejected before any effect; consistency failures require the
        caller to roll back the chapter transaction.
        """
        before, desired, record, bound = self._prepare_text_annotation(annotation)
        self.store.patch(before, desired)
        operation = "text_review_name_unverified" if annotation.field == "name" else "text_review_text_unverified"
        self._record(operation, bound, before, desired, {"ok": True}, [record])
        self.operations[-1].update(key=annotation.key, field=annotation.field,
                                   reason=annotation.reason, action="unverified")

    def _prepare_text_annotation(self, annotation):
        before = self.store.snapshot()
        if before != self.expected:
            raise ExtractionConsistencyError("unrecorded graph mutation before text marking")
        cell = before.get(annotation.key)
        allowed = {("entity", "summary"), ("fact", "description")}
        if cell is not None and cell.properties.get("type") == "事件":
            allowed.add(("entity", "name"))
        if cell is None or (cell.kind, annotation.field) not in allowed:
            raise ValueError("只能标记本章新写的简介、说明或事件名称")
        prior = self.baseline.get(annotation.key)
        if prior is not None and cell.properties.get(annotation.field) == prior.properties.get(annotation.field):
            raise ValueError("该文字没有本章改动；历史内容请走纠错流程")
        last = next((c for m in reversed(self.mutations) if m.active and annotation.key in m.keys()
                     for c in reversed(m.changes) if c.change_id not in m.retracted
                     and (getattr(c, "uid", "") or getattr(c, "entity_uid", "")) == cell.uid), None)
        if last is None:
            raise ValueError("文字不属于本章本次写入；历史内容请走纠错流程")
        desired = deepcopy(before)
        marker = "name_status" if annotation.field == "name" else "text_status"
        desired[annotation.key].properties[marker] = "unverified"
        assertion = last.assertion
        bound = Assertion(tuple(EvidenceReference(**ref) for ref in assertion["references"]), assertion["status"],
                          assertion.get("speaker", ""), assertion.get("addressee", ""))
        return before, desired, deepcopy(last), bound

    def _retract_owned(self, change_id: str) -> dict:
        mutation = next((m for m in self.mutations if change_id in m.change_ids), None)
        if mutation is None:
            raise ValueError("该 change_id 不属于本章本次抽取；历史内容请走 MemoryEditAgent 纠错流程")
        if change_id in mutation.retracted:
            return {"ok": True, "status": "already_retracted", "change_ids": list(mutation.change_ids)}
        current = self.store.snapshot()
        if current != self.expected:
            raise ExtractionConsistencyError("unrecorded graph mutation before retract")
        touched = mutation.effect_keys[change_id] & mutation.keys()
        created = {k for k in touched if k not in mutation.before}
        created_entities = {mutation.after[k].uid for k in created if mutation.after[k].kind == "entity"}
        blockers = []
        for later in self.mutations[self.mutations.index(mutation) + 1:]:
            if not later.active:
                continue
            later_keys = later.keys()
            references = any((later.after.get(k) or later.before[k]).source in created_entities
                             or (later.after.get(k) or later.before[k]).target in created_entities
                             or (later.after.get(k) or later.before[k]).owner in created_entities for k in later_keys)
            if touched & later_keys or references:
                blockers.extend(later.change_ids)
        if blockers:
            raise ValueError(f"仍被本章其他写入引用：{blockers}；请先撤回引用方，或改写文字保留对象")
        desired = deepcopy(current)
        for key in touched:
            if key in mutation.before:
                desired[key] = deepcopy(mutation.before[key])
            else:
                desired.pop(key, None)
        self.store.delete_created([current[k] for k in created if k in current])
        for key in touched - created:
            old, new = mutation.before.get(key), mutation.after.get(key)
            if old and new and old.kind == "property" and new.properties.get("ver", 0) > old.properties.get("ver", 0):
                self.store.delete_versions(old, new)
        self.store.patch(self.store.snapshot(), desired)
        previous_keys = set().union(*(mutation.effect_keys[identity] for identity in mutation.retracted))
        removed_ids = [identity for identity, keys in mutation.effect_keys.items()
                       if identity not in mutation.retracted and (keys - previous_keys) <= touched]
        mutation.retracted.update(removed_ids)
        mutation.active = len(mutation.retracted) < len(mutation.change_ids)
        self.expected = desired
        self.operations.append({"operation": "retract", "change_id": change_id,
                                "removed_change_ids": removed_ids, "effects": self._effect_audit(current, desired)})
        return {"ok": True, "status": "retracted", "change_ids": removed_ids}

    def net_changes(self) -> list:
        """Fold final values by object identity, retaining the first record's ID."""
        return self._fold_net_changes()

    def _fold_net_changes(self) -> list:
        records = [deepcopy(c) for m in self.mutations if m.active for c in m.changes if c.change_id not in m.retracted]
        output: dict[tuple[str, str], list] = {}
        supplemental = []
        ordinary = {"EntityCreated", "EntityUpdated", "EdgeCreated", "EdgeUpdated", "EdgeInvalidated"}
        for record in records:
            if type(record).__name__ not in ordinary:
                supplemental.append(record)
                continue
            uid = getattr(record, "uid", "") or getattr(record, "entity_uid", "")
            category = "fact" if type(record).__name__.startswith("Edge") else "entity"
            key = (category, uid)
            output.setdefault(key, []).append(record)
        result = []
        delta = changed_cells(self.baseline, self.expected)
        for (kind, uid), group in output.items():
            cell = self.expected.get(kind + ":" + uid)
            owned = [c for c in self.expected.values() if c.owner == uid]
            if cell is None or not any(k in delta for k in [cell.key] + [c.key for c in owned]):
                continue
            if kind == "entity":
                record = self._entity_net(cell, owned, group)
            else:
                record = group[0] if isinstance(group[0], EdgeCreated) else group[-1]
                if isinstance(record, EdgeCreated):
                    record.description = cell.properties.get("description", "")
                    record.role = cell.properties.get("role", "")
                    record.story_until = cell.properties.get("story_until", "")
                if isinstance(record, EdgeUpdated):
                    record.new_description = cell.properties.get("description", "")
                    record.new_role = cell.properties.get("role", "")
            record.change_id, record.origin_sequence = group[0].change_id, group[0].origin_sequence
            record.assertion = group[0].assertion if isinstance(record, (EntityCreated, EdgeCreated)) else group[-1].assertion
            record.graph_projection = [asdict(cell)] + [asdict(c) for c in owned]
            result.append(record)
        result.extend(self._supplemental_projection(supplemental, delta))
        return result

    def _supplemental_projection(self, records, delta):
        """Keep merge and temporal receipts, including deletion preimages, in the net log."""
        for record in records:
            keys = set().union(*(m.effect_keys.get(record.change_id, set()) for m in self.mutations)) & delta
            if not keys:
                continue
            record.graph_projection = []
            for key in sorted(keys):
                cell = self.expected.get(key) or self.baseline.get(key)
                if cell is not None:
                    projection = asdict(cell)
                    if key not in self.expected:
                        projection["deleted"] = True
                    record.graph_projection.append(projection)
            yield record

    def _entity_net(self, cell, owned, group):
        """Materialize final alias/property/summary state into existing consumer types."""
        from graphMemory.scope import local_world_id
        aliases = [deepcopy(c.properties) for c in owned if c.kind == "alias"]
        properties, ended = [], []
        for child in owned:
            if child.kind != "property":
                continue
            old = self.baseline.get(child.key)
            version = child.properties.get("ver", 0)
            arr = child.properties.get(f"v{version}")
            if not arr:
                continue
            projection = {"property_uid": child.uid, "canonical_key": child.properties["canonical_key"],
                          "requested_key": child.properties["canonical_key"], "key": child.properties["canonical_key"],
                          "values": arr[4:], "world_id": local_world_id(self.novel_id, arr[3]),
                          "evidence": child.properties.get(f"v{version}_evidence", ""),
                          "status": child.properties.get(f"v{version}_status", ""),
                          "speaker": child.properties.get(f"v{version}_speaker", "")}
            projection.update({
                "version": version,
                "version_uid": child.properties.get(f"v{version}_uid", ""),
                "valid_from": arr[0],
                "story_from": int(arr[1]),
                "story_until": arr[2],
                "end_revealed_at": child.properties.get(f"v{version}_end_reveal", ""),
                "addressee": child.properties.get(f"v{version}_addressee", ""),
                "text_status": child.properties.get(f"v{version}_text_status", ""),
            })
            if old is None or old.properties.get(f"v{version}") != arr:
                properties.append(projection)
                if arr[2]:
                    ended.append(projection)
        initial = next((c for c in group if isinstance(c, EntityCreated)), None)
        if initial is not None:
            initial.name = cell.properties.get("name", "")
            initial.summary, initial.aliases = cell.properties.get("summary", ""), aliases
            initial.properties = properties
            return initial
        baseline = self.baseline[cell.key]
        old_aliases = {c.uid for c in self.baseline.values() if c.kind == "alias" and c.owner == cell.uid}
        return EntityUpdated(novel_id=self.novel_id, uid=cell.uid, name=cell.properties.get("name", ""),
                             world_id=getattr(group[-1], "world_id", ""),
                             added_aliases=[c for c in aliases if c["uid"] not in old_aliases],
                             added_properties=properties, invalidated_properties=ended,
                             summary_changed=cell.properties.get("summary") != baseline.properties.get("summary"),
                             summary=cell.properties.get("summary", ""))

    def verify(self, changes: list | None = None) -> None:
        """Fail closed if actual graph, final log, or write-set completeness disagree."""
        if self.store.snapshot() != self.expected:
            raise ExtractionConsistencyError("chapter net changes disagree with staged graph")
        from graphMemory.models.merge_projection import normalize_merge_changes
        projected = normalize_merge_changes(self.net_changes(), "W0")
        supplied = normalize_merge_changes(changes, "W0") if changes is not None else None
        if supplied is not None and canonical([asdict(c) for c in supplied]) != canonical([asdict(c) for c in projected]):
            raise ExtractionConsistencyError("submitted net changes disagree with operation ledger")
        net = self.net_changes()
        covered = {c["kind"] + ":" + c["uid"] for change in net for c in change.graph_projection}
        if not changed_cells(self.baseline, self.expected) <= covered:
            raise ExtractionConsistencyError("chapter write set is missing from net changes")
        entities = {c.uid for c in self.expected.values() if c.kind == "entity"}
        for cell in self.expected.values():
            if cell.kind == "fact" and (cell.source not in entities or cell.target not in entities):
                raise ExtractionConsistencyError("dangling fact/participant edge")
            if cell.owner and cell.owner not in entities:
                raise ExtractionConsistencyError("orphan alias/property version")
            if cell.kind == "property":
                versions = [cell.properties[f"v{n}"] for n in range(1, cell.properties.get("ver", 0) + 1)]
                if any(not arr or len(arr) < 4 for arr in versions):
                    raise ExtractionConsistencyError("incomplete property version chain")
                if any(a[2] != b[1] for a, b in zip(versions, versions[1:])):
                    raise ExtractionConsistencyError("property predecessor end does not match successor start")
