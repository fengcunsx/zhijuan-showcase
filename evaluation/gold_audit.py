"""Audit the gold corpus itself before it is used to judge extraction quality.

EVAL-002 rationale: the R6 diagnostic found two inverted gold relations by manually
reviewing a single chapter.  Two manual patches would leave the same class of defect
everywhere else, and every downstream threshold would inherit it.  This module
therefore audits the *whole* gold corpus and reports every suspect record with its
evidence, so gold correction is a reviewable list rather than a spot fix.

Two independent layers:

* deterministic — dangling endpoints, self loops, duplicates, reciprocal conflicts,
  and registry type legality.  No model, fully reproducible.
* semantic direction — one bounded model pass that checks each asymmetric relation's
  declared direction against the gold's own ``role``/``description`` prose.  Gold
  prose is the evidence; the relation contract below is the specification.

The audit never edits gold.  It emits findings for human decision.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from agent.llm import FLASH, LLM
from agent.model import ModelRequest
from evaluation.gold import SYMMETRIC, GoldCorpus
from graphMemory.middleware.relation_validator import validate_relation


# The directional contract being validated.  ``source`` is always the subject:
# read every entry as "<source> <phrase> <target>".  Symmetric relations have no
# direction to get wrong and are excluded from the semantic pass.
DIRECTION_CONTRACT: dict[str, str] = {
    "BELONGS_TO": "隶属于 / 是……的成员",
    "LEADS": "领导 / 统率",
    "ALLY_OF": "与……结盟（对称）",
    "HOSTILE_TO": "与……敌对（对称）",
    "APPRENTICE_OF": "是……的弟子（source 是徒，target 是师）",
    "PARENT_OF": "是……的父母（source 是长辈，target 是子女）",
    "SIBLING_OF": "与……是兄弟姐妹（对称）",
    "FRIEND_OF": "与……是朋友（对称）",
    "ENEMY_OF": "视……为仇敌",
    "LOVES": "爱慕……（单向）",
    "SERVES": "效忠 / 听命于……（source 是下位者，target 是被效忠者）",
    "KNOWS": "知晓 / 听说过 / 觊觎……",
    "OWNS": "拥有……（source 是持有者，target 是物品）",
    "CREATED_BY": "由……创造（source 是造物，target 是创造者）",
    "LEARNS": "修习 / 学习……（source 是人物，target 是功法或概念）",
    "LOCATED_IN": "位于……之内（source 在 target 里面）",
    "PARTICIPATED_IN": "参与了……（source 是参与者，target 是事件）",
    "RELATED_TO": "与……相关（兜底，语义不明确）",
}

_VERDICT_TOOL = {
    "type": "function",
    "function": {
        "name": "report_direction_verdicts",
        "description": "逐条给出 gold 关系方向是否与其自身描述一致的判定。必须覆盖收到的每一个 index。",
        "parameters": {
            "type": "object",
            "properties": {
                "verdicts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer", "description": "题目给出的编号"},
                            "verdict": {
                                "type": "string",
                                "enum": ["correct", "inverted", "unclear"],
                                "description": "correct=方向与描述一致；inverted=方向写反；unclear=描述不足以判断",
                            },
                            "reason": {"type": "string", "description": "引用描述中的依据，一句话"},
                        },
                        "required": ["index", "verdict"],
                    },
                }
            },
            "required": ["verdicts"],
        },
    },
}


@dataclass(frozen=True)
class GoldRelation:
    """One indexed relation row extracted from a chapter gold file.

    Example:
        relation = GoldRelation(1, 0, "A", "B", "PARENT_OF")

    Attributes:
        chapter: ``int``
        index: ``int``
        source: ``str``
        target: ``str``
        type: ``str``
        role: ``str``
        description: ``str``
        bidirectional: ``bool``

    Args:
        chapter: ``int``
        index: ``int``
        source: ``str``
        target: ``str``
        type: ``str``
        role: ``str``
        description: ``str``
        bidirectional: ``bool``"""
    chapter: int
    index: int
    source: str
    target: str
    type: str
    role: str = ""
    description: str = ""
    bidirectional: bool = False

    @property
    def triple(self):
        """Return the source/relation/target tuple used for graph matching.

        Returns:

            Three-string tuple (source, relation type, target).

        Example:
            triple = relation.triple"""
        return (self.source, self.type, self.target)


@dataclass
class Finding:
    """One deterministic or semantic gold-corpus audit finding.

    Example:
        finding = Finding("unknown_endpoint", "error", 1, "target missing")

    Attributes:
        kind: ``str``
        severity: ``str``
        chapter: ``int``
        detail: ``str``
        subject: ``dict[str, Any]``

    Args:
        kind: ``str``
        severity: ``str``
        chapter: ``int``
        detail: ``str``
        subject: ``dict[str, Any]``"""
    kind: str
    severity: str
    chapter: int
    detail: str
    subject: dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        """Project the finding to a JSON-ready report mapping.

        Returns:

            Mapping with kind, severity, chapter, detail, and subject.

        Example:
            payload = finding.to_dict()"""
        return {
            "kind": self.kind,
            "severity": self.severity,
            "chapter": self.chapter,
            "detail": self.detail,
            "subject": self.subject,
        }


def collect_relations(corpus: GoldCorpus) -> list[GoldRelation]:
    """Collect every new relation in stable chapter/row order.

    Args:
        corpus: Loaded gold corpus whose chapter YAML contains relation records; for example, ``GoldCorpus.load(gold_dir, corpus_id="tcjbf")``.

    Returns:

        List of GoldRelation records with monotonically assigned indexes.

    Example:
        relations = collect_relations(corpus)"""
    relations, index = [], 0
    for number in sorted(corpus.chapters):
        for item in corpus.chapter(number).new_relations:
            relations.append(GoldRelation(
                chapter=number,
                index=index,
                source=str(item.get("source", "")),
                target=str(item.get("target", "")),
                type=str(item.get("type", "")),
                role=str(item.get("role", "") or ""),
                description=str(item.get("description", "") or ""),
                bidirectional=bool(item.get("bidirectional")),
            ))
            index += 1
    return relations


def entity_types_through(corpus: GoldCorpus, chapter: int) -> dict[str, str]:
    """Cumulative surface-form -> type map for every entity revealed up to a chapter.

    Aliases are included because gold relations may address an entity by any of its
    known surface forms; treating an alias as an unknown endpoint would be a false
    positive rather than a gold defect.

    Args:
        corpus: Gold corpus with chapter entity creation/alias deltas; for example, ``GoldCorpus.load(gold_dir, corpus_id="tcjbf")``.
        chapter: Inclusive upper chapter bound; e.g. ``chapter=12``.

    Returns:

        Mapping from every known surface form through that chapter to its entity type.

    Example:
        types = entity_types_through(corpus, chapter=8)"""

    known: dict[str, str] = {}
    for number in sorted(corpus.chapters):
        if number > chapter:
            break
        gold = corpus.chapter(number)
        for item in (*gold.new_entities, *gold.entity_updates):
            name = str(item.get("name", ""))
            entity_type = str(item.get("type", "") or "")
            if not name:
                continue
            if entity_type or name not in known:
                known[name] = entity_type or known.get(name, "")
            # gold uses `aliases` when creating an entity and `new_aliases` when a
            # later chapter reveals another surface form; both bind the same identity.
            for alias in (*(item.get("aliases") or ()), *(item.get("new_aliases") or ())):
                known.setdefault(str(alias), known[name])
        for item in gold.new_events:
            name = str(item.get("name", ""))
            if name:
                known.setdefault(name, "事件")
    return known


def deterministic_findings(corpus: GoldCorpus, relations: Iterable[GoldRelation]) -> list[Finding]:
    """Report structural, endpoint, relation-type, and event-participant defects.

    Args:
        corpus: Gold corpus used to validate endpoint existence and relation types; for example, ``GoldCorpus.load(gold_dir, corpus_id="tcjbf")``.
        relations: Collected ``GoldRelation`` rows; chapter 12 may include ``GoldRelation(chapter=12, source="林弦", target="珂珂", type="ALLY_OF", role="relation")``.

    Returns:

        List of Finding values for deterministic issues; no model calls are made.

    Example:
        findings = deterministic_findings(corpus, collect_relations(corpus))"""
    relations = list(relations)
    findings: list[Finding] = []
    seen: dict[tuple, GoldRelation] = {}

    for relation in relations:
        known = entity_types_through(corpus, relation.chapter)
        subject = {
            "chapter": f"ch.{relation.chapter}",
            "relation": list(relation.triple),
            "role": relation.role,
        }

        for position, name in (("source", relation.source), ("target", relation.target)):
            if not name:
                findings.append(Finding(
                    "empty_endpoint", "error", relation.chapter,
                    f"{position} 为空", subject,
                ))
            elif name not in known:
                findings.append(Finding(
                    "unknown_endpoint", "error", relation.chapter,
                    f"{position} 「{name}」在本章及之前的 gold 实体中不存在（拼写不一致或漏建实体）",
                    subject,
                ))

        if relation.source and relation.source == relation.target:
            findings.append(Finding(
                "self_loop", "error", relation.chapter, "source 与 target 相同", subject,
            ))

        if relation.type not in DIRECTION_CONTRACT:
            findings.append(Finding(
                "unknown_relation_type", "error", relation.chapter,
                f"关系类型「{relation.type}」不在契约表内", subject,
            ))
        else:
            check = validate_relation(
                known.get(relation.source, ""), known.get(relation.target, ""), relation.type,
            )
            if not check.get("valid"):
                findings.append(Finding(
                    "illegal_type_pair", "error", relation.chapter,
                    str(check.get("reason", "")), subject,
                ))
            elif check.get("warning"):
                findings.append(Finding(
                    "atypical_type_pair", "warning", relation.chapter,
                    str(check["warning"]), subject,
                ))

        if relation.type == "RELATED_TO":
            findings.append(Finding(
                "untyped_fallback_relation", "warning", relation.chapter,
                "RELATED_TO 无方向语义，既无法校验方向也无法与具体类型对齐；"
                "gold 应改用具体关系类型，否则抽取端永远拿不到可判定的目标",
                subject,
            ))

        if relation.type in SYMMETRIC and relation.bidirectional is False:
            findings.append(Finding(
                "symmetric_marked_directional", "info", relation.chapter,
                f"{relation.type} 是对称关系，但 bidirectional=false；比较器需按对称处理",
                subject,
            ))

        previous = seen.get(relation.triple)
        if previous is not None:
            findings.append(Finding(
                "duplicate_relation", "warning", relation.chapter,
                f"与 ch.{previous.chapter} 的同一条关系重复", subject,
            ))
        else:
            seen[relation.triple] = relation

        reverse = (relation.target, relation.type, relation.source)
        mirror = seen.get(reverse)
        if mirror is not None and relation.type not in SYMMETRIC:
            findings.append(Finding(
                "reciprocal_conflict", "error", relation.chapter,
                f"与 ch.{mirror.chapter} 的反向同型关系并存，非对称关系不应双向登记",
                subject,
            ))

    findings.extend(_event_findings(corpus))
    return findings


def _event_findings(corpus: GoldCorpus) -> list[Finding]:
    """Audit event participant declarations and participant entity references.

    Args:
        corpus: Gold corpus with chapter event, participant, and relation records; for example, ``GoldCorpus.load(gold_dir, corpus_id="tcjbf")``.

    Returns:

        List of findings for missing, unnamed, unknown, or duplicate participants.

    Example:
        findings = _event_findings(corpus)"""
    findings: list[Finding] = []
    for number in sorted(corpus.chapters):
        known = entity_types_through(corpus, number)
        chapter_gold = corpus.chapter(number)

        # Participants belong inside `new_events`.  A chapter that *also* lists them
        # as PARTICIPATED_IN rows in `new_relations` states the same fact twice, and
        # any scorer that treats the two sections differently will double count it.
        declared = {
            (str(event.get("name", "")), str(person.get("name", "")))
            for event in chapter_gold.new_events
            for person in event.get("participants") or ()
        }
        for item in chapter_gold.new_relations:
            if str(item.get("type", "")) != "PARTICIPATED_IN":
                continue
            pair = (str(item.get("target", "")), str(item.get("source", "")))
            findings.append(Finding(
                "participant_declared_as_relation",
                "warning" if pair in declared else "info",
                number,
                (
                    f"参与者「{pair[1]}」→事件「{pair[0]}」同时出现在 new_events.participants 与 "
                    "new_relations，重复登记"
                    if pair in declared else
                    f"参与者「{pair[1]}」→事件「{pair[0]}」只登记在 new_relations，未进 new_events.participants"
                ),
                {"chapter": f"ch.{number}", "event": pair[0], "participant": pair[1]},
            ))

        for item in chapter_gold.new_events:
            name = str(item.get("name", ""))
            participants = item.get("participants") or ()
            subject = {"chapter": f"ch.{number}", "event": name}
            if not participants:
                findings.append(Finding(
                    "event_without_participants", "warning", number,
                    f"事件「{name}」没有登记参与者，参与者覆盖率无法计分", subject,
                ))
            for participant in participants:
                participant_name = str(participant.get("name", ""))
                if not participant_name:
                    findings.append(Finding(
                        "event_participant_unnamed", "error", number,
                        f"事件「{name}」有匿名参与者", subject,
                    ))
                elif participant_name not in known:
                    findings.append(Finding(
                        "event_participant_unknown", "error", number,
                        f"事件「{name}」的参与者「{participant_name}」不在已知 gold 实体中",
                        subject,
                    ))
    return findings


def _direction_prompt(relations: list[GoldRelation]) -> str:
    """Build an evidence-only prompt for asymmetric relation-direction judgments.

    Args:
        relations: Candidate ``GoldRelation`` records. Each record supplies its
            chapter/index, source/target/type, role, and description.

    Returns:
        Prompt text containing the direction contract, judgment rules, and a JSON row
        for each supplied relation.

    Example:
        ``_direction_prompt([GoldRelation(chapter=1, index=1, source="甲", target="乙", type="PARENT_OF", role="儿子", description="乙是甲的父亲")])`` includes the row ``{"index": 1, "chapter": "ch.1", "source": "甲", "relation": "PARENT_OF", "target": "乙", "role": "儿子", "description": "乙是甲的父亲"}``.
    """
    contract = "\n".join(
        f"- {name}: <source> {phrase} <target>"
        for name, phrase in DIRECTION_CONTRACT.items()
        if name not in SYMMETRIC
    )
    items = []
    for relation in relations:
        items.append(json.dumps({
            "index": relation.index,
            "chapter": f"ch.{relation.chapter}",
            "source": relation.source,
            "relation": relation.type,
            "target": relation.target,
            "role": relation.role,
            "description": relation.description,
        }, ensure_ascii=False))
    return (
        "你在校对一份知识图谱金标准（gold）的关系方向。\n"
        "每条记录都自带一段 description（以及可选 role），那是这条关系的事实依据。\n"
        "请判断：按下面的方向契约解读，(source, relation, target) 的方向是否与它自己的 description 一致。\n\n"
        "# 方向契约（读作：<source> 短语 <target>）\n" + contract + "\n\n"
        "# 判定规则\n"
        "- 只依据该条自己的 description/role，不要引入外部剧情知识。\n"
        "- description 明确指向相反方向 → inverted。\n"
        "- description 支持当前方向 → correct。\n"
        "- description 太含糊、或关系类型本身语义不清（如 RELATED_TO）→ unclear。\n"
        "- 必须为收到的每一个 index 给出判定，一个都不能漏。\n\n"
        "# 待判定记录\n" + "\n".join(items) + "\n\n"
        "调用 report_direction_verdicts 返回结果。"
    )


def audit_directions(relations: list[GoldRelation], *, gateway=None, model=FLASH,
                     max_output_tokens=8192) -> dict[str, Any]:
    """Ask one bounded model pass to judge candidate asymmetric relations.

    Args:
        relations: Gold relation records; symmetric types and types outside the
            direction contract are excluded before the model call.
        gateway: Optional synchronous gateway with ``complete_sync(ModelRequest)``.
            When omitted, the configured ``LLM`` gateway is constructed.
        model: Model identifier attached to the request and returned report.
        max_output_tokens: Completion token cap for the structured verdict request.

    Returns:
        A result mapping. With candidates and a tool call it includes ``status``,
        ``model``, candidate/judged counts, unjudged rows, unexpected indexes,
        ordered verdicts, and usage. Empty candidate sets return
        ``{"status": "skipped", "reason": "no asymmetric relations", "verdicts": []}``
        without calling the gateway. If the response has no verdict tool call, the
        result has ``status="unavailable"``, ``reason`` describing the response
        finish reason, an empty ``verdicts`` list, and ``assistant_content`` truncated
        to its first 2,000 characters.

    Example:
        The fixture in ``test_direction_audit_skips_symmetric_and_maps_verdicts_back``
        supplies ``FRIEND_OF`` plus ``PARENT_OF(甲, 乙, role="儿子", description="乙是甲的父亲")``.
        Its scripted gateway judges index 1 as inverted, producing status ``"ok"``,
        ``candidates == judged == 1``, no unjudged rows, and a verdict for
        ``["甲", "PARENT_OF", "乙"]`` with reason ``"role 写着儿子"``.
    """

    candidates = [
        relation for relation in relations
        if relation.type not in SYMMETRIC and relation.type in DIRECTION_CONTRACT
    ]
    if not candidates:
        return {"status": "skipped", "reason": "no asymmetric relations", "verdicts": []}

    gateway = gateway or LLM(model=model)
    response = gateway.complete_sync(ModelRequest.from_dicts(
        [{"role": "user", "content": _direction_prompt(candidates)}],
        model=model,
        tools=(_VERDICT_TOOL,),
        max_output_tokens=max_output_tokens,
        options={"temperature": 0.0},
    ))
    call = next(
        (item for item in response.message.tool_calls if item.name == "report_direction_verdicts"),
        None,
    )
    if call is None:
        return {
            "status": "unavailable",
            "reason": f"model returned no tool call (finish_reason={response.finish_reason})",
            "verdicts": [],
            "assistant_content": response.message.content[:2000],
        }

    arguments = call.arguments
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {}
    by_index = {relation.index: relation for relation in candidates}
    verdicts, unexpected = [], []
    for item in (arguments or {}).get("verdicts", ()):
        index = item.get("index")
        relation = by_index.get(index if isinstance(index, int) else -1)
        if relation is None:
            unexpected.append(item)
            continue
        verdicts.append({
            "index": relation.index,
            "chapter": f"ch.{relation.chapter}",
            "relation": list(relation.triple),
            "role": relation.role,
            "verdict": str(item.get("verdict", "unclear")),
            "reason": str(item.get("reason", "")),
        })
    judged = {item["index"] for item in verdicts}
    return {
        "status": "ok",
        "model": model,
        "judged": len(verdicts),
        "candidates": len(candidates),
        "unjudged": [
            {"index": relation.index, "chapter": f"ch.{relation.chapter}",
             "relation": list(relation.triple)}
            for relation in candidates if relation.index not in judged
        ],
        "unexpected_indexes": unexpected,
        "verdicts": sorted(verdicts, key=lambda item: item["index"]),
        "usage": response.usage.to_dict() if response.usage else {},
    }


def findings_to_report(corpus_id, version, findings, direction) -> dict[str, Any]:
    """Assemble corpus identity, finding counts, direction results, and action items.

    Args:
        corpus_id: Stable corpus identifier string; e.g. ``corpus_id="tcjbf-gold-v1"``.
        version: Gold corpus version string; e.g. ``version="1"``.
        findings: Iterable of deterministic Finding values; e.g. ``findings=[]``.
        direction: Direction-audit result mapping from ``audit_directions``; include its ``judged``, ``unjudged``, and findings fields.

    Returns:

        JSON-ready report mapping with summary, deterministic findings, direction,
        and action_required sections.

    Example:
        report = findings_to_report("demo", "1", findings, direction)"""
    by_kind: dict[str, int] = {}
    by_severity: dict[str, int] = {}
    for finding in findings:
        by_kind[finding.kind] = by_kind.get(finding.kind, 0) + 1
        by_severity[finding.severity] = by_severity.get(finding.severity, 0) + 1
    inverted = [item for item in direction.get("verdicts", ()) if item["verdict"] == "inverted"]
    unclear = [item for item in direction.get("verdicts", ()) if item["verdict"] == "unclear"]
    return {
        "schema_version": 1,
        "task": "EVAL-002",
        "corpus_id": corpus_id,
        "gold_version": version,
        "summary": {
            "deterministic_findings": len(findings),
            "by_severity": by_severity,
            "by_kind": by_kind,
            "direction_status": direction.get("status"),
            "direction_candidates": direction.get("candidates", 0),
            "direction_inverted": len(inverted),
            "direction_unclear": len(unclear),
        },
        "deterministic": [finding.to_dict() for finding in findings],
        "direction": direction,
        "action_required": {
            "inverted_relations": inverted,
            "unclear_relations": unclear,
            "blocking_errors": [
                finding.to_dict() for finding in findings if finding.severity == "error"
            ],
        },
    }


def audit_gold(manifest, *, gateway=None, model=FLASH, skip_direction=False) -> dict[str, Any]:
    """Run deterministic and optional semantic audits on a validated manifest corpus.

    Args:
        manifest: Validated corpus manifest with the gold directory, corpus ID, and version; for example, ``CorpusManifest.load(Path("evaluation/fixtures/tcjbf30.yaml"))``.
        gateway: Optional synchronous gateway exposing ``complete_sync(ModelRequest)`` for relation-direction judgments.
        model: Model identifier for semantic direction checks; the default is ``"deepseek-v4-flash"``.
        skip_direction: When ``True``, omit all model-based direction judgments and retain only deterministic findings.

    Returns:

        Full report mapping with deterministic and direction sections plus relation_count.

    Example:
        report = audit_gold(manifest, skip_direction=True)"""
    corpus = GoldCorpus.load(
        manifest.gold_dir, corpus_id=manifest.corpus_id, version=manifest.version,
    )
    relations = collect_relations(corpus)
    findings = deterministic_findings(corpus, relations)
    direction = (
        {"status": "skipped", "reason": "skip_direction", "verdicts": []}
        if skip_direction
        else audit_directions(relations, gateway=gateway, model=model)
    )
    report = findings_to_report(manifest.corpus_id, manifest.version, findings, direction)
    report["relation_count"] = len(relations)
    return report


def write_report(report, output_path) -> Path:
    """Write the gold audit report as formatted UTF-8 JSON.

    Args:
        report: JSON-serializable audit payload returned by ``audit_gold``; it contains corpus metadata, deterministic findings, direction results, and status.
        output_path: Destination JSON file, for example ``Path("evaluation/reports/tcjbf-gold-audit.json")``.

    Returns:

        Resolved Path of the written report.

    Example:
        path = write_report(report, "reports/gold-audit.json")"""
    path = Path(output_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8",
    )
    return path
