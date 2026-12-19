"""Host-owned chapter intent and deterministic candidate contract (ADR-0031)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any, Mapping

from agent.execution import ExecutionPolicyError
from main_agent.acceptance import AcceptanceSpec, CandidateEnvelope


WORKSPACE_READS = frozenset({
    "workspace.chapter.read", "workspace.context.read", "workspace.settings.read", "workspace.outline.read",
    "workspace.summary.read", "workspace.storyline.read", "workspace.foreshadowing.read",
    "workspace.next_plan.read",
})
GRAPH_READS = frozenset({
    "memory.graph.worlds.list", "memory.graph.search", "memory.graph.recall", "memory.graph.window",
    "memory.graph.explore", "memory.graph.edge.get",
    "memory.graph.property.list", "memory.graph.property.history",
    "memory.graph.trace",
})
# Selected from the registered production catalog at composition; never from model input.
FILE_READS = frozenset({"fs.read", "fs.list", "fs.glob", "fs.metadata"})
PROJECT_READS = frozenset({"memory.project.read", "memory.project.topic.read"})
DRAFT_READS = FILE_READS | WORKSPACE_READS | GRAPH_READS | PROJECT_READS


@dataclass(frozen=True)
class ChapterPremise:
    """A premise quoted from a committed chapter, verified by the host."""

    chapter: int
    quote: str


@dataclass(frozen=True)
class DraftReference:
    """An uncommitted draft explicitly requested in an actual user quotation."""

    path: str
    user_quote: str


@dataclass(frozen=True)
class ChapterBrief:
    """Validated intent, with source references rather than copied graph facts.

    Target length counts non-whitespace characters. The host derives the default
    from previous chapters when target_chars is absent. Lists and strings are
    bounded so the complete brief fits in the human confirmation surface.
    """

    chapter: int
    beats: tuple[str, ...]
    point_of_view: str
    tone: str
    avoid: tuple[str, ...]
    target_chars: int
    consult_chapters: tuple[int, ...]
    consult_settings: tuple[str, ...]
    consult_characters: tuple[str, ...]
    user_requirements: tuple[str, ...] = ()
    suggestions: tuple[str, ...] = ()
    premises: tuple[ChapterPremise, ...] = ()
    draft_references: tuple[DraftReference, ...] = ()
    primary_world_id: str = "W0"
    active_world_ids: tuple[str, ...] = ("W0",)
    at_least_chars: int | None = None
    at_most_chars: int | None = None

    def bounds(self, minimum: int, maximum: int) -> tuple[int, int]:
        """Intersect explicit author limits with the novel policy before asking for approval."""
        low = max(minimum, self.at_least_chars or minimum)
        high = min(maximum, self.at_most_chars or maximum)
        if not low <= self.target_chars <= high:
            raise ExecutionPolicyError("chapter_length_conflict",
                f"小说允许 {minimum}–{maximum} 字，作者目标 {self.target_chars} 字，"
                f"明确下限 {self.at_least_chars or '未指定'}，上限 {self.at_most_chars or '未指定'}。"
                "请作者决定调整目标或小说设置，不能自行更改后重试。")
        return low, high

    @classmethod
    def parse(cls, chapter: int, instructions: Mapping[str, Any], default_chars: int) -> ChapterBrief:
        """Validate model intent without accepting policy or capability overrides.

        Args:
            chapter: Positive chapter number, separately bound by the tool.
            instructions: Only the intent fields defined by the tool schema.
            default_chars: Host measurement used when target_chars is omitted.

        Returns:
            Immutable brief safe to render in full before requesting confirmation.

        Raises:
            ExecutionPolicyError: An unknown field, type, or bound is invalid;
                the diagnostic names the permitted shape without echoing values.
        """
        allowed = set(cls.__dataclass_fields__) - {"chapter"}
        if type(chapter) is not int or not 1 <= chapter <= 99999:
            raise ExecutionPolicyError("invalid_chapter_brief", "chapter must be an integer from 1 to 99999")
        if not isinstance(instructions, Mapping) or set(instructions) - allowed:
            raise ExecutionPolicyError("invalid_chapter_brief", "instructions accepts only beats, point_of_view, tone, avoid, target_chars, at_least_chars, at_most_chars, consult_chapters, consult_settings, consult_characters and world scope; acceptance and capabilities are host-owned")
        def text(key: str) -> str:
            value = instructions.get(key)
            if not isinstance(value, str) or not value.strip() or len(value) > 240:
                raise ExecutionPolicyError("invalid_chapter_brief", f"{key} must be nonblank text of at most 240 characters")
            return value
        def items(key: str, required: bool = False) -> tuple[str, ...]:
            value = instructions.get(key, [])
            if (not isinstance(value, (list, tuple)) or len(value) > 8
                    or (required and not value)
                    or any(not isinstance(v, str) or not v.strip() or len(v) > 240 for v in value)):
                raise ExecutionPolicyError("invalid_chapter_brief", f"{key} must contain {'1 to 8' if required else '0 to 8'} nonblank strings, each at most 240 characters")
            return tuple(value)
        lower, upper = (instructions.get(key) for key in ("at_least_chars", "at_most_chars"))
        for limit in (lower, upper):
            if limit is not None and (type(limit) is not int or not 200 <= limit <= 20000):
                raise ExecutionPolicyError("invalid_chapter_brief", "明确字数边界必须为 200–20000 的整数。")
        target = instructions.get("target_chars", max(lower or 200, min(default_chars, upper or 20000)))
        if type(target) is not int or not 200 <= target <= 20000:
            raise ExecutionPolicyError("invalid_chapter_brief", "target_chars must be an integer from 200 to 20000 (non-whitespace characters)")
        chapters = instructions.get("consult_chapters", list(range(max(1, chapter - 3), chapter)))
        if (not isinstance(chapters, (list, tuple)) or len(chapters) > 8
                or any(type(v) is not int or not 1 <= v < chapter for v in chapters)):
            raise ExecutionPolicyError("invalid_chapter_brief", "consult_chapters must contain at most 8 positive chapter numbers before the target chapter")
        primary, worlds = _parse_world_scope(instructions)
        return cls(chapter, items("beats", True), text("point_of_view"), text("tone"),
                   items("avoid"), target, tuple(chapters), items("consult_settings"), items("consult_characters"),
                   items("user_requirements"), items("suggestions"),
                   _source_items(instructions.get("premises", []), ChapterPremise),
                   _source_items(instructions.get("draft_references", []), DraftReference), primary, worlds, lower, upper)

    def to_dict(self) -> dict[str, Any]:
        """Return intent only; no acceptance policy is model writable."""
        result = {k: v for k, v in asdict(self).items() if v is not None}
        if self.active_world_ids == ("W0",):
            result.pop("primary_world_id")
            result.pop("active_world_ids")
        return result

    def render(self, max_chars: int = 6000, min_chars: int = 1000) -> str:
        """Render every confirmed field, including explicit length-check bounds."""
        min_chars, max_chars = self.bounds(min_chars, max_chars)
        return (f"章节写作简报：第 {self.chapter} 章\n"
                f"用户明确要求（宿主核对原话）：{'；'.join(self.user_requirements) or '（无独立原话归因，请核对附件）'}\n"
                f"MainAgent 补充建议/执行安排：{'；'.join((*self.beats, *self.suggestions))}\n"
                + "已提交章节前提：" + ("；".join(f"第 {item.chapter} 章原文：{item.quote}" for item in self.premises) or "不复制事实；executor 查阅已提交章节") + "\n"
                + "查图时注意认知状态，claimed 是角色说法，inferred 是推断。有疑问时按章节读正文核对。\n"
                + "未提交草稿：" + ("；".join(f"{item.path}（未提交草稿，仅作参考；用户原话：{item.user_quote}）" for item in self.draft_references) or "不参考，不能作为已发生的剧情") + "\n"
                + f"AI 整理的执行参数（请确认）\n视角：{self.point_of_view}\n语气：{self.tone}\n"
                f"不要写：{'；'.join(self.avoid) or '（无）'}\n目标字数：{self.target_chars}（参考目标，硬检查 {min_chars}–{max_chars} 非空白字符，含标点）\n"
                f"图记忆世界：主世界 {self.primary_world_id}，可写世界 {list(self.active_world_ids)}\n"
                f"查阅章节：{list(self.consult_chapters)}\n查阅设定：{list(self.consult_settings)}\n"
                f"查阅人物：{list(self.consult_characters)}（人物设定使用 workspace.settings.read，"
                "settings_categories 传 characters/<stable-id>；不要把人物 Wiki 设定当作已揭示 Graph 事实。）\n"
                "确认仅授权起草；候选正文仍须用户审批。修改时请拒绝并附意见，宿主会在同一任务自动修改，无需再确认简报；如要改方向，请先 task.cancel 旧任务，再确认新简报。")


def require_registered_worlds(active, worlds) -> None:
    """Reject unregistered chapter worlds while allowing W0 to bootstrap.

    Args:
        active: Local world IDs selected in the chapter request.
        worlds: Rows returned by the novel-scoped world reader.

    Raises:
        ExecutionPolicyError: An active non-default world is absent.
    """
    registered = {row["world_id"] for row in worlds}
    missing = sorted(set(active) - registered - {"W0"})
    if missing:
        raise ExecutionPolicyError("chapter_world_not_registered", f"小说没有注册这些世界：{', '.join(missing)}")


def _parse_world_scope(instructions) -> tuple[str, tuple[str, ...]]:
    from graphMemory.scope import NovelWorldScope

    primary = instructions.get("primary_world_id", "W0")
    ids = instructions.get("active_world_ids", [primary])
    if not isinstance(ids, (list, tuple)) or not 1 <= len(ids) <= 8:
        raise ExecutionPolicyError("invalid_chapter_worlds", "Choose 1 to 8 world IDs from list_worlds and include the primary world")
    try:
        if any(not isinstance(value, str) or len(value) > 80 for value in (primary, *ids)):
            raise ValueError("world ID must be a string of at most 80 characters")
        scope = NovelWorldScope("chapter-scope", primary, tuple(ids))
    except ValueError as error:
        raise ExecutionPolicyError("invalid_chapter_worlds", str(error)) from error
    return scope.primary_world_id, scope.active_world_ids


def _source_items(values, kind):
    if not isinstance(values, (tuple, list)) or len(values) > 8:
        raise ExecutionPolicyError("invalid_chapter_brief", "premises/draft_references must contain at most 8 source objects")
    result = []
    for value in values:
        if not isinstance(value, Mapping) or set(value) != set(kind.__dataclass_fields__):
            raise ExecutionPolicyError("invalid_chapter_brief", "premises requires {chapter, quote}; draft_references requires {path, user_quote}; no extra fields")
        string_keys = ("quote",) if kind is ChapterPremise else ("path", "user_quote")
        if any(not isinstance(value[key], str) or not value[key].strip() or len(value[key]) > 240 for key in string_keys):
            raise ExecutionPolicyError("invalid_chapter_brief", "Source quotations and paths must be nonblank strings of at most 240 characters")
        if kind is ChapterPremise and (type(value["chapter"]) is not int or value["chapter"] < 1):
            raise ExecutionPolicyError("invalid_chapter_brief", "premises.chapter must be a positive committed chapter number")
        result.append(kind(**value))
    return tuple(result)


def draft_spec(brief: ChapterBrief, max_chars: int = 6000, min_chars: int = 1000) -> AcceptanceSpec:
    """Create a fresh host contract; no model policy participates in its digest."""
    min_chars, max_chars = brief.bounds(min_chars, max_chars)
    return AcceptanceSpec(
        required_outputs=("payload",),
        required_checks=({"check_id": "chapter.draft.hard", "mandatory": True,
                          "chapter": brief.chapter, "target_chars": brief.target_chars, "min_chars": min_chars,
                          "max_chars": max_chars},
                         {"check_id": "chapter.draft.soft", "mandatory": False}),
        semantic_criteria=("Respect the confirmed beats, point of view, tone and exclusions; facts must come from source reads.",),
        forbidden_changes=("No canonical chapter, graph, outline or project-memory writes.",),
        user_approval_required=True, max_revisions=3, max_attempts=4, failure_policy="pause",
    )


def chapter_payload(candidate: CandidateEnvelope) -> Mapping[str, Any]:
    """Extract the executor submission payload, treating malformed output as empty."""
    value = candidate.result.get("payload", {})
    return value if isinstance(value, Mapping) else {}


def chapter_heading(chapter: int, title: str) -> str:
    """Render an existing chapter label once without changing candidate identity.

    Incorrect chapter numbers remain a hard-check finding. A correct model title
    may contain its label; adding another prefix would make the projection wrong.
    """
    return "# " + (title.strip() if re.match(r"^第\s*[\d零〇一二两三四五六七八九十百千万]+\s*章", title.strip())
                   else f"第 {chapter} 章 {title.strip()}")


def hard_check(candidate: CandidateEnvelope, definition: Mapping[str, Any]) -> dict[str, Any]:
    """Check actual prose, never the executor's claimed checks or self-assessment.

    Args:
        candidate: Exact digest-bound submitted candidate.
        definition: Host-only chapter number and configured length range.

    Returns:
        Mandatory check outcome plus actionable findings, without echoing prose.
        A failed check cannot be overridden by a semantic accept verdict.
    """
    payload = chapter_payload(candidate)
    findings = _required_fields(payload)
    count = _prose_checks(payload, definition, findings)
    _title_checks(payload, definition, findings)
    target = definition.get("target_chars")
    metrics = {"target_chars": target, "deviation_ratio": round((count - target) / target, 6),
               "min_chars": definition["min_chars"], "max_chars": definition["max_chars"]} if target else {}
    return {"passed": not findings, "findings": findings, "text_chars": count, **metrics}


def _required_fields(payload: Mapping[str, Any]) -> list[str]:
    findings: list[str] = []
    for key in ("text", "title", "summary", "next_plan"):
        if not isinstance(payload.get(key), str) or not payload[key].strip():
            findings.append(f"Provide nonblank {key} in payload.")
    return findings


def chapter_char_count(text: str) -> int:
    """Count chapter length the way serial-fiction platforms display it.

    Args:
        text: Chapter prose.

    Returns:
        Number of characters other than whitespace and line breaks; punctuation
        counts. Hard checks and the soft-check prompt share this one measure.

    Example:
        ``chapter_char_count("雨停了。\\n她走了。")`` returns ``8``.
    """
    return len(re.sub(r"\s", "", text))


def _prose_checks(payload: Mapping[str, Any], definition: Mapping[str, Any], findings: list[str]) -> int:
    text = payload.get("text", "")
    text = text if isinstance(text, str) else ""
    count = chapter_char_count(text)
    if not int(definition["min_chars"]) <= count <= int(definition["max_chars"]):
        findings.append(f"Write {definition['min_chars']}–{definition['max_chars']} non-whitespace characters; actual {count}.")
    if type(payload.get("chapter")) is not int or payload.get("chapter") != definition["chapter"]:
        findings.append(f"Set payload.chapter to {definition['chapter']}.")
    if re.search(r"作为\s*(?:AI|人工智能)|as an ai|```|<tool|tool_call|tool\.invoke|subagent\.submit|\bTODO\b|\bTBD\b|待补充|此处省略|\[占位", text, re.I):
        findings.append("Remove AI meta-text, tool syntax and unfinished placeholders from prose.")
    if re.search(r"(?m)^\s*(?:#{1,6}\s|[-*+]\s|\d+\.\s|>\s|\|.*\|\s*$)|`|\*[^*\n]+\*|\*\*|!\[|\]\(|</?\w+[^>]*>", text):
        findings.append("Return plain prose without Markdown, HTML or tool artifacts; title is a separate field.")
    return count


def _title_checks(payload: Mapping[str, Any], definition: Mapping[str, Any], findings: list[str]) -> None:
    title = payload.get("title", "")
    if isinstance(title, str):
        numbered = re.search(r"第\s*([\d零〇一二两三四五六七八九十百千万]+)\s*章", title)
        if numbered and _chapter_label_number(numbered[1]) != definition["chapter"]:
            findings.append("Remove the incorrect chapter number from title or use the target chapter number.")


def _chapter_label_number(label: str) -> int:
    if label.isdecimal():
        return int(label)
    digits = dict(zip("零〇一二两三四五六七八九", (0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9)))
    units = {"十": 10, "百": 100, "千": 1000, "万": 10000}
    if not any(char in units for char in label):
        return int("".join(str(digits[char] if char in digits else int(char)) for char in label))
    total = section = number = 0
    for char in label:
        if char in digits or char.isdecimal():
            number = digits[char] if char in digits else int(char)
        elif char == "万":
            total += (section + number or 1) * units[char]
            section = number = 0
        else:
            section += (number or 1) * units[char]
            number = 0
    return total + section + number
