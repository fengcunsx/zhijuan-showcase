"""Author-facing projections for durable approval records.

The durable approval object intentionally keeps the complete risk summary and
parameter preview.  Those values are useful to the control plane and the
terminal, but they are not a suitable browser contract: a chapter brief also
contains executor instructions, recovery commands and implementation IDs.  The
functions in this module project those records at the Web boundary only.  They
never change approval state or the persisted transcript.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from web_host.recovery_copy import project_effects, project_run_description


_CHAPTER_START = "chapter.draft.start"
_MEMORY_EDIT = "memory.edit.patch.apply"

# Keep these labels at the presentation boundary.  The capability ID remains in
# the private API value used to decide an approval, but it is not useful copy to
# show an author.
_CAPABILITY_LABELS = {
    _CHAPTER_START: "本章写作计划",
    "chapter.draft.restart": "本章修改计划",
    "task.accept": "候选结果审阅",
    "task.request_approval": "任务审批",
    "workspace.author.edit": "修改作者文档",
    "memory.project.remember": "保存项目笔记",
    _MEMORY_EDIT: "修订小说记忆",
}

_INTERNAL_MARKERS = (
    "task.cancel", "task.create", "agent.spawn", "agent.reply", "/resume",
    "/approve", "/reject", "/effects", "/effect", "candidate_digest",
    "candidate_identity", "input_revision", "output_payload", "resource_scope",
    "硬检查", "软检查", "业务入库预算", "提交状态", "宿主状态",
)
_CHAPTER_HOST_BLOCK = re.compile(r"(?m)^宿主状态：第\s*(\d+)\s*章；任务\s+\S")


def capability_label(capability_id: str) -> str:
    """Return a stable human label without changing the authorization ID."""
    return _CAPABILITY_LABELS.get(capability_id, "需要确认的操作")


def _compact_text(value: Any, *, limit: int = 420) -> str:
    """Collapse a brief field and remove control-plane commands/identities."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    # A user quotation may contain one of these strings accidentally.  Do not
    # let it turn an author card into a command manual or expose an ID suffix.
    for marker in _INTERNAL_MARKERS:
        position = text.lower().find(marker.lower())
        if position >= 0:
            text = text[:position].rstrip(" ;；,，")
    text = re.sub(r"\b(?:task|run|attempt|candidate|approval)[-_][A-Za-z0-9-]+\b", "", text,
                  flags=re.IGNORECASE)
    text = re.sub(r"\s{2,}", " ", text).strip(" ;；")
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text


def _field(summary: str, label: str) -> str:
    """Read one known ChapterBrief line; unknown lines are never copied."""
    match = re.search(rf"(?m)^\s*{re.escape(label)}\s*：?\s*(.+?)\s*$", summary)
    return _compact_text(match.group(1)) if match else ""


def compact_chapter_summary(summary: str) -> str:
    """Project a ChapterBrief into short author decisions.

    Only fields that describe the requested story are retained.  In particular,
    source paths, graph read lists, task instructions, approval commands,
    executor state, check evidence and raw IDs are deliberately omitted.
    """
    raw = str(summary or "")
    heading = re.search(r"(?m)^\s*章节写作简报\s*：?\s*(.+?)\s*$", raw)
    chapter = _compact_text(heading.group(1), limit=120) if heading else ""
    if not chapter:
        chapter = "本章"

    lines = [f"准备确认{chapter}"]
    requirements = _field(raw, "用户明确要求（宿主核对原话）")
    if requirements and "无独立原话" not in requirements:
        lines.append(f"作者要求：{requirements}")

    # The old field combines beats and model suggestions.  It is still useful
    # as a compact story brief, but its internal label must not leak to the UI.
    beats = _field(raw, "MainAgent 补充建议/执行安排")
    if beats:
        lines.append(f"本章重点：{beats}")

    pov = _field(raw, "视角")
    tone = _field(raw, "语气")
    if pov or tone:
        lines.append("写法：" + "；".join(part for part in (f"视角 {pov}" if pov else "",
                                                       f"语气 {tone}" if tone else "") if part))
    avoid = _field(raw, "不要写")
    if avoid and avoid != "（无）":
        lines.append(f"避免：{avoid}")
    target = _field(raw, "目标字数")
    if target:
        # Keep only the author-facing target, not the hard-check bounds.
        target = target.split("（", 1)[0].strip()
        lines.append(f"目标长度：{target}")
    return "\n".join(lines)


def project_approval_prompt(approval_id: str, item: Any, *,
                            description: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build the browser approval shape while retaining the private ID for POSTs."""
    identity = getattr(item, "identity", None)
    capability_id = str(getattr(identity, "capability_id", ""))
    chapter = capability_id == _CHAPTER_START
    summary = getattr(item, "risk_summary", "")
    inline_choices = getattr(item, "inline_effect_choices", ())
    if inline_choices:
        resource_scope = []
        public_summary = "请核对这项操作的实际结果。"
        parameter_preview = ""
    elif chapter:
        resource_scope: list[str] = []
        public_summary = compact_chapter_summary(summary)
        parameter_preview = ""
    else:
        resource_scope = _approval_resources(capability_id, getattr(identity, "resource_scope", ()))
        public_summary = _permission_summary(capability_id, summary)
        parameter_preview = str(getattr(item, "parameter_preview", "") or "")
    return {
        "approval_id": approval_id,
        "capability_id": capability_id,
        "label": capability_label(capability_id),
        "resource_scope": resource_scope,
        "summary": public_summary,
        "parameter_preview": parameter_preview,
        "inline_effect_choices": inline_choices,
        **({"description": project_run_description(description)} if inline_choices and description else {}),
    }


def project_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a Web-only record projection, preserving ordinary records exactly."""
    result = dict(record)
    prompts = result.get("approval_prompts")
    if isinstance(prompts, list):
        result["approval_prompts"] = [project_prompt_dict(prompt) for prompt in prompts]
    if isinstance(result.get("effects"), Mapping):
        result["effects"] = project_effects(result["effects"])
    if result.get("event") == "effects":
        result.update(project_effects(result))
    if isinstance(result.get("message"), str):
        result["message"] = public_message(result["message"])
    return result


def project_prompt_dict(prompt: Mapping[str, Any]) -> dict[str, Any]:
    """Project a serialized prompt, including records written by older hosts."""
    capability_id = str(prompt.get("capability_id", ""))
    chapter = capability_id == _CHAPTER_START
    result = dict(prompt)
    result["label"] = capability_label(capability_id)
    if prompt.get("inline_effect_choices"):
        result["summary"] = "请核对这项操作的实际结果。"
        result["resource_scope"] = []
        result["parameter_preview"] = ""
    elif chapter:
        result["summary"] = compact_chapter_summary(str(prompt.get("summary", "")))
        result["resource_scope"] = []
        result["parameter_preview"] = ""
    else:
        result["resource_scope"] = _approval_resources(capability_id, prompt.get("resource_scope", ()))
        result["summary"] = _permission_summary(capability_id, prompt.get("summary", ""))
        result["parameter_preview"] = str(prompt.get("parameter_preview", "") or "")
    return result


def _approval_resources(capability_id: str, scope) -> list[str]:
    if capability_id in {"workspace.author.edit", "memory.project.remember", _MEMORY_EDIT}:
        return []
    return list(scope or ())


def _permission_summary(capability_id: str, summary: Any) -> str:
    """Describe an exact repair with the details shown in its parameter preview."""
    if capability_id == _MEMORY_EDIT:
        return "请确认本次记忆修订。"
    return str(summary or "")


def public_message(message: str) -> str:
    """Remove an appended chapter host report while preserving the action notice.

    Only the host's report heading marks the boundary. Model findings and task
    state inside it do not determine whether the browser can offer a review.
    """
    if 'Run recovery could not verify prior tool effects.' in message:
        return '宿主尚未核实上一次操作的效果。请查看当前恢复状态和可用的对账。'
    block = _CHAPTER_HOST_BLOCK.search(message)
    if block is None:
        return message
    notice = message[:block.start()].rstrip()
    if re.search(r"\bphase=FINALIZED\b", message[block.end():]):
        completion = f"第 {block.group(1)} 章已完成入库。"
        return f"{notice}\n\n{completion}" if notice else completion
    return notice
