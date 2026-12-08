"""Focused tests for the browser-only approval projection."""

import json
from types import SimpleNamespace

from main_agent.approval_preview import ToolArgumentPreview
from main_agent.chat_security import SecretRedactor
from web_host.approval_copy import (
    compact_chapter_summary,
    project_approval_prompt,
    project_record,
)
from web_host.events import SessionEvents


BRIEF = """章节写作简报：第 4 章
用户明确要求（宿主核对原话）：保留现场对话，揭示铜钟异常
MainAgent 补充建议/执行安排：从门外的脚步声开始；让角色先观察后行动
已提交章节前提：第 3 章原文：不应展示给作者卡片
未提交草稿：drafts/0004.md（仅作参考）
AI 整理的执行参数（请确认）
视角：第三人称限知
语气：克制、紧张
不要写：全知旁白；解释铜钟原理
目标字数：4000（仅提示；硬检查 1000–6000 非空白字符）
图记忆世界：主世界 W0，可写世界 ['W0']
查阅章节：[1, 2, 3]
查阅设定：['收声规则']
确认仅授权起草；如要改方向，请先 task.cancel 旧任务，再确认新简报。
"""


def test_compact_chapter_summary_keeps_author_choices_only():
    result = compact_chapter_summary(BRIEF)
    assert "准备确认第 4 章" in result
    assert "作者要求：保留现场对话，揭示铜钟异常" in result
    assert "本章重点：从门外的脚步声开始；让角色先观察后行动" in result
    assert "第三人称限知" in result and "克制、紧张" in result
    assert "目标长度：4000" in result
    for forbidden in ("task.cancel", "AI 整理", "drafts/0004", "宿主核对", "硬检查", "W0", "收声规则"):
        assert forbidden not in result


def test_chapter_prompt_hides_scope_and_parameter_preview():
    item = SimpleNamespace(
        identity=SimpleNamespace(capability_id="chapter.draft.start", resource_scope=("novel:n",)),
        risk_summary=BRIEF,
        parameter_preview='{"task_id":"task-secret","brief":"' + BRIEF + '"}',
        inline_effect_choices=(),
    )
    prompt = project_approval_prompt("approval-secret", item)
    assert prompt["label"] == "本章写作计划"
    assert prompt["resource_scope"] == []
    assert prompt["parameter_preview"] == ""
    assert "task.cancel" not in prompt["summary"]
    assert "approval-secret" not in prompt["summary"]


def test_web_record_projection_filters_old_debug_prompt_and_message():
    record = {
        "event": "turn",
        "approval_prompts": [{
            "approval_id": "approval-secret",
            "capability_id": "chapter.draft.start",
            "resource_scope": ["novel:n"],
            "summary": BRIEF,
            "parameter_preview": "task.cancel task-secret",
        }],
        "message": "宿主状态：第 4 章；任务 task-secret；提交状态：running",
    }
    public = project_record(record)
    prompt = public["approval_prompts"][0]
    assert prompt["label"] == "本章写作计划"
    assert prompt["resource_scope"] == []
    assert prompt["parameter_preview"] == ""
    assert "task.cancel" not in prompt["summary"]
    assert public["message"] == ""


def test_author_approval_keeps_content_preview_and_hides_scope():
    item = SimpleNamespace(
        identity=SimpleNamespace(capability_id="memory.project.remember", resource_scope=("workspace:novel/note/style#write",)),
        risk_summary="保存记忆笔记「style」", parameter_preview="限知视角", inline_effect_choices=(),
    )
    prompt = project_approval_prompt("approval-1", item)
    assert prompt["label"] == "保存项目笔记"
    assert prompt["parameter_preview"] == "限知视角"
    assert prompt["resource_scope"] == []
    assert project_record({"approval_prompts": [prompt]})["approval_prompts"] == [prompt]


def test_memory_edit_approval_shows_exact_repair_preview_without_private_evidence():
    capability = "memory.edit.patch.apply"
    preview = ToolArgumentPreview(SecretRedactor.from_environment({"TEST_API_KEY": "fixture-private-value"}))
    arguments = {"evidence_bundle_id": "private-evidence-id", "patch": {
        "patch_id": "internal-patch-id",
        "operations": [{"op": "entity.update", "world_id": "W0", "effective_chapter": 1,
                        "target_uid": "entity-1", "arguments": {"summary": "北岸巡灯人 fixture-private-value"}}],
        "wiki_patches": [{"kind": "foreshadow_update", "item_id": "copper-bell", "set": {"status": "paid"}}],
    }}
    item = SimpleNamespace(
        identity=SimpleNamespace(capability_id=capability, resource_scope=("memory_edit",)),
        risk_summary="Scoped SubAgent Tool call requires exact permission",
        parameter_preview=preview(capability, json.dumps(arguments, ensure_ascii=False)),
        inline_effect_choices=(),
    )
    prompt = project_approval_prompt("approval-1", item)
    assert prompt["label"] == "修订小说记忆"
    assert prompt["resource_scope"] == []
    assert "更新实体 · W0 · 第 1 章 · entity-1" in prompt["parameter_preview"]
    assert "北岸巡灯人" in prompt["parameter_preview"]
    assert "修订伏笔 · copper-bell" in prompt["parameter_preview"]
    assert not any(secret in str(prompt) for secret in (
        "fixture-private-value", "private-evidence-id", "internal-patch-id", "Scoped SubAgent",
    ))
    assert project_record({"approval_prompts": [prompt]})["approval_prompts"] == [prompt]


def test_inline_effect_copy_includes_only_the_action_and_verification_facts():
    item = SimpleNamespace(
        identity=SimpleNamespace(capability_id="workspace.write", resource_scope=("internal",)),
        risk_summary="raw diagnostic", parameter_preview="raw arguments",
        inline_effect_choices=("confirm_effect", "confirm_no_effect", "effect_unknown"),
    )
    prompt = project_approval_prompt("approval-1", item, description={
        "title": "核对草稿写入", "target": {"file": "drafts/0005.md", "tool_call_id": "hidden-id"},
        "known": ["已记录写入请求。"], "unknown": ["尚未确认文件内容。"], "run_id": "hidden-run",
    })
    assert prompt["description"] == {"title": "核对草稿写入", "target": "drafts/0005.md",
                                     "known": "已记录写入请求。", "unknown": "尚未确认文件内容。"}
    assert prompt["parameter_preview"] == ""
    assert prompt["resource_scope"] == []
    assert "raw diagnostic" not in str(prompt)


def test_web_record_keeps_pause_notice_and_requires_finalized_commit_for_completion():
    notice = "已暂停，请在对账卡片核对当前可决策的副作用。"
    host = "宿主状态：第 4 章；任务 task-secret；阶段 completed；"
    assert project_record({"message": f"{notice}\n{host}phase=TEXT_COMMITTED"})["message"] == notice
    assert project_record({"message": f"{host}phase=FINALIZED"})["message"] == "第 4 章已完成入库。"
    assert project_record({"message": "这里讨论 [style] 与 [continuity]。"})["message"] == "这里讨论 [style] 与 [continuity]。"


def test_session_events_projects_history_without_changing_transcript(tmp_path):
    path = tmp_path / "transcript.jsonl"
    raw = {
        "session": "s",
        "event": "turn",
        "approval_prompts": [{
            "approval_id": "approval-secret",
            "capability_id": "chapter.draft.start",
            "resource_scope": ["novel:n"],
            "summary": BRIEF,
            "parameter_preview": "task.cancel task-secret",
        }],
        "message": "宿主状态：第 4 章；任务 task-secret；提交状态：running",
    }
    path.write_text(__import__("json").dumps(raw, ensure_ascii=False) + "\n", encoding="utf-8")
    events = SessionEvents(path, "s", SecretRedactor())
    history = events.history()
    assert history[0]["record"]["approval_prompts"][0]["parameter_preview"] == ""
    assert "task.cancel" not in __import__("json").dumps(history, ensure_ascii=False)
    # The append-only source remains the control-plane record.
    assert "task.cancel" in path.read_text(encoding="utf-8")
