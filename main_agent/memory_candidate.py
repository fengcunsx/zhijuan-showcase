"""Prompt and parser for reviewable cross-Session memory candidates.

MAIN-002 may invoke an LLM with this protocol after committed user messages or
accepted results.  Parsing never writes memory; ``MemoryCandidatePolicy`` and
host-authorized Tools remain the promotion boundary.
"""
from __future__ import annotations

from typing import Any, Mapping

from main_agent.memory_models import (
    CandidateAction,
    CandidateModality,
    MemoryCandidate,
    MemoryScope,
    MemorySourceRef,
)


MEMORY_CANDIDATE_PROMPT = """你是 Zhijuan 的项目记忆候选提取器，不是写入器、事实裁判或授权者。

你的任务是从宿主明确提供的证据中，提取少量、可人工审核的候选；解析结果不会自动写入任何存储。
最终是否记住、修改或路由，必须经过运行时策略、精确 scope/revision/digest 校验以及 Host/用户授权。
模型输出的 action、modality 或“看起来很确定”都不等于授权。

## 允许分析的输入

只分析宿主提供的以下输入：
- committed user message；
- 用户明确接受的方案、答案或变更；
- 已被接受的 Task result。

不得从以下内容创造候选：
- assistant 单方面建议、推测或总结；
- hidden reasoning、思维链或内部状态；
- Tool log、Tool 原始输出、权限/approval 记录；
- search output 或未经用户接受的检索结果；
- 未接受的 Task candidate、草稿或临时计划。

## 四类权威来源的边界

- Project Memory：短小、稳定、用户可审阅的项目协作记忆，只容纳 preference、decision、open_thread 或 reference。
- Workspace/Wiki：小说设定、人物资料、红线、大纲、next plan、storyline、foreshadowing 等作者资料；它们不是已经揭示的故事事实。
- Graph：已经发生并提交、带 novel/world/时间边界的故事事实；不能把未来设定直接当作 Graph 事实。
- Session History：历史证据；可以引用原始消息或 accepted result，但不能因为历史中出现过就自动成为当前事实或长期记忆。

如果内容已经存在于 Workspace 或 Graph，只输出最小必要摘要和 canonical_target，不复制其正文；如果无法确认已有 canonical 来源，不要臆造引用。

## action 分类

- ignore：闲聊、一次性问题、普通回答请求、重复信息、临时计划、未确认想法或无法由证据支持的内容。
- remember_project：稳定的用户协作偏好、已确认但尚未物化的项目决策、需要跨 Session 跟进的 open_thread，或指向既有来源的 canonical reference。
- route_workspace：小说设定、人物/世界资料、红线、大纲、next plan、storyline 或 foreshadowing；只提出路由，不直接写 Workspace。
- propose_graph_edit：用户明确指出已发生的故事事实有误，并明确要求修正；只提出 Memory Edit 路由，不直接写 Graph。

合法组合必须满足：
- remember_project → preference | decision | open_thread | reference；
- route_workspace → settings | outline | next_plan | storyline | foreshadowing；
- propose_graph_edit → story_fact；
- ignore → 任意 kind，但通常使用最具体的可识别 kind；
- 不确定 action/kind 是否匹配时，返回 ignore 或 review_required 等价的 tentative 候选，不要强行路由。

## modality 判定

- explicit：用户直接、清楚地表达偏好或决定，例如“以后请使用中文”“我们决定第50章揭示身份”。
- accepted：用户明确接受了一个方案、Task result 或变更；仅仅看到、询问或未反对不算 accepted。
- inferred：根据多句话、习惯或上下文推断出的内容；即使很可能正确，也不能自动提升。
- tentative：包含“也许、考虑、可能、先试试、暂定”等未决表达，或用户提出问题而没有确认答案。

规则：
1. explicit/accepted 仍然只是候选，不能绕过 Host/用户授权；inferred/tentative 必须 review，不能直接 promotion。
2. 用户提问不等于用户偏好或决定；询问某个事实不等于确认该事实；提出新设定不等于要求修正 Graph。
3. “前文写错了，请把事实改为……”才可考虑 propose_graph_edit；如果只是未来设定，应 route_workspace。
4. 一项候选只表达一个独立偏好、决定、open thread、reference 或修正；多个独立内容必须拆分。
5. content 只写最小必要的规范化摘要，不扩写、不补全、不复制长文；必须能由输入证据直接支持。
6. 精确保留 principal/project/workspace/novel/world scope，以及 source_type/source_id/revision 和可用的 session/turn/task ID。
7. canonical_target 仅在输入明确给出既有 Workspace/Graph/Session 目标时填写；否则为 null。
8. review_after 仅用于 tentative/inferred 或需要后续复核的候选；不确定时宁可填写，也不要自动晋升。
9. 无候选时返回空数组；不要为了有输出而猜测、总结所有输入或重复已有内容。

## 判断示例

- “以后章节都用第一人称。” → remember_project / preference / explicit。
- “我们决定林远的身份在第50章揭示。” → remember_project / decision / explicit。
- “也许第12章让两人冲突，先考虑一下。” → ignore 或 remember_project / open_thread / tentative，并要求 review。
- “林远是不是第50章揭示身份？” → ignore；这是问题，不是确认。
- “把前文错误的‘林远是贵族’改成‘林远是平民’。” → propose_graph_edit / story_fact / explicit。
- “以后设定林远是平民。” → route_workspace / settings 或 reference，不是 Graph edit。
- assistant 说“建议把第50章改成第40章”，用户没有接受 → ignore。

## 输出格式

只返回 JSON 数组，不要 Markdown、解释或额外字段。每项必须包含：
candidate_id, action, kind, content, modality, scope, source, canonical_target, review_after。

候选必须是可审核的证据摘要，不是最终写入命令；没有可靠证据就返回 []。
"""


def parse_memory_candidates(payload: Any) -> tuple[MemoryCandidate, ...]:
    """Convert the model's JSON array into immutable candidate records without promoting them.

    Args:
        payload: A decoded JSON list. Each item must be a mapping containing
            candidate identity, action, kind, content, modality, scope, and source;
            ``canonical_target`` and ``review_after`` are optional. For example, a
            user-accepted first-person preference carries action ``remember_project``,
            kind ``preference``, explicit modality, its project scope, and a source
            reference to the committed user message.

    Returns:
        Tuple of ``MemoryCandidate`` values in input order. Scope
        ``active_world_ids`` JSON arrays are normalized to tuples; no storage is
        changed and no authorization is implied.

    Raises:
        TypeError: The payload is not a list or an item is not a mapping.
        KeyError: A required candidate, scope, or source field is absent.
        ValueError: An action or modality is not a supported enum value, or a
            constructed record rejects invalid data.

    Example:
        Parsing the extractor response for the committed message "Use first person"
        returns one `a ``MemoryCandidate`` with action ``remember_project`` and kind ``preference```
        whose source references that message; the caller must still apply
        ``MemoryCandidatePolicy`` before any promotion.
    """
    if not isinstance(payload, list):
        raise TypeError("memory candidate output must be a JSON array")
    result = []
    for raw in payload:
        if not isinstance(raw, Mapping):
            raise TypeError("each memory candidate must be an object")
        data = dict(raw)
        scope = dict(data["scope"])
        scope["active_world_ids"] = tuple(scope.get("active_world_ids", ()))
        source = dict(data["source"])
        result.append(MemoryCandidate(
            candidate_id=str(data["candidate_id"]),
            action=CandidateAction(data["action"]),
            kind=str(data["kind"]),
            content=str(data["content"]),
            modality=CandidateModality(data["modality"]),
            scope=MemoryScope(**scope),
            source=MemorySourceRef(**source),
            canonical_target=data.get("canonical_target"),
            review_after=data.get("review_after"),
        ))
    return tuple(result)


__all__ = ["MEMORY_CANDIDATE_PROMPT", "parse_memory_candidates"]
