"""Named terminal records, one transcript serializer, and human-readable rendering."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, TypeAlias

from durable_control.caller.decisions import DecidableObligation
from durable_control.model.human_decision import DecisionResult, HumanAnswer
from main_agent.memory_reference import MemoryReference
from main_agent.turn_result import TurnResult


@dataclass(frozen=True)
class ErrorInfo:
    """Diagnostic details; sinks must redact message before writing or displaying."""

    error_type: str
    message: str
    code: str | None = None
    status_code: int | None = None
    provider: str | None = None

    @classmethod
    def from_exception(cls, error: Exception) -> "ErrorInfo":
        """Preserve exception detail and optional provider metadata for diagnosis.

        Args:
            error: Operation failure, which may still contain credential values.

        Returns:
            Structured diagnostic for the journal's mandatory redaction boundary.
        """
        return cls(type(error).__name__, str(error), getattr(error, "code", None),
                   getattr(error, "status_code", None), getattr(error, "provider", None))


@dataclass(frozen=True)
class ApprovalPrompt:
    approval_id: str
    capability_id: str
    resource_scope: tuple[str, ...]
    summary: str
    parameter_preview: str = ""
    inline_effect_choices: tuple[str, ...] = ()


@dataclass(frozen=True)
class ApprovalDecision:
    approval_id: str
    approved: bool
    reason: str
    inline_effect_decision: str | None = None


@dataclass(frozen=True)
class WaiverNotice:
    id: str
    digest: str
    text: str


@dataclass(frozen=True)
class EffectsEvent:
    obligations: tuple[DecidableObligation, ...]
    waiver_notices: tuple[WaiverNotice, ...]
    event: Literal["effects"] = field(default="effects", init=False)


@dataclass(frozen=True)
class TurnEvent:
    result: TurnResult
    approval_prompts: tuple[ApprovalPrompt, ...] = ()
    effects: EffectsEvent | None = None
    message: str = ""
    approval: ApprovalDecision | None = None
    question_id: str | None = None
    event: Literal["turn"] = field(default="turn", init=False)


@dataclass(frozen=True)
class DecisionEvent:
    approval: ApprovalDecision
    event: Literal["decision"] = field(default="decision", init=False)


@dataclass(frozen=True)
class EffectDecisionEvent:
    decision: HumanAnswer
    outcome: DecisionResult
    message: str = "对账已记录；可用 /resume 恢复仍在等待的轮次。"
    event: Literal["effect_decision"] = field(default="effect_decision", init=False)


@dataclass(frozen=True)
class CommitRetryEvent:
    chapter: int
    message: str
    event: Literal["commit_retry"] = field(default="commit_retry", init=False)


@dataclass(frozen=True)
class ErrorEvent:
    diagnostic: ErrorInfo
    event: Literal["error"] = field(default="error", init=False)


@dataclass(frozen=True)
class BlockedEvent:
    message: str = "当前轮尚未结束，请先决定审批、/effects 或 /quit；补充消息须等待下一轮。"
    event: Literal["blocked"] = field(default="blocked", init=False)


@dataclass(frozen=True)
class ClosedEvent:
    event: Literal["closed"] = field(default="closed", init=False)


ChatEvent: TypeAlias = (TurnEvent | DecisionEvent | EffectsEvent | EffectDecisionEvent | CommitRetryEvent
                       | ErrorEvent | BlockedEvent | ClosedEvent)


@dataclass(frozen=True)
class ModelCall:
    """Completion metadata with optional canonical purpose/last persisted phase.

    Undeclared names are already redacted and <=64 chars. Purpose and phase
    carry host attribution only, never model inputs or chapter text.
    """

    requested_model: str
    response_model: str
    elapsed_seconds: float
    usage: Mapping[str, int] | None
    undeclared_tool_names: tuple[str, ...] = ()
    purpose: str = ""
    phase: str = ""


@dataclass(frozen=True)
class CommandContext:
    session: str
    input: str = ""
    elapsed_seconds: float = 0.0
    model_calls: tuple[ModelCall, ...] = ()
    memory_reference: MemoryReference | None = None


@dataclass(frozen=True)
class ChatRecord:
    event: ChatEvent
    context: CommandContext


def serialize_record(record: ChatRecord) -> dict[str, Any]:
    """Serialize the event union in one place, retaining the existing JSONL layout.

    Args:
        record: Named event and command context; may contain unredacted diagnostics.

    Returns:
        New JSON-compatible mapping. The caller must redact it before any output.
        TurnResult stays flat; external HumanAnswer uses its canonical payload.
    """
    event = record.event
    body = asdict(event)
    if isinstance(event, (TurnEvent, DecisionEvent)):
        if event.approval is not None and event.approval.inline_effect_decision is None:
            body["approval"].pop("inline_effect_decision", None)
    if isinstance(event, TurnEvent):
        if event.question_id is None:
            body.pop("question_id")
        for prompt in body["approval_prompts"]:
            if not prompt["inline_effect_choices"]:
                prompt.pop("inline_effect_choices")
    if isinstance(event, TurnEvent):
        body.pop("result")
        body.update(asdict(event.result))
    elif isinstance(event, ErrorEvent):
        body.pop("diagnostic")
        body.update(asdict(event.diagnostic))
    elif isinstance(event, EffectDecisionEvent):
        body["decision"] = event.decision.payload()
    body.update(asdict(record.context))
    if record.context.memory_reference is not None:
        body["memory_reference"] = record.context.memory_reference.to_dict()
    else:
        body.pop("memory_reference")
    return body


def render_event(event: ChatEvent) -> str:
    """Render replies and actionable prompts without exposing the record JSON.

    Args:
        event: Named event with potentially unredacted text.

    Returns:
        Console text; caller must apply the same redactor used for the transcript.
    """
    if isinstance(event, TurnEvent):
        return _render_turn(event)
    if isinstance(event, ErrorEvent):
        return render_error(event.diagnostic)
    if isinstance(event, EffectsEvent):
        return _render_effects(event)
    if isinstance(event, EffectDecisionEvent):
        return f"对账 {event.outcome.reconciliation_id}：{event.outcome.outcome}\n{event.message}"
    if isinstance(event, DecisionEvent):
        return _render_decision(event.approval)
    if isinstance(event, CommitRetryEvent):
        return event.message
    if isinstance(event, BlockedEvent):
        return event.message
    return "会话已关闭。"


def render_error(error: ErrorInfo) -> str:
    """Present diagnostic text and available provider metadata before sink redaction.

    Args:
        error: Error type, message, and optional provider/code/status fields.

    Returns:
        Human-readable diagnostic; no raw record JSON is included.
    """
    metadata = [error.error_type]
    metadata.extend(str(value) for value in (error.provider, error.code, error.status_code) if value is not None)
    return f"错误（{' / '.join(metadata)}）：{error.message}"


def _render_decision(approval: ApprovalDecision) -> str:
    if approval.inline_effect_decision:
        return f"工具对账 {approval.approval_id}：{_INLINE_EFFECT_LABELS[approval.inline_effect_decision]}；依据：{approval.reason or '（无）'}"
    return f"审批 {approval.approval_id}：{'已批准' if approval.approved else '已拒绝'}；理由：{approval.reason or '（无）'}"


_INLINE_EFFECT_LABELS = {
    "confirm_effect": "确认预期效果已达成",
    "confirm_no_effect": "确认未生效",
    "effect_unknown": "仍不确定",
}


def _render_turn(event: TurnEvent) -> str:
    """Show only public reply/error and persisted approval identity facts.

    Args:
        event: Turn result and presentation snapshot of pending decisions.

    Returns:
        Readable output including decision commands; no inferred parameter preview.
    """
    lines = []
    if event.approval:
        lines.append(_render_decision(event.approval))
    if event.result.reply:
        lines.append(event.result.reply)
    if event.result.error:
        error = event.result.error
        lines.append(render_error(ErrorInfo("TurnError", str(error.get("message", "")), error.get("code"),
                                            error.get("status_code"), error.get("provider"))))
    if event.result.status != "responded":
        lines.append(f"当前状态：{event.result.status}")
    for prompt in event.approval_prompts:
        lines.extend((f"等待审批：{prompt.approval_id}", f"能力：{prompt.capability_id}",
                      f"资源范围：{', '.join(prompt.resource_scope) or '（无）'}", f"风险：{prompt.summary}"))
        if prompt.parameter_preview:
            lines.append("参数预览（仅展示，不是授权身份）：\n" + prompt.parameter_preview)
        if "effect_unknown" in prompt.inline_effect_choices:
            for choice in prompt.inline_effect_choices:
                lines.append(f"{_INLINE_EFFECT_LABELS[choice]}：/tool-effect {prompt.approval_id} {choice} [依据]")
    if any("effect_unknown" not in prompt.inline_effect_choices for prompt in event.approval_prompts):
        target = "next" if len(event.approval_prompts) == 1 else "审批ID"
        lines.append(f"可用命令：/approve {target} 理由 或 /reject {target} 理由；/effects；/quit")
    if event.effects and event.effects.obligations:
        lines.append(_render_effects(event.effects))
    if event.message:
        lines.append(event.message)
    return "\n".join(lines)


def _render_effects(event: EffectsEvent) -> str:
    lines = ["当前可决策的不确定副作用："]
    for obligation in event.obligations:
        lines.append(f"{obligation.binding.reconciliation_id}：{obligation.detail}")
    if not event.obligations:
        lines.append("无。")
    else:
        lines.append("用 /effect 对账ID JSON 提交决定；决定格式见 --help。")
        for notice in event.waiver_notices:
            lines.extend((f"风险告知 {notice.id}（摘要 {notice.digest}）", notice.text))
    return "\n".join(lines)
