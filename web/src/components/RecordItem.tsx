import type { ChatRecord, ModelCall, TurnRecord } from "../api/types";
import type { ReactNode } from "react";
import { Markdown } from "./Markdown";
import { approvalLabel, inlineEffectLabels } from "./Decisions";

const STATUS: Record<string, { label: string; tone: string }> = {
  responded: { label: "已回复", tone: "ok" },
  paused: { label: "已暂停", tone: "warn" },
  paused_user: { label: "已暂停", tone: "warn" },
  paused_permission: { label: "等待审批", tone: "warn" },
  failed: { label: "失败", tone: "bad" },
  ended: { label: "已结束", tone: "muted" },
};

// These codes have a dedicated recovery card in ChatView.  The older CLI
// pause text contains slash-command advice that is not an actionable Web
// control, so do not render that duplicate line in the transcript.
const MAIN_FAILURE_CODES = new Set([
  "main_agent_failed",
  "provider_unavailable",
  "checkpoint_tool_view_changed",
  "recovery_exhausted",
  "recovery_budget_exhausted",
  "recovery_window_elapsed",
  "max_iterations",
  "agent_recovery_verification_failed",
]);

export function statusLabel(status: string) {
  return STATUS[status] ?? { label: status, tone: "muted" };
}

function usage(calls: ModelCall[]) {
  let input = 0;
  let output = 0;
  for (const call of calls) {
    input += call.usage?.prompt_tokens ?? call.usage?.input_tokens ?? 0;
    output += call.usage?.completion_tokens ?? call.usage?.output_tokens ?? 0;
  }
  return { input, output };
}

function compact(n: number) {
  return n >= 10_000 ? `${(n / 1000).toFixed(1)}k` : String(n);
}

function Meta({ record }: { record: ChatRecord }) {
  const calls = record.model_calls ?? [];
  const parts = [`${record.elapsed_seconds.toFixed(1)} 秒`];
  if (calls.length) {
    const { input, output } = usage(calls);
    parts.push(`${calls.length} 次模型调用`);
    if (input || output) parts.push(`输入 ${compact(input)} / 输出 ${compact(output)} tokens`);
  }
  return <div className="meta">{parts.join(" · ")}</div>;
}

/** What the person did, shown on the right; slash commands become short action labels. */
function Input({ record }: { record: ChatRecord }) {
  const text = record.input?.trim();
  if (!text || text === "/answer") return null;
  if (!text.startsWith("/")) {
    return (
      <div className="row user">
        <div className="bubble">
          {record.event === "turn" && record.memory_reference && (
            <div className="history-reference">
              <span>↗</span>
              {record.memory_reference.label ?? ("path" in record.memory_reference ? record.memory_reference.path : record.memory_reference.kind === "change" ? `第 ${record.memory_reference.chapter} 章` : shortId(record.memory_reference.uid))}
            </div>
          )}
          {text}
        </div>
      </div>
    );
  }
  let label = text;
  const approval = record.event === "turn" || record.event === "decision" ? record.approval : null;
  if (approval) {
    const effect = approval.inline_effect_decision;
    label = effect
      ? `工具对账 ${shortId(approval.approval_id)}：${inlineEffectLabels[effect]}${approval.reason ? `，${approval.reason}` : ""}`
      : `${approval.approved ? "已批准" : "已拒绝"}${approval.reason ? `：${approval.reason}` : ""}`;
  } else if (text === "/resume") {
    label = "请求续跑当前轮次";
  } else if (text.startsWith("/resume ")) {
    label = "请求续跑原轮次";
  } else if (text.startsWith("/retry-chapter ")) {
    label = "请求重试章节入库";
  } else if (text.startsWith("/effect")) {
    label = "提交了对账决定";
  } else if (text === "/end-question") {
    label = "请求结束本轮";
  }
  return (
    <div className="row user">
      <div className="action">{label}</div>
    </div>
  );
}

/** Long hash identities stay available on hover; labels show a prefix. */
export function shortId(id: string) {
  return id.length > 24 ? `${id.slice(0, 12)}…` : id;
}

/** Host notices are written for the terminal; name the web controls instead. */
export function webText(text: string) {
  return text
    .replace(/(可以)?输入\s*`?\/resume`?\s*重试/g, "点「续跑」重试")
    .replace(/请\s*`?\/resume`?/g, "请点「续跑」")
    .replace(/`?\/resume`?/g, "「续跑」")
    .replace(/`?\/effects`?/g, "对账卡片")
    .replace(/`?\/(approve|reject)`?/g, "审批卡片");
}

function Turn({ record }: { record: TurnRecord }) {
  const status = statusLabel(record.status);
  const error = record.error;
  const mainFailure = record.status === "paused_user" && Boolean(error?.code && MAIN_FAILURE_CODES.has(error.code));
  return (
    <>
      {record.reply && <Markdown text={record.reply} />}
      {record.status !== "responded" && <span className={`badge ${status.tone}`}>{status.label}</span>}
      {mainFailure ? (
        <div className="note bad">
          <strong>本轮执行未完成：</strong>
          {webText(error?.message || "主 Agent 未能完成本次执行。")}
        </div>
      ) : error && !(error.message && record.message.includes(error.message)) && (
        <div className="note bad">
          <strong>出错：</strong>
          {webText(error.message || "未知错误")}
          {(error.provider || error.code) && (
            <span className="muted">（{[error.provider, error.code, error.status_code].filter(Boolean).join(" / ")}）</span>
          )}
        </div>
      )}
      {record.approval_prompts.length > 0 && (
        <div className="note warn">
          请求审批：{record.approval_prompts.map((p) => approvalLabel(p)).join("、")}
        </div>
      )}
      {record.message && !mainFailure && !record.question_id && <div className="note host">{webText(record.message)}</div>}
    </>
  );
}

function Body({ record }: { record: ChatRecord }) {
  switch (record.event) {
    case "turn":
      return <Turn record={record} />;
    case "error":
      return (
        <div className="note bad">
          <strong>错误（{[record.error_type, record.provider, record.code, record.status_code].filter(Boolean).join(" / ")}）：</strong>
          {record.message}
        </div>
      );
    case "decision":
      return <div className="note">审批已记录。</div>;
    case "commit_retry":
      return <div className="note">{record.message}</div>;
    case "effect_decision":
      return <div className="note host">对账决定已记录。可执行的动作以当前状态为准。</div>;
    case "effects":
      return (
        <div className="note host">
          {record.obligations.length ? `当前有 ${record.obligations.length} 项可决策的副作用。` : "当前没有需要对账的副作用。"}
        </div>
      );
    case "blocked":
      return <div className="note warn">{webText(record.message)}</div>;
    case "closed":
      return null;
  }
}

export function RecordItem({ record, children }: { record: ChatRecord; children?: ReactNode }) {
  if (record.event === "closed") {
    return <div className="divider">宿主已关闭此会话的运行时</div>;
  }
  return (
    <div className="exchange">
      <Input record={record} />
      <div className="row agent">
        <div className="avatar" aria-hidden>
          文
        </div>
        <div className="agent-body">
          {children ?? <Body record={record} />}
          <Meta record={record} />
        </div>
      </div>
    </div>
  );
}
