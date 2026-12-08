import { useState } from "react";
import type { ApprovalPrompt, ChapterReview, Effects, HumanAnswer, InlineEffectDecision, Obligation, ResolutionKind, RunDescription } from "../api/types";

export const inlineEffectLabels: Record<InlineEffectDecision, string> = {
  confirm_effect: "确认预期效果已达成",
  confirm_no_effect: "确认未生效",
  effect_unknown: "仍不确定",
};

/** Keep internal capability IDs out of author-facing approval copy. */
export function approvalLabel(prompt: Pick<ApprovalPrompt, "capability_id" | "label">): string {
  if (prompt.label) return prompt.label;
  const labels: Record<string, string> = {
    "chapter.draft.start": "本章写作计划",
    "chapter.draft.restart": "本章修改计划",
    "task.accept": "候选结果审阅",
    "task.request_approval": "任务审批",
  };
  return labels[prompt.capability_id] ?? "需要确认的操作";
}

function EffectFacts({ description }: { description?: RunDescription }) {
  return (
    <>
      {description?.goal && <p className="card-summary">{description.goal}</p>}
      {description?.target && <div className="kv"><span>操作目标</span><span>{description.target}</span></div>}
      {description?.known && <div className="kv"><span>已知</span><span>{description.known}</span></div>}
      <div className="kv"><span>待核对</span><span>{description?.unknown ?? "宿主尚未确认这项操作的结果。"}</span></div>
      {description?.check && <p className="card-summary">{description.check}</p>}
    </>
  );
}

export function ApprovalCard({
  prompt,
  disabled,
  onDecide,
  onEffect,
}: {
  prompt: ApprovalPrompt;
  disabled: boolean;
  onDecide: (approved: boolean, reason: string) => void;
  onEffect: (decision: InlineEffectDecision, reason: string) => void;
}) {
  const [reason, setReason] = useState("");
  const inlineChoices = prompt.inline_effect_choices;
  const memoryEdit = prompt.capability_id === "memory.edit.patch.apply";
  return (
    <div className="card approval">
      <div className="card-head">
        <span className="badge warn">{inlineChoices?.length ? "等待工具对账" : "等待审批"}</span>
        <span className="cap">{prompt.description?.title ?? approvalLabel(prompt)}</span>
      </div>
      {inlineChoices?.length ? <EffectFacts description={prompt.description} /> : <p className="card-summary">{prompt.summary}</p>}
      {inlineChoices?.length ? <p className="muted">只确认了部分效果时，请选择「仍不确定」。</p> : null}
      {prompt.resource_scope.length > 0 && (
        <div className="kv">
          <span>资源范围</span>
          <span>{prompt.resource_scope.join("，")}</span>
        </div>
      )}
      {prompt.parameter_preview && (
        <details open={memoryEdit || undefined}>
          <summary>{memoryEdit ? "本次修改内容" : "查看操作详情"}</summary>
          <pre className="preview">{prompt.parameter_preview}</pre>
        </details>
      )}
      <div className="card-actions">
        <input
          className="reason"
          placeholder="理由（可选）"
          value={reason}
          disabled={disabled}
          onChange={(e) => setReason(e.target.value)}
        />
        {inlineChoices?.length ? inlineChoices.map((choice) => (
          <button className="btn" key={choice} disabled={disabled} onClick={() => onEffect(choice, reason)}>
            {inlineEffectLabels[choice]}
          </button>
        )) : (
          <>
            <button className="btn danger" disabled={disabled} onClick={() => onDecide(false, reason)}>拒绝</button>
            <button className="btn primary" disabled={disabled} onClick={() => onDecide(true, reason)}>批准</button>
          </>
        )}
      </div>
    </div>
  );
}

/**
 * Show the exact candidate body bound to a chapter acceptance approval.
 *
 * The generic permission card intentionally contains only a risk summary. A
 * chapter reviewer needs the durable candidate text itself; this component is
 * fed by ``SessionSnapshot.chapter_review`` and never reads a mutable draft
 * file or the compact host review summary.
 */
export function ChapterReviewCard({
  review,
  prompt,
  disabled,
  onDecide,
}: {
  review: ChapterReview;
  prompt?: ApprovalPrompt;
  disabled: boolean;
  onDecide: (approved: boolean, reason: string) => void;
}) {
  const [reason, setReason] = useState("");
  return (
    <div className="card approval chapter-review">
      <div className="card-head">
        <span className="badge warn">{prompt ? "等待章节审批" : "章节候选稿"}</span>
        <span>第 {review.chapter} 章</span>
        {review.revision_count > 0 && <span className="muted">第 {review.revision_count} 次修改</span>}
        {disabled && prompt && <span className="muted">（运行收尾中）</span>}
      </div>
      <h3 className="chapter-review-title">{review.title}</h3>
      <div className="chapter-review-label">待审正文</div>
      {review.hard_check_failed && <p className="chapter-check-warning">这版稿件有检查项未通过，请核对正文后决定是否打回。</p>}
      <article className="chapter-candidate" tabIndex={0} aria-label="待审正文">{review.text}</article>
      {prompt ? (
        <div className="card-actions">
          <input
            className="reason"
            placeholder="审阅意见（可选）"
            value={reason}
            disabled={disabled}
            onChange={(e) => setReason(e.target.value)}
          />
          <button className="btn danger" disabled={disabled} onClick={() => onDecide(false, reason)}>打回修改</button>
          <button className="btn primary" disabled={disabled} onClick={() => onDecide(true, reason)}>批准入库</button>
        </div>
      ) : (
        <div className="muted">正文已保存；审批请求正在由当前运行收尾后显示。</div>
      )}
    </div>
  );
}

const RESOLUTIONS: { value: ResolutionKind; label: string }[] = [
  { value: "EFFECT_NOT_OCCURRED", label: "确认没有发生" },
  { value: "EFFECT_OCCURRED", label: "确认已经发生" },
  { value: "EFFECT_PARTIAL", label: "只发生了一部分" },
  { value: "EFFECT_COMPENSATED", label: "已发生，但已补偿或撤销" },
];

function ObligationCard({
  obligation,
  notices,
  disabled,
  onDecide,
}: {
  obligation: Obligation;
  notices: Effects["waiver_notices"];
  disabled: boolean;
  onDecide: (answer: HumanAnswer) => void;
}) {
  const { binding } = obligation;
  const [open, setOpen] = useState(false);
  const [mode, setMode] = useState<"RESOLVE" | "WAIVE">(binding.resolvable ? "RESOLVE" : "WAIVE");
  const [kind, setKind] = useState<ResolutionKind | "">("");
  const [text, setText] = useState("");
  const chosen = notices.find((notice) => notice.id === obligation.waiver_notice_id);
  const canSubmit = !disabled && Boolean(text.trim()) && (mode === "RESOLVE"
    ? binding.resolvable && Boolean(kind) : binding.waivable && Boolean(chosen));
  const description = obligation.description;

  function submit() {
    if (!canSubmit) return;
    if (mode === "RESOLVE" && kind) onDecide({ kind: "RESOLVE", resolution_kind: kind, statement: text.trim() });
    else if (chosen)
      onDecide({ kind: "WAIVE", risk_notice_id: chosen.id, risk_notice_digest: chosen.digest, reason: text.trim() });
  }

  return (
    <div className="card effect">
      <div className="card-head">
        <span className="badge bad">副作用待对账</span>
        <strong>{description?.title ?? "需要核对的操作"}</strong>
        {obligation.waived && <span className="badge muted">已接受风险，结果仍未知</span>}
      </div>
      <EffectFacts description={description} />
      {!open && (
        <div className="card-actions">
          <button className="btn" onClick={() => setOpen(true)}>
            处理
          </button>
        </div>
      )}
      {open && renderForm()}
    </div>
  );

  // Called as a function, not a component, so inputs keep focus across renders.
  function renderForm() {
    return (
      <>
      <div className="seg">
        <button className={mode === "RESOLVE" ? "on" : ""} disabled={!binding.resolvable} onClick={() => setMode("RESOLVE")}>
          我核对过结果
        </button>
        <button className={mode === "WAIVE" ? "on" : ""} disabled={!binding.waivable} onClick={() => setMode("WAIVE")}>
          接受风险，放弃对账
        </button>
      </div>
      {mode === "RESOLVE" ? (
        <select aria-label="核对结论" value={kind} disabled={disabled} onChange={(e) => setKind(e.target.value as ResolutionKind | "")}>
          <option value="" disabled>请选择核对结论</option>
          {RESOLUTIONS.map((r) => (
            <option key={r.value} value={r.value}>
              {r.label}
            </option>
          ))}
        </select>
      ) : chosen && <div className="note warn">{chosen.text}</div>}
      <textarea
        rows={2}
        placeholder={mode === "RESOLVE" ? "填写核对过的证据" : "填写接受风险的原因"}
        value={text}
        disabled={disabled}
        onChange={(e) => setText(e.target.value)}
      />
      <div className="card-actions">
        <button className="btn primary" disabled={!canSubmit} onClick={submit}>
          提交决定
        </button>
      </div>
      </>
    );
  }
}

export function EffectsPanel({
  effects,
  disabled,
  onDecide,
}: {
  effects: Effects;
  disabled: boolean;
  onDecide: (reconciliationId: string, answer: HumanAnswer) => void;
}) {
  if (!effects.obligations.length) return null;
  const renderCards = (obligations: typeof effects.obligations) => (
    <>
      {obligations.map((obligation) => (
        <ObligationCard
          key={obligation.binding.reconciliation_id}
          obligation={obligation}
          notices={effects.waiver_notices}
          disabled={disabled}
          onDecide={(answer) => onDecide(obligation.binding.reconciliation_id, answer)}
        />
      ))}
    </>
  );
  const required = effects.obligations.filter((obligation) => !obligation.optional);
  const optional = effects.obligations.filter((obligation) => obligation.optional);
  return (
    <>
      {renderCards(required)}
      {optional.length > 0 && (
        <details className="optional-effects">
          <summary>查看可选对账（不阻塞继续）</summary>
          {renderCards(optional)}
        </details>
      )}
    </>
  );
}
