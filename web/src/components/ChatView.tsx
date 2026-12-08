import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { api, connectionError } from "../api/client";
import type { AuthorQuestion, HumanAnswer, MemoryReference, Operation } from "../api/types";
import { useSession } from "../api/useSession";
import { ApprovalCard, ChapterReviewCard, EffectsPanel } from "./Decisions";
import { ChapterCommitStatus } from "./ChapterCommitStatus";
import { RecordItem } from "./RecordItem";

const OPERATION: Record<Operation, string> = {
  message: "MainAgent 正在处理",
  resume: "正在续跑",
  end_turn: "正在结束本轮",
  approval: "审批已提交，正在继续",
  effect: "正在记录对账决定",
  chapter_retry: "正在重试入库",
  question_answer: "答复已提交，正在继续",
};
const CHAPTER_REVIEW_PROGRESS = new Set(["阶段：起草", "阶段：检查", "阶段：等待审阅"]);

export function ChatView({
  sid,
  onActivity,
  onMemoryUpdated,
  reference,
  onClearReference,
}: {
  sid: string;
  onActivity: () => void;
  onMemoryUpdated?: (revision: string) => void;
  reference?: { reference: MemoryReference; label: string; detail?: string } | null;
  onClearReference?: () => void;
}) {
  const view = useSession(sid, onMemoryUpdated);
  const [draft, setDraft] = useState("");
  const [failure, setFailure] = useState("");
  const [sending, setSending] = useState(false);
  // Shown until the turn's record (which carries the input) arrives.
  const [outgoing, setOutgoing] = useState<string | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);
  const busy = view.busy !== null || sending;
  const actionDisabled = busy || !view.connected;
  const snapshot = view.snapshot;
  const prompts = snapshot?.approval_prompts ?? [];
  const actionablePrompts = prompts.filter((prompt) => !view.busy || prompt.actionable_while_busy);
  const chapterReview = snapshot?.chapter_review ?? null;
  const chapterReviewStatus = snapshot?.chapter_review_status ?? null;
  const progress = chapterReviewStatus
    ? view.progress.filter((line) => !CHAPTER_REVIEW_PROGRESS.has(line))
    : view.progress;
  const effects = snapshot?.effects?.obligations.length ? snapshot.effects : null;
  const pendingTurn = Boolean(snapshot?.active_turn_id);
  const recovery = snapshot?.recovery;
  const commits = snapshot?.chapter_commits ?? [];
  const questions = snapshot?.questions ?? [];
  const pendingQuestion = questions.find((item) =>
    item.status === "pending" && item.turn_id === snapshot?.active_turn_id);
  const anchors = new Map<string, number>();
  for (const { seq, record } of view.records) {
    if (record.event === "turn" && record.question_id && !anchors.has(record.question_id)) {
      anchors.set(record.question_id, seq);
    }
  }

  useEffect(() => {
    setDraft("");
    setFailure("");
    setOutgoing(null);
    pinned.current = true;
  }, [sid]);

  useEffect(() => {
    setOutgoing(null);
    if (view.records.length) onActivity();
  }, [view.records.length, onActivity]);

  useLayoutEffect(() => {
    const el = scroller.current;
    if (el && pinned.current) el.scrollTop = el.scrollHeight;
  }, [view.records, view.progress, prompts.length, effects, view.busy, outgoing, questions.length]);

  async function act(run: () => Promise<unknown>, afterSuccess?: () => void) {
    setFailure("");
    setSending(true);
    pinned.current = true;
    try {
      await run();
      afterSuccess?.();
    } catch (e) {
      setFailure(connectionError(e as Error));
    } finally {
      setSending(false);
      view.refresh();
    }
  }

  function send() {
    const text = draft.trim();
    if (!text || actionDisabled) return;
    if (pendingQuestion) {
      answer(pendingQuestion, text);
      return;
    }
    setDraft("");
    setOutgoing(text);
    void act(() => api.send(sid, text, reference?.reference).catch((e) => {
      setOutgoing(null);
      setDraft(text);
      throw e;
    }));
  }

  function answer(question: AuthorQuestion, text: string) {
    void act(() => api.answerQuestion(sid, question.question_id, text), () => setDraft(""));
  }

  function questionCard(question: AuthorQuestion) {
    return <QuestionCard key={question.question_id} question={question}
      disabled={actionDisabled || pendingQuestion?.question_id !== question.question_id}
      onAnswer={(text) => answer(question, text)}
      onCancel={() => void act(() => api.cancelQuestion(sid, question.question_id), () => setDraft(""))} />;
  }

  return (
    <div className="chat">
      <div
        className="stream"
        ref={scroller}
        onScroll={(e) => {
          const el = e.currentTarget;
          pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
        }}
      >
        <div className="stream-inner">
          {view.loading && <div className="empty">载入中…</div>}
          {!view.loading && !view.records.length && !busy && !pendingTurn && !effects && !commits.length && (
            <div className="empty">
              <p className="empty-title">从一句话开始</p>
              <p>例如：「回顾最近的故事线」或「起草下一章，重点写一个关键转折」。</p>
            </div>
          )}
          {view.records.map(({ seq, record }) => {
            const question = record.event === "turn" && record.question_id &&
              anchors.get(record.question_id) === seq
              ? questions.find((item) => item.question_id === record.question_id) : undefined;
            return <RecordItem key={seq} record={record}>{question && questionCard(question)}</RecordItem>;
          })}
          {questions.filter((question) => !anchors.has(question.question_id)).map((question) => (
            <div className="row agent" key={question.question_id}>
              <div className="avatar" aria-hidden>文</div>
              <div className="agent-body">{questionCard(question)}</div>
            </div>
          ))}
          {outgoing && (
            <div className="row user">
              <div className="bubble">{outgoing}</div>
            </div>
          )}
          {view.busy && (
            <div className="row agent">
              <div className="avatar thinking" aria-hidden>
                文
              </div>
              <div className="agent-body">
                <div className="working">
                  <span className="dots" aria-hidden>
                    <i />
                    <i />
                    <i />
                  </span>
                  {OPERATION[view.busy]}
                </div>
                {progress.length > 0 && (
                  <ol className="progress">
                    {progress.slice(-8).map((line, i) => (
                      <li key={i}>{line}</li>
                    ))}
                  </ol>
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="dock">
        <div className="dock-inner">
          {(chapterReview || chapterReviewStatus || actionablePrompts.length > 0 || (!view.busy && effects)) && (
            <div className="pending">
              {!chapterReview && chapterReviewStatus && (
                <div className="banner subtle" role="status">
                  <strong>{chapterReviewPhaseLabel(chapterReviewStatus.phase)}</strong>
                  <div className="banner-text">{chapterReviewStatus.message}</div>
                </div>
              )}
              {chapterReview && (
                <ChapterReviewCard
                  key={chapterReview.approval_id}
                  review={chapterReview}
                  prompt={prompts.find((prompt) => prompt.approval_id === chapterReview.approval_id)}
                  disabled={actionDisabled}
                  onDecide={(approved, reason) => {
                    const approvalId = chapterReview.approval_id;
                    if (approvalId) void act(() => api.decideApproval(sid, approvalId, approved, reason));
                  }}
                />
              )}
              {actionablePrompts.filter((prompt) => prompt.approval_id !== chapterReview?.approval_id).map((prompt) => (
                <ApprovalCard
                  key={prompt.approval_id}
                  prompt={prompt}
                  disabled={sending || !view.connected}
                  onDecide={(approved, reason) => act(() => api.decideApproval(sid, prompt.approval_id, approved, reason))}
                  onEffect={(decision, reason) => act(() => api.decideInlineEffect(sid, prompt.approval_id, decision, reason))}
                />
              ))}
              {!view.busy && effects && (
                <EffectsPanel
                  effects={effects}
                  disabled={actionDisabled}
                  onDecide={(id, answer: HumanAnswer) => act(() => api.decideEffect(sid, id, answer))}
                />
              )}
            </div>
          )}
          {recovery && !pendingQuestion && !prompts.length && !chapterReview && !view.busy && (
            <div className="banner">
              <div>
                <strong>当前轮次</strong>
                {recovery.description && <div>{recovery.description}</div>}
                <div className="banner-text">{recovery.message}</div>
                {recovery.failure && (
                  <div className="banner-text" role="alert">
                    <strong>本轮执行未完成：</strong>{recovery.failure.message}
                  </div>
                )}
                {!!recovery.blockers?.length && <ul>{recovery.blockers.map((item) => <li key={item}>{item}</li>)}</ul>}
                {!!recovery.runs?.length && (
                  <details>
                    <summary>查看本轮执行</summary>
                    <ul>{recovery.runs.map((run, index) => (
                      <li key={index}>{run.title} · {run.status}{run.description && ` · ${run.description}`}</li>
                    ))}</ul>
                  </details>
                )}
              </div>
              <div className="recovery-actions">
                {recovery.can_resume && (
                  <button className="btn" disabled={actionDisabled}
                    onClick={() => act(() => api.resume(sid, recovery.turn_id), onActivity)}>
                    继续本轮
                  </button>
                )}
                {recovery.failure?.can_end && (
                  <button className="btn danger" disabled={actionDisabled}
                    onClick={() => act(() => api.endTurn(sid, recovery.turn_id), onActivity)}>
                    结束本轮
                  </button>
                )}
              </div>
            </div>
          )}
          {commits.map((commit) => (
            <ChapterCommitStatus key={commit.draft_task_id} commit={commit} disabled={actionDisabled}
              onRetry={() => void act(() => api.retryCommit(sid, commit.draft_task_id))} />
          ))}
          {failure && (
            <div className="toast" role="alert">
              {failure}
              <button className="link" onClick={() => setFailure("")}>
                关闭
              </button>
            </div>
          )}
          {view.error && !failure && <div className="toast">{view.error}</div>}
          <div className={`composer ${busy ? "is-busy" : ""} ${reference ? "has-reference" : ""}`}>
            {reference && !pendingQuestion && (
              <div className="reference-chip" title={reference.detail ?? reference.label}>
                <span className="reference-chip-mark">↗</span>
                <span>{reference.label}</span>
                <button type="button" aria-label="清除记忆引用" onClick={onClearReference}>×</button>
              </div>
            )}
            <textarea
              value={draft}
              rows={1}
              aria-label={pendingQuestion ? `回答：${pendingQuestion.question}` : "发送消息"}
              placeholder={busy ? "等这一步完成后再发送…" : pendingQuestion ? "填写自己的答复…" : pendingTurn ? "当前轮次未结束；新消息可能会被挡下" : "和 MainAgent 说点什么（Enter 发送，Shift+Enter 换行）"}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  send();
                }
              }}
            />
            <button className="btn primary send" disabled={actionDisabled || !draft.trim()} onClick={send}>
              {pendingQuestion ? "提交答复" : "发送"}
            </button>
          </div>
          <div className="status-line">
            <span className={`dot ${view.connected ? "on" : "off"}`} />
            {view.connected ? "已连接" : "连接中断，正在重连…"}
          </div>
        </div>
      </div>
    </div>
  );
}

function QuestionCard({ question, disabled, onAnswer, onCancel }: {
  question: AuthorQuestion;
  disabled: boolean;
  onAnswer: (answer: string) => void;
  onCancel: () => void;
}) {
  return (
    <div className="banner author-question">
      <strong>{question.question}</strong>
      {question.status === "pending" ? (
        <div className="question-options">
          {question.options.map((option) => (
            <button key={option} className="btn" disabled={disabled} onClick={() => onAnswer(option)}>{option}</button>
          ))}
          <button className="btn danger" disabled={disabled} onClick={onCancel}>结束本轮</button>
        </div>
      ) : <div className="banner-text">{question.answer ?? "本轮已结束"}</div>}
    </div>
  );
}

function chapterReviewPhaseLabel(phase: "drafting" | "checking" | "internal_review" | "user_review") {
  switch (phase) {
    case "drafting":
      return "正在起草";
    case "checking":
      return "正在检查";
    case "internal_review":
      return "内部审阅中";
    case "user_review":
      return "等待审阅";
  }
}
