import type { CommitItem } from "../api/types";

const PHASE: Record<string, string> = {
  TEXT_COMMITTED: "正文已保存，正在提取章节记忆。",
  GRAPH_PROJECTED: "正在整理 Wiki、摘要和记忆变更。",
  WORKSPACE_DERIVED: "正在校验入库结果。",
  VERIFIED: "校验已完成，正在提交。",
  FINALIZING: "正在确认正文和图谱已提交。",
};

function presentation(commit: CommitItem): [string, string, string] {
  switch (commit.status) {
    case "completed": return ["已入库", "本章已入库，可以继续写下一章。", "ok"];
    case "unknown": return ["需要核对", "宿主尚未确认入库结果。请查看可用的对账或恢复信息。", "warn"];
    case "failed": return ["入库失败", "原批准稿已保留。", "bad"];
    case "dependency_unavailable": return ["入库依赖不可用", "请检查模型、图谱或向量服务配置。原批准稿已保留。", "warn"];
    case "pending": return ["等待入库", "正文已批准，正在等待后台执行。", "muted"];
    case "running": return ["正在入库", PHASE[commit.phase] ?? "正在准备入库。", "warn"];
    default: return ["待确认", "请刷新后查看当前入库状态。", "muted"];
  }
}

export function ChapterCommitStatus({ commit, disabled, onRetry }: {
  commit: CommitItem;
  disabled?: boolean;
  onRetry?: () => void;
}) {
  const [label, message, tone] = presentation(commit);
  const hasDetails = commit.message && ["dependency_unavailable", "failed", "unknown"].includes(commit.status);
  return (
    <section className={`note ${tone} chapter-commit`} aria-label={`第 ${commit.chapter} 章入库`}>
      <strong>第 {commit.chapter} 章 · {label}</strong>
      <div>{message}</div>
      {hasDetails && <details><summary>查看宿主说明</summary><div>{commit.message}</div></details>}
      {commit.can_retry && onRetry && (
        <button type="button" className="btn" disabled={disabled} onClick={onRetry}>重试入库</button>
      )}
    </section>
  );
}
