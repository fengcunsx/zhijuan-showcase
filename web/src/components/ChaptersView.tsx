import { useEffect, useState } from "react";
import { api, connectionError } from "../api/client";
import type { ChapterDetail, ChapterSummary, CommitItem } from "../api/types";
import { ChapterCommitStatus } from "./ChapterCommitStatus";

const CHAPTER_STATUS: Record<string, string> = {
  completed: "已入库",
  unverified: "未确认入库",
};

export function ChaptersView({ sid }: { sid: string | null }) {
  const [list, setList] = useState<ChapterSummary[] | null>(null);
  const [commits, setCommits] = useState<CommitItem[]>([]);
  const [current, setCurrent] = useState<number | null>(null);
  const [detail, setDetail] = useState<ChapterDetail | null>(null);
  const [error, setError] = useState("");
  const [connectionFailure, setConnectionFailure] = useState("");
  const [retrying, setRetrying] = useState(false);

  useEffect(() => {
    let active = true;
    let timer = 0;
    let knownCommits: string | null = null;
    async function refresh() {
      try {
        const items = await api.commits();
        if (!active) return;
        setCommits(items);
        const version = JSON.stringify(items.map((item) => [item.draft_task_id, item.phase, item.status]));
        if (version !== knownCommits) {
          const chapters = await api.chapters();
          if (!active) return;
          knownCommits = version;
          setList(chapters);
          setCurrent((previous) => chapters.some((chapter) => chapter.chapter === previous)
            ? previous : chapters.at(-1)?.chapter ?? null);
        }
        setConnectionFailure("");
      } catch (error) {
        if (active) setConnectionFailure(connectionError(error as Error));
      } finally {
        if (active) timer = window.setTimeout(refresh, 2000);
      }
    }
    void refresh();
    return () => { active = false; window.clearTimeout(timer); };
  }, []);

  const selectedCommit = commits.find((commit) => commit.chapter === current);
  useEffect(() => {
    if (current === null) return;
    let active = true;
    setDetail(null);
    setError("");
    api
      .chapter(current)
      .then((value) => { if (active) setDetail(value); })
      .catch((e: Error) => { if (active) setError(connectionError(e)); });
    return () => { active = false; };
  }, [current, selectedCommit?.status]);

  async function retry(commit: CommitItem) {
    if (!sid) return;
    setRetrying(true);
    setError("");
    try {
      await api.retryCommit(sid, commit.draft_task_id);
      setCommits((items) => items.map((item) => item.draft_task_id === commit.draft_task_id
        ? { ...item, can_retry: false } : item));
    } catch (error) {
      setError(connectionError(error as Error));
    } finally {
      setRetrying(false);
    }
  }

  return (
    <div className="chapters">
      <aside className="toc">
        <div className="toc-head">
          章节
          {list && <span className="muted">{list.length} 章</span>}
        </div>
        {commits.filter((item) => item.status !== "completed").map((item) => (
          <ChapterCommitStatus key={item.draft_task_id} commit={item}
            disabled={retrying || Boolean(connectionFailure)} onRetry={sid ? () => void retry(item) : undefined} />
        ))}
        {list === null && !connectionFailure && <div className="muted pad">载入中…</div>}
        {list?.length === 0 && <div className="muted pad">还没有入库的章节。</div>}
        <ul>
          {list?.map((chapter) => (
            <li key={`${chapter.volume}-${chapter.chapter}`}>
              <button className={chapter.chapter === current ? "on" : ""} onClick={() => setCurrent(chapter.chapter)}>
                <span className="toc-num">第 {chapter.chapter} 章</span>
                <span className="toc-title">{chapter.title || "（无标题）"}</span>
                <span className="toc-meta">
                  {chapter.word_count.toLocaleString()} 字 · {CHAPTER_STATUS[chapter.status] ?? chapter.status}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </aside>
      <article className="reader">
        {connectionFailure && <div className="note bad">{connectionFailure}</div>}
        {error && <div className="note bad">{error}</div>}
        {detail && (
          <>
            <header>
              <div className="reader-kicker">第 {detail.chapter} 章</div>
              <h1>{detail.title || "（无标题）"}</h1>
              <div className="muted">
                {detail.word_count.toLocaleString()} 字 · {CHAPTER_STATUS[detail.status] ?? detail.status}
              </div>
            </header>
            <div className="prose">
              {detail.text
                .split(/\n+/)
                .map((p) => p.trim())
                .filter(Boolean)
                .map((p, i) => (
                  <p key={i}>{p}</p>
                ))}
            </div>
          </>
        )}
      </article>
    </div>
  );
}
