import { useCallback, useEffect, useState } from "react";
import { ApiError, api } from "./api/client";
import type { Info, SessionSummary } from "./api/types";
import { ChaptersView } from "./components/ChaptersView";
import { ChatView } from "./components/ChatView";
import { MemoryWorkspace, type MemorySelection } from "./components/MemoryWorkspace";
import { PanelResizeHandle, usePanelWidth, widthPreference } from "./components/PanelResizeHandle";
import { SessionActionDialog, type SessionAction } from "./components/SessionActionDialog";
import { SettingsView } from "./components/SettingsView";

type Tab = "chat" | "chapters" | "settings";
const LAST_SESSION = "novelagi-last-session";

function remember(key: string, value?: string): string | null {
  try {
    if (value !== undefined) localStorage.setItem(key, value);
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function ago(iso: string | null): string {
  if (!iso) return "";
  const minutes = Math.round((Date.now() - new Date(iso).getTime()) / 60_000);
  if (minutes < 1) return "刚刚";
  if (minutes < 60) return `${minutes} 分钟前`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} 小时前`;
  return new Date(iso).toLocaleDateString("zh-CN");
}

export function App() {
  const [info, setInfo] = useState<Info | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [sid, setSid] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("chat");
  const [fatal, setFatal] = useState("");
  const [menu, setMenu] = useState(false);
  const [memorySelection, setMemorySelection] = useState<MemorySelection | null>(null);
  const [memoryRevision, setMemoryRevision] = useState("");
  const [sessionMenu, setSessionMenu] = useState<string | null>(null);
  const [sessionAction, setSessionAction] = useState<SessionAction | null>(null);
  const [hostGeneration, setHostGeneration] = useState(0);
  const [hiddenSessions, setHiddenSessions] = useState<SessionSummary[] | null>(null);
  const sessionWidth = usePanelWidth("novelagi-session-panel-width", 188, 360);

  const loadSessions = useCallback(async () => {
    const list = await api.sessions();
    list.sort((a, b) => (b.last_record_at ?? b.created_at ?? "").localeCompare(a.last_record_at ?? a.created_at ?? ""));
    setSessions(list);
    return list;
  }, []);

  useEffect(() => {
    Promise.all([api.info(), loadSessions()])
      .then(([information, list]) => {
        setInfo(information);
        if (information.configured === false) setTab("settings");
        const last = remember(LAST_SESSION);
        const pick = list.find((s) => s.session_id === last) ?? list[0];
        if (pick) setSid(pick.session_id);
      })
      .catch((e: Error) => {
        setFatal(
          e instanceof ApiError && e.status === 401
            ? "访问令牌缺失或已失效。请使用 zhijuan-web 启动时打印的链接重新打开。"
            : `无法连接本地宿主：${e.message}`,
        );
      });
  }, [loadSessions]);

  useEffect(() => {
    if (sid) remember(LAST_SESSION, sid);
  }, [sid]);

  useEffect(() => {
    setMemorySelection(null);
  }, [sid]);

  const refreshSessions = useCallback(() => {
    loadSessions().catch(() => undefined);
  }, [loadSessions]);

  async function newSession() {
    try {
      const created = await api.createSession();
      await loadSessions();
      setSid(created.session_id);
      setTab("chat");
      setMemorySelection(null);
      setMenu(false);
    } catch (e) {
      alert((e as Error).message);
    }
  }

  async function applySessionAction(title: string) {
    if (!sessionAction) return;
    const target = sessionAction.session.session_id;
    if (sessionAction.kind === "rename") {
      await api.renameSession(target, title);
    } else {
      await api.deleteSession(target);
    }
    const remaining = await loadSessions();
    if (sessionAction.kind === "delete" && sid === target) {
      setSid(remaining[0]?.session_id ?? null);
    }
    setSessionAction(null);
  }

  async function applyCurrentHost() {
    const [updated, list] = await Promise.all([api.info(), loadSessions()]);
    setInfo(updated);
    setSid((current) => list.some((item) => item.session_id === current) ? current : list[0]?.session_id ?? null);
    setMemorySelection(null);
    setMemoryRevision("");
    setHiddenSessions(null);
    setHostGeneration((generation) => generation + 1);
  }

  const sessionTitle = sessions.find((item) => item.session_id === sid)?.title || sid;

  async function toggleHiddenSessions() {
    if (hiddenSessions !== null) {
      setHiddenSessions(null);
      return;
    }
    try { setHiddenSessions(await api.sessions(true)); }
    catch (cause) { alert((cause as Error).message); }
  }

  async function setSessionVisibility(target: string, hidden: boolean) {
    try {
      await api.setSessionHidden(target, hidden);
      const list = await loadSessions();
      if (hidden && sid === target) setSid(list[0]?.session_id ?? null);
      if (hiddenSessions !== null) setHiddenSessions(await api.sessions(true));
      setSessionMenu(null);
    } catch (cause) { alert((cause as Error).message); }
  }

  if (fatal) {
    return (
      <div className="fatal">
        <div className="fatal-card">
          <div className="brand-mark">织</div>
          <h1>织卷写作台</h1>
          <p>{fatal}</p>
        </div>
      </div>
    );
  }

  return (
    <div className={`app ${menu ? "menu-open" : ""}`} style={widthPreference("--preferred-session-width", sessionWidth.width)}>
      <aside className="side" id="session-panel">
        <div className="brand">
          <div className="brand-mark">织</div>
          <div>
            <div className="brand-name">织卷</div>
            <button className="brand-sub brand-settings" onClick={() => { setTab("settings"); setMenu(false); }}
              title="切换模型与权限">
              {info ? `${info.model} · ${info.permission_mode}${info.pending_permission_mode ? ` · 待切换 ${info.pending_permission_mode}` : ""}` : "运行设置"}
            </button>
          </div>
        </div>
        <nav className="tabs">
          <button className={tab === "chat" ? "on" : ""} onClick={() => setTab("chat")}>
            对话
          </button>
          <button className={tab === "chapters" ? "on" : ""} onClick={() => { setTab("chapters"); setMenu(false); }}>
            章节
          </button>
          <button className={tab === "settings" ? "on" : ""} onClick={() => { setTab("settings"); setMenu(false); }}>
            设置
          </button>
        </nav>
        <div className="side-head">
          <span>会话</span>
          <button className="btn small" onClick={newSession} disabled={info?.configured === false}>
            ＋ 新会话
          </button>
        </div>
        <ul className="sessions">
          {sessions.map((s) => (
            <li key={s.session_id} className="session-row">
              <div className="session-row-main">
              <button
                className={`session-open ${s.session_id === sid && tab === "chat" ? "on" : ""}`}
                onClick={() => {
                  setSid(s.session_id);
                  setTab("chat");
                  setMemorySelection(null);
                  setSessionMenu(null);
                  setMenu(false);
                }}
              >
                <span className="session-name">
                  {s.has_unfinished_turn && <span className="pip" title="有未结束的轮次" />}
                  <span className="session-label" title={s.title ?? s.session_id}>{s.title ?? s.session_id}</span>
                </span>
                <span className="session-time">{ago(s.last_record_at ?? s.created_at)}</span>
              </button>
              <button className="session-more" aria-label={`管理会话 ${s.title ?? s.session_id}`}
                aria-expanded={sessionMenu === s.session_id}
                onClick={() => setSessionMenu(sessionMenu === s.session_id ? null : s.session_id)}>⋯</button>
              </div>
              {sessionMenu === s.session_id && <div className="session-row-tools">
                <button onClick={() => { setSessionMenu(null); setSessionAction({ kind: "rename", session: s }); }}>改名</button>
                <button onClick={() => { setSessionMenu(null); setSessionAction({ kind: "delete", session: s }); }}>删除</button>
                <button onClick={() => { void setSessionVisibility(s.session_id, true); }}>隐藏</button>
              </div>}
            </li>
          ))}
          {!sessions.length && info && <li className="muted pad">还没有会话，点「新会话」开始。</li>}
        </ul>
        <button className="memory-link hidden-sessions-toggle" aria-expanded={hiddenSessions !== null}
          onClick={() => { void toggleHiddenSessions(); }}>已隐藏的会话</button>
        {hiddenSessions !== null && <div className="hidden-sessions">
          {hiddenSessions.map((session) => <div key={session.session_id}>
            <span>{session.title || session.session_id}</span>
            <button className="memory-link" onClick={() => { void setSessionVisibility(session.session_id, false); }}>恢复显示</button>
          </div>)}
          {!hiddenSessions.length && <span className="muted">没有隐藏的会话</span>}
        </div>}
        <button className="side-foot muted workspace-settings" title={info?.workspace || "选择工作区"}
          onClick={() => { setTab("settings"); setMenu(false); }}>
          {info ? "织卷 · 工作区设置" : "选择工作区"}
        </button>
        <PanelResizeHandle panel={sessionWidth} controls="session-panel" label="调整会话栏宽度" edge="end" />
      </aside>
      <div className="scrim" onClick={() => setMenu(false)} />
      <main className="main">
        <header className="topbar">
          <button className="btn icon menu-btn" aria-label="打开菜单" onClick={() => setMenu(true)}>
            ☰
          </button>
          <div className="topbar-title">{tab === "chat" ? sessionTitle ?? "未选择会话" : tab === "chapters" ? "章节阅读" : "设置"}</div>
        </header>
        {tab === "chat" ? (
          sid ? (
            <MemoryWorkspace
              key={`${sid}:${hostGeneration}`}
              memoryRevision={memoryRevision}
              selection={memorySelection}
              onSelect={setMemorySelection}
            >
              <ChatView
                sid={sid}
                onActivity={refreshSessions}
                onMemoryUpdated={setMemoryRevision}
                reference={memorySelection ? { reference: memorySelection, label: memorySelection.label, detail: memorySelection.detail } : null}
                onClearReference={() => setMemorySelection(null)}
              />
            </MemoryWorkspace>
          ) : (
            <div className="empty center">
              <p className="empty-title">还没有会话</p>
              <button className="btn primary" onClick={info?.configured === false ? () => setTab("settings") : newSession}>
                {info?.configured === false ? "配置工作区" : "新建会话"}
              </button>
            </div>
          )
        ) : tab === "chapters" ? <ChaptersView key={hostGeneration} sid={sid} /> : <SettingsView onApplied={applyCurrentHost} />}
      </main>
      {sessionAction && <SessionActionDialog action={sessionAction} onClose={() => setSessionAction(null)}
        onSubmit={applySessionAction} />}
    </div>
  );
}
