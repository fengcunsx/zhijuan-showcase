import type {
  Accepted,
  ChapterDetail,
  ChapterSummary,
  CommitItem,
  Effects,
  HumanAnswer,
  InlineEffectDecision,
  Obligation,
  Info,
  MemoryChangesResponse,
  MemoryEntity,
  MemoryReference,
  WikiDocument,
  WikiEntry,
  WorkspaceDocument,
  WorkspaceListing,
  SequencedRecord,
  SessionSnapshot,
  SessionSummary,
  RuntimeSettings,
  UpdateRuntimeSettings,
  DirectoryChoices,
  EndedTurn,
  StreamEvent,
} from "./types";
import { createMockApi } from "./mock";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly type: string,
    message: string,
  ) {
    super(message);
  }
}

export interface Api {
  info(): Promise<Info>;
  settings(): Promise<RuntimeSettings>;
  applySettings(settings: UpdateRuntimeSettings): Promise<RuntimeSettings>;
  workspaceDirectories(path: string): Promise<DirectoryChoices>;
  sessions(hidden?: boolean): Promise<SessionSummary[]>;
  createSession(sessionId?: string): Promise<SessionSummary>;
  renameSession(sid: string, title: string): Promise<void>;
  deleteSession(sid: string): Promise<void>;
  setSessionHidden(sid: string, hidden: boolean): Promise<void>;
  session(sid: string): Promise<SessionSnapshot>;
  history(sid: string, after?: number): Promise<SequencedRecord[]>;
  subscribe(sid: string, onEvent: (event: StreamEvent) => void, onState: (open: boolean) => void): () => void;
  send(sid: string, text: string, reference?: MemoryReference): Promise<Accepted>;
  resume(sid: string, turnId: string): Promise<Accepted>;
  endTurn(sid: string, turnId: string): Promise<EndedTurn>;
  retryCommit(sid: string, draftTaskId: string): Promise<Accepted>;
  decideApproval(sid: string, approvalId: string, approved: boolean, reason: string): Promise<Accepted>;
  answerQuestion(sid: string, questionId: string, answer: string): Promise<Accepted>;
  cancelQuestion(sid: string, questionId: string): Promise<Accepted>;
  decideInlineEffect(sid: string, approvalId: string, decision: InlineEffectDecision, reason: string): Promise<Accepted>;
  decideEffect(sid: string, reconciliationId: string, answer: HumanAnswer): Promise<Accepted>;
  chapters(): Promise<ChapterSummary[]>;
  chapter(n: number): Promise<ChapterDetail>;
  commits(): Promise<CommitItem[]>;
  memoryChanges(chapter?: number): Promise<MemoryChangesResponse>;
  memoryWiki(): Promise<{ entries: WikiEntry[] }>;
  memoryWikiDocument(path: string): Promise<WikiDocument>;
  memoryEntity(uid: string, worldId: string): Promise<MemoryEntity>;
  workspaceFiles(path?: string, query?: string): Promise<WorkspaceListing>;
  workspaceFile(path: string): Promise<WorkspaceDocument>;
}

const TOKEN_KEY = "novelagi-token";

export function connectionError(error: Error): string {
  return error instanceof ApiError && error.status === 401
    ? "此页面的连接已失效。请使用本地宿主重新打开的写作台。"
    : error.message;
}

function serializeMemoryReference(reference: MemoryReference) {
  const { kind } = reference;
  if (kind === "change") return { kind, chapter: reference.chapter, change_id: reference.change_id };
  if (kind === "wiki" || kind === "file") return { kind, path: reference.path };
  return { kind, uid: reference.uid, world_id: reference.world_id };
}

/** Accept effects as a bare obligation list as well as the EffectsEvent shape. */
function normalizeSnapshot(snapshot: SessionSnapshot): SessionSnapshot {
  const raw = snapshot.effects as unknown;
  const effects: Effects | null = Array.isArray(raw)
    ? { event: "effects", obligations: raw as Obligation[], waiver_notices: [] }
    : raw && typeof raw === "object"
      ? { event: "effects", obligations: [], waiver_notices: [], ...(raw as Partial<Effects>) }
      : null;
  return { ...snapshot, approval_prompts: snapshot.approval_prompts ?? [], effects };
}

/** Take the launch token from `#token=` once, then keep it for this tab only. */
function readToken(): string {
  const match = window.location.hash.match(/token=([^&]+)/);
  if (match) {
    const token = decodeURIComponent(match[1]);
    try {
      sessionStorage.setItem(TOKEN_KEY, token);
    } catch {
      /* storage unavailable: keep the token in memory only */
    }
    history.replaceState(null, "", window.location.pathname + window.location.search);
    return token;
  }
  try {
    return sessionStorage.getItem(TOKEN_KEY) ?? "";
  } catch {
    return "";
  }
}

function createHttpApi(): Api {
  const token = readToken();

  async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
    const response = await fetch(`/api${path}`, {
      method,
      headers: {
        Authorization: `Bearer ${token}`,
        ...(body === undefined ? {} : { "Content-Type": "application/json" }),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const text = await response.text();
    const data = text ? JSON.parse(text) : null;
    if (!response.ok) {
      const error = data?.error ?? {};
      throw new ApiError(response.status, error.type ?? "HttpError", error.message ?? `请求失败（${response.status}）`);
    }
    return data as T;
  }

  const s = (sid: string) => `/sessions/${encodeURIComponent(sid)}`;

  return {
    info: () => call("GET", "/info"),
    settings: () => call("GET", "/settings"),
    applySettings: (settings) => call("PUT", "/settings", settings),
    workspaceDirectories: (path) => call("GET", `/settings/directories?${new URLSearchParams({ path })}`),
    sessions: (hidden) => call("GET", hidden ? "/sessions?hidden=true" : "/sessions"),
    createSession: (sessionId) => call("POST", "/sessions", sessionId ? { session_id: sessionId } : {}),
    renameSession: (sid, title) => call("PATCH", s(sid), { title }),
    deleteSession: (sid) => call("DELETE", s(sid)),
    setSessionHidden: (sid, hidden) => call("PUT", `${s(sid)}/visibility`, { hidden }),
    session: (sid) => call<SessionSnapshot>("GET", s(sid)).then(normalizeSnapshot),
    history: (sid, after = 0) => call("GET", `${s(sid)}/history?after=${after}`),
    subscribe(sid, onEvent, onState) {
      const source = new EventSource(`/api${s(sid)}/stream?token=${encodeURIComponent(token)}`);
      source.onopen = () => onState(true);
      source.onerror = () => onState(false);
      source.onmessage = (message) => {
        try {
          onEvent(JSON.parse(message.data) as StreamEvent);
        } catch {
          /* ignore malformed frames */
        }
      };
      return () => source.close();
    },
    send: (sid, text, reference) => call("POST", `${s(sid)}/messages`, {
      text,
      ...(reference ? { reference: serializeMemoryReference(reference) } : {}),
    }),
    resume: (sid, turnId) => call("POST", `${s(sid)}/resume`, { turn_id: turnId }),
    endTurn: (sid, turnId) => call("POST", `${s(sid)}/end-turn`, { turn_id: turnId }),
    retryCommit: (sid, draftTaskId) => call("POST", `${s(sid)}/commits/${encodeURIComponent(draftTaskId)}/retry`),
    answerQuestion: (sid, id, answer) =>
      call("POST", `${s(sid)}/questions/${encodeURIComponent(id)}/answer`, { answer }),
    cancelQuestion: (sid, id) =>
      call("POST", `${s(sid)}/questions/${encodeURIComponent(id)}/cancel`),
    decideApproval: (sid, id, approved, reason) =>
      call("POST", `${s(sid)}/approvals/${encodeURIComponent(id)}`, { approved, reason }),
    decideInlineEffect: (sid, id, decision, reason) =>
      call("POST", `${s(sid)}/approvals/${encodeURIComponent(id)}/effect`, { decision, reason }),
    decideEffect: (sid, id, answer) => call("POST", `${s(sid)}/effects/${encodeURIComponent(id)}`, { answer }),
    chapters: () => call("GET", "/chapters"),
    chapter: (n) => call("GET", `/chapters/${n}`),
    commits: () => call("GET", "/commits"),
    memoryChanges: (chapter) => call("GET", chapter === undefined ? "/memory/changes" : `/memory/changes?chapter=${encodeURIComponent(chapter)}`),
    memoryWiki: () => call("GET", "/memory/wiki"),
    memoryWikiDocument: (path) => call("GET", `/memory/wiki/document?path=${encodeURIComponent(path)}`),
    memoryEntity: (uid, worldId) => call("GET", `/memory/entity?uid=${encodeURIComponent(uid)}&world_id=${encodeURIComponent(worldId)}`),
    workspaceFiles: (path = "", query = "") => call("GET", `/workspace/files?${new URLSearchParams({ path, q: query })}`),
    workspaceFile: (path) => call("GET", `/workspace/file?${new URLSearchParams({ path })}`),
  };
}

/** `?mock` runs the UI against an in-memory backend for development. */
export const api: Api = new URLSearchParams(window.location.search).has("mock") ? createMockApi() : createHttpApi();
