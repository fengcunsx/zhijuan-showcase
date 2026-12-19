// In-memory backend for UI development (`?mock`). Shapes follow types.ts;
// behaviour is a rough imitation of the host, not a specification.
import type { Api } from "./client";
import type {
  ApprovalPrompt,
  ChapterDetail,
  ChatRecord,
  Effects,
  MemoryChange,
  MemoryEntity,
  MemoryReference,
  Operation,
  RuntimeSettings,
  SequencedRecord,
  SessionSummary,
  StreamEvent,
  TurnRecord,
} from "./types";

interface MockSession {
  summary: SessionSummary;
  records: SequencedRecord[];
  activeTurn: string | null;
  prompts: ApprovalPrompt[];
  effects: Effects | null;
  busy: Operation | null;
  listeners: Set<(event: StreamEvent) => void>;
  turnSeq: number;
}

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
const now = () => new Date().toISOString();

const CHAPTERS: ChapterDetail[] = [
  {
    chapter: 1,
    volume: 1,
    committed_at: "2026-10-21T10:00:00+08:00",
    title: "雨夜来客",
    word_count: 0,
    status: "completed",
    text: "雨从傍晚一直下到深夜。\n\n沈砚把最后一盏灯拧暗，正要关上铺门，门外忽然传来三声叩响，不轻不重，像是算好了节拍。\n\n他犹豫片刻，拉开门闩。檐下站着一个披蓑衣的老人，怀里抱着一只用油布裹紧的木匣。\n\n“掌柜的，”老人的声音沙哑，“这东西，只有你能修。”",
  },
  {
    chapter: 2,
    volume: 1,
    committed_at: "2026-10-22T10:00:00+08:00",
    title: "木匣里的钟",
    word_count: 0,
    status: "completed",
    text: "木匣打开时，一股陈年的樟木味散了出来。\n\n里面躺着一座巴掌大的座钟，铜壳上刻满细密的纹路，指针停在三点十七分。\n\n沈砚伸手去碰，指尖刚触到钟面，耳边便响起一声极轻的“嗒”。",
  },
  {
    chapter: 3,
    volume: 1,
    committed_at: "2026-10-23T10:00:00+08:00",
    title: "停住的时间",
    word_count: 0,
    status: "unverified",
    text: "第二天清晨，沈砚发现铺子里所有的钟都停在了三点十七分。",
  },
].map((chapter) => ({ ...chapter, word_count: chapter.text.replace(/\s/g, "").length }));

const MEMORY_CHANGES: Record<number, MemoryChange[]> = {
  1: [
    {
      change_id: "ch1-entity-shenyan",
      kind: "EntityCreated",
      text: "建立人物「沈砚」，钟表铺掌柜。",
      world_id: "W0",
      entities: [{ uid: "entity-shenyan", name: "沈砚", world_id: "W0" }],
    },
    {
      change_id: "ch1-foreshadow-clock",
      kind: "WikiMemoryChanged",
      text: "记录伏笔「三点十七分的铜钟」，尚未兑现。",
      world_id: "W0",
      entities: [{ uid: "entity-clock", name: "三点十七分的铜钟", world_id: "W0" }],
    },
  ],
  2: [
    {
      change_id: "ch2-event-touch-clock",
      kind: "EventCreated",
      text: "沈砚触碰铜钟后听见异响，事件时间记录为第二章。",
      world_id: "W0",
      entities: [
        { uid: "entity-shenyan", name: "沈砚", world_id: "W0" },
        { uid: "entity-clock", name: "三点十七分的铜钟", world_id: "W0" },
      ],
    },
  ],
  3: [
    {
      change_id: "ch3-storyline-time-stop",
      kind: "WikiMemoryChanged",
      text: "故事线推进到「所有的钟停在三点十七分」。",
      world_id: "W0",
      entities: [{ uid: "entity-clock", name: "三点十七分的铜钟", world_id: "W0" }],
    },
  ],
};

const WIKI_ENTRIES = [
  { path: "storylines/main.json", title: "铜钟与停住的时间", section: "故事线" },
  { path: "foreshadowing/clock.json", title: "三点十七分的铜钟", section: "伏笔" },
  { path: "memory.md", title: "小说记忆笔记", section: "记忆笔记" },
];

const WIKI_DOCUMENTS: Record<string, { path: string; title: string; section: string; text: string }> = {
  "storylines/main.json": {
    path: "storylines/main.json",
    title: "铜钟与停住的时间",
    section: "故事线",
    text: "沈砚接下木匣，逐步发现铜钟与时间异常有关。\n\n当前进度：第三章，所有的钟停在三点十七分。",
  },
  "foreshadowing/clock.json": {
    path: "foreshadowing/clock.json",
    title: "三点十七分的铜钟",
    section: "伏笔",
    text: "老人交来的铜钟停在三点十七分。第 3 章出现了同一时间的异常，伏笔仍需继续追踪。",
  },
  "memory.md": {
    path: "memory.md",
    title: "小说记忆笔记",
    section: "记忆笔记",
    text: "沈砚是钟表铺掌柜。老人知道他的身份，并说只有他能修复木匣里的铜钟。",
  },
};

const MEMORY_ENTITIES: Record<string, MemoryEntity> = {
  "entity-shenyan": {
    uid: "entity-shenyan",
    name: "沈砚",
    type: "人物",
    summary: "雨夜经营钟表铺的年轻掌柜。",
    world_id: "W0",
    properties: { 职业: "钟表铺掌柜", 初次出场: "ch.1" },
    relations: [{ uid: "entity-clock", name: "三点十七分的铜钟", type: "outgoing", relation: "保管" }],
  },
  "entity-clock": {
    uid: "entity-clock",
    name: "三点十七分的铜钟",
    type: "物品",
    summary: "停在三点十七分、会引发时间异常的铜钟。",
    world_id: "W0",
    properties: { 状态: "停在三点十七分", 来源: "老人交付" },
    relations: [{ uid: "entity-shenyan", name: "沈砚", type: "incoming", relation: "保管" }],
  },
};

export function createMockApi(): Api {
  const sessions = new Map<string, MockSession>();
  const hiddenSessions = new Set<string>();
  let runtimeSettings: RuntimeSettings = {
    workspace: "story/demo", novel: "novel-demo", provider: "deepseek", model: "deepseek-flash",
    base_url: "https://api.deepseek.com/v1", api_key: { configured: true },
    permission_mode: "ask", permission_modes: ["ask", "auto", "manual", "bypass_permissions"],
    neo4j: { uri: "bolt://127.0.0.1:7687", database: "neo4j", user: "neo4j", password: { configured: true } },
    recent_workspaces: ["story/demo"], connected: true,
  };

  function make(id: string, minutesAgo: number): MockSession {
    const at = new Date(Date.now() - minutesAgo * 60_000).toISOString();
    const session: MockSession = {
      summary: { session_id: id, created_at: at, has_unfinished_turn: false, last_record_at: at },
      records: [],
      activeTurn: null,
      prompts: [],
      effects: null,
      busy: null,
      listeners: new Set(),
      turnSeq: 0,
    };
    sessions.set(id, session);
    return session;
  }

  const first = make("session-main", 90);
  first.records.push({
    seq: 1,
    record: turn(first, "你好，帮我回顾一下前两章的主线。", {
      reply:
        "前两章的主线是：\n\n1. **第 1 章**：雨夜，老人把一只木匣交给钟表铺掌柜沈砚。\n2. **第 2 章**：木匣里是一座停在 3:17 的铜钟，沈砚触碰后听到异响。\n\n伏笔：老人说“只有你能修”，身份尚未揭示。",
      calls: 2,
    }),
  });
  first.summary.last_record_at = new Date(Date.now() - 80 * 60_000).toISOString();
  const second = make("session-recon", 300);
  second.effects = {
    event: "effects",
    obligations: [
      {
        binding: {
          reconciliation_id: "rec-ch3-commit",
          reason: "入库进程在写入第 3 章时被中断，无法确认写入是否完成",
          waivable: true,
          resolvable: true,
        },
        waived: false,
        detail: "第 3 章入库结果未知：请核对 workspace 中第 3 章是否已存在。",
      },
    ],
    waiver_notices: [
      { id: "notice-uncertain-write", digest: "sha256:3f2a…", text: "放弃对账意味着接受第 3 章可能重复写入或缺失的风险。" },
    ],
  };

  function turn(
    session: MockSession,
    input: string,
    options: Partial<TurnRecord> & { calls?: number } = {},
  ): TurnRecord {
    session.turnSeq += 1;
    const { calls = 1, ...rest } = options;
    return {
      event: "turn",
      session: session.summary.session_id,
      input,
      elapsed_seconds: 3.2 + calls * 1.7,
      model_calls: Array.from({ length: calls }, (_, i) => ({
        requested_model: "deepseek-flash",
        response_model: "deepseek-flash",
        elapsed_seconds: 1.6 + i * 0.4,
        usage: { prompt_tokens: 8200 + i * 900, completion_tokens: 420 + i * 60 },
        purpose: "main",
        phase: "turn",
      })),
      session_id: session.summary.session_id,
      turn_id: `turn-${session.turnSeq}`,
      status: "responded",
      reply: "",
      reply_message_id: `reply-${session.turnSeq}`,
      pending_approval_ids: [],
      active_task_ids: [],
      error: null,
      approval_prompts: [],
      effects: null,
      message: "",
      approval: null,
      ...rest,
    };
  }

  function get(sid: string): MockSession {
    const session = sessions.get(sid);
    if (!session) throw new Error("会话不存在");
    return session;
  }

  function emit(session: MockSession, event: StreamEvent) {
    session.listeners.forEach((listener) => listener(event));
  }

  function push(session: MockSession, record: ChatRecord) {
    const seq = (session.records.at(-1)?.seq ?? 0) + 1;
    session.records.push({ seq, record });
    session.summary.last_record_at = now();
    emit(session, { type: "record", seq, record });
  }

  function setBusy(session: MockSession, operation: Operation | null) {
    session.busy = operation;
    emit(session, { type: "busy", busy: operation !== null, operation });
  }

  async function run(session: MockSession, operation: Operation, body: () => Promise<void>) {
    if (session.busy) throw Object.assign(new Error("会话正忙，请等当前操作结束"), { status: 409 });
    setBusy(session, operation);
    void (async () => {
      try {
        await body();
      } finally {
        session.summary.has_unfinished_turn = session.activeTurn !== null;
        setBusy(session, null);
      }
    })();
    return { operation_id: `op-${Math.random().toString(36).slice(2, 8)}` };
  }

  async function progress(session: MockSession, lines: string[]) {
    for (const text of lines) {
      await wait(500);
      emit(session, { type: "progress", text });
    }
  }

  return {
    async info() {
      return { novel_id: runtimeSettings.novel ?? "", workspace: runtimeSettings.workspace ?? "",
        model: runtimeSettings.model, permission_mode: runtimeSettings.permission_mode, version: "0.1.0",
        provider: runtimeSettings.provider, configured: runtimeSettings.connected };
    },
    async settings() {
      return runtimeSettings;
    },
    async workspaceDirectories(path) {
      return { path: path || "story", parent: path ? "story" : null,
        entries: [{ path: "story/demo", name: "demo" }] };
    },
    async applySettings({ api_key, neo4j, ...update }) {
      const { password, ...graph } = neo4j;
      runtimeSettings = { ...runtimeSettings, ...update,
        api_key: { configured: Boolean(api_key) || runtimeSettings.api_key.configured },
        neo4j: { ...graph, password: { configured: Boolean(password) || runtimeSettings.neo4j.password.configured } },
        recent_workspaces: [...new Set([update.workspace, ...runtimeSettings.recent_workspaces])],
      };
      return runtimeSettings;
    },
    async sessions(hidden = false) {
      return [...sessions.values()].filter((s) => hiddenSessions.has(s.summary.session_id) === hidden)
        .map((s) => ({ ...s.summary }));
    },
    async createSession(sessionId) {
      const id = sessionId || `session-${Math.random().toString(36).slice(2, 8)}`;
      return { ...make(id, 0).summary };
    },
    async renameSession(sid, title) {
      get(sid).summary.title = title;
    },
    async deleteSession(sid) {
      if (get(sid).busy) throw new Error("会话正在运行");
      sessions.delete(sid);
    },
    async setSessionHidden(sid, hidden) {
      get(sid);
      if (hidden) hiddenSessions.add(sid);
      else hiddenSessions.delete(sid);
    },
    async session(sid) {
      const s = get(sid);
      return {
        session_id: sid,
        active_turn_id: s.activeTurn,
        busy: s.busy !== null,
        operation: s.busy,
        approval_prompts: s.prompts,
        effects: s.effects,
        chapter_status: s.activeTurn ? "第 3 章：草稿已提交，等待你审阅。" : "",
        chapter_commits: [],
        recovery: s.activeTurn ? {
          turn_id: s.activeTurn,
          phase: s.prompts.length ? "approval" : "resume",
          message: s.prompts.length ? "等待审批。" : "可以从当前轮次继续。",
          can_resume: !s.prompts.length && !s.effects?.obligations.length,
        } : null,
      };
    },
    async history(sid, after = 0) {
      return get(sid).records.filter((r) => r.seq > after);
    },
    subscribe(sid, onEvent, onState) {
      const s = get(sid);
      s.listeners.add(onEvent);
      setTimeout(() => onState(true), 50);
      return () => s.listeners.delete(onEvent);
    },
    send(sid, text, reference?: MemoryReference) {
      const s = get(sid);
      void reference;
      return run(s, "message", async () => {
        if (/写|起草|第.章/.test(text)) {
          await progress(s, ["主模型：读取第 2 章结尾与大纲…", "主模型：准备启动章节起草任务"]);
          const prompt: ApprovalPrompt = {
            approval_id: `approval-draft-${s.turnSeq + 1}`,
            capability_id: "chapter.draft.start",
            resource_scope: ["novel-demo/chapter/4"],
            summary: "启动第 4 章起草：会派出 executor 写作，并写入 drafts/ 目录。",
            parameter_preview: '{\n  "chapter": 4,\n  "brief": "沈砚尝试拨动铜钟指针，发现时间倒流了一分钟"\n}',
          };
          const record = turn(s, text, {
            status: "paused_permission",
            reply: "",
            reply_message_id: null,
            pending_approval_ids: [prompt.approval_id],
            approval_prompts: [prompt],
            calls: 2,
          });
          s.prompts = [prompt];
          s.activeTurn = record.turn_id;
          push(s, record);
        } else if (/失败|报错/.test(text)) {
          await progress(s, ["主模型：调用中…"]);
          const record = turn(s, text, {
            status: "paused_user",
            reply: "",
            reply_message_id: null,
            error: { message: "模型服务返回 503，连接被重置", code: "provider_unavailable", provider: "deepseek" },
            message: "运行中止：模型服务返回 503\n可以输入 `/resume` 重试，或在重试后换个问法。",
          });
          s.activeTurn = record.turn_id;
          push(s, record);
        } else {
          await progress(s, ["主模型：思考中…"]);
          push(
            s,
            turn(s, text, {
              reply: `收到。关于「${text.slice(0, 20)}」：\n\n这是离线演示回复。真实宿主会在这里给出 MainAgent 的回答，长回复支持 **加粗**、列表和 \`代码\`。`,
            }),
          );
          if (/记忆|修改|纠正|伏笔|故事线/.test(text)) {
            emit(s, { type: "memory_updated", revision: `mock-${Date.now()}` });
          }
        }
      });
    },
    resume(sid, turnId) {
      const s = get(sid);
      if (s.activeTurn !== turnId) return Promise.reject(Object.assign(new Error("当前轮次已变化"), { status: 409 }));
      return run(s, "resume", async () => {
        await progress(s, ["主模型：重试中…"]);
        s.activeTurn = null;
        s.prompts = [];
        push(s, turn(s, "/resume", { reply: "重试成功。刚才的问题我已经处理完了。" }));
      });
    },
    async endTurn(sid, turnId) {
      const s = get(sid);
      if (s.activeTurn !== turnId) throw Object.assign(new Error("当前轮次已变化"), { status: 409 });
      s.activeTurn = null;
      s.prompts = [];
      push(s, turn(s, "/end-turn", {
        status: "failed",
        reply: "本轮已结束。你可以重新开始一个新的请求。",
      }));
      return { turn_id: turnId, status: "ended" as const };
    },
    async retryCommit() {
      throw Object.assign(new Error("没有可重试的章节入库请求"), { status: 409 });
    },
    async answerQuestion() {
      throw new Error("演示会话没有待回答的问题。");
    },
    async cancelQuestion() {
      throw new Error("演示会话没有待回答的问题。");
    },
    decideApproval(sid, approvalId, approved, reason) {
      const s = get(sid);
      return run(s, "approval", async () => {
        s.prompts = [];
        const decision = { approval_id: approvalId, approved, reason };
        if (approved) {
          await progress(s, ["章节 4：executor 已启动", "章节 4：起草中（约 3000 字）…", "章节 4：硬检查通过，进入审阅"]);
        }
        s.activeTurn = null;
        push(
          s,
          turn(s, `/${approved ? "approve" : "reject"} ${approvalId} ${reason}`.trim(), {
            approval: decision,
            reply: approved ? "第 4 章草稿已完成并通过硬检查，你可以在「章节」里查看。" : "好的，已取消起草。需要调整简报吗？",
            calls: approved ? 4 : 1,
          }),
        );
      });
    },
    decideInlineEffect(sid, approvalId, decision, reason) {
      const s = get(sid);
      return run(s, "approval", async () => {
        s.activeTurn = null;
        s.prompts = [];
        push(s, turn(s, `/tool-effect ${approvalId} ${decision}`, {
          approval: { approval_id: approvalId, approved: decision === "confirm_effect", reason, inline_effect_decision: decision },
          reply: "我会根据这次工具对账的结论重新安排后续步骤。",
        }));
      });
    },
    decideEffect(sid, reconciliationId, answer) {
      const s = get(sid);
      return run(s, "effect", async () => {
        await wait(400);
        s.effects = null;
        push(s, {
          event: "effect_decision",
          session: sid,
          input: `/effect ${reconciliationId}`,
          elapsed_seconds: 0.4,
          model_calls: [],
          decision: answer as unknown as Record<string, unknown>,
          outcome: { reconciliation_id: reconciliationId, outcome: answer.kind === "WAIVE" ? "WAIVED" : "RESOLVED" },
          message: "对账已记录；可用 /resume 恢复仍在等待的轮次。",
        });
      });
    },
    async chapters() {
      return CHAPTERS.map(({ text: _text, ...rest }) => rest);
    },
    async chapter(n) {
      const found = CHAPTERS.find((c) => c.chapter === n);
      if (!found) throw new Error("章节不存在");
      return found;
    },
    async commits() {
      return [{ chapter: 3, status: "completed", phase: "FINALIZED", draft_task_id: "sample-3",
        source_session: "", message: "", can_retry: false }];
    },
    async memoryChanges(chapter) {
      const chapters = CHAPTERS.map((item) => item.chapter).sort((a, b) => b - a);
      const selected = chapter ?? chapters[0] ?? null;
      return { chapter: selected, chapters, changes: selected === null ? [] : MEMORY_CHANGES[selected] ?? [] };
    },
    async memoryWiki() {
      return { entries: WIKI_ENTRIES };
    },
    async memoryWikiDocument(path) {
      const document = WIKI_DOCUMENTS[path];
      if (!document) throw new Error("Wiki 文档不存在");
      return document;
    },
    async memoryEntity(uid, _worldId) {
      const entity = MEMORY_ENTITIES[uid];
      if (!entity) throw new Error("实体不存在");
      return entity;
    },
    async workspaceFiles(path = "", query = "") {
      const files = [...Object.keys(WIKI_DOCUMENTS), ...CHAPTERS.map((item) =>
        `chapters/vol001/${String(item.chapter).padStart(4, "0")}.md`)];
      const prefix = path ? `${path}/` : "";
      const entries = new Map<string, { path: string; name: string; kind: "directory" | "file" }>();
      for (const file of files) {
        if (!file.startsWith(prefix) || (query && !file.toLowerCase().includes(query.toLowerCase()))) continue;
        const remainder = file.slice(prefix.length);
        const name = query ? remainder.split("/").pop()! : remainder.split("/")[0];
        const kind = !query && remainder.includes("/") ? "directory" : "file";
        const key = query ? file : prefix + name;
        entries.set(key, { path: key, name, kind });
      }
      return { path, entries: [...entries.values()], truncated: false };
    },
    async workspaceFile(path) {
      const name = path.split("/").pop()!;
      const chapter = CHAPTERS.find((item) => path === `chapters/vol001/${String(item.chapter).padStart(4, "0")}.md`);
      const text = WIKI_DOCUMENTS[path]?.text ?? chapter?.text;
      if (text == null) throw new Error("文件不存在");
      return { name, path, text, truncated: false };
    },
  };
}
