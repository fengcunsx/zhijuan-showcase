import { useCallback, useEffect, useState, type ReactNode } from "react";
import { api } from "../api/client";
import type {
  MemoryChange,
  MemoryEntity,
  MemoryReference,
} from "../api/types";
import { useMemoryResource } from "../api/useMemoryResource";
import { WorkspaceFiles } from "./WorkspaceFiles";
import { PanelResizeHandle, usePanelWidth, widthPreference } from "./PanelResizeHandle";

export type MemorySelection = MemoryReference & {
  label: string;
  detail?: string;
};

interface MemoryWorkspaceProps {
  memoryRevision?: string;
  children: ReactNode;
  selection: MemorySelection | null;
  onSelect: (selection: MemorySelection) => void;
}

function shortId(uid: string) {
  return uid.length > 20 ? `${uid.slice(0, 10)}…${uid.slice(-6)}` : uid;
}

const COMPACT_MEMORY = "(max-width: 1080px)";

function sameSelection(a: MemorySelection | null, b: MemorySelection) {
  if (!a || a.kind !== b.kind) return false;
  if (a.kind === "change" && b.kind === "change") {
    return a.chapter === b.chapter && a.change_id === b.change_id;
  }
  if (a.kind === "wiki" && b.kind === "wiki") return a.path === b.path;
  return a.kind === "entity" && b.kind === "entity" && a.uid === b.uid && a.world_id === b.world_id;
}

function ChangeLogPanel({
  chapter,
  chosenChapter,
  chapters,
  changes,
  loading,
  error,
  selection,
  onChapter,
  onSelect,
  onEntity,
  resizeHandle,
}: {
  chapter: number | null;
  chosenChapter: number | null;
  chapters: number[];
  changes: MemoryChange[];
  loading: boolean;
  error: string;
  selection: MemorySelection | null;
  onChapter: (chapter: number | null) => void;
  onSelect: (selection: MemorySelection) => void;
  onEntity: (entity: { uid: string; name: string; world_id: string }) => void;
  resizeHandle: ReactNode;
}) {
  return (
    <section id="change-log-panel" className="memory-panel change-panel" aria-label="Change Log">
      <div className="memory-panel-head">
        <h2>Change Log</h2>
        <select
          aria-label="选择章节"
          className="memory-select"
          value={chosenChapter ?? ""}
          disabled={!chapters.length}
          onChange={(event) => onChapter(event.target.value ? Number(event.target.value) : null)}
        >
          <option value="">{chapters.length ? `最新 · 第 ${chapters[0]} 章` : "无章节"}</option>
          {chapters.map((item) => <option key={item} value={item}>第 {item} 章</option>)}
        </select>
      </div>
      {loading && !changes.length && <div className="memory-empty" role="status">载入变更…</div>}
      {error && <div className="memory-error">{error}</div>}
      {!loading && !error && !changes.length && <div className="memory-empty">
        {chapter === null ? "章节入库后会在这里显示变更。" : "这一章没有可显示的记忆变更。"}
      </div>}
      <div className="change-list">
        {chapter !== null && changes.map((change) => {
          const item: MemorySelection = {
            kind: "change",
            chapter,
            change_id: change.change_id,
            label: `第 ${chapter} 章 · ${change.text.slice(0, 34)}`,
            detail: change.text,
          };
          return (
            <article
              className={`change-card ${sameSelection(selection, item) ? "selected" : ""}`}
              key={change.change_id}
            >
              <button type="button" className="change-select" onClick={() => onSelect(item)}
                aria-pressed={sameSelection(selection, item)} title="引用这条变更到对话">
                <span>{change.text}</span>
                {change.cognition?.filter((item) => item.status !== "narrated").map((item, index) => (
                  <span key={index} className="memory-world">
                    {item.part} · {item.status === "claimed" ? `角色说法${item.speaker ? ` · ${item.speaker}` : ""}` : "推断"}
                  </span>
                ))}
                {change.world_id && change.world_id !== "W0" && <span className="memory-world">{change.world_id}</span>}
              </button>
              {change.cognition?.some((item) => item.status === "narrated") && (
                <details className="memory-cognition-details">
                  <summary>叙述来源</summary>
                  {change.cognition.filter((item) => item.status === "narrated").map((item, index) => (
                    <div key={index}>{item.part} · 旁白叙述</div>
                  ))}
                </details>
              )}
              {change.entities.length > 0 && (
                <div className="entity-chips">
                  {change.entities.map((entity) => (
                    <button type="button"
                      className="entity-chip"
                      key={`${entity.uid}:${entity.world_id}`}
                      onClick={(event) => {
                        event.stopPropagation();
                        onEntity(entity);
                      }}
                    >
                      <span className="entity-dot" />
                      {entity.name || "查看实体"}
                    </button>
                  ))}
                </div>
              )}
            </article>
          );
        })}
      </div>
      {resizeHandle}
    </section>
  );
}

function propertyValue(value: unknown): string {
  if (Array.isArray(value)) return value.map(propertyValue).join("、");
  if (value !== null && typeof value === "object") {
    if ("values" in value) return propertyValue(value.values);
    if ("candidates" in value) return propertyValue(value.candidates);
    return JSON.stringify(value);
  }
  return value === null ? "—" : String(value);
}

function EntityPanel({ entity, loading, error, onBack, onReference }: {
  entity: MemoryEntity | null; loading: boolean; error: string;
  onBack: () => void; onReference: (selection: MemorySelection) => void;
}) {
  return (
    <div className="entity-inspector">
      <div className="entity-nav">
        <button className="memory-link" onClick={onBack}>返回文件</button>
        {entity && <button className="memory-link" onClick={() => onReference({
          kind: "entity", uid: entity.uid, world_id: entity.world_id, label: entity.name,
        })}>引用到对话</button>}
      </div>
      {loading && <div className="memory-empty">读取实体…</div>}
      {error && <div className="memory-error">{error}</div>}
      {entity && !error && <>
      <div className="entity-inspector-head">
        <div>
          <h3>{entity.name}</h3>
          <span className="memory-muted">{entity.type} · {entity.world_id}</span>
        </div>
      </div>
      {entity.summary && <p className="entity-summary">{entity.summary}</p>}
      {Object.keys(entity.properties).length > 0 && (
        <div className="entity-section">
          <div className="entity-section-title">属性</div>
          {Object.entries(entity.properties).map(([key, value]) => (
            <div className="entity-property" key={key}><span>{key}</span><strong>{propertyValue(value)}</strong></div>
          ))}
        </div>
      )}
      {entity.relations.length > 0 && (
        <div className="entity-section">
          <div className="entity-section-title">关系</div>
          {entity.relations.map((relation) => (
            <div className="entity-relation" key={`${relation.uid}:${relation.relation}`}>
              <span>{relation.relation}</span>
              <strong>{relation.type === "incoming" ? `${relation.name} → ${entity.name}`
                : relation.type === "outgoing" ? `${entity.name} → ${relation.name}` : relation.name}</strong>
            </div>
          ))}
        </div>
      )}
      <div className="entity-uid" title={entity.uid}>{shortId(entity.uid)}</div>
      </>}
    </div>
  );
}

export function MemoryWorkspace({ memoryRevision = "", children, selection, onSelect }: MemoryWorkspaceProps) {
  const [leftOpen, setLeftOpen] = useState(() => !window.matchMedia(COMPACT_MEMORY).matches);
  const [rightOpen, setRightOpen] = useState(() => !window.matchMedia(COMPACT_MEMORY).matches);
  const [chosenChapter, setChapter] = useState<number | null>(null);
  const [filePath, setFilePath] = useState<string | null>(null);
  const [entityRef, setEntityRef] = useState<{ uid: string; world_id: string } | null>(null);
  const changeWidth = usePanelWidth("novelagi-change-panel-width", 172, 480);
  const fileWidth = usePanelWidth("novelagi-file-panel-width", 200, 680);

  const loadChanges = useCallback(() => api.memoryChanges(chosenChapter ?? undefined), [chosenChapter]);
  const changes = useMemoryResource(leftOpen ? loadChanges : null, memoryRevision);
  const [knownChapters, setKnownChapters] = useState<number[]>([]);
  useEffect(() => {
    if (changes.data) setKnownChapters(changes.data.chapters);
  }, [changes.data]);
  const loadEntity = useCallback(() => api.memoryEntity(entityRef!.uid, entityRef!.world_id), [entityRef]);
  const entity = useMemoryResource(rightOpen && entityRef ? loadEntity : null, memoryRevision);

  useEffect(() => {
    const media = window.matchMedia(COMPACT_MEMORY);
    const closePanels = (event: MediaQueryListEvent) => {
      if (event.matches) {
        setLeftOpen(false);
        setRightOpen(false);
      }
    };
    media.addEventListener("change", closePanels);
    return () => media.removeEventListener("change", closePanels);
  }, []);

  function toggleLeft() {
    if (!leftOpen && window.matchMedia(COMPACT_MEMORY).matches) setRightOpen(false);
    setLeftOpen(!leftOpen);
  }

  function toggleRight() {
    if (!rightOpen && window.matchMedia(COMPACT_MEMORY).matches) setLeftOpen(false);
    if (!rightOpen) setEntityRef(null);
    setRightOpen(!rightOpen);
  }

  function inspectEntity(item: { uid: string; world_id: string }) {
    if (window.matchMedia(COMPACT_MEMORY).matches) setLeftOpen(false);
    setEntityRef({ uid: item.uid, world_id: item.world_id });
    setRightOpen(true);
  }

  function reference(item: MemorySelection) {
    onSelect(item);
    if (window.matchMedia(COMPACT_MEMORY).matches) {
      setLeftOpen(false);
      setRightOpen(false);
    }
  }

  return (
    <div className={`memory-layout ${leftOpen ? "left-open" : ""} ${rightOpen ? "right-open" : ""}`}
      style={{ ...widthPreference("--preferred-change-width", changeWidth.width),
        ...widthPreference("--preferred-file-width", fileWidth.width) }}>
      <div className="memory-toolbar" aria-label="记忆侧栏">
        <button className="memory-toggle" onClick={toggleLeft} aria-expanded={leftOpen}>Change Log</button>
        <button className="memory-toggle" onClick={toggleRight} aria-expanded={rightOpen}>
          {rightOpen && entityRef ? "实体详情" : "工作区文件"}
        </button>
      </div>
      {leftOpen && (
        <ChangeLogPanel chapter={changes.data?.chapter ?? chosenChapter} chosenChapter={chosenChapter}
          chapters={changes.data?.chapters ?? knownChapters} changes={changes.data?.changes ?? []}
          loading={changes.loading} error={changes.error}
          selection={selection} onChapter={setChapter} onSelect={reference} onEntity={inspectEntity}
          resizeHandle={<PanelResizeHandle panel={changeWidth} controls="change-log-panel" label="调整 Change Log 宽度" edge="end" />} />
      )}
      <div className="memory-center">{children}</div>
      {rightOpen && (
        <aside id="workspace-file-panel" className="memory-right-stack">
          {entityRef ? (
            <EntityPanel entity={entity.data} loading={entity.loading} error={entity.error}
              onBack={() => setEntityRef(null)} onReference={reference} />
          ) : (
            <WorkspaceFiles revision={memoryRevision} active={filePath} onOpen={setFilePath} onClose={() => setFilePath(null)}
              onReference={(path, label) => reference({ kind: "file", path, label, detail: path })} />
          )}
          <PanelResizeHandle panel={fileWidth} controls="workspace-file-panel" label="调整工作区面板宽度" edge="start" />
        </aside>
      )}
    </div>
  );
}
