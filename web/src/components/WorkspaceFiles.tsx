import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type { WorkspaceEntry } from "../api/types";
import { useMemoryResource } from "../api/useMemoryResource";
import { Markdown } from "./Markdown";

interface TreeProps {
  revision: string;
  active: string | null;
  onOpen: (path: string) => void;
}

function FileRow({ entry, active, onOpen, search = false }: {
  entry: WorkspaceEntry; active: string | null; onOpen: (path: string) => void; search?: boolean;
}) {
  return (
    <button className="file-row" title={entry.path}
      aria-current={active === entry.path ? "true" : undefined}
      onClick={() => onOpen(entry.path)}>
      <span aria-hidden="true" className="file-icon">▤</span>
      <span>{search ? entry.path : entry.name}</span>
    </button>
  );
}

function Directory({ entry, ...tree }: TreeProps & { entry: WorkspaceEntry }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button className="file-row file-folder" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span aria-hidden="true" className="file-icon">{open ? "⌄" : "›"}</span>
        <strong>{entry.name}</strong>
      </button>
      {open && <div className="file-children"><FileTree {...tree} path={entry.path} query="" /></div>}
    </>
  );
}

function FileTree({ path, query, ...tree }: TreeProps & { path: string; query: string }) {
  const load = useCallback(() => api.workspaceFiles(path, query), [path, query]);
  const listing = useMemoryResource(load, tree.revision);
  if (listing.error) return <div className="memory-error" role="alert">{listing.error}</div>;
  if (!listing.data) return <div className="memory-empty">正在读取目录…</div>;
  const { entries, truncated } = listing.data;
  return (
    <div className="file-tree">
      {entries.map((entry) => entry.kind === "directory"
        ? <Directory key={entry.path} entry={entry} {...tree} />
        : <FileRow key={entry.path} entry={entry} active={tree.active} onOpen={tree.onOpen} search={Boolean(query)} />)}
      {!entries.length && <div className="memory-empty">{query ? "没有匹配的文件" : "目录里没有可预览的文件"}</div>}
      {truncated && <div className="memory-empty">结果较多，可输入更具体的名称。</div>}
    </div>
  );
}

export function WorkspaceFiles({ revision, active, onOpen, onClose, onReference }: TreeProps & {
  onClose: () => void;
  onReference: (path: string, name: string) => void;
}) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("");
  const [showTree, setShowTree] = useState(true);
  const search = useRef<HTMLInputElement>(null);
  const load = useCallback(() => api.workspaceFile(active!), [active]);
  const document = useMemoryResource(active ? load : null, revision);
  const name = document.data?.name ?? active?.split("/").at(-1);
  useEffect(() => {
    const timer = window.setTimeout(() => setFilter(query.trim()), 180);
    return () => window.clearTimeout(timer);
  }, [query]);

  return (
    <section className={`workspace-files ${active ? "has-document" : ""}`} aria-label="工作区文件">
      <div className="memory-panel-head">
        <h2>工作区文件</h2>
        {active && <button className="memory-link" aria-expanded={showTree}
          onClick={() => setShowTree(!showTree)}>{showTree ? "收起目录" : "打开目录"}</button>}
      </div>
      <div className={`workspace-file-body ${showTree ? "with-tree" : ""}`}>
        <div className="workspace-directory" hidden={!showTree}>
          <input ref={search} className="file-search" type="search" placeholder="筛选文件" aria-label="筛选文件"
            maxLength={120} value={query} onChange={(event) => setQuery(event.target.value)} />
          <FileTree revision={revision} active={active} onOpen={onOpen} path="" query={filter} />
        </div>
        {active && <article className="workspace-document" aria-label="文件预览">
          <div className="workspace-document-head">
            <span title={active}>{name}</span>
            {document.data && <button className="memory-link"
              onClick={() => onReference(document.data!.path, document.data!.name)}>引用到对话</button>}
            <button className="memory-link workspace-close-file" type="button" aria-label="关闭文件" title="关闭文件"
              onClick={() => {
                setShowTree(true);
                onClose();
                window.requestAnimationFrame(() => search.current?.focus());
              }}>×</button>
          </div>
          {document.error && <div className="memory-error" role="alert">{document.error}</div>}
          {document.loading && !document.data && <div className="memory-empty">正在打开文件…</div>}
          {document.data && <div className="workspace-document-text">
            {document.data.path.endsWith(".md")
              ? <Markdown text={document.data.text} hideProjectMemoryMarkers={document.data.path === "memory/memory.md"} />
              : <pre>{document.data.text}</pre>}
            {document.data.truncated && <p className="muted">文件较长，当前显示前 512 KiB。</p>}
          </div>}
        </article>}
      </div>
    </section>
  );
}
