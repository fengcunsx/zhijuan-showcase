import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import { useMemoryResource } from "../api/useMemoryResource";

export function WorkspacePicker({ initial, onChoose, onClose }: {
  initial: string; onChoose: (path: string) => void; onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [location, setLocation] = useState(initial);
  const load = useCallback(() => api.workspaceDirectories(location), [location]);
  const listing = useMemoryResource(load, "");
  useEffect(() => { dialog.current?.showModal(); }, []);
  return (
    <dialog ref={dialog} className="web-dialog workspace-picker" aria-label="选择工作区目录"
      onCancel={(event) => { event.preventDefault(); onClose(); }}>
      <h2>选择工作区</h2>
      {listing.loading && <p className="muted">正在读取目录…</p>}
      {listing.error && <p className="form-error" role="alert">{listing.error}</p>}
      {listing.error && location && <button type="button" className="btn" onClick={() => setLocation("")}>打开默认目录</button>}
      {listing.data && <div className="picker-list">
        <p title={listing.data.path}>{listing.data.path}</p>
        {listing.data.parent && <button type="button" className="file-row"
          onClick={() => setLocation(listing.data!.parent!)}>‹ 上一级</button>}
        {listing.data.entries.map((entry) => <button type="button" className="file-row"
          key={entry.path} onClick={() => setLocation(entry.path)}><span aria-hidden="true">›</span><span>{entry.name}</span></button>)}
      </div>}
      <div className="dialog-actions">
        <button type="button" className="btn" onClick={onClose}>取消</button>
        <button type="button" className="btn primary" disabled={!listing.data}
          onClick={() => onChoose(listing.data!.path)}>使用此目录</button>
      </div>
    </dialog>
  );
}
