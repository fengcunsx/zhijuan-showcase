import { useEffect, useRef, useState, type FormEvent } from "react";
import type { SessionSummary } from "../api/types";

export type SessionAction = { kind: "rename" | "delete"; session: SessionSummary };

export function SessionActionDialog({ action, onClose, onSubmit }: {
  action: SessionAction;
  onClose: () => void;
  onSubmit: (title: string) => Promise<void>;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [title, setTitle] = useState(action.session.title ?? action.session.session_id);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const rename = action.kind === "rename";
  useEffect(() => { dialog.current?.showModal(); }, []);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (saving || rename && !title.trim()) return;
    setSaving(true);
    setError("");
    try {
      await onSubmit(title.trim());
    } catch (cause) {
      setError((cause as Error).message);
      setSaving(false);
    }
  }

  return (
    <dialog ref={dialog} className="web-dialog" aria-labelledby="session-action-title"
      onCancel={(event) => { event.preventDefault(); if (!saving) onClose(); }}>
      <form onSubmit={submit}>
        <h2 id="session-action-title">{rename ? "会话改名" : "删除会话"}</h2>
        {rename ? <label className="setting-field">会话名称
          <input autoFocus maxLength={120} value={title} onChange={(event) => setTitle(event.target.value)} />
        </label> : <p>将「{action.session.title ?? action.session.session_id}」从列表移除，保留运行记录。</p>}
        {error && <p className="form-error" role="alert">{error}</p>}
        <div className="dialog-actions">
          <button type="button" className="btn" onClick={onClose} disabled={saving}>取消</button>
          <button className="btn primary" disabled={saving || rename && !title.trim()}>
            {saving ? "正在处理…" : rename ? "保存" : "删除会话"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
