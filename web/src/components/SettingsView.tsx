import { useEffect, useState, type FormEvent } from "react";
import { api } from "../api/client";
import type { RuntimeSettings, UpdateRuntimeSettings } from "../api/types";
import { WorkspacePicker } from "./WorkspacePicker";

const MODE_LABELS: Record<string, string> = {
  ask: "有风险的操作先询问",
  auto: "自动判断",
  manual: "逐项确认",
  bypass_permissions: "跳过常规审批",
};

const PROVIDERS: Record<string, { label: string; url?: string }> = {
  deepseek: { label: "DeepSeek", url: "https://api.deepseek.com/v1" },
  openai: { label: "OpenAI", url: "https://api.openai.com/v1" },
  compatible: { label: "其他 OpenAI 兼容服务" },
};

function editor(settings: RuntimeSettings): UpdateRuntimeSettings {
  const { uri, database, user } = settings.neo4j;
  return { workspace: settings.workspace ?? "", novel: settings.novel ?? "",
    provider: settings.provider, model: settings.model, base_url: settings.base_url,
    permission_mode: settings.pending_permission_mode ?? settings.permission_mode,
    neo4j: { uri, database, user } };
}

export function SettingsView({ onApplied }: { onApplied: () => Promise<void> }) {
  const [saved, setSaved] = useState<RuntimeSettings | null>(null);
  const [draft, setDraft] = useState<UpdateRuntimeSettings | null>(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState(false);
  const [picking, setPicking] = useState(false);

  useEffect(() => {
    let live = true;
    void api.settings().then((settings) => {
      if (!live) return;
      setSaved(settings);
      setDraft(editor(settings));
    }, (cause: Error) => live && setError(cause.message));
    return () => { live = false; };
  }, []);

  useEffect(() => {
    if (!saved?.pending_permission_mode) return;
    let live = true;
    const refresh = () => {
      void api.settings().then((settings) => {
        if (!live) return;
        const wasPending = saved.pending_permission_mode;
        setSaved(settings);
        // Keep a user's in-progress form intact while the deferred mode is
        // waiting.  Once it is applied, the effective settings become the new
        // form baseline and the rest of the page can refresh its host info.
        if (!settings.pending_permission_mode || settings.pending_permission_mode !== wasPending) {
          setDraft(editor(settings));
        }
        if (wasPending && !settings.pending_permission_mode) {
          setSuccess(true);
          void onApplied();
        }
      }).catch(() => undefined);
    };
    const timer = window.setInterval(refresh, 1000);
    return () => {
      live = false;
      window.clearInterval(timer);
    };
  }, [onApplied, saved?.pending_permission_mode]);

  function update(fields: Partial<UpdateRuntimeSettings>) {
    setDraft((current) => current && { ...current, ...fields });
    setSuccess(false);
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!draft || pending) return;
    setPending(true);
    setError("");
    setSuccess(false);
    try {
      const settings = await api.applySettings(draft);
      setSaved(settings);
      setDraft(editor(settings));
      if (!settings.pending_permission_mode) await onApplied();
      setSuccess(true);
    } catch (cause) {
      setError((cause as Error).message);
    } finally {
      setPending(false);
    }
  }

  return (
    <section className="web-settings" aria-label="运行设置">
      <h1>运行设置</h1>
      {error && <div className="form-error" role="alert">{error}</div>}
      {!draft || !saved ? <p className="muted">{error ? "设置暂不可读。" : "正在读取本机设置…"}</p> : (
        <form onSubmit={submit}>
          <fieldset disabled={pending}>
            <legend>工作区</legend>
            <div className="settings-grid">
              <div className="setting-field">
                <label className="setting-field">工作区目录
                  <input required list="recent-workspaces" value={draft.workspace}
                    placeholder="输入已有目录的完整路径" onChange={(event) => update({ workspace: event.target.value })} />
                </label>
                <button type="button" className="btn small workspace-picker-open"
                  onClick={() => setPicking(true)}>浏览目录</button>
                <datalist id="recent-workspaces">
                  {saved.recent_workspaces.map((path) => <option key={path} value={path} />)}
                </datalist>
              </div>
              <label className="setting-field">小说 ID
                <input required value={draft.novel} onChange={(event) => update({ novel: event.target.value })} />
              </label>
            </div>
          </fieldset>
          <fieldset disabled={pending}>
            <legend>模型</legend>
            <div className="settings-grid">
              <label className="setting-field">提供商
                <select value={draft.provider} onChange={(event) => {
                  const provider = event.target.value;
                  update({ provider, base_url: PROVIDERS[provider]?.url ?? draft.base_url, api_key: undefined });
                }}>
                  {!PROVIDERS[draft.provider] && <option value={draft.provider}>{draft.provider}</option>}
                  {Object.entries(PROVIDERS).map(([id, provider]) => <option key={id} value={id}>{provider.label}</option>)}
                </select>
              </label>
              <label className="setting-field">模型 ID
                <input required value={draft.model} onChange={(event) => update({ model: event.target.value })} />
              </label>
              <label className="setting-field">API 地址
                <input type="url" required value={draft.base_url} onChange={(event) => update({ base_url: event.target.value })} />
              </label>
              <label className="setting-field">API Key
                <input type="password" autoComplete="new-password" value={draft.api_key ?? ""}
                  placeholder={saved.api_key.configured ? "已配置，留空沿用" : "输入 API Key"}
                  onChange={(event) => update({ api_key: event.target.value || undefined })} />
              </label>
            </div>
          </fieldset>
          <fieldset disabled={pending}>
            <legend>权限</legend>
            <label className="setting-field">权限模式
              <select value={draft.permission_mode} onChange={(event) => update({ permission_mode: event.target.value })}>
                {saved.permission_modes.map((mode) => <option key={mode} value={mode}>{MODE_LABELS[mode] ?? mode} · {mode}</option>)}
              </select>
            </label>
            <p className="setting-status" role="status">
              当前生效：{MODE_LABELS[saved.permission_mode] ?? saved.permission_mode}
              {saved.pending_permission_mode && <>；本轮结束后切换为：{MODE_LABELS[saved.pending_permission_mode] ?? saved.pending_permission_mode}</>}
            </p>
          </fieldset>
          <fieldset disabled={pending}>
            <legend>Neo4j</legend>
            <div className="settings-grid">
              <label className="setting-field">Neo4j URI
                <input required value={draft.neo4j.uri} onChange={(event) => update({ neo4j: { ...draft.neo4j, uri: event.target.value } })} />
              </label>
              <label className="setting-field">数据库
                <input required value={draft.neo4j.database} onChange={(event) => update({ neo4j: { ...draft.neo4j, database: event.target.value } })} />
              </label>
              <label className="setting-field">用户名
                <input required value={draft.neo4j.user} onChange={(event) => update({ neo4j: { ...draft.neo4j, user: event.target.value } })} />
              </label>
              <label className="setting-field">Neo4j 密码
                <input type="password" autoComplete="new-password" value={draft.neo4j.password ?? ""}
                  placeholder={saved.neo4j.password.configured ? "已配置，留空沿用" : "输入密码"}
                  onChange={(event) => update({ neo4j: { ...draft.neo4j, password: event.target.value || undefined } })} />
              </label>
            </div>
          </fieldset>
          <div className="settings-submit">
            <button className="btn primary" disabled={pending}>{pending ? "正在应用…" : "保存并应用"}</button>
            {success && <span role="status">{saved.pending_permission_mode ? "权限模式将在当前任务结束后生效" : "设置已生效"}</span>}
          </div>
        </form>
      )}
      {picking && draft && <WorkspacePicker initial={draft.workspace} onClose={() => setPicking(false)}
        onChoose={(workspace) => { update({ workspace }); setPicking(false); }} />}
    </section>
  );
}
