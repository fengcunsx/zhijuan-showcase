"""Apply Web settings by replacing the idle host and its worker composition."""

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from main_agent.chat_security import SecretRedactor
from web_host.contracts import HostError
from web_host.host import WebHost
from web_host.settings import SettingsError, WebSettings, WebSettingsStore


class WebConfiguration:
    """Own the settings snapshot used to build the current local host."""

    def __init__(self, store: WebSettingsStore, current: WebSettings,
                 build_host: Callable[[WebSettings], WebHost]) -> None:
        self._store = store
        self.current = current
        self._build_host = build_host
        # Store a deferred mode separately so restarting during an approval
        # can restore the host with its effective mode.
        self._pending_permission_mode: str | None = store.load_pending_permission_mode()
        self._host_attach: Callable[[WebHost | None], None] | None = None
        self._active_host: WebHost | None = None
        self._lock = asyncio.Lock()

    @property
    def pending_permission_mode(self) -> str | None:
        """Return the requested mode waiting for the current work to finish."""
        return self._pending_permission_mode

    @property
    def reconfiguring(self) -> bool:
        """Expose the shared settings lock to host-route admission."""
        return self._lock.locked()

    def bind_host(self, host: WebHost | None,
                  attach: Callable[[WebHost | None], None]) -> None:
        """Bind the active host so deferred settings can be applied on idle.

        The ASGI application owns the host reference.  This method only gives
        the configuration object a safe callback for replacing that reference
        and installs the callback on each host, including later replacements.
        """
        self._host_attach = attach
        self._active_host = host
        self._prepare_host(host)

    def _prepare_host(self, host: WebHost | None) -> None:
        """Install the idle callback on a newly composed host."""
        if host is not None:
            host.set_idle_callback(self._on_host_idle)

    async def _on_host_idle(self, host: WebHost) -> bool:
        """Apply a pending mode after the host proves it is safe to replace."""
        attach = self._host_attach
        if attach is None:
            return True
        return await self.apply_pending(host, attach)

    def public(self, *, connected: bool) -> dict[str, Any]:
        """Project settings with credential presence and recent directories."""
        return {**self.current.public(), "connected": connected,
                "permission_mode_effective": self.current.permission_mode,
                "pending_permission_mode": self._pending_permission_mode,
                "recent_workspaces": self._store.recent_workspaces()}

    @property
    def redactor(self) -> SecretRedactor:
        """Redact credentials even on an initial setup page without a host."""
        return SecretRedactor(tuple(secret for secret in (
            self.current.api_key, self.current.neo4j_password,
        ) if secret))

    async def apply(self, old: WebHost | None, patch: Mapping[str, Any],
                    attach: Callable[[WebHost | None], None]) -> dict[str, Any]:
        """Serialize an explicit settings update with deferred idle updates."""
        async with self._lock:
            return await self._apply_unlocked(old, patch, attach)

    async def _apply_unlocked(self, old: WebHost | None, patch: Mapping[str, Any],
                              attach: Callable[[WebHost | None], None]) -> dict[str, Any]:
        """Rebuild an idle host and roll back the binding if activation fails.

        The caller owns exclusive reconfiguration admission. An active or
        paused Turn blocks replacement; a permission-only request is retained
        as pending and applied after that Turn and any durable Worker finish.
        User history is owned by the selected workspace.
        """
        if self._host_attach is not None and old is not self._active_host:
            old = self._active_host
        previous = self.current
        try:
            candidate = previous.patch(patch)
            self._check_candidate(previous, candidate, patch)
        except SettingsError as error:
            raise HostError(400, str(error)) from error
        if old is not None and old.reconfiguration_busy():
            if self._permission_mode_only(previous, candidate, patch):
                # Selecting the current effective mode is an explicit cancel
                # for the last deferred choice.  A different mode replaces it
                # rather than queueing a second request.
                mode = candidate.permission_mode
                self._save_pending_permission_mode(None if mode == previous.permission_mode else mode)
                return self.public(connected=True)
            raise HostError(409, "当前有任务正在运行，完成后可应用设置")
        if old is not None and candidate == previous:
            if self._pending_permission_mode is not None and "permission_mode" in patch:
                self._save_pending_permission_mode(None)
            return self.public(connected=True)

        replacement = None
        try:
            if old is not None:
                await old.close(record_sessions=False)
            replacement = self._build_host(candidate)
            self._prepare_host(replacement)
            await replacement.start()
            self._store.save(candidate, patch)
        except Exception as error:
            if replacement is not None:
                await replacement.close(record_sessions=False)
            try:
                restored = self._build_host(previous) if old is not None else None
                if restored is not None:
                    self._prepare_host(restored)
                    await restored.start()
                self._active_host = restored
                attach(restored)
            except Exception:
                self._active_host = None
                attach(None)
            safe = SecretRedactor(tuple(secret for secret in (
                previous.api_key, previous.neo4j_password, candidate.api_key, candidate.neo4j_password,
            ) if secret))
            raise HostError(409, "设置未生效：" + safe.redact(str(error))) from error

        self.current = candidate
        self._pending_permission_mode = None
        self._active_host = replacement
        attach(replacement)
        return self.public(connected=True)

    async def apply_pending(self, old: WebHost | None,
                            attach: Callable[[WebHost | None], None]) -> bool:
        """Apply a deferred permission mode when no Turn or Worker is active.

        Returns ``False`` while the host is still busy so the host's idle
        watcher can retry.  The pending mode remains visible until replacement
        starts successfully; a failed replacement therefore cannot be mistaken
        for an applied setting.
        """
        async with self._lock:
            old = self._active_host if self._host_attach is not None else old
            mode = self._pending_permission_mode
            if mode is None:
                return True
            if old is None or old.reconfiguration_busy():
                return False
            if mode == self.current.permission_mode:
                self._save_pending_permission_mode(None)
                return True
            await self._apply_unlocked(old, {"permission_mode": mode}, attach)
            return True

    def _save_pending_permission_mode(self, mode: str | None) -> None:
        self._store.save_pending_permission_mode(mode)
        self._pending_permission_mode = mode

    @staticmethod
    def _permission_mode_only(previous: WebSettings, candidate: WebSettings,
                              patch: Mapping[str, Any]) -> bool:
        """Recognize a form submission whose only effective change is mode."""
        return (
            "permission_mode" in patch
            and replace(candidate, permission_mode=previous.permission_mode) == previous
        )

    @staticmethod
    def _check_candidate(previous: WebSettings, candidate: WebSettings,
                         patch: Mapping[str, Any]) -> None:
        if candidate.workspace is None or not candidate.workspace.is_dir() or candidate.novel is None:
            raise SettingsError("请选择已有的工作区目录并填写小说 ID")
        if not candidate.api_key:
            raise SettingsError("请填写模型提供商的 API Key")
        if ((candidate.provider, candidate.base_url) != (previous.provider, previous.base_url)
                and not patch.get("api_key")):
            raise SettingsError("更换模型服务地址或提供商时，请填写对应的 API Key")
        if ((candidate.neo4j_uri, candidate.neo4j_user) != (previous.neo4j_uri, previous.neo4j_user)
                and not (patch.get("neo4j") or {}).get("password")):
            raise SettingsError("更换 Neo4j 地址或用户时，请填写对应的密码")
