"""Local Web host settings and trusted runtime activation.

The Web UI needs to configure a provider and the two memory backends without
putting credentials in a session, a Worker manifest, an audit row, or an HTTP
response.  This module deliberately owns only settings storage and activation;
runtime construction remains in the composition root.

There are two files in the local application-data directory (or the path
provided by a test/caller):

* ``<path>`` contains non-sensitive settings;
* ``<path>.credentials`` contains only the API key and Neo4j password.

Both writes are atomic.  The credential file is never returned by
:meth:`WebSettings.public` and is not suitable for a Worker manifest.  A host
must call :func:`activate_runtime` immediately before composing a replacement
runtime, while admission is closed and no operation is in flight.  Workers are
then started with the same process environment and reconstruct the same
provider/graph configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping
from urllib.parse import urlparse

from graphMemory import config as graph_config
from graphMemory.config import resolve_model


PERMISSION_MODES = ("ask", "auto", "manual", "bypass_permissions")
_PATCH_KEYS = frozenset({
    "workspace", "novel", "permission_mode", "provider", "model", "base_url",
    "api_key", "neo4j",
})
_NEO4J_KEYS = frozenset({"uri", "database", "user", "password"})
_PROVIDER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class SettingsError(ValueError):
    """Raised when local settings are invalid or cannot be decoded safely."""


def default_settings_path() -> Path:
    """Return the process-independent local settings location.

    ``LOCALAPPDATA`` is preferred on Windows so changing the selected novel
    does not change where the host discovers its settings.  The fallback is
    intentionally outside any repository/workspace directory.
    """

    root = os.environ.get("LOCALAPPDATA")
    if root:
        return Path(root) / "NovelAGI" / "web-settings.json"
    return Path.home() / ".local" / "share" / "NovelAGI" / "web-settings.json"


def _credential_path(settings_path: Path) -> Path:
    return settings_path.with_name(settings_path.name + ".credentials")


def _text(value: Any, field_name: str, *, max_length: int = 240) -> str:
    if not isinstance(value, str):
        raise SettingsError(f"{field_name} 必须是字符串")
    value = value.strip()
    if not value or len(value) > max_length:
        raise SettingsError(f"{field_name} 不能为空且长度不能超过 {max_length}")
    return value


def _path(value: Any, field_name: str) -> Path:
    raw = _text(value, field_name, max_length=4096)
    candidate = Path(raw).expanduser()
    # Do not require the path to exist while saving a form.  The composition
    # root performs the actual directory/database admission check.
    return candidate.resolve(strict=False)


def workspace_directories(value: str, current: Path | None) -> dict[str, Any]:
    """List local directory choices for the authenticated setup page."""
    path = Path(value).expanduser() if value else current or Path.home()
    if not path.is_absolute() or str(path).startswith("\\\\"):
        raise SettingsError("请输入本机目录的完整路径")
    path = path.resolve()
    if not path.is_dir():
        raise SettingsError("该目录不存在或不可读取")
    try:
        children = [{"path": str(child), "name": child.name} for child in path.iterdir()
                    if not child.name.startswith(".") and child.is_dir() and not child.is_symlink()]
    except OSError as error:
        raise SettingsError("该目录不可读取") from error
    return {"path": str(path), "parent": str(path.parent) if path.parent != path else None,
            "entries": sorted(children, key=lambda child: child["name"].casefold())}


def _base_url(value: Any) -> str:
    result = _text(value, "base_url", max_length=2048).rstrip("/")
    try:
        parsed = urlparse(result)
        valid = (parsed.scheme in {"http", "https"} and bool(parsed.hostname)
                 and not parsed.username and not parsed.password and not parsed.query and not parsed.fragment)
    except ValueError:
        valid = False
    if not valid:
        raise SettingsError("base_url 必须是没有内嵌凭据的 http(s) URL")
    return result


def _neo4j_uri(value: Any) -> str:
    result = _text(value, "neo4j.uri", max_length=2048)
    try:
        parsed = urlparse(result)
        valid = (parsed.scheme in {"bolt", "neo4j"}
                 and parsed.hostname in {"127.0.0.1", "localhost"}
                 and (parsed.port is None or 1 <= parsed.port <= 65535)
                 and not parsed.username and not parsed.password and not parsed.query and not parsed.fragment)
    except ValueError:
        valid = False
    if not valid:
        raise SettingsError("Neo4j URI 必须指向本机，密码请单独填写")
    return result


def _secret(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise SettingsError(f"{field_name} 必须是字符串")
    # Empty is meaningful: it clears a previously saved credential.  Do not
    # strip non-empty keys; provider keys may legally contain surrounding-like
    # characters and the user supplied value must be passed verbatim.
    return value


@dataclass(frozen=True)
class WebSettings:
    """Validated host settings with credentials kept out of ``repr``.

    ``workspace`` and ``novel`` may be absent when the settings page is shown
    before a project is selected.  A production composition must reject that
    state before creating a runtime.
    """

    workspace: Path | None = None
    novel: str | None = None
    permission_mode: str = "ask"
    provider: str = "deepseek"
    model: str = field(default_factory=resolve_model)
    base_url: str = field(default_factory=lambda: os.environ.get(
        "DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"))
    api_key: str = field(default="", repr=False)
    neo4j_uri: str = field(default_factory=lambda: graph_config.NEO4J_URI)
    neo4j_database: str = field(default_factory=lambda: graph_config.NEO4J_DATABASE)
    neo4j_user: str = field(default_factory=lambda: graph_config.NEO4J_USER)
    neo4j_password: str = field(default_factory=lambda: graph_config.NEO4J_PASSWORD, repr=False)

    def __post_init__(self) -> None:
        """Validate all non-secret values before persistence or activation."""

        if self.workspace is not None and not isinstance(self.workspace, Path):
            object.__setattr__(self, "workspace", _path(self.workspace, "workspace"))
        elif self.workspace is not None:
            object.__setattr__(self, "workspace", _path(str(self.workspace), "workspace"))
        if self.novel is not None:
            object.__setattr__(self, "novel", _text(self.novel, "novel", max_length=240))
        mode = _text(self.permission_mode, "permission_mode", max_length=32)
        if mode not in PERMISSION_MODES:
            raise SettingsError("permission_mode 不在允许的模式中")
        object.__setattr__(self, "permission_mode", mode)
        provider = _text(self.provider, "provider", max_length=64).lower()
        if not _PROVIDER_RE.fullmatch(provider):
            raise SettingsError("provider 名称只能包含字母、数字、点、下划线和连字符")
        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "model", _text(self.model, "model", max_length=240))
        object.__setattr__(self, "base_url", _base_url(self.base_url))
        object.__setattr__(self, "api_key", _secret(self.api_key, "api_key"))
        object.__setattr__(self, "neo4j_uri", _neo4j_uri(self.neo4j_uri))
        object.__setattr__(self, "neo4j_database", _text(self.neo4j_database, "neo4j.database", max_length=240))
        object.__setattr__(self, "neo4j_user", _text(self.neo4j_user, "neo4j.user", max_length=240))
        object.__setattr__(self, "neo4j_password", _secret(self.neo4j_password, "neo4j.password"))

    @classmethod
    def from_environment(cls, *, workspace: Path | None = None, novel: str | None = None,
                         permission_mode: str = "ask") -> "WebSettings":
        """Snapshot current env defaults without writing or logging credentials."""

        return cls(
            workspace=workspace,
            novel=novel,
            permission_mode=permission_mode,
            provider=os.environ.get("NOVELAGI_PROVIDER", "deepseek"),
            model=resolve_model(None),
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
            api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
            neo4j_uri=graph_config.NEO4J_URI,
            neo4j_database=graph_config.NEO4J_DATABASE,
            neo4j_user=graph_config.NEO4J_USER,
            neo4j_password=graph_config.NEO4J_PASSWORD,
        )

    def public(self) -> dict[str, Any]:
        """Project safe UI data; secret values never leave this process."""

        return {
            "workspace": str(self.workspace) if self.workspace is not None else None,
            "novel": self.novel,
            "permission_mode": self.permission_mode,
            "permission_modes": list(PERMISSION_MODES),
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "api_key": {"configured": bool(self.api_key), "write_only": True},
            "neo4j": {
                "uri": self.neo4j_uri,
                "database": self.neo4j_database,
                "user": self.neo4j_user,
                "password": {"configured": bool(self.neo4j_password), "write_only": True},
            },
        }

    def patch(self, values: Mapping[str, Any]) -> "WebSettings":
        """Return a validated copy from the HTTP-shaped update mapping.

        Args:
            values: Flat settings plus an optional ``neo4j`` object.  Unknown
                keys are refused so a caller cannot smuggle a secret or a
                runtime-only control field into persistence.
        """

        unknown = set(values) - _PATCH_KEYS
        if unknown:
            raise SettingsError("存在不支持的设置字段")
        update: dict[str, Any] = {}
        for key in _PATCH_KEYS - {"neo4j"}:
            if key in values:
                update[key] = values[key]
        if "neo4j" in values:
            nested = values["neo4j"]
            if not isinstance(nested, Mapping) or set(nested) - _NEO4J_KEYS:
                raise SettingsError("neo4j 设置字段无效")
            for key, value in nested.items():
                update[f"neo4j_{key}"] = value
        return replace(self, **update)


class WebSettingsStore:
    """Atomic local store for non-secret settings and write-only credentials."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else default_settings_path()
        self.credentials_path = _credential_path(self.path)

    def load(self, defaults: WebSettings | None = None) -> WebSettings:
        """Load persisted values over a caller-provided/env snapshot."""

        base = defaults or WebSettings.from_environment()
        data = self._read(self.path)
        credentials = self._read(self.credentials_path)
        values: dict[str, Any] = {}
        for key in ("workspace", "novel", "permission_mode", "provider", "model", "base_url"):
            if key in data:
                values[key] = data[key]
        neo4j = data.get("neo4j")
        if isinstance(neo4j, Mapping):
            for key in ("uri", "database", "user"):
                if key in neo4j:
                    values[f"neo4j_{key}"] = neo4j[key]
        if "api_key" in credentials:
            values["api_key"] = credentials["api_key"]
        if "neo4j_password" in credentials:
            values["neo4j_password"] = credentials["neo4j_password"]
        return replace(base, **values) if values else base

    def update(self, values: Mapping[str, Any], *, defaults: WebSettings | None = None) -> WebSettings:
        """Validate, atomically persist and return the new settings snapshot.

        Credential fields are written only when explicitly present in the
        update.  Updating the model therefore does not unexpectedly persist an
        API key that came from the process environment.
        """

        current = self.load(defaults)
        candidate = current.patch(values)
        self.save(candidate, values)
        return candidate

    def load_pending_permission_mode(self) -> str | None:
        """Read a deferred permission mode without changing the effective mode."""
        value = self._read(self.path).get("pending_permission_mode")
        return value if isinstance(value, str) and value in PERMISSION_MODES else None

    def save_pending_permission_mode(self, mode: str | None) -> None:
        """Persist only a deferred mode, leaving the effective settings intact."""
        if mode is not None and mode not in PERMISSION_MODES:
            raise SettingsError("permission_mode 不在允许的模式中")
        previous = self._read(self.path)
        self._write_json(self.path, {**previous, "pending_permission_mode": mode})

    def save(self, candidate: WebSettings, changes: Mapping[str, Any]) -> None:
        """Persist the validated active snapshot with explicitly supplied secrets."""
        secrets: dict[str, str] = {}
        if "api_key" in changes:
            secrets["api_key"] = candidate.api_key
        nested = changes.get("neo4j")
        if isinstance(nested, Mapping) and "password" in nested:
            secrets["neo4j_password"] = candidate.neo4j_password
        previous_secrets = self._read(self.credentials_path) if secrets else None
        if secrets:
            self._write_json(self.credentials_path, {**(previous_secrets or {}), **secrets})
        try:
            self._write_settings(candidate, pending_permission_mode=None)
        except (OSError, SettingsError):
            if previous_secrets is not None:
                self._write_json(self.credentials_path, previous_secrets)
            raise

    def recent_workspaces(self, *, limit: int = 12) -> list[str]:
        """Return existing workspace paths remembered by prior updates.

        The list is a convenience for the local picker, not an authority.  A
        caller still validates the selected path during activation and must not
        infer access to a path merely because it appears here.
        """

        if limit <= 0:
            return []
        data = self._read(self.path)
        values = data.get("recent_workspaces", [])
        if not isinstance(values, list):
            return []
        result: list[str] = []
        for value in values:
            if not isinstance(value, str) or value in result:
                continue
            try:
                if Path(value).is_dir():
                    result.append(value)
            except OSError:
                continue
            if len(result) >= limit:
                break
        return result

    def _write_settings(self, settings: WebSettings,
                        *, pending_permission_mode: str | None = None) -> None:
        previous = self._read(self.path)
        recent = previous.get("recent_workspaces", [])
        recent = [value for value in recent if isinstance(value, str)] if isinstance(recent, list) else []
        if settings.workspace is not None:
            selected = str(settings.workspace)
            recent = [selected, *(value for value in recent if value != selected)]
        self._write_json(self.path, {
            "workspace": str(settings.workspace) if settings.workspace is not None else None,
            "novel": settings.novel,
            "permission_mode": settings.permission_mode,
            "pending_permission_mode": pending_permission_mode,
            "provider": settings.provider,
            "model": settings.model,
            "base_url": settings.base_url,
            "neo4j": {"uri": settings.neo4j_uri, "database": settings.neo4j_database,
                      "user": settings.neo4j_user},
            "recent_workspaces": recent[:12],
        })

    @staticmethod
    def _read(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise SettingsError("本地设置文件无法读取") from error
        if not isinstance(value, dict):
            raise SettingsError("本地设置文件格式无效")
        return value

    @staticmethod
    def _write_json(path: Path, value: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(value, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            try:
                os.chmod(path, 0o600)
            except OSError:
                # Windows ACLs are inherited from LOCALAPPDATA; chmod is only
                # a best-effort tightening on POSIX.
                pass
        finally:
            try:
                Path(temporary).unlink(missing_ok=True)
            except OSError:
                pass


def activate_runtime(settings: WebSettings) -> None:
    """Activate settings for the next trusted composition and its Workers.

    This function intentionally does not close or mutate an existing runtime.
    The caller must first stop admission, wait for operations to settle, and
    close the old runtime.  The process environment is inherited by Worker
    processes; graph module globals are updated for the host process, whose
    ``GraphConnection`` snapshots them at the next composition.
    """

    if settings.workspace is None or settings.novel is None:
        raise SettingsError("必须先选择 workspace 和 novel")
    if not settings.workspace.exists() or not settings.workspace.is_dir():
        raise SettingsError("workspace 目录不存在")
    os.environ.update({
        "NOVELAGI_PROVIDER": settings.provider,
        "NOVELAGI_MODEL": settings.model,
        "DEEPSEEK_BASE_URL": settings.base_url,
        "NEO4J_URI": settings.neo4j_uri,
        "NEO4J_DATABASE": settings.neo4j_database,
        "NEO4J_USER": settings.neo4j_user,
    })
    if settings.api_key:
        os.environ["DEEPSEEK_API_KEY"] = settings.api_key
    else:
        os.environ["DEEPSEEK_API_KEY"] = ""
    if settings.neo4j_password:
        os.environ["NEO4J_PASSWORD"] = settings.neo4j_password
    else:
        os.environ["NEO4J_PASSWORD"] = ""
    graph_config.NEO4J_URI = settings.neo4j_uri
    graph_config.NEO4J_DATABASE = settings.neo4j_database
    graph_config.NEO4J_USER = settings.neo4j_user
    graph_config.NEO4J_PASSWORD = settings.neo4j_password
    graph_config.DEEPSEEK_BASE_URL = settings.base_url


__all__ = [
    "PERMISSION_MODES", "SettingsError", "WebSettings", "WebSettingsStore",
    "activate_runtime", "default_settings_path",
]
