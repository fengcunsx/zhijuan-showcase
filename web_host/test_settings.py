"""Offline contracts for local Web settings and runtime activation."""

from __future__ import annotations

import json
import os
import asyncio
from pathlib import Path

import pytest

from web_host.settings import SettingsError, WebSettings, WebSettingsStore, activate_runtime


def _defaults(tmp_path: Path) -> WebSettings:
    return WebSettings(
        workspace=tmp_path,
        novel="novel-a",
        permission_mode="ask",
        provider="deepseek",
        model="deepseek-flash",
        base_url="https://api.deepseek.com/v1",
        api_key="env-api-secret",
        neo4j_uri="neo4j://127.0.0.1:7687",
        neo4j_database="neo4j",
        neo4j_user="neo4j",
        neo4j_password="env-graph-secret",
    )


def test_store_splits_credentials_and_public_projection_is_write_only(tmp_path):
    store = WebSettingsStore(tmp_path / "web-settings.json")
    current = _defaults(tmp_path)
    updated = store.update({
        "model": "custom-model",
        "permission_mode": "auto",
        "api_key": "new-api-secret",
        "neo4j": {"password": "new-graph-secret"},
    }, defaults=current)

    assert updated.model == "custom-model"
    assert updated.api_key == "new-api-secret"
    assert updated.neo4j_password == "new-graph-secret"
    assert store.path.exists()
    assert store.credentials_path.exists()
    assert "new-api-secret" not in store.path.read_text(encoding="utf-8")
    assert "new-graph-secret" not in store.path.read_text(encoding="utf-8")
    public = updated.public()
    encoded = json.dumps(public, ensure_ascii=False)
    assert "new-api-secret" not in encoded
    assert "new-graph-secret" not in encoded
    assert public["api_key"] == {"configured": True, "write_only": True}
    assert public["neo4j"]["password"] == {"configured": True, "write_only": True}

    reread = store.load(defaults=WebSettings.from_environment(workspace=tmp_path, novel="novel-a"))
    assert reread.api_key == "new-api-secret"
    assert reread.neo4j_password == "new-graph-secret"


def test_unrelated_update_does_not_persist_environment_credentials(tmp_path):
    store = WebSettingsStore(tmp_path / "settings.json")
    store.update({"model": "m"}, defaults=_defaults(tmp_path))
    assert not store.credentials_path.exists()


@pytest.mark.parametrize("patch", [
    {"permission_mode": "unsafe"},
    {"base_url": "https://user:password@example.invalid/v1"},
    {"neo4j": {"uri": "neo4j://remote.example:7687"}},
    {"unexpected": "field"},
])
def test_invalid_settings_are_rejected_without_writing(tmp_path, patch):
    store = WebSettingsStore(tmp_path / "settings.json")
    with pytest.raises(SettingsError):
        store.update(patch, defaults=_defaults(tmp_path))
    assert not store.path.exists()
    assert not store.credentials_path.exists()


def test_activation_updates_host_and_worker_inherited_configuration(tmp_path, monkeypatch):
    from graphMemory import config

    settings = _defaults(tmp_path)
    for name in ("NEO4J_URI", "NEO4J_DATABASE", "NEO4J_USER", "NEO4J_PASSWORD", "DEEPSEEK_BASE_URL"):
        monkeypatch.setattr(config, name, getattr(config, name))
    for name in ("NOVELAGI_PROVIDER", "NOVELAGI_MODEL", "DEEPSEEK_BASE_URL",
                 "NEO4J_URI", "NEO4J_DATABASE", "NEO4J_USER"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "old-api-secret")
    monkeypatch.setenv("NEO4J_PASSWORD", "old-graph-secret")
    activate_runtime(settings)
    assert os.environ["DEEPSEEK_API_KEY"] == "env-api-secret"
    assert os.environ["DEEPSEEK_BASE_URL"] == "https://api.deepseek.com/v1"
    assert os.environ["NEO4J_PASSWORD"] == "env-graph-secret"


def test_web_settings_switch_live_project_and_restore_on_invalid_binding(tmp_path):
    from fastapi.testclient import TestClient
    from main_agent.chat_security import SecretRedactor
    from web_host.app import create_app
    from web_host.configuration import WebConfiguration
    from web_host.contracts import HostSettings
    from web_host.host import WebHost
    from web_host.test_app import AUTH, BASE, Chapters, Runtime

    second = tmp_path / "other"
    second.mkdir()
    settings = _defaults(tmp_path)
    store = WebSettingsStore(tmp_path / "local-settings.json")
    builds = []

    def build(selected):
        if selected.model == "invalid-fixture":
            raise ValueError("fixture refuses selected model")
        runtime = Runtime()
        runtime.state.session.novel_id = selected.novel
        builds.append((selected, runtime))
        return WebHost(
            runtime, HostSettings(selected.workspace, selected.novel, selected.model, selected.permission_mode),
            SecretRedactor((selected.api_key, selected.neo4j_password)), Chapters(),
            transcript=selected.workspace / "chat", audit=selected.workspace / "audit", new_id=lambda: "id",
        )

    configuration = WebConfiguration(store, settings, build)
    app = create_app(lambda: None, token="access", port=8765, configuration=configuration)
    with TestClient(app, base_url=BASE, headers=AUTH) as client:
        assert client.get("/api/info").json()["configured"] is False
        assert client.get("/api/sessions").json() == []
        assert client.get("/api/settings").json()["connected"] is False
        choices = client.get("/api/settings/directories").json()
        assert {"name": "other", "path": str(second)} in choices["entries"]
        applied = client.put("/api/settings", json={
            "workspace": str(second), "novel": "n2", "provider": "compatible", "model": "alternate",
            "permission_mode": "manual", "base_url": "https://fixture.invalid/v1", "api_key": "fixture-new-key",
            "neo4j": {"uri": "bolt://127.0.0.1:19768", "database": "story", "password": "fixture-graph-key"},
        })
        assert applied.status_code == 200, applied.text
        assert "fixture-new-key" not in applied.text and "fixture-graph-key" not in applied.text
        assert client.get("/api/info").json()["model"] == "alternate"
        assert client.get("/api/info").json()["permission_mode"] == "manual"
        assert builds[-1][0].neo4j_database == "story"
        assert builds[-1][0].workspace == second
        rejected = client.put("/api/settings", json={"model": "invalid-fixture"})
        assert rejected.status_code == 409
        assert client.get("/api/info").json()["model"] == "alternate"
        assert client.get("/api/settings").json()["workspace"] == str(second)
        assert builds[0][1].closed == 1
        assert store.load(settings).model == "alternate"


def test_permission_mode_change_waits_for_active_host_boundary(tmp_path):
    """A paused host keeps its effective mode until the next safe replacement."""
    from web_host.configuration import WebConfiguration

    settings = _defaults(tmp_path)
    store = WebSettingsStore(tmp_path / "settings.json")
    active = []

    class FakeHost:
        def __init__(self, selected):
            self.selected = selected
            self.busy = True
            self.closed = False
            self.idle_callback = None

        def reconfiguration_busy(self):
            return self.busy

        def set_idle_callback(self, callback):
            self.idle_callback = callback

        async def close(self, *, record_sessions=True):
            self.closed = True

        async def start(self):
            return None

    def build(selected):
        host = FakeHost(selected)
        active.append(host)
        return host

    host = build(settings)
    current = [host]
    configuration = WebConfiguration(store, settings, build)
    configuration.bind_host(host, lambda replacement: current.__setitem__(0, replacement))

    async def exercise():
        deferred = await configuration.apply(host, {"permission_mode": "auto"},
                                             lambda replacement: current.__setitem__(0, replacement))
        assert deferred["permission_mode"] == "ask"
        assert deferred["pending_permission_mode"] == "auto"
        assert configuration.current.permission_mode == "ask"
        assert store.load_pending_permission_mode() == "auto"

        latest = await configuration.apply(host, {"permission_mode": "manual"},
                                           lambda replacement: current.__setitem__(0, replacement))
        assert latest["pending_permission_mode"] == "manual"
        cancelled = await configuration.apply(host, {"permission_mode": "ask"},
                                              lambda replacement: current.__setitem__(0, replacement))
        assert cancelled["pending_permission_mode"] is None
        await configuration.apply(host, {"permission_mode": "auto"},
                                  lambda replacement: current.__setitem__(0, replacement))

        host.busy = False
        still_ask = await configuration.apply(host, {"permission_mode": "ask"},
                                              lambda replacement: current.__setitem__(0, replacement))
        assert still_ask["pending_permission_mode"] is None
        assert store.load_pending_permission_mode() is None
        host.busy = True
        await configuration.apply(host, {"permission_mode": "auto"},
                                  lambda replacement: current.__setitem__(0, replacement))
        host.busy = False
        assert await configuration.apply_pending(host, lambda replacement: current.__setitem__(0, replacement)) is True

    asyncio.run(exercise())
    assert configuration.current.permission_mode == "auto"
    assert configuration.pending_permission_mode is None
    assert store.load_pending_permission_mode() is None
    assert current[0] is active[-1]
    assert host.closed
