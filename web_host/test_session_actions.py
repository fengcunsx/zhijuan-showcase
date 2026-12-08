"""Focused tests for presentation titles and non-destructive session archival."""

from __future__ import annotations

import json

import pytest

from web_host.session_actions import SessionMetadataStore


def test_session_metadata_is_novel_scoped_and_atomic(tmp_path):
    store = SessionMetadataStore(tmp_path)

    assert store.title("novel-a", "s1") is None
    assert not store.is_archived("novel-a", "s1")

    store.rename("novel-a", "s1", "第一轮讨论")
    assert store.title("novel-a", "s1") == "第一轮讨论"
    assert store.title("novel-b", "s1") is None

    store.archive("novel-a", "s1")
    assert store.is_archived("novel-a", "s1")
    assert store.title("novel-a", "s1") == "第一轮讨论"

    document = json.loads(
        (tmp_path / ".novelagi" / "chat" / "session-metadata.json").read_text(encoding="utf-8")
    )
    assert document == {
        "sessions": {"s1": {"archived": True, "novel_id": "novel-a", "title": "第一轮讨论"}},
        "version": 1,
    }


def test_http_rename_and_archive_preserve_the_durable_session(tmp_path):
    """The web mutation changes presentation/visibility, never the session ID."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from main_agent.chat_security import SecretRedactor
    from web_host.app import create_app
    from web_host.contracts import HostSettings
    from web_host.host import WebHost
    from web_host.test_app import Chapters, Runtime

    runtime = Runtime()
    runtime.state.approvals = {}
    host = WebHost(
        runtime,
        HostSettings(tmp_path, "n", "offline"),
        SecretRedactor(),
        Chapters(),
        transcript=tmp_path / "chat.jsonl",
        audit=tmp_path / "audit",
        new_id=lambda: "id",
    )
    app = create_app(lambda: host, token="access", port=8765)
    with TestClient(app, base_url="http://127.0.0.1:8765",
                    headers={"Authorization": "Bearer access"}) as client:
        assert client.get("/api/sessions").json()[0]["title"] is None
        renamed = client.patch("/api/sessions/s", json={"title": "  写作讨论  "})
        assert renamed.status_code == 200
        assert renamed.json() == {"session_id": "s", "title": "写作讨论"}
        assert client.get("/api/sessions").json()[0]["title"] == "写作讨论"

        # The injected test runtime has no archive port, so this exercises the
        # host-local logical archive fallback. The durable session object stays.
        runtime.decidable_effects = lambda _: ()
        archived = client.delete("/api/sessions/s")
        assert archived.status_code == 200
        assert archived.json() == {"session_id": "s", "archived": True}
        assert client.get("/api/sessions").json() == []
        assert client.get("/api/sessions/s").status_code == 404
        assert "s" in runtime.session_ids()
        metadata = SessionMetadataStore(tmp_path)
        assert metadata.is_archived("n", "s")

        # Delete is idempotent for an already archived durable identity.
        assert client.delete("/api/sessions/s").json() == {"session_id": "s", "archived": True}


def test_http_archive_refuses_active_pending_or_reconciling_session(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from main_agent.chat_security import SecretRedactor
    from web_host.app import create_app
    from web_host.contracts import HostSettings
    from web_host.host import WebHost
    from web_host.test_app import Chapters, Runtime

    runtime = Runtime()
    host = WebHost(
        runtime,
        HostSettings(tmp_path, "n", "offline"),
        SecretRedactor(),
        Chapters(),
        transcript=tmp_path / "chat.jsonl",
        audit=tmp_path / "audit",
        new_id=lambda: "id",
    )
    app = create_app(lambda: host, token="access", port=8765)
    with TestClient(app, base_url="http://127.0.0.1:8765",
                    headers={"Authorization": "Bearer access"}) as client:
        runtime.state.session.active_turn_id = "turn"
        assert client.delete("/api/sessions/s").status_code == 409
        runtime.state.session.active_turn_id = None
        assert client.delete("/api/sessions/s").status_code == 409  # pending approval
        runtime.state.approvals = {}
        assert client.delete("/api/sessions/s").status_code == 409  # open effect
        assert client.put("/api/sessions/s/visibility", json={"hidden": True}).status_code == 200
        assert client.get("/api/sessions").json() == []
        assert client.get("/api/sessions/s").status_code == 404
        assert [row["session_id"] for row in client.get("/api/sessions?hidden=true").json()] == ["s"]
        assert runtime.decidable_effects("s")
        assert client.put("/api/sessions/s/visibility", json={"hidden": False}).status_code == 200
        assert client.get("/api/sessions/s").status_code == 200
        assert client.delete("/api/sessions/s").status_code == 409
