"""Focused contracts for committed-memory SSE invalidations."""

import json
from pathlib import Path

import pytest

from web_host.memory_events import MemoryRevisionUnavailable, WorkspaceMemoryRevision


def test_workspace_revision_counts_only_finalized_matching_tenant(tmp_path: Path):
    journals = tmp_path / ".novelagi" / "journals"
    repairs = tmp_path / ".novelagi" / "memory_repairs"
    journals.mkdir(parents=True)
    repairs.mkdir(parents=True)

    chapter_path = journals / "novel-a--v0001--ch000002.json"
    chapter_path.write_text(json.dumps({
        "novel_id": "novel-a", "volume": 1, "chapter": 2,
        "idempotency_key": "chapter-a-2", "phase": "PREPARED",
    }), encoding="utf-8")
    (journals / "novel-a--v0001--ch000003.json").write_text(json.dumps({
        "novel_id": "novel-a", "volume": 1, "chapter": 3,
        "idempotency_key": "chapter-a-3", "phase": "FINALIZED",
    }), encoding="utf-8")
    (journals / "novel-b--v0001--ch000001.json").write_text(json.dumps({
        "novel_id": "novel-b", "volume": 1, "chapter": 1,
        "idempotency_key": "chapter-b-1", "phase": "FINALIZED",
    }), encoding="utf-8")
    (journals / "novel-a--v0001--ch000004.json.supersede").write_text("{}", encoding="utf-8")
    (repairs / "repair-a.json").write_text(json.dumps({
        "request": {"novel_id": "novel-a"}, "correction_id": "corr-a", "phase": "FINALIZED",
    }), encoding="utf-8")
    (repairs / "repair-pending.json").write_text(json.dumps({
        "request": {"novel_id": "novel-a"}, "correction_id": "corr-pending", "phase": "PREPARED",
    }), encoding="utf-8")

    source = WorkspaceMemoryRevision(tmp_path, "novel-a")
    assert source.identities() == (
        "chapter:1:3:chapter-a-3",
        "repair:corr-a:repair-a",
    )
    first = source()
    assert source() == first

    chapter_path.write_text(json.dumps({
        "novel_id": "novel-a", "volume": 1, "chapter": 2,
        "idempotency_key": "chapter-a-2", "phase": "FINALIZED",
    }), encoding="utf-8")
    assert source() != first


def test_workspace_revision_fails_closed_for_malformed_active_journal(tmp_path: Path):
    path = tmp_path / ".novelagi" / "journals" / "novel-a--v0001--ch000001.json"
    path.parent.mkdir(parents=True)
    path.write_text("{", encoding="utf-8")

    with pytest.raises(MemoryRevisionUnavailable):
        WorkspaceMemoryRevision(tmp_path, "novel-a")()


def test_workspace_revision_includes_completed_author_write_receipts(tmp_path: Path):
    author_writes = tmp_path / ".novelagi" / "author_writes"
    author_writes.mkdir(parents=True)
    operation_id = "a" * 64
    path = author_writes / f"{operation_id}.json"
    path.write_text(json.dumps({
        "novel_id": "novel-a",
        "operation_id": operation_id,
        "request_digest": "e" * 64,
        "result": {
            "kind": "settings",
            "item_id": "index",
            "revision_before": "f" * 64,
            "revision_after": "1" * 64,
            "changed": True,
        },
    }), encoding="utf-8")
    (author_writes / f"{'b' * 64}.json").write_text(json.dumps({
        "novel_id": "novel-b",
        "operation_id": "b" * 64,
        "result": {"revision_after": "2" * 64},
    }), encoding="utf-8")
    # Atomic writers use a temporary sibling before replacing the JSON receipt;
    # it is not a committed author operation and must not affect the token.
    (author_writes / f"{('c' * 64)}.json.tmp").write_text("not a receipt", encoding="utf-8")

    source = WorkspaceMemoryRevision(tmp_path, "novel-a")
    assert source.identities() == (f"author:{operation_id}:{'1' * 64}",)
    first = source()

    updated_id = 'a' * 63 + 'b'
    (author_writes / f'{updated_id}.json').write_text(json.dumps({
        "novel_id": "novel-a",
        "operation_id": updated_id,
        "request_digest": "e" * 64,
        "result": {
            "kind": "settings",
            "item_id": "index",
            "revision_before": "f" * 64,
            "revision_after": "3" * 64,
            "changed": True,
        },
    }), encoding="utf-8")
    assert source() != first


def test_workspace_revision_rejects_malformed_current_author_receipt(tmp_path: Path):
    author_writes = tmp_path / ".novelagi" / "author_writes"
    author_writes.mkdir(parents=True)
    operation_id = "d" * 64
    (author_writes / f"{operation_id}.json").write_text(json.dumps({
        "novel_id": "novel-a",
        "operation_id": operation_id,
        "result": "not an object",
    }), encoding="utf-8")

    with pytest.raises(MemoryRevisionUnavailable):
        WorkspaceMemoryRevision(tmp_path, "novel-a")()


def test_workspace_revision_ignores_non_receipt_json_in_author_directory(tmp_path: Path):
    author_writes = tmp_path / ".novelagi" / "author_writes"
    author_writes.mkdir(parents=True)
    (author_writes / "README.json").write_text("{}", encoding="utf-8")
    (author_writes / "pending.json").write_text("{", encoding="utf-8")

    source = WorkspaceMemoryRevision(tmp_path, "novel-a")
    assert source.identities() == ()
