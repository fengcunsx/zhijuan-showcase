"""Atomic publication and repair of explicitly selected novel directories."""
from pathlib import Path

import pytest

from workspace import WorkspaceManager
from workspace.vfs import NovelVFS


@pytest.mark.parametrize("exists", [False, True])
def test_failed_initialization_does_not_publish_partial_layout(tmp_path, monkeypatch, exists):
    destination = tmp_path / "novel"
    if exists:
        destination.mkdir()
    original = NovelVFS.init_workspace
    def fail(vfs):
        original(vfs)
        assert vfs.root != destination
        raise OSError("injected")
    monkeypatch.setattr(NovelVFS, "init_workspace", fail)
    with pytest.raises(OSError, match="injected"):
        WorkspaceManager(destination).init_workspace("new")
    assert destination.exists() == exists
    assert not exists or not list(destination.iterdir())
    assert not list(tmp_path.glob(".novel-init-*"))


def test_repair_missing_directories_only(tmp_path):
    manager = WorkspaceManager(tmp_path)
    manager.init_workspace("existing")
    marker = tmp_path / "settings/index.md"
    marker.write_text("作者写的设定", encoding="utf8")
    for name in ["storylines", "chapters", "summaries/chapter", "summaries/volume", "extracts"]:
        (tmp_path / name).rmdir()
    manager.open_existing()
    manager.open_existing()
    assert not manager.validate_workspace()
    assert marker.read_text("utf8") == "作者写的设定"


def test_wrong_directory_and_conflicting_entry_fail_before_repair(tmp_path):
    manager = WorkspaceManager(tmp_path)
    with pytest.raises(ValueError):
        manager.open_existing()
    assert not list(tmp_path.iterdir())
    manager.init_workspace()
    (tmp_path / "storylines").rmdir()
    (tmp_path / "extracts").rmdir()
    (tmp_path / "extracts").write_text("authored")
    with pytest.raises(ValueError):
        manager.open_existing()
    assert not (tmp_path / "storylines").exists()
    assert (tmp_path / "extracts").read_text() == "authored"


@pytest.mark.parametrize("name", ["settings/worlds.yaml", "memory/memory.md", "foreshadowing/foreshadowing.yaml"])
def test_corrupt_metadata_does_not_authorize_repair(tmp_path, name):
    manager = WorkspaceManager(tmp_path)
    manager.init_workspace("existing")
    (tmp_path / name).write_text("broken: [", encoding="utf8")
    (tmp_path / "extracts").rmdir()
    with pytest.raises(ValueError, match=name):
        manager.open_existing()
    assert not (tmp_path / "extracts").exists()
    assert (tmp_path / name).read_text("utf8") == "broken: ["


def test_failed_publish_restores_empty_destination(tmp_path, monkeypatch):
    root = tmp_path / "empty"
    root.mkdir()
    original = Path.rename

    def refuse(source, target):
        if target == root:
            raise PermissionError("publish")
        return original(source, target)

    monkeypatch.setattr(Path, "rename", refuse)
    with pytest.raises(PermissionError, match="publish"):
        WorkspaceManager(root).init_workspace()
    assert root.is_dir() and not list(root.iterdir())
    assert not list(tmp_path.glob(".novel-init-*"))


def test_competing_writer_wins_without_merging_directories(tmp_path, monkeypatch):
    root = tmp_path / "new"
    original = NovelVFS.init_workspace

    def concurrent(vfs):
        original(vfs)
        root.mkdir()
        (root / "winner.md").write_text("original")

    monkeypatch.setattr(NovelVFS, "init_workspace", concurrent)
    with pytest.raises(OSError):
        WorkspaceManager(root).init_workspace()
    assert list(root.iterdir()) == [root / "winner.md"]
    assert (root / "winner.md").read_text() == "original"


def test_publish_retries_transient_windows_directory_handle(tmp_path, monkeypatch):
    from workspace.workspace_manager import _publish_tree
    current, target = tmp_path / "tree", tmp_path / "published"
    current.mkdir()
    (current / "chapter").write_text("complete")
    waits = []
    rename = Path.rename
    def locked_once(source, destination):
        if not waits:
            error = PermissionError("temporary handle")
            error.winerror = 5
            raise error
        return rename(source, destination)
    monkeypatch.setattr(Path, "rename", locked_once)
    _publish_tree(current, target, wait=waits.append)
    assert waits == [0.02] and (target / "chapter").read_text() == "complete"
