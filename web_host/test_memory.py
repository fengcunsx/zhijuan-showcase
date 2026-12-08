"""Focused tests for the read-only memory side-panel adapter."""

from contextlib import contextmanager
from typing import Any, Iterator, Mapping

import pytest

from graphMemory.models.change_records import (
    EdgeCreated,
    EntityCreated,
    EntityStoryChanged,
    PropertySet,
    PropertyStoryChanged,
    WikiMemoryChanged,
)
from workspace import WorkspaceManager
from web_host.contracts import HostError
from web_host.memory import GraphReader, WorkspaceMemory


def test_changes_uses_effective_stable_envelope_and_safe_projection(tmp_path):
    workspace = WorkspaceManager(tmp_path)
    workspace.init_workspace("测试小说")
    workspace.step_commit_extract(1, [
        EntityCreated(
            novel_id="novel-a", uid="entity-a", name="阿青", type="人物",
            world_id="W0", summary="渡口旅人",
        ),
        EdgeCreated(
            novel_id="novel-a", uid="edge-a-b", source_uid="entity-a",
            target_uid="entity-b", relation="KNOWS", world_id="W0", story_from=0,
        ),
    ])

    view = WorkspaceMemory(workspace, "novel-a").changes(1)

    assert view["chapter"] == 1
    assert [item["change_id"] for item in view["changes"]]
    assert view["changes"][0]["text"] == "新增人物 · 阿青"
    assert view["changes"][0]["entities"] == [{
        "uid": "entity-a", "name": "阿青", "world_id": "W0",
    }]
    assert view["changes"][1]["text"] == "新增关系 · 阿青 —KNOWS— 未记录名称"
    assert set(view["changes"][1]) == {"change_id", "kind", "text", "world_id", "entities"}


def test_changes_batches_missing_endpoint_names_by_world(tmp_path):
    workspace = WorkspaceManager(tmp_path)
    workspace.init_workspace("测试小说")
    workspace.step_commit_extract(1, [
        EntityCreated(
            novel_id="novel-a", uid="entity-a", name="阿青", type="人物",
            world_id="W0", summary="渡口旅人",
        ),
        EntityCreated(
            novel_id="novel-a", uid="entity-b", name="青云宗", type="势力",
            world_id="W1", summary="山门势力",
        ),
    ])
    workspace.step_commit_extract(2, [
        EdgeCreated(
            novel_id="novel-a", uid="edge-w0", source_uid="entity-a",
            target_uid="entity-b", relation="KNOWS", world_id="W0",
            story_from=0,
        ),
        EdgeCreated(
            novel_id="novel-a", uid="edge-w1", source_uid="entity-a",
            target_uid="entity-b", relation="OWNS", world_id="W1",
            story_from=0,
        ),
    ])
    reader = _BatchNameGraphSession({
        "W0": {"entity-a": "阿青", "entity-b": "W0 的青云宗"},
        "W1": {"entity-a": "W1 的阿青", "entity-b": "W1 的青云宗"},
    })

    @contextmanager
    def graph_context():
        yield reader

    view = WorkspaceMemory(
        workspace, "novel-a", open_graph_reader=graph_context,
    ).changes(2)

    assert [item["text"] for item in view["changes"]] == [
        "新增关系 · 阿青 —KNOWS— W0 的青云宗",
        "新增关系 · W1 的阿青 —OWNS— W1 的青云宗",
    ]
    assert reader.calls == [
        (("entity-a", "entity-b"), "novel-a", "W0", "ch.00002"),
        (("entity-a", "entity-b"), "novel-a", "W1", "ch.00002"),
    ]


def test_wiki_allowlist_lists_authored_documents_and_rejects_private_paths(tmp_path):
    workspace = WorkspaceManager(tmp_path)
    workspace.init_workspace("测试小说")
    workspace.vfs.write_text("storylines/old-key.md", "# 旧钥匙线\n\n当前态")
    workspace.vfs.write_text("settings/characters.md", "# 人物设定\n\n阿青")
    workspace.vfs.write_text("summaries/overview.md", "# 全书摘要\n\n概览")
    workspace.vfs.write_text("summaries/chapter/0001.md", "# 第一章摘要\n\n摘要")
    workspace.vfs.write_text("summaries/volume/vol001.md", "# 第一卷摘要\n\n摘要")
    workspace.vfs.write_text("extracts/0001.json", "[]")

    memory = WorkspaceMemory(workspace, "novel-a")
    entries = memory.wiki_entries()["entries"]
    paths = {item["path"] for item in entries}

    assert "storylines/old-key.md" in paths
    assert "settings/characters.md" in paths
    assert "summaries/overview.md" in paths
    assert "summaries/chapter/0001.md" in paths
    assert "summaries/volume/vol001.md" in paths
    assert "outline/vol001.md" not in paths
    assert "extracts/0001.json" not in paths
    assert memory.wiki_document("storylines/old-key.md")["title"] == "旧钥匙线"
    with pytest.raises(FileNotFoundError):
        memory.wiki_document("../extracts/0001.json")


def test_entity_reads_only_through_injected_graph_reader(tmp_path):
    workspace = WorkspaceManager(tmp_path)
    workspace.init_workspace("测试小说")
    opened = []

    @contextmanager
    def graph_context():
        opened.append("open")
        yield _GraphSession()
        opened.append("close")

    result = WorkspaceMemory(
        workspace,
        "novel-a",
        open_graph_reader=graph_context,
    ).entity("entity-a", "W0")

    assert result["uid"] == "entity-a"
    assert result["name"] == "阿青"
    assert result["world_id"] == "W0"
    assert result["properties"] == {"身份": {"values": ["旅人"]}}
    assert result["relations"] == [{
        "uid": "edge-a-b", "name": "青云宗", "type": "outgoing", "relation": "BELONGS_TO",
    }]
    assert opened == ["open", "close"]


def test_entity_rejects_unknown_world_and_missing_uid_as_not_found(tmp_path):
    workspace = WorkspaceManager(tmp_path)
    workspace.init_workspace("测试小说")
    memory = WorkspaceMemory(
        workspace, "novel-a", open_graph_reader=_graph_context,
    )

    with pytest.raises(FileNotFoundError):
        memory.entity("entity-a", "W9")
    with pytest.raises(FileNotFoundError):
        memory.entity("missing", "W0")


def test_entity_requires_a_configured_graph_service(tmp_path):
    workspace = WorkspaceManager(tmp_path)
    workspace.init_workspace("测试小说")

    with pytest.raises(HostError) as error:
        WorkspaceMemory(workspace, "novel-a").entity("entity-a", "W0")
    assert error.value.status == 503


def test_change_text_keeps_author_visible_changes_and_omits_storage_coordinates(tmp_path):
    workspace = WorkspaceManager(tmp_path)
    workspace.init_workspace("测试小说")
    workspace.step_commit_extract(4, [
        PropertySet(
            novel_id="novel-a", entity_uid="entity-a", canonical_key="身份",
            values=["旅人"], world_id="W0", story_from=100,
        ),
        PropertyStoryChanged(
            novel_id="novel-a", entity_uid="entity-a", canonical_key="身份",
            world_id="W0", old_story_from=100, new_story_from=200,
        ),
        EntityStoryChanged(
            novel_id="novel-a", uid="entity-a", name="阿青",
            world_id="W0", old_story_from=0, new_story_from=200,
        ),
        WikiMemoryChanged(
            novel_id="novel-a", world_id="W0", operation="storyline_advanced",
            entry_id="main", source_range={"chapter": 4, "start": 1, "end": 3},
        ),
    ])

    texts = [item["text"] for item in WorkspaceMemory(workspace, "novel-a").changes(4)["changes"]]
    assert texts == [
        "设置属性 · 阿青 / 身份 → 旅人",
        "修订属性时间 · 阿青 / 身份",
        "修订实体时间 · 阿青",
        "推进故事线 · main",
    ]


@contextmanager
def _graph_context() -> Iterator[GraphReader]:
    yield _GraphSession()


class _GraphSession:
    def list_worlds(self, *, novel_id: str) -> list[Mapping[str, Any]]:
        assert novel_id == "novel-a"
        return [{"world_id": "W0", "label": "主世界"}]

    def recall(self, uid: str, *, novel_id: str, world_id: str) -> Mapping[str, Any]:
        assert (novel_id, world_id) == ("novel-a", "W0")
        if uid != "entity-a":
            raise ValueError(f"Entity {uid!r} not found")
        return {
            "entity": {
                "uid": uid,
                "name": "阿青",
                "type": "人物",
                "summary": "渡口旅人",
                "properties": {"身份": {"values": ["旅人"]}},
            },
            "relations": {
                "outgoing": [{
                    "uid": "edge-a-b", "target": "青云宗", "relation": "BELONGS_TO",
                }],
                "incoming": [],
            },
        }


class _BatchNameGraphSession:
    """Record scoped batch name lookups used by the Change Log projection."""

    def __init__(self, names_by_world):
        self.names_by_world = names_by_world
        self.calls = []

    def list_worlds(self, *, novel_id: str) -> list[Mapping[str, Any]]:
        return [{"world_id": world_id} for world_id in self.names_by_world]

    def recall(self, uid: str, *, novel_id: str, world_id: str) -> Mapping[str, Any]:
        raise AssertionError("Change Log must use the batched name resolver")

    def resolve_entity_names(self, uids, *, novel_id, world_id, chapter=None):
        self.calls.append((tuple(uids), novel_id, world_id, chapter))
        return {
            uid: self.names_by_world[world_id][uid]
            for uid in uids
            if uid in self.names_by_world.get(world_id, {})
        }
