"""Regression checks for relation corrections, warnings and path rendering."""
from types import SimpleNamespace

import pytest

from agent.inventory import InventoryController, InventoryMode
from agent.memory_agent import _make_record_inventory, _make_revise_inventory
from graphMemory.extraction import ChapterCognition
from graphMemory.scope import NovelWorldScope


def test_revision_retains_assertion_and_invalidates_old_coverage():
    log = SimpleNamespace(expected={}, operations=[])
    inventory = InventoryController({}, NovelWorldScope("demo", "W0", ("W0",)),
                                    lambda: ChapterCognition(1), lambda: log, InventoryMode.SINGLE, {})
    record = _make_record_inventory(lambda: inventory, mode=inventory.mode).handler
    revise = _make_revise_inventory(lambda: inventory).handler
    claim = {"subj": "甲", "obj": "乙", "rel": "KNOWS", "status": "claimed", "speaker": "丙"}
    with pytest.raises(ValueError):
        record(entities=[], relations=[{**claim, "withdrawn": True}])
    result = record(entities=[], relations=[claim, {**claim, "obj": "丁"}])
    assert result["relation_ids"] == ["R1", "R2"]
    rows = inventory.state["pending"]["relations"]
    rows[0]["covered_uid"] = "old-edge"
    assert not revise("R1", " ", relation="OWNS")["ok"]
    assert rows[0]["covered_uid"] == "old-edge"
    revision = revise("R1", "丙称甲拥有乙", relation="OWNS")
    assert revision["before"]["covered_uid"] == "old-edge"
    assert not revision["graph_written"] and "covered_uid" not in rows[0]
    assert rows[0]["status"] == "claimed" and rows[0]["speaker"] == "丙"
    assert rows[0]["world_id"] == "W0" and rows[0]["rel"] == "OWNS"
    assert revise("R2", "原文仅为假设", withdraw=True)["ok"]
    assert rows[1]["withdrawn"] and not revise("R2", "再次撤回", withdraw=True)["ok"]
    assert not log.expected and len(inventory.state["inventory_revisions"]) == 2
    inventory.reset()
    assert "inventory_revisions" not in inventory.state


def test_reverse_traversal_renders_stored_direction_per_edge():
    from graphMemory.tools.memory_reader import _format_path
    assert _format_path(["钥匙", "苏宁", "贺川"], [
        {"relation": "OWNS", "direction": "incoming"}, {"relation": "KNOWS", "direction": "outgoing"}
    ]) == "苏宁 -[OWNS]-> 钥匙  |  苏宁 -[KNOWS]-> 贺川"


def test_unusual_pair_needs_explicit_evidence_per_write(monkeypatch):
    from graphMemory.tools import read_tools, write_tools
    writes = []
    def resolve(session, *, uid, **_):
        return {"uid": uid, "type": "人物" if uid == "a" else "地点"}
    def execute(plan):
        writes.append(plan)
        return SimpleNamespace(changes=[])
    monkeypatch.setattr(read_tools, "_resolve_entity", resolve)
    monkeypatch.setattr(write_tools, "check_duplicate_edge", lambda *args, **kwargs: None)
    def add(reason):
        return write_tools.add_fact(SimpleNamespace(execute_write_plan=execute), source_uid="a",
            target_uid="b", relation="BELONGS_TO", novel_id="demo", world_id="W0", atypical_reason=reason)
    assert add("")["status"] == "needs_confirmation" and not writes
    assert add("邮局兼作组织")["data"]["atypical_reason"] == "邮局兼作组织"
    assert add("  ")["status"] == "needs_confirmation" and len(writes) == 1
