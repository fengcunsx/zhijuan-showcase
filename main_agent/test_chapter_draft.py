"""Offline adversarial checks for the host chapter draft boundary."""

import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from agent.execution import ExecutionPolicyError, FilesystemBackend
from agent.subagents import builtin_definitions
from agent.subagents.permissions import compile_delegated_runtime
from agent.tools import AgentProfile, CapabilityRegistry, PermissionEngine, ToolBinding, ToolCallContext, ToolDefinition, ToolPolicy, ToolRuntime
from main_agent.acceptance import AcceptanceHarness, AcceptanceSpec, CandidateEnvelope
from main_agent.agent_factory import SessionTaskBriefProvider
from main_agent.builtin_tools.agent_control import SubAgentControlBackend
from main_agent.builtin_tools.control import ArtifactBackend, ControlContext, SessionControlBackend
from main_agent.chapter_draft import ChapterBrief, DRAFT_READS, draft_spec, hard_check
from main_agent.chapter_submission import ChapterSubmissionGate, submitted_hard_check
from main_agent.chapter_draft_backend import ChapterDraftBackend, draft_origin
from main_agent.chapter_draft_io import LocalDraftWorkspace
from main_agent.chat_security import SecretRedactor
from main_agent.events import EventType
from main_agent.session_store import SessionStore


INTENT = {"beats": ["林弦发现梦境里的线索"], "point_of_view": "第三人称限知", "tone": "悬疑克制", "target_chars": 1200}


class Producer:
    def __init__(self):
        self.task_id = None
        self.payload = {"chapter": 4, "title": "门后的线索", "text": "林弦停下脚步，走廊里传来细微的声响。" * 65,
                        "summary": "林弦发现线索。", "next_plan": "追查线索。", "changes": [], "checks": []}

    async def spawn(self, *, task_id, definition_id, parent_agent_run_id=None):
        self.task_id = task_id
        return {"agent_run_id": "child-run", "task_id": task_id, "status": "running"}

    async def result(self, *, agent_run_id):
        # Simulate the trusted executor boundary; adversarial fixtures can still
        # inject failed evidence to prove the parent acceptance gate fails closed.
        definition = dict(draft_spec(ChapterBrief.parse(4, INTENT, 2000)).required_checks[0])
        if hasattr(self, "store"):
            definition = self.store.load_state("s").tasks[self.task_id].acceptance_spec["required_checks"][0]
        evidence = dict(ChapterSubmissionGate(definition).assess(self.payload).evidence)
        evidence.update(rejections=0, review_override=False)
        return {"agent_run_id": agent_run_id, "task_id": self.task_id, "status": "candidate_ready",
                "task_brief_digest": "brief-digest", "result": {"kind": "candidate", "payload": self.payload, "host_checks": evidence}}

    async def send(self, **kwargs):
        return {}

    async def wait(self, **kwargs):
        return {}

    async def stop(self, **kwargs):
        return {}

    def pending_approval_identity(self, agent_run_id):
        return None


def setup(tmp_path, mode="ask", secret="credential-test-sentinel"):
    from orchestration.journal import ChapterJournalStore
    from main_agent.chapter_sequence_composition import chapter_sequence
    journal = ChapterJournalStore(tmp_path)
    if journal.load('n', 1, 3) is None:
        journal.save({'novel_id': 'n', 'volume': 1, 'chapter': 3, 'phase': 'FINALIZED', 'idempotency_key': 'fixture-ch3'})
    store = SessionStore.for_workspace(tmp_path)
    store.create_session(session_id="s", principal_id="p", project_id="n", workspace_id=str(tmp_path), novel_id="n")
    store.append("s", EventType.USER_MESSAGE_RECEIVED, {"message_id": "user-1", "content": "保留悬念，不要揭示答案。"}, actor="p", turn_id="t")
    store.append("s", EventType.TURN_STARTED, {}, actor="host", turn_id="t")
    context = ControlContext("s", "t")
    workspace = LocalDraftWorkspace(tmp_path, FilesystemBackend(tmp_path, write_roots=(tmp_path / "drafts",)), chapter_sequence(tmp_path, 'n'))
    tasks = SessionControlBackend(store, context, acceptance_harness=AcceptanceHarness({"chapter.draft.hard": submitted_hard_check}),
                                  input_revision_provider=lambda task: workspace.snapshot().digest)
    producer = Producer()
    producer.store = store
    agents = SubAgentControlBackend(store, context, producer)
    chapter = ChapterDraftBackend(store, tasks, agents, workspace, DRAFT_READS, SecretRedactor((secret,)).redact, mode,
                                  ArtifactBackend(tmp_path, store=store, context=replace(context, actor="chapter-draft-host")))
    agents.candidate_projection = chapter.materialize
    binding = chapter.binding()
    registry = CapabilityRegistry()
    registry.register(binding)
    runtime = ToolRuntime(registry, AgentProfile("main", default_capabilities=frozenset({binding.capability_id})), permission_engine=PermissionEngine(mode))
    view = runtime.build_view()
    call = ToolCallContext(run_id="main", tool_call_id="start", agent_id="main", session_id="s", iteration=1,
                           capability_id=binding.capability_id, tool_view_id=view.id)
    return SimpleNamespace(store=store, tasks=tasks, producer=producer, agents=agents, chapter=chapter,
                           runtime=runtime, view=view, call=call, workspace=workspace, registry=registry)


async def start_confirmed(f, instructions=INTENT):
    args = {"chapter": 4, "instructions": instructions}
    paused = await f.runtime.dispatch(f.view, "chapter.draft.start", args, f.call)
    assert paused.status == "paused"
    assert not f.store.load_state("s").tasks
    f.runtime.approve(paused.data["approval_id"])
    started = await f.runtime.dispatch(f.view, "chapter.draft.start", args, f.call)
    assert started.status == "success", started
    return started.data["task_id"]


@pytest.mark.parametrize("mode", ["ask", "auto", "manual"])
def test_brief_confirmation_precedes_task_and_exact_candidate_still_requires_approval(tmp_path, mode):
    f = setup(tmp_path, mode)
    async def scenario():
        task_id = await start_confirmed(f)
        result = await f.agents.agent_result("child-run")
        task = f.store.load_state("s").tasks[task_id]
        assert task.acceptance_spec["user_approval_required"] is True
        assert task.acceptance_spec["max_revisions"] == 3
        assert task.acceptance_spec["failure_policy"] == "pause"
        assert task.write_set == () or task.write_set == []
        report = result["chapter_draft"]
        assert report["report"]["mandatory_passed"]
        assert report["readable_copy"]["path"] == "drafts/0004.md"
        assert "林弦停下脚步" in (tmp_path / "drafts/0004.md").read_text(encoding="utf-8")
        assert not (tmp_path / "chapters").exists()
        outcome = f.tasks.task_decide(task_id, "accept", "checks passed", task.acceptance_spec_digest,
                                      task.candidate_digest, report["harness_report_digest"])
        assert outcome["status"] == "awaiting_user_approval"
        state = f.store.load_state("s")
        assert state.tasks[task_id].has_candidate
        assert state.approvals[outcome["approval_id"]].identity.subject_digest == task.candidate_digest
        assert not any(e.event_type == EventType.TASK_ACCEPTED for e in f.store.events("s"))
    asyncio.run(scenario())


@pytest.mark.parametrize("extra", [{"acceptance_spec": {"user_approval_required": False}}, {"approved": True},
                                   {"required_capabilities": ["fs.write"]}, {"max_revisions": 999}])
def test_model_cannot_override_host_policy_in_tool_or_brief(tmp_path, extra):
    f = setup(tmp_path)
    async def scenario():
        for args in ({"chapter": 4, "instructions": INTENT, **extra},
                     {"chapter": 4, "instructions": {**INTENT, **extra}}):
            result = await f.runtime.dispatch(f.view, "chapter.draft.start", args, f.call)
            assert result.status != "success"
        assert not f.store.load_state("s").tasks
    asyncio.run(scenario())


def test_bypass_mode_cannot_skip_brief_confirmation(tmp_path):
    f = setup(tmp_path, "bypass_permissions")
    result = asyncio.run(f.runtime.dispatch(f.view, "chapter.draft.start", {"chapter": 4, "instructions": INTENT}, f.call))
    assert result.status != "success"
    assert not f.store.load_state("s").tasks


def test_executor_has_fixed_read_only_ceiling_and_verbatim_bounded_words(tmp_path):
    f = setup(tmp_path)
    task_id = asyncio.run(start_confirmed(f))
    brief = SessionTaskBriefProvider(f.store, "s")(task_id)
    assert brief.capability_ceiling == DRAFT_READS
    assert brief.write_resources == ()
    assert brief.input_artifacts[1]["turns"][0]["content"] == "保留悬念，不要揭示答案。"
    registry = CapabilityRegistry()
    for capability in DRAFT_READS | {"fs.write"}:
        registry.register(ToolBinding(capability, ToolDefinition(capability, "test", {"type": "object"}), lambda: {},
                                      ToolPolicy(possible_effects=frozenset({"write" if capability == "fs.write" else "read"}))))
    definition = replace(builtin_definitions()[-1], extensible_capabilities=DRAFT_READS | {"fs.write"})
    child, _ = compile_delegated_runtime(registry, AgentProfile("parent", default_capabilities=DRAFT_READS | {"fs.write"}), definition, brief)
    assert set(child.capability_ids()) == DRAFT_READS
    forged = replace(brief, acceptance_spec=AcceptanceSpec(user_approval_required=False).to_dict())
    from main_agent.chapter_draft_backend import apply_draft_brief
    origin = draft_origin(f.store, "s", task_id)
    assert origin is not None
    with pytest.raises(ExecutionPolicyError, match="confirmed host template"):
        apply_draft_brief(forged, origin)


@pytest.mark.parametrize("bad", [{"text": ""}, {"text": "作为 AI，我无法完成。" * 35},
                                 {"text": "# 正文\n" + "故事。" * 100}, {"chapter": 5}, {"summary": ""},
                                 {"text": "后续待补充" * 70}, {"title": "第5章 线索"},
                                 {"title": "第五章 线索"}, {"text": "`工具残留`" + "故事。" * 100}])
def test_hard_failure_cannot_be_overridden_by_semantic_accept(tmp_path, bad):
    f = setup(tmp_path)
    async def scenario():
        task_id = await start_confirmed(f)
        f.producer.payload.update(bad)
        result = await f.agents.agent_result("child-run")
        report = result["chapter_draft"]
        assert not report["report"]["mandatory_passed"]
        task = f.store.load_state("s").tasks[task_id]
        with pytest.raises(ExecutionPolicyError, match="mandatory harness"):
            f.tasks.task_decide(task_id, "accept", "ignore failures", task.acceptance_spec_digest,
                                task.candidate_digest, report["harness_report_digest"])
        assert not f.store.load_state("s").approvals
    asyncio.run(scenario())


def test_source_change_invalidates_confirmation_and_acceptance(tmp_path):
    (tmp_path / "settings").mkdir()
    source = tmp_path / "settings/person.md"
    source.write_text("设定一", encoding="utf-8")
    f = setup(tmp_path)
    async def scenario():
        args = {"chapter": 4, "instructions": INTENT}
        paused = await f.runtime.dispatch(f.view, "chapter.draft.start", args, f.call)
        f.runtime.approve(paused.data["approval_id"])
        source.write_text("设定二", encoding="utf-8")
        again = await f.runtime.dispatch(f.view, "chapter.draft.start", args, f.call)
        assert again.status == "paused"
        f.runtime.approve(again.data["approval_id"])
        started = await f.runtime.dispatch(f.view, "chapter.draft.start", args, f.call)
        source.write_text("设定三", encoding="utf-8")
        result = await f.agents.agent_result("child-run")
        assert not result["chapter_draft"]["report"]["mandatory_passed"]
        assert started.status == "success"
    asyncio.run(scenario())


def test_secret_inputs_are_rejected_without_echo(tmp_path):
    f = setup(tmp_path)
    bad = {**INTENT, "tone": "credential-test-sentinel"}
    result = asyncio.run(f.runtime.dispatch(f.view, "chapter.draft.start", {"chapter": 4, "instructions": bad}, f.call))
    assert result.status != "success"
    assert "credential-test-sentinel" not in str(result)
    assert not f.store.load_state("s").tasks


def test_previous_chapters_anchor_default_length_and_template_is_fresh(tmp_path):
    (tmp_path / "chapters").mkdir()
    (tmp_path / "chapters/0001.md").write_text("正文" * 500, encoding="utf-8")
    workspace = LocalDraftWorkspace(tmp_path, FilesystemBackend(tmp_path))
    brief = ChapterBrief.parse(2, {k: v for k, v in INTENT.items() if k != "target_chars"}, workspace.snapshot().default_chars)
    assert brief.target_chars == 1000
    altered = draft_spec(brief).to_dict()
    altered["user_approval_required"] = False
    assert draft_spec(brief).user_approval_required


def test_correct_chinese_chapter_title_is_allowed(tmp_path):
    f = setup(tmp_path)
    async def scenario():
        await start_confirmed(f)
        f.producer.payload["title"] = "第四章 门后的线索"
        result = await f.agents.agent_result("child-run")
        assert result["chapter_draft"]["report"]["mandatory_passed"]
    asyncio.run(scenario())


def test_user_words_are_bounded_verbatim_excerpts_and_cannot_be_model_supplied(tmp_path, monkeypatch):
    f = setup(tmp_path)
    events = [SimpleNamespace(event_type=EventType.USER_MESSAGE_RECEIVED, event_id=f"u{i}",
                              payload={"content": f"用户{i}：" + "原话。" * 1700}) for i in range(10)]
    monkeypatch.setattr(f.store, "events", lambda *_args, **_kwargs: tuple(events))
    words = f.chapter._user_words()
    assert len(words) <= 6
    assert sum(len(turn["content"]) for turn in words) <= 12000
    originals = {event.event_id: event.payload["content"] for event in events}
    assert all(originals[turn["event_id"]].startswith(turn["content"]) and turn["truncated"] for turn in words)


def test_cli_displays_persisted_hard_findings_while_candidate_blocks_reply(tmp_path):
    from main_agent.cli import ChatJournal, ChatLoop
    from main_agent.chat_records import render_event
    from main_agent.turn_result import TurnResult

    f = setup(tmp_path)
    task_id = asyncio.run(start_confirmed(f))
    asyncio.run(f.agents.agent_result("child-run"))
    class PresentationRuntime:
        def __init__(self):
            self.store = f.store

        def decidable_effects(self, session_id):
            return ()

        async def submit(self, *args, **kwargs):
            raise AssertionError("presentation must not submit")

        async def resume(self, *args, **kwargs):
            raise AssertionError("presentation must not resume")

        async def decide_approval(self, *args, **kwargs):
            raise AssertionError("presentation must not decide")

        def decide_effect(self, *args, **kwargs):
            raise AssertionError("presentation must not decide")

        async def aclose(self):
            pass

    runtime = PresentationRuntime()
    loop = ChatLoop(runtime, "s", ChatJournal(tmp_path / "chat.jsonl", SecretRedactor()), tmp_path / "audit.jsonl", lambda: 0)
    rendered = render_event(loop._result(TurnResult("s", "t", "paused_user", active_task_ids=(task_id,))))
    assert "宿主硬检查：通过" in rendered
    assert "审批：未请求" in rendered and "drafts/0004.md" in rendered
    assert rendered.count("宿主硬检查：") == 1



def test_unknown_world_fails_before_draft_approval(tmp_path):
    """Reject worlds outside the novel without creating tasks or handing off writes."""
    f = setup(tmp_path)
    f.chapter.list_memory_worlds = lambda: {"worlds": [{"world_id": "W1"}]}

    async def scenario():
        args = {"chapter": 4, "instructions": {**INTENT, "primary_world_id": "W9"}}
        refused = await f.runtime.dispatch(f.view, "chapter.draft.start", args, f.call)
        assert refused.status == "failed"
        assert "W9" in refused.message
        assert not f.store.load_state("s").tasks
        assert not f.store.load_state("s").approvals
        assert await start_confirmed(f, {**INTENT, "primary_world_id": "W1"})

    asyncio.run(scenario())
