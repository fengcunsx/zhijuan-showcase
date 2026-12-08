"""Offline acceptance of production reconstruction and terminal continuation."""

import asyncio
import json
import os
import subprocess
import sys
from typing import Any
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.model import ModelRequest
from agent.subagents import TaskBrief, SubAgentMode
from graphMemory.config import resolve_model
from main_agent import cli
from main_agent.durable_v2.composition import load_providers
from main_agent.production_providers import build
from main_agent.production_wire import ProviderToolNames
from agent.model import Message, ModelResponse, ToolCall, ModelError
from main_agent.turn_result import TurnResult
from main_agent.chat_security import SecretRedactor


@pytest.fixture
def sdk(monkeypatch):
    calls = []
    closed = []
    connections = []

    class Client:
        def __init__(self, **kwargs):
            assert kwargs["api_key"] == "test-private-credential"
            connections.append((kwargs["api_key"], kwargs["base_url"]))
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            closed.append(True)

        async def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(model=kwargs["model"], choices=[SimpleNamespace(
                message=SimpleNamespace(content="你好", tool_calls=[], reasoning_content="hidden-private"),
                finish_reason="stop")], usage=SimpleNamespace(prompt_tokens=8, completion_tokens=3), id="call-1")

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-private-credential")
    monkeypatch.setattr("main_agent.production_providers.AsyncOpenAI", Client)
    return calls, closed, connections


def test_model_configuration(monkeypatch):
    monkeypatch.delenv("NOVELAGI_MODEL", raising=False)
    assert resolve_model() == "deepseek-flash"
    monkeypatch.setenv("NOVELAGI_MODEL", "other-model")
    assert resolve_model() == "other-model"
    assert resolve_model("explicit") == "explicit"
    with pytest.raises(ValueError):
        resolve_model(" ")


def test_graph_tiers_share_default_and_keep_overrides(monkeypatch):
    import importlib
    from graphMemory import config

    with monkeypatch.context() as env:
        env.setattr(config, "load_dotenv", lambda: None)
        # Reload imports dotenv's function again, so patch its source as well.
        env.setattr("dotenv.load_dotenv", lambda: None)
        env.setenv("NOVELAGI_MODEL", "shared")
        for key in ("DEEPSEEK_MODEL", "DEEPSEEK_MODEL_OPUS", "DEEPSEEK_MODEL_HAIKU"):
            env.delenv(key, raising=False)
        importlib.reload(config)
        assert (config.DEEPSEEK_MODEL, config.DEEPSEEK_MODEL_OPUS, config.DEEPSEEK_MODEL_HAIKU) == ("shared",) * 3
        env.setenv("DEEPSEEK_MODEL_OPUS", "tier-override")
        importlib.reload(config)
        assert config.DEEPSEEK_MODEL_OPUS == "tier-override"
    importlib.reload(config)


def test_factory_rebuild_pins_all_models_and_discards_hidden_data(sdk, tmp_path, monkeypatch):
    audit = tmp_path / "calls.jsonl"
    providers = build({"model": "selected", "audit_path": str(audit), "novel": "disposable"})
    assert providers.manifest
    manifest = json.loads(json.dumps(asdict(providers.manifest)))
    assert "test-private-credential" not in json.dumps(manifest)
    monkeypatch.setenv("NOVELAGI_MODEL", "changed-after-host-start")
    rebuilt = load_providers(manifest)
    assert rebuilt.manifest == providers.manifest

    async def run():
        for bundle in (providers, rebuilt):
            brief = TaskBrief("task", "s", "offline", SubAgentMode.READ)
            for gateway in (bundle.main_gateway("s"), bundle.subagent_gateway("ignored", brief, "run")):
                response = await gateway.complete(ModelRequest.from_dicts(
                    [{"role": "user", "content": "你好"}], model="wrong-request-model"))
                assert response.message.content == "你好"
                assert "hidden-private" not in repr(response)
                assert not hasattr(response.message, "reasoning_content")
            assert bundle.summarizer is not None
            summary = bundle.summarizer(bundle.main_gateway("s"))
            assert await summary.merge("", [], {}) == "你好"
    asyncio.run(run())
    assert len(sdk[0]) == len(sdk[1]) == 6
    assert {call["model"] for call in sdk[0]} == {"selected"}
    data = audit.read_text(encoding="utf-8")
    assert "reasoning_content" not in data and "test-private-credential" not in data
    assert {json.loads(line)["response_model"] for line in data.splitlines()} == {"selected"}


def test_chapter_executor_output_budget_survives_worker_rebuild(sdk):
    from main_agent.chapter_draft import ChapterBrief, draft_spec

    providers = build({"model": "selected"})
    assert providers.manifest is not None
    rebuilt = load_providers(asdict(providers.manifest))
    spec = draft_spec(ChapterBrief.parse(4, {"beats": ["clue"], "point_of_view": "limited", "tone": "quiet"}, 1200))
    chapter = TaskBrief("draft", "s", "draft", SubAgentMode.EXECUTE, acceptance_spec=spec.to_dict())
    normal = TaskBrief("read", "s", "read", SubAgentMode.READ)

    async def run():
        for bundle in (providers, rebuilt):
            for brief, budget in ((normal, 4096), (chapter, 32768), (chapter, 65536)):
                await bundle.subagent_gateway("executor", brief, "run").complete(ModelRequest.from_dicts(
                    [{"role": "user", "content": "draft"}], model="selected", max_output_tokens=budget))
    asyncio.run(run())
    assert [call["max_tokens"] for call in sdk[0]] == [4096, 32768, 65536, 4096, 32768, 65536]


@pytest.mark.parametrize("config", [{"api_key": "secret"}, {"model": 42}])
def test_manifest_rejects_unrecognized_or_non_json_string_settings(sdk, config):
    with pytest.raises(ValueError):
        build(config)


def test_wire_tool_names_roundtrip_schemas_history_and_calls_without_identity_changes():
    original = ModelRequest.from_dicts([
        {"role": "user", "content": "query"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function",
         "function": {"name": "tool.search", "arguments": '{"query":"memory"}'}}]},
        {"role": "tool", "tool_call_id": "c", "content": "found"},
    ], model="m", tools=[{"type": "function", "function": {"name": "tool.search", "parameters": {"type": "object"}}}])
    names = ProviderToolNames.for_request(original)
    wire = names.request(original)
    alias = wire.tools[0]["function"]["name"]
    assert "." not in alias and len(alias) <= 64
    assert wire.messages[1].tool_calls[0].name == alias
    assert wire.messages[2].tool_call_id == "c"
    assert original.messages[1].tool_calls[0].name == "tool.search"
    assert original.tools[0]["function"]["name"] == "tool.search"
    result = names.response(ModelResponse(Message("assistant", tool_calls=(ToolCall("next", alias, '{"query":"x"}'),))))
    assert result.message.tool_calls[0].name == "tool.search"
    assert result.message.tool_calls[0].arguments == '{"query":"x"}'
    assert names.encoded["tool.search"] == ProviderToolNames.for_request(original).encoded["tool.search"]
    unknown = names.response(ModelResponse(Message("assistant", tool_calls=(ToolCall("x", "unknown", {}),))))
    assert unknown.message.tool_calls[0].name == "unknown"


def test_wire_names_length_and_collision_fail_closed(monkeypatch):
    request = ModelRequest.from_dicts([{"role": "user", "content": "hi"}], model="m", tools=[
        {"function": {"name": name}} for name in ("a." * 100, "other.name")])
    assert all(len(alias) <= 64 for alias in ProviderToolNames.for_request(request).encoded.values())
    monkeypatch.setattr("main_agent.production_wire._alias", lambda _: "same")
    with pytest.raises(ModelError, match="collide"):
        ProviderToolNames.for_request(request)


def test_provider_exception_text_cannot_escape(sdk, monkeypatch):
    class BrokenClient:
        def __init__(self, **_): pass
        async def __aenter__(self):
            raise ModelError("invalid_model_request", "Invalid tool name; test-private-credential", status_code=400)
        async def __aexit__(self, *_): pass
    monkeypatch.setattr("main_agent.production_providers.AsyncOpenAI", BrokenClient)
    provider = build({"model": "m"})
    with pytest.raises(ModelError) as caught:
        asyncio.run(provider.main_gateway("s").complete(ModelRequest.from_dicts([{"role": "user", "content": "hi"}], model="m")))
    assert "test-private-credential" not in str(caught.value)
    assert "Invalid tool name" in str(caught.value)
    assert "400" in str(caught.value) and "invalid_model_request" in str(caught.value)
    assert caught.value.status_code == 400


def test_gateway_uses_injected_connection_after_environment_changes(sdk, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://before.invalid/v1")
    provider = build({"model": "selected"})
    gateway = provider.main_gateway("s")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "changed-environment-value")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://after.invalid/v1")
    asyncio.run(gateway.complete(ModelRequest.from_dicts([{"role": "user", "content": "hello"}], model="selected")))
    # The fake SDK asserts the original assembly-time credential in its constructor.
    assert len(sdk[0]) == 1
    assert sdk[2][0][1] == "https://before.invalid/v1"


class FakeRuntime:
    def __init__(self, *, pause=False, approvals=True, active=False):
        self.pause, self.with_approvals = pause, approvals
        self.closed = 0
        self.calls = []
        self.state = SimpleNamespace(session=SimpleNamespace(
            principal_id="principal", active_turn_id="turn" if active else None, novel_id="n"),
            approvals={"a1": SimpleNamespace(risk_summary="允许保存吗？", identity=SimpleNamespace(
                capability_id="fs.write", resource_scope=("filesystem:drafts/ch1.txt",)))})
        self.store = self

    def load_state(self, session_id: str):
        return self.state

    def create_session(self, **kwargs: Any) -> Any:
        raise AssertionError("this fixture already has its session")

    def session_ids(self):
        return ("s",)

    async def submit(self, session_id: str, content: str):
        self.calls.append(("submit", content))
        if self.pause:
            self.state.session.active_turn_id = "turn"
            return TurnResult(session_id, "turn", "paused", pending_approval_ids=("a1",) if self.with_approvals else ())
        return TurnResult(session_id, "turn", "responded", reply="中文回复")

    async def decide_approval(self, session_id: str, approval_id: str, *, approved: bool, decided_by: str, reason: str = ""):
        self.calls.append(("approval", approval_id, {"approved": approved, "decided_by": decided_by, "reason": reason}))
        self.state.session.active_turn_id = None
        self.pause = False
        return {"turn_result": TurnResult(session_id, "turn", "responded", reply="已批准" if approved else "已拒绝")}

    def decidable_effects(self, session_id: str):
        return ()

    def decide_effect(self, session_id: str, reconciliation_id: str, answer, *, principal_id: str):
        from durable_control.model.human_decision import DecisionResult, DecisionOutcome, DecisionDelivery
        self.calls.append(("effect", reconciliation_id, answer, principal_id))
        return DecisionResult(reconciliation_id, DecisionOutcome.APPLIED, DecisionDelivery.FIRST)

    async def resume(self, session_id: str, turn_id: str):
        self.calls.append(("resume", turn_id))
        self.state.session.active_turn_id = None
        return TurnResult(session_id, turn_id, "responded", reply="恢复成功")

    async def aclose(self):
        self.closed += 1


def run_loop(tmp_path, runtime, lines):
    iterator = iter(lines)
    output = []
    journal = cli.ChatJournal(tmp_path / "transcript.jsonl", SecretRedactor.from_environment(dict(os.environ)), output.append)
    code = asyncio.run(cli.run_chat(runtime, "s", lambda: next(iterator), journal, tmp_path / "audit"))
    records = [json.loads(line) for line in journal.path.read_text(encoding="utf-8").splitlines()]
    assert all(not line.startswith('{"event"') for line in output)
    return code, records


def test_commit_audit_phase_metadata_does_not_break_completed_command(tmp_path):
    """Retain commit attribution after an effect, instead of failing JSONL rendering."""
    class AuditedRuntime(FakeRuntime):
        async def submit(self, session_id: str, content: str):
            result = await super().submit(session_id, content)
            (tmp_path / "audit").write_text(json.dumps({"requested_model": "deepseek-flash",
                "response_model": "deepseek-flash", "elapsed_seconds": 1.0, "usage": {"completion_tokens": 3},
                "purpose": "chapter.commit", "phase": "TEXT_COMMITTED"}) + "\n", encoding="utf-8")
            return result
    code, records = run_loop(tmp_path, AuditedRuntime(), ["commit", "/quit"])
    assert code == 0
    assert records[0]["status"] == "responded"
    assert records[0]["model_calls"][0]["purpose"] == "chapter.commit"
    assert records[0]["model_calls"][0]["phase"] == "TEXT_COMMITTED"


@pytest.mark.parametrize("approved", [True, False])
def test_pause_decision_continue_quit_closes_once(tmp_path, approved):
    runtime = FakeRuntime(pause=True)
    command = "/approve" if approved else "/reject"
    code, records = run_loop(tmp_path, runtime, ["保存", f"{command} next 原因", "后续消息", "/quit", "不应提交"])
    assert code == 0 and runtime.closed == 1
    assert records[0]["status"] == "paused"
    assert records[0]["approval_prompts"][0]["summary"] == "允许保存吗？"
    assert records[1]["approval"] == {"approval_id": "a1", "approved": approved, "reason": "原因"}
    assert runtime.calls[-1] == ("submit", "后续消息")
    assert records[-1]["event"] == "closed"
    assert all("elapsed_seconds" in r and "model_calls" in r for r in records[:-1])


@pytest.mark.parametrize("status", ["paused", "paused_user", "paused_permission"])
def test_unsupported_pause_is_visible_and_does_not_submit_followup(tmp_path, status):
    runtime = FakeRuntime(pause=True, approvals=False)
    original = runtime.submit
    async def submit(session_id: str, content: str):
        from dataclasses import replace
        return replace(await original(session_id, content), status=status)
    runtime.submit = submit
    code, records = run_loop(tmp_path, runtime, ["等待", "补充", "/quit"])
    assert code == 2 and runtime.closed == 1
    assert "该暂停无法在命令行处理" in records[0]["message"]
    assert records[1]["event"] == "blocked"
    assert runtime.calls == [("submit", "等待")]


def test_eof_and_restart_resume(tmp_path):
    runtime = FakeRuntime(active=True)
    code, records = run_loop(tmp_path, runtime, ["新消息"])
    assert code == 0 and runtime.closed == 1
    assert runtime.calls == [("resume", "turn"), ("submit", "新消息")]
    assert records[0]["reply"] == "恢复成功"


def test_message_after_host_ends_pending_turn_uses_current_session_state(tmp_path):
    runtime = FakeRuntime(pause=True, approvals=False)
    journal = cli.ChatJournal(tmp_path / "transcript.jsonl", SecretRedactor(), lambda _line: None)
    loop = cli.ChatLoop(runtime, "s", journal, tmp_path / "audit", clock=lambda: 0.0)

    async def scenario():
        await loop.command("旧轮次")
        assert loop.pending is not None
        runtime.state.session.active_turn_id = None
        runtime.pause = False
        await loop.command("新轮次")

    asyncio.run(scenario())
    assert runtime.calls == [("submit", "旧轮次"), ("submit", "新轮次")]
    assert loop.pending is None


def test_effect_command_uses_public_port_and_displays_waiver_notice(tmp_path):
    runtime = FakeRuntime()
    body = '{"kind":"RESOLVE","resolution_kind":"EFFECT_NOT_OCCURRED","statement":"核实未发生"}'
    code, records = run_loop(tmp_path, runtime, ["/effects", f"/effect rec-1 {body}", "/quit"])
    assert code == 0 and runtime.closed == 1
    assert records[0]["waiver_notices"]
    assert runtime.calls[0][0:2] == ("effect", "rec-1")
    assert runtime.calls[0][-1] == "principal"
    assert records[1]["outcome"]["outcome"] == "APPLIED"


def test_error_and_transcript_are_redacted_and_runtime_closes(tmp_path, monkeypatch):
    monkeypatch.setenv("PRIVATE_API_KEY", "secret-with-quote\"and-newline\n")
    runtime = FakeRuntime()
    code, records = run_loop(tmp_path, runtime, ["secret-with-quote\"and-newline\n", "/unknown", "/quit"])
    text = (tmp_path / "transcript.jsonl").read_text(encoding="utf-8")
    assert code == 2 and runtime.closed == 1
    assert "secret-with-quote" not in text
    assert records[1]["error_type"] == "ValueError"


def test_script_mode_and_parser_defaults(tmp_path, monkeypatch):
    script = tmp_path / "script.txt"
    script.write_text("你好\n/quit\n", encoding="utf-8")
    runtime = FakeRuntime()
    from contextlib import nullcontext
    monkeypatch.setattr("graphMemory.embedding.service_lifecycle.ensure_embedding_service", lambda: nullcontext())
    monkeypatch.setattr(cli, "_compose", lambda *_: runtime)
    args = cli.parser().parse_args(["--workspace", str(tmp_path), "--session", "s", "--novel", "n", "--script", str(script)])
    assert args.permission_mode == "ask"
    assert asyncio.run(cli._run(args)) == 0
    assert runtime.closed == 1
    assert (tmp_path / ".novelagi/chat/transcript.jsonl").exists()


def test_console_is_readable_and_approval_identity_is_complete(tmp_path):
    runtime = FakeRuntime(pause=True)
    output = []
    lines = iter(["保存", "/approve next 同意", "/quit"])
    journal = cli.ChatJournal(tmp_path / "records.jsonl", SecretRedactor(), output.append)
    code = asyncio.run(cli.run_chat(runtime, "s", lambda: next(lines), journal, tmp_path / "audit"))
    assert code == 0
    shown = "\n".join(output)
    assert all(text in shown for text in ("等待审批：a1", "fs.write", "filesystem:drafts/ch1.txt", "允许保存吗？", "/approve next", "/reject next", "已批准"))
    assert '"event"' not in shown
    records = [json.loads(line) for line in journal.path.read_text(encoding="utf-8").splitlines()]
    assert records[0]["approval_prompts"][0]["capability_id"] == "fs.write"
    assert records[0]["approval_prompts"][0]["resource_scope"] == ["filesystem:drafts/ch1.txt"]


def test_redacted_exception_details_and_metadata_reach_both_sinks(tmp_path):
    runtime = FakeRuntime()
    async def submit(session_id: str, content: str):
        raise ModelError("provider_auth_error", 'bad token secret-quoted"value\n; check access',
                         status_code=401, provider="deepseek")
    runtime.submit = submit
    output = []
    journal = cli.ChatJournal(tmp_path / "records.jsonl", SecretRedactor.from_environment(
        {"TEST_API_KEY": 'secret-quoted"value\n'}), output.append)
    lines = iter(["hello", "/quit"])
    assert asyncio.run(cli.run_chat(runtime, "s", lambda: next(lines), journal, tmp_path / "audit")) == 2
    shown = "\n".join(output)
    transcript = journal.path.read_text(encoding="utf-8")
    assert all(word in shown for word in ("401", "provider_auth_error", "deepseek", "check access", "[redacted]"))
    assert "secret-quoted" not in shown + transcript
    error = json.loads(transcript.splitlines()[0])
    assert error["status_code"] == 401 and error["code"] == "provider_auth_error"


def test_journal_redaction_does_not_change_when_environment_changes(tmp_path, monkeypatch):
    from main_agent.chat_records import ChatRecord, CommandContext, ErrorEvent, ErrorInfo
    policy = SecretRedactor.from_environment({"API_KEY": "original-secret"})
    journal = cli.ChatJournal(tmp_path / "records.jsonl", policy, lambda _: None)
    monkeypatch.setenv("API_KEY", "new-value")
    journal.record(ChatRecord(ErrorEvent(ErrorInfo("Example", "failure original-secret")), CommandContext("s")))
    assert "original-secret" not in journal.path.read_text(encoding="utf-8")


def test_existing_session_cannot_be_used_with_another_novel(tmp_path):
    runtime = FakeRuntime()
    args = cli.parser().parse_args(["--workspace", str(tmp_path), "--session", "s", "--novel", "other"])
    with pytest.raises(ValueError, match="另一部小说"):
        cli._ensure_session(runtime, args)
    assert runtime.state.session.novel_id == "n"


def test_shared_environment_config_import_does_not_load_other_layers():
    result = subprocess.run([sys.executable, "-X", "utf8", "-c",
        "import sys; import graphMemory.config; "
        "assert not any(name in sys.modules for name in ('control_plane', 'agent', 'main_agent'))"],
        capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
