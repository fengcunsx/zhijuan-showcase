"""Offline HTTP acceptance with an injected runtime; no workspace DB or model."""
import asyncio
from dataclasses import dataclass
from itertools import count
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
pytest.importorskip('fastapi')
pytest.importorskip('uvicorn')
from fastapi.testclient import TestClient

from main_agent.chat_security import SecretRedactor
from main_agent.models import ApprovalKind
from main_agent.turn_result import TurnResult
from main_agent.test_chat_cli import FakeRuntime
from web_host.app import create_app
from web_host.contracts import HostSettings
from web_host.host import WebHost
from web_host.identity import ReadableSessionIds

SECRET = 'injected-fake-secret'
BASE = 'http://127.0.0.1:8765'
AUTH = {'Authorization': 'Bearer access'}
ANSWER = {'kind': 'RESOLVE', 'resolution_kind': 'EFFECT_NOT_OCCURRED', 'statement': '核实未发生'}


@dataclass
class Binding:
    reconciliation_id: str
    reason: str = 'UNSAFE_EFFECT_UNKNOWN'
    resolvable: bool = True
    waivable: bool = True
    target_identity_json: str = '{"private":"local evidence record"}'


@dataclass
class Obligation:
    binding: Binding
    detail: str = '核对副作用'


class Runtime(FakeRuntime):
    def __init__(self):
        super().__init__()
        self.states = {'s': self.state}
        self.state.session.created_at = '2026-10-28T01:00:00Z'
        self.state.session.updated_at = '2026-10-28T02:00:00Z'
        self.state.approvals['a1'].approval_id = 'a1'
        self.state.approvals['a1'].status = 'pending'
        self.waiting = False
        self.resume_blocked = False
        self.failure = None

    def load_state(self, session_id):
        return self.states[session_id]

    def session_ids(self):
        return tuple(self.states)

    def create_session(self, **kwargs):
        from copy import deepcopy
        state = deepcopy(self.state)
        state.session.novel_id = kwargs['novel_id']
        state.session.active_turn_id = None
        state.approvals = {}
        self.states[kwargs['session_id']] = state

    async def submit(self, session_id, content, *, memory_reference=None):
        self.calls.append(('submit', session_id, content))
        if memory_reference is not None:
            self.calls.append(('memory_reference', memory_reference.to_dict()))
        if content == 'hold':
            self.waiting = True
            await asyncio.Event().wait()
        if content == 'error':
            raise ValueError('failure ' + SECRET)
        if content == 'failed main':
            self.states[session_id].session.active_turn_id = 'turn-failed'
            return TurnResult(session_id, 'turn-failed', 'paused_user', error={
                'code': self.failure['code'], 'message': self.failure['message'],
            })
        if content == 'pause':
            self.states[session_id].session.active_turn_id = 'turn'
            return TurnResult(session_id, 'turn', 'paused', pending_approval_ids=('a1',))
        return TurnResult(session_id, 'turn', 'responded', reply=SECRET)

    def decidable_effects(self, session_id):
        return (Obligation(Binding('r1')),)

    def turn_recovery_status(self, session_id):
        turn_id = self.load_state(session_id).session.active_turn_id
        if not turn_id:
            return None
        status = {'turn_id': turn_id, 'phase': 'effect' if self.resume_blocked else 'resume',
                'message': '先核对操作结果。' if self.resume_blocked else '可以继续原轮次。',
                'can_resume': not self.resume_blocked}
        if self.failure is not None:
            status['failure'] = dict(self.failure)
        return status

    def end_failed_turn(self, session_id, turn_id):
        if self.load_state(session_id).session.active_turn_id != turn_id:
            raise ValueError('当前轮次已变化，请查看最新状态。')
        self.calls.append(('end_failed_turn', session_id, turn_id))
        self.load_state(session_id).session.active_turn_id = None


class Chapters:
    def list(self):
        return [dict(chapter=1, title=SECRET, word_count=2, status='completed')]

    def change_log_chapters(self):
        return sorted({row["chapter"] for row in self.list() if row["status"] == "completed"}, reverse=True)

    def read(self, number):
        if number != 1:
            raise FileNotFoundError()
        return dict(chapter=1, title='标题', text=SECRET)


@pytest.fixture
def setup(tmp_path):
    runtime = Runtime()
    ids = count()
    host = WebHost(runtime, HostSettings(tmp_path, 'n', 'offline'), SecretRedactor((SECRET,)), Chapters(),
                   transcript=tmp_path / 'chat.jsonl', audit=tmp_path / 'audit', new_id=lambda: f'id-{next(ids)}',
                   new_session_id=ReadableSessionIds(lambda: datetime(2026, 10, 28, 15, 30, 12), lambda: 'ab12'))
    app = create_app(lambda: host, token='access', port=8765)
    with TestClient(app, base_url=BASE, headers=AUTH, raise_server_exceptions=False) as client:
        yield client, host, runtime
    assert runtime.closed == 1


def settle(client, host):
    async def wait():
        await asyncio.gather(*tuple(host.tasks))
    client.portal.call(wait)


def test_all_read_endpoints_and_creation(setup):
    client, host, runtime = setup
    assert client.get('/api/info').json()['novel_id'] == 'n'
    assert client.get('/api/sessions').json()[0] == dict(session_id='s', title=None,
        created_at='2026-10-28T01:00:00Z',
        has_unfinished_turn=False, last_record_at='2026-10-28T02:00:00Z')
    assert client.get('/api/sessions/s').json()['approval_prompts'][0]['approval_id'] == 'a1'
    assert client.get('/api/sessions/s/history').json() == []
    assert client.get('/api/chapters').json()[0]['title'] == '[redacted]'
    assert client.get('/api/chapters/1').json()['text'] == '[redacted]'
    assert client.get('/api/commits').json() == []
    assert client.get('/').status_code == 200
    assert 'npm --prefix web ci' in client.get('/').text
    assert 'npm --prefix web run build' in client.get('/').text
    created = client.post('/api/sessions', json={})
    assert created.status_code == 201
    assert created.json()['session_id'] == 's-20261028-153012-ab12'
    assert client.post('/api/sessions', json={'session_id': 'other'}).json()['session_id'] == 'other'
    assert runtime.load_state('other').session.novel_id == 'n'
    assert client.post('/api/sessions', json={'session_id': 'other'}).status_code == 409
    assert client.post('/api/sessions', json={'session_id': ' '}).status_code == 400


def test_web_start_reattaches_one_recoverable_active_turn(tmp_path):
    """A restarted Web host resumes the persisted Turn once before serving requests."""
    runtime = Runtime()
    runtime.state.session.active_turn_id = 'turn'
    host = WebHost(runtime, HostSettings(tmp_path, 'n', 'offline'), SecretRedactor(), Chapters(),
                   transcript=tmp_path / 'chat.jsonl', audit=tmp_path / 'audit', new_id=lambda: 'id',
                   initial_session='s')
    app = create_app(lambda: host, token='access', port=8765)
    with TestClient(app, base_url=BASE, headers=AUTH) as client:
        async def finish():
            await asyncio.gather(*tuple(host.tasks))

        client.portal.call(finish)
        assert runtime.calls == [('resume', 'turn')]
        assert host.snapshot('s')['active_turn_id'] is None
        client.portal.call(host._resume_initial_turn)
        assert runtime.calls == [('resume', 'turn')]
    assert runtime.closed == 1


def test_web_start_discovers_active_persisted_session_when_not_selected(tmp_path):
    """The normal Web entry point recovers old sessions without a CLI session flag."""
    runtime = Runtime()
    runtime.state.session.active_turn_id = 'turn'
    host = WebHost(runtime, HostSettings(tmp_path, 'n', 'offline'), SecretRedactor(), Chapters(),
                   transcript=tmp_path / 'chat.jsonl', audit=tmp_path / 'audit', new_id=lambda: 'id')
    app = create_app(lambda: host, token='access', port=8765)
    with TestClient(app, base_url=BASE, headers=AUTH) as client:
        async def finish():
            await asyncio.gather(*tuple(host.tasks))

        client.portal.call(finish)
        assert runtime.calls == [('resume', 'turn')]
        assert client.get('/api/sessions/s').json()['active_turn_id'] is None
    assert runtime.closed == 1


def test_web_start_waits_for_running_turn_then_attaches_once(tmp_path):
    """A startup Run that is still settling is probed, then resumed once when ready."""
    runtime = Runtime()
    runtime.state.session.active_turn_id = 'turn'
    runtime.recovery_phase = 'running'
    original_status = runtime.turn_recovery_status

    def status(session_id):
        value = original_status(session_id)
        value['phase'] = runtime.recovery_phase
        value['can_resume'] = runtime.recovery_phase == 'resume'
        return value

    runtime.turn_recovery_status = status
    host = WebHost(runtime, HostSettings(tmp_path, 'n', 'offline'), SecretRedactor(), Chapters(),
                   transcript=tmp_path / 'chat.jsonl', audit=tmp_path / 'audit', new_id=lambda: 'id')
    host._turn_recovery_interval = .01
    app = create_app(lambda: host, token='access', port=8765)
    with TestClient(app, base_url=BASE, headers=AUTH) as client:
        assert runtime.calls == []
        runtime.recovery_phase = 'resume'

        async def wait_for_resume():
            for _ in range(100):
                if runtime.calls:
                    return
                await asyncio.sleep(.01)

        client.portal.call(wait_for_resume)
        assert runtime.calls == [('resume', 'turn')]
        client.portal.call(wait_for_resume)
        assert runtime.calls == [('resume', 'turn')]
    assert runtime.closed == 1


def test_web_start_does_not_retry_a_failed_model_recovery(tmp_path):
    """Once admission starts, a model failure is left for explicit user retry."""
    runtime = Runtime()
    runtime.state.session.active_turn_id = 'turn'
    calls = []

    async def fail_resume(session_id, turn_id):
        calls.append((session_id, turn_id))
        raise RuntimeError('model unavailable')

    runtime.resume = fail_resume
    host = WebHost(runtime, HostSettings(tmp_path, 'n', 'offline'), SecretRedactor(), Chapters(),
                   transcript=tmp_path / 'chat.jsonl', audit=tmp_path / 'audit', new_id=lambda: 'id')
    host._turn_recovery_interval = .01
    app = create_app(lambda: host, token='access', port=8765)
    with TestClient(app, base_url=BASE, headers=AUTH) as client:
        async def wait_for_failure():
            for _ in range(100):
                if calls:
                    return
                await asyncio.sleep(.01)

        client.portal.call(wait_for_failure)
        client.portal.call(asyncio.sleep, .05)
        assert calls == [('s', 'turn')]
    assert runtime.closed == 1


def test_web_restart_leaves_known_main_failure_for_author_choice(tmp_path):
    runtime = Runtime()
    runtime.state.session.active_turn_id = 'turn'
    runtime.failure = {'code': 'recovery_budget_exhausted', 'message': '已用尽故障重试次数。', 'can_end': True}
    host = WebHost(runtime, HostSettings(tmp_path, 'n', 'offline'), SecretRedactor(), Chapters(),
                   transcript=tmp_path / 'chat.jsonl', audit=tmp_path / 'audit', new_id=lambda: 'id')
    app = create_app(lambda: host, token='access', port=8765)
    with TestClient(app, base_url=BASE, headers=AUTH) as client:
        assert client.get('/api/sessions/s').json()['recovery']['failure'] == runtime.failure
        assert runtime.calls == []
        assert client.post('/api/sessions/s/resume', json={'turn_id': 'turn'}).status_code == 202
        settle(client, host)
        assert runtime.calls == [('resume', 'turn')]


def test_web_start_recovery_is_single_flight_and_keeps_human_blocker(tmp_path):
    """A second startup probe is inert, while an unsafe Turn stays for review."""
    runtime = Runtime()
    runtime.state.session.active_turn_id = 'turn'
    runtime.resume_blocked = True
    host = WebHost(runtime, HostSettings(tmp_path, 'n', 'offline'), SecretRedactor(), Chapters(),
                   transcript=tmp_path / 'chat.jsonl', audit=tmp_path / 'audit', new_id=lambda: 'id',
                   initial_session='s')
    app = create_app(lambda: host, token='access', port=8765)
    with TestClient(app, base_url=BASE, headers=AUTH) as client:
        assert runtime.calls == []
        assert host.snapshot('s')['recovery']['can_resume'] is False
        client.portal.call(host._resume_initial_turn)
        assert runtime.calls == []
    assert runtime.closed == 1


def test_memory_routes_revalidate_reference_and_preserve_user_message(setup):
    from graphMemory.models.change_records import EntityCreated
    from web_host.memory import WorkspaceMemory
    from workspace import WorkspaceManager

    client, host, runtime = setup
    workspace = WorkspaceManager(host.settings.workspace)
    workspace.init_workspace()
    workspace.step_commit_extract(1, [
        EntityCreated(novel_id="n", uid="entity-q", name="阿青", type="人物", world_id="W0"),
    ])
    host.memory = WorkspaceMemory(workspace, "n")
    result = client.get("/api/memory/changes", params={"chapter": 1}).json()
    assert result["chapter"] == 1
    change = result["changes"][0]
    assert change["entities"][0]["uid"] == "entity-q"
    assert client.get("/api/memory/changes?chapter=2").status_code == 404
    assert client.get("/api/memory/changes?chapter=0").status_code == 400

    index = client.get("/api/memory/wiki").json()["entries"]
    path = next(item["path"] for item in index if item["path"] == "memory/memory.md")
    assert client.get("/api/memory/wiki/document", params={"path": path}).json()["path"] == path
    assert client.get("/api/memory/wiki/document", params={"path": "../extracts/0001.json"}).status_code == 404

    route = "/api/sessions/s/messages"
    reference = {"kind": "change", "chapter": 1, "change_id": change["change_id"]}
    text = "这条记录来自哪一章？"
    assert client.post(route, json={"text": text, "reference": {**reference, "label": "冒充用户原话"}}).status_code == 400
    assert client.post(route, json={"text": text, "reference": {**reference, "change_id": "missing"}}).status_code == 409
    assert not runtime.calls
    assert client.post(route, json={"text": text, "reference": reference}).status_code == 202
    settle(client, host)
    assert ('submit', 's', text) in runtime.calls
    record = client.get('/api/sessions/s/history').json()[-1]["record"]
    assert record["input"] == text
    assert record["memory_reference"] == {
        **reference, "label": change["text"], "world_id": "W0",
    }
    host.chapters.change_log_chapters = lambda: []
    assert client.post(route, json={"text": text, "reference": reference}).status_code == 404


def test_memory_commit_invalidates_stream_and_reconnect_reads_latest(tmp_path):
    from web_host.memory_events import WorkspaceMemoryRevision

    revision = WorkspaceMemoryRevision(tmp_path, "n")
    host = WebHost(Runtime(), HostSettings(tmp_path, 'n', 'offline'), SecretRedactor(), Chapters(),
                   transcript=tmp_path / 'chat', audit=tmp_path / 'audit', new_id=lambda: 'id',
                   memory_revision=revision)
    app = create_app(lambda: host, token='access', port=8765, heartbeat=.01)
    app.state.host = host
    stream = next(route.endpoint for route in app.routes if route.path == '/api/sessions/{sid}/stream')

    async def run():
        def value(line):
            return json.loads(line.removeprefix('data: '))

        await host.start()
        iterator = (await stream("s")).body_iterator
        try:
            initial = value(await anext(iterator))
            assert initial == {"type": "memory_updated", "revision": revision()}
            journal = tmp_path / ".novelagi/memory_repairs/repair.json"
            journal.parent.mkdir(parents=True)
            receipt = {"request": {"novel_id": "n"}, "correction_id": "corr-1", "phase": "FINALIZING"}
            journal.write_text(json.dumps(receipt), encoding="utf-8")
            await host.refresh_memory_revision()
            assert value(await anext(iterator)) == {"type": "ping"}
            journal.write_text(json.dumps({**receipt, "phase": "FINALIZED"}), encoding="utf-8")
            await host.refresh_memory_revision()
            updated = value(await anext(iterator))
            assert updated["revision"] != initial["revision"]
            assert updated["type"] == "memory_updated"
            reconnection = (await stream("s")).body_iterator
            try:
                assert value(await anext(reconnection)) == updated
            finally:
                await reconnection.aclose()
        finally:
            await iterator.aclose()
            await host.close()

    asyncio.run(run())


def test_change_log_defaults_to_latest_finalized_chapter_in_one_request(setup, monkeypatch):
    from graphMemory.models.change_records import EntityCreated
    from web_host.memory import WorkspaceMemory
    from workspace import WorkspaceManager

    client, host, _ = setup
    workspace = WorkspaceManager(host.settings.workspace)
    workspace.init_workspace()
    host.memory = WorkspaceMemory(workspace, "n")
    for chapter in (1, 2, 3):
        workspace.step_commit_extract(chapter, [
            EntityCreated(novel_id="n", uid=f"entity-{chapter}", name=f"人物{chapter}",
                          type="人物", world_id="W0", summary="这段摘要过长", story_from=100),
        ])
    rows = [{"chapter": 1, "status": "completed"}, {"chapter": 2, "status": "unverified"},
            {"chapter": 3, "status": "unverified"}]
    monkeypatch.setattr(host.chapters, "list", lambda: rows)

    first = client.get("/api/memory/changes").json()
    assert first["chapters"] == [1] and first["chapter"] == 1
    assert first["changes"][0]["text"] == "新增人物 · 人物1"
    assert client.get("/api/memory/changes?chapter=2").status_code == 404
    rows[1]["status"] = "completed"
    latest = client.get("/api/memory/changes").json()
    assert latest["chapters"] == [2, 1] and latest["chapter"] == 2
    assert latest["changes"][0]["text"] == "新增人物 · 人物2"
    assert client.get("/api/memory/changes?chapter=1").json()["chapter"] == 1


def test_operation_publishes_memory_revision_before_idle(tmp_path):
    revision = "initial"

    class WritingRuntime(Runtime):
        async def submit(self, session_id, content, **kwargs):
            nonlocal revision
            revision = "finalized"
            return await super().submit(session_id, content, **kwargs)

    host = WebHost(WritingRuntime(), HostSettings(tmp_path, 'n', 'offline'), SecretRedactor(),
                   Chapters(), transcript=tmp_path / 'chat', audit=tmp_path / 'audit',
                   new_id=lambda: 'id', memory_revision=lambda: revision)

    async def run():
        await host.start()
        try:
            host.session('s')
            queue = host.events['s'].subscribe()
            host.admit('s', 'message', '完成章节')
            await asyncio.gather(*tuple(host.tasks))
            events = [queue.get_nowait() for _ in range(queue.qsize())]
            updated = {'type': 'memory_updated', 'revision': 'finalized'}
            idle = {'type': 'busy', 'busy': False, 'operation': None}
            assert events.index(updated) < events.index(idle)
        finally:
            await host.close()

    asyncio.run(run())

def test_inline_effect_approval_uses_the_structured_choice(setup, monkeypatch):
    client, host, runtime = setup
    choices = ('confirm_effect', 'confirm_no_effect', 'effect_unknown')
    runtime.state.approvals['a1'].inline_effect_choices = choices

    async def decide(session, approval, *, decision, decided_by, reason):
        runtime.calls.append(('inline', session, approval, decision, reason))
        return {'turn_result': TurnResult(session, 'turn', 'responded')}

    monkeypatch.setattr(runtime, 'decide_inline_effect', decide, raising=False)
    assert client.get('/api/sessions/s').json()['approval_prompts'][0]['inline_effect_choices'] == list(choices)
    route = '/api/sessions/s/approvals/a1/effect'
    assert client.post(route, json={'decision': 'cancel'}).status_code == 400
    assert client.post(route, json={'decision': 'confirm_no_effect', 'reason': '确认没有写入'}).status_code == 202
    settle(client, host)
    assert ('inline', 's', 'a1', 'confirm_no_effect', '确认没有写入') in runtime.calls
    event = client.get('/api/sessions/s/history').json()[-1]
    assert event['record']['approval']['inline_effect_decision'] == 'confirm_no_effect'


def test_message_approval_resume_and_effect_share_dispatch(setup):
    client, host, runtime = setup
    assert client.post('/api/sessions/s/messages', json={'text': 'pause'}).status_code == 202
    settle(client, host)
    assert client.get('/api/sessions/s').json()['active_turn_id'] == 'turn'
    assert client.post('/api/sessions/s/messages', json={'text': 'blocked'}).status_code == 409
    result = client.post('/api/sessions/s/approvals/a1', json={'approved': True, 'reason': '同意'})
    assert result.status_code == 202 and result.json()['operation_id']
    settle(client, host)
    assert runtime.calls[-1][0:2] == ('approval', 'a1')
    runtime.state.session.active_turn_id = 'turn'
    assert client.post('/api/sessions/s/resume', json={'turn_id': 'turn'}).status_code == 202
    settle(client, host)
    assert runtime.calls[-1] == ('resume', 'turn')
    assert client.post('/api/sessions/s/effects/r1', json={'answer': ANSWER}).status_code == 202
    settle(client, host)
    assert runtime.calls[-1][0:2] == ('effect', 'r1')


@pytest.mark.parametrize('approved', [True, False])
def test_human_can_decide_child_tool_permission_while_parent_is_busy(setup, monkeypatch, approved):
    client, host, runtime = setup
    parent_done = asyncio.Event()
    fields = vars(runtime.state.approvals['a1']).copy()
    del fields['approval_id']

    async def submit(session, content, *, memory_reference=None):
        runtime.state.session.active_turn_id = 'turn'
        runtime.state.agent_runs = {
            'child': SimpleNamespace(agent_id='memory-edit', task_id='repair', turn_id='turn'),
            'other': SimpleNamespace(agent_id='memory-edit', task_id='old-repair', turn_id='old-turn'),
        }
        runtime.state.approvals = {
            'a1': SimpleNamespace(**fields, approval_id='a1'),
            'child-approval': SimpleNamespace(
                **fields, approval_id='child-approval', kind=ApprovalKind.TOOL_PERMISSION,
                agent_run_id='child', task_id='repair',
            ),
            'other-approval': SimpleNamespace(
                **fields, approval_id='other-approval', kind=ApprovalKind.TOOL_PERMISSION,
                agent_run_id='other', task_id='old-repair',
            ),
        }
        await parent_done.wait()
        return TurnResult(session, 'turn', 'responded', reply='修复任务已结束')

    async def decide(session, approval_id, *, approved, decided_by, reason):
        runtime.calls.append((session, approval_id, approved, decided_by, reason))
        assert host.operations[session] == 'message'
        runtime.state.approvals[approval_id].status = 'approved' if approved else 'rejected'
        parent_done.set()
        return {}

    monkeypatch.setattr(runtime, 'submit', submit)
    monkeypatch.setattr(runtime, 'decide_approval', decide)
    assert client.post('/api/sessions/s/messages', json={'text': '请修正记忆'}).status_code == 202
    snapshot = client.get('/api/sessions/s').json()
    assert snapshot['busy'] is True
    assert [prompt['approval_id'] for prompt in snapshot['approval_prompts']
            if prompt.get('actionable_while_busy')] == ['child-approval']
    payload = {'approved': approved, 'reason': '我的决定'}
    try:
        for aid in ('a1', 'other-approval'):
            assert client.post(f'/api/sessions/s/approvals/{aid}', json=payload).status_code == 409
        assert client.post('/api/sessions/s/approvals/child-approval', json=payload).status_code == 202
    finally:
        client.portal.call(parent_done.set)
        settle(client, host)
    assert runtime.calls == [('s', 'child-approval', approved, 'principal', '我的决定')]
    history = client.get('/api/sessions/s/history').json()
    decisions = [row['record']['approval'] for row in history if row['record'].get('approval')]
    assert len(decisions) == 1 and decisions[0]['approval_id'] == 'child-approval'
    assert client.get('/api/sessions/s').json()['busy'] is False


def test_resume_rejects_stale_turn_and_effect_blocker(setup):
    client, host, runtime = setup
    runtime.state.session.active_turn_id = 'turn-new'
    runtime.resume_blocked = True
    assert client.get('/api/sessions/s').json()['recovery']['can_resume'] is False
    route = '/api/sessions/s/resume'
    assert client.post(route, json={'turn_id': 'turn-old'}).json()['error']['code'] == 'stale_turn'
    assert client.post(route, json={'turn_id': 'turn-new'}).json()['error']['code'] == 'turn_not_resumable'
    assert not runtime.calls
    runtime.resume_blocked = False
    assert client.post(route, json={'turn_id': 'turn-new'}).status_code == 202
    settle(client, host)
    assert runtime.calls[-1] == ('resume', 'turn-new')


def test_failed_main_turn_projects_reason_and_can_end_synchronously(setup):
    client, host, runtime = setup
    runtime.failure = {
        'code': 'checkpoint_tool_view_changed',
        'message': '工具定义在本轮暂停期间发生了变化，原执行无法恢复。',
        'can_end': True,
    }
    assert client.post('/api/sessions/s/messages', json={'text': 'failed main'}).status_code == 202
    settle(client, host)

    snapshot = client.get('/api/sessions/s').json()
    assert snapshot['recovery']['failure'] == runtime.failure
    assert snapshot['recovery']['can_resume'] is True

    result = client.post('/api/sessions/s/end-turn', json={'turn_id': 'turn-failed'})
    assert result.status_code == 200
    assert result.json() == {'turn_id': 'turn-failed', 'status': 'ended'}
    assert runtime.calls[-1] == ('end_failed_turn', 's', 'turn-failed')
    assert runtime.state.session.active_turn_id is None
    assert host.snapshot('s')['recovery'] is None
    assert client.get('/api/sessions/s').json()['busy'] is False
    assert client.post('/api/sessions/s/messages', json={'text': 'new user turn'}).status_code == 202
    settle(client, host)
    assert runtime.calls[-1] == ('submit', 's', 'new user turn')


def test_failed_main_turn_end_rejects_without_runtime_permission(setup):
    client, host, runtime = setup
    runtime.state.session.active_turn_id = 'turn-failed'
    runtime.failure = {
        'code': 'max_iterations',
        'message': '主 Agent 已达到本次执行的步数上限。',
        'can_end': False,
    }
    response = client.post('/api/sessions/s/end-turn', json={'turn_id': 'turn-failed'})
    assert response.status_code == 409
    assert response.json()['error']['code'] == 'turn_not_endable'
    assert not runtime.calls

    runtime.failure['can_end'] = True
    host.operations['s'] = 'message'
    response = client.post('/api/sessions/s/end-turn', json={'turn_id': 'turn-failed'})
    assert response.status_code == 409
    assert response.json()['error']['code'] == 'session_busy'
    host.operations.clear()


def test_chapter_commit_state_and_retry_are_bound_to_approved_task(setup):
    client, host, runtime = setup
    item = {'chapter': 4, 'source_session': 's', 'draft_task_id': 'draft-four',
            'phase': 'TEXT_COMMITTED', 'status': 'unknown', 'budget_used': 1, 'message': ''}

    def retry(session, task):
        runtime.calls.append(('chapter_retry', session, task))
        item['status'] = 'running'
        return item

    runtime.novel_commits = SimpleNamespace(snapshot=lambda: [item.copy()], retry=retry)
    route = '/api/sessions/s/commits/draft-four/retry'
    snapshot = client.get('/api/sessions/s').json()
    assert snapshot['chapter_commits'][0]['status'] == 'unknown'
    assert snapshot['chapter_commits'][0]['can_retry'] is False
    assert client.post(route).status_code == 409
    assert not runtime.calls
    item['status'] = 'failed'
    assert client.get('/api/commits').json()[0]['can_retry'] is True
    assert client.post(route).status_code == 202
    settle(client, host)
    assert runtime.calls == [('chapter_retry', 's', 'draft-four')]
    assert client.get('/api/commits').json()[0]['status'] == 'running'
    assert client.post(route).status_code == 409
    assert client.get('/api/sessions/s/history').json()[-1]['record']['event'] == 'commit_retry'


@pytest.mark.parametrize('path,body,status', [
    ('/api/sessions/missing/messages', {'text': 'hello'}, 404),
    ('/api/sessions/s/messages', {'text': ''}, 400),
    ('/api/sessions/s/messages', {'text': '/resume'}, 400),
    ('/api/sessions/s/messages', {'text': 42}, 400),
    ('/api/sessions/s/resume', None, 400),
    ('/api/sessions/s/resume', {'turn_id': 'old'}, 409),
    ('/api/sessions/s/approvals/missing', {'approved': True}, 404),
    ('/api/sessions/s/approvals/a1', {'approved': 'true'}, 400),
    ('/api/sessions/s/effects/r1', {'answer': {}}, 400),
    ('/api/sessions/s/effects/missing', {'answer': ANSWER}, 404),
])
def test_write_refusals(setup, path, body, status):
    client, _, _ = setup
    result = client.post(path, json=body) if body is not None else client.post(path)
    assert result.status_code == status, result.text
    assert set(result.json()) == {'error'}


@pytest.mark.parametrize('path,status', [('/api/sessions/missing', 404),
    ('/api/sessions/missing/history', 404), ('/api/sessions/missing/stream', 404),
    ('/api/sessions/s/history?after=-1', 400), ('/api/sessions/s/history?after=bad', 400),
    ('/api/chapters/0', 400), ('/api/chapters/bad', 400), ('/api/chapters/9', 404), ('/api/missing', 404)])
def test_read_refusals(setup, path, status):
    assert setup[0].get(path).status_code == status


def test_security_and_wrong_novel(setup):
    client, _, runtime = setup
    assert client.get('/api/info', headers={'Authorization': ''}).status_code == 401
    assert client.get('/api/info', headers={'Authorization': 'Bearer wrong'}).status_code == 401
    assert client.get('/api/info', headers={'Host': 'evil.example:8765'}).status_code == 400
    assert client.get('/api/info', headers={'Host': 'localhost:8765'}).status_code == 200
    assert client.get('/api/info', headers={'Host': 'localhost'}).status_code == 400
    assert client.get('/api/sessions/s/stream?token=wrong').status_code == 401
    runtime.state.session.novel_id = 'foreign'
    assert client.get('/api/sessions').json() == []
    assert client.get('/api/sessions/s').status_code == 404


def test_busy_admission_shutdown_and_independent_sessions(setup):
    client, host, runtime = setup
    assert client.post('/api/sessions/s/messages', json={'text': 'hold'}).status_code == 202
    snapshot = client.get('/api/sessions/s').json()
    assert snapshot['busy'] and snapshot['operation'] == 'message'
    for suffix, body in [('messages', {'text': 'new'}), ('resume', {'turn_id': 'turn'}),
                         ('approvals/a1', {'approved': True}), ('effects/r1', {'answer': ANSWER})]:
        assert client.post('/api/sessions/s/' + suffix, json=body).status_code == 409
    assert client.post('/api/sessions', json={'session_id': 'second'}).status_code == 201
    assert client.post('/api/sessions/second/messages', json={'text': 'hello'}).status_code == 202
    # The held operation is cancelled by lifespan shutdown; close still runs once.


def test_history_redaction_ordinals_and_two_subscribers(setup):
    client, host, _ = setup
    client.get('/api/sessions/s')
    events = host.events['s']
    first, second = client.portal.call(events.subscribe), client.portal.call(events.subscribe)
    for text in ('hello', 'error'):
        assert client.post('/api/sessions/s/messages', json={'text': text}).status_code == 202
        settle(client, host)
    history = client.get('/api/sessions/s/history').json()
    assert [r['seq'] for r in history] == [1, 2]
    assert client.get('/api/sessions/s/history?after=1').json() == history[1:]
    for queue in (first, second):
        received = []
        while not queue.empty():
            received.append(queue.get_nowait())
        assert [{k: e[k] for k in ('seq', 'record')} for e in received if e['type'] == 'record'] == history
        assert SECRET not in json.dumps(received)
    assert SECRET not in client.get('/api/sessions/s/history').text
    assert history[1]['record']['event'] == 'error'
    assert history[0]['record'] == json.loads(host.transcript.read_text(encoding='utf-8').splitlines()[0])


def test_internal_error_and_static_files_are_safe(setup, tmp_path):
    client, host, _ = setup
    def fail():
        raise RuntimeError('broken ' + SECRET)
    host.chapters.list = fail
    result = client.get('/api/chapters')
    assert result.status_code == 500 and SECRET not in result.text
    assert result.json()['error']['type'] == 'RuntimeError'
    dist = tmp_path / 'dist'
    dist.mkdir()
    (dist / 'index.html').write_text('<p>built</p>', encoding='utf-8')
    static_host = WebHost(Runtime(), host.settings, host.redactor, Chapters(), transcript=tmp_path / 'static-chat',
                          audit=tmp_path / 'audit', new_id=lambda: 'id')
    app = create_app(lambda: static_host, token='access', port=8765, dist=dist)
    with TestClient(app, base_url=BASE) as static:
        assert static.get('/').text == '<p>built</p>'


def test_workspace_chapters_are_read_only_and_completion_is_canonical(tmp_path):
    from web_host.chapters import WorkspaceChapters
    from web_host.contracts import HostError
    from workspace.workspace_manager import WorkspaceManager
    from orchestration.journal import ChapterJournalStore
    manager = WorkspaceManager(tmp_path)
    manager.init_workspace()
    manager.chapters.commit(1, 1, '  正文\n第二行', title='标题')
    chapters = WorkspaceChapters(tmp_path, 'n')
    assert chapters.read(1)['status'] == 'unverified'
    assert chapters.read(1)['text'] == '  正文\n第二行'
    ChapterJournalStore(tmp_path).save(dict(novel_id='n', chapter=1, volume=1, phase='FINALIZED'))
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    assert chapters.read(1)['text'] == '  正文\n第二行'
    assert chapters.list()[0]['status'] == 'completed'
    assert set(chapters.list()[0]) == {'chapter', 'volume', 'title', 'word_count', 'committed_at', 'status'}
    assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}


def test_change_log_catalogue_skips_active_chapters_without_reading_prose(tmp_path, monkeypatch):
    from orchestration.journal import ChapterJournalStore
    from web_host.chapters import WorkspaceChapters
    from workspace import WorkspaceManager

    workspace = WorkspaceManager(tmp_path)
    workspace.init_workspace()
    for number in range(1, 4):
        workspace.chapters.commit(number, 1, '正文', title=f'第{number}章')
    journals = ChapterJournalStore(tmp_path)
    journals.save(dict(novel_id='n', chapter=2, volume=1, phase='FINALIZED'))
    journals.save(dict(novel_id='n', chapter=3, volume=1, phase='TEXT_COMMITTED'))
    view = WorkspaceChapters(tmp_path, 'n')

    def forbid_prose_read(*_):
        pytest.fail('the Change Log catalogue only needs chapter numbers and publication status')

    monkeypatch.setattr(view.store, 'read_meta', forbid_prose_read)
    assert view.change_log_chapters() == [2, 1]
    journals.save(dict(novel_id='n', chapter=3, volume=1, phase='FINALIZED'))
    assert view.change_log_chapters() == [3, 2, 1]


def test_start_failure_closes_runtime(tmp_path):
    runtime = Runtime()
    class BadHost(WebHost):
        async def start(self):
            raise ValueError('startup failed')
    host = BadHost(runtime, HostSettings(tmp_path, 'n', 'offline'), SecretRedactor(), Chapters(),
                   transcript=tmp_path / 'chat', audit=tmp_path / 'audit', new_id=lambda: 'id')
    with pytest.raises(ValueError, match='startup failed'):
        with TestClient(create_app(lambda: host, token='access', port=8765), base_url=BASE):
            pass
    assert runtime.closed == 1


def test_sse_ping_serialization_and_disconnect(tmp_path):
    runtime = Runtime()
    host = WebHost(runtime, HostSettings(tmp_path, 'n', 'offline'), SecretRedactor((SECRET,)), Chapters(),
                   transcript=tmp_path / 'chat', audit=tmp_path / 'audit', new_id=lambda: 'id')
    app = create_app(lambda: host, token='access', port=8765, heartbeat=.01)
    app.state.host = host
    endpoint = next(getattr(route, 'endpoint') for route in app.routes if getattr(route, 'path', '') == '/api/sessions/{sid}/stream')
    async def verify():
        response = await endpoint('s')
        iterator = response.body_iterator
        assert json.loads((await anext(iterator)).removeprefix('data: ')) == {'type': 'ping'}
        host.events['s'].publish({'type': 'progress', 'text': SECRET})
        assert '[redacted]' in await anext(iterator)
        await iterator.aclose()
        assert not host.events['s'].subscribers
        await host.close()
    asyncio.run(verify())


def test_decided_approval_and_invalid_json(setup):
    client, _, runtime = setup
    runtime.state.approvals['a1'].status = 'approved'
    assert client.post('/api/sessions/s/approvals/a1', json={'approved': False}).status_code == 409
    assert client.post('/api/sessions/s/messages', content='{bad', headers={'Content-Type': 'application/json'}).status_code == 400


def test_entry_point_uses_loopback_and_closes_on_bad_initial_session(tmp_path, monkeypatch, capsys):
    from contextlib import nullcontext
    from web_host import cli
    runtime = Runtime()
    calls = []
    monkeypatch.setattr(cli, '_compose', lambda *_: runtime)
    monkeypatch.setattr(cli, 'load_dotenv', lambda: None)
    monkeypatch.setattr(cli, 'frontend_dist', lambda: tmp_path / 'missing-dist')
    monkeypatch.setattr('graphMemory.embedding.service_lifecycle.ensure_embedding_service', lambda: nullcontext())
    async def startup(server, sockets=None):
        server.started = True
        calls.append("ready")

    def serve(server):
        config = server.config
        calls.append((config.host, config.port, config.access_log, config.timeout_graceful_shutdown))
        with TestClient(config.app, base_url=BASE):
            asyncio.run(server.startup())

    monkeypatch.setattr('uvicorn.Server.run', serve)
    monkeypatch.setattr('uvicorn.Server.startup', startup)
    monkeypatch.setattr(cli.webbrowser, 'open', lambda url: calls.append("browser") or True)
    args = ['--workspace', str(tmp_path), '--session', 's', '--novel', 'n', '--no-browser']
    assert cli.main(args) == 0
    assert calls == [('127.0.0.1', 8765, False, 5), "ready"]
    assert runtime.closed == 1
    output = capsys.readouterr().out
    assert 'npm --prefix web ci' in output and 'npm --prefix web run build' in output
    runtime = Runtime()
    assert cli.main([*args, '--novel', 'foreign']) == 2
    assert runtime.closed == 1
    runtime = Runtime()
    calls.clear()
    assert cli.main(args[:-1]) == 0
    assert calls == [('127.0.0.1', 8765, False, 5), "ready", "browser"]


def test_snapshot_effects_supplies_only_matching_notice_and_safe_binding(setup):
    from main_agent.durable_v2.risk_notices import RISK_NOTICES
    client, host, runtime = setup
    snapshot = client.get('/api/sessions/s').json()
    assert snapshot['operation'] is None and not snapshot['busy']
    effects = snapshot['effects']
    assert effects['event'] == 'effects'
    notice_spec = RISK_NOTICES['effect-waiver/v1']
    assert effects['waiver_notices'] == [dict(id=notice_spec.notice_id, digest=notice_spec.digest, text=notice_spec.text)]
    assert effects['obligations'][0]['binding'] == dict(reconciliation_id='r1', waivable=True, resolvable=True)
    assert 'local evidence record' not in json.dumps(snapshot)
    notice = effects['waiver_notices'][0]
    answer = dict(kind='WAIVE', risk_notice_id=notice['id'], risk_notice_digest=notice['digest'], reason='已知风险')
    assert client.post('/api/sessions/s/effects/r1', json={'answer': answer}).status_code == 202
    settle(client, host)
    assert runtime.calls[-1][2].payload() == answer
    runtime.decidable_effects = lambda _: ()
    empty = client.get('/api/sessions/s').json()['effects']
    assert empty['obligations'] == [] and empty['event'] == 'effects'
    assert empty['waiver_notices'] == []


def test_snapshot_collapses_only_current_turn_recoverable_effects(setup):
    client, host, runtime = setup
    runtime.state.session.active_turn_id = 'turn'
    runtime.decidable_effects = lambda _: (
        Obligation(Binding('r1')),
        Obligation(Binding('r2', 'REMOTE_UNCONFIRMED', resolvable=False)),
    )
    runtime.turn_recovery_status = lambda _: {
        'turn_id': 'turn', 'phase': 'resume', 'message': '可以继续原轮次。', 'can_resume': True,
        'effects': [{'reconciliation_id': 'r1', 'state': 'OPEN'}],
    }
    effects = client.get('/api/sessions/s').json()['effects']['obligations']
    by_id = {item['binding']['reconciliation_id']: item for item in effects}
    assert by_id['r1']['optional'] is True
    assert 'optional' not in by_id['r2']


def test_remote_effect_only_offers_its_notice(setup):
    client, _, runtime = setup
    runtime.decidable_effects = lambda _: (Obligation(Binding('r2', 'REMOTE_UNCONFIRMED', resolvable=False)),)
    effects = client.get('/api/sessions/s').json()['effects']
    assert [notice['id'] for notice in effects['waiver_notices']] == ['remote-stop-waiver/v1']
    obligation = effects['obligations'][0]
    assert obligation['waiver_notice_id'] == 'remote-stop-waiver/v1'
    assert obligation['binding']['resolvable'] is False
    assert obligation['description']['title'] == '核对远端执行'


def test_unverified_chapter_http_read_and_conflicts(tmp_path):
    from web_host.chapters import WorkspaceChapters
    from workspace.workspace_manager import WorkspaceManager
    manager = WorkspaceManager(tmp_path)
    manager.init_workspace()
    manager.chapters.commit(1, 1, '旧章正文', title='旧章')
    chapters = WorkspaceChapters(tmp_path, 'n')
    host = WebHost(Runtime(), HostSettings(tmp_path, 'n', 'offline'), SecretRedactor(), chapters,
                   transcript=tmp_path / 'chat', audit=tmp_path / 'audit', new_id=lambda: 'id')
    with TestClient(create_app(lambda: host, token='access', port=8765), base_url=BASE, headers=AUTH) as client:
        result = client.get('/api/chapters/1')
        assert result.status_code == 200
        assert result.json()['text'] == '旧章正文' and result.json()['status'] == 'unverified'
        path = chapters.journals.path_for('n', 1, 1)
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_name(path.name + '.supersede')
        pending.write_text('{}', encoding='utf-8')
        assert client.get('/api/chapters/1').status_code == 409
        assert pending.read_text(encoding='utf-8') == '{}'
        pending.unlink()
        manager.chapters.commit(1, 2, '另卷同号')
        assert client.get('/api/chapters/1').status_code == 409
