"""Test-only manifest/SDK and subprocess harness for the real terminal host.

No production factory imports this module or accepts a switch selecting it.
The fake SDK runs inside real isolated Workers and performs no network I/O.
"""

import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Mapping

from agent.context import ConversationSummarizer
from graphMemory.config import resolve_model
from main_agent.approval_preview import ToolArgumentPreview
from main_agent.chat_security import SecretRedactor
from main_agent.cli import ChatJournal, run_chat
from main_agent.composition import create_main_agent_runtime
from main_agent.production_providers import JsonlCallAudit, ProductionGateway, ProviderConnection
from main_agent.runtime_config import MainAgentRuntimeConfig, ProviderManifest, RuntimeProviders
from workspace.author_patch import UPDATE_FILE_HEADER

FACTORY = "main_agent.testing_chat_providers:build"
PASSPHRASE = "银色钟摆"


def _wire_for(tools, canonical_name: str) -> str:
    """Return the provider wire name for one canonical model Tool name.

    Args:
        tools: Request ``tools`` list of OpenAI-style function schemas.
        canonical_name: Canonical name such as ``"workspace.author.read"`` or
            ``"tool.invoke"``.

    Returns:
        The unchanged valid name or its alias; the alias form appends a digest
        suffix, so both an exact match and a ``<stem>_`` prefix are accepted.
    """
    stem = canonical_name.replace(".", "_")
    for tool in tools:
        name = tool["function"]["name"]
        if name == stem or name.startswith(stem + "_"):
            return name
    raise LookupError(f"no provider schema for {canonical_name}")


def _append_patch(path: str, text: str, addition: str) -> str:
    """Build an EOF-append hunk using the document's trailing lines as context.

    Args:
        path: Exact ``patch_path`` returned by the matching read Tool.
        text: Current document text returned by that read.
        addition: Text to append after the last line.

    Returns:
        One ``*** Begin Patch`` envelope accepted by ``UpdateFilePatch``.
    """
    tail = text.splitlines()[-3:] or [""]
    context = "\n".join(" " + line for line in tail)
    added = "\n".join("+" + line for line in addition.splitlines())
    return (
        "*** Begin Patch\n"
        f"{UPDATE_FILE_HEADER}{path}\n"
        "@@\n"
        f"{context}\n"
        f"{added}\n"
        "*** End of File\n"
        "*** End Patch"
    )


class OfflineSDK:
    """SDK double whose only effects are safe test observations in a JSONL file."""

    def __init__(self, *, request_log: Path, api_key: str, author_scope=None, **_kwargs: Any) -> None:
        assert api_key == "offline-only-credential"
        self.path = request_log
        self.author_scope = author_scope
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    async def create(self, **kwargs: Any):
        scenario = self._web_scenario(kwargs)
        if scenario is not None:
            return scenario
        users = [m["content"] for m in kwargs["messages"] if m["role"] == "user"]
        history_seen = any(m["role"] == "assistant" and m["content"] == f"已记住：{PASSPHRASE}"
                           for m in kwargs["messages"])
        first = any(PASSPHRASE in text for text in users) and not history_seen
        reply = f"已记住：{PASSPHRASE}" if first else (f"历史暗号：{PASSPHRASE}" if history_seen else "MISSING_HISTORY")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"worker_pid": os.getpid(), "history_seen": history_seen,
                                     "model": kwargs["model"]}) + "\n")
        return SimpleNamespace(model=kwargs["model"], id="offline-response", usage=SimpleNamespace(
            prompt_tokens=10, completion_tokens=4), choices=[SimpleNamespace(finish_reason="stop",
            message=SimpleNamespace(content=reply, tool_calls=[], reasoning_content="never-persist-this"))])

    def _web_scenario(self, request: dict[str, Any]):
        """Script HTTP checkpoint scenarios through the real wire SDK and Workers.

        Only explicit web-test markers select these responses. A one-shot marker
        in the disposable request directory survives Worker rebuild for /resume.
        Existing terminal passphrase responses retain their original behavior.
        """
        messages = request['messages']
        humans = [(i, m) for i, m in enumerate(messages) if m['role'] == 'user'
                  and not str(m.get('content', '')).lstrip().startswith('<')]
        if not humans:
            return None
        index, human = humans[-1]
        text = str(human.get('content', ''))
        if '[web-test:' not in text:
            if self.path.with_suffix('.failed-once').exists():
                text = '[web-test:failure]'
            else:
                return None
        calls = []
        reply = '离线普通回复完成'
        if '[web-test:author-' in text and self.author_scope:
            tools = [json.loads(m['content']) for m in messages[index + 1:] if m['role'] == 'tool']
            name, arguments, reply = self._author_step(text, tools)
            if name:
                wire = _wire_for(request['tools'], name)
                calls = [SimpleNamespace(id=f'author-call-{len(tools)}', type='function',
                    function=SimpleNamespace(name=wire, arguments=json.dumps(arguments, ensure_ascii=False)))]
        elif '[web-test:failure]' in text:
            marker = self.path.with_suffix('.failed-once')
            marker.parent.mkdir(parents=True, exist_ok=True)
            try:
                with marker.open('x', encoding='utf-8') as stream:
                    stream.write('injected before offline response\n')
            except FileExistsError:
                reply = '离线失败后续跑完成'
            else:
                from agent.model import ModelError
                raise ModelError('offline_injected_failure', '离线注入失败，请 /resume', retryable=False)
        elif '[web-test:approval]' in text:
            tools = [m for m in messages[index + 1:] if m['role'] == 'tool']
            if not tools:
                name, arguments = 'tool.search', {'query': 'fs.write'}
            elif len(tools) == 1:
                def find(value):
                    if isinstance(value, dict):
                        if isinstance(value.get('view_id'), str):
                            return value['view_id']
                        return next((found for item in value.values() if (found := find(item))), '')
                    if isinstance(value, list):
                        return next((found for item in value if (found := find(item))), '')
                    return ''
                view = find(json.loads(tools[-1]['content']))
                name, arguments = 'tool.invoke', {'extension_view_id': view, 'capability_id': 'fs.write',
                    'arguments': {'path': 'drafts/web-offline.txt', 'content': '离线审批实际写入'}}
            else:
                name, arguments, reply = '', {}, '离线审批后完成'
            if name:
                # Select the public wire schema, without depending on private alias helpers.
                wire = _wire_for(request['tools'], name)
                calls = [SimpleNamespace(id=f'web-call-{len(tools)}', type='function',
                    function=SimpleNamespace(name=wire, arguments=json.dumps(arguments, ensure_ascii=False)))]
                reply = ''
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'worker_pid': os.getpid(), 'scenario': text, 'model': request['model']}) + '\n')
        return SimpleNamespace(model=request['model'], id='offline-web', usage=SimpleNamespace(
            prompt_tokens=10, completion_tokens=4), choices=[SimpleNamespace(finish_reason='tool_calls' if calls else 'stop',
            message=SimpleNamespace(content=reply, tool_calls=calls))])

    def _author_step(self, text, tools):
        """Exercise real read and write bindings with a deterministic author request.

        ``workspace.author.read`` and ``workspace.author.edit`` are native
        produce-direct model tools now, so the script calls them directly. The
        edit body uses only the advertised patch contract.
        """
        if tools and tools[-1].get('status') not in (None, 'success'):
            return '', {}, '操作失败：' + str(tools[-1].get('message', tools[-1].get('error_code')))
        targets = {'settings': ('characters', '角色设定已更新。'), 'world': ('W0', '主世界有固定的晨钟。'),
                   'outline': ('book', '全书主线是寻找档案室。')}
        kind = text.split('[web-test:author-', 1)[1].split(']', 1)[0]
        if kind.startswith('file-'):
            return self._author_file_step(text, kind, tools)
        if kind == 'note':
            return self._author_note_step(text, tools)
        if len(tools) >= 2:
            return '', {}, '修改已保存。'
        item, replacement = targets[kind]
        target = {'kind': kind, 'item_id': item}
        if not tools:
            return 'workspace_author_read', dict(target), ''
        current = tools[0].get('data', tools[0])
        return 'workspace_author_edit', {
            **target, 'user_quote': text,
            'edit_ref': current['edit_ref'],
            'patch': _append_patch(current['patch_path'], current['text'], replacement),
        }, ''

    def _author_note_step(self, text, tools):
        """Drive the deferred project-note read/write pair through the gateway."""
        read_id, write_id = 'memory.project.read', 'memory.project.remember'
        if len(tools) >= 4:
            return '', {}, '笔记已保存。'
        if len(tools) in {0, 2}:
            return 'tool.search', {'query': read_id if not tools else write_id}, ''
        view = self._author_extension_view(tools[-1])

        def call(capability, arguments):
            return 'tool.invoke', {'capability_id': capability, 'extension_view_id': view, 'arguments': arguments}, ''

        if len(tools) == 1:
            return call(read_id, {'scope': self.author_scope})
        return call(write_id, {'kind': 'preference', 'entry_id': 'author-test',
                 'content': '本书使用第三人称限知。', 'user_quote': text,
                 'expected_revision': tools[1].get('data', tools[1])['revision']})

    def _author_file_step(self, text, kind, tools):
        """Drive one ordinary Wiki operation through the production ToolRuntime."""
        path = '资料/人物.md'
        operation = kind.removeprefix('file-')
        write = 'workspace.author.file.' + operation
        read = 'workspace.author.file.read'
        count = len(tools)
        if (operation == 'create' and count >= 2) or count >= 4:
            return '', {}, '普通文档已保存。'
        view = self._author_extension_view(tools[-1]) if tools else ''
        if count == 0 or count == 2:
            return 'tool.search', {'query': write if operation == 'create' or count == 2 else read}, ''
        if operation == 'create':
            capability = write
            args = {'path': path, 'content': '# 人物资料\n守门人持有第一卷的钥匙。', 'user_quote': text}
        elif count == 1:
            capability, args = read, {'path': path}
        else:
            current = tools[1].get('data', tools[1])
            capability = write
            if operation == 'edit':
                args = {'path': path, 'user_quote': text,
                        'edit_ref': current['edit_ref'],
                        'patch': _append_patch(current['patch_path'], current['text'],
                                               '# 人物资料\n守门人在案房保管钥匙。')}
            else:
                args = {'path': path, 'user_quote': text,
                        'expected_revision': current['revision'],
                        'destination': '资料/人物档案.md'}
        return 'tool.invoke', {'capability_id': capability, 'extension_view_id': view, 'arguments': args}, ''

    @staticmethod
    def _author_extension_view(result):
        if isinstance(result, dict):
            if isinstance(result.get('view_id'), str):
                return result['view_id']
            children = result.values()
        elif isinstance(result, list):
            children = result
        else:
            return ''
        return next((found for item in children if (found := OfflineSDK._author_extension_view(item))), '')


def build(config: Mapping[str, Any]) -> RuntimeProviders:
    """Reconstruct the production gateway with a network-free SDK in test Workers.

    Args:
        config: Test paths and model; no credentials or executable objects.

    Returns:
        RuntimeProviders using the real production request/name/normalization path
        and a test-only manifest, without calling production build or AsyncOpenAI.
    """
    model = resolve_model(str(config["model"]))
    connection = ProviderConnection("offline-only-credential", "https://offline.invalid/v1")
    redactor = SecretRedactor((connection.api_key,))
    audit = JsonlCallAudit(Path(str(config["audit_path"])))
    project = authoring = None
    scope = None
    if config.get('author_workspace'):
        from main_agent.author_workspace import AuthorWorkspace
        from main_agent.production_project_memory import project_memory_ports
        from workspace import WorkspaceManager
        from workspace.author_documents import AuthorDocumentStore

        workspace = WorkspaceManager(str(config['author_workspace']))
        from main_agent.production_providers import _read_audit

        project = project_memory_ports(str(workspace.vfs.root), 'offline-novel', redactor,
                                       _read_audit({'audit_path': str(config['audit_path'])}, 'project'), perf_counter)
        scope = {key: value for key, value in asdict(project.scope).items() if value is not None}
        authoring = AuthorWorkspace(workspace.vfs.root, 'offline-novel', AuthorDocumentStore(workspace),
            project.bridge, lambda: ({'world_id': 'W0'},), lambda: datetime.now(timezone.utc).isoformat(),
            redactor.redact, workspace.author_files)
    client = partial(OfflineSDK, request_log=Path(str(config["request_log"])), author_scope=scope)
    def gateway(*_args: Any) -> ProductionGateway:
        return ProductionGateway(model, audit, client, perf_counter, connection, redactor)
    return RuntimeProviders(turn_id=lambda: None, main_gateway=gateway, subagent_gateway=gateway,
        summarizer=lambda g: ConversationSummarizer(g), manifest=ProviderManifest(FACTORY, dict(config)),
        memory_bindings=project.bindings if project else (), project_memory_projector=project.projector if project else None,
        memory_scope=project.scope if project else None, author_workspace=authoring,
        approval_preview=ToolArgumentPreview(redactor))


async def run_phase(workspace: Path, phase: str) -> int:
    """Exercise run_chat on the real composition root in a separate host process.

    Args:
        workspace: Pytest-owned workspace shared across the two host processes.
        phase: first submits the passphrase; restart asks without repeating it.

    Returns:
        CLI loop status after its real durable host and Workers have closed.
    """
    audit = workspace / "model-audit.jsonl"
    config = {"model": "deepseek-flash", "audit_path": str(audit), "request_log": str(workspace / "requests.jsonl")}
    runtime = create_main_agent_runtime(MainAgentRuntimeConfig(workspace, "offline-session"), build(config))
    if "offline-session" not in runtime.store.session_ids():
        runtime.store.create_session(session_id="offline-session", principal_id="offline-user",
                                     project_id="offline", workspace_id="offline", novel_id="offline-novel")
    lines = iter([f"记住暗号：{PASSPHRASE}" if phase == "first" else "复述先前的暗号", "/quit"])
    journal = ChatJournal(workspace / f"{phase}.jsonl", SecretRedactor(("offline-only-credential",)))
    return await run_chat(runtime, "offline-session", lambda: next(lines), journal, audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--phase", choices=("first", "restart"), required=True)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run_phase(args.workspace, args.phase)))
