"""Production local-only web entry point; test providers are never imported."""
import argparse
from contextlib import closing
from dataclasses import replace
from datetime import datetime
import os
from pathlib import Path
import secrets
import sqlite3
import sys
from typing import Sequence
from uuid import uuid4
import webbrowser

from dotenv import load_dotenv
from graphMemory.config import resolve_model
from main_agent.chat_security import SecretRedactor
from main_agent.cli import _compose, parser as chat_parser
from web_host.contracts import HostError, HostSettings
from web_host.identity import ReadableSessionIds
from web_host.assets import MISSING_BUILD, frontend_dist
from web_host.settings import SettingsError, WebSettings, WebSettingsStore, activate_runtime


def parser() -> argparse.ArgumentParser:
    """Keep terminal flags and defaults, adding only port/browser configuration."""
    result = chat_parser()
    for action in result._actions:
        if action.dest in {"workspace", "session", "novel"}:
            action.required = False
        if action.dest == "permission_mode":
            action.default = None
    result.description = '织卷（Zhijuan）本地网页宿主'
    result.add_argument('--port', type=int, default=8765)
    result.add_argument('--no-browser', action='store_true')
    result.add_argument('--settings-file', type=Path, help='使用指定的本机 Web 设置文件')
    return result


def _live_execution(store_path: Path | None) -> bool:
    """Read the runtime's active stages before replacing its host."""
    if store_path is None:
        return False
    with closing(sqlite3.connect(f"{store_path.resolve().as_uri()}?mode=ro", uri=True, timeout=2)) as connection:
        return connection.execute(
            "SELECT EXISTS(SELECT 1 FROM durable_runs WHERE stage IN ('READY','RUNNING','CANCELLING','FINALIZING'))"
        ).fetchone()[0] == 1


def main(argv: Sequence[str] | None = None) -> int:
    """Own embedding-service scope around ASGI startup and runtime shutdown.

    Returns:
        Zero after a clean stop, two on redacted startup failure. Network binding
        is fixed to loopback; access logs are disabled to keep SSE tokens private.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, 'reconfigure', None)
        if reconfigure:
            reconfigure(encoding='utf-8')
    load_dotenv()
    redactor = SecretRedactor.from_environment(dict(os.environ))
    args = parser().parse_args(argv)
    if not 1 <= args.port <= 65535 or args.script:
        parser().error('port 必须为 1–65535；网页宿主不接受 --script')
    try:
        import uvicorn
        from graphMemory.embedding.service_lifecycle import ensure_embedding_service
        from main_agent.graph_connection import GraphConnection
        from web_host.app import create_app
        from web_host.chapters import WorkspaceChapters
        from web_host.configuration import WebConfiguration
        from web_host.host import WebHost
        from web_host.memory import WorkspaceMemory
        from web_host.memory_events import WorkspaceMemoryRevision
        from workspace.workspace_manager import WorkspaceManager

        store = WebSettingsStore(args.settings_file)
        initial = store.load(WebSettings.from_environment())
        initial = replace(initial, workspace=args.workspace or initial.workspace,
                          novel=args.novel or initial.novel, model=resolve_model(args.model or initial.model),
                          permission_mode=args.permission_mode or initial.permission_mode)

        def open_graph_reader():
            try:
                connection = GraphConnection.from_config()
            except ValueError as error:
                raise HostError(503, '图谱读取服务未配置') from error
            return connection.reader()

        def build_host(selected: WebSettings, *, session: str | None = None) -> WebHost:
            activate_runtime(selected)
            workspace, novel = selected.workspace, selected.novel
            assert workspace is not None and novel is not None
            launch = argparse.Namespace(**{**vars(args), 'workspace': workspace, 'novel': novel,
                                          'model': selected.model, 'permission_mode': selected.permission_mode,
                                          'session': session or f'web-{uuid4().hex[:12]}'})
            audit = workspace / '.novelagi/chat/model-calls.jsonl'
            transcript = args.transcript if workspace == initial.workspace else None
            transcript = transcript or workspace / '.novelagi/chat/transcript.jsonl'
            settings = HostSettings(workspace, novel, selected.model, selected.permission_mode, args.port)
            manager = WorkspaceManager(workspace)
            memory = WorkspaceMemory(manager, novel, open_graph_reader=open_graph_reader)
            runtime = _compose(launch, audit)
            current_redactor = SecretRedactor.from_environment(dict(os.environ))
            return WebHost(runtime, settings, current_redactor, WorkspaceChapters(workspace, novel),
                           transcript=transcript, audit=audit, new_id=lambda: uuid4().hex,
                           initial_session=session,
                           new_session_id=ReadableSessionIds(datetime.now, lambda: secrets.token_hex(2)),
                           memory=memory,
                           memory_revision=WorkspaceMemoryRevision(workspace, novel),
                           live_execution=lambda: _live_execution(getattr(runtime.store, 'path', None)))

        def factory():
            if initial.workspace is None or initial.novel is None:
                return None
            try:
                return build_host(initial, session=args.session)
            except SettingsError:
                return None
            except ValueError:
                if not initial.api_key:
                    return None
                raise

        token = secrets.token_urlsafe(32)
        dist = frontend_dist()
        if not dist.is_dir():
            print(MISSING_BUILD, flush=True)
        app = create_app(factory, token=token, port=args.port, dist=dist,
                         configuration=WebConfiguration(store, initial, build_host))
        link = f'http://127.0.0.1:{args.port}/#token={token}'

        class BrowserReadyServer(uvicorn.Server):
            async def startup(self, sockets=None):
                """Publish the link only after application startup and socket binding."""
                await super().startup(sockets=sockets)
                if self.started:
                    print(link, flush=True)
                    if not args.no_browser:
                        try:
                            opened = webbrowser.open(link)
                        except OSError:
                            opened = False
                        if not opened:
                            print('请在浏览器中手动打开上方链接。', file=sys.stderr)

        server = BrowserReadyServer(uvicorn.Config(
            app, host='127.0.0.1', port=args.port, access_log=False,
            timeout_graceful_shutdown=5,
        ))
        with ensure_embedding_service():
            server.run()
        return 0 if server.started else 2
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(redactor.redact(str(error)), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
