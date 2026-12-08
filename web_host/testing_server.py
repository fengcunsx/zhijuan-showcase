"""TEST ONLY: disposable workspace, offline SDK, real ASGI/durable host.

Run ``python -m web_host.testing_server --port 8765``. Send [web-test:normal],
[web-test:approval], or [web-test:failure] via messages; approve the returned
card or POST resume after the failure. Ctrl+C closes the real runtime and deletes
the temporary workspace. Production entry points never import this module.
"""
import argparse
import gc
from datetime import datetime
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from uuid import uuid4

import uvicorn

from main_agent.chat_security import SecretRedactor
from main_agent.composition import create_main_agent_runtime
from main_agent.runtime_config import MainAgentRuntimeConfig
from main_agent.testing_chat_providers import build
from web_host.app import create_app
from web_host.chapters import WorkspaceChapters
from web_host.contracts import HostSettings
from web_host.host import WebHost
from web_host.identity import ReadableSessionIds
from web_host.memory import WorkspaceMemory
from web_host.memory_events import WorkspaceMemoryRevision
from workspace.workspace_manager import WorkspaceManager


def app_for(root: Path, port: int, token: str, *, authoring: bool = False):
    """Compose only in ASGI lifespan, against a caller-owned disposable root."""
    workspace = WorkspaceManager(root)
    workspace.init_workspace('离线网页测试')
    if authoring:
        workspace.settings.write_category('characters', '原角色设定。')
        workspace.settings.sync_worlds([{'world_id': 'W0', 'description': '原世界描述。'}])
        workspace.outline.update_content('book', '原大纲。')
    audit = root / 'model-calls.jsonl'
    def factory():
        config = {'model': 'deepseek-flash', 'audit_path': str(audit), 'request_log': str(root / 'requests.jsonl')}
        if authoring:
            config['author_workspace'] = str(root)
        runtime = create_main_agent_runtime(MainAgentRuntimeConfig(root, 'offline-web',
            write_roots=(root / 'drafts',), worker_bootstrap_timeout_seconds=60), build(config))
        return WebHost(runtime, HostSettings(root, 'offline-novel', 'deepseek-flash', port=port),
                       SecretRedactor(('offline-only-credential',)), WorkspaceChapters(root, 'offline-novel'),
                       transcript=root / 'transcript.jsonl', audit=audit, new_id=lambda: uuid4().hex,
                       initial_session='offline-web', memory=WorkspaceMemory(workspace, 'offline-novel'),
                       memory_revision=WorkspaceMemoryRevision(root, 'offline-novel'),
                       new_session_id=ReadableSessionIds(datetime.now, lambda: secrets.token_hex(2)))
    return create_app(factory, token=token, port=port, dist=Path(__file__).resolve().parents[1] / 'web/dist')


def main() -> int:
    """Serve on loopback until interrupted; leave no persistent workspace behind."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--authoring', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('port 必须为 1–65535')
    token = secrets.token_urlsafe(32)
    with TemporaryDirectory(prefix='novelagi-web-offline-') as directory:
        app = app_for(Path(directory), args.port, token, authoring=args.authoring)
        print(f'http://127.0.0.1:{args.port}/#token={token}', flush=True)
        print('Session: offline-web; markers: [web-test:normal], [web-test:approval], [web-test:failure]', flush=True)
        uvicorn.run(app, host='127.0.0.1', port=args.port, access_log=False, timeout_graceful_shutdown=5)
        gc.collect()  # Release unreachable SQLite connection cycles before Windows temp cleanup.
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
