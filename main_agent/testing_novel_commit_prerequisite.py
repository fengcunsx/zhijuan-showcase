"""Core prerequisite probe: taskless SERVICE lifecycle and persistent novel discovery."""
import asyncio
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from durable_control.adapters.registry import TrustedRegistry
from main_agent.durable_v2.registry import service_registration
from durable_control.model.enums import RunKind, Verdict
from durable_control.caller import RunBoundary
from durable_control.ports import SystemClock
from durable_control.schema.bootstrap import install_durable_control_schema
from main_agent.domain_services import CanonicalServiceRouter
from main_agent.durable_v2.contracts import service_authorization_ref
from main_agent.durable_v2.gateway import gateway_for
from main_agent.durable_v2.service import ServiceAdapter, PreparedService
from main_agent.durable_v2.testing_inprocess import InProcessHost
from main_agent.session_store import SessionStore
from main_agent.acceptance import content_digest


class ProbeAdapter(ServiceAdapter):
    """Test-only approval seam; verifies core lifecycle, not production authorization."""
    adapter_id = 'taskless-service-probe'

    def prepare(self, context):
        assert context.task_id is None and context.turn_id is None
        assert context.session_id == 'approval-source'
        return PreparedService(json.loads(context.input_json))


class ProbeEffects:
    """Positive no-effect fixture; this prerequisite never exercises reconciliation."""
    def lookup(self, service_id, idempotency_key):
        return None


async def probe(root):
    store = SessionStore.for_workspace(root)
    store.create_session(session_id='approval-source', principal_id='p', project_id='n', workspace_id=str(root), novel_id='n')
    install_durable_control_schema(store.database, now_us=SystemClock().now_us())
    async def execute(request, *, idempotency_key):
        return {'completed': True, 'key': idempotency_key}
    adapter = ProbeAdapter(store, CanonicalServiceRouter({'chapter.commit': execute}), ProbeEffects())
    registry = TrustedRegistry((service_registration(adapter),))
    host = InProcessHost(store.path, registry)
    gateway = gateway_for(host.database, registry=registry, clock=SystemClock(), limits=host.limits,
                          require_serving=host.require_serving)
    data = {'service_id': 'chapter.commit', 'request': {}, 'request_digest': content_digest({}), 'idempotency_key': 'first'}
    def create(port, run_id, value):
        return port.create(run_id=run_id, kind=RunKind.SERVICE, adapter_id=adapter.adapter_id,
            run_input=value, session_id='approval-source', task_id=None,
            authorization_ref=service_authorization_ref(value['request_digest']), idempotency_key=value['idempotency_key'])
    try:
        create(gateway, 'taskless-first', data)
        boundary = await asyncio.wait_for(gateway.boundary('taskless-first'), 20)
        assert isinstance(boundary, RunBoundary) and boundary.run.verdict is not None
        assert boundary.run.verdict.verdict is Verdict.SUCCESS
    finally:
        gateway.waiter.close()
        host.release(timeout_s=5)
    # The original host is gone. Persist a queued request with no running driver.
    stopped = gateway_for(store.database, registry=registry, clock=SystemClock(), limits=host.limits, require_serving=lambda: None)
    create(stopped, 'taskless-recovered', {**data, 'idempotency_key': 'second'})
    stopped.waiter.close()
    fresh_store = SessionStore(store.path)
    fresh_host = InProcessHost(fresh_store.path, registry)
    fresh = gateway_for(fresh_host.database, registry=registry, clock=SystemClock(), limits=fresh_host.limits,
                        require_serving=fresh_host.require_serving)
    try:
        boundary = await asyncio.wait_for(fresh.boundary('taskless-recovered'), 20)
        assert isinstance(boundary, RunBoundary) and boundary.run.verdict is not None
        assert boundary.run.verdict.verdict is Verdict.SUCCESS
        runs = fresh.reader.runs_of_session('approval-source', RunKind.SERVICE)
        assert len(runs) == 2 and all(run.task_id is None for run in runs)
        assert len(fresh_store.events('approval-source')) == 1
        return {'taskless_terminal_success': True, 'fresh_host_queued_recovery': True,
                'novel_scope_discovery': len(runs), 'background_session_events': 0,
                'scope': 'real Engine/Worker protocol with in-process containment; authorization is a test seam'}
    finally:
        fresh.waiter.close()
        fresh_host.release(timeout_s=5)


def main(result_path: Path):
    with TemporaryDirectory(prefix='novelagi-draft002-k2-taskless-') as directory:
        result = asyncio.run(probe(Path(directory)))
        gc.collect()
    text = json.dumps(result, indent=2) + '\n'
    result_path.write_text(text, encoding='utf-8', newline='\n')
    print(text, end='')
