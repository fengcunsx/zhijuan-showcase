"""Deterministic real Worker resource/containment fixtures; never calls a model."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from durable_control.adapters.registry import AdapterRegistration, TrustedRegistry
from durable_control.model.enums import RunKind
from durable_control.testing_adapters import ScriptedAdapter, ScriptedNative


class ResourceAdapter(ScriptedAdapter):
    def __init__(self, *, kind, sandbox_status=None):
        super().__init__(kind=kind)
        self.sandbox_status = sandbox_status

    def execute(self, prepared, ports):
        assert prepared.marker is not None
        marker = Path(prepared.marker)
        if prepared.script == 'profile':
            payload = bytearray(4 * 1024**2)
            children = [subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(0.2)'],
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for _ in range(2)]
            for child in children:
                child.wait()
            assert payload[0] == 0
        elif prepared.script == 'memory':
            try:
                payload = bytearray(2 * 1024**3)
                time.sleep(1)
            except MemoryError:
                marker.write_text(json.dumps({'error': 'MemoryError'}))
                os._exit(71)
        elif prepared.script == 'pids':
            children = []
            try:
                while True:
                    children.append(subprocess.Popen([sys.executable, '-I', '-S', '-c', 'import time; time.sleep(60)'],
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            except OSError as error:
                for child in children:
                    child.terminate()
                for child in children:
                    child.wait()
                marker.write_text(json.dumps({'errno': error.errno, 'winerror': getattr(error, 'winerror', None)}))
                os._exit(72)
        elif prepared.script in {'sandbox-foreground', 'sandbox-background'}:
            return self._sandbox(prepared, marker)
        else:
            raise AssertionError(prepared.script)
        return ScriptedNative('ok', '{}')

    def _sandbox(self, prepared, marker):
        import threading
        from agent.execution.sandbox.backends import LinuxBwrapExecutor
        from agent.execution.sandbox.policy import worker_cgroup_root
        from main_agent.builtin_tools.test_sandbox_tools import platform_at, invoke
        root = Path(worker_cgroup_root())
        seen = set()
        stop = threading.Event()

        def observe():
            while not stop.wait(0.002):
                seen.update(p.name for p in root.glob('sbx-*'))

        monitor = threading.Thread(target=observe)
        monitor.start()
        platform = platform_at(marker.parent, LinuxBwrapExecutor(capability_snapshot=self.sandbox_status))
        try:
            code = 'import time; print("nested-ok",flush=True); time.sleep(0.1)'
            if prepared.script == 'sandbox-foreground':
                result = invoke(platform, 'python.execute', {'code': code}).data
            else:
                handle = invoke(platform, 'shell.execute', {'command': ['python3','-I','-S','-c',code], 'background':True}).data['handle']
                result = invoke(platform, 'process.wait', {'handle':handle, 'timeout_ms':5000}).data
        finally:
            for handle in platform.process.journal_handles():
                platform.process.stop(handle)
            stop.set()
            monitor.join()
        marker.write_text(json.dumps(dict(result=result, root=str(root), seen=sorted(seen),
            membership=Path('/proc/self/cgroup').read_text(),
            parent_memory=(root/'memory.max').read_text().strip(),
            worker_memory=(root/'worker/memory.max').read_text().strip())))
        return ScriptedNative('ok', '{}')


def registry(context=None):
    # Match production: initialize application imports on bootstrap main thread,
    # before the handler runs on its adapter thread (NumPy C-extension on 3.14).
    import main_agent.durable_v2.registry  # noqa: F401
    from main_agent.sandbox_composition import sandbox_status_from_wire
    status = sandbox_status_from_wire((context or {}).get('sandbox_status'))
    return TrustedRegistry([AdapterRegistration(ResourceAdapter(kind=kind, sandbox_status=status)) for kind in RunKind])
