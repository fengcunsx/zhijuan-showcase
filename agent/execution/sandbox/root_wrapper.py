"""Per-invocation WSL root budget owner; stdlib only, never enters the budget.

The trusted Windows host supplies this closed request schema. Root effects are
limited to controller enabling, novelagi-sandbox cgroups and its /run registry.
No ownership or permissions on the v2 root cgroup.procs are ever changed.
"""
from __future__ import annotations

import fcntl
import json
import os
import pwd
import re
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

if __package__:
    from .contracts import PYTHON_PROFILE, ResultStatus, SandboxRequest, SandboxResult
    from .launcher import StopFlag, _collect_result, exec_managed
    from .linux_resources import parent_death_signal
    from .policy import validate_request
    from .root_policy import validate_envelope
    from .wire import encode_request, read_request
    from .writable_tree import LocalWritableTree, TreeSnapshot, WritableTree, run_with_cleanup
    from .wire import decode_request
else:
    from contracts import PYTHON_PROFILE, ResultStatus, SandboxRequest, SandboxResult
    from launcher import StopFlag, _collect_result, exec_managed
    from linux_resources import parent_death_signal
    from policy import validate_request
    from root_policy import validate_envelope
    from wire import encode_request, read_request
    from writable_tree import LocalWritableTree, TreeSnapshot, WritableTree, run_with_cleanup
    from wire import decode_request

MOUNT = Path('/sys/fs/cgroup')
ROOT = MOUNT / 'novelagi-sandbox'
REGISTRY = Path('/run/novelagi-sandbox')

def start_ticks(pid: int) -> str:
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]


def remove_group(path: Path) -> None:
    """Kill and observe EMPTY before rmdir; timeout is an error, not success."""
    (path / 'cgroup.kill').write_text('1')
    deadline = time.monotonic() + 5
    while 'populated 1' in (path / 'cgroup.events').read_text():
        if time.monotonic() >= deadline:
            raise OSError('root wrapper could not prove cgroup empty')
        time.sleep(0.01)
    path.rmdir()


@contextmanager
def registry_lock() -> Iterator[None]:
    REGISTRY.mkdir(mode=0o755, exist_ok=True)
    info = REGISTRY.lstat()
    if REGISTRY.is_symlink() or info.st_uid != 0 or info.st_mode & 0o022:
        raise OSError('unsafe root registry')
    with (REGISTRY / '.registry').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _owner_alive(identity: str) -> bool:
    try:
        record = json.loads((REGISTRY / (identity + '.pid')).read_text())
        pid = int(record['pid'])
        return (start_ticks(pid) == record['start_ticks']
                and Path(f'/proc/{pid}').stat().st_uid == 0
                and b'root_wrapper.py' in Path(f'/proc/{pid}/cmdline').read_bytes())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _remove_work(identity: str) -> None:
    work = REGISTRY / (identity + '.work')
    if work.is_dir():
        (work / 'ready').unlink(missing_ok=True)
        work.rmdir()
    (REGISTRY / (identity + '.pid')).unlink(missing_ok=True)


class RootLease:
    """Root-owned budgets and registry, with only kill/events delegated to uid.

    Acquisition/removal are serialized. Live ownership uses PID plus kernel
    start ticks so PID reuse cannot keep an orphan alive indefinitely.
    """
    def __init__(self, request: SandboxRequest, uid: int) -> None:
        self.request = request
        self.uid = uid
        self.path = ROOT / ('sbx-' + request.execution_id)
        self.work = REGISTRY / (request.execution_id + '.work')
        self.owned = False

    def acquire(self) -> None:
        """Enable controllers, reap dead owners, create and configure one budget."""
        with registry_lock():
            self._prepare_root()
            self._reap_orphans()
            self.path.mkdir()
            self.owned = True
            (REGISTRY / (self.request.execution_id + '.pid')).write_text(json.dumps({
                'pid': os.getpid(), 'start_ticks': start_ticks(os.getpid())}))
            self._write_limits()
            self.work.mkdir(mode=0o711)
            os.mkfifo(self.work / 'ready', 0o600)
            os.chown(self.work / 'ready', self.uid, pwd.getpwuid(self.uid).pw_gid)

    def _prepare_root(self) -> None:
        if os.getuid() != 0:
            raise OSError('WSL wrapper requires root')
        (MOUNT / 'cgroup.subtree_control').write_text('+memory +pids +cpu')
        ROOT.mkdir(exist_ok=True)
        if ROOT.is_symlink() or ROOT.stat().st_uid != 0:
            raise OSError('unsafe sandbox cgroup root')
        (ROOT / 'cgroup.subtree_control').write_text('+memory +pids +cpu')

    def _reap_orphans(self) -> None:
        for path in ROOT.glob('sbx-*'):
            identity = path.name[4:]
            if not _owner_alive(identity):
                remove_group(path)
                _remove_work(identity)

    def _write_limits(self) -> None:
        profile = self.request.profile
        values = {'memory.max': str(profile.memory_bytes), 'memory.swap.max': '0',
                  'memory.oom.group': '1', 'pids.max': str(profile.pids),
                  'cpu.max': f'{profile.cpu_quota} {profile.cpu_period}'}
        for name, value in values.items():
            (self.path / name).write_text(value)
        for name in ('cgroup.kill', 'cgroup.events'):
            os.chown(self.path / name, self.uid, pwd.getpwuid(self.uid).pw_gid)

    def kill(self) -> None:
        (self.path / 'cgroup.kill').write_text('1')

    def events(self, name: str) -> dict[str, int]:
        return {key: int(value) for key, value in
                (line.split() for line in (self.path / name).read_text().splitlines())}

    def close(self) -> None:
        """Reclaim this budget even after a parent-death notification or OOM."""
        if self.owned:
            with registry_lock():
                if self.path.exists():
                    remove_group(self.path)
                _remove_work(self.request.execution_id)
                self.owned = False


def _child(data: dict) -> None:
    request, uid = validate_envelope(data['envelope'])
    assert request is not None
    parent = int(data['parent'])
    parent_death_signal(parent, signal.SIGKILL)
    group = ROOT / ('sbx-' + request.execution_id)
    (group / 'cgroup.procs').write_text(str(os.getpid()))
    account = pwd.getpwuid(uid)
    os.setgroups([])
    os.setresgid(account.pw_gid, account.pw_gid, account.pw_gid)
    os.setresuid(uid, uid, uid)
    # Changing uid clears PDEATHSIG; re-arm and recheck the original parent.
    parent_death_signal(parent, signal.SIGKILL)
    managed = {'request': asdict(request), 'parent': parent,
               'ready_path': str(REGISTRY / (request.execution_id + '.work') / 'ready')}
    exec_managed(managed)


def _drop_user(uid: int) -> None:
    account = pwd.getpwuid(uid)
    os.setgroups([])
    os.setresgid(account.pw_gid, account.pw_gid, account.pw_gid)
    os.setresuid(uid, uid, uid)


def _tree_child(data: dict) -> None:
    """Perform workspace metadata/unlinks only after dropping all root identity."""
    parent = int(data['parent'])
    uid = int(data['uid'])
    if uid <= 0:
        raise ValueError('workspace cleanup requires non-root uid')
    _drop_user(uid)
    parent_death_signal(parent, signal.SIGKILL)
    tree = LocalWritableTree()
    if data['action'] == 'capture':
        before = tree.capture(decode_request(data['request']))
        result = asdict(before) if before is not None else None
    elif data['action'] == 'clean':
        value = data['snapshot']
        before = TreeSnapshot(value['root'], value['prefix'], tuple(value['identity']),
                              {k: tuple(v) for k, v in value['entries'].items()})
        result = list(tree.clean(before))
    else:
        raise ValueError('unknown cleanup phase')
    print(json.dumps(result), flush=True)


class DroppedUserTree:
    """WSL filesystem port: root never traverses/unlinks the workspace itself."""
    def __init__(self, uid: int) -> None:
        self.uid = uid

    def _call(self, data: dict):
        data = {**data, 'uid': self.uid, 'parent': os.getpid()}
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--file-tree'],
                                input=encode_request(data), capture_output=True, timeout=30)
        if result.returncode:
            raise OSError('unprivileged workspace cleanup failed: ' + result.stderr.decode('utf-8', 'replace')[-2000:])
        return json.loads(result.stdout)

    def capture(self, request: SandboxRequest) -> TreeSnapshot | None:
        if request.writable_subdir is None:
            return None
        value = self._call({'action': 'capture', 'request': asdict(request)})
        # Verify the entire later cleanup envelope fits before user code starts.
        encode_request({'action': 'clean', 'snapshot': value, 'uid': self.uid, 'parent': os.getpid()})
        return TreeSnapshot(value['root'], value['prefix'], tuple(value['identity']),
                            {k: tuple(v) for k, v in value['entries'].items()})

    def clean(self, before: TreeSnapshot) -> tuple[str, ...]:
        return tuple(self._call({'action': 'clean', 'snapshot': asdict(before)}))


def run_root(request: SandboxRequest, uid: int, stop: StopFlag,
             *, tree: WritableTree | None = None) -> SandboxResult:
    """Snapshot as dev, contain/reap, clean as dev, then publish the final result."""
    return run_with_cleanup(request, lambda: _run_leased(request, uid, stop),
                            tree if tree is not None else DroppedUserTree(uid))


def _run_leased(request: SandboxRequest, uid: int, stop: StopFlag) -> SandboxResult:
    lease = RootLease(request, uid)
    try:
        lease.acquire()
        if stop.requested:
            return SandboxResult(ResultStatus.SANDBOX_ERROR, reason='parent exited before launch')
        return _run_child(request, uid, lease, stop)
    finally:
        lease.close()


def _run_child(request: SandboxRequest, uid: int, lease: RootLease, stop: StopFlag) -> SandboxResult:
    fifo = os.open(lease.work / 'ready', os.O_RDWR | os.O_NONBLOCK)
    envelope = {'request': asdict(request), 'cgroup_root': str(ROOT), 'target_uid': uid}
    child = {'envelope': envelope, 'parent': os.getpid()}
    command = [sys.executable, str(Path(__file__).resolve()), '--child']
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as process:
            assert process.stdin is not None
            process.stdin.write(encode_request(child))
            process.stdin.close()
            return _collect_result(request, process, fifo, lease, stop, time.monotonic)
    finally:
        os.close(fifo)


def request_stop(data: dict) -> dict:
    """Signal only the matching root-owned launcher using a pinned Linux pidfd.

    This keeps the original wsl.exe output pipe alive until cleanup and result
    publication finish. The request contains only our own validated execution ID.
    """
    identity = data.get('execution_id')
    if set(data) != {'execution_id'} or not isinstance(identity, str) or not re.fullmatch(r'[A-Za-z0-9._-]{1,64}', identity):
        raise ValueError('invalid stop identity')
    if not _owner_alive(identity):
        return {'signalled': False}
    try:
        record = json.loads((REGISTRY / (identity + '.pid')).read_text())
        fd = os.pidfd_open(int(record['pid']))
        try:
            if start_ticks(int(record['pid'])) == record['start_ticks']:
                signal.pidfd_send_signal(fd, signal.SIGTERM)
                return {'signalled': True}
        finally:
            os.close(fd)
    except (ProcessLookupError, FileNotFoundError):
        pass
    return {'signalled': False}


def main() -> None:
    """Validate first, run a bounded child, reclaim, then emit one JSON response."""
    if sys.argv[1] == '--child':
        _child(read_request(sys.stdin.buffer))
        return
    if sys.argv[1:] == ['--file-tree']:
        _tree_child(read_request(sys.stdin.buffer))
        return
    if sys.argv[1:] == ['--stop']:
        print(json.dumps(request_stop(read_request(sys.stdin.buffer))), flush=True)
        return
    stop = StopFlag()
    signal.signal(signal.SIGTERM, stop.signal)
    signal.signal(signal.SIGHUP, stop.signal)
    parent_death_signal(os.getppid(), signal.SIGTERM)
    try:
        if sys.argv[1:] != ['--stdin']:
            raise ValueError('expected --stdin')
        request, uid = validate_envelope(read_request(sys.stdin.buffer))
        pwd.getpwuid(uid)
        if request is None:
            with registry_lock():
                pass
            with tempfile.TemporaryDirectory(dir=REGISTRY) as directory:
                os.chmod(directory, 0o755)
                result = run_root(SandboxRequest(f'probe-{os.getpid()}', ('/bin/true',), directory,
                                                 PYTHON_PROFILE), uid, stop)
            available = result.status == ResultStatus.COMPLETED and result.exit_code == 0
            output = {'available': available, 'reason': result.reason or result.stderr,
                      'checks': (['root-wrapper', 'uid-drop', 'bwrap+userns+seccomp',
                                  'cgroup:memory,pids,cpu,migration,kill'] if available else ['root-wrapper'])}
        else:
            output = run_root(request, uid, stop).to_dict()
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        output = SandboxResult(ResultStatus.SANDBOX_ERROR, reason=f'{type(error).__name__}:{error}').to_dict()
    print(json.dumps(output, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
