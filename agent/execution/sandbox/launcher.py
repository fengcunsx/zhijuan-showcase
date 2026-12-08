"""Trusted Linux launcher, callable by path without importing the agent package.

Usage: python3 launcher.py --stdin (bounded UTF-8 JSON read to EOF). All sandbox
semantics live here and in adjacent stdlib-only modules, shared by both hosts.
"""
from __future__ import annotations

import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

if __package__:
    from .contracts import CgroupControl, LaunchPlan, ResultStatus, SandboxRequest, SandboxResult, PYTHON_PROFILE
    from .linux_resources import CgroupLease, parent_death_signal, seccomp_filter
    from .policy import bwrap_argv, make_plan, validate_request
    from .wire import classify_result, decode_request, encode_request, read_request
    from .writable_tree import LocalWritableTree, WritableTree, run_with_cleanup
else:
    from contracts import CgroupControl, LaunchPlan, ResultStatus, SandboxRequest, SandboxResult, PYTHON_PROFILE
    from linux_resources import CgroupLease, parent_death_signal, seccomp_filter
    from policy import bwrap_argv, make_plan, validate_request
    from wire import classify_result, decode_request, encode_request, read_request
    from writable_tree import LocalWritableTree, WritableTree, run_with_cleanup


@dataclass
class Capture:
    """Drain both pipes while retaining only each stream's configured prefix."""
    limit: int
    stdout: bytearray = field(default_factory=bytearray)
    stderr: bytearray = field(default_factory=bytearray)
    truncated: bool = False
    ready_at: float | None = None

    def append(self, name: str, data: bytes) -> None:
        target = self.stdout if name == "stdout" else self.stderr
        available = max(0, self.limit - len(target))
        target.extend(data[:available])
        self.truncated |= len(data) > available


@dataclass
class StopFlag:
    requested: bool = False

    def signal(self, _number: int, _frame: object) -> None:
        self.requested = True


def _null_stdin() -> None:
    with open(os.devnull, 'rb') as source:
        os.dup2(source.fileno(), 0)


def _enter(data: dict) -> None:
    # This child is still trusted. Join before bwrap can fork or execute code.
    group, bpf_fd, parent, argv = data['group'], data['bpf_fd'], data['parent'], data['argv']
    parent_death_signal(int(parent), signal.SIGKILL)
    Path(group, "cgroup.procs").write_text(str(os.getpid()), encoding="ascii")
    os.dup2(int(bpf_fd), 3, inheritable=True)
    if int(bpf_fd) != 3:
        os.close(int(bpf_fd))
    _null_stdin()
    os.execvp(argv[0], argv)


def exec_managed(managed: dict) -> None:
    """Exec bwrap after UID drop; never expose the metadata pipe to user code."""
    parent_death_signal(int(managed['parent']), signal.SIGKILL)
    plan = make_plan(decode_request(managed['request']))
    with seccomp_filter() as bpf:
        argv = bwrap_argv(plan, bpf.fileno(), ready_path=managed['ready_path'])
        os.set_inheritable(bpf.fileno(), True)
        _null_stdin()
        os.execvp(argv[0], argv)


def _watch(process: subprocess.Popen[bytes], fifo: int, lease: CgroupControl,
           capture: Capture, deadline_ms: int, stop: StopFlag,
           clock: Callable[[], float]) -> tuple[bool, bool]:
    started = clock()
    timed_out = False
    killed = False
    with selectors.DefaultSelector() as selector:
        assert process.stdout is not None and process.stderr is not None
        selector.register(process.stdout, selectors.EVENT_READ, "stdout")
        selector.register(process.stderr, selectors.EVENT_READ, "stderr")
        selector.register(fifo, selectors.EVENT_READ, "ready")
        while True:
            now = clock()
            overrun = capture.ready_at is not None and now - capture.ready_at >= deadline_ms / 1000
            startup_failed = capture.ready_at is None and now - started >= 20
            if not killed and (overrun or startup_failed or stop.requested or process.poll() is not None):
                timed_out = overrun
                lease.kill()
                killed = True
            for key, _ in selector.select(0.02):
                data = os.read(key.fd, 65536)
                if key.data == "ready":
                    if data and capture.ready_at is None:
                        capture.ready_at = clock()
                    selector.unregister(key.fileobj)
                elif data:
                    capture.append(key.data, data)
                else:
                    selector.unregister(key.fileobj)
            # kill all descendants before waiting for inherited pipes to close.
            streams = [key for key in selector.get_map().values() if key.data != "ready"]
            if process.poll() is not None and not streams:
                break
    process.wait(timeout=5)
    return timed_out, capture.ready_at is not None


def execute(request: SandboxRequest, root: Path, stop: StopFlag,
            *, clock: Callable[[], float] = time.monotonic, tree: WritableTree | None = None) -> SandboxResult:
    """Validate, contain, run, collect kernel evidence and reclaim in that order.

    No persistence transaction is opened. All descendants enter the cgroup
    before untrusted exec. Cleanup errors return sandbox_error, never success.
    """
    plan = make_plan(request)
    return run_with_cleanup(request, lambda: _execute_owned(plan, root, stop, clock),
                            tree if tree is not None else LocalWritableTree())


def _execute_owned(plan: LaunchPlan, root: Path, stop: StopFlag,
                   clock: Callable[[], float]) -> SandboxResult:
    request = plan.request
    lease = CgroupLease(root, clock=clock)
    try:
        lease.acquire(request.execution_id, request.profile)
        if stop.requested:
            return SandboxResult(ResultStatus.SANDBOX_ERROR, reason="parent exited before launch")
        return _run_owned(plan, lease, stop, clock)
    finally:
        lease.close()


def _run_owned(plan: LaunchPlan, lease: CgroupLease, stop: StopFlag,
               clock: Callable[[], float]) -> SandboxResult:
    assert lease.work is not None
    with seccomp_filter() as bpf:
        ready = lease.work / 'ready'
        os.mkfifo(ready, 0o600)
        fifo = os.open(ready, os.O_RDWR | os.O_NONBLOCK)
        try:
            argv = bwrap_argv(plan, 3, ready_path=str(ready))
            command = [sys.executable, str(Path(__file__).resolve()), '--enter']
            data = {'group':str(lease.path), 'bpf_fd':bpf.fileno(), 'parent':os.getpid(), 'argv':argv}
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, pass_fds=(bpf.fileno(),)) as process:
                assert process.stdin is not None
                process.stdin.write(encode_request(data))
                process.stdin.close()
                return _collect_result(plan.request, process, fifo, lease, stop, clock)
        finally:
            os.close(fifo)


def _collect_result(request: SandboxRequest, process: subprocess.Popen[bytes], fifo: int,
                    lease: CgroupControl, stop: StopFlag, clock: Callable[[], float]) -> SandboxResult:
    capture = Capture(request.profile.output_bytes)
    try:
        timed_out, acknowledged = _watch(process, fifo, lease, capture,
                                         validate_request(request), stop, clock)
    finally:
        lease.kill()
        process.wait(timeout=5)
    status = classify_result(ready=acknowledged, timed_out=timed_out,
                             oom=lease.events("memory.events").get("oom_kill", 0),
                             pids=lease.events("pids.events").get("max", 0), stopped=stop.requested)
    return SandboxResult(status, process.returncode, capture.stdout.decode("utf-8", "ignore"),
                         capture.stderr.decode("utf-8", "ignore"), capture.truncated,
                         "parent exited or stop requested" if stop.requested else "")


def probe(root: Path) -> dict:
    """Probe real namespace/seccomp startup and delegated budgets, fail closed.

    Each check has a stable reason code. The cgroup check also runs a benign
    contained child, which verifies migration permission (mkdir alone is not
    proof of usable delegation).
    """
    checks: list[str] = []
    if not shutil.which("bwrap"):
        return {"available": False, "reason": "bwrap_missing", "checks": checks}
    checks.append("bwrap")
    help_result = subprocess.run(["bwrap", "--help"], capture_output=True, timeout=5)
    if b"--disable-userns" not in help_result.stdout:
        return {"available": False, "reason": "disable_userns_unsupported", "checks": checks}
    checks.append("disable-userns")
    try:
        with seccomp_filter() as bpf:
            checks.append(f"libseccomp_bpf:{os.fstat(bpf.fileno()).st_size}")
    except OSError as error:
        return {"available": False, "reason": f"seccomp_failed:{error}", "checks": checks}
    namespace = subprocess.run(["bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--ro-bind", "/usr", "/usr",
                                "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
                                "--symlink", "usr/lib64", "/lib64", "--", "/bin/true"],
                               capture_output=True, timeout=5)
    if namespace.returncode:
        return {"available": False, "reason": "userns_unavailable", "checks": checks}
    checks.append("userns")
    try:
        # No .env content is accessed; an empty temporary workspace suffices.
        with tempfile.TemporaryDirectory() as workspace:
            request = SandboxRequest(f"probe-{os.getpid()}", ("/bin/true",), workspace, PYTHON_PROFILE)
            result = execute(request, root, StopFlag())
        if result.status != ResultStatus.COMPLETED or result.exit_code != 0:
            raise OSError(result.reason + ":" + result.stderr)
    except (OSError, ValueError) as error:
        return {"available": False, "reason": f"cgroup_or_launch_failed:{error}", "checks": checks}
    checks.append("cgroup:memory,pids,cpu,migration,kill")
    return {"available": True, "reason": "", "checks": checks}


def main() -> None:
    """Emit exactly one protocol JSON result; Linux failures never execute bare argv."""
    if len(sys.argv) > 1 and sys.argv[1] == "--enter":
        _enter(read_request(sys.stdin.buffer))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "--managed":
        exec_managed(read_request(sys.stdin.buffer))
        return
    stop = StopFlag()
    signal.signal(signal.SIGTERM, stop.signal)
    signal.signal(signal.SIGHUP, stop.signal)
    parent = os.getppid()
    try:
        parent_death_signal(parent, signal.SIGTERM)
        if sys.argv[1:] != ['--stdin']:
            raise ValueError('expected --stdin')
        data = read_request(sys.stdin.buffer)
        root = Path(data["cgroup_root"])
        if data.get("probe"):
            output = probe(root)
        else:
            output = execute(decode_request(data["request"]), root, stop).to_dict()
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        output = SandboxResult(ResultStatus.SANDBOX_ERROR, reason=f"{type(error).__name__}:{error}").to_dict()
    print(json.dumps(output, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
