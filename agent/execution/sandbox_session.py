"""Tool-side sandbox requests and volatile background handle ownership."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from threading import Lock
from typing import Callable
from uuid import uuid4

from agent.execution.errors import ExecutionPolicyError
from agent.execution.sandbox.contracts import (
    ResultStatus, SandboxExecutor, SandboxHandle, SandboxProfile, SandboxRequest, SandboxResult,
)
from agent.execution.sandbox.policy import make_plan


def new_execution_id() -> str:
    return uuid4().hex


@dataclass(frozen=True)
class SandboxInvocation:
    """One preflighted request and the backend whose capability authorized it."""
    backend: str
    request: SandboxRequest

    def approval_scope(self) -> dict:
        """Return the trusted limits bound into approval identity and display."""
        p = self.request.profile
        return dict(backend=self.backend, profile=p.name,
                    write_dir=self.request.writable_subdir, cwd=self.request.cwd,
                    timeout_ms=self.request.timeout_ms, memory_bytes=p.memory_bytes,
                    pids=p.pids, cpu_quota=p.cpu_quota, cpu_period=p.cpu_period,
                    output_bytes=p.output_bytes)


class SandboxSession:
    """Own launcher handles; never adopt old PIDs after durable recovery.

    Requests revalidate filesystem scope at assessment and execution. Completed
    handles remain inspectable until wait/stop consumes them, as in ProcessBackend.
    The executor owns deadlines and complete subtree reclamation.
    """
    def __init__(self, root: Path, executor: SandboxExecutor, *, max_background: int = 8,
                 execution_id: Callable[[], str] = new_execution_id) -> None:
        self.root = root
        self.executor = executor
        self.max_background = max_background
        self.execution_id = execution_id
        self.handles: dict[str, SandboxHandle] = {}
        self._lock = Lock()

    def prepare(self, argv: list[str], profile: SandboxProfile, *, cwd: str = '.',
                timeout_ms: int | None = None, env: dict[str, str] | None = None,
                write_dir: str | None = None) -> SandboxInvocation:
        """Validate without spawning; raise ExecutionPolicyError on invalid scope."""
        try:
            if not isinstance(argv, list) or not isinstance(env or {}, dict):
                raise ValueError('invalid argv or environment')
            request = SandboxRequest(
                self.execution_id(), tuple(argv), str(self.root), profile, cwd,
                profile.default_timeout_ms if timeout_ms is None else timeout_ms,
                write_dir, tuple((env or {}).items()),
            )
            make_plan(request)
            return SandboxInvocation(self.executor.status().backend, request)
        except (ValueError, TypeError, OSError) as error:
            raise ExecutionPolicyError('invalid_sandbox_request', str(error)) from error

    def execute(self, invocation: SandboxInvocation, *, background: bool = False) -> dict:
        """Run synchronously or reserve a bounded volatile handle before launch."""
        if not background:
            return result_mapping(self.executor.run(invocation.request))
        with self._lock:
            if sum(h.poll() is None for h in self.handles.values()) >= self.max_background:
                raise ExecutionPolicyError('process_limit', 'background process limit reached')
            handle = self.executor.start(invocation.request)
            key = invocation.request.execution_id
            self.handles[key] = handle
        return dict(status='running', handle=key, pid=handle.pid)

    def inspect(self, key: str, *, wait_s: float | None = None, stop: bool = False) -> dict:
        """Poll or consume a handle; running snapshots deliberately omit output.

        Args:
            key: Opaque identity returned by execute(background=True).
            wait_s: None polls; a finite interval waits and consumes a final result.
            stop: Stop and consume; an active invocation reports stopped.

        Raises:
            ExecutionPolicyError: The handle is unknown or already consumed.
        """
        handle = self.handles.get(key)
        if handle is None:
            raise ExecutionPolicyError('unknown_process', 'process handle is unknown or expired')
        was_running = handle.poll() is None
        result = handle.stop() if stop else handle.poll() if wait_s is None else handle.wait(wait_s)
        if result is None:
            return dict(status='running', handle=key, pid=handle.pid)
        value = result_mapping(result)
        value['handle'] = key
        expected_stop = result.status != ResultStatus.SANDBOX_ERROR or result.reason == 'parent exited or stop requested'
        if stop and was_running and expected_stop:
            value['status'] = 'stopped'
            value['reason'] = 'stop_requested'
            value['message'] = '沙箱执行已停止'
        if stop or wait_s is not None:
            with self._lock:
                self.handles.pop(key, None)
        return value


def result_mapping(result: SandboxResult) -> dict:
    """Preserve legacy output keys and add readable reasons for resource failures."""
    value = result.to_dict()
    value['status'] = result.status.value
    if not result.reason:
        value.pop('reason', None)
    messages = {'timed_out': '沙箱执行超时', 'oom_killed': '沙箱内存超限',
                'pids_exhausted': '沙箱进程数超限', 'sandbox_error': '沙箱执行失败'}
    if result.status.value in messages:
        value['message'] = messages[result.status.value] + (': ' + result.reason if result.reason else '')
    return value


def check_allowed(argv: list[str], allowed: frozenset[str], network: bool) -> None:
    """Apply optional host tightening without host PATH or network-name guesses."""
    if network:
        raise ExecutionPolicyError('network_denied', '沙箱未提供网络')
    if not argv or not isinstance(argv[0], str):
        raise ExecutionPolicyError('invalid_command', 'command must be a non-empty argv list')
    executable = PurePosixPath(argv[0]).name.casefold()
    if allowed and executable not in allowed and PurePosixPath(executable).stem not in allowed:
        raise ExecutionPolicyError('command_not_allowed', 'executable is not in the command allowlist')
