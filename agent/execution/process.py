"""Bounded process backends for argv Shell commands and temporary Python code."""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock
from uuid import uuid4
from typing import BinaryIO, Iterable

from agent.execution.errors import ExecutionPolicyError, bounded_text
from agent.execution.sandbox.contracts import SandboxExecutor, SandboxProfile, SandboxStatus, SHELL_PROFILE, PYTHON_PROFILE
from agent.execution.sandbox_session import SandboxSession, SandboxInvocation, check_allowed


_NETWORK_PROGRAMS = frozenset({"curl", "wget", "ssh", "scp", "sftp", "ftp", "telnet"})
_NETWORK_SUBCOMMANDS = {
    "git": frozenset({"clone", "fetch", "pull", "push", "ls-remote", "submodule"}),
    "pip": frozenset({"install", "download"}),
    "npm": frozenset({"install", "update", "publish", "view"}),
}


@dataclass
class _RunningProcess:
    """Track a background command and its temporary output resources.

    Attributes:
        process: The ``Popen`` child started for the command, such as the Python
            interpreter running a chapter-export helper.
        stdout_path: Temporary file receiving that command's stdout, for example
            ``workspace/.novelagi/processes/<handle>.stdout``.
        stderr_path: Temporary file receiving stderr for the same handle.
        stdout_stream: Open writer kept alive while the child writes stdout.
        stderr_stream: Open writer kept alive while the child writes stderr.
        started_at: Monotonic start time used to enforce the requested deadline.
        timeout_ms: Maximum child lifetime accepted by ``ProcessBackend.execute``.
        timed_out: Set when deadline enforcement kills the child; this makes the
            collected result report ``"timed_out"`` even though the OS reports a
            killed-process exit code.

    Example:
        After ``execute([sys.executable, "-c", "print('done')"], background=True)``,
        the backend stores the child, its two ``.stdout``/``.stderr`` files, the
        monotonic start time, and the 1,000 ms deadline together under one handle.
    """
    process: subprocess.Popen
    stdout_path: Path
    stderr_path: Path
    stdout_stream: BinaryIO
    stderr_stream: BinaryIO
    started_at: float
    timeout_ms: int
    timed_out: bool = False


class ProcessBackend:
    """Execute argv through an injected sandbox or the legacy allowlisted path.

    Available sandbox capabilities are fixed at composition. Runtime sandbox
    failures never retry through the legacy path. Background recovery always
    restores tombstones, never adopts an old PID.

    Example:
        A workspace process test allowlists only the current interpreter's
        executable name, then runs an argv command without invoking a shell::

            backend = ProcessBackend(
                workspace_root=tmp_path,
                allowed_commands=(Path(sys.executable).name,),
                max_timeout_ms=2_000,
                max_output_bytes=8,
            )
            result = backend.execute(
                [sys.executable, "-c", "print('abcdefghijk')"]
            )
            # result == {"status": "completed", "exit_code": 0,
            #            "stdout": "abcdefgh", "stderr": "", "truncated": True}

    Args:
        workspace_root: Existing directory that contains command working
            directories and managed-process files; shape ``str | Path``. In a
            test, ``tmp_path`` is the isolated workspace root.
        allowed_commands: Executable basenames or stems accepted by policy;
            shape ``tuple[str, ...]``. For the current interpreter use
            ``(Path(sys.executable).name,)``.
        env_allowlist: Environment keys inherited from the host or accepted as
            overrides; shape ``tuple[str, ...]``. For example, ``("PATH",)``.
        allow_network: Whether requests marked as networked are permitted;
            shape ``bool``. Defaults to ``False`` for local workspace commands.
        max_timeout_ms: Maximum command and wait duration in milliseconds;
            shape positive ``int``. For example, ``2_000``.
        max_output_bytes: Maximum retained bytes per output stream; shape
            positive ``int``. For example, ``8`` makes long test output visibly
            report ``truncated=True``.
        max_background: Maximum simultaneously running managed children; shape
            positive ``int``. For example, ``2`` permits two concurrent helpers.
    """

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        allowed_commands: tuple[str, ...] = (),
        env_allowlist: tuple[str, ...] = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP"),
        allow_network: bool = False,
        max_timeout_ms: int = 60_000,
        max_output_bytes: int = 200_000,
        max_background: int = 8,
        sandbox: SandboxExecutor | None = None,
        sandbox_profile: SandboxProfile = SHELL_PROFILE,
        write_roots: Iterable[str | Path] | None = None,
    ) -> None:
        """Configure executable, environment, network, and process resource policy.

        Args:
            workspace_root: Existing directory bounding command working directories and
                managed-process files.
            allowed_commands: Executable basenames or stems permitted to run.
            env_allowlist: Host environment keys inherited or accepted as overrides.
            allow_network: Whether known network commands may run.
            max_timeout_ms: Positive ceiling for each command lifetime.
            max_output_bytes: Positive byte limit for each captured output stream.
            max_background: Positive cap on simultaneously managed children.
            sandbox: Fixed host capability; unavailable keeps legacy behavior.
            sandbox_profile: Trusted resource ceilings for sandbox shell requests.
            write_roots: Sandbox write scope, relative to workspace or absolute.
                None defaults to drafts/; an explicit empty iterable denies writes.
                Existing protected-directory and no-symlink checks still apply.

        Returns:
            ``None`` after resolving the workspace and initializing command policy and an
            empty process registry. The background directory is made only when a process
            starts.

        Raises:
            ValueError: If the workspace or a numeric limit is invalid.

        Example:
            In the process-backend fixture, ``backend = ProcessBackend(tmp_path, allowed_commands=(Path(sys.executable).name,), max_timeout_ms=2_000, max_output_bytes=8)`` yields ``backend.workspace_root == tmp_path.resolve()``, ``backend.allow_network is False``, and ``backend._running == {}``.
        """
        root = Path(workspace_root).resolve()
        if not root.is_dir():
            raise ValueError("workspace_root must be an existing directory")
        if min(max_timeout_ms, max_output_bytes, max_background) <= 0:
            raise ValueError("process limits must be positive")
        self.sandbox_status = sandbox.status() if sandbox else SandboxStatus("unavailable", False, "not_configured")
        self.sandbox_profile = replace(sandbox_profile,
            max_timeout_ms=min(sandbox_profile.max_timeout_ms, max_timeout_ms),
            default_timeout_ms=min(sandbox_profile.default_timeout_ms, max_timeout_ms),
            output_bytes=min(sandbox_profile.output_bytes, max_output_bytes))
        self.sandbox = SandboxSession(root, sandbox, max_background=max_background) if sandbox and self.sandbox_status.available else None
        self.write_roots: tuple[Path, ...] = ()
        if self.sandbox is not None:
            self.write_roots = tuple((root / Path(value)).resolve() for value in
                                     ((root / "drafts",) if write_roots is None else write_roots))
            if any(not value.is_relative_to(root) for value in self.write_roots):
                raise ValueError("writable root escapes workspace")
        self.workspace_root = root
        self.allowed_commands = frozenset(value.casefold() for value in allowed_commands)
        self.env_allowlist = frozenset(env_allowlist)
        self.allow_network = allow_network
        self.max_timeout_ms = max_timeout_ms
        self.max_output_bytes = max_output_bytes
        self.max_background = max_background
        self._running: dict[str, _RunningProcess] = {}
        self._recovered_handles: set[str] = set()
        self._lock = Lock()
        self._process_dir = self.workspace_root / ".novelagi" / "processes"

    def check_request(
        self, command: list[str], *, cwd: str = ".", timeout_ms: int | None = None,
        env: dict[str, str] | None = None, network: bool = False, write_dir: str | None = None,
    ) -> None:
        """Preflight existing execution policy without spawning or changing files.

        Args:
            command: Executable and argv to validate with the execution allowlist.
            cwd: Workspace-contained working directory, checked by the same resolver.
            timeout_ms: Optional deadline; uses execute's default when absent.
            env: Environment overrides restricted by the backend's sole allowlist.
            network: Whether the caller requests network access.

        Raises:
            ExecutionPolicyError: Any existing _validate/_cwd policy rejects the
                request. Execution must still revalidate against filesystem drift.
        """
        if self.sandbox:
            self.sandbox_invocation(command, cwd=cwd, timeout_ms=timeout_ms, env=env, network=network, write_dir=write_dir)
            return
        if write_dir is not None:
            raise ExecutionPolicyError("sandbox_unavailable", "write_dir requires a sandbox")
        deadline = min(30_000, self.max_timeout_ms) if timeout_ms is None else timeout_ms
        self._validate(command, cwd, deadline, env or {}, network)

    def execute(
        self,
        command: list[str],
        *,
        cwd: str = ".",
        timeout_ms: int | None = None,
        env: dict[str, str] | None = None,
        network: bool = False,
        background: bool = False,
        write_dir: str | None = None,
    ) -> dict:
        """Run an allowlisted argv synchronously or return a managed background handle.

        Args:
            command: Non-empty executable and argument list; no shell parsing occurs.
            cwd: Working directory contained by the configured workspace.
            timeout_ms: Optional positive deadline no greater than the backend cap.
            env: Optional environment overrides restricted to ``env_allowlist``.
            network: Whether this invocation requires network access.
            background: If true, return a managed handle for later polling.

        Returns:
            Synchronous result mapping with ``status``, ``exit_code``, ``stdout``,
            ``stderr``, and ``truncated``. Background start instead returns a running
            mapping with an opaque handle and child PID.

        Raises:
            ExecutionPolicyError: If command, directory, timeout, environment, or network
                policy rejects the request.

        Example:
            ``backend = ProcessBackend(tmp_path, allowed_commands=(Path(sys.executable).name,), max_timeout_ms=2_000, max_output_bytes=8)`` followed by ``result = backend.execute([sys.executable, "-c", "print('abcdefghijk')"])`` returns ``{"status": "completed", "exit_code": 0, "stdout": "abcdefgh", "stderr": "", "truncated": True}``.
        """
        if self.sandbox:
            invocation = self.sandbox_invocation(command, cwd=cwd, timeout_ms=timeout_ms, env=env, network=network, write_dir=write_dir)
            return self.sandbox.execute(invocation, background=background)
        if write_dir is not None:
            raise ExecutionPolicyError("sandbox_unavailable", "write_dir requires a sandbox")
        timeout_ms = min(30_000, self.max_timeout_ms) if timeout_ms is None else timeout_ms
        argv = self._validate(command, cwd, timeout_ms, env or {}, network)
        resolved_cwd = self._cwd(cwd)
        process_env = self._environment(env or {})
        if background:
            return self._start_background(argv, resolved_cwd, timeout_ms, process_env)
        try:
            completed = subprocess.run(
                argv,
                cwd=resolved_cwd,
                env=process_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_ms / 1000,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout, out_truncated = bounded_text(exc.stdout or b"", self.max_output_bytes)
            stderr, err_truncated = bounded_text(exc.stderr or b"", self.max_output_bytes)
            return {
                "status": "timed_out",
                "exit_code": None,
                "stdout": stdout,
                "stderr": stderr,
                "truncated": out_truncated or err_truncated,
            }
        stdout, out_truncated = bounded_text(completed.stdout, self.max_output_bytes)
        stderr, err_truncated = bounded_text(completed.stderr, self.max_output_bytes)
        return {
            "status": "completed",
            "exit_code": completed.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "truncated": out_truncated or err_truncated,
        }

    def sandbox_invocation(self, command: list[str], *, cwd: str = ".", timeout_ms: int | None = None,
                           env: dict[str, str] | None = None, network: bool = False,
                           write_dir: str | None = None) -> SandboxInvocation:
        """Derive exactly the scope used by both assessment and execution."""
        assert self.sandbox is not None
        check_allowed(command, self.allowed_commands, network)
        if timeout_ms is not None and not 0 < timeout_ms <= self.max_timeout_ms:
            raise ExecutionPolicyError("invalid_timeout", "command timeout exceeds policy")
        invocation = self.sandbox.prepare(command, self.sandbox_profile, cwd=cwd, timeout_ms=timeout_ms, env=env, write_dir=write_dir)
        if write_dir is not None:
            target = (self.workspace_root / write_dir).resolve(strict=True)
            if not any(target.is_relative_to(root) for root in self.write_roots):
                raise ExecutionPolicyError("path_outside_scope", "write_dir is outside configured write_roots")
        return invocation

    def journal_handles(self) -> list[str]:
        """Export identities without serializing process or lock objects."""
        return sorted(set(self._running) | self._recovered_handles | (set(self.sandbox.handles) if self.sandbox else set()))

    def restore_handles(self, handles: list[str]) -> None:
        """Record tombstones after the durable host has emptied the old container."""
        self._recovered_handles.update(handle for handle in handles if handle not in self.journal_handles())

    def _recovered_result(self, handle: str) -> dict:
        return {"status": "terminated", "handle": handle, "reason": "terminated_with_previous_attempt",
                "message": "进程已随崩溃终止，需要时请重新启动。"}

    def monitor(self, handle: str) -> dict:
        """Read current status and bounded output for a managed process.

        Args:
            handle: Opaque string returned by ``execute(..., background=True)``.

        Returns:
            Running shape ``{"status": "running", "handle": str, "pid": int}`` while
            the child is active. A completed snapshot adds ``exit_code``, ``stdout``,
            ``stderr``, and ``truncated``.

        Raises:
            ExecutionPolicyError: If the handle is unknown or expired.

        Example:
            ``backend = ProcessBackend(tmp_path, allowed_commands=(Path(sys.executable).name,))``; ``started = backend.execute([sys.executable, "-c", "import time; time.sleep(30)"], background=True)``; and ``snapshot = backend.monitor(started["handle"])`` returns ``{"status": "running", "handle": started["handle"], "pid": started["pid"]}`` while the 30-second child remains active. Stop it with ``backend.stop(started["handle"])`` after observing the snapshot.
        """
        if handle in self._recovered_handles:
            return self._recovered_result(handle)
        if self.sandbox and handle in self.sandbox.handles:
            return self.sandbox.inspect(handle)
        record = self._get(handle)
        return self._result(handle, record, wait=False)

    def wait(self, handle: str, *, timeout_ms: int = 30_000) -> dict:
        """Wait up to a bounded duration for a background process.

        Args:
            handle: Opaque string returned by a background ``execute`` call.
            timeout_ms: Positive wait interval no greater than the configured policy
                maximum.

        Returns:
            A running mapping if the child remains active. On completion, returns a
            mapping with ``status``, ``handle``, ``exit_code``, ``stdout``,
            ``stderr``, and ``truncated``. Its ``handle`` equals the handle passed
            to ``wait``; waiting also releases the completed handle and temporary files.

        Raises:
            ExecutionPolicyError: If the handle is unknown or the timeout is invalid.

        Example:
            ``backend = ProcessBackend(tmp_path, allowed_commands=(Path(sys.executable).name,), max_timeout_ms=2_000)``; ``started = backend.execute([sys.executable, "-c", "print('done')"], background=True, timeout_ms=1_000)``; and ``result = backend.wait(started["handle"], timeout_ms=1_000)`` produce ``result["status"] == "completed"``, ``result["handle"] == started["handle"]``, and ``result["stdout"].strip() == "done"``. The handle is the one bound by ``started``; the stdout comparison is independent of the platform line ending.
        """
        if timeout_ms <= 0 or timeout_ms > self.max_timeout_ms:
            raise ExecutionPolicyError("invalid_timeout", "wait timeout exceeds policy")
        if handle in self._recovered_handles:
            return self._recovered_result(handle)
        if self.sandbox and handle in self.sandbox.handles:
            return self.sandbox.inspect(handle, wait_s=timeout_ms / 1000)
        record = self._get(handle)
        elapsed_ms = int((time.monotonic() - record.started_at) * 1000)
        remaining_ms = min(timeout_ms, max(1, record.timeout_ms - elapsed_ms))
        try:
            record.process.wait(timeout=remaining_ms / 1000)
        except subprocess.TimeoutExpired:
            return self._result(handle, record, wait=False)
        return self._result(handle, record, wait=True)

    def stop(self, handle: str) -> dict:
        """Terminate a managed process and collect its bounded output.

        Args:
            handle: Opaque ``str`` from a background ``execute`` result; for
                example ``started["handle"]`` for a chapter-export helper.

        Returns:
            Completed output mapping with ``status``, ``handle``, ``exit_code``,
            ``stdout``, ``stderr``, and ``truncated``. If the child was active,
            this method terminates it and changes status to ``"stopped"``; if it
            had already exited, its collected status is preserved.

        Raises:
            ExecutionPolicyError: If handle is unknown or expired.

        Example:
            ``stopped = backend.stop(started["handle"])``
        """
        if handle in self._recovered_handles:
            return self._recovered_result(handle)
        if self.sandbox and handle in self.sandbox.handles:
            return self.sandbox.inspect(handle, stop=True)
        record = self._get(handle)
        was_running = record.process.poll() is None
        if was_running:
            record.process.terminate()
            try:
                record.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                record.process.kill()
                record.process.wait(timeout=2)
        result = self._result(handle, record, wait=True)
        if was_running:
            result["status"] = "stopped"
        return result

    def _validate(self, command, cwd, timeout_ms, env, network) -> list[str]:
        """Validate request policy and resolve the allowlisted executable.

        Args:
            command: Non-empty argv supplied to ``execute``.
            cwd: Requested workspace-relative working directory.
            timeout_ms: Resolved positive command deadline.
            env: Environment overrides supplied by the caller.
            network: Whether network access was requested.

        Returns:
            Validated argv with element zero replaced by the resolved absolute executable
            path; remaining argument strings are preserved.

        Raises:
            ExecutionPolicyError: If an allowlist, timeout, environment, working
                directory, or network rule rejects the request, or the executable cannot
                be found.

        Example:
            ``backend = ProcessBackend(tmp_path, allowed_commands=(Path(sys.executable).name,))``; ``argv = backend._validate([sys.executable, "-c", "print('ch12')"], ".", 1_000, {}, False)`` returns ``[shutil.which(sys.executable), "-c", "print('ch12')"]``, with the resolved absolute interpreter path first.
        """
        if not isinstance(command, list) or not command or not all(
            isinstance(item, str) and item for item in command
        ):
            raise ExecutionPolicyError("invalid_command", "command must be a non-empty argv list")
        executable = Path(command[0]).name.casefold()
        stem = Path(executable).stem
        if not self.allowed_commands or executable not in self.allowed_commands and stem not in self.allowed_commands:
            raise ExecutionPolicyError("command_not_allowed", "executable is not in the command allowlist")
        if timeout_ms <= 0 or timeout_ms > self.max_timeout_ms:
            raise ExecutionPolicyError("invalid_timeout", "command timeout exceeds policy")
        unknown_env = set(env) - self.env_allowlist
        if unknown_env:
            raise ExecutionPolicyError("environment_not_allowed", "environment contains non-allowlisted keys")
        if network and not self.allow_network:
            raise ExecutionPolicyError("network_denied", "network access is disabled for this backend")
        if not self.allow_network and self._looks_networked(stem, command[1:]):
            raise ExecutionPolicyError("network_denied", "network-capable command is disabled")
        self._cwd(cwd)
        resolved = shutil.which(command[0])
        if resolved is None:
            raise ExecutionPolicyError("command_not_found", "allowlisted executable was not found")
        return [resolved, *command[1:]]

    @staticmethod
    def _looks_networked(executable: str, arguments: list[str]) -> bool:
        """Classify known network executables and networked subcommands.

        Args:
            executable: Case-folded executable stem checked by policy.
            arguments: Arguments following that executable.

        Returns:
            ``True`` for a known network executable or network-capable subcommand;
            otherwise ``False``.

        Example:
            ``ProcessBackend._looks_networked("git", ["clone", "https://example.com/novel.git"])`` returns ``True``; ``ProcessBackend._looks_networked("git", ["status"])`` returns ``False``.
        """
        if executable in _NETWORK_PROGRAMS:
            return True
        subcommands = _NETWORK_SUBCOMMANDS.get(executable)
        return bool(subcommands and arguments and arguments[0].casefold() in subcommands)

    def _cwd(self, value: str) -> Path:
        """Resolve and constrain a working directory to the workspace root.

        Args:
            value: Relative or absolute requested working directory.

        Returns:
            Resolved ``Path`` inside ``workspace_root``.

        Raises:
            ExecutionPolicyError: If the path escapes the root or is not a directory.

        Example:
            ``exports = tmp_path / "exports"``; after ``exports.mkdir()``, construct ``backend = ProcessBackend(tmp_path, allowed_commands=(Path(sys.executable).name,))``. Then ``backend._cwd("exports")`` returns ``exports.resolve()``.
        """
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = self.workspace_root / candidate
        resolved = candidate.resolve(strict=False)
        if resolved != self.workspace_root and self.workspace_root not in resolved.parents:
            raise ExecutionPolicyError("cwd_outside_scope", "working directory escapes workspace")
        if not resolved.is_dir():
            raise ExecutionPolicyError("cwd_not_found", "working directory does not exist")
        return resolved

    def _environment(self, overrides: dict[str, str]) -> dict[str, str]:
        """Build the child environment from allowlisted host values and overrides.

        Args:
            overrides: Environment values already checked against ``env_allowlist``.

        Returns:
            Child environment containing only allowlisted inherited values and the
            supplied overrides.

        Example:
            ``backend = ProcessBackend(tmp_path, env_allowlist=("PATH",))`` followed by
            ``backend._environment({"PATH": "/tools/bin"})`` returns
            ``{"PATH": "/tools/bin"}`` and omits every non-allowlisted host variable.
        """
        values = {key: os.environ[key] for key in self.env_allowlist if key in os.environ}
        values.update({key: str(value) for key, value in overrides.items()})
        return values

    def _start_background(self, argv, cwd, timeout_ms, env) -> dict:
        """Start a managed process and retain output streams under a random handle.

        Args:
            argv: Validated argv with resolved executable at index zero.
            cwd: Resolved workspace directory for the child.
            timeout_ms: Maximum child lifetime in milliseconds.
            env: Restricted environment passed to the child.

        Returns:
            Mapping with ``status="running"``, a generated opaque ``handle``, and the
            child's integer ``pid``. The handle identifies the child and its output files.

        Raises:
            ExecutionPolicyError: If background-process capacity is full.

        Example:
            ``backend = ProcessBackend(tmp_path, allowed_commands=(Path(sys.executable).name,))``; ``argv = backend._validate([sys.executable, "-c", "import sys; sys.stdout.write('done')"], ".", 1_000, {}, False)``; and ``started = backend._start_background(argv, backend._cwd("."), 1_000, backend._environment({}))`` produce a running mapping with generated string ``handle`` and integer ``pid``. ``completed = backend.wait(started["handle"], timeout_ms=1_000)`` returns ``{"status": "completed", "handle": started["handle"], "exit_code": 0, "stdout": "done", "stderr": "", "truncated": False}``.
        """
        with self._lock:
            active = sum(1 for item in self._running.values() if item.process.poll() is None)
            if active >= self.max_background:
                raise ExecutionPolicyError("process_limit", "background process limit reached")
            self._process_dir.mkdir(parents=True, exist_ok=True)
            handle = uuid4().hex
            stdout_path = self._process_dir / f"{handle}.stdout"
            stderr_path = self._process_dir / f"{handle}.stderr"
            stdout_stream = stdout_path.open("wb")
            stderr_stream = stderr_path.open("wb")
            try:
                process = subprocess.Popen(
                    argv,
                    cwd=cwd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout_stream,
                    stderr=stderr_stream,
                )
            except Exception:
                stdout_stream.close()
                stderr_stream.close()
                raise
            self._running[handle] = _RunningProcess(
                process=process,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                stdout_stream=stdout_stream,
                stderr_stream=stderr_stream,
                started_at=time.monotonic(),
                timeout_ms=timeout_ms,
            )
        return {"status": "running", "handle": handle, "pid": process.pid}

    def _get(self, handle: str) -> _RunningProcess:
        """Find a process and kill it if its lifetime exceeded the deadline.

        Args:
            handle: Opaque ``str`` returned by ``_start_background``; callers
                should pass through ``started["handle"]`` instead of deriving
                one from the process ID.

        Returns:
            The ``_RunningProcess`` that owns the process and output files for
            that handle, such as the record used by ``wait(started["handle"])``.

        Raises:
            ExecutionPolicyError: If the handle is unknown or expired.

        Example:
            ``started = self.execute(["python", "-c", "print(42)"], background=True)`` returns a running mapping with ``handle`` and ``pid``; ``self._get(started["handle"])`` returns its tracked record, while an expired handle raises ``ExecutionPolicyError``."""
        with self._lock:
            record = self._running.get(handle)
        if record is None:
            raise ExecutionPolicyError("unknown_process", "process handle is unknown or expired")
        if record.process.poll() is None:
            elapsed_ms = int((time.monotonic() - record.started_at) * 1000)
            if elapsed_ms > record.timeout_ms:
                record.process.kill()
                record.process.wait(timeout=2)
                record.timed_out = True
        return record

    def _result(self, handle: str, record: _RunningProcess, *, wait: bool) -> dict:
        """Build process status/output and optionally release completed resources.

        Args:
            handle: Opaque ``str`` returned when the command was started; for example,
                ``started["handle"]`` for the chapter helper.
            record: State found for that handle; shape ``_RunningProcess``. It supplies
                the child exit state and temporary output paths.
            wait: Whether to release the handle and its files after completion; shape
                ``bool``. ``True`` is used by ``wait``/``stop`` when the caller is done
                collecting the completed result.

        Returns:
            While active, ``{"status": "running", "handle": str, "pid": int}``.
            Once complete, ``{"status": "completed" | "timed_out", "handle": str,
            "exit_code": int, "stdout": str, "stderr": str, "truncated": bool}``.
            The output text reflects bytes decoded from the child stream; a child that
            writes ``42`` without a line ending yields ``stdout == "42"``. With
            ``wait=True``, the handle and output files are removed after construction.

        Example:
            ``started = self.execute([sys.executable, "-c", "import sys; sys.stdout.write('42')"], background=True)``; ``record = self._get(started["handle"])``; and ``result = self._result(started["handle"], record, wait=True)`` produce a completed mapping whose ``handle`` equals ``started["handle"]``, ``exit_code`` is ``0``, ``stdout`` is ``"42"``, ``stderr`` is empty, and ``truncated`` is ``False``. The call releases the completed process record and its output files.
        """
        exit_code = record.process.poll()
        if exit_code is None:
            return {"status": "running", "handle": handle, "pid": record.process.pid}
        record.stdout_stream.close()
        record.stderr_stream.close()
        stdout, out_truncated = bounded_text(record.stdout_path.read_bytes(), self.max_output_bytes)
        stderr, err_truncated = bounded_text(record.stderr_path.read_bytes(), self.max_output_bytes)
        result = {
            "status": "timed_out" if record.timed_out else "completed",
            "handle": handle,
            "exit_code": exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "truncated": out_truncated or err_truncated,
        }
        if wait:
            with self._lock:
                self._running.pop(handle, None)
            record.stdout_path.unlink(missing_ok=True)
            record.stderr_path.unlink(missing_ok=True)
        return result


class PythonBackend:
    """Run Python in an injected OS sandbox or the legacy AST-restricted mode.

    Without an available capability this rejects imports, dunder access, and
    selected builtin calls; that legacy mode is not a strong sandbox. The OS
    sandbox uses its own system python3 with isolated mode and no site packages.

    Args:
        max_timeout_ms: Positive runtime ceiling in milliseconds; shape ``int``.
            Example: ``2_000`` bounds a small extraction-side calculation.
        max_output_bytes: Positive per-stream output ceiling; shape ``int``.
            Example: ``100`` limits retained stdout/stderr for that calculation.
        max_code_bytes: Positive UTF-8 source-size ceiling; shape ``int``.
            Example: ``1_000`` is enough for a short arithmetic expression.

    Example:
        ``backend = PythonBackend(max_timeout_ms=2_000, max_output_bytes=100)``
        ``result = backend.execute("print(sum(i * i for i in range(5)))")``
        ``result["stdout"].strip() == "30"``
    """

    _DENIED_CALLS = frozenset({"open", "eval", "exec", "compile", "__import__", "input"})

    def __init__(
        self,
        *,
        max_timeout_ms: int = 10_000,
        max_output_bytes: int = 100_000,
        max_code_bytes: int = 50_000,
        workspace_root: str | Path | None = None,
        sandbox: SandboxExecutor | None = None,
        sandbox_profile: SandboxProfile = PYTHON_PROFILE,
    ) -> None:
        """Configure positive timeout, output, and source-size ceilings.

        Args:
            max_timeout_ms: Positive upper bound on execution time.
            max_output_bytes: Positive per-stream captured-output cap.
            max_code_bytes: Positive UTF-8 source-size cap.

        Returns:
            ``None`` after retaining the three limits. No interpreter starts until
            ``execute`` receives source.

        Raises:
            ValueError: If a configured limit is not positive.

        Example:
            ``backend = PythonBackend(max_timeout_ms=2_000, max_output_bytes=100, max_code_bytes=1_000)`` leaves ``backend.max_timeout_ms == 2_000``, ``backend.max_output_bytes == 100``, and ``backend.max_code_bytes == 1_000``.
        """
        if min(max_timeout_ms, max_output_bytes, max_code_bytes) <= 0:
            raise ValueError("Python limits must be positive")
        self.max_timeout_ms = max_timeout_ms
        self.max_output_bytes = max_output_bytes
        self.max_code_bytes = max_code_bytes
        self.sandbox_status = sandbox.status() if sandbox else SandboxStatus("unavailable", False, "not_configured")
        self.sandbox_profile = replace(sandbox_profile,
            max_timeout_ms=min(sandbox_profile.max_timeout_ms, max_timeout_ms),
            default_timeout_ms=min(sandbox_profile.default_timeout_ms, max_timeout_ms),
            output_bytes=min(sandbox_profile.output_bytes, max_output_bytes))
        if sandbox and self.sandbox_status.available and workspace_root is None:
            raise ValueError("sandbox Python requires workspace_root")
        self.sandbox = SandboxSession(Path(workspace_root).resolve(), sandbox) if sandbox and self.sandbox_status.available and workspace_root is not None else None

    def execute(self, code: str, *, timeout_ms: int | None = None) -> dict:
        """Validate and execute source in a temporary isolated interpreter.

        Args:
            code: Non-empty Python source within ``max_code_bytes``.
            timeout_ms: Optional positive runtime cap no greater than the configured
                ceiling.

        Returns:
            Mapping with ``status``, ``exit_code``, ``stdout``, ``stderr``, and
            ``truncated``. A successful calculation reports ``completed``; timeout reports
            ``timed_out`` with a null exit code.

        Raises:
            ExecutionPolicyError: If source, timeout, syntax, or AST policy is invalid.

        Example:
            ``backend = PythonBackend(max_timeout_ms=2_000, max_output_bytes=100)`` followed by ``result = backend.execute("print(sum(i * i for i in range(5)), end='')")`` returns ``{"status": "completed", "exit_code": 0, "stdout": "30", "stderr": "", "truncated": False}`` on every platform because the source emits no newline.
        """
        timeout_ms = self._check_code_request(code, timeout_ms)
        if self.sandbox:
            return self.sandbox.execute(self.sandbox_invocation(code, timeout_ms=timeout_ms))
        self._validate_ast(code)
        with tempfile.TemporaryDirectory(prefix="novelagi-python-") as directory:
            try:
                completed = subprocess.run(
                    [sys.executable, "-I", "-S", "-c", code],
                    cwd=directory,
                    env={},
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=timeout_ms / 1000,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                stdout, out_truncated = bounded_text(exc.stdout or b"", self.max_output_bytes)
                stderr, err_truncated = bounded_text(exc.stderr or b"", self.max_output_bytes)
                return {
                    "status": "timed_out",
                    "exit_code": None,
                    "stdout": stdout,
                    "stderr": stderr,
                    "truncated": out_truncated or err_truncated,
                }
        stdout, out_truncated = bounded_text(completed.stdout, self.max_output_bytes)
        stderr, err_truncated = bounded_text(completed.stderr, self.max_output_bytes)
        return {
            "status": "completed",
            "exit_code": completed.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "truncated": out_truncated or err_truncated,
        }

    def sandbox_invocation(self, code: str, *, timeout_ms: int | None = None) -> SandboxInvocation:
        """Preflight Python size/deadline without applying legacy AST restrictions."""
        assert self.sandbox is not None
        deadline = self._check_code_request(code, timeout_ms)
        return self.sandbox.prepare(["python3", "-I", "-S", "-c", code], self.sandbox_profile, timeout_ms=deadline)

    def _check_code_request(self, code: str, timeout_ms: int | None) -> int:
        """Validate the shared source/deadline ceilings before either execution mode."""
        if not isinstance(code, str) or not code.strip():
            raise ExecutionPolicyError("invalid_code", "Python code must be non-empty text")
        if len(code.encode("utf-8")) > self.max_code_bytes:
            raise ExecutionPolicyError("code_too_large", "Python code exceeds configured limit")
        deadline = min(5_000, self.max_timeout_ms) if timeout_ms is None else timeout_ms
        if not 0 < deadline <= self.max_timeout_ms:
            raise ExecutionPolicyError("invalid_timeout", "Python timeout exceeds policy")
        return deadline

    def _validate_ast(self, code: str) -> None:
        """Reject imports, dunder access, and forbidden builtin calls.

        Args:
            code: Python source submitted to ``PythonBackend.execute``.

        Returns:
            ``None`` when parsing and policy validation succeed.

        Raises:
            ExecutionPolicyError: If syntax is invalid or source uses a restricted
                operation such as import or ``open``.

        Example:
            ``backend = PythonBackend()``; ``backend._validate_ast("print(30)")`` returns ``None``, while ``backend._validate_ast("import os")`` raises ``ExecutionPolicyError`` with code ``"python_import_denied"``.
        """
        try:
            tree = ast.parse(code, mode="exec")
        except SyntaxError as exc:
            raise ExecutionPolicyError("invalid_code", f"Python syntax error: {exc.msg}") from exc
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                raise ExecutionPolicyError("python_import_denied", "imports are disabled")
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                raise ExecutionPolicyError("python_introspection_denied", "dunder access is disabled")
            if isinstance(node, ast.Name) and node.id.startswith("__"):
                raise ExecutionPolicyError("python_introspection_denied", "dunder names are disabled")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in self._DENIED_CALLS:
                    raise ExecutionPolicyError("python_call_denied", f"{node.func.id} is disabled")
