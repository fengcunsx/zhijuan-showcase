"""Host transports for one shared Linux sandbox implementation."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from .contracts import (ResultStatus, SandboxHandle, SandboxRequest, SandboxResult,
                        SandboxStatus)
from .policy import validate_request, windows_to_wsl, worker_cgroup_root
from .wire import encode_request, parse_result, request_payload

LOG = logging.getLogger(__name__)


class LauncherTransport(Protocol):
    """OS effect port; tests and future hosts can replace launcher creation."""
    def start(self, argv: list[str], *, request_bytes: bytes, timeout_s: float, output_bytes: int) -> SandboxHandle: ...
    def probe(self, argv: list[str], *, request_bytes: bytes, timeout_s: float) -> bytes: ...


class _Finished:
    def __init__(self, result: SandboxResult) -> None:
        self.result = result

    @property
    def pid(self) -> int:
        return 0

    def poll(self) -> SandboxResult:
        return self.result

    def wait(self, timeout_s: float | None = None) -> SandboxResult:
        return self.result

    def stop(self) -> SandboxResult:
        return self.result


class _LauncherHandle:
    """Own a launcher and its collector; wait/stop must finish before host teardown.

    The pipe peer is the trusted launcher, which emits a single bounded result.
    Untrusted stdout/stderr are bounded and drained inside the Linux launcher.
    """
    def __init__(self, process: subprocess.Popen[bytes], timeout_s: float, output_bytes: int,
                 request_bytes: bytes, cancel: Callable[[], None] | None = None) -> None:
        self.process = process
        self._timeout = timeout_s
        self._limit = output_bytes
        self._request_bytes = request_bytes
        self._cancel = cancel
        self._result: SandboxResult | None = None
        self._done = threading.Event()
        self._collector = threading.Thread(target=self._collect, name="sandbox-collector", daemon=True)
        self._collector.start()

    @property
    def pid(self) -> int:
        return self.process.pid

    def _collect(self) -> None:
        try:
            try:
                out, _err = self.process.communicate(input=self._request_bytes, timeout=self._timeout)
            except subprocess.TimeoutExpired:
                self._request_stop()
                try:
                    out, _err = self.process.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    out, _err = self.process.communicate(timeout=5)
                try:
                    captured = parse_result(out, self._limit)
                except ValueError:
                    captured = SandboxResult(ResultStatus.SANDBOX_ERROR)
                self._result = replace(captured, status=ResultStatus.SANDBOX_ERROR, reason="launcher_outer_timeout")
                return
            self._result = parse_result(out, self._limit)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self._result = SandboxResult(ResultStatus.SANDBOX_ERROR, reason=str(error)[:2000])
        finally:
            self._done.set()

    def poll(self) -> SandboxResult | None:
        return self._result if self._done.is_set() else None

    def wait(self, timeout_s: float | None = None) -> SandboxResult | None:
        """Wait for a final result; None means the caller's wait interval elapsed."""
        if not self._done.wait(timeout_s):
            return None
        self._collector.join()
        return self._result

    def stop(self) -> SandboxResult:
        """Stop the launcher, then join collection. This is not WSL EMPTY proof."""
        if self.process.poll() is None:
            self._request_stop()
        result = self.wait(15)
        if result is None:
            self.process.kill()
            result = self.wait(10)
        if result is None:
            raise TimeoutError("sandbox collector did not finish")
        return result

    def _request_stop(self) -> None:
        try:
            if self._cancel is not None:
                self._cancel()
                return
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        try:
            self.process.terminate()
        except ProcessLookupError:
            pass


class SubprocessTransport:
    """Concrete OS adapter; all subprocess effects are isolated behind this port."""
    def __init__(self, *, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self._clock = clock
        self._sleep = sleep

    def start(self, argv: list[str], *, request_bytes: bytes, timeout_s: float, output_bytes: int) -> SandboxHandle:
        process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        cancel = None
        if os.name == 'nt' and argv[0].casefold() == 'wsl.exe':
            identity = json.loads(request_bytes)['request']['execution_id']
            cancel = lambda: self._stop_wsl(argv, identity, process)
        return _LauncherHandle(process, timeout_s, output_bytes, request_bytes, cancel)

    def _stop_wsl(self, argv: list[str], identity: str, process: subprocess.Popen[bytes]) -> None:
        deadline = self._clock() + 10
        while process.poll() is None and self._clock() < deadline:
            result = subprocess.run([*argv[:-1], '--stop'],
                                    input=encode_request({'execution_id': identity}),
                                    capture_output=True, timeout=10)
            if result.returncode:
                raise OSError('WSL stop control failed')
            if json.loads(result.stdout)['signalled']:
                return
            self._sleep(0.02)
        if process.poll() is None:
            raise TimeoutError('WSL stop owner did not register')

    def probe(self, argv: list[str], *, request_bytes: bytes, timeout_s: float) -> bytes:
        process = subprocess.run(argv, input=request_bytes, capture_output=True,
                                 timeout=timeout_s, check=False,
                                 env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        if process.returncode:
            raise OSError(f"launcher probe exited {process.returncode}")
        return process.stdout


class UnavailableExecutor:
    """Fail closed without spawning; existing restricted tools remain caller-owned."""
    def __init__(self, reason: str) -> None:
        self._status = SandboxStatus("unavailable", False, reason)

    def status(self) -> SandboxStatus:
        return self._status

    def start(self, request: SandboxRequest) -> SandboxHandle:
        return _Finished(SandboxResult(ResultStatus.SANDBOX_ERROR, reason=self._status.reason))

    def run(self, request: SandboxRequest) -> SandboxResult:
        return SandboxResult(ResultStatus.SANDBOX_ERROR, reason=self._status.reason)


class BwrapExecutor:
    """Control flow over an injected transport and a fixed capability snapshot.

    The configured cgroup root is an explicit host capability. On Linux, the
    caller will supply its Worker containment root after K3's leaf migration.
    Construction probes once unless the host supplies its already-probed snapshot.
    Worker reconstruction must supply that snapshot and never repeat OS probes.
    """
    def __init__(self, *, backend: str, prefix: tuple[str, ...], launcher: str,
                 cgroup_root: str, transport: LauncherTransport,
                 map_workspace: Callable[[str], str] = lambda value: value,
                 startup_margin_s: float = 30, target_uid: int | None = None,
                 capability_snapshot: SandboxStatus | None = None) -> None:
        if startup_margin_s <= 0:
            raise ValueError("startup margin must be positive")
        self._prefix = prefix
        self._launcher = launcher
        self._root = cgroup_root
        self._transport = transport
        self._map_workspace = map_workspace
        self._margin = startup_margin_s
        self._target_uid = target_uid
        if capability_snapshot is not None and capability_snapshot.backend != backend:
            raise ValueError("capability snapshot backend mismatch")
        self._status = capability_snapshot if capability_snapshot is not None else self._probe(backend)
        LOG.info("sandbox capabilities: %s", self._status)

    def _argv(self) -> list[str]:
        return [*self._prefix, self._launcher, '--stdin']

    def _payload(self, payload: str) -> bytes:
        value = json.loads(payload)
        if self._target_uid is not None:
            value['target_uid'] = self._target_uid
        return encode_request(value)

    def _probe(self, backend: str) -> SandboxStatus:
        try:
            raw = self._transport.probe(self._argv(),
                                        request_bytes=self._payload(json.dumps({"probe": True, "cgroup_root": self._root})),
                                        timeout_s=self._margin + 25)
            value = json.loads(raw)
            if type(value["available"]) is not bool or not isinstance(value["reason"], str):
                raise ValueError("invalid capability response")
            checks = value.get("checks", [])
            if not isinstance(checks, list) or any(not isinstance(v, str) for v in checks):
                raise ValueError("invalid capability checks")
            return SandboxStatus(backend, value["available"], value["reason"], tuple(checks))
        except FileNotFoundError:
            return SandboxStatus(backend, False, "launcher_or_wsl_missing")
        except subprocess.TimeoutExpired:
            return SandboxStatus(backend, False, "distro_or_probe_timeout")
        except (OSError, KeyError, ValueError, TypeError) as error:
            return SandboxStatus(backend, False, f"probe_failed:{error}")

    def status(self) -> SandboxStatus:
        return self._status

    def start(self, request: SandboxRequest) -> SandboxHandle:
        """Validate and start the trusted launcher; unavailable never spawns argv.

        Raises:
            ValueError: Host request violates scope or deadline policy.
        """
        deadline = validate_request(request)
        if not self._status.available:
            return _Finished(SandboxResult(ResultStatus.SANDBOX_ERROR, reason=self._status.reason))
        mapped = replace(request, workspace=self._map_workspace(request.workspace))
        try:
            return self._transport.start(self._argv(),
                                         request_bytes=self._payload(request_payload(mapped, self._root)),
                                         timeout_s=deadline / 1000 + self._margin,
                                         output_bytes=request.profile.output_bytes)
        except OSError as error:
            return _Finished(SandboxResult(ResultStatus.SANDBOX_ERROR, reason=str(error)))

    def run(self, request: SandboxRequest) -> SandboxResult:
        handle = self.start(request)
        result = handle.wait()
        assert result is not None
        return result


class LinuxBwrapExecutor(BwrapExecutor):
    def __init__(self, *, root_provider: Callable[[], str] = worker_cgroup_root, transport: LauncherTransport | None = None,
                 python: str = "python3", launcher: str | None = None,
                 startup_margin_s: float = 30, capability_snapshot: SandboxStatus | None = None) -> None:
        self._root_provider = root_provider
        root = ""
        failure = None
        if capability_snapshot is None:
            try:
                root = root_provider()
            except (OSError, ValueError) as error:
                failure = SandboxStatus("linux-bwrap", False, str(error))
        super().__init__(backend="linux-bwrap", prefix=(python,),
                         launcher=launcher or str(Path(__file__).with_name("launcher.py").resolve()),
                         cgroup_root=root, transport=transport or SubprocessTransport(),
                         startup_margin_s=startup_margin_s, capability_snapshot=failure or capability_snapshot)


    def start(self, request: SandboxRequest) -> SandboxHandle:
        """Resolve this Worker's containment on execution; never use host config."""
        try:
            self._root = self._root_provider()
        except (OSError, ValueError) as error:
            return _Finished(SandboxResult(ResultStatus.SANDBOX_ERROR, reason=str(error)))
        return super().start(request)


class WslBwrapExecutor(BwrapExecutor):
    def __init__(self, *, cgroup_root: str = '/sys/fs/cgroup/novelagi-sandbox', distro: str = "Ubuntu-24.04",
                 transport: LauncherTransport | None = None, launcher: str | None = None,
                 startup_margin_s: float = 30, target_uid: int = 1000,
                 capability_snapshot: SandboxStatus | None = None) -> None:
        if not distro or "\x00" in distro:
            raise ValueError("invalid WSL distribution")
        if cgroup_root != '/sys/fs/cgroup/novelagi-sandbox' or type(target_uid) is not int or target_uid <= 0:
            raise ValueError('WSL requires fixed wrapper cgroup root and non-root target uid')
        super().__init__(backend="wsl-bwrap", prefix=("wsl.exe", "-d", distro, "-u", "root", "--", "python3"),
                         launcher=windows_to_wsl(launcher or str(Path(__file__).with_name("root_wrapper.py").resolve())),
                         cgroup_root=cgroup_root, transport=transport or SubprocessTransport(),
                         map_workspace=windows_to_wsl, startup_margin_s=startup_margin_s, target_uid=target_uid, capability_snapshot=capability_snapshot)


def create_executor(*, mode: str = "auto", distro: str = "Ubuntu-24.04",
                    platform: str = os.name, transport: LauncherTransport | None = None,
                    capability_snapshot: SandboxStatus | None = None):
    """Compose one backend, preserving a precise failure snapshot for the host."""
    if mode == "off":
        return UnavailableExecutor("sandbox_disabled")
    if mode != "auto":
        raise ValueError("sandbox mode must be auto or off")
    if platform == "nt":
        return WslBwrapExecutor(distro=distro, transport=transport, capability_snapshot=capability_snapshot)
    if platform == "posix":
        return LinuxBwrapExecutor(transport=transport, capability_snapshot=capability_snapshot)
    return UnavailableExecutor("unsupported_platform")
