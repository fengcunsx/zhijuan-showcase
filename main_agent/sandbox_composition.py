"""Composition boundary for host capability probing and Worker reconstruction."""
from __future__ import annotations

import logging
import os
import json
import subprocess
import sys
from pathlib import Path
from dataclasses import replace
from typing import Callable

from agent.execution.sandbox.backends import create_executor, UnavailableExecutor
from agent.execution.sandbox.contracts import SandboxExecutor, SandboxStatus
from main_agent.runtime_config import MainAgentRuntimeConfig
from durable_control.host.native_sandbox import ProbeContainment, native_probe_containment, NativeSandboxUnavailable

LOG = logging.getLogger(__name__)


def probe_sandbox_config(config: MainAgentRuntimeConfig, *,
                         factory: Callable[..., SandboxExecutor] = create_executor) -> MainAgentRuntimeConfig:
    """Probe once at host composition and freeze the result into Worker settings.

    No database is accessed. off never spawns a probe. A supplied immutable
    snapshot is retained, allowing explicit test composition without OS effects.
    """
    if config.sandbox_status is None:
        if os.name == "posix" and config.sandbox_mode == "auto" and factory is create_executor:
            status = probe_native_host()
        else:
            status = factory(mode=config.sandbox_mode, distro=config.wsl_distro).status()
        config = replace(config, sandbox_status=status)
    LOG.info('sandbox startup capabilities: %s', config.sandbox_status)
    return config


def executor_from_config(config: MainAgentRuntimeConfig) -> SandboxExecutor:
    """Reconstruct without probing, including in every Worker.

    Missing snapshots retain the restricted legacy tool path. An available
    snapshot never permits fallback after a later execution failure.
    """
    status = config.sandbox_status
    if config.sandbox_mode == 'off':
        return UnavailableExecutor('sandbox_disabled')
    if status is None or not status.available:
        return UnavailableExecutor(status.reason if status else 'host_capability_snapshot_missing')
    if status.backend not in {'wsl-bwrap', 'linux-bwrap'}:
        raise ValueError('unsupported sandbox snapshot backend')
    return create_executor(mode=config.sandbox_mode,
                           distro=config.wsl_distro, capability_snapshot=status,
                           platform='nt' if status.backend == 'wsl-bwrap' else 'posix')


def sandbox_status_from_wire(value: dict | None) -> SandboxStatus:
    """Decode the trusted host snapshot; absent old contexts remain restricted."""
    if value is None:
        return SandboxStatus('unavailable', False, 'host_capability_snapshot_missing')
    if type(value.get('available')) is not bool:
        raise ValueError('invalid sandbox capability snapshot')
    return SandboxStatus(str(value['backend']), value['available'], str(value['reason']),
                         tuple(value.get('checks', ())))


def probe_native_host() -> SandboxStatus:
    """Probe in a disposable worker leaf through the durable host cgroup platform.

    The application host stays outside the probe group. No Worker repeats this
    probe; real execution derives its own worker leaf's parent at call time.
    """
    try:
        with native_probe_containment() as probe:
            return _probe_native_launcher(probe)
    except (NativeSandboxUnavailable, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        return SandboxStatus('linux-bwrap', False, str(error))


def _probe_native_launcher(probe: ProbeContainment) -> SandboxStatus:
    launcher = Path(__file__).resolve().parents[1] / 'agent/execution/sandbox/launcher.py'
    with subprocess.Popen([sys.executable, str(launcher), '--stdin'], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            probe.assign(process.pid)
            payload = json.dumps(dict(probe=True, cgroup_root=str(probe.root))).encode()
            out, err = process.communicate(payload, timeout=55)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    value = json.loads(out)
    if process.returncode:
        raise OSError(err.decode('utf-8', 'replace')[-1000:])
    return SandboxStatus('linux-bwrap', bool(value['available']), value['reason'], tuple(value['checks']))
