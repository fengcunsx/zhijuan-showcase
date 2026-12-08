"""Closed, portable root-wrapper request validation; no OS effects."""
from __future__ import annotations

if __package__:
    from .contracts import SandboxRequest
    from .wire import decode_request
    from .policy import validate_request
else:
    from contracts import SandboxRequest
    from wire import decode_request
    from policy import validate_request

ROOT = "/sys/fs/cgroup/novelagi-sandbox"

HARD_LIMITS = {'default_timeout_ms': 60_000, 'max_timeout_ms': 60_000,
               'output_bytes': 200_000, 'memory_bytes': 4 * 1024**3,
               'pids': 1024, 'cpu_quota': 400_000, 'cpu_period': 1_000_000}


def validate_envelope(data: dict) -> tuple[SandboxRequest | None, int]:
    """Validate the closed host envelope before root effects.

    Raises:
        ValueError: Unknown fields, nonpositive/noninteger limits, invalid id,
            root target uid, or limits beyond the wrapper's hard ceiling.
    """
    if not isinstance(data, dict) or set(data) - {'request', 'probe', 'cgroup_root', 'target_uid'}:
        raise ValueError('unknown root wrapper fields')
    if data.get('cgroup_root', str(ROOT)) != str(ROOT):
        raise ValueError('WSL root wrapper uses only its fixed cgroup root')
    uid = data.get('target_uid', 1000)
    if type(uid) is not int or not 1 <= uid <= 2**31 - 1:
        raise ValueError('target_uid must identify a non-root user')
    if data.get('probe') is True:
        if 'request' in data:
            raise ValueError('probe must not contain a command')
        return None, uid
    if set(data) - {'request', 'cgroup_root', 'target_uid'}:
        raise ValueError('invalid execution envelope')
    request = decode_request(data['request'])
    validate_request(request)
    for field, ceiling in HARD_LIMITS.items():
        value = getattr(request.profile, field)
        if type(value) is not int or not 0 < value <= ceiling:
            raise ValueError(f'root wrapper hard limit: {field}')
    if request.profile.cpu_quota > 4 * request.profile.cpu_period:
        raise ValueError('root wrapper CPU ceiling is four cores')
    return request, uid
