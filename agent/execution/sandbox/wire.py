"""Strict JSON boundary shared by the host and stdlib-only Linux launcher."""
from __future__ import annotations

import json
from dataclasses import asdict
from typing import BinaryIO

if __package__:
    from .contracts import ResultStatus, SandboxProfile, SandboxRequest, SandboxResult
else:
    from contracts import ResultStatus, SandboxProfile, SandboxRequest, SandboxResult

MAX_REQUEST_BYTES = 1024 * 1024


def read_request(stream: BinaryIO) -> dict:
    """Read one UTF-8 JSON object to EOF with a hard one-MiB allocation bound.

    Raises:
        ValueError: Input exceeds the byte cap, is not UTF-8 JSON, or is not an
            object. Receivers call this before creating cgroups or launching.
    """
    data = stream.read(MAX_REQUEST_BYTES + 1)
    if len(data) > MAX_REQUEST_BYTES:
        raise ValueError('sandbox request exceeds 1 MiB')
    value = json.loads(data.decode('utf-8'))
    if not isinstance(value, dict):
        raise ValueError('sandbox request must be a JSON object')
    return value


def encode_request(value: dict) -> bytes:
    """Encode a complete stdin envelope; enforce the same cap on the sender."""
    data = json.dumps(value, ensure_ascii=False).encode('utf-8')
    if len(data) > MAX_REQUEST_BYTES:
        raise ValueError('sandbox request exceeds 1 MiB')
    return data


def request_payload(request: SandboxRequest, cgroup_root: str) -> str:
    return json.dumps({"request": asdict(request), "cgroup_root": cgroup_root}, ensure_ascii=True)


def classify_result(*, ready: bool, timed_out: bool, oom: int, pids: int,
                    stopped: bool) -> ResultStatus:
    """Use fresh cgroup counters before timeout/exit evidence; never guess from stderr.

    OOM takes precedence over pids and timeout if several limits fired. A failed
    startup or parent stop is sandbox_error; a nonzero command exit after a
    successful startup is still completed, with its actual exit_code preserved.
    """
    if oom:
        return ResultStatus.OOM_KILLED
    if pids:
        return ResultStatus.PIDS_EXHAUSTED
    if timed_out:
        return ResultStatus.TIMED_OUT
    if stopped or not ready:
        return ResultStatus.SANDBOX_ERROR
    return ResultStatus.COMPLETED


def decode_request(data: dict) -> SandboxRequest:
    values = dict(data)
    values["profile"] = SandboxProfile(**values["profile"])
    values["argv"] = tuple(values["argv"])
    values["env"] = tuple(tuple(pair) for pair in values.get("env", ()))
    return SandboxRequest(**values)


def parse_result(data: bytes, output_bytes: int) -> SandboxResult:
    """Reject malformed launcher responses and enforce the host's output budget.

    Raises:
        ValueError: The launcher did not return exactly one valid result object.
    """
    try:
        value = json.loads(data.decode("utf-8"))
        status = ResultStatus(value["status"])
        code = value["exit_code"]
        if code is not None and type(code) is not int:
            raise ValueError("invalid exit code")
        if (not isinstance(value["stdout"], str) or not isinstance(value["stderr"], str)
                or type(value["truncated"]) is not bool or not isinstance(value.get("reason", ""), str)):
            raise ValueError("invalid output fields")
        out = value["stdout"].encode("utf-8")
        err = value["stderr"].encode("utf-8")
        removed = value.get('removed_entries', [])
        if not isinstance(removed, list) or any(not isinstance(p, str) or not p or
                p.startswith('/') or '..' in p.split('/') or '\x00' in p for p in removed):
            raise ValueError('invalid removed entry paths')
        return SandboxResult(status, code, out[:output_bytes].decode("utf-8", "ignore"),
                             err[:output_bytes].decode("utf-8", "ignore"),
                             value["truncated"] or len(out) > output_bytes or len(err) > output_bytes,
                             value.get("reason", "")[:2000], tuple(removed))
    except (KeyError, TypeError, UnicodeError, ValueError) as error:
        raise ValueError("invalid sandbox launcher response") from error
