"""Deterministic identities the application gives its v2 Runs.

A Run created twice for the same purpose must get the same id, so that creation
is idempotent (the command replays an identical request). The id is therefore a
digest of what the Run is for — its step key and its input — never a random
value.

Every id here starts with :data:`RUN_ID_PREFIX`, which the legacy durable
runtime never produced. A workspace retired from the legacy runtime keeps its
session history, including legacy run ids in ``agent_run_checkpoints``,
``runtime_suspensions`` and the session events; a v2 Run can never collide with
any of them (phase-6 pre-check A.2).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from durable_control.model.enums import RunKind
from durable_control.model.evidence import canonical_json, digest_of

#: Prefix of every application-derived v2 Run id.
RUN_ID_PREFIX = "v2r_"


def derive_run_id(kind: RunKind, step_key: str, run_input: Mapping[str, Any]) -> str:
    """Return the deterministic id of a Run.

    Args:
        kind: Durable work kind, such as ``RunKind.AGENT`` for a MainAgent turn.
        step_key: Stable purpose key; for an outline turn it can be
            ``"main:session-novel-17:turn-outline-50:1"``.
        run_input: Canonical input payload whose contents distinguish this Run,
            e.g. the session and accepted user-turn IDs for that outline turn.

    Returns:
        Deterministic string ``"v2r_"`` followed by the first 32 hexadecimal
        characters of the canonical identity digest. Repeating the same kind,
        step key, and input returns the same ID.

    Example:
        Creating the same MainAgent outline Run again with the same step key
        and input reproduces its ``v2r_`` ID, so the host can treat the create
        request as an idempotent replay.
    """
    digest = digest_of(
        canonical_json({"kind": str(kind), "step": step_key, "input": dict(run_input)})
    )
    return RUN_ID_PREFIX + digest[:32]


def derive_ref(namespace: str, *parts: str) -> str:
    """Return a deterministic reference, e.g. an invocation or request id.

    Args:
        namespace: Reference family prefix, such as ``"invocation"`` or
            ``"service-request"``.
        *parts: Ordered identity components, e.g. session, turn, and attempt
            IDs for an Agent invocation.

    Returns:
        Stable ``"<namespace>:<32 lowercase hex digits>"`` reference. The same
        namespace and ordered parts produce the same value.

    Example:
        ``derive_ref("invocation", "session-novel-17", "turn-outline-50")``
        returns the same invocation reference every time those ordered IDs are
        supplied.
    """
    return f"{namespace}:" + digest_of(canonical_json({"parts": list(parts)}))[:32]


__all__ = ["RUN_ID_PREFIX", "derive_ref", "derive_run_id"]
