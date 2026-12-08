"""The RecoveryPolicy the application asks for when it creates each kind of Run.

The trusted contract of each Adapter (``contracts.py``) is the upper bound; the
policy may only be narrower (ruling Q5.5, enforced by ``create_run``). What the
legacy runtime chose per call from an ``EffectClass`` is gone (schema design
section 20): a Run's recovery follows from its binding alone.

======== ============== ============= ===========================================
Kind     failure_action orphan_action Why
======== ============== ============= ===========================================
Agents   END            RETRY         v2 delegates post-T2 loss to journal
                                      verification; v1 still forbids post-T2
                                      replay and retains Run-level fallback
TOOL     END            RETRY         same; a Tool effect is never replayed
                                      after T2
SERVICE  RETRY          RETRY         canonical services deduplicate on their
                                      idempotency key: replay is safe
======== ============== ============= ===========================================
"""

from __future__ import annotations

from durable_control.model.enums import (
    BackoffKind,
    CancellationCapability,
    FailureAction,
    OrphanAction,
    RunKind,
)
from durable_control.model.run import RecoveryPolicy
from durable_control.model.safety import SafetyContract

#: Retries the Engine may spend on one Run before giving up.
MAX_RETRIES = 2
#: Base and cap of the retry backoff.
BACKOFF_BASE_US = 1_000_000
BACKOFF_MAX_US = 30_000_000
#: How long a confirmable remote stop may stay unconfirmed before its Run ends
#: FAILURE / REMOTE_STOP_UNCONFIRMED (Q24 S10: initial value, to be tuned from
#: measurement). Frozen on each Run at creation; only a Run whose bound contract
#: is REMOTE_CONFIRMABLE carries it.
REMOTE_STOP_WINDOW_US: dict[RunKind, int] = {RunKind.SERVICE: 30_000_000}


def recovery_policy(kind: RunKind, contract: SafetyContract) -> RecoveryPolicy:
    """Return the policy the application requests for a kind of Run.

    Args:
        kind: Run kind being created, such as ``RunKind.SERVICE`` for a
            canonical chapter-export service.
        contract: Trusted safety contract of the registered Adapter. A
            service contract with remote-confirmable cancellation receives its
            configured stop window; other contracts receive none.

    Returns:
        ``RecoveryPolicy`` using the application's retry/backoff settings and
        the kind-specific retry action. It never widens the Adapter contract.

    Raises:
        ValueError: If ``contract`` is ``REMOTE_CONFIRMABLE`` and the kind has no
        configured window.

    Example:
        ``recovery_policy(RunKind.SERVICE, SERVICE_CONTRACT)`` chooses retry
        for a safely replayable canonical service Run.
    """
    failure = FailureAction.RETRY if kind is RunKind.SERVICE else FailureAction.END
    return RecoveryPolicy(
        version=1,
        failure_action=failure,
        orphan_action=OrphanAction.RETRY,
        max_retries=MAX_RETRIES,
        backoff_kind=BackoffKind.EXPONENTIAL,
        backoff_base_us=BACKOFF_BASE_US,
        backoff_max_us=BACKOFF_MAX_US,
        remote_stop_window_us=_remote_stop_window(kind, contract),
    )


def _remote_stop_window(kind: RunKind, contract: SafetyContract) -> int | None:
    """Return the window a Run of this kind and contract carries.

    Args:
        kind: Run kind with a configured remote-stop window, currently
            ``RunKind.SERVICE``.
        contract: Trusted bound Adapter contract whose cancellation capability
            determines whether the window applies.

    Returns:
        Configured stop-window duration in microseconds for a
        ``REMOTE_CONFIRMABLE`` contract, or ``None`` for other capabilities.

    Raises:
        ValueError: If a ``REMOTE_CONFIRMABLE`` Adapter is bound for a kind that
        has no configured window — refused here rather than guessed.

    Example:
        A non-remote-confirmable Agent contract returns ``None``; the configured
        remote-confirmable service contract returns ``30_000_000``.
    """
    if contract.cancellation is not CancellationCapability.REMOTE_CONFIRMABLE:
        return None
    window = REMOTE_STOP_WINDOW_US.get(kind)
    if window is None:
        raise ValueError(f"no remote-stop window is configured for {kind}")
    return window


__all__ = ["MAX_RETRIES", "REMOTE_STOP_WINDOW_US", "recovery_policy"]
