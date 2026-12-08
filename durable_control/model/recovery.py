"""The one recovery decision, as a pure function over persisted values.

Core model section 13.4 requires a failed or lost execution to be checked against
its source, the trusted safety contract, the RecoveryPolicy, the budget and the
recovery window before a retry may be arranged. Before phase 5 that check was
split in two — the Engine's ``may_arrange_retry`` and ``seal_attempt``'s own
precondition — and both read only ``failure_action``, because neither signature
had room for the seal reason, whether the execution ever started, or the Run's
contract (open design questions Q1, Q2, Q5).

This module is the fix, and the rule it enforces is structural: **every caller
decides recovery by building a** :class:`RecoveryInputs` **and calling**
:func:`decide_recovery`. The Engine does so to choose a follow-up;
``seal_attempt`` and ``reap_and_finalize`` do so inside their transactions to
refuse an arrangement the function would not make; ``claim_run`` does so once
more before spending budget. Three readers, one judgement. An architecture test
asserts that no other production module branches on the fields listed in
:data:`DECISION_INPUT_COLUMNS`.

Ruling (2026-09-23, user, precheck section A):

* A lost execution reads ``orphan_action``; a Handler-returned failure reads
  ``failure_action``; ``FORCED_CANCEL`` never retries.
* The retry-safety upper bound applies once T2 has been **persisted**
  (``started_at_us`` is set) and always to a Handler-returned failure. A loss
  before T2 is exempt from that one judgement only — policy, budget, backoff and
  the recovery window still apply (Q5.4).
* A lost execution the bound refuses, whose Adapter can have outside effects,
  ends as ``UNSAFE_EFFECT_UNRESOLVED`` and must leave a reconciliation behind.
* ``ADAPTER_REJECTED`` returns the Run to admission: no verdict, no retry (Q11).
* ``PREPARE_REFUSED`` ends the Run: FAILURE ``PREPARE_REFUSED``, no retry, no
  budget (AD04 as revised 2026-09-23).

Ruling (2026-09-24, user, Q23 design R16/R21/R23):

* A **Handler-returned** FAILURE that reports an uncertain effect never
  arranges a retry, whatever the contract or policy: the obligation it records
  blocks every recovery claim, and without a recovery deadline the arrangement
  would never expire. The input ``handler_reported_uncertain_effect`` means
  exactly that report; it is an input, never inferred from whether a seal
  records an obligation (the Engine builds its lost-execution obligation *from*
  this decision). A lost execution passes ``False`` and stays under the upper
  bound above; a cancellation never reaches this function.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, replace

from durable_control.errors import InvariantViolation
from durable_control.model.enums import (
    BackoffKind,
    CancellationCapability,
    EffectKind,
    FailureAction,
    OrphanAction,
    OutcomeKind,
    RetryReason,
    RetrySafety,
    SealReason,
    TerminalReason,
)
from durable_control.model.run import RecoveryPolicy
from durable_control.model.safety import SafetyContract

#: Seal reasons that mean "the execution was lost without an outcome".
EXECUTION_LOST: frozenset[SealReason] = frozenset(
    {
        SealReason.STARTUP_FAILED,
        SealReason.STARTUP_TIMEOUT,
        SealReason.WORKER_EXITED_WITHOUT_OUTCOME,
        SealReason.LEASE_EXPIRED,
        SealReason.CONTAINMENT_LOST,
    }
)

SYSTEM_LOSS_REASONS = EXECUTION_LOST | frozenset({SealReason.FORCED_CANCEL})


class DoubtKind(enum.StrEnum):
    """Independent facts left uncertain when a system loses an execution.

    Example:
        ``DoubtKind.EFFECT`` identifies an uncertain external write from a lost
        chapter-export execution; ``DoubtKind.REMOTE_STOP`` is tracked separately.
    """

    EFFECT = "EFFECT"
    REMOTE_STOP = "REMOTE_STOP"


def lost_execution_doubts(
    contract: SafetyContract, *, seal_reason: SealReason,
    attempt_started_at_us: int | None,
    verification_expected: bool = True,
) -> frozenset[DoubtKind]:
    """Return doubts a post-T2 system loss must record.

        A failed startup before T2 cannot have reached an external Adapter.
        VERIFY_FIRST delegates effect verification to the replacement execution;
        cancellation callers disable that delegation because no retry will run.

    Args:
        contract: Frozen Adapter contract from the Run row; the Q5.4 upper-bound
            test uses ``UNSAFE`` with an unconfirmable outside effect and
            best-effort cancellation.
        seal_reason: System seal reason; for example ``LEASE_EXPIRED`` when the
            export Worker disappears without a result.
        attempt_started_at_us: Persisted T2 timestamp, or ``None`` if the
            Handler gate never committed.
        verification_expected: Whether VERIFY_FIRST may delegate its effect
            check to recovery. Cancellation seals pass False and retain debts.

    Returns:
        Frozen set of debts owed by the loss: ``EFFECT`` for a possible outside
        effect and ``REMOTE_STOP`` when the Adapter's cancellation capability
        requires confirmation. A pre-T2 failure returns an empty set.

    Example:
        With the Q5.4 ``UNSAFE`` contract, ``LEASE_EXPIRED`` and a committed T2
        timestamp, the result contains both ``DoubtKind.EFFECT`` and
        ``DoubtKind.REMOTE_STOP``; passing ``attempt_started_at_us=None`` returns
        an empty set because the Handler never started.
    """
    if seal_reason not in SYSTEM_LOSS_REASONS or attempt_started_at_us is None:
        return frozenset()
    doubts: set[DoubtKind] = set()
    if contract.effect_kind is not EffectKind.NONE and not (
        verification_expected and contract.retry_safety is RetrySafety.VERIFY_FIRST
        and seal_reason in EXECUTION_LOST
    ):
        doubts.add(DoubtKind.EFFECT)
    if contract.cancellation in {
        CancellationCapability.REMOTE_CONFIRMABLE, CancellationCapability.BEST_EFFORT,
    }:
        doubts.add(DoubtKind.REMOTE_STOP)
    return frozenset(doubts)

#: The remote-stop window a Run gets when no application policy chose one (Q24
#: S10's initial 30 s): the Worker's own child-creation path and the test
#: scenario use it for a ``REMOTE_CONFIRMABLE`` binding. The production
#: composition root sets its windows in ``main_agent.durable_v2.policies``.
DEFAULT_REMOTE_STOP_WINDOW_US = 30_000_000


def remote_stop_window_for(contract: SafetyContract, window_us: int) -> int | None:
    """Return the window a Run with this contract must carry.

    Args:
        contract: Trusted capability snapshot for the registered Adapter.
        window_us: Configured positive confirmation interval in microseconds.

    Returns:
        The configured window for ``REMOTE_CONFIRMABLE``; otherwise ``None``
        (``create_run`` refuses any other combination, Q24 S5).

    Example:
        A chapter-export Adapter with ``REMOTE_CONFIRMABLE`` receives the
        configured ``30_000_000``-microsecond window; a local-only binding gets
        ``None``.
    """
    if contract.cancellation is CancellationCapability.REMOTE_CONFIRMABLE:
        return window_us
    return None


#: Persisted columns the design names as inputs to the recovery decision.
#:
#: The Q2 architecture test reads this list and asserts that each column is
#: mapped by ``persistence/rows.py`` and that the model field it maps to has a
#: production reader. Adding a decision input without adding it here, or adding
#: it here without a reader, fails that test.
DECISION_INPUT_COLUMNS: dict[str, tuple[str, str]] = {
    # column: (row-mapped model attribute path, table)
    "failure_action": ("policy.failure_action", "durable_runs"),
    "orphan_action": ("policy.orphan_action", "durable_runs"),
    "max_retries": ("policy.max_retries", "durable_runs"),
    "recovery_deadline_at_us": ("policy.recovery_deadline_at_us", "durable_runs"),
    "retry_budget_used": ("retry_budget_used", "durable_runs"),
    "cap_retry_safety": ("contract.retry_safety", "durable_runs"),
    "cap_effect_kind": ("contract.effect_kind", "durable_runs"),
    "cap_cancellation": ("contract.cancellation", "durable_runs"),
    "cap_reconciliation": ("contract.reconciliation", "durable_runs"),
    "cap_checkpoint": ("contract.checkpoint", "durable_runs"),
    "capability_digest": ("capability_digest", "durable_runs"),
    "seal_reason": ("seal_reason", "durable_attempts"),
    "outcome_kind": ("outcome_kind", "durable_attempts"),
    "started_at_us": ("started_at_us", "durable_attempts"),
    # A claim rebuilds the Handler's report from the source Attempt's obligation.
    "reason_code": ("handler_reported_uncertain_effect", "durable_reconciliations"),
}


class RefusalReason(enum.StrEnum):
    """Why a retry is not permitted, in the order the checks are made.

    Example:
        ``RefusalReason.SAFETY_BOUND`` reports that a lost chapter export cannot
        be retried after T2 because the Adapter contract is not replay-safe.
    """

    NOT_A_FAILURE = "NOT_A_FAILURE"
    HANDLER_REPORTED_UNCERTAIN_EFFECT = "HANDLER_REPORTED_UNCERTAIN_EFFECT"
    SAFETY_BOUND = "SAFETY_BOUND"
    POLICY_ENDS = "POLICY_ENDS"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    NO_CLAIM_WINDOW = "NO_CLAIM_WINDOW"
    PREPARE_REFUSED = "PREPARE_REFUSED"


@dataclass(frozen=True, slots=True)
class RecoveryInputs:
    """Everything the recovery decision reads, and nothing else.

        Every field must come from persisted state read in the caller's own
        transaction (or, for the Engine, from the same rows the command will
        re-read). Nothing here may be derived from memory, IPC or a volatile signal:
        whether the Handler gate was *delivered* is deliberately not an input.

    Attributes:
        policy: Persisted actions, retry budget, deadline and backoff for this Run.
        contract: Immutable Adapter safety snapshot persisted with the Run.
        retry_budget_used: Recovery retries already spent, excluding the initial
            execution and ordinary continuation.
        outcome_kind: Worker outcome being sealed; recovery decisions act only on
            a FAILURE.
        seal_reason: Handler return or system-loss reason recorded on the Attempt.
        handler_reported_uncertain_effect: True only when the Handler's returned
            FAILURE reported an uncertain effect (or a claim rebuilt that fact
            from the source Attempt's ``UNSAFE_EFFECT_UNKNOWN`` obligation).
            Only defined for a Handler-returned FAILURE.
        attempt_started_at_us: When T2 was persisted, or ``None`` if never.
        not_before_at_us: Earliest claim instant of a proposed arrangement, or
            ``None`` when no arrangement is being proposed — the caller only
            wants to know whether the seal must leave a reconciliation behind,
            and the recovery window is then not judged.

    Example:
        The Q5.4 test builds a persisted case with ``retry_budget_used=0``,
        ``outcome_kind=FAILURE``, ``seal_reason=LEASE_EXPIRED`` and
        ``attempt_started_at_us=None``. Replacing that timestamp with ``1`` is
        the exact boundary that turns an otherwise allowed retry into a safety
        refusal for ``UNSAFE``.
    """

    policy: RecoveryPolicy
    contract: SafetyContract
    retry_budget_used: int
    outcome_kind: OutcomeKind
    seal_reason: SealReason
    handler_reported_uncertain_effect: bool
    attempt_started_at_us: int | None
    not_before_at_us: int | None

    def __post_init__(self) -> None:
        """Reject a Handler report on a seal no Handler returned.

        Raises:
            InvariantViolation: If ``handler_reported_uncertain_effect`` is set
            on anything but a Handler-returned FAILURE — a caller inferring
            the report from a system seal's obligation.

        Returns:
            ``None`` after validating that the uncertain-effect report belongs
            to a Handler-returned failure.

        Example:
            A ``HANDLER_RETURNED`` FAILURE may set
            ``handler_reported_uncertain_effect=True``; a ``LEASE_EXPIRED``
            system seal with that flag raises ``InvariantViolation``.
        """
        if self.handler_reported_uncertain_effect and (
            self.outcome_kind is not OutcomeKind.FAILURE
            or self.seal_reason is not SealReason.HANDLER_RETURNED
        ):
            raise InvariantViolation(
                "a Handler-reported uncertain effect is only defined for a "
                f"Handler-returned FAILURE, not {self.outcome_kind}/{self.seal_reason}"
            )


@dataclass(frozen=True, slots=True)
class RetryPermitted:
    """A retry arrangement may be recorded.

    Attributes:
        reason: Persisted source reason the retry arrangement will cite, such as
            ``RetryReason.LEASE_EXPIRED`` after the export Worker is lost.
        verification_required: True for post-T2 VERIFY_FIRST loss; the Adapter
            must inspect saved progress/effects before producing any new effect.

    Example:
        In the Q5.4 pre-T2 lost-execution case, the permitted decision cites
        ``RetryReason.LEASE_EXPIRED`` so the arrangement points back to the
        persisted loss fact.
    """

    reason: RetryReason
    verification_required: bool = False


@dataclass(frozen=True, slots=True)
class RetryRefused:
    """No retry; the Run must end, and possibly leave a reconciliation behind.

    Attributes:
        refusal: First failed recovery check in the specified order.
        terminal_reason: Failure terminal reason associated with the refusal.
        requires_reconciliation: Whether the seal transaction must atomically
            record an uncertain-effect obligation; ``True`` for a post-T2 lost
            execution under an UNSAFE contract.

    Example:
        For a post-T2 ``LEASE_EXPIRED`` loss under ``UNSAFE``, the decision is
        ``RetryRefused(SAFETY_BOUND, UNSAFE_EFFECT_UNRESOLVED,
        requires_reconciliation=True)``. The transaction that seals the Attempt
        must persist that reconciliation atomically with the Run's failure.
    """

    refusal: RefusalReason
    terminal_reason: TerminalReason
    requires_reconciliation: bool = False


@dataclass(frozen=True, slots=True)
class ReturnToAdmission:
    """No verdict and no retry: release the position and go back to READY.

        Only an ``ADAPTER_REJECTED`` seal produces this.

    Example:
        An ``ADAPTER_REJECTED`` seal returns to admission with no verdict and no
        retry arrangement; the next cycle may claim the chapter Run again.
    """


RecoveryDecision = RetryPermitted | RetryRefused | ReturnToAdmission


def decide_recovery(inputs: RecoveryInputs) -> RecoveryDecision:
    """Decide what a sealed execution permits, from persisted values alone.

        The checks run in a fixed order: source (is this a failure at all), then the
        trusted upper bound, then the policy, the budget and the window. The order
        matters only for which refusal is reported and which terminal reason the
        verdict carries; any refusal forbids the retry.

    Args:
        inputs: Persisted decision facts read for this sealed Attempt, such as
            ``base`` in the Q5.4 test for a pre-T2 lease expiry.

    Returns:
        :class:`ReturnToAdmission` for an Adapter rejection,
        :class:`RetryPermitted` when every check passes, otherwise
        :class:`RetryRefused` naming the first check that failed.

    Example:
        In the Q5.4 test, ``decide_recovery(base)`` returns ``RetryPermitted``
        for a ``LEASE_EXPIRED`` loss with no persisted T2; replacing the input
        with ``started`` (T2 timestamp ``1``) returns ``RetryRefused`` and
        requires a reconciliation under ``UNSAFE``.
    """
    if inputs.seal_reason is SealReason.ADAPTER_REJECTED:
        return ReturnToAdmission()
    if inputs.seal_reason is SealReason.PREPARE_REFUSED:
        return RetryRefused(RefusalReason.PREPARE_REFUSED, TerminalReason.PREPARE_REFUSED)
    if not _is_retryable_source(inputs):
        return RetryRefused(RefusalReason.NOT_A_FAILURE, TerminalReason.HANDLER_FAILURE)
    if inputs.handler_reported_uncertain_effect:
        return RetryRefused(
            RefusalReason.HANDLER_REPORTED_UNCERTAIN_EFFECT,
            TerminalReason.HANDLER_FAILURE,
            requires_reconciliation=True,
        )
    lost = inputs.seal_reason in EXECUTION_LOST
    ended_by = TerminalReason.RECOVERY_EXHAUSTED if lost else TerminalReason.HANDLER_FAILURE
    verify = lost and inputs.contract.retry_safety is RetrySafety.VERIFY_FIRST
    if _bound_applies(inputs, lost=lost) and inputs.contract.retry_safety is not RetrySafety.SAFE_REPLAY and not verify:
        return _refused_by_bound(inputs, lost=lost, ended_by=ended_by)
    if not _policy_permits(inputs.policy, lost=lost):
        return _verification_fallback(inputs, RefusalReason.POLICY_ENDS, ended_by)
    if inputs.retry_budget_used >= inputs.policy.max_retries:
        return _verification_fallback(inputs, RefusalReason.BUDGET_EXHAUSTED, TerminalReason.RECOVERY_EXHAUSTED)
    deadline = inputs.policy.recovery_deadline_at_us
    not_before = inputs.not_before_at_us
    if deadline is not None and not_before is not None and not_before >= deadline:
        return _verification_fallback(inputs, RefusalReason.NO_CLAIM_WINDOW, TerminalReason.RECOVERY_EXHAUSTED)
    return RetryPermitted(reason=retry_reason_of(inputs.seal_reason),
                          verification_required=verify and inputs.attempt_started_at_us is not None)


def _verification_fallback(inputs: RecoveryInputs, reason: RefusalReason, terminal: TerminalReason) -> RetryRefused:
    """Keep Run-level effect accounting when no verification retry can be admitted."""
    uncertain = (inputs.contract.retry_safety is RetrySafety.VERIFY_FIRST
                 and inputs.seal_reason in EXECUTION_LOST
                 and inputs.attempt_started_at_us is not None
                 and inputs.contract.effect_kind is not EffectKind.NONE)
    return RetryRefused(reason, terminal, requires_reconciliation=uncertain)


def retry_reason_of(seal_reason: SealReason) -> RetryReason:
    """Return the retry reason an arrangement for this seal must cite.

    Args:
        seal_reason: Attempt seal reason being recovered, such as
            ``WORKER_EXITED_WITHOUT_OUTCOME`` after a lost chapter export.

    Returns:
        ``HANDLER_FAILURE`` for a returned failure, otherwise the matching
        lost-execution reason.

    Raises:
        ValueError: For a seal reason that can never be retried.

    Example:
        ``retry_reason_of(SealReason.LEASE_EXPIRED)`` returns
        ``RetryReason.LEASE_EXPIRED``; ``HANDLER_RETURNED`` maps to
        ``HANDLER_FAILURE``.
    """
    if seal_reason is SealReason.HANDLER_RETURNED:
        return RetryReason.HANDLER_FAILURE
    if seal_reason not in EXECUTION_LOST:
        raise ValueError(f"{seal_reason} is never retried")
    return RetryReason(str(seal_reason))


def _is_retryable_source(inputs: RecoveryInputs) -> bool:
    """Report whether the sealed fact is a failure a retry could follow.

    Args:
        inputs: Persisted recovery inputs; the Q5.4 ``base`` case has a FAILURE
            caused by a lost Worker.

    Returns:
        ``True`` for a ``FAILURE`` outcome with a Handler-returned or
        lost-execution reason. A forced cancel, a success and a cancellation
        never retry.

    Example:
        ``_is_retryable_source(base)`` is ``True`` for the Q5.4 ``LEASE_EXPIRED``
        FAILURE; the same values with ``OutcomeKind.SUCCESS`` return ``False``.
    """
    if inputs.outcome_kind is not OutcomeKind.FAILURE:
        return False
    return (
        inputs.seal_reason is SealReason.HANDLER_RETURNED
        or inputs.seal_reason in EXECUTION_LOST
    )


def _bound_applies(inputs: RecoveryInputs, *, lost: bool) -> bool:
    """Report whether the retry-safety upper bound constrains this execution.

    Args:
        inputs: Persisted recovery facts for the sealed Attempt.
        lost: Whether the seal records execution loss rather than a Handler
            returned failure.

    Returns:
        ``True`` for a Handler-returned failure (the Handler ran, by definition),
        and for a lost execution whose T2 was persisted. A lost execution whose
        T2 never committed is exempt from this one judgement (Q5.4).

    Example:
        ``_bound_applies(started, lost=True)`` is ``True`` in Q5.4 because the
        Worker crossed T2; with ``base`` before T2 it is ``False``.
    """
    if not lost:
        return True
    return inputs.attempt_started_at_us is not None


def _refused_by_bound(
    inputs: RecoveryInputs, *, lost: bool, ended_by: TerminalReason
) -> RetryRefused:
    """Build the refusal for an execution the upper bound will not replay.

    Args:
        inputs: Persisted recovery facts, including the Adapter safety contract.
        lost: Whether this refusal follows a lost execution.
        ended_by: Ordinary terminal reason to use when no outside-effect doubt
            requires ``UNSAFE_EFFECT_UNRESOLVED``.

    Returns:
        A refusal. A lost execution whose Adapter can have outside effects ends
        as ``UNSAFE_EFFECT_UNRESOLVED`` and requires a reconciliation: nobody
        knows whether the effect happened. A returned failure carries whatever
        reconciliation its Adapter reported, so none is required here.

    Example:
        ``_refused_by_bound(started, lost=True,
        ended_by=TerminalReason.RECOVERY_EXHAUSTED)`` returns a refusal with
        ``terminal_reason=UNSAFE_EFFECT_UNRESOLVED`` and
        ``requires_reconciliation=True`` for Q5.4's ``UNSAFE`` contract.
    """
    if DoubtKind.EFFECT in lost_execution_doubts(
        inputs.contract, seal_reason=inputs.seal_reason,
        attempt_started_at_us=inputs.attempt_started_at_us,
    ):
        return RetryRefused(
            RefusalReason.SAFETY_BOUND,
            TerminalReason.UNSAFE_EFFECT_UNRESOLVED,
            requires_reconciliation=True,
        )
    return RetryRefused(RefusalReason.SAFETY_BOUND, ended_by)


def _policy_permits(policy: RecoveryPolicy, *, lost: bool) -> bool:
    """Report whether the Run's policy permits a retry for this kind of failure.

    Args:
        policy: Persisted retry actions for the Run.
        lost: True for an execution loss, which consults ``orphan_action``;
            otherwise the decision consults ``failure_action``.

    Returns:
        ``orphan_action`` decides a lost execution; ``failure_action`` decides a
        Handler-returned failure.

    Example:
        ``_policy_permits(_orphan_retry_policy(), lost=True)`` returns ``True``;
        the same policy returns ``False`` for a Handler failure because its
        ``failure_action`` is ``END``.
    """
    if lost:
        return policy.orphan_action is OrphanAction.RETRY
    return policy.failure_action is FailureAction.RETRY


def retry_backoff_us(policy: RecoveryPolicy, retry_budget_used: int) -> int:
    """Return how long to wait before the next recovery claim may be taken.

    Args:
        policy: Immutable persisted policy selecting NONE, FIXED or EXPONENTIAL
            growth and its base and maximum delay.
        retry_budget_used: Number of retries already spent; the exponent uses
            this count so the next retry delay is based on the next ordinal.
            The delay grows with the consumed retry count rather than the number of failures, so a failure that consumed no retry does not increase the next delay.

    Returns:
        A non-negative delay in microseconds, never above ``backoff_max_us``.

    Example:
        ``retry_backoff_us(_orphan_retry_policy(), retry_budget_used=1)`` returns
        ``0`` because that test policy uses ``BackoffKind.NONE``; an exponential
        policy with a one-second base and one prior retry returns two seconds,
        capped by ``backoff_max_us``.
    """
    if policy.backoff_kind is BackoffKind.NONE:
        return 0
    if policy.backoff_kind is BackoffKind.FIXED:
        return min(policy.backoff_base_us, policy.backoff_max_us)
    grown = policy.backoff_base_us * (2**max(retry_budget_used, 0))
    return min(grown, policy.backoff_max_us)


def policy_exceeds_bound(policy: RecoveryPolicy, contract: SafetyContract) -> bool:
    """Report whether a policy asks for more than the Adapter's upper bound allows.

        A Handler-returned failure always happens after T2, so it is always under
        the bound: ``failure_action = RETRY`` with anything but ``SAFE_REPLAY`` can
        never be honoured and is refused at creation (ruling Q5.5). ``orphan_action
        = RETRY`` is not wider, because a loss before T2 may still retry and
        VERIFY_FIRST permits loss recovery with Adapter-side verification. It
        still does not authorize retrying an ordinary Handler-returned failure.

    Args:
        policy: Requested immutable retry policy.
        contract: Registered Adapter's trusted safety snapshot.

    Returns:
        ``True`` when the policy must be refused.

    Example:
        With ``UNSAFE`` (``RetrySafety.FORBID``), constructing a policy with
        ``failure_action=FailureAction.RETRY`` makes
        ``policy_exceeds_bound(policy, UNSAFE)`` return ``True``: every
        Handler-returned failure follows T2, which this contract forbids replaying.
    """
    return (
        policy.failure_action is FailureAction.RETRY
        and contract.retry_safety is not RetrySafety.SAFE_REPLAY
    )


def child_recovery_policy(
    contract: SafetyContract, *, remote_stop_window_us: int | None
) -> RecoveryPolicy:
    """Build the bounded retry policy used for every owned child Run.

    Args:
        contract: Trusted safety contract bound to the child Adapter.
        remote_stop_window_us: Registry-selected confirmation window for a
            remotely confirmable child, or ``None`` for local cancellation.

    Returns:
        A ``RecoveryPolicy`` matching the existing Worker child-admission
        defaults: two immediate retries, with Handler failure retry capped to
        ``END`` when the Adapter contract forbids it.

    Raises:
        InvariantViolation: Propagated by ``RecoveryPolicy`` when the supplied
            window or policy fields violate its model invariants.

    This helper is deliberately pure. Callers still obtain the exact binding and
    remote-stop window from the trusted registry before invoking it.
    """
    policy = RecoveryPolicy(
        version=1,
        failure_action=FailureAction.RETRY,
        orphan_action=OrphanAction.RETRY,
        max_retries=2,
        backoff_kind=BackoffKind.NONE,
        backoff_base_us=0,
        backoff_max_us=0,
        remote_stop_window_us=remote_stop_window_us,
    )
    if policy_exceeds_bound(policy, contract):
        policy = replace(policy, failure_action=FailureAction.END)
    return policy
