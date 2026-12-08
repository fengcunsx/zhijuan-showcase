"""The trusted Adapter registry: the only authority on safety contracts.

Core model 17.2: a Run is fixed to an exact ``(kind, adapter_id,
adapter_version)`` and a capability digest; the registry resolves exactly that,
verifies the digest, and never picks a "current default" for a RunKind. There is
deliberately no lookup by kind alone, so a default-version fallback is not
something a caller could reach for (AD02).

The registry is also where a declared capability must be *real*: a contract that
promises exact checkpoint resumption, confirmable remote cancellation or
reconciliation is refused unless the Adapter implements the matching optional
protocol (AD11). And it is where Q12 lands: an Adapter with outside effects must
name, by a pure function of its input, the target a lost execution may have
affected.

A Worker process rebuilds the registry from an importable ``"module:factory"``
entry rather than receiving pickled objects (precheck C.6): it resolves the
Run's binding independently and compares digests, so drift between the process
that claimed and the process that executes is detected, not inherited.
"""

from __future__ import annotations

import importlib
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from durable_control.adapters.contract import (
    CheckpointResumption,
    EffectReconciliation,
    ExecutionAdapter,
    RemoteStopControl,
)
from durable_control.model.enums import (
    CancellationCapability,
    CheckpointCapability,
    EffectKind,
    ReconciliationCapability,
    RetrySafety,
    RunKind,
)
from durable_control.model.run import Run
from durable_control.model.rejection import RejectionReason, RejectionScope, scope_of
from durable_control.model.safety import AdapterBinding, BindingRef, SafetyContract, capability_digest
from durable_control.ports import (
    CheckpointPublisher,
    ContextAppender,
    JournalPublisher,
    EffectTarget,
    RunIdentityEffectTargets,
)

from durable_control.ports import ApplicationLifecycle

#: Upper bound on transport-level retries any Adapter may register. A retry
#: inside one execution is part of that execution, never a Run recovery (AD15);
#: this cap keeps "finite" from meaning "arbitrarily large".
MAX_TRANSPORT_RETRIES = 5

EffectTargetFunction = Callable[[str], EffectTarget]


class RegistrationRefused(Exception):
    """Raised when a registration would make the registry unsound.

    Example:
        Registering the same ``(RunKind, adapter_id, adapter_version)`` twice
        raises this error before the host can admit a chapter Run.
    """


class AdapterUnavailable(Exception):
    """Raised when an exact binding cannot be resolved on this host.

Attributes:
    reason: Typed ``RejectionReason``. Missing registrations use
        ``BINDING_UNRESOLVED``; a registered triple with a different capability
        digest uses ``CAPABILITY_DIGEST_MISMATCH``. Both are binding-scoped and
        cause Worker verification to report ``ADAPTER_REJECTED``.

Args:
    detail: Diagnostic naming the unavailable binding or capability drift.
    reason: Typed refusal reason; defaults to ``BINDING_UNRESOLVED``.

Example:
    Resolving ``chapter-extractor@2`` when it is not registered raises
    ``AdapterUnavailable("chapter-extractor@2 is not registered")`` with
    ``reason == RejectionReason.BINDING_UNRESOLVED``.
    """

    def __init__(self, detail: str, *, reason: RejectionReason = RejectionReason.BINDING_UNRESOLVED) -> None:
        """Store the binding-resolution diagnostic and refusal reason.

        Args:
            detail: Diagnostic naming the unavailable Adapter binding or capability mismatch.
            reason: Typed classification of the refusal; defaults to ``BINDING_UNRESOLVED``.

        Returns:
            ``None``; the exception retains both values for the admission report.

        Example:
            When ``chapter-extractor@2`` is not registered, resolution raises ``AdapterUnavailable`` with the missing-binding detail and ``BINDING_UNRESOLVED`` reason.
        """
        super().__init__(detail)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class AdapterRegistration:
    """One Adapter version, as the registry holds it.

    Attributes:
        adapter: Adapter implementation registered for one exact kind, id and
            version; its declared contract is covered by the binding digest.
        effect_target: Pure resolver from Run input JSON to the outside target
            a lost execution may have affected; required for effectful contracts.
        context_appender: Optional application context port for Agent notification
            consumption.
        checkpoint_publisher: Optional continuation port joined to the
            suspension transaction.
        journal_publisher: Optional application journal participant. A Worker
            exposes batch writes only under its current RUNNING fence.

    Example:
        A chapter extractor registers its Adapter and effect target while
        leaving the Agent-only context and checkpoint ports unset.
    """

    adapter: ExecutionAdapter[Any, Any]
    effect_target: EffectTargetFunction | None = None
    context_appender: ContextAppender | None = None
    checkpoint_publisher: CheckpointPublisher | None = None
    journal_publisher: JournalPublisher | None = None

    @property
    def ref(self) -> BindingRef:
        """Return the exact binding reference this registration answers to.

        Returns:
            ``BindingRef`` containing the Adapter kind, id, version and digest
            of its declared safety contract.

        Example:
            A registration for ``MEMORY_EXTRACT / chapter-extractor / 2``
            exposes that exact version and its capability digest through
            ``registration.ref``.
        """
        adapter = self.adapter
        return BindingRef(
            kind=adapter.kind,
            adapter_id=adapter.adapter_id,
            adapter_version=adapter.adapter_version,
            capability_digest=capability_digest(
                adapter.kind, adapter.adapter_id, adapter.adapter_version, adapter.contract
            ),
        )


class TrustedRegistry:
    """Exact-binding resolution, capability verification and host rejections.

        Construction validates every registration and fails on the first unsound
        one; a registry that exists is sound. Resolution is by exact key only.

        The host rejection set is the one mutable part: when a Worker refuses a
        binding the parent resolved (``ADAPTER_REJECTED``), the supervisor records
        it so P5 stops re-admitting that binding here (ruling Q11 livelock guard).
        It only ever makes the host do less, and it is not persisted.

    Args:
        registrations: Adapter versions to validate and index by exact kind, id
            and version.
        remote_stop_windows: Positive stop-confirmation windows in microseconds
            keyed by confirmable Run kind.

    Example:
        Registering chapter-extractor@2 allows Runs bound to that exact version;
        chapter-extractor@3 remains unavailable until registered separately.
    """

    __slots__ = ("_by_key", "_rejected", "_lock", "_remote_stop_windows")

    def __init__(
        self, registrations: Iterable[AdapterRegistration],
        *, remote_stop_windows: Mapping[RunKind, int] | None = None,
    ) -> None:
        """Validate and index trusted Adapter registrations.

Args:
    registrations: Adapter versions this host may resolve, each with a unique exact ``(kind, id, version)`` key.
    remote_stop_windows: Optional positive confirmation windows in microseconds, keyed by Run kind for remote-confirmable child Runs.

Raises:
    RegistrationRefused: If an identity is empty or duplicated, a declared capability lacks its protocol, retries are outside the allowed range or unsafe, an effectful Adapter lacks its target resolver, or a configured remote-stop window is invalid.

Returns:
    ``None``; successful construction stores the validated exact-key index and host-local rejection set.

Example:
    Registering ``chapter-extractor@2`` lets a ``MEMORY_EXTRACT`` Run bind to that exact version; registering the same triple twice raises ``RegistrationRefused`` before the registry is usable."""
        by_key: dict[tuple[RunKind, str, str], AdapterRegistration] = {}
        for registration in registrations:
            _validate(registration)
            ref = registration.ref
            key = (ref.kind, ref.adapter_id, ref.adapter_version)
            if key in by_key:
                raise RegistrationRefused(f"{key} is registered twice")
            by_key[key] = registration
        self._by_key: Mapping[tuple[RunKind, str, str], AdapterRegistration] = by_key
        self._rejected: set[BindingRef] = set()
        self._lock = threading.Lock()
        self._remote_stop_windows = dict(remote_stop_windows or {})

    def lifecycle_participants(self) -> tuple[ApplicationLifecycle, ...]:
        """Enumerate distinct observers from already validated registrations.

        Returns:
            Publishers exposing the lifecycle port, deduplicated by identity.
            Enumeration performs no SQL and opens no transaction; installation
            belongs to host/Worker assembly. No new rejection is raised here.
        """
        found = {}
        for registration in self._by_key.values():
            publisher = registration.journal_publisher
            if isinstance(publisher, ApplicationLifecycle):
                found[id(publisher)] = publisher
        return tuple(found.values())

    def remote_stop_window_for(self, kind: RunKind, contract: SafetyContract) -> int | None:
        """Return the application policy window for a remotely confirmable child Run.

Args:
    kind: Run category whose stop-confirmation policy is requested.
    contract: Bound safety contract; a configured window is required only when cancellation is ``REMOTE_CONFIRMABLE``.

Returns:
    Positive confirmation window in microseconds, or ``None`` when the contract does not promise remote stop confirmation.

Raises:
    RegistrationRefused: If ``kind`` has no positive configured window while the contract requires remote confirmation.

Example:
    With ``RunKind.TOOL`` configured for ``2_000_000`` microseconds, a remote-confirmable Tool returns ``2_000_000``; a cooperative Tool returns ``None`` without a mapping entry."""
        if contract.cancellation is not CancellationCapability.REMOTE_CONFIRMABLE:
            return None
        window = self._remote_stop_windows.get(kind)
        if window is None or window <= 0:
            raise RegistrationRefused(f"no remote-stop window is configured for {kind}")
        return window

    # -- creation side ----------------------------------------------------- #

    def bind(self, kind: RunKind, adapter_id: str, adapter_version: str) -> AdapterBinding:
        """Return the binding a new Run is created with for this exact Adapter version.

This is the production constructor of ``AdapterBinding``; lookup never falls
forward to another version.

Args:
    kind: Run category the Adapter handles.
    adapter_id: Registered Adapter identity.
    adapter_version: Exact registered version to bind.

Returns:
    ``AdapterBinding`` carrying the requested triple, registered safety contract,
    and capability digest to persist on the new Run.

Raises:
    AdapterUnavailable: If the exact ``(kind, adapter_id, adapter_version)``
        triple is not registered.

Example:
    ``registry.bind(RunKind.MEMORY_EXTRACT, "chapter-extractor", "2")`` creates
    a binding to version ``2``; a registration for version ``3`` does not
    satisfy that lookup.
        """
        registration = self._by_key.get((kind, adapter_id, adapter_version))
        if registration is None:
            raise AdapterUnavailable(f"{kind}/{adapter_id}@{adapter_version} is not registered")
        adapter = registration.adapter
        return AdapterBinding(
            kind=kind,
            adapter_id=adapter_id,
            adapter_version=adapter_version,
            contract=adapter.contract,
            digest=registration.ref.capability_digest,
        )

    # -- execution side ---------------------------------------------------- #

    def resolve(self, ref: BindingRef) -> AdapterRegistration:
        """Resolve a Run's fixed binding to its registered Adapter.

Args:
    ref: Persisted kind, Adapter ID/version, and capability digest fixed when
        the Run was created.

Returns:
    The matching ``AdapterRegistration`` after verifying its current contract
    digest equals the Run's saved digest.

Raises:
    AdapterUnavailable: If the exact triple is missing or its capability digest
        has drifted.

Example:
    Resolving the saved ``chapter-extractor@2`` reference for
    ``run-novel7-ch12`` returns that registration only while its digest matches;
    registering version ``3`` does not repair a missing version ``2``.
        """
        registration = self._by_key.get((ref.kind, ref.adapter_id, ref.adapter_version))
        if registration is None:
            raise AdapterUnavailable(
                f"{ref.kind}/{ref.adapter_id}@{ref.adapter_version} is not registered"
            )
        if registration.ref.capability_digest != ref.capability_digest:
            raise AdapterUnavailable(
                f"{ref.kind}/{ref.adapter_id}@{ref.adapter_version} is registered with "
                "a different capability digest",
                reason=RejectionReason.CAPABILITY_DIGEST_MISMATCH,
            )
        return registration

    def is_available(self, run: Run) -> bool:
        """Report whether this host may claim the Run (``AdapterAvailability``).

Args:
    run: READY Run whose persisted exact binding is checked for admission.

Returns:
    ``True`` when the binding resolves and has not been rejected by a Worker on
    this host; otherwise ``False``.

Example:
    ``registry.is_available(run)`` is true for a READY chapter Run bound to an
    available ``chapter-extractor@2``. After the Worker rejects that binding,
    the same host returns false for later Runs with that exact binding.
        """
        ref = binding_ref_of(run)
        with self._lock:
            if ref in self._rejected:
                return False
        try:
            self.resolve(ref)
        except AdapterUnavailable:
            return False
        return True

    def mark_rejected(self, ref: BindingRef) -> None:
        """Stop admitting one exact Adapter binding after Worker verification refused it.

Args:
    ref: Exact kind, Adapter ID/version, and capability digest refused by the
        Worker.

Returns:
    ``None``; later availability checks for this binding on this host return
    ``False``. The rejection is process-local and is not persisted.

Example:
    After the Worker finds a capability mismatch for
    ``run-novel7-ch12``, the host records ``binding_ref_of(run)`` here; P5 then
    skips later READY Runs with that exact binding on this host.
        """
        with self._lock:
            self._rejected.add(ref)

    def note_rejection(self, ref: BindingRef, reason: RejectionReason) -> bool:
        """Record a Worker's refusal; only a binding-scoped reason stops admission.

A Run-scoped input, authorization, checkpoint, or precondition refusal says
nothing about sibling Runs using the same binding (AD04 as revised).

Args:
    ref: Exact binding used by the refused execution.
    reason: Closed refusal reason classified by ``scope_of``.

Returns:
    ``True`` when the reason is binding-scoped and admission is closed for this
    binding on the host; ``False`` for a Run-scoped reason.

Example:
    A Worker reporting ``RejectionReason.BINDING_UNRESOLVED`` causes
    ``note_rejection(ref, RejectionReason.BINDING_UNRESOLVED)`` to return
    ``True``. ``INPUT_DIGEST_MISMATCH`` returns ``False`` so valid sibling Runs
    remain admissible.
        """
        if scope_of(reason) is not RejectionScope.BINDING:
            return False
        self.mark_rejected(ref)
        return True

    def target_of(self, run: Run) -> EffectTarget:
        """Return the target a lost execution of this Run may have affected.

Implements ``EffectTargets``. The registered resolver is pure over the Run's
immutable input; if the exact binding or resolver is unavailable, the registry
returns the persisted Run-identity fallback.

Args:
    run: Run whose execution may have been lost after an outside effect.

Returns:
    Registered resolver's ``EffectTarget``, or the Run-identity fallback.

Example:
    For an effectful chapter export bound to ``chapter-exporter@2``, the resolver
    maps the immutable input to the saved novel/chapter destination. If that
    binding cannot resolve on this host, ``target_of`` names the Run itself
    instead of guessing another export target.
        """
        try:
            registration = self.resolve(binding_ref_of(run))
        except AdapterUnavailable:
            return RunIdentityEffectTargets().target_of(run)
        if registration.effect_target is None:
            return RunIdentityEffectTargets().target_of(run)
        return registration.effect_target(run.input_json)

    def remote_stop_target_of(self, run: Run) -> EffectTarget:
        """Return the fixed Adapter's pure remote target or a persisted Run-identity fallback.

Args:
    run: Run whose immutable input identifies the possible remote work.

Returns:
    Target from the resolved ``RemoteStopControl`` implementation, or the
    persisted Run-identity target when the exact binding lacks that protocol or
    cannot resolve.

Example:
    If ``run-novel7-ch12`` is bound to a remote chapter exporter whose immutable
    input names provider ``writer-7`` and job ``export-ch12``, this returns that
    exact target without querying provider state or choosing another version.
        """
        try:
            registration = self.resolve(binding_ref_of(run))
        except AdapterUnavailable:
            return RunIdentityEffectTargets().remote_stop_target_of(run)
        control = registration.adapter
        if isinstance(control, RemoteStopControl):
            return control.remote_stop_target(run.input_json)
        return RunIdentityEffectTargets().remote_stop_target_of(run)

    def manifest(self) -> tuple[BindingRef, ...]:
        """Return every registered binding in stable order.

Returns:
    Tuple of ``BindingRef`` values sorted by Run kind, Adapter ID, and version.

Example:
    A registry with ``chapter-extractor@2`` and ``@3`` includes both exact
    references in version order, each with the digest of its registered safety
    contract.
        """
        return tuple(
            self._by_key[key].ref
            for key in sorted(self._by_key, key=lambda k: (str(k[0]), k[1], k[2]))
        )


def binding_ref_of(run: Run) -> BindingRef:
    """Return the exact binding reference fixed on a Run.

    Args:
        run: Persisted Run projection carrying its immutable Adapter binding.

    Returns:
        BindingRef with the Run kind, Adapter id, version and capability digest.

    Example:
        Reading ``run-chapter-12`` returns its persisted
        ``chapter-extractor@2`` identity and digest.
    """
    return BindingRef(
        kind=run.kind,
        adapter_id=run.adapter_id,
        adapter_version=run.adapter_version,
        capability_digest=run.capability_digest,
    )


def load_registry(entry: str, context: Mapping[str, Any]) -> TrustedRegistry:
    """Rebuild a trusted registry from an importable ``"module:factory"`` entry.

The factory runs during Worker bootstrap before T2. It may construct
process-local Adapters and dependencies, but must not start outside business
actions. The resulting registry validates registrations before Worker readiness.

Args:
    entry: Import path in ``"module:factory"`` form; its attribute must accept
        the supplied context.
    context: Non-secret application context decoded from the launch spec and
        passed as the factory's sole argument.

Returns:
    The factory's ``TrustedRegistry`` after its constructor validates
    registrations.

Raises:
    RegistrationRefused: If the entry is malformed, import or attribute
        resolution fails, or the factory returns a non-registry. Other factory
        exceptions propagate unchanged.

Example:
    The host test loads
    ``durable_control.test_p6_host:context_checking_registry`` with
    ``{"workspace":"w-1","permission_mode":"ask"}``; the factory returns
    its scripted registry for that exact launch context.
    """
    module_name, sep, attribute = entry.partition(":")
    if not sep or not module_name or not attribute:
        raise RegistrationRefused(f"registry entry {entry!r} is not 'module:factory'")
    try:
        factory = getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as error:
        raise RegistrationRefused(f"registry entry {entry!r} does not resolve: {error}") from error
    registry = factory(context)
    if not isinstance(registry, TrustedRegistry):
        raise RegistrationRefused(f"registry entry {entry!r} did not produce a TrustedRegistry")
    return registry


def _validate(registration: AdapterRegistration) -> None:
    """Refuse a registration that would make the trusted registry unsound.

Args:
    registration: Candidate Adapter plus optional effect-target, context-appender, and checkpoint-publisher ports.

Returns:
    ``None`` when identity, declared capabilities, retry policy, and effect-target requirements pass validation; the target resolver is checked for presence but not invoked.

Raises:
    RegistrationRefused: If an identity is empty, a capability is unimplemented, a retry limit is invalid or unsafe, or an effectful Adapter has no target resolver.

Example:
    An effectful chapter Adapter with no effect-target resolver is rejected during registry construction, before any Run is admitted."""
    adapter = registration.adapter
    contract = adapter.contract
    if not adapter.adapter_id or not adapter.adapter_version:
        raise RegistrationRefused("an adapter needs an id and a version")
    _require_declared_capabilities(adapter)
    limit = adapter.transport_retry_limit
    if limit < 0 or limit > MAX_TRANSPORT_RETRIES:
        raise RegistrationRefused(
            f"transport retry limit {limit} is outside [0, {MAX_TRANSPORT_RETRIES}]"
        )
    if limit > 0 and contract.retry_safety is not RetrySafety.SAFE_REPLAY:
        raise RegistrationRefused(
            "transport retries replay the effect; they need a safely replayable adapter"
        )
    if contract.effect_kind is not EffectKind.NONE and registration.effect_target is None:
        raise RegistrationRefused(
            f"{adapter.adapter_id} has outside effects and must name its effect target"
        )


def _require_declared_capabilities(adapter: ExecutionAdapter[Any, Any]) -> None:
    """Refuse a contract that declares a capability the Adapter lacks.

Args:
    adapter: Candidate Adapter whose optional runtime protocols are checked
        against its declared safety contract.

Returns:
    ``None`` when every declared checkpoint, remote-stop, and reconciliation
    capability has its matching protocol. Implementing an undeclared optional
    protocol is allowed.

Raises:
    RegistrationRefused: If a declared optional capability is missing.

Example:
    Declaring ``REMOTE_CONFIRMABLE`` without implementing
    ``RemoteStopControl`` raises ``RegistrationRefused`` during registry
    construction, before a Run can be admitted.
    """
    contract = adapter.contract
    required = (
        (
            contract.checkpoint is CheckpointCapability.EXACT_RESUME,
            CheckpointResumption,
            "exact checkpoint resumption",
        ),
        (
            contract.cancellation is CancellationCapability.REMOTE_CONFIRMABLE,
            RemoteStopControl,
            "confirmable remote cancellation",
        ),
        (
            contract.reconciliation is ReconciliationCapability.SUPPORTED,
            EffectReconciliation,
            "reconciliation",
        ),
    )
    for declared, protocol, name in required:
        if declared and not isinstance(adapter, protocol):
            raise RegistrationRefused(
                f"{adapter.adapter_id} declares {name} but does not implement it"
            )
