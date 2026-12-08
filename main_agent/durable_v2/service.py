"""The SERVICE Execution Adapter: one accepted canonical-service request per Run.

Return mapping (``normalize``; AD01):

=============================== ===============================================
Native result                   Outcome
=============================== ===============================================
``ServiceCompleted(payload)``   ``Succeeded`` with the durable service payload
``ServiceCancelled()``          ``Cancelled``
anything else                   ``UnknownNativeResult``
the router raises               not normalized: system seal FAILURE
                                (``WORKER_EXITED_WITHOUT_OUTCOME``) — the router
                                has no typed failure return
=============================== ===============================================

``prepare`` re-proves exact acceptance from session state (a read, before T2)
and that ``authorization_ref`` is the accepted request's digest (AD07). A Task
that left VERIFYING, a changed candidate or a mismatched digest never reaches
the router.

Optional capabilities are real protocols, never stubs (AD11): the base Adapter
answers reconciliation queries by idempotency key; :class:`ResumableServiceAdapter`
additionally validates an exact checkpoint; :class:`RemotelyCancellableServiceAdapter`
additionally asks the service to stop and reports a typed answer (AD13).
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from durable_control.adapters.contract import (
    AdapterPorts,
    AdapterRejected,
    Cancelled,
    EffectFinding,
    ExecutionContext,
    NormalizedOutcome,
    OutcomeBody,
    RemoteCancelResult,
    RemoteStopFinding,
    RemoteStopState,
    Succeeded,
    UnknownNativeResult,
)
from durable_control.model.rejection import RejectionReason
from durable_control.model.enums import (
    CancellationCapability,
    CheckpointCapability,
    ReconciliationResolutionKind,
    ReconciliationTargetKind,
    RunKind,
)
from durable_control.model.evidence import canonical_json, digest_of
from durable_control.model.safety import SafetyContract
from durable_control.ports import EffectTarget
from main_agent.durable_v2.contracts import (
    SERVICE_CONTRACT,
    SERVICE_ID,
    SERVICE_VERSION,
    service_authorization_ref,
)
from main_agent.handler_cores.service import (
    ServiceNotAccepted,
    ServiceRouter,
    execute_accepted_service,
    require_exact_acceptance,
)


class SessionStateReader(Protocol):
    """Reads a session's reduced state.

    ``ServiceAdapter.prepare`` reads ``session-novel7`` to re-check the exact
    acceptance of the chapter-export Task before the service Handler is called.

    Example:
        If the saved Task is no longer accepted at that session revision,
        ``prepare`` refuses it with ``PRECONDITION_NOT_MET``.
    """

    def load_state(self, session_id: str) -> Any:
        """Return the session state.

        Args:
            session_id: Session whose accepted Task is being revalidated.
                Shape: ``str``; for chapter 12, ``"session-novel7"``.

        Returns:
            Reduced session state used by ``require_exact_acceptance``; for
            the chapter-12 export this contains the canonical Task record.

        Example:
            Loading ``session-novel7`` lets the adapter confirm that the
            chapter-12 export Task still has the exact accepted digest before
            crossing T2.
        """
        ...


class ServiceEffectLookup(Protocol):
    """Looks a service effect up by its stable business identity.

    Reconciliation looks up the service's result using the same service ID and
    idempotency key that were fixed in the Run input; it never guesses from a
    request description.

    Example:
        A previously applied chapter export returns its stored payload;
        positive evidence that no result exists returns ``None``; inability to
        query raises and remains unknown.
    """

    def lookup(self, service_id: str, idempotency_key: str) -> Mapping[str, Any] | None:
        """Return the stored result of an applied request, or ``None``.

        Args:
            service_id: Stable service identity. Shape: ``str``; for example,
                ``"chapter-export"``.
            idempotency_key: Stable request identity supplied at acceptance.
                Shape: ``str``; for example,
                ``"session-novel7:task-export-ch12"``.

        Returns:
            Stored service payload mapping if applied, or ``None`` only when
            the service positively establishes that the request was not
            applied. It must raise when it cannot determine either state.

        Raises:
            Exception: When the service cannot say — which is not evidence.

        Example:
            Looking up ``("chapter-export", "session-novel7:task-export-ch12")``
            returns the stored chapter-12 export report if present; a timeout
            raises so reconciliation records no conclusion.
        """
        ...


class ServiceCanceller(Protocol):
    """Stop channel keyed by the service's durable idempotency key.

        Implementations must make ``cancel`` safe to repeat from a fresh process or
        host, including after the business request has completed or disappeared.
        Repetition produces at most one stop effect and never starts or replays the
        business request. ``query`` reads the same target without changing it.

    A stop request uses the exact chapter-export idempotency key. Repeating it
    after a lost Worker response does not create another export or another
    stop effect.

    Example:
        If cancellation of the chapter-12 export is confirmed, ``cancel``
        returns ``RemoteCancelResult.CONFIRMED``; if the provider cannot answer,
        it returns ``UNKNOWN`` and a later query remains necessary.
    """

    def cancel(self, service_id: str, idempotency_key: str) -> RemoteCancelResult:
        """Request a stop.

        Args:
            service_id: Stable service identity. Shape: ``str``; for example,
                ``"chapter-export"``.
            idempotency_key: Original request identity. Shape: ``str``; for
                chapter 12, ``"session-novel7:task-export-ch12"``.

        Returns:
            ``CONFIRMED``, ``REFUSED``, or ``UNKNOWN``; only ``CONFIRMED``
            records provider confirmation of the stop request.

        Example:
            Repeating ``cancel("chapter-export", "session-novel7:task-export-ch12")``
            returns the service's typed stop answer without replaying the
            chapter export request.
        """
        ...

    def query(self, service_id: str, idempotency_key: str) -> RemoteStopState:
        """Read the current stop state of the same business request.

        Args:
            service_id: Service identity used for the stop request. Shape:
                ``str``; for example, ``"chapter-export"``.
            idempotency_key: Same key used for the accepted request. Shape:
                ``str``; for example,
                ``"session-novel7:task-export-ch12"``.

        Returns:
            Current state of that exact remote request. ``STOPPED`` is the
            only state proving the work has ended.

        Example:
            Querying the chapter-12 export after cancellation returns
            ``RemoteStopState.STOPPED`` only when the provider confirms the
            matching idempotency key is no longer running.
        """
        ...


@dataclass(frozen=True, slots=True)
class PreparedService:
    """The immutable snapshot one service execution runs from.

    Attributes:
        value: Verified immutable input mapping. Shape: ``Mapping[str, Any]``;
            for the chapter-12 export it contains the service ID, idempotency
            key, accepted request digest, and export payload.

    Example:
        The Adapter passes this snapshot to ``execute_accepted_service`` only
        after the Task's exact acceptance and authorization are re-proved.

    Args:
        value: ``Mapping[str, Any]``; example: the accepted chapter-12 export
            request mapping with its original idempotency key.
    """

    value: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class ServiceCompleted:
    """The service applied the request.

    Attributes:
        payload: Service's successful response mapping. Shape:
            ``Mapping[str, Any]``; the export service may return the stored
            chapter path and export digest.

    Example:
        After the chapter export request is applied, ``execute`` wraps its
        response in this value and ``normalize`` publishes it as ``Succeeded``.

    Args:
        payload: ``Mapping[str, Any]``; example: successful export response
            containing the chapter-12 destination and digest.
    """

    payload: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class ServiceCancelled:
    """The Handler observed a stop request before calling the service.

    Example:
        If the Worker reports cancellation before the service call, the
        adapter returns ``ServiceCancelled`` and ``normalize`` emits
        ``Cancelled`` without invoking the export service.
    """


class ServiceAdapter:
    """Executes one exactly accepted canonical-service request.

    Attributes:
        contract: Safety capability snapshot registered for this version.
            Shape: ``SafetyContract``; default is ``SERVICE_CONTRACT``.

    Args:
        sessions: Reads session state to re-prove exact Task acceptance. Shape:
            ``SessionStateReader``.
        router: Routes an accepted request to its canonical service. Shape:
            ``ServiceRouter``.
        effects: Looks up applied requests during reconciliation. Shape:
            ``ServiceEffectLookup``.
        adapter_version: Registered service-adapter version. Shape: ``str``;
            default is the package's current ``SERVICE_VERSION``.
        contract: Optional narrower or differently resumable contract. Shape:
            ``SafetyContract | None``; ``None`` uses ``SERVICE_CONTRACT``.

    Example:
        The durable registry builds this adapter for an accepted canonical
        service request. A chapter-12 export is admitted only while its saved
        Task acceptance, request digest, and service authorization still match.
    """

    kind = RunKind.SERVICE
    adapter_id = SERVICE_ID
    adapter_version = SERVICE_VERSION
    contract: SafetyContract = SERVICE_CONTRACT
    transport_retry_limit = 0

    def __init__(
        self,
        sessions: SessionStateReader,
        router: ServiceRouter,
        effects: ServiceEffectLookup,
        *,
        adapter_version: str = SERVICE_VERSION,
        contract: SafetyContract | None = None,
    ) -> None:
        """Bind the Adapter to its business dependencies.

        Args:
            sessions: State reader used for exact-acceptance revalidation.
                Shape: ``SessionStateReader``.
            router: Canonical service router. Shape: ``ServiceRouter``; routes
                the chapter-export service ID to its handler.
            effects: Stable-identity effect lookup. Shape:
                ``ServiceEffectLookup``; keyed by service ID and idempotency
                key.
            adapter_version: Registered implementation version. Shape:
                ``str``; default: ``SERVICE_VERSION``.
            contract: Optional capability override. Shape:
                ``SafetyContract | None``; ``None`` preserves the standard
                service contract.

        Returns:
            ``None``; stores the ports and applies a contract override when
            supplied.

        Example:
            The production registry supplies its session reader, canonical
            service router, and idempotency-key effect lookup when registering
            the SERVICE adapter.
        """
        self._sessions = sessions
        self._router = router
        self._effects = effects
        self.adapter_version = adapter_version
        if contract is not None:
            self.contract = contract

    def prepare(self, context: ExecutionContext) -> PreparedService:
        """Re-prove exact acceptance and the authorization before T2.

        Args:
            context: Claimed Service Run basis. Shape: ``ExecutionContext``;
                for chapter 12 it fixes the accepted request JSON, digest,
                session ID, Task ID, and service authorization.

        Returns:
            ``PreparedService`` containing the verified request mapping that
            ``execute`` may route to the service.

        Raises:
            AdapterRejected: If the input or authorization does not match, or the
            Task is no longer exactly accepted.

        Example:
            A chapter-12 request whose digest, authorization, and current Task
            acceptance match returns ``PreparedService``. A changed accepted
            Task raises ``PRECONDITION_NOT_MET`` before the service call.
        """
        if digest_of(context.input_json) != context.input_digest:
            raise AdapterRejected(RejectionReason.INPUT_DIGEST_MISMATCH, "input does not match its digest")
        value = json.loads(context.input_json)
        if context.authorization_ref != service_authorization_ref(str(value.get("request_digest"))):
            raise AdapterRejected(RejectionReason.AUTHORIZATION_MISMATCH, "authorization does not match the accepted request")
        try:
            require_exact_acceptance(
                self._sessions.load_state(context.session_id), context.task_id or "", value
            )
        except ServiceNotAccepted as error:
            raise AdapterRejected(RejectionReason.PRECONDITION_NOT_MET, f"{error}") from error
        return PreparedService(value=value)

    async def execute(self, prepared: PreparedService, ports: AdapterPorts) -> Any:
        """Call the service once, unless a stop already arrived.

        Args:
            prepared: Snapshot returned by ``prepare``. Shape:
                ``PreparedService``; contains the exact accepted service input.
            ports: Restricted Worker capabilities. Shape: ``AdapterPorts``;
                ``execute`` reads its cancellation flag before routing.

        Returns:
            ``ServiceCancelled`` if cancellation was already requested;
            otherwise ``ServiceCompleted(payload)`` with the service response.

        Example:
            With no stop request, executing the prepared chapter export calls
            its canonical service once and wraps the returned destination and
            digest in ``ServiceCompleted``. If cancellation is already set,
            it returns ``ServiceCancelled`` without the call.
        """
        if ports.cancellation_requested():
            return ServiceCancelled()
        payload = await execute_accepted_service(self._router, prepared.value)
        return ServiceCompleted(payload)

    def normalize(self, native: Any) -> NormalizedOutcome:
        """Map a native service result (table in the module doc).

        Args:
            native: Result of the service handler. Shape: ``ServiceCompleted``
                or ``ServiceCancelled``; a completed export carries its payload.

        Returns:
            ``Succeeded`` with canonical service payload, or ``Cancelled`` if
            the service was not called because the Worker had requested stop.

        Raises:
            UnknownNativeResult: For anything outside the union.

        Example:
            Normalizing a chapter export response produces ``Succeeded`` with
            the destination payload; normalizing a pre-call stop produces
            ``Cancelled``.
        """
        if isinstance(native, ServiceCompleted):
            return Succeeded(OutcomeBody(canonical_json(dict(native.payload))))
        if isinstance(native, ServiceCancelled):
            return Cancelled("stopped before the service was called")
        raise UnknownNativeResult(f"{type(native).__name__} is not a service result")

    def query_effect(self, target_identity_json: str) -> EffectFinding:
        """Look the request up at the service (``EffectReconciliation``).

            It reports; it cannot approve a retry or close anything (core model 17.6).

        Args:
            target_identity_json: Persisted service target identity. Shape:
                canonical JSON with ``service_id`` and ``idempotency_key``;
                for chapter 12 it names the same accepted export request.

        Returns:
            ``EffectFinding`` with ``EFFECT_OCCURRED`` and the stored payload,
            ``EFFECT_NOT_OCCURRED`` when the lookup positively returns None,
            or no resolution if lookup fails.

        Example:
            Querying the chapter-12 export key returns ``EFFECT_OCCURRED`` if
            the service stores its result, ``EFFECT_NOT_OCCURRED`` if the
            service positively confirms no application, and ``None`` resolution
            on a lookup exception.
        """
        target = json.loads(target_identity_json)
        service_id, key = str(target["service_id"]), str(target["idempotency_key"])
        observed = canonical_json(target)
        try:
            found = self._effects.lookup(service_id, key)
        except Exception as error:  # noqa: BLE001 - "cannot say" is not evidence
            return EffectFinding(None, observed, canonical_json({"error": f"{error}"}))
        if found is None:
            return EffectFinding(ReconciliationResolutionKind.EFFECT_NOT_OCCURRED, observed)
        return EffectFinding(
            ReconciliationResolutionKind.EFFECT_OCCURRED, observed, canonical_json(dict(found))
        )


class ResumableServiceAdapter(ServiceAdapter):
    """A service registered with exact checkpoint resumption (AD11).

    Example:
        A service that persists an exact checkpoint can inherit this adapter;
        its resume checkpoint is accepted only when the idempotency key still
        matches the original request.
    """

    contract = dataclasses.replace(SERVICE_CONTRACT, checkpoint=CheckpointCapability.EXACT_RESUME)

    def validate_checkpoint(self, context: ExecutionContext, checkpoint_json: str) -> None:
        """Refuse a checkpoint of another request (``CheckpointResumption``).

        Args:
            context: Run being resumed. Shape: ``ExecutionContext``; its
                immutable input carries the request's idempotency key.
            checkpoint_json: Serialized accepted checkpoint. Shape: JSON
                string; it must carry the same ``idempotency_key``.

        Raises:
            AdapterRejected: If it names another idempotency key.

        Returns:
            ``None`` when checkpoint and Run name the same idempotency key.

        Example:
            A chapter-export checkpoint carrying
            ``session-novel7:task-export-ch12`` passes for that Run; a checkpoint
            carrying another key raises ``CHECKPOINT_MISMATCH``.
        """
        key = json.loads(context.input_json).get("idempotency_key")
        if json.loads(checkpoint_json).get("idempotency_key") != key:
            raise AdapterRejected(RejectionReason.CHECKPOINT_MISMATCH, "checkpoint belongs to another request")


class RemotelyCancellableServiceAdapter(ServiceAdapter):
    """A service that can be asked to stop remotely (AD13).

        Registered ``REMOTE_CONFIRMABLE`` by default: an unconfirmed stop then
        blocks the cancellation until reconciled (C17 second half, ruling Q14).
        Registered ``BEST_EFFORT``, an unconfirmed stop is kept as a reconciliation
        while the local cancellation completes (C17 first half).

    Args:
        sessions: Session-state reader for acceptance revalidation. Shape:
            ``SessionStateReader``.
        router: Canonical service request router. Shape: ``ServiceRouter``.
        effects: Service result lookup keyed by idempotency identity. Shape:
            ``ServiceEffectLookup``.
        canceller: Replay-safe remote stop channel. Shape:
            ``ServiceCanceller``.
        adapter_version: Registered implementation version. Shape: ``str``;
            defaults to ``SERVICE_VERSION``.
        cancellation: Remote-stop policy. Shape: ``CancellationCapability``;
            default ``REMOTE_CONFIRMABLE`` blocks terminal cancellation until
            a stop is confirmed; ``BEST_EFFORT`` retains unresolved evidence.

    Example:
        For a remote chapter export, the default contract requires provider
        confirmation before cancellation completes. A deployment choosing
        ``BEST_EFFORT`` can complete local cancellation while keeping the
        remote uncertainty as an open reconciliation.
    """

    contract = dataclasses.replace(
        SERVICE_CONTRACT, cancellation=CancellationCapability.REMOTE_CONFIRMABLE
    )

    def __init__(
        self,
        sessions: SessionStateReader,
        router: ServiceRouter,
        effects: ServiceEffectLookup,
        canceller: ServiceCanceller,
        *,
        adapter_version: str = SERVICE_VERSION,
        cancellation: CancellationCapability = CancellationCapability.REMOTE_CONFIRMABLE,
    ) -> None:
        """Bind the Adapter, including the remote stop channel.

        Args:
            sessions: Session state reader. Shape: ``SessionStateReader``.
            router: Canonical service router. Shape: ``ServiceRouter``.
            effects: Service result lookup. Shape: ``ServiceEffectLookup``.
            canceller: Idempotent stop/query channel for remote service work.
                Shape: ``ServiceCanceller``.
            adapter_version: Registered adapter version. Shape: ``str``;
                default is ``SERVICE_VERSION``.
            cancellation: ``CancellationCapability``; example:
                ``CancellationCapability.REMOTE_CONFIRMABLE`` for an export
                whose remote stop must be proven.

        Returns:
            ``None``; stores the service ports and installs the contract with
            the requested cancellation policy.

        Example:
            The chapter-export registration supplies the same session/router/
            effect ports as ``ServiceAdapter`` plus its provider stop channel;
            it uses ``REMOTE_CONFIRMABLE`` when provider confirmation is
            required.
        """
        super().__init__(
            sessions,
            router,
            effects,
            adapter_version=adapter_version,
            contract=dataclasses.replace(SERVICE_CONTRACT, cancellation=cancellation),
        )
        self._canceller = canceller

    def remote_stop_target(self, input_json: str) -> EffectTarget:
        """Derive the stable service and idempotency key from immutable input.

        Args:
            input_json: Immutable service Run input. Shape: JSON string; it
                names the service and request idempotency key for the chapter
                export.

        Returns:
            Stable ``EffectTarget`` for the service ID and idempotency key;
            deriving it repeatedly from the same Run input yields the same
            target identity.

        Example:
            An input for ``chapter-export`` and key
            ``session-novel7:task-export-ch12`` returns a target naming exactly
            those values.
        """
        return service_effect_target(input_json)

    def request_remote_stop(self, target_identity_json: str) -> RemoteCancelResult:
        """Idempotently request stop using only the persisted target identity.

        Args:
            target_identity_json: Persisted service stop target. Shape: JSON
                string containing ``service_id`` and ``idempotency_key`` for
                the accepted request.

        Returns:
            Typed provider result: ``CONFIRMED``, ``REFUSED``, or ``UNKNOWN``.

        Example:
            Repeatedly requesting a stop for the chapter-12 export key uses the
            same provider target. A provider exception returns ``UNKNOWN``;
            it is not treated as confirmation.
        """
        value = json.loads(target_identity_json)
        try:
            return self._canceller.cancel(str(value["service_id"]), str(value["idempotency_key"]))
        except Exception:  # noqa: BLE001 - failing to ask proves nothing
            return RemoteCancelResult.UNKNOWN

    def query_remote_stop(self, target_identity_json: str) -> RemoteStopFinding:
        """Read the state of the persisted target without changing its work.

        Args:
            target_identity_json: Persisted service stop target. Shape: JSON
                string containing the same service ID and idempotency key.

        Returns:
            ``RemoteStopFinding`` for that target. Query exceptions produce
            ``RemoteStopState.UNKNOWN``; only ``STOPPED`` proves termination.

        Example:
            Querying the chapter-12 export target returns ``STOPPED`` only on
            provider confirmation; a failed query returns UNKNOWN so the
            reconciliation remains open.
        """
        value = json.loads(target_identity_json)
        try:
            state = self._canceller.query(str(value["service_id"]), str(value["idempotency_key"]))
        except Exception:  # noqa: BLE001 - a failed query is not stopped evidence
            state = RemoteStopState.UNKNOWN
        return RemoteStopFinding(state, canonical_json(value))


def service_effect_target(input_json: str) -> EffectTarget:
    """Name the service request a lost execution may have applied (ruling Q12).

    Args:
        input_json: Immutable service Run input. Shape: JSON string; for
            chapter 12 it contains ``service_id="chapter-export"`` and
            ``idempotency_key="session-novel7:task-export-ch12"``.

    Returns:
        ``EffectTarget`` of kind ``SERVICE_EFFECT`` with canonical identity
        containing only the service ID and idempotency key.

    Example:
        For the chapter-12 request above, the target identity preserves
        ``chapter-export`` and ``session-novel7:task-export-ch12`` so a lost
        service result can be reconciled against that exact request.
    """
    value = json.loads(input_json)
    return EffectTarget(
        target_kind=ReconciliationTargetKind.SERVICE_EFFECT,
        identity_json=canonical_json(
            {"service_id": value.get("service_id"), "idempotency_key": value.get("idempotency_key")}
        ),
    )
