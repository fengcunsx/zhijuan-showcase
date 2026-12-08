"""A scriptable test Adapter and the trusted registry that holds it.

Slice 5.2 drives real Worker processes with this Adapter instead of anything in
``main_agent`` (goal section 3). Its behaviour is chosen by the Run's own input,
``{"script": "<name>", ...}``, so a test states the execution it wants in the
Run it creates and nothing has to be arranged inside the Worker process.

Scripts:

``succeed`` / ``empty``
    Return a result (``{}`` for ``empty``) — SUCCESS.
``fail``
    Return a typed failure — FAILURE with a readable result.
``suspend``
    Suspend on one HUMAN Wait.
``cancel``
    Report that the Handler observed a cancellation.
``raise``
    Raise inside ``execute`` — the Worker must not seal; the system does.
``unknown``
    Return something outside the closed union — refused by ``normalize``.
``hang``
    Block until the Worker observes a stop request, then report cancelled.
``stubborn``
    Block forever and ignore stop requests; only a forced stop ends it.
``spawn_stubborn_child``
    Start a grandchild process that ignores everything, write its pid to
    ``marker``, then block like ``stubborn``. Only a containment that kills the
    whole process family can end it.
``env_probe``
    Start a child process that writes its own environment and arguments to
    ``marker`` as JSON, wait for it, and succeed. Used to show a process the
    Worker starts inherits no control-database location (precheck C.8).
``await_file``
    Block until the file ``marker`` exists, then succeed. A test releases it
    after arranging the interleaving it wants (e.g. a supervisor crash).
``reject``
    Fail ``prepare`` with ``AUTHORIZATION_MISMATCH`` — a Run-scoped refusal:
    the Handler is never called and the Run ends FAILURE ``PREPARE_REFUSED``.
``effect``
    Write ``marker`` (a file path from the input) and succeed. The file is the
    business side effect Q5.4's preconditions are checked against.

Importing this module has no side effect, and neither has building its
registry: both are on the pre-T2 path (ruling Q5.4, precondition 2).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from durable_control.adapters.contract import (
    AdapterPorts,
    AdapterRejected,
    Cancelled,
    RemoteCancelResult,
    RemoteStopFinding,
    RemoteStopState,
    ExecutionContext,
    Failed,
    NormalizedOutcome,
    OutcomeBody,
    Succeeded,
    Suspended,
    UnknownNativeResult,
    WaitRequest,
)
from durable_control.model.rejection import RejectionReason
from durable_control.adapters.registry import AdapterRegistration, TrustedRegistry
from durable_control.model.enums import (
    Acceptance,
    CancellationCapability,
    CheckpointCapability,
    EffectKind,
    JoinMode,
    ReconciliationCapability,
    ReconciliationTargetKind,
    RetrySafety,
    RunKind,
    WaitKind,
)
from durable_control.model.evidence import canonical_json, digest_of
from durable_control.model.safety import SafetyContract
from durable_control.ports import EffectTarget

SCRIPTED_ID = "scripted"
SCRIPTED_VERSION = "1"

REMOTE_SCRIPTED_ID = "scripted-remote"
REMOTE_TOOL_SCRIPTED_ID = "scripted-remote-tool"
REMOTE_BLOCKING_ID = "scripted-remote-blocking"

PURE_CONTRACT = SafetyContract(
    retry_safety=RetrySafety.SAFE_REPLAY,
    effect_kind=EffectKind.NONE,
    cancellation=CancellationCapability.LOCAL_FORCE,
    reconciliation=ReconciliationCapability.NONE,
    checkpoint=CheckpointCapability.NONE,
)

UNSAFE_CONTRACT = SafetyContract(
    retry_safety=RetrySafety.FORBID,
    effect_kind=EffectKind.UNCONFIRMABLE,
    cancellation=CancellationCapability.LOCAL_FORCE,
    reconciliation=ReconciliationCapability.NONE,
    checkpoint=CheckpointCapability.NONE,
)

REMOTE_EFFECT_CONTRACT = SafetyContract(
    retry_safety=RetrySafety.SAFE_REPLAY,
    effect_kind=EffectKind.QUERYABLE,
    cancellation=CancellationCapability.REMOTE_CONFIRMABLE,
    reconciliation=ReconciliationCapability.NONE,
    checkpoint=CheckpointCapability.NONE,
)

#: Seconds a blocking script waits between looks at the stop flag. This is the
#: Worker process polling its own port, not a test waiting for a race.
_POLL_SECONDS = 0.05


@dataclass(frozen=True, slots=True)
class ScriptedPrepared:
    """Immutable script selected from a Run's input and retained for its execution.

    Attributes:
        script: Behavior name interpreted by ScriptedAdapter.execute, such as succeed, suspend, or await_file.
        marker: Optional path used by ``effect``, ``env_probe``, ``await_file``,
            or as the PID output for ``spawn_stubborn_child``.
        run_id: Durable Run identity included in native result payloads.

    Example:
        A digest-valid context for ``run-novel7-ch12-export`` with input JSON
        ``'{"script":"succeed"}'`` produces
        ``ScriptedPrepared("succeed", None, "run-novel7-ch12-export")``."""

    script: str
    marker: str | None
    run_id: str


@dataclass(frozen=True, slots=True)
class ScriptedNative:
    """Closed local result shape returned by ScriptedAdapter.execute before outcome normalization.

    Attributes:
        kind: One of ok, failed, suspended, or cancelled.
        payload: JSON text consumed by normalize to construct the durable outcome body or checkpoint.

    Example:
        Executing ``succeed`` for ``run-novel7-ch12-export`` yields
        ``ScriptedNative("ok", '{"run": "run-novel7-ch12-export"}')``. The
        ``payload`` is JSON text, not a decoded mapping."""

    kind: str
    payload: str


class ScriptedAdapter:
    """Registered adapter whose Run input selects deterministic test behavior.

    Attributes:
        kind: RunKind handled by this registration.
        adapter_id: Registry identity.
        adapter_version: Version included in capability binding.
        contract: Trusted safety contract used when a Run is created.
        transport_retry_limit: Always zero; script transport retries are not modeled.

    Example:
        The test registry installs one pure scripted@1 adapter per RunKind plus scripted-unsafe@1 whose effect target is resolved by _effect_target."""

    def __init__(
        self,
        *,
        kind: RunKind = RunKind.TOOL,
        adapter_id: str = SCRIPTED_ID,
        adapter_version: str = SCRIPTED_VERSION,
        contract: SafetyContract = PURE_CONTRACT,
    ) -> None:
        """Initialize the identity and trusted contract for one scripted adapter registration.

        Args:
            kind: RunKind accepted by this registration; defaults to TOOL.
            adapter_id: Registry identity, defaulting to SCRIPTED_ID.
            adapter_version: Bound adapter version, defaulting to SCRIPTED_VERSION.
            contract: Safety contract persisted with Runs bound to this registration; defaults to PURE_CONTRACT.

        Returns:
            ``None`` after storing the adapter identity and contract and fixing
            ``transport_retry_limit`` at zero.

        Example:
            ``ScriptedAdapter(kind=RunKind.TOOL, adapter_id=SCRIPTED_ID,
            adapter_version=SCRIPTED_VERSION, contract=PURE_CONTRACT)`` is the pure
            Tool adapter installed by ``scripted_registry``."""
        self.kind = kind
        self.adapter_id = adapter_id
        self.adapter_version = adapter_version
        self.contract = contract
        self.transport_retry_limit = 0

    def prepare(self, context: ExecutionContext) -> ScriptedPrepared:
        """Validate the immutable execution input and choose the script behavior.

        Args:
            context: Execution basis containing run_id, input_json, and its digest.

        Returns:
            ScriptedPrepared with script text, optional marker path, and the exact Run ID from the execution basis.

        Raises:
            AdapterRejected: Input digest differs, JSON has no usable script field, or script is reject.

        Example:
            A digest-valid basis for ``run-novel7-ch12-export`` with
            ``input_json='{"script":"succeed"}'`` returns
            ``ScriptedPrepared("succeed", None, "run-novel7-ch12-export")``;
            preparation performs no file or network operation."""
        if digest_of(context.input_json) != context.input_digest:
            raise AdapterRejected(RejectionReason.INPUT_DIGEST_MISMATCH, "input does not match its digest")
        try:
            body = json.loads(context.input_json)
            script = str(body["script"])
        except (ValueError, KeyError, TypeError) as error:
            raise AdapterRejected(RejectionReason.INPUT_MALFORMED, f"no script in input: {error}") from error
        if script == "reject":
            raise AdapterRejected(RejectionReason.AUTHORIZATION_MISMATCH, "scripted rejection")
        marker = body.get("marker")
        return ScriptedPrepared(
            script=script,
            marker=None if marker is None else str(marker),
            run_id=context.run_id,
        )

    def execute(self, prepared: ScriptedPrepared, ports: AdapterPorts) -> Any:
        """Run the selected deterministic behavior through the restricted adapter ports.

        Args:
            prepared: ScriptedPrepared returned by prepare.
            ports: Worker-scoped ports used by the hang behavior to observe cancellation.

        Returns:
            ``ScriptedNative`` for recognized results. ``unknown`` returns a plain
            mapping so ``normalize`` raises ``UnknownNativeResult``. ``hang`` returns
            a cancelled result after observing the stop port; ``stubborn`` and
            ``spawn_stubborn_child`` block indefinitely (the latter may first write its
            child PID to ``marker``).

        Raises:
            RuntimeError: Script name raise was selected.
            AssertionError: A script name is unsupported or a required marker was not prepared.

        Example:
            Executing ``succeed`` for ``run-novel7-ch12-export`` returns
            ``ScriptedNative("ok", '{"run": "run-novel7-ch12-export"}')``. The
            ``suspend`` script returns a checkpoint payload; ``normalize`` turns it
            into a ``Suspended`` outcome with an ALL-join HUMAN approval Wait."""
        script = prepared.script
        if script in ("succeed", "empty"):
            payload = "{}" if script == "empty" else json.dumps({"run": prepared.run_id})
            return ScriptedNative("ok", payload)
        if script == "fail":
            return ScriptedNative("failed", json.dumps({"error": "scripted failure"}))
        if script == "suspend":
            return ScriptedNative(
                "suspended", json.dumps({"step": 1, "run": prepared.run_id})
            )
        if script == "cancel":
            return ScriptedNative("cancelled", "{}")
        if script == "raise":
            raise RuntimeError("scripted handler exception")
        if script == "unknown":
            return {"not": "a scripted native"}
        if script == "effect":
            assert prepared.marker is not None
            Path(prepared.marker).write_text(prepared.run_id, encoding="utf-8")
            return ScriptedNative("ok", json.dumps({"marker": prepared.marker}))
        if script == "hang":
            return _block_until_stop(ports)
        if script == "env_probe":
            assert prepared.marker is not None
            _probe_child_environment(Path(prepared.marker))
            return ScriptedNative("ok", json.dumps({"run": prepared.run_id}))
        if script == "await_file":
            assert prepared.marker is not None
            return _await_file(Path(prepared.marker), prepared.run_id)
        if script == "spawn_stubborn_child":
            pid = _spawn_stubborn_grandchild()
            if prepared.marker is not None:
                Path(prepared.marker).write_text(str(pid), encoding="ascii")
        if script in ("stubborn", "spawn_stubborn_child"):
            threading.Event().wait()
        raise AssertionError(f"unknown script {script!r}")

    def normalize(self, native: Any) -> NormalizedOutcome:
        """Convert a ScriptedNative result into the durable normalized outcome union.

        Args:
            native: Value returned by execute.

        Returns:
            ``Succeeded`` or ``Failed`` with an ``OutcomeBody``; ``Cancelled`` with
            the stop explanation; or ``Suspended`` with the checkpoint, ``JoinMode.ALL``,
            ``Acceptance.ANY_RESULT``, and a HUMAN Wait whose id is ``<run_id>:approval``.

        Raises:
            UnknownNativeResult: Value is not ScriptedNative or its kind is outside the closed union.

        Example:
            Normalizing ``ScriptedNative("failed", '{"error": "scripted failure"}')``
            returns ``Failed(OutcomeBody('{"error": "scripted failure"}'))``. For
            ``run-novel7-ch12-export``,
            normalizing its ``suspend`` payload creates Wait id
            ``run-novel7-ch12-export:approval``."""
        if not isinstance(native, ScriptedNative):
            raise UnknownNativeResult(f"{type(native).__name__} is not a scripted result")
        if native.kind == "ok":
            return Succeeded(OutcomeBody(native.payload))
        if native.kind == "failed":
            return Failed(OutcomeBody(native.payload))
        if native.kind == "cancelled":
            return Cancelled("handler observed the stop")
        if native.kind == "suspended":
            return Suspended(
                checkpoint=OutcomeBody(native.payload),
                join_mode=JoinMode.ALL,
                acceptance=Acceptance.ANY_RESULT,
                waits=(
                    WaitRequest(
                        wait_id=f"{json.loads(native.payload)['run']}:approval",
                        participant_key="approval",
                        kind=WaitKind.HUMAN,
                    ),
                ),
            )
        raise UnknownNativeResult(f"scripted result kind {native.kind!r}")


class RemoteScriptedAdapter(ScriptedAdapter):
    """Scripted adapter with a stable external-resource target and an unconfirmed remote-stop response.

    Args:
        kind: RunKind handled; defaults to SERVICE.
        adapter_id: Registry identity, defaulting to REMOTE_SCRIPTED_ID.

    Example:
        remote_scripted_registry binds this adapter as a SERVICE with a 30,000,000-microsecond remote-stop window."""

    def __init__(
        self, kind: RunKind = RunKind.SERVICE,
        adapter_id: str = REMOTE_SCRIPTED_ID,
    ) -> None:
        """Initialize the registered remote scripted adapter with the remote-effect contract.

        Args:
            kind: RunKind handled, default SERVICE.
            adapter_id: Registry identity used by the host and Worker capability bindings.

        Returns:
            None. The parent ScriptedAdapter receives REMOTE_EFFECT_CONTRACT.

        Example:
            RemoteScriptedAdapter(RunKind.TOOL, REMOTE_TOOL_SCRIPTED_ID) is the remote Tool registration used by the parent-result gate fixture."""
        super().__init__(
            kind=kind, adapter_id=adapter_id,
            contract=REMOTE_EFFECT_CONTRACT,
        )

    def remote_stop_target(self, input_json: str) -> EffectTarget:
        """Derive the external marker target from the Run's canonical input.

        Args:
            input_json: Run input JSON; the effect script's marker field identifies the file.

        Returns:
            EffectTarget of kind EXTERNAL_RESOURCE whose identity JSON contains the marker path, including null when no marker was supplied.

        Raises:
            ValueError: If ``input_json`` is not valid JSON.

        Example:
            Input JSON ``'{"script":"effect","marker":"C:/tmp/ch12-export"}'``
            resolves to an external-resource identity naming that marker file."""
        return _effect_target(input_json)

    def request_remote_stop(self, target_identity_json: str) -> RemoteCancelResult:
        """Model a best-effort adapter that cannot prove the remote process stopped.

        Args:
            target_identity_json: Canonical serialized external target; this fixture does not inspect it.

        Returns:
            RemoteCancelResult.UNKNOWN, leaving the durable remote-stop doubt open.

        Example:
            Cancelling a Run bound through remote_scripted_registry receives UNKNOWN and stays CANCELLING pending a later probe."""
        del target_identity_json
        return RemoteCancelResult.UNKNOWN

    def query_remote_stop(self, target_identity_json: str) -> RemoteStopFinding:
        """Return the scripted unknown finding for a previously persisted remote target.

        Args:
            target_identity_json: Serialized target identity, decoded and re-encoded canonically.

        Returns:
            RemoteStopFinding with state UNKNOWN and the same canonical target identity.

        Raises:
            ValueError: If the target identity is not valid JSON.

        Example:
            Querying the marker target returned by remote_stop_target preserves that marker in the finding and supplies no stop proof."""
        return RemoteStopFinding(RemoteStopState.UNKNOWN, canonical_json(
            json.loads(target_identity_json)
        ))


class BlockingConfirmedRemoteAdapter(RemoteScriptedAdapter):
    """Remote adapter fixture that persists the stop marker and then loses the first local reply.

    Example:
        The host-recovery race test uses this adapter so a replacement Worker can query the persisted marker and prove the remote stop."""

    def __init__(self) -> None:
        """Initialize the SERVICE adapter used for confirmed-stop reply-loss scenarios.

        Returns:
            None. Parent registration uses REMOTE_BLOCKING_ID and REMOTE_EFFECT_CONTRACT.

        Example:
            BlockingConfirmedRemoteAdapter() is registered by remote_blocking_registry with the service remote-stop window."""
        super().__init__(RunKind.SERVICE, REMOTE_BLOCKING_ID)

    def request_remote_stop(self, target_identity_json: str) -> RemoteCancelResult:
        """Persist a stopped marker, then block to model losing the first reply after the remote side effect.

        Args:
            target_identity_json: Canonical JSON target containing the marker file path.

        Returns:
            RemoteCancelResult.CONFIRMED only when a later call sees the existing marker; the first call writes the marker and blocks indefinitely.

        Raises:
            KeyError: If the decoded target has no ``marker`` field.
            ValueError: If ``target_identity_json`` is not valid JSON.

        Example:
            The replacement Worker calls after the original Worker is killed; because the marker exists, it receives CONFIRMED without repeating the remote action."""
        marker = Path(json.loads(target_identity_json)["marker"])
        if marker.exists():
            return RemoteCancelResult.CONFIRMED
        marker.write_text("stopped", encoding="utf-8")
        while True:
            time.sleep(1)

    def query_remote_stop(self, target_identity_json: str) -> RemoteStopFinding:
        """Inspect the marker written by request_remote_stop without changing remote state.

        Args:
            target_identity_json: Canonical target JSON containing the marker path.

        Returns:
            RemoteStopFinding with STOPPED when the marker exists, otherwise UNKNOWN; target identity is normalized before return.

        Raises:
            KeyError: If the decoded target has no ``marker`` field.
            ValueError: If ``target_identity_json`` is not valid JSON.

        Example:
            After the first request wrote stopped to the marker and hung, the replacement Worker query returns STOPPED for that same marker."""
        target = canonical_json(json.loads(target_identity_json))
        marker = Path(json.loads(target)["marker"])
        return RemoteStopFinding(
            RemoteStopState.STOPPED if marker.exists() else RemoteStopState.UNKNOWN,
            target,
        )


def _block_until_stop(ports: AdapterPorts) -> ScriptedNative:
    """Wait on the Worker cancellation port, polling until a stop request is visible.

    Args:
        ports: Restricted AdapterPorts for the current Worker execution.

    Returns:
        ScriptedNative("cancelled", "{}") after cancellation_requested becomes true.

    Example:
        The ``hang`` script uses this helper; after the Worker observes the Run's
        cancellation request on its next poll, it returns
        ``ScriptedNative("cancelled", "{}")``."""
    stopped = threading.Event()
    while not ports.cancellation_requested():
        stopped.wait(_POLL_SECONDS)
    return ScriptedNative("cancelled", "{}")


def _probe_child_environment(marker: Path) -> None:
    """Launch a fixed Python child that records its inherited environment and argv as JSON.

    Args:
        marker: File path where the child writes the environ and argv object.

    Returns:
        ``None`` after the child writes the JSON file and exits successfully.

    Raises:
        CalledProcessError: If the child exits with a nonzero status.
        OSError: If Python cannot be started or the marker file cannot be written.

    Example:
        C8 runs ``run-1`` with ``env_probe`` and a temporary marker; the child
        writes JSON containing ``environ`` and ``argv``. The test verifies that
        neither the full control database path nor its filename appears there."""
    code = "; ".join(
        (
            "import json, os, sys",
            "open(sys.argv[1], 'w', encoding='utf-8').write("
            "json.dumps({'environ': dict(os.environ), 'argv': sys.argv}))",
        )
    )
    subprocess.run(  # noqa: S603 - fixed interpreter and fixed code
        [sys.executable, "-c", code, str(marker)], check=True, stdin=subprocess.DEVNULL
    )


def _await_file(path: Path, run_id: str) -> ScriptedNative:
    """Poll for a release file, then return a successful result for the current Run.

    Args:
        path: File the test or external process creates to release the wait.
        run_id: Durable Run identity written into the result payload.

    Returns:
        ScriptedNative("ok", JSON containing run_id and released=true) after path exists.

    Example:
        In E16, the original ``run-1`` Worker blocks in ``await_file`` while its
        host is killed; the replacement host lets that same Worker keep heartbeating,
        then the test writes the release file and observes a successful payload with
        ``{"run": "run-1", "released": true}``."""
    waiting = threading.Event()
    while not path.exists():
        waiting.wait(_POLL_SECONDS)
    return ScriptedNative("ok", json.dumps({"run": run_id, "released": True}))


def _spawn_stubborn_grandchild() -> int:
    """Spawn a child process that ignores polite signals and waits indefinitely.

    Returns:
        Grandchild process ID; the child inherits the Worker's containment so backend termination must empty the whole process family.

    Raises:
        OSError: If the child Python process cannot be started.

    Example:
        When ``spawn_stubborn_child`` has a marker, the script writes this PID
        before blocking; the process-platform test then proves the grandchild was
        contained and killed."""
    code = (
        "import signal, threading\n"
        "for name in ('SIGTERM', 'SIGINT', 'SIGBREAK', 'SIGHUP'):\n"
        "    if hasattr(signal, name):\n"
        "        signal.signal(getattr(signal, name), signal.SIG_IGN)\n"
        "threading.Event().wait()\n"
    )
    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
    child = subprocess.Popen(  # noqa: S603 - fixed interpreter and fixed code
        [sys.executable, "-c", code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    return child.pid


def _effect_target(input_json: str) -> EffectTarget:
    """Resolve the external-resource identity for a scripted effect from Run input.

    Args:
        input_json: JSON input whose marker value names the effect file.

    Returns:
        ``EffectTarget`` with ``target_kind=EXTERNAL_RESOURCE`` and canonical
        identity JSON containing the marker value.

    Raises:
        ValueError: If ``input_json`` is not valid JSON.

    Example:
        For input ``'{"script":"effect","marker":"C:/tmp/effect-12"}'``,
        the returned identity JSON is ``'{"marker":"C:/tmp/effect-12"}'``."""
    marker = json.loads(input_json).get("marker")
    return EffectTarget(
        target_kind=ReconciliationTargetKind.EXTERNAL_RESOURCE,
        identity_json=canonical_json({"marker": marker}),
    )


def _scripted_registrations() -> list[AdapterRegistration]:
    """Build the common pure and unsafe registrations for every RunKind.

    Returns:
        List with two AdapterRegistration entries per RunKind: SCRIPTED_ID with PURE_CONTRACT, and scripted-unsafe with UNSAFE_CONTRACT plus _effect_target.

    Example:
        For SERVICE, this list contains the pure ``scripted@1`` registration and
        the unsafe ``scripted-unsafe@1`` registration; the Run input selects the
        Handler script, and the unsafe registration resolves its marker target."""
    registrations: list[AdapterRegistration] = []
    for kind in RunKind:
        registrations.append(AdapterRegistration(ScriptedAdapter(kind=kind)))
        registrations.append(
            AdapterRegistration(
                ScriptedAdapter(
                    kind=kind, adapter_id=f"{SCRIPTED_ID}-unsafe", contract=UNSAFE_CONTRACT
                ),
                effect_target=_effect_target,
            )
        )
    return registrations


def scripted_registry(context: Mapping[str, Any] | None = None) -> TrustedRegistry:
    """Create the common trusted registry for pure and unsafe scripted adapters.

    Args:
        context: Application context accepted by the registry factory protocol; unused by this deterministic fixture.

    Returns:
        TrustedRegistry containing both scripted registrations for every RunKind and no remote-stop windows.

    Example:
        EngineHarness uses this registry for local script tests such as succeed, fail, suspend, and effect."""
    del context
    return TrustedRegistry(_scripted_registrations())


def remote_scripted_registry(context: Mapping[str, Any] | None = None) -> TrustedRegistry:
    """Register the remote SERVICE fixture whose stop request remains unconfirmed.

    Args:
        context: Factory context required by the registry entrypoint; unused here.

    Returns:
        TrustedRegistry with the remote SERVICE adapter and a 30,000,000-microsecond stop window for SERVICE Runs.

    Example:
        A SERVICE Run bound from this registry stores the 30-second remote-stop
        window; this fixture's stop request and follow-up query both return
        UNKNOWN, so the test can assert that the doubt remains open."""
    del context
    registrations = _scripted_registrations()
    registrations.append(AdapterRegistration(
        RemoteScriptedAdapter(), effect_target=_effect_target,
    ))
    return TrustedRegistry(registrations, remote_stop_windows={RunKind.SERVICE: 30_000_000})


REMOTE_SCRIPTED_REGISTRY_ENTRY = f"{__name__}:remote_scripted_registry"


def remote_tool_scripted_registry(context: Mapping[str, Any] | None = None) -> TrustedRegistry:
    """Add the remote TOOL registration used by real Worker and parent-result gating tests.

    Args:
        context: Factory context required by the registry entrypoint; unused here.

    Returns:
        TrustedRegistry with the remote Tool adapter and a 30,000,000-microsecond stop window for TOOL Runs.

    Example:
        The Q24 F2 case binds a real TOOL Worker through this registry, expires
        its unresolved remote-stop deadline, then checks that the parent receives
        the typed uncertain result without resending it."""
    del context
    registrations = _scripted_registrations()
    registrations.append(AdapterRegistration(
        RemoteScriptedAdapter(RunKind.TOOL, REMOTE_TOOL_SCRIPTED_ID),
        effect_target=_effect_target,
    ))
    return TrustedRegistry(registrations, remote_stop_windows={RunKind.TOOL: 30_000_000})


REMOTE_TOOL_SCRIPTED_REGISTRY_ENTRY = f"{__name__}:remote_tool_scripted_registry"


def remote_blocking_registry(context: Mapping[str, Any] | None = None) -> TrustedRegistry:
    """Register the blocking confirmed-stop SERVICE adapter for host recovery races.

    Args:
        context: Registry factory context; unused by this fixture.

    Returns:
        TrustedRegistry with BlockingConfirmedRemoteAdapter and a 30,000,000-microsecond SERVICE stop window.

    Example:
        A replacement Worker can resolve the lost first reply by querying the marker written by the original blocked Worker."""
    del context
    registrations = _scripted_registrations()
    registrations.append(AdapterRegistration(
        BlockingConfirmedRemoteAdapter(), effect_target=_effect_target,
    ))
    return TrustedRegistry(registrations, remote_stop_windows={RunKind.SERVICE: 30_000_000})


REMOTE_BLOCKING_REGISTRY_ENTRY = f"{__name__}:remote_blocking_registry"


#: The entry a launch spec names for :func:`scripted_registry`.
SCRIPTED_REGISTRY_ENTRY = f"{__name__}:scripted_registry"


def drifted_registry(context: Mapping[str, Any] | None = None) -> TrustedRegistry:
    """Create a Worker-side registry with the same TOOL binding identity but a different safety contract.

    Args:
        context: Host application context supplied by the factory protocol; unused by this fixture.

    Returns:
        TrustedRegistry registering TOOL/scripted@1 with UNSAFE_CONTRACT, so its capability digest differs from the host's pure scripted@1 binding.

    Example:
        A Run created against scripted_registry is refused when a Worker loads drifted_registry, because matching adapter identity/version does not match the persisted capability binding."""
    del context
    return TrustedRegistry(
        [
            AdapterRegistration(
                ScriptedAdapter(kind=RunKind.TOOL, contract=UNSAFE_CONTRACT),
                effect_target=_effect_target,
            )
        ]
    )


#: The entry a launch spec names for :func:`drifted_registry`.
DRIFTED_REGISTRY_ENTRY = f"{__name__}:drifted_registry"
