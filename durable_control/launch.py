"""What a Worker process is told when it starts, and nothing more.

Core model 14.2 requires a Worker to execute only from the immutable basis of its
own Attempt, and to present the full fence on every write. The launch spec is
how that identity crosses the process boundary. It carries identities and
references only (precheck C.1):

* the fence — ``run_id, attempt_id, run_execution_epoch, worker_id,
  lease_epoch`` — which every command the Worker calls re-checks;
* the exact Adapter binding reference, which the Worker resolves against its
  *own* trusted registry and whose digest it compares, rather than being handed
  a contract to believe;
* where to import that registry from, and the host's application context the
  registry factory is given (ruling Q18): canonical JSON of non-secret values
  such as the workspace root and permission configuration, with its digest so a
  damaged spec is refused before the factory runs;
* the control database location.

The database location is the one thing here that is more than an identity, and
it is carried deliberately: E16 requires a Worker to keep its rights through
heartbeats, fences and outcomes committed directly, after the scheduler that
started it has died. What that does and does not protect against is stated in
the precheck (C.8): the narrow ports are an architectural guardrail for trusted
code, **not** a security boundary.

The spec is written to the Worker's stdin after it has been placed in its
containment, never into its environment or arguments, so processes the Worker
later starts do not inherit it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

from durable_control.errors import InvariantViolation
from durable_control.model.enums import BackendKind, RunKind
from durable_control.model.evidence import canonical_json, digest_of
from durable_control.model.safety import BindingRef
from durable_control.persistence.internals import WorkerFence


@dataclass(frozen=True, slots=True)
class WorkerLaunchSpec:
    """The complete, immutable instruction a Worker process starts from.

    Attributes:
        fence: Full Run/Attempt/Worker/lease identity presented on every Worker
            write so stale processes fail their command fence.
        execution_group_id: Group containing this Worker's physical process tree.
        containment_ref: Backend handle the Worker validates before it runs.
        backend_kind: Containment technology the Worker must confirm locally.
        binding: Exact kind/Adapter id/version/capability digest fixed on the Run;
            the Worker resolves it through its own trusted registry.
        execution_basis_digest: Digest of the immutable execution basis rechecked
            by ``prepare`` before the Handler is invoked.
        registry_entry: Trusted ``"module:factory"`` path reconstructed in the
            Worker process.
        database_path: Control database location needed for fenced heartbeat and
            outcome writes after the launching host has exited.
        startup_deadline_at_us: Persisted startup deadline for this Attempt.
        lease_us: Lease interval requested by Worker heartbeats.
        application_context_json: Canonical non-secret host context passed to the
            registry factory; secrets remain in the inherited environment.
        application_context_digest: Digest binding those exact context bytes to
            this spec.

    Example:
        P5 builds the spec after the atomic claim: its fence names the committed
        Run and Attempt, its Group/containment pair matches the allocated backend,
        and its binding and execution-basis digest come from the persisted Run.
        The host serializes this value to the Worker over stdin after containment
        placement; it is not passed in argv or environment variables.
    """

    fence: WorkerFence
    execution_group_id: str
    containment_ref: str
    backend_kind: BackendKind
    binding: BindingRef
    execution_basis_digest: str
    registry_entry: str
    database_path: str
    startup_deadline_at_us: int
    lease_us: int
    application_context_json: str = "{}"
    application_context_digest: str = digest_of("{}")

    def __post_init__(self) -> None:
        """Reject a spec that could not be acted on.

        Raises:
            InvariantViolation: If the lease is not positive, a location or
            identity is empty, or the application context is not a
            canonical JSON object matching its digest.

        Returns:
            ``None`` when identity, lease, location and context-digest invariants
            hold.

        Example:
            A spec with the host's canonical context
            ``'{"permission_mode":"ask","workspace":"w-1"}'`` and its matching
            digest validates; a non-object context or changed digest raises
            ``InvariantViolation`` before registry loading.
        """
        if self.lease_us <= 0:
            raise InvariantViolation("a launch spec needs a positive lease")
        if not self.containment_ref or not self.database_path:
            raise InvariantViolation("a launch spec needs a containment and a database")
        check_application_context(self.application_context_json)
        if digest_of(self.application_context_json) != self.application_context_digest:
            raise InvariantViolation("the application context does not match its digest")

    def application_context(self) -> Mapping[str, Any]:
        """Return the application context the registry factory is given.

        Returns:
            Decoded mapping passed to the Worker registry factory. It contains
            only the host's declared non-secret context values.

        Example:
            For the Q18 host test context,
            ``spec.application_context()`` returns
            ``{"workspace": "w-1", "permission_mode": "ask"}``.
        """
        return json.loads(self.application_context_json)

    def to_json(self) -> str:
        """Render the spec as one line of canonical JSON.

        Returns:
            One-line JSON encoding of every launch field, with sorted keys and
            compact separators so round trips preserve a canonical payload.

        Example:
            The Q18 host round-trip serializes the ``run-1`` / ``attempt-1`` fence,
            ``TOOL / scripted@1`` binding, and
            ``{"permission_mode":"ask","workspace":"w-1"}`` context; parsing that
            JSON reconstructs the same launch spec and digest.
        """
        fence = self.fence
        return json.dumps(
            {
                "fence": {
                    "run_id": fence.run_id,
                    "attempt_id": fence.attempt_id,
                    "run_execution_epoch": fence.run_execution_epoch,
                    "worker_id": fence.worker_id,
                    "lease_epoch": fence.lease_epoch,
                },
                "execution_group_id": self.execution_group_id,
                "containment_ref": self.containment_ref,
                "backend_kind": str(self.backend_kind),
                "binding": self.binding.payload(),
                "execution_basis_digest": self.execution_basis_digest,
                "registry_entry": self.registry_entry,
                "database_path": self.database_path,
                "startup_deadline_at_us": self.startup_deadline_at_us,
                "lease_us": self.lease_us,
                "application_context_json": self.application_context_json,
                "application_context_digest": self.application_context_digest,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, text: str) -> WorkerLaunchSpec:
        """Parse a spec written by :meth:`to_json`.

        Args:
            text: One-line JSON previously emitted by :meth:`to_json` and sent to
                this Worker process over stdin.

        Returns:
            Validated immutable launch spec with the same persisted Worker fence,
            binding and execution basis.

        Raises:
            InvariantViolation: If the JSON is malformed, a required field is
                missing or cannot be decoded, or the constructed spec has invalid
                invariants. Unrecognized extra keys are ignored.

        Example:
            In the Q18 round-trip, parsing the serialized ``run-1`` launch spec
            restores its ``attempt-1`` fence and ``{"workspace":"w-1","permission_mode":"ask"}``
            context. Changing the context digest raises ``InvariantViolation``.
        """
        try:
            body: Mapping[str, Any] = json.loads(text)
            fence = body["fence"]
            binding = body["binding"]
            return cls(
                fence=WorkerFence(
                    run_id=str(fence["run_id"]),
                    attempt_id=str(fence["attempt_id"]),
                    run_execution_epoch=int(fence["run_execution_epoch"]),
                    worker_id=str(fence["worker_id"]),
                    lease_epoch=int(fence["lease_epoch"]),
                ),
                execution_group_id=str(body["execution_group_id"]),
                containment_ref=str(body["containment_ref"]),
                backend_kind=BackendKind(str(body["backend_kind"])),
                binding=BindingRef(
                    kind=RunKind(str(binding["kind"])),
                    adapter_id=str(binding["adapter_id"]),
                    adapter_version=str(binding["adapter_version"]),
                    capability_digest=str(binding["capability_digest"]),
                ),
                execution_basis_digest=str(body["execution_basis_digest"]),
                registry_entry=str(body["registry_entry"]),
                database_path=str(body["database_path"]),
                startup_deadline_at_us=int(body["startup_deadline_at_us"]),
                lease_us=int(body["lease_us"]),
                application_context_json=str(body["application_context_json"]),
                application_context_digest=str(body["application_context_digest"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise InvariantViolation(f"malformed worker launch spec: {error}") from error


@dataclass(frozen=True, slots=True)
class LaunchSettings:
    """Host-wide values every launch spec of this Engine carries.

    Attributes:
        registry_entry: Trusted registry factory path; empty only for a backend
            that starts no real process.
        database_path: Control database path included in each real Worker spec.
        application_context_json: Canonical JSON object passed to each Worker
            registry factory; never include secrets.

    Example:
        The Q18 host fixture uses ``registry_entry=CONTEXT_ENTRY``, its temporary
        control database path, and
        ``canonical_json({"workspace": "w-1", "permission_mode": "ask"})`` so
        the Worker can rebuild exactly the registry the host intended.
    """

    registry_entry: str
    database_path: str
    application_context_json: str = "{}"

    def __post_init__(self) -> None:
        """Refuse a context that is not a canonical JSON object.

        Raises:
            InvariantViolation: If the context is invalid JSON, not a JSON object,
                or not encoded in canonical form.

        Returns:
            ``None`` after the application context is confirmed to be canonical
            JSON representing an object.

        Example:
            ``LaunchSettings(registry_entry=CONTEXT_ENTRY,
            database_path=str(database.path),
            application_context_json='{"permission_mode":"ask","workspace":"w-1"}')``
            validates; whitespace or a non-object body is refused.
        """
        check_application_context(self.application_context_json)

    @property
    def application_context_digest(self) -> str:
        """The digest every launch spec of this host carries.

        Returns:
            SHA-256 digest of the exact canonical application-context JSON bytes.

        Example:
            For the Q18 context,
            ``settings.application_context_digest == digest_of(settings.application_context_json)``;
            the Worker checks this digest before importing the factory.
        """
        return digest_of(self.application_context_json)


def check_application_context(text: str) -> None:
    """Refuse an application context that is not a canonical JSON object.

        Canonical form makes the digest a function of the content alone, so a host
        and its Workers agree on it byte for byte.

    Args:
        text: Candidate serialized context. It must be canonical JSON whose top
            level is an object, such as the Q18 host context above.

    Raises:
        InvariantViolation: If it is not valid JSON, not an object, or not in
        canonical form.

    Returns:
        ``None`` if the text is a canonical object; malformed JSON, arrays and
        merely non-canonical JSON raise ``InvariantViolation``.

    Example:
        ``check_application_context('{"permission_mode":"ask","workspace":"w-1"}')``
        returns ``None``; ``check_application_context('[1,2]')`` raises because
        a launch context must have an object at its top level.
    """
    try:
        value = json.loads(text)
    except ValueError as error:
        raise InvariantViolation(f"application context is not JSON: {error}") from error
    if not isinstance(value, dict):
        raise InvariantViolation("application context must be a JSON object")
    if canonical_json(value) != text:
        raise InvariantViolation("application context must be canonical JSON")
