"""The Execution Adapter contract: three phases and three optional capabilities.

Core model 17.1 fixes the base interface at exactly three phases:

* ``prepare(context) -> Prepared`` — verify the fixed binding, input digest,
  authorization, checkpoint/result refs and the Attempt fence; assemble an
  immutable execution snapshot. It runs **before T2** and must not touch any
  business port (ruling Q5.4, precondition 2).
* ``execute(prepared, ports) -> Native`` — call the real Handler through the
  restricted ports only.
* ``normalize(native) -> NormalizedOutcome`` — exhaust this Adapter's closed
  local return union; an unknown return is refused, never guessed from a truthy
  value or an exception's text.

Checkpoint resumption, remote cancellation and reconciliation are **separate**
optional protocols. An Adapter either implements one or it does not; the
registry refuses a contract that declares a capability the Adapter does not
implement, so a missing capability cannot be papered over by an empty method
(core model 17.1, AD11).

This module is imported by Adapters, so its import closure is kept free of
SQLite, the persistence layer, the Engine and the physical layer (AD08).
"""

from __future__ import annotations

import enum
from collections.abc import Awaitable
from dataclasses import dataclass, field
from typing import Protocol, TypeVar, runtime_checkable

from durable_control.model.enums import (
    Acceptance,
    ExecutionReason,
    JoinMode,
    ReconciliationResolutionKind,
    RunKind,
    WaitKind,
)
from durable_control.model.evidence import ResolutionEvidence
from durable_control.model.rejection import RejectionReason
from durable_control.model.safety import BindingRef, SafetyContract
from durable_control.ports import EffectTarget

PreparedT = TypeVar("PreparedT")
NativeT = TypeVar("NativeT")


class AdapterRejected(Exception):
    """Raised by ``prepare`` when a fixed execution basis must not reach the Handler.

The reason is a closed ``RejectionReason``. Adapters raise Run-scoped reasons;
binding-scoped findings belong to Worker verification and are recorded by the
host registry. ``scope_of(reason)`` determines whether the refusal ends this Run
as ``PREPARE_REFUSED`` or returns it to admission (AD04, ADR-0029 §20).

Attributes:
    reason: Closed reason that identifies the failed invariant.
    detail: Human-readable diagnostic tied to that invariant.

Args:
    reason: A ``RejectionReason`` such as
        ``RejectionReason.INPUT_DIGEST_MISMATCH``.
    detail: Diagnostic such as ``"chapter Run input digest does not match"``.

Example:
    If ``run-novel7-ch12`` was admitted with one input digest but its claimed
    execution context carries another, ``prepare`` raises
    ``AdapterRejected(RejectionReason.INPUT_DIGEST_MISMATCH, "chapter Run input digest does not match")`` before calling the chapter Agent.
    """

    def __init__(self, reason: RejectionReason, detail: str) -> None:
        """
        Name the refusal.

        Args:
            reason: Closed refusal reason. for
                example, ``RejectionReason.INPUT_DIGEST_MISMATCH``.
            detail: Failed check's diagnostic. for example,
                ``"chapter Run input digest does not match"``.

        Raises:
            TypeError: If ``reason`` is not a :class:`RejectionReason`.

        Returns:
            ``None``; the exception instance stores the closed reason and
            diagnostic for Worker classification.

        Example:
            When the chapter Run input digest differs from its fixed digest,
            constructing this refusal records ``INPUT_DIGEST_MISMATCH`` and
            keeps the Handler from being called.


        """
        if not isinstance(reason, RejectionReason):
            raise TypeError("an adapter rejection must name a RejectionReason")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


class UnknownNativeResult(Exception):
    """Raised by ``normalize`` for a return outside the Adapter's closed union.

        The Worker does not seal on it; it exits without an outcome and the system
        seal records ``WORKER_EXITED_WITHOUT_OUTCOME`` (ruling Q13, §17.6).

    Example:
        If a MainAgent Adapter's ``normalize`` receives a plain dictionary
        instead of an ``AgentResult``, it raises ``UnknownNativeResult``. The
        Worker records no guessed outcome and the system seal records
        ``WORKER_EXITED_WITHOUT_OUTCOME``.

    """


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    """Immutable Run identity, authorization, and inputs fixed before an Attempt.

A Worker supplies this snapshot from the claimed Run and accepted continuation
references. An Adapter must not replace these values with a later lookup.

Attributes:
    run_id: Logical Run identity; a chapter extraction may use
        ``"run-novel7-ch12"``.
    attempt_id: Claimed execution attempt, such as ``"attempt-run-novel7-ch12-1"``.
    run_execution_epoch: Positive epoch of this Run execution position.
    binding: Exact registered Adapter binding selected at admission.
    contract: Admission-time safety contract paired with that binding.
    input_json: Immutable canonical input for this Run. A MainAgent chapter
        invocation carries its prompt and invocation ID in that JSON.
    input_digest: Digest of that exact input JSON.
    authorization_ref: Authority fixed when the Run was accepted, such as the
        authorization for ``session-novel7`` and ``turn-novel7-12``.
    checkpoint_ref: Accepted checkpoint for a continuation, or ``None`` on its
        first attempt.
    wait_result_ref: Concluded Wait-round body for a continuation, or ``None``
        before a decision is accepted.
    session_id: Owning session ID, or an empty string for a non-session Run.
    task_id: Delegated Task identity, or ``None`` for a root Run.
    turn_id: Owning conversational turn, or ``None`` outside a turn.
    execution_reason: Persisted Attempt dispatch reason; a recovery retry is
        distinct from an ordinary approval continuation.
    source_attempt_id: Persisted RetryOrigin source, not the Run's cleared
        pending-retry column; absent on initial/ordinary continuation attempts.
    source_attempt_started_at_us: Source Attempt's committed T2 timestamp, or
        None when that source never crossed T2 (or no source exists).

Example:
    The first attempt of ``run-novel7-ch12`` carries its fixed input digest,
    session ``session-novel7`` and turn ``turn-novel7-12`` with no checkpoint or
    Wait result. An approved continuation keeps that same input and authority
    while adding the accepted checkpoint and concluded round references.
    """

    run_id: str
    attempt_id: str
    run_execution_epoch: int
    binding: BindingRef
    contract: SafetyContract
    input_json: str
    input_digest: str
    authorization_ref: str
    checkpoint_ref: str | None = None
    wait_result_ref: str | None = None
    session_id: str = ""
    task_id: str | None = None
    turn_id: str | None = None
    # Projected from the claimed Attempt and its persisted RetryOrigin, never
    # from Run input. A source timestamp of None means that source never hit T2.
    execution_reason: ExecutionReason = ExecutionReason.INITIAL
    source_attempt_id: str | None = None
    source_attempt_started_at_us: int | None = None


# --------------------------------------------------------------------------- #
# The closed outcome union normalize must produce
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class OutcomeBody:
    """A result or checkpoint body an outcome publishes.

    Attributes:
        payload_json: Canonical JSON text stored under the immutable result or
            checkpoint reference.

    Example:
        A completed chapter extraction publishes
        ``OutcomeBody('{"status":"completed","chapter":"ch.00012","entities_created":2}')``;
        the Worker stores that body and exposes its immutable reference to the
        parent Run.
    """

    payload_json: str


@dataclass(frozen=True, slots=True)
class UncertainEffect:
    """An outside effect whose occurrence the Adapter could not confirm.

    The Worker opens a reconciliation obligation for this value. It is evidence of
    uncertainty, not proof the effect happened and not permission to replay it.

    Attributes:
        effect_intent_id: Stable identity of the attempted business effect.
        target_identity_json: Canonical identity of the affected chapter or resource.
        evidence_json: Canonical observations explaining why the outcome is uncertain.

    Example:
        A chapter export request times out after transmission. The Adapter returns
        ``UncertainEffect("export-run-novel7-ch12", '{"workspace":"novel7","chapter":"ch.00012"}', '{"request_sent":true,"response_received":false}')``;
        reconciliation queries that same recorded target before any retry decision.
    """

    effect_intent_id: str
    target_identity_json: str
    evidence_json: str


@dataclass(frozen=True, slots=True)
class Succeeded:
    """The Run's goal was achieved; an empty result is still a success (AD10).

    Attributes:
        result: ``OutcomeBody`` to publish for the parent or continuation.

    Example:
        A completed ``ch.00012`` extraction normalizes to
        ``Succeeded(OutcomeBody('{"status":"completed","chapter":"ch.00012","entities_created":2}'))``;
        the Worker records success even when a valid operation has no result fields.
    """

    result: OutcomeBody


@dataclass(frozen=True, slots=True)
class Failed:
    """A typed business failure whose result remains readable by the parent (R13).

    Attributes:
        result: ``OutcomeBody`` describing the failure.
        uncertain_effect: ``UncertainEffect`` if an outside effect may have occurred;
            otherwise ``None``.

    Example:
        Invalid entity spans in ``ch.00012`` produce
        ``Failed(OutcomeBody('{"error":"invalid_entity_span","chapter":"ch.00012"}'))``
        with no uncertain effect. A timed-out export can attach its
        ``UncertainEffect`` so the Worker opens reconciliation.
    """

    result: OutcomeBody
    uncertain_effect: UncertainEffect | None = None


@dataclass(frozen=True, slots=True)
class ChildSpec:
    """A child Run requested by a suspension, identified by a registered binding triple.

The Worker completes the capability digest and safety contract from its trusted
registry; the parent Adapter cannot choose or widen the child's contract (AD05).

Attributes:
    run_id: Deterministic child Run identity derived by the parent flow.
    kind: Child category, such as ``RunKind.TOOL`` for a prepared Tool call.
    adapter_id: Registered child Adapter identity.
    adapter_version: Exact registered Adapter version.
    input_json: Immutable canonical input that the child Adapter validates. A
        durable Tool child includes its prepared receipt and parent Run ID.
    authorization_ref: Authority derived from that prepared Tool receipt for a
        Tool child.

Example:
    When ``run-novel7-ch12`` suspends on an approved Tool call, its ``ChildSpec``
    names the registered Tool Adapter/version and carries the prepared receipt
    plus ``"parent_run_id":"run-novel7-ch12"``. The Worker supplies the full
    trusted binding when it creates the child.
    """

    run_id: str
    kind: RunKind
    adapter_id: str
    adapter_version: str
    input_json: str
    authorization_ref: str


@dataclass(frozen=True, slots=True)
class WaitRequest:
    """One Wait a suspension establishes.

    Attributes:
        wait_id: Stable identity of this member in the Wait generation.
        participant_key: Stable key distinguishing this participant in the round.
        kind: Condition route, such as ``WaitKind.HUMAN`` or ``WaitKind.CHILD_RUN``.
        condition_json: Canonical condition or checkpoint identity being awaited.
        target_run_id: Child Run identity for a CHILD_RUN Wait, otherwise ``None``.
        deadline_at_us: Optional absolute timeout/condition deadline.

    Example:
        A chapter approval suspension carries a ``WaitRequest`` with participant
        ``"decision"``, kind ``WaitKind.HUMAN``, its checkpoint condition and no
        child target. A Tool suspension instead names the requested Tool child's
        Run ID with ``WaitKind.CHILD_RUN``.
    """

    wait_id: str
    participant_key: str
    kind: WaitKind
    condition_json: str = "{}"
    target_run_id: str | None = None
    deadline_at_us: int | None = None


@dataclass(frozen=True, slots=True)
class Suspended:
    """The Run waits and resumes from its checkpoint after the round concludes.

    Attributes:
        checkpoint: Immutable continuation state published with the Wait generation.
        join_mode: How the Wait members aggregate, such as ALL or ANY.
        acceptance: Which completed result forms an accepted round outcome.
        waits: Wait members created atomically with the suspension.
        children: Child Runs requested by the suspension, if any.

    Example:
        When the chapter Agent pauses for author approval, normalization returns a
        ``Suspended`` value with its saved checkpoint, one HUMAN Wait and no child.
        A Tool pause includes the matching CHILD_RUN Wait and its ``ChildSpec``; the
        Worker commits both with the checkpoint and SUSPEND verdict.
    """

    checkpoint: OutcomeBody
    join_mode: JoinMode
    acceptance: Acceptance
    waits: tuple[WaitRequest, ...]
    children: tuple[ChildSpec, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class Cancelled:
    """The Handler observed the cancellation and stopped.

    Attributes:
        reason: Handler's cancellation detail, empty when no further explanation is
            available.

    Example:
        If the author cancels chapter extraction at a safe boundary, normalization
        returns ``Cancelled("author stopped ch.00012 extraction")`` for the Worker
        to seal as a cancellation outcome.
    """

    reason: str = ""


NormalizedOutcome = Succeeded | Failed | Suspended | Cancelled


# --------------------------------------------------------------------------- #
# The base Adapter
# --------------------------------------------------------------------------- #


@runtime_checkable
class AdapterPorts(Protocol):
    """The only capabilities an Adapter's ``execute`` receives (core model 17.4).

        No SQL connection, no Store, no general lifecycle writer. ``seal`` and ``suspend``
        are deliberately absent: the Adapter returns a native result and the Worker
        normalizes and submits it.

    For a resumed chapter Agent, these ports can read the selected approval
    result and report a stop request. They cannot mutate Run lifecycle state;
    the Worker owns that boundary.

    Example:
        While resuming ``run-novel7-ch12``, the Agent adapter reads the selected
        approval result through this port and checks cancellation at a safe
        boundary; sealing the Run remains a Worker operation.

    """

    def read_result(self, result_ref: str) -> str:
        """Read the canonical JSON body of an immutable result reference.

        Args:
            result_ref: Reference saved in the execution basis, concluded Wait round,
                checkpoint, or selected business result.

        Returns:
            Exact canonical JSON text stored under that reference. This method does not
            decode the business-specific body or mutate the immutable result record.

        Example:
            During ``_AgentAdapterBase._decision`` for ``run-novel7-ch12``, the Agent
            calls ``ports.read_result(prepared.context.wait_result_ref)`` to get the
            concluded round body; its ``selected_result_refs`` names the one approval
            body read next to build the resume decision.
        """
        ...

    def cancellation_requested(self) -> bool:
        """Report whether the Worker's heartbeat has observed a stop request.

        Returns:
            ``True`` after the current Attempt is asked to stop; otherwise ``False``.

        Example:
            A chapter extraction checks this port at safe boundaries. When it becomes
            ``True``, the Handler stops cooperatively and returns a cancelled result.
        """
        ...


@runtime_checkable
class NotificationInbox(Protocol):
    """Optional capability for an Agent Adapter to consume background completions.

    The capability is present only when its registration supplies a context
    appender. Consumption appends recoverable context and marks notifications
    CONSUMED in the same transaction; it does not imply the model has read them.

    Example:
        At a safe chapter-planning boundary, the Agent consumes completed child
        notifications so their completion events enter its durable context before
        it chooses its next action.
    """

    def consume_pending_notifications(self) -> tuple[str, ...]:
        """Consume one bounded, stably ordered batch of pending background completions.

        Returns:
            Tuple of notification IDs marked consumed in the shared context transaction;
            ``()`` when none were pending.

        Example:
            After a child chapter export completes, the Agent consumes its pending
            notification and receives that notification ID; a retry sees no duplicate
            pending item because consumption and context append committed together.
        """
        ...


@runtime_checkable
class ReconciliationPort(Protocol):
    """How a user-turn or owner Agent closes reconciliation obligations (rework D4).

        Present on the ports of MAIN_AGENT and SUBAGENT Adapters only. Every
        submission is made with **this execution's** fence; the command decides
        whether this execution has authority over the obligation (owner while it
        has not terminated, or a strictly later user turn) and refuses otherwise.
        ``reconcile_with_adapter`` additionally decides that authority, and that
        the obligation is OPEN, before the Adapter is queried at all;
        ``submit_evidence`` keeps the command's receipt replay. The Adapter names
        no submitter, binding or target.

    If an external chapter export may have succeeded despite a timeout, the
    owning Run's Adapter queries the recorded target. A later user turn may
    instead submit direct evidence about that same obligation.

    Example:
        For an uncertain chapter export, the owning Adapter queries the saved
        export target; if unavailable, a later user turn can submit evidence
        that the chapter file is present.

    """

    def reconcile_with_adapter(self, reconciliation_id: str) -> bool:
        """
        Ask the obligation Run's own Adapter about the recorded target and submit.

            The Adapter is resolved from the obligation Run's fixed binding through
            this Worker's trusted registry; the query uses the recorded target.

        Args:
            reconciliation_id: Open reconciliation obligation for the
                uncertain effect. for example, the obligation
                created for ``export-run-novel7-ch12``.

        Returns:
            ``True`` when the bound Adapter returned evidence that was
            submitted; ``False`` when the affected service could not answer,
            which leaves the obligation open.

        Example:
            Querying the chapter export obligation through its fixed Adapter
            returns ``True`` only when the export target supplies evidence;
            an unavailable target returns ``False`` and is not treated as
            proof that the export failed.


        """
        ...

    def submit_evidence(self, reconciliation_id: str, evidence: ResolutionEvidence) -> None:
        """
        Submit evidence this execution obtained itself (e.g. a person's answer).

        Args:
            reconciliation_id: Open obligation being closed. for example, the chapter-12 export obligation.
            evidence: Evidence about that obligation's recorded target. a user may confirm that the exported
                chapter is present in the destination workspace.

        Returns:
            ``None`` after the evidence has been submitted under this
            execution's fence; unauthorized or stale submitters are rejected
            by the command.

        Example:
            A later user turn can submit evidence that chapter 12 is present at
            the recorded export destination; the command records it against
            that open obligation without accepting a caller-supplied target.


        """
        ...


@runtime_checkable
class ExecutionAdapter(Protocol[PreparedT, NativeT]):
    """
    One registered Adapter version (core model 17.1).

    Attributes:
        kind: Run kind this adapter handles. the chapter
            extraction adapter is registered as ``RunKind.MAIN_AGENT``.
        adapter_id: Trusted registry identity for this implementation. the MAIN_AGENT registration uses its configured constant
            ``MAIN_AGENT_ID``.
        adapter_version: Exact implementation version fixed on newly admitted
            Runs. recovery continues using the version stored
            in the Run's binding.
        contract: Declared capability upper bound. for example, the MainAgent contract describes its checkpoint,
            effects, and cancellation guarantees.
        transport_retry_limit: Maximum retries for transport failures inside
            one ``execute`` call. zero means a
            chapter attempt is not retried at this layer. The count does not
            add a Run recovery attempt (AD15).

    A MainAgent adapter first validates a chapter Run's immutable input and
    authorization in ``prepare``; ``execute`` runs that one attempt; and
    ``normalize`` maps its ``AgentResult`` to exactly one durable outcome.
    Transport retries remain bounded inside that execution and do not create a
    new Run attempt.

    Example:
        The chapter MainAgent adapter returns ``Succeeded`` for a completed
        extraction and ``Suspended`` with a checkpoint and approval Wait when
        it needs a user decision.


    """

    kind: RunKind
    adapter_id: str
    adapter_version: str
    contract: SafetyContract
    transport_retry_limit: int

    def prepare(self, context: ExecutionContext) -> PreparedT:
        """
        Verify the fixed basis and assemble the execution snapshot.

            Runs before T2. Touches no business port.

        Args:
            context: Fixed execution basis for the claimed attempt. the chapter-12 adapter verifies its
                saved prompt digest and session/turn authorization here.

        Returns:
            Adapter-specific prepared snapshot consumed by ``execute``. For a
            first chapter attempt it records that no checkpoint resume is
            needed; for a continuation it carries the exact resume decision
            inputs.

        Raises:
            AdapterRejected: If identity, authorization, digests or fence do not
            match what was fixed.

        Example:
            On a valid first chapter attempt, ``prepare(context)`` returns the
            prepared snapshot without calling the Agent or any business Tool.
            A changed input digest is refused before execution.


        """
        ...

    def execute(
        self, prepared: PreparedT, ports: AdapterPorts
    ) -> NativeT | Awaitable[NativeT]:
        """
        Call the real Handler.

        Args:
            prepared: Adapter-specific snapshot returned from preparation.
                it contains the fixed basis this one
                attempt is allowed to execute.
            ports: Capabilities granted to the Handler for this attempt. a MainAgent adapter uses them to read a
                selected continuation result and consume pending notifications.

        Returns:
            Native Handler result, either directly or as an awaitable. A
            completed MainAgent call returns ``AgentResult(status="completed")``;
            an approval pause returns a suspended result with its checkpoint.

        Example:
            Executing the prepared chapter attempt returns its Agent result; it
            does not itself commit the durable Run transition, which remains
            the Worker/control-plane responsibility.


        """
        ...

    def normalize(self, native: NativeT) -> NormalizedOutcome:
        """
        Map a native result onto the closed outcome union.

        Args:
            native: Native return value from this adapter's Handler. for a MainAgent adapter it is an ``AgentResult``.

        Returns:
            Exactly one member of the closed durable outcome union. A completed
            chapter Agent result becomes ``Succeeded``; a suspended one becomes
            ``Suspended`` with checkpoint and Wait requests.

        Raises:
            UnknownNativeResult: For a return outside the closed union.

        Example:
            Normalizing ``AgentResult(status="completed")`` yields
            ``Succeeded``; normalizing ``AgentResult(status="aborted")``
            yields ``Cancelled``.


        """
        ...


# --------------------------------------------------------------------------- #
# Optional capabilities — separate protocols, never empty stubs
# --------------------------------------------------------------------------- #


@runtime_checkable
class CheckpointResumption(Protocol):
    """An Adapter that can resume exactly from an accepted checkpoint.

    For the chapter-12 MainAgent adapter, the accepted checkpoint must name
    ``run-novel7-ch12``. A checkpoint for another Run is rejected rather than
    applied to this attempt.

    Example:
        The worker restores the chapter-12 checkpoint only after the adapter
        verifies its saved Run ID and exact version.

    """

    def validate_checkpoint(self, context: ExecutionContext, checkpoint_json: str) -> None:
        """
        Refuse a checkpoint this Adapter cannot resume exactly.

        Args:
            context: Basis for the Run being resumed. for example, its Run ID is
                ``"run-novel7-ch12"``.
            checkpoint_json: Serialized accepted checkpoint.
                string; its decoded ``run_id`` must equal the context Run ID.

        Raises:
            AdapterRejected: If the checkpoint does not belong to this Run or
            version.

        Returns:
            ``None`` after confirming the checkpoint belongs to the same Run
            and adapter version.

        Example:
            A checkpoint naming ``run-novel7-ch12`` passes for that context; a
            checkpoint naming ``run-novel7-ch11`` raises ``AdapterRejected``.



        """
        ...


class RemoteCancelResult(enum.StrEnum):
    """Closed evidence a remote cancellation request produces (AD13).

    Example:
        A provider confirms the stop request for chapter export job
        ``export-ch12`` with ``RemoteCancelResult.CONFIRMED``; an unavailable
        provider yields ``UNKNOWN`` instead.

    """

    CONFIRMED = "CONFIRMED"
    REFUSED = "REFUSED"
    UNKNOWN = "UNKNOWN"


class RemoteStopState(enum.StrEnum):
    """Closed state of the remote work named by a persisted target.

    Example:
        A later query reports ``RemoteStopState.STOPPED`` only after the
        provider confirms that chapter export job ``export-ch12`` ended.

    """

    STOPPED = "STOPPED"
    RUNNING = "RUNNING"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class RemoteStopFinding:
    """A read-only observation about exactly one remote target.

Attributes:
    state: ``RemoteStopState`` for the queried work. Only ``STOPPED`` proves it
        is no longer running.
    observed_target: Canonical identity of the target actually queried.
    detail_json: Canonical provider evidence, defaulting to ``"{}"`` when none
        is available.

Example:
    A provider confirms that job ``export-ch12`` on ``writer-7`` stopped. The
    adapter returns ``RemoteStopFinding(RemoteStopState.STOPPED, '{"provider":"writer-7","job_id":"export-ch12"}', '{"status":"stopped"}')``.
    A ``RUNNING`` or ``UNKNOWN`` finding does not prove the export is safe to
    retry.
    """

    state: RemoteStopState
    observed_target: str
    detail_json: str = "{}"


@runtime_checkable
class RemoteStopControl(Protocol):
    """Host-replayable stop control bound only to a durable target identity.

        ``remote_stop_target`` is pure and deterministic over immutable Run input.
        ``request_remote_stop`` may be called after the Worker exits, from another
        host, and any number of times. Repetition has the effect of one stop request;
        it never starts, replays, or changes business work. A stopped or absent
        target produces a typed result rather than an exception. Query is read-only;
        only ``STOPPED`` proves that the remote work is no longer running.

    A timed-out chapter export records a stable target identity. Repeated stop
    requests target only that export job; querying the same target reports
    STOPPED, RUNNING, or UNKNOWN without replaying the export.

    Example:
        After a stop request for ``export-ch12``, a query returning
        ``RemoteStopState.STOPPED`` establishes that the remote job ended; an
        ``UNKNOWN`` result leaves reconciliation unresolved.

    """

    def remote_stop_target(self, input_json: str) -> EffectTarget:
        """
        Return the stable remote target named by the Run input.

        Args:
            input_json: Immutable Run input that identifies the remote job.
                the chapter export input records provider
                and job IDs used to stop that exact export.

        Returns:
            Stable ``EffectTarget`` for the remote job. Recomputing from the
            same immutable input returns the same target identity.

        Example:
            For an input naming export job ``export-ch12`` on provider
            ``writer-7``, the returned target identity names those same IDs;
            it is independent of mutable provider state.


        """
        ...

    def request_remote_stop(self, target_identity_json: str) -> RemoteCancelResult:
        """
        Idempotently ask only the persisted target to stop.

        Args:
            target_identity_json: Persisted identity of the remote job to stop.
                for example,
                ``{"provider": "writer-7", "job_id": "export-ch12"}``.

        Returns:
            ``CONFIRMED`` when the provider confirms a stop, ``REFUSED`` when
            it rejects the request, or ``UNKNOWN`` when the request outcome
            cannot be established.

        Example:
            A repeated request for chapter export job ``export-ch12`` may
            return ``RemoteCancelResult.CONFIRMED``; it never starts a second
            export job.


        """
        ...

    def query_remote_stop(self, target_identity_json: str) -> RemoteStopFinding:
        """Read whether the exact persisted remote target has stopped.

        Args:
            target_identity_json: Canonical identity recorded for the uncertain effect.

        Returns:
            ``RemoteStopFinding`` for that exact target. Only ``STOPPED`` proves the
            remote work ended; ``RUNNING`` and ``UNKNOWN`` leave the obligation open.

        Example:
            After asking provider ``writer-7`` to stop export job ``export-ch12``, a
            query returns a finding for that same target. ``UNKNOWN`` does not authorize
            a retry or close reconciliation.
        """
        ...


@dataclass(frozen=True, slots=True)
class EffectFinding:
    """Evidence returned by reconciliation for the recorded outside-effect target.

    Attributes:
        resolution: Closed ``ReconciliationResolutionKind`` when evidence supports
            a conclusion, or ``None`` when the target did not answer.
        observed_target: Canonical identity actually queried; it must match the
            reconciliation obligation.
        detail_json: Canonical provider evidence; defaults to ``"{}"`` when absent.

    Example:
        A chapter-export service confirming ``ch.00012`` is present returns an
        ``EffectFinding`` for the recorded target with its supported closed
        resolution. If the service is unreachable, ``resolution=None`` leaves the
        obligation open.
    """

    resolution: ReconciliationResolutionKind | None
    observed_target: str
    detail_json: str = "{}"


@runtime_checkable
class EffectReconciliation(Protocol):
    """An Adapter that can query an affected target by stable business identity.

    For a chapter export with uncertain completion, the Adapter queries the
    recorded workspace/job identity and reports evidence. It does not decide
    whether to retry or close the Run.

    Example:
        A query can establish that chapter 12 exists at the export destination;
        a service timeout produces no resolution and does not close the
        obligation.

    """

    def query_effect(self, target_identity_json: str) -> EffectFinding:
        """
        Look at the target an uncertain effect names.

            It only reports. It cannot approve a retry, close a mismatched
            obligation or revive a Run (core model 17.6).

        Args:
            target_identity_json: Reconciliation's persisted target identity.
                for example, it names the chapter-12 export
                job and destination workspace.

        Returns:
            ``EffectFinding`` describing the recorded target; no response is
            represented with ``resolution=None`` rather than inferred as
            success or failure.

        Example:
            Querying the chapter-12 export target can report that its file is
            present, absent, or unknown. Only returned evidence is submitted;
            the query itself never approves a retry.


        """
        ...
