"""Who may close a reconciliation obligation, and who can do so right now (rework D4).

Authority comes only from an execution that presents its fence and is **live**
— never from a name in the request (ADR-0029 §19). Two closed forms exist:

* ``OwnerExecution`` — the live execution of the obligation Run's owner, while
  that owner has not terminated;
* ``SessionAgentExecution`` — the live execution of a user-turn Agent Run of the
  same session (root MAIN_AGENT whose turn origin was verified at creation and
  still holds), whose user message is **strictly later** than the obligation,
  when the obligation has no owner or its owner has terminated.

:func:`live_execution` is the one definition of "a live execution": the Run is
RUNNING, the fence names its current RUNNING Attempt with the same worker and
lease epoch, and the lease has not expired. The submission command and the P6
``closer`` projection both call it; there is no second implementation.

Two entry points use these rules differently (re-acceptance round 2):

* the effect-query path (``WorkerCommandPort.reconcile_with_adapter``) calls
  :func:`authorize_before_query` **before** the Adapter is asked anything: the
  obligation must be OPEN and the execution live and authorized, so no caller
  without authority can make an outside query happen; the submission that
  follows is authorized again in its own transaction;
* the evidence path (``submit_evidence``) only derives the form with
  :func:`authority_form` and leaves everything to the command, which answers an
  identical resubmission from its receipt first — an obligation already
  resolved, a fence already expired — and authorizes only a first submission.

Trust level: a guardrail for trusted code, not authentication (see
``session_authority``).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from durable_control.errors import FenceRejected, PreconditionFailed
from durable_control.model.enums import AttemptStage, RunKind, RunStage
from durable_control.model.reconciliation import ReconciliationCloser
from durable_control.persistence import internals, session_authority
from durable_control.persistence.internals import WorkerFence

_RUNNING = frozenset({AttemptStage.RUNNING})


@dataclass(frozen=True, slots=True)
class OwnerExecution:
    """Authority presented by the live execution of the obligation Run's owner.

    Attributes:
        fence: Current ``WorkerFence`` for the owner Run's Attempt; ``authorize``
            checks its Run/Attempt binding, epochs, stage and lease.

    Example:
        While ``run-novel7-main`` is actively executing and owns chapter Run
        ``run-novel7-ch12-export``, reconciliation submission carries the parent's
        current Worker fence as ``OwnerExecution``; an expired fence is rejected."""

    fence: WorkerFence


@dataclass(frozen=True, slots=True)
class SessionAgentExecution:
    """Authority presented by a live Agent Run from a later user turn in the same session.

    Attributes:
        fence: Current ``WorkerFence`` for the candidate top-level MainAgent Run.

    Example:
        After the chapter owner Run is TERMINAL, a later author turn's live MainAgent
        fence can close its open effect obligation; an Agent from the original turn
        does not qualify."""

    fence: WorkerFence


#: The closed set of authorities a reconciliation submission may present.
ReconciliationAuthority = OwnerExecution | SessionAgentExecution


@dataclass(frozen=True, slots=True)
class HumanDecision:
    """Credential naming the session event written by the trusted application entry for a human reconciliation decision.

    Attributes:
        session_id: Session in which the trusted application appended the decision event.
        submitted_event_id: Immutable ``EffectDecisionSubmitted`` id; the durable
            command reads the actor and answer from that event.

    Example:
        The Q23 caller appends the event for ``run-1-recon`` in ``session-1`` and
        passes ``HumanDecision("session-1", event_id)``; it does not pass a separate
        answer or actor that could disagree with the event."""

    session_id: str
    submitted_event_id: str


#: Owner stages from which the owner can never again close an obligation: a
#: Run in them never returns to READY, RUNNING or WAITING (Q23 design §4.2), and
#: :func:`live_execution` requires RUNNING.
OWNER_RELEASED_STAGES: frozenset[RunStage] = frozenset(
    {RunStage.CANCELLING, RunStage.FINALIZING, RunStage.TERMINAL}
)


def human_decision_refusal(
    connection: sqlite3.Connection, occurrence: sqlite3.Row
) -> str | None:
    """Return the first state reason that blocks a new human decision.

    This gate does not authorize a worker; it checks that a first human disposition
    is open to the user after the owning Run and any owner have released it.

    Args:
        connection: Caller-owned transaction for reconciliation, Run, Session and
            ownership reads.
        occurrence: Persisted reconciliation row being considered.

    Returns:
        Refusal text when the row is not OPEN, its Session is archived, the
        obligation Run is not TERMINAL, or a non-released owner may still close it;
        otherwise ``None``.

    Example:
        In the Q23 ``run-1-recon`` flow, a terminal obligation in unarchived
        ``session-1`` with no active owner returns ``None``; archiving that Session
        returns an archived-session refusal."""
    if str(occurrence["state"]) != "OPEN":
        return f"reconciliation {occurrence['reconciliation_id']!r} is not OPEN"
    obligation_run = internals.load_run_row(connection, str(occurrence["run_id"]))
    if session_authority.session_archived(connection, str(obligation_run["session_id"])):
        return f"session {obligation_run['session_id']!r} is archived"
    if RunStage(str(obligation_run["stage"])) is not RunStage.TERMINAL:
        return f"run {obligation_run['run_id']!r} is not TERMINAL"
    owner = _owner_row(connection, str(obligation_run["run_id"]))
    if owner is not None and RunStage(str(owner["stage"])) not in OWNER_RELEASED_STAGES:
        return f"owner {owner['run_id']!r} may still close it"
    return None


def remote_stop_waivable(
    *, reason: str, stage: str, cancellation: str,
    verdict: str | None, terminal_reason: str | None,
) -> bool:
    """Apply the terminal verdict gate for waiving remote-stop uncertainty.

    Args:
        reason: Persisted reconciliation reason code.
        stage: Persisted Run stage.
        cancellation: Run cancellation capability.
        verdict: Persisted Run verdict, or ``None`` when no verdict exists.
        terminal_reason: Persisted terminal reason, or ``None`` when absent.

    Returns:
        ``False`` for every non-TERMINAL Run. For a terminal Run, unrelated effect
        doubts and non-confirmable remote stops are waivable; a
        REMOTE_CONFIRMABLE stop is waivable only with FAILURE and
        REMOTE_STOP_UNCONFIRMED.

    Example:
        A best-effort chapter Worker stop can be waived after terminalization; a
        confirmable stop stays ineligible until terminal verdict FAILURE records
        REMOTE_STOP_UNCONFIRMED."""
    if RunStage(stage) is not RunStage.TERMINAL:
        return False
    if reason != "REMOTE_UNCONFIRMED":
        return True
    return cancellation != "REMOTE_CONFIRMABLE" or (
        verdict == "FAILURE" and terminal_reason == "REMOTE_STOP_UNCONFIRMED"
    )


def live_execution(
    connection: sqlite3.Connection, fence: WorkerFence, *, now_us: int
) -> tuple[sqlite3.Row, sqlite3.Row]:
    """Verify that a Worker fence names a RUNNING Run and Attempt with a live lease.

    Args:
        connection: Caller-owned transaction containing the Run and Attempt rows.
        fence: Submitted Worker, Run, Attempt and epoch identity.
        now_us: Injected clock instant used for the inclusive lease-expiry check.

    Returns:
        Pair ``(run_row, attempt_row)`` after the shared Worker fence and Run stage
        checks pass.

    Raises:
        FenceRejected: Any fence component is stale, either execution is not RUNNING,
            or the lease expiry is less than or equal to ``now_us``.
        PreconditionFailed: The referenced Run or Attempt does not exist.

    Example:
        If the chapter Worker lease expires at ``5_000_000``, its fence is live at
        ``4_999_999`` and rejected at exactly ``5_000_000``."""
    run_row, attempt_row = internals.require_worker_fence(
        connection, fence, allowed_stages=_RUNNING
    )
    if RunStage(str(run_row["stage"])) is not RunStage.RUNNING:
        raise FenceRejected(f"run {fence.run_id!r} is {run_row['stage']}, not RUNNING")
    if int(attempt_row["lease_expires_at_us"]) <= now_us:
        raise FenceRejected(f"the lease of attempt {fence.attempt_id!r} has expired")
    return run_row, attempt_row


def has_live_execution(connection: sqlite3.Connection, run_row: sqlite3.Row, *, now_us: int) -> bool:
    """Check whether a Run has a current Attempt with a live Worker fence.

    Args:
        connection: Caller-owned transaction used to load the current Attempt.
        run_row: Persisted Run row whose ``current_attempt_id`` is checked.
        now_us: Injected instant used to test the lease deadline.

    Returns:
        ``False`` when the Run has no current Attempt or its reconstructed fence is
        stale/expired; ``True`` when ``live_execution`` verifies it. A missing row
        referenced by ``current_attempt_id`` still raises its precondition error.

    Example:
        Reconciliation projection marks ``run-novel7-main`` OWNER_ACTIVE only when
        its current Attempt is RUNNING and its lease expires after ``now_us``; an
        expired lease makes this helper return ``False``."""
    attempt_id = run_row["current_attempt_id"]
    if attempt_id is None:
        return False
    attempt_row = internals.load_attempt_row(connection, str(attempt_id))
    fence = WorkerFence(
        run_id=str(run_row["run_id"]),
        attempt_id=str(attempt_id),
        run_execution_epoch=int(attempt_row["run_execution_epoch"]),
        worker_id=str(attempt_row["worker_id"]),
        lease_epoch=int(attempt_row["lease_epoch"]),
    )
    try:
        live_execution(connection, fence, now_us=now_us)
    except FenceRejected:
        return False
    return True


def authorize(
    connection: sqlite3.Connection,
    authority: ReconciliationAuthority,
    occurrence: sqlite3.Row,
    *,
    now_us: int,
) -> str:
    """Authorize the submitted execution and derive its closer identity from stored rows.

    Args:
        connection: Caller-owned transaction for ownership, Run and Attempt checks.
        authority: Closed authority variant carrying the candidate Worker's fence.
        occurrence: Persisted reconciliation row being submitted.
        now_us: Injected instant used for the execution lease check.

    Returns:
        Trusted ``submitted_by`` identity: ``owner:<run>/<attempt>`` for the live
        owner, or ``turn:<turn>@<origin>/<attempt>`` for a verified later-turn Agent.

    Raises:
        FenceRejected: Presented Worker fence or lease is no longer live.
        PreconditionFailed: Owner relation is absent/mismatched, owner has not
            released the obligation, or the candidate is not a verified later
            top-level Agent in the same Session.

    Example:
        While ``run-novel7-main`` owns ``run-novel7-ch12-export``, its live Attempt
        gets an owner identity; after that owner is TERMINAL, only a later user
        turn's live MainAgent gets the turn-based identity."""
    obligation_run = internals.load_run_row(connection, str(occurrence["run_id"]))
    owner = _owner_row(connection, str(obligation_run["run_id"]))
    run_row, attempt_row = live_execution(connection, authority.fence, now_us=now_us)
    if isinstance(authority, OwnerExecution):
        if owner is None:
            raise PreconditionFailed("the obligation's Run has no owner")
        if RunStage(str(owner["stage"])) is RunStage.TERMINAL:
            raise PreconditionFailed(
                "the owner has terminated; the obligation passed to a later user turn"
            )
        if str(run_row["run_id"]) != str(owner["run_id"]):
            raise PreconditionFailed("the submitter is not the obligation's owner")
        return f"owner:{run_row['run_id']}/{attempt_row['attempt_id']}"
    if owner is not None and RunStage(str(owner["stage"])) is not RunStage.TERMINAL:
        raise PreconditionFailed("the obligation's owner has not terminated; only it may close it")
    _require_later_turn_agent(connection, run_row, obligation_run, occurrence)
    return (
        f"turn:{run_row['turn_id']}@{run_row['turn_origin_revision']}"
        f"/{attempt_row['attempt_id']}"
    )


def authority_form(
    connection: sqlite3.Connection, fence: WorkerFence, reconciliation_id: str
) -> ReconciliationAuthority:
    """Select the authority variant from the persisted owner edge.

    This is classification only: it does not check the fence, lease, Run stage, or
    whether a later Agent is eligible. Call ``authorize`` before accepting a write.

    Args:
        connection: Caller-owned transaction used to load the obligation and owner edge.
        fence: Candidate execution fence to classify.
        reconciliation_id: Obligation whose stored Run determines its owner.

    Returns:
        ``OwnerExecution`` when ``fence.run_id`` is the stored owner Run;
        ``SessionAgentExecution`` otherwise.

    Raises:
        PreconditionFailed: No reconciliation row exists for the supplied id.

    Example:
        For ``run-novel7-ch12-export``, the stored parent Run's fence classifies as
        ``OwnerExecution``; the next-turn MainAgent's fence classifies as
        ``SessionAgentExecution`` and still needs the full ``authorize`` checks."""
    occurrence = _occurrence_row(connection, reconciliation_id)
    owner = _owner_row(connection, str(occurrence["run_id"]))
    if owner is not None and str(owner["run_id"]) == fence.run_id:
        return OwnerExecution(fence)
    return SessionAgentExecution(fence)


def authorize_before_query(
    connection: sqlite3.Connection, fence: WorkerFence, reconciliation_id: str, *, now_us: int
) -> ReconciliationAuthority:
    """Authorize an execution before it queries the external effect target.

    Args:
        connection: Caller-owned transaction for obligation and authority reads.
        fence: Current fence for the prospective query executor.
        reconciliation_id: OPEN obligation whose exact target will be queried.
        now_us: Injected instant used for Worker lease validation.

    Returns:
        Validated ``OwnerExecution`` or ``SessionAgentExecution`` to carry into the
        later result submission.

    Raises:
        PreconditionFailed: Obligation is absent/closed or execution lacks authority.
        FenceRejected: Fence is stale, execution is not RUNNING, or lease expired.

    Example:
        Before checking whether the invoice-42 effect for ``run-1-recon`` occurred,
        the live owner Worker authorizes this exact OPEN row; once it is resolved,
        the helper rejects the query before an outside lookup is made."""
    occurrence = _occurrence_row(connection, reconciliation_id)
    if str(occurrence["state"]) != "OPEN":
        raise PreconditionFailed(
            f"reconciliation {reconciliation_id!r} is already resolved; nothing to query"
        )
    authority = authority_form(connection, fence, reconciliation_id)
    authorize(connection, authority, occurrence, now_us=now_us)
    return authority


def closer_of(connection: sqlite3.Connection, occurrence: sqlite3.Row, *, now_us: int) -> ReconciliationCloser:
    """Project who may close an open obligation, applying archive and waiver precedence.

    Args:
        connection: Caller-owned transaction for Session, Run, ownership, waiver
            and fence reads.
        occurrence: Persisted reconciliation row being projected.
        now_us: Injected instant used to check live owner and later-turn Agent leases.

    Returns:
        ``ReconciliationCloser``: ARCHIVED_SESSION (unless waived), WAIVED_UNKNOWN,
        AWAITING_OWNER_TERMINATION, OWNER_ACTIVE, AWAITING_OWNER_EXECUTION,
        SESSION_AGENT_ACTIVE, or AWAITING_SESSION_TURN according to stored state.

    Example:
        An unwaived open obligation in archived ``session-1`` projects
        ARCHIVED_SESSION; if it has a waiver row, it projects WAIVED_UNKNOWN and
        remains OPEN rather than becoming resolved."""
    obligation_run = internals.load_run_row(connection, str(occurrence["run_id"]))
    session_id = str(obligation_run["session_id"])
    waived = is_waived(connection, str(occurrence["reconciliation_id"]))
    if session_authority.session_archived(connection, session_id) and not waived:
        return ReconciliationCloser.ARCHIVED_SESSION
    if waived:
        return ReconciliationCloser.WAIVED_UNKNOWN
    owner = _owner_row(connection, str(obligation_run["run_id"]))
    if owner is not None:
        stage = RunStage(str(owner["stage"]))
        if stage in OWNER_RELEASED_STAGES and stage is not RunStage.TERMINAL:
            return ReconciliationCloser.AWAITING_OWNER_TERMINATION
        if stage is not RunStage.TERMINAL:
            if has_live_execution(connection, owner, now_us=now_us):
                return ReconciliationCloser.OWNER_ACTIVE
            return ReconciliationCloser.AWAITING_OWNER_EXECUTION
    candidates = connection.execute(
        """
        SELECT * FROM durable_runs
         WHERE session_id = ? AND kind = ? AND created_by_run_id IS NULL
           AND turn_origin_revision > ? AND stage = ? AND run_id <> ?
         ORDER BY run_id
        """,
        (
            session_id,
            str(RunKind.MAIN_AGENT),
            int(occurrence["opened_at_session_revision"]),
            str(RunStage.RUNNING),
            str(obligation_run["run_id"]),
        ),
    ).fetchall()
    for candidate in candidates:
        if not has_live_execution(connection, candidate, now_us=now_us):
            continue
        try:
            _require_later_turn_agent(connection, candidate, obligation_run, occurrence)
        except PreconditionFailed:
            continue
        return ReconciliationCloser.SESSION_AGENT_ACTIVE
    return ReconciliationCloser.AWAITING_SESSION_TURN


def is_waived(connection: sqlite3.Connection, reconciliation_id: str) -> bool:
    """Check for a persisted human waiver without changing obligation state.

    Args:
        connection: Caller-owned transaction used to query waiver records.
        reconciliation_id: Stable identity of the reconciliation obligation.

    Returns:
        ``True`` when a waiver row exists; the reconciliation itself still remains OPEN.

    Example:
        After Q23 ``run-1-recon`` receives the ``effect-waiver/v1`` answer,
        ``is_waived`` returns ``True`` while the read projection continues to show
        its invoice-42 outcome as unknown."""
    return (
        connection.execute(
            "SELECT 1 FROM durable_reconciliation_waivers WHERE reconciliation_id = ?",
            (reconciliation_id,),
        ).fetchone()
        is not None
    )


def _occurrence_row(connection: sqlite3.Connection, reconciliation_id: str) -> sqlite3.Row:
    """Load the persisted obligation row needed by an authority check.

    Args:
        connection: Caller-owned transaction reading durable reconciliation rows.
        reconciliation_id: Stable obligation id to retrieve.

    Returns:
        The selected ``sqlite3.Row`` from ``durable_reconciliations``.

    Raises:
        PreconditionFailed: No row exists for this reconciliation id.

    Example:
        ``authorize_before_query`` loads ``run-1-recon`` here before checking that
        the invoice-42 obligation remains OPEN and the querying Worker is live."""
    row = connection.execute(
        "SELECT * FROM durable_reconciliations WHERE reconciliation_id = ?", (reconciliation_id,)
    ).fetchone()
    if row is None:
        raise PreconditionFailed(f"no reconciliation {reconciliation_id!r}")
    return row


def _owner_row(connection: sqlite3.Connection, run_id: str) -> sqlite3.Row | None:
    """Follow the stored ownership edge from a child Run to its owner row.

    Args:
        connection: Caller-owned transaction used for the ownership and Run read.
        run_id: Owned Run whose ``owner_run_id`` is being resolved.

    Returns:
        Owner ``sqlite3.Row`` when an edge exists, or ``None`` for a top-level Run.

    Example:
        Looking up the owner of ``run-novel7-ch12-export`` returns its MainAgent Run
        while the ownership edge remains stored, including after the edge is released.
    """
    return connection.execute(
        """
        SELECT r.* FROM durable_run_ownership AS o
          JOIN durable_runs AS r ON r.run_id = o.owner_run_id
         WHERE o.owned_run_id = ?
        """,
        (run_id,),
    ).fetchone()


def _require_later_turn_agent(
    connection: sqlite3.Connection,
    run_row: sqlite3.Row,
    obligation_run: sqlite3.Row,
    occurrence: sqlite3.Row,
) -> None:
    """Verify the candidate is a top-level MainAgent from a later Session turn.

    This checks recorded origin and Run relationships, not Worker liveness; callers
    separately validate the candidate's ``WorkerFence``.

    Args:
        connection: Caller-owned transaction for Session origin and Run reads.
        run_row: Candidate MainAgent Run presenting ``SessionAgentExecution``.
        obligation_run: Run owning the reconciliation obligation.
        occurrence: Reconciliation row recording its opened Session revision.

    Returns:
        ``None`` when the candidate is a recorded later user-turn MainAgent.

    Raises:
        PreconditionFailed: Candidate is not a top-level MainAgent, lacks turn
            origin/id, belongs to another Session, is the obligation Run itself, or
            its origin is not later than the obligation's opened revision.

    Example:
        After the owner of ``run-novel7-ch12-export`` terminates, a top-level
        MainAgent from a later turn in that Session may close its obligation; a
        same-turn child Agent is refused."""
    origin = run_row["turn_origin_revision"]
    if (
        RunKind(str(run_row["kind"])) is not RunKind.MAIN_AGENT
        or run_row["created_by_run_id"] is not None
        or origin is None
        or run_row["turn_id"] is None
    ):
        raise PreconditionFailed("the submitter is not a verified user-turn Agent Run")
    if str(run_row["session_id"]) != str(obligation_run["session_id"]):
        raise PreconditionFailed("the submitter belongs to another session")
    if str(run_row["run_id"]) == str(obligation_run["run_id"]):
        raise PreconditionFailed("a Run cannot close its own obligation")
    if int(origin) <= int(occurrence["opened_at_session_revision"]):
        raise PreconditionFailed(
            "the submitter's turn began before the obligation opened; only a later turn may close it"
        )
    session_authority.verify_recorded_origin(
        connection, str(run_row["session_id"]), str(run_row["turn_id"]), int(origin)
    )
