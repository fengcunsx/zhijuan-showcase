"""Retire a workspace's legacy durable tables, or install v2 on a session-only database.

The offline tool of the phase-6 pre-check C.1 (rulings D1, D2-A, D3, Q20, Q21,
Q22). Production startup never rewrites an existing database; a workspace whose
database the startup classifier refused comes here, run by the user, once.

Modes:

* ``RETIRE`` — a legacy durable database. Unfinished legacy Runs are **not**
  migrated. The legacy tables are dropped, the session side is closed with
  existing event types only (plus ``ApprovalInvalidated``, ruling Q20) so the
  reduced state no longer points at a Run that could be resumed, the v2 schema
  is installed, and the audit table keeps the locked snapshot in full —
  including every unfinished legacy fact — so nothing unresolved is lost
  from the database (ruling Q22). Journal rows are never written: an
  operation whose effect is unknown stays unknown.
* ``INSTALL_ONLY`` — a session-only database: install the v2 schema and record
  the audit, after the same backup (ruling D3).

Order, each step stopping everything without writing if it fails:

1. a pre-report from a read-only connection (for information only);
2. the user's statement that nothing else uses the database (the tool cannot
   prove it);
3. connection A takes the write lock and writes nothing yet;
4. the report is read again under the lock and must equal the pre-report;
   from here on only this *locked snapshot* counts;
5. every non-REAPED legacy Group needs reboot evidence (ruling Q21): every
   legacy instant precedes this machine's boot by a margin. There is no
   override;
6. a second connection, in a child process under a deadline, takes the backup,
   which is checked for integrity and compared with A's logical view;
7. the user confirms the locked snapshot's numbers;
8. one transaction on A: drop, session batches, install, audit; commit.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from control_plane.database import ControlDatabase
from control_plane.logical_state import logical_state_of, read_logical_state
from durable_control.schema.bootstrap import install_participant
from main_agent.durable_v2.persistence.database_kind import DatabaseKind, classify_workspace_database
from main_agent.durable_v2.persistence.legacy_retirement import (
    BackupFailed,
    LegacySnapshot,
    bounded_backup,
    canonical,
    drop_legacy_tables_participant,
    open_locked,
    open_reader,
    read_snapshot,
)
from main_agent.events import EventType, SessionEventDraft, SessionReducer
from main_agent.models import ApprovalStatus, SessionState, TaskStatus
from main_agent.persistence.primitives import utc_now
from main_agent.persistence.retirement_audit import RetirementRecord, record_retirement_participant
from main_agent.persistence.session_events import SessionEventLog
from main_agent.persistence.session_state import SessionStateRepository
from main_agent.session_store import SessionStore

#: Actor of every event the tool appends.
ACTOR = "legacy-retirement"
#: Reason every appended event carries.
REASON = "legacy_durable_run_retired"
#: Margin between the newest legacy instant and this machine's boot (ruling Q21).
BOOT_MARGIN_S = 300.0
#: Task statuses whose work depended on a retired Run.
_WORKING = frozenset({TaskStatus.CLAIMED, TaskStatus.RUNNING, TaskStatus.PAUSED})


class Mode(StrEnum):
    """Select the offline operation for a preflight-classified workspace: RETIRE handles legacy durable tables; INSTALL_ONLY installs v2 on a session-only database.

    Example:
        When preflight returns ``DatabaseKind.LEGACY_DURABLE``, the CLI selects ``Mode.RETIRE``."""

    RETIRE = "RETIRE"
    INSTALL_ONLY = "INSTALL_ONLY"


class RetirementRefused(RuntimeError):
    """The tool refused before writing anything.

    Example:
        The offline retirement command raises this when preflight or locked
        evidence does not justify dropping legacy tables; no retirement write
        is committed.
    """


class SnapshotChanged(RuntimeError):
    """The locked snapshot differs from the pre-report; start again from step 1.

    Example:
        The locked snapshot no longer matches the report shown to the operator;
        restart preflight and confirmation from the first step.
    """


@dataclass(frozen=True)
class Report:
    """Capture the precise snapshot and session-closing event batches shown for operator confirmation.

    Args:
        mode: RETIRE for legacy durable storage or INSTALL_ONLY for a session-only database.
        database: Resolved workspace database path being inspected.
        locked: Whether connection A held the write lock while reading; only locked reports may be committed.
        snapshot: LegacySnapshot of table names, session revisions, unresolved legacy facts, and timing.
        batches: Ordered per-session SessionEventDraft tuples closing references to retired Runs.
        evidence: Reboot proof for any unreaped legacy group, or None when none required proof.
        backup_path: Verified backup path after backup succeeds, otherwise None.

    Example:
        The locked RETIRE report shows unresolved Run/effect counts, planned session events, reboot evidence when needed, and the verified backup path before confirmation."""

    mode: Mode
    database: Path
    locked: bool
    snapshot: LegacySnapshot
    batches: Mapping[str, tuple[SessionEventDraft, ...]]
    evidence: Mapping[str, Any] | None = None
    backup_path: Path | None = None

    def counts(self) -> dict[str, int]:
        """Return the six numeric values the user must repeat to confirm this locked report.

        Returns:
            Mapping of non-terminal Runs, unreaped groups, open blockers, unknown-effect operations, sessions closed, and total appended session events.

        Example:
            A report with one affected session and two planned events has ``sessions_closed == 1`` and ``session_events_appended == 2`` in the returned mapping."""
        return {
            "non_terminal_legacy_runs": len(self.snapshot.non_terminal_runs),
            "unreaped_legacy_groups": len(self.snapshot.unreaped_groups),
            "open_legacy_blockers": len(self.snapshot.open_blockers),
            "unknown_effect_operations": len(self.snapshot.unknown_effects),
            "sessions_closed": len([batch for batch in self.batches.values() if batch]),
            "session_events_appended": sum(len(batch) for batch in self.batches.values()),
        }

    def comparable(self) -> str:
        """Canonicalize the snapshot and planned session batches for pre-lock versus locked-state comparison.

        Returns:
            Deterministic compact JSON containing the legacy snapshot payload and normalized event batches; report timing, backup path, and evidence fields are not part of this check.

        Example:
            ``pre_report.comparable() == locked_report.comparable()`` allows continuation; any changed legacy row or session event plan makes the values unequal."""
        return canonical({"snapshot": self.snapshot.payload(), "batches": _batches_payload(self.batches)})

    def describe(self) -> str:
        """Render the report's lock status, confirmation counts, unresolved Runs/effects, planned events, and verified backup path.

        Returns:
            Newline-separated operator-facing text printed by the CLI before accepting confirmation.

        Example:
            The confirmed chapter-workspace report includes ``read under the write lock: True`` and each exact count the user must type."""
        lines = [f"{self.mode} {self.database}", f"read under the write lock: {self.locked}"]
        lines += [f"  {name}: {value}" for name, value in self.counts().items()]
        for run in self.snapshot.non_terminal_runs:
            lines.append(f"  unfinished legacy run {run['run_id']} ({run['kind']}, {run['state']})")
        for effect in self.snapshot.unknown_effects:
            lines.append(
                f"  effect unknown: {effect['execution_id']} ({effect['state']}) stays recorded as such"
            )
        for session, batch in sorted(self.batches.items()):
            for draft in batch:
                lines.append(f"  {session}: append {EventType(draft.event_type).value} {dict(draft.payload)}")
        if self.backup_path is not None:
            lines.append(f"  verified backup: {self.backup_path}")
        return "\n".join(lines)


@dataclass(frozen=True)
class RetirementResult:
    """Describe whether the confirmed retirement transaction committed and preserve its evidence.

    Args:
        committed: True only when all writes committed; False when the user declined.
        report: Locked Report shown for confirmation, including the snapshot and verified backup.
        backup_path: Verified pre-change backup retained in either outcome.
        retirement_id: Audit-record ID after commit, otherwise None.

    Example:
        A declined report returns ``committed=False`` and ``retirement_id=None``; a committed result has the audit ID stored in the newly installed database."""

    committed: bool
    report: Report
    backup_path: Path
    retirement_id: str | None = None


# --------------------------------------------------------------------------- #
# The session-side plan (ruling D2-A), a pure function of reduced state
# --------------------------------------------------------------------------- #


def session_batch(
    state: SessionState,
    retired_runs: set[str],
    open_suspensions: Mapping[str, str],
) -> tuple[SessionEventDraft, ...]:
    """Plan deterministic Session events that remove references to Runs which retirement will no longer resume.

    Approval invalidations precede Task failures, then AgentRun failures, then active Turn failure. This is a pure plan; it does not touch SQLite or change uncertain effect records.

    Args:
        state: Reduced SessionState loaded at the snapshot's current revision.
        retired_runs: Set of legacy Run IDs being removed.
        open_suspensions: Mapping of open suspension ID to owning Run ID; approvals bound to those suspensions are invalidated too.

    Returns:
        Ordered tuple of SessionEventDraft values with deterministic IDs; empty when the session has no pending references to retired Runs.

    Example:
        If the chapter-12 Session has a pending approval and working Task owned by ``legacy-run-12``, the returned drafts order ``APPROVAL_INVALIDATED`` before ``TASK_FAILED`` and ``AGENT_RUN_FINISHED``."""
    suspended = {sid for sid, run in open_suspensions.items() if run in retired_runs}
    drafts: list[SessionEventDraft] = []
    for approval in sorted(state.approvals.values(), key=lambda item: item.approval_id):
        if approval.status is ApprovalStatus.PENDING and (
            approval.agent_run_id in retired_runs or approval.approval_id in suspended
        ):
            drafts.append(_draft(
                EventType.APPROVAL_INVALIDATED, f"approval:{approval.approval_id}",
                {"approval_id": approval.approval_id, "reason": REASON, "invalidated_by": ACTOR},
                task_id=approval.task_id, agent_run_id=approval.agent_run_id,
            ))
    running = sorted(
        (ref for ref in state.agent_runs.values() if ref.status == "running" and ref.agent_run_id in retired_runs),
        key=lambda ref: ref.agent_run_id,
    )
    depending = {ref.task_id for ref in running if ref.task_id}
    for task in sorted(state.tasks.values(), key=lambda item: item.task_id):
        if task.status in _WORKING and task.task_id in depending:
            drafts.append(_draft(
                EventType.TASK_FAILED, f"task:{task.task_id}",
                {"reason": REASON, "error": {"code": REASON}}, task_id=task.task_id,
            ))
    for ref in running:
        drafts.append(_draft(
            EventType.AGENT_RUN_FINISHED, f"run:{ref.agent_run_id}",
            {"agent_run_id": ref.agent_run_id, "status": "failed", "reason": REASON},
            turn_id=ref.turn_id, task_id=ref.task_id, agent_run_id=ref.agent_run_id,
        ))
    active = state.session.active_turn_id
    if active is not None and set(state.turns[active].agent_run_ids) & retired_runs:
        drafts.append(_draft(
            EventType.TURN_FINISHED, f"turn:{active}", {"status": "failed", "reason": REASON}, turn_id=active,
        ))
    return tuple(drafts)


def _draft(event_type: EventType, key: str, payload: dict[str, Any], **correlation: Any) -> SessionEventDraft:
    """Create a SessionEventDraft with retirement actor and deterministic ID.

    Args:
        event_type: Existing reducer event type whose payload schema is respected.
        key: Stable event-specific identity suffix such as ``task:outline-12``.
        payload: Mapping fields required by that event type.
        **correlation: Optional keyword fields such as
            ``task_id="task-outline-12"`` or ``turn_id="turn-ch12"`` copied
            into the event draft's correlation metadata.

    Returns:
        SessionEventDraft with actor ``legacy-retirement`` and ID ``legacy-retirement:<key>``; revision/time are assigned by SessionEventLog later.

    Example:
        ``_draft(EventType.TASK_FAILED, "task:outline-12", {"reason": "legacy_closed"}, task_id="task-outline-12")``
        produces ID ``"legacy-retirement:task:outline-12"`` and retains
        ``task_id="task-outline-12"`` in the event correlation."""
    return SessionEventDraft(
        event_type=event_type,
        payload=payload,
        actor=ACTOR,
        event_id=f"legacy-retirement:{key}",
        **correlation,
    )


def _batches_payload(batches: Mapping[str, Sequence[SessionEventDraft]]) -> dict[str, list[dict[str, Any]]]:
    """Normalize event batches into ordered JSON-ready lists for snapshot equality and audit storage.

    Args:
        batches: Session ID to ordered SessionEventDraft sequence.

    Returns:
        Mapping with sorted session IDs and each draft represented by event type string, event ID, and copied payload.

    Example:
        The chapter-12 ``TASK_FAILED`` draft becomes one list entry with its event type, deterministic retirement ID, and failure reason payload."""
    return {
        session: [
            {"type": EventType(draft.event_type).value, "id": draft.event_id, "payload": dict(draft.payload)}
            for draft in batch
        ]
        for session, batch in sorted(batches.items())
    }


# --------------------------------------------------------------------------- #
# Reboot evidence (ruling Q21)
# --------------------------------------------------------------------------- #


def boot_instant() -> float:
    """Read the current machine's boot time as Unix seconds for retirement's EMPTY proof.

    Returns:
        Float boot timestamp obtained from Windows uptime or Linux ``/proc/stat``.

    Raises:
        RetirementRefused: The platform provides no supported boot-time source.

    Example:
        RETIRE mode calls this before checking legacy timestamps; failure prevents clearing any unreaped group."""
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetTickCount64.restype = ctypes.c_ulonglong
        return time.time() - kernel32.GetTickCount64() / 1000.0
    stat = Path("/proc/stat")
    if stat.exists():
        for line in stat.read_text().splitlines():
            if line.startswith("btime "):
                return float(line.split()[1])
    raise RetirementRefused("cannot determine when this machine booted; no EMPTY evidence is possible")


def reboot_evidence(snapshot: LegacySnapshot, *, boot_at: float, margin_s: float = BOOT_MARGIN_S) -> dict[str, Any]:
    """Prove unreaped legacy execution groups cannot still be active because their host rebooted afterward.

    Every recognized legacy timestamp must precede boot time minus the required margin; this proof cannot be overridden.

    Args:
        snapshot: Locked LegacySnapshot containing the unreaped groups and newest legacy timestamp.
        boot_at: Current machine boot instant in Unix seconds.
        margin_s: Required safety margin, normally five minutes.

    Returns:
        Audit mapping with ``kind="REBOOT"``, boot/margin/timestamp evidence, and IDs of unreaped groups cleared by the proof; if there are no such groups, the mapping has an empty group list.

    Raises:
        RetirementRefused: Unreaped groups exist but no timestamp exists or newest activity is newer than the cutoff.

    Example:
        With no unreaped groups, the result contains ``{"kind": "REBOOT", "groups": []}``; with a live-era timestamp the function refuses retirement."""
    cutoff = boot_at - margin_s
    newest = snapshot.newest_legacy_instant
    evidence = {
        "kind": "REBOOT",
        "boot_at": boot_at,
        "margin_s": margin_s,
        "newest_legacy_instant": newest,
        "groups": [row["execution_group_id"] for row in snapshot.unreaped_groups],
    }
    if not snapshot.unreaped_groups:
        return evidence
    if newest is None or newest >= cutoff:
        raise RetirementRefused(
            f"{len(snapshot.unreaped_groups)} legacy execution group(s) are not proven empty, and "
            f"legacy activity ({newest}) is not older than this machine's boot ({boot_at}) minus "
            f"{margin_s} s. Reboot this machine and run the tool again, or keep this workspace on "
            "the pre-cutover code. There is no override."
        )
    return evidence


# --------------------------------------------------------------------------- #
# The tool
# --------------------------------------------------------------------------- #


def retire(
    database: Path,
    *,
    mode: Mode,
    no_other_process: bool,
    confirm: Callable[[Report], bool],
    backup_directory: Path | None = None,
    backup_deadline_s: float = 120.0,
    boot_at: float | None = None,
    after_pre_report: Callable[[], None] | None = None,
    now_us: Callable[[], int] = lambda: int(time.time() * 1_000_000),
) -> RetirementResult:
    """Run the offline retirement/install workflow and commit all source-database changes atomically.

    It preflights the database kind, requires the operator's no-other-process assertion, compares read-only and locked reports, verifies reboot evidence where needed, takes and checks an isolated backup, and asks for confirmation against locked counts. One connection-A transaction performs the drops, session event appends, v2 install, and audit write. Declining confirmation rolls back without modifying the workspace.

    Args:
        database: Existing workspace control SQLite file; resolved before preflight.
        mode: RETIRE requires LEGACY_DURABLE; INSTALL_ONLY requires SESSION_ONLY.
        no_other_process: Operator assertion that no MainAgent or legacy Worker uses this database.
        confirm: Callback shown the locked report; only True permits transaction writes.
        backup_directory: Backup output folder, defaulting to the database parent.
        backup_deadline_s: Hard deadline for the backup child process.
        boot_at: Optional boot-time override for controlled callers; production CLI reads the host boot instant.
        after_pre_report: Optional hook between the information-only report and lock.
        now_us: Microsecond instant passed to v2 schema installation.

    Returns:
        RetirementResult with the confirmed locked report and verified backup. ``committed`` is False and audit ID None when confirmation declines; on commit it is True with the audit ID.

    Raises:
        RetirementRefused: Wrong database kind, missing operator assertion, absent reboot proof, or other unmet precondition.
        SnapshotChanged: Locked snapshot or event batches differ from pre-report.
        BackupFailed: Backup child failure, integrity failure, or mismatch with connection A's logical state; transaction rolls back.

    Example:
        The CLI runs ``retire(database, mode=Mode.RETIRE, no_other_process=True, confirm=ask)``; ``ask`` sees the locked counts plus verified backup, and writes proceed only if the operator enters those exact counts."""
    database = Path(database).resolve()
    _require_kind(database, mode)
    if not no_other_process:
        raise RetirementRefused("state that no main_agent process or legacy Worker uses this database")
    pre = _report(database, mode, locked=False)
    if after_pre_report is not None:
        after_pre_report()
    connection = open_locked(database)
    try:
        locked = _report(database, mode, locked=True, connection=connection)
        if locked.comparable() != pre.comparable():
            raise SnapshotChanged("the database changed after the pre-report; run the tool again")
        if mode is Mode.RETIRE:
            locked = dataclasses.replace(
                locked, evidence=reboot_evidence(locked.snapshot, boot_at=boot_at if boot_at is not None else boot_instant())
            )
        backup = _backup(database, backup_directory, deadline_s=backup_deadline_s)
        if logical_state_of(backup.path) != read_logical_state(connection):
            os.replace(backup.path, backup.path.with_name(backup.path.name + ".invalid"))
            raise BackupFailed("the backup does not match the locked database")
        locked = dataclasses.replace(locked, backup_path=backup.path)
        if not confirm(locked):
            connection.execute("ROLLBACK")
            return RetirementResult(False, locked, backup.path)
        retirement_id = f"retirement-{uuid.uuid4().hex}"
        _write(connection, locked, backup, retirement_id, now_us())
        connection.execute("COMMIT")
        return RetirementResult(True, locked, backup.path, retirement_id)
    except BaseException:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


@dataclass(frozen=True)
class _Backup:
    """Hold the verified backup path and its SHA-256 digest for confirmation and audit.

    Args:
        path: Backup file returned by the bounded backup worker after integrity verification.
        digest: Lowercase SHA-256 of those exact file bytes.

    Example:
        The backup step returns this pair; the report shows ``path`` and the audit stores both path and digest."""
    path: Path
    digest: str


def _require_kind(database: Path, mode: Mode) -> None:
    """Check that requested mode matches the database's read-only preflight classification.

    Args:
        database: Workspace database path.
        mode: RETIRE requires LEGACY_DURABLE; INSTALL_ONLY requires SESSION_ONLY.

    Returns:
        None when the classification is suitable; no writable connection is opened.

    Raises:
        RetirementRefused: The database kind does not match the selected mode.

    Example:
        ``_require_kind(database, Mode.INSTALL_ONLY)`` permits a session-only workspace and refuses a legacy durable file before acquiring a lock."""
    kind = classify_workspace_database(database).kind
    expected = DatabaseKind.LEGACY_DURABLE if mode is Mode.RETIRE else DatabaseKind.SESSION_ONLY
    if kind is not expected:
        raise RetirementRefused(f"{database} is {kind}; {mode} needs a {expected} database")


def _report(database: Path, mode: Mode, *, locked: bool, connection: Any = None) -> Report:
    """Read a database snapshot and construct the per-session closure plan for RETIRE mode.

    Args:
        database: Workspace SQLite path.
        mode: Chooses legacy snapshot fields and whether session closure batches are needed.
        locked: Whether the supplied connection is the lock-holding connection A.
        connection: Optional caller-owned connection; when omitted, this function opens/closes its own read-only connection.

    Returns:
        Report containing LegacySnapshot and, in RETIRE mode, event batches for sessions referencing retired Runs.

    Example:
        The informational pre-report is compared with a second Report from connection A; only the locked report is sent to confirmation."""
    own = connection is None
    reader = open_reader(database) if own else connection
    try:
        snapshot = read_snapshot(reader, legacy=mode is Mode.RETIRE)
        batches: dict[str, tuple[SessionEventDraft, ...]] = {}
        if mode is Mode.RETIRE:
            states = SessionStateRepository(ControlDatabase(database), SessionReducer())
            retired = set(snapshot.runs)
            for session, revision in sorted(snapshot.session_revisions.items()):
                state = states.load_conn(reader, session, current_revision=revision)
                if state is not None:
                    batches[session] = session_batch(state, retired, snapshot.open_suspensions)
        return Report(mode=mode, database=database, locked=locked, snapshot=snapshot, batches=batches)
    finally:
        if own:
            reader.close()


def _backup(database: Path, directory: Path | None, *, deadline_s: float) -> _Backup:
    """Create a unique timestamped backup and return its verified path/digest.

    Args:
        database: Source workspace database held stable by connection A.
        directory: Optional destination folder, defaulting to the source parent.
        deadline_s: Child-process backup deadline.

    Returns:
        _Backup record whose digest is returned only after backup integrity checking succeeds.

    Raises:
        BackupFailed: Backup timed out, exited unsuccessfully, failed integrity, or destination collided.

    Example:
        The retirement command receives a path containing ``.pre-v2-`` and records its digest before asking the operator to confirm."""
    folder = directory or database.parent
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path = folder / f"{database.name}.pre-v2-{stamp}-{uuid.uuid4().hex[:8]}.backup"
    digest = bounded_backup(database, path, deadline_s=deadline_s)
    return _Backup(path, digest)


def _write(connection: Any, report: Report, backup: _Backup, retirement_id: str, now_us: int) -> None:
    """Apply retirement, session closure, schema installation, and audit participants on connection A.

    Args:
        connection: Caller-owned locked SQLite transaction connection.
        report: Locked and confirmed report whose snapshot, event plan, and evidence are authoritative.
        backup: Verified backup record bound into the audit.
        retirement_id: Unique audit ID for this operation.
        now_us: Installation timestamp in microseconds for schema bootstrap.

    Returns:
        None; does not commit. The outer retire function commits only after every participant succeeds.

    Raises:
        SQLite or participant errors propagate so the outer function can roll back every change.

    Example:
        In RETIRE mode this drops legacy tables, appends planned events at snapshot revisions, installs v2, then records the full snapshot and backup digest before one outer commit."""
    if report.mode is Mode.RETIRE:
        drop_legacy_tables_participant(connection)
        control = ControlDatabase(report.database)
        reducer = SessionReducer()
        states = SessionStateRepository(control, reducer)
        log = SessionEventLog(control, reducer, states, snapshot_interval=100)
        for session, batch in sorted(report.batches.items()):
            if batch:
                log.append_many_participant(
                    connection, session, batch, expected_revision=report.snapshot.session_revisions[session]
                )
    install_participant(connection, now_us=now_us)
    record_retirement_participant(
        connection,
        RetirementRecord(
            retirement_id=retirement_id,
            mode=str(report.mode),
            retired_at=utc_now(),
            backup_path=str(backup.path),
            backup_digest=backup.digest,
            evidence_json=canonical(report.evidence or {}),
            snapshot_json=canonical(
                {"snapshot": report.snapshot.payload(), "appended": _batches_payload(report.batches)}
            ),
            confirmation_json=canonical(report.counts()),
        ),
    )


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module CLI and return its exit status.

    Args:
        argv: Optional command-line token sequence; None reads process arguments. Exactly one of --report, --retire, or --install-only is required.

    Returns:
        0 for a report or committed operation, 1 when confirmation is declined, and 2 for a refusal, changed snapshot, or backup failure.

    Example:
        ``main(["story", "--report"])`` prints an information-only report and returns 0 when the database kind is supported for reporting."""
    parser = argparse.ArgumentParser(description="Retire legacy durable tables, or install v2 on a session-only database.")
    parser.add_argument("workspace", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--report", action="store_true", help="show what would be retired; write nothing")
    group.add_argument("--retire", action="store_true", help="retire a legacy durable database")
    group.add_argument("--install-only", action="store_true", help="install v2 on a session-only database")
    parser.add_argument(
        "--no-other-process", action="store_true",
        help="state that no main_agent process or legacy Worker uses this workspace's database",
    )
    arguments = parser.parse_args(argv)
    database = SessionStore.workspace_database_path(arguments.workspace)
    if arguments.report:
        kind = classify_workspace_database(database).kind
        mode = Mode.INSTALL_ONLY if kind is DatabaseKind.SESSION_ONLY else Mode.RETIRE
        _require_kind(database, mode)
        print(_report(database, mode, locked=False).describe())
        print("(pre-report, read without the lock: for information only)")
        return 0
    mode = Mode.RETIRE if arguments.retire else Mode.INSTALL_ONLY

    def ask(report: Report) -> bool:
        """Show a locked Report and accept only the exact space-separated confirmation counts.

        Args:
            report: Locked snapshot report with the verified backup path.

        Returns:
            True iff stripped user input equals the report's count values joined in insertion order; otherwise False.

        Example:
            When the counts print as ``0 0 0 0 1 2``, that exact input confirms the operation; a changed value declines it."""
        print(report.describe())
        expected = " ".join(str(value) for value in report.counts().values())
        answer = input(f"Type the numbers above to confirm ({expected}): ").strip()
        return answer == expected

    try:
        result = retire(database, mode=mode, no_other_process=arguments.no_other_process, confirm=ask)
    except (RetirementRefused, SnapshotChanged, BackupFailed) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    if not result.committed:
        print(f"not confirmed; nothing was written. Backup kept at {result.backup_path}")
        return 1
    print(f"done ({result.retirement_id}); verified backup at {result.backup_path}")
    return 0


__all__ = [
    "BOOT_MARGIN_S",
    "Mode",
    "Report",
    "RetirementRefused",
    "RetirementResult",
    "SnapshotChanged",
    "boot_instant",
    "main",
    "reboot_evidence",
    "retire",
    "session_batch",
]


if __name__ == "__main__":
    raise SystemExit(main())
