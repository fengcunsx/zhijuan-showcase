"""The offline upgrade of a v2 workspace database to the current schema (Q23 design §9, R14).

Production startup never upgrades: a database at an earlier, upgradable schema
version is classified ``V2_OUTDATED`` and refused. This tool is the only way it
is brought to the current version, and it follows the protocol the phase-6
retirement tool established:

1. the database must classify as ``V2_OUTDATED``;
2. the user states that no ``main_agent`` process or Worker uses the database;
3. a pre-report is read without the lock;
4. connection A takes the write lock (``BEGIN IMMEDIATE``) without writing and
   re-reads the report; any difference from the pre-report aborts;
5. a database written before Q23 R16 may hold a retry arrangement whose source
   Handler reported an uncertain effect, and any v5 or v6 database may hold a
   ``REMOTE_CONFIRMABLE`` Run, none of which has the policy window version 7
   requires (Q24 S19); either is reported and refused before the backup — the
   tool never rewrites lifecycle rows;
6. a child process takes a backup through a second connection under a deadline,
   and its logical state must equal A's;
7. the user confirms the locked report;
8. one transaction on A runs ``upgrade_participant`` — version 5 to 6 is
   additive, version 6 to 7 rebuilds two tables (Q24 design §9), and version
   7 to 8 rebuilds Attempts for first-heartbeat evidence (Q27) — and commits.
   Connection A switches ``foreign_keys`` off before ``BEGIN``: the rebuild drops
   tables other tables reference, and SQLite ignores that pragma inside a
   transaction. The participant re-proves every foreign key, the integrity of
   the file, the rebuilt rows and the structural fingerprint before it returns.

Acceptance compares logical state, never file bytes. The implementer never opens
a real workspace database; tests use temporary fixtures only.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from control_plane.logical_state import LogicalState, logical_state_of, read_logical_state
from durable_control.schema.bootstrap import read_schema_version
from durable_control.schema.upgrades import (
    UPGRADABLE_FROM,
    UpgradeFindings,
    pre_r16_faults,
    upgrade_findings,
    upgrade_participant,
)
from main_agent.durable_v2.persistence.database_kind import DatabaseKind, classify_workspace_database
from main_agent.durable_v2.persistence.legacy_retirement import (
    BackupFailed,
    bounded_backup,
    open_locked,
    open_reader,
)
from main_agent.session_store import SessionStore


class UpgradeRefused(RuntimeError):
    """Abort the offline upgrade because a precondition or content gate failed before commit.

    No schema or row changes are committed when this exception escapes ``upgrade``; connection A is rolled back.

    Example:
        A v6 database containing a REMOTE_CONFIRMABLE Run is reported and refused because v7 cannot safely backfill its remote-stop window."""


class SnapshotChanged(RuntimeError):
    """Abort when the database's logical state changes between the information-only report and locked report.

    Review a fresh report and confirm the new snapshot; the tool never upgrades using stale evidence.

    Example:
        If a Run changes after the pre-report but before connection A locks, ``upgrade`` raises this exception before taking the backup."""


@dataclass(frozen=True)
class UpgradeReport:
    """Capture the schema/logical state and content-level upgrade findings shown to the operator.

    Args:
        database: Resolved workspace SQLite path inspected by the tool.
        locked: True only when the report was read through connection A under its write lock.
        schema_version: Stored durable schema version, or None if absent.
        state: LogicalState snapshot of application tables, used to detect data changes between reads and compare the backup.
        r16_faults: Run IDs whose retry arrangement cites a Handler-reported uncertain effect that predates Q23 R16.
        findings: UpgradeFindings including v7 remote-confirmable refusals and findings kept as report-only.

    Example:
        A locked v6 report records its logical rows and any REMOTE_CONFIRMABLE Run IDs; ``refused`` is true when either content gate prohibits upgrading."""

    database: Path
    locked: bool
    schema_version: int | None
    state: LogicalState
    r16_faults: tuple[str, ...]
    findings: UpgradeFindings

    @property
    def refused(self) -> bool:
        """Whether any pre-R16 uncertain-effect fault or version-7 content finding blocks the upgrade.

        Returns:
            True when ``r16_faults`` is nonempty or ``findings.refuses`` is true; otherwise False. Report-only findings do not make this property true.

        Example:
            A v6 report containing a REMOTE_CONFIRMABLE Run has ``refused is True``; an empty findings set and no r16 faults gives False."""
        return bool(self.r16_faults) or self.findings.refuses

    def describe(self) -> str:
        """Render schema version, logical row totals, refusing Run IDs, and report-only upgrade findings for a person.

        Returns:
            Newline-separated report text; refusal reasons are labeled REFUSED, while retained/report-only evidence is explicitly labeled as such.

        Example:
            The v6 pre-report lists the target current schema, table/row totals, and each REMOTE_CONFIRMABLE Run that prevents this upgrade."""
        lines = [
            f"database: {self.database}",
            f"schema version: {self.schema_version} -> upgrade to the current version",
            f"tables: {len(self.state.rows)}; rows: {sum(len(rows) for _, rows in self.state.rows)}",
        ]
        if self.r16_faults:
            lines.append("REFUSED - runs whose retry arrangement cites a reported uncertain effect:")
            lines.extend(f"  {run}" for run in self.r16_faults)
        if self.findings.remote_confirmable_runs:
            lines.append(
                "REFUSED - REMOTE_CONFIRMABLE runs; version 7 requires a remote-stop window "
                "frozen at creation, which none of them has, and none is back-filled:"
            )
            lines.extend(f"  {run} ({stage})" for run, stage in self.findings.remote_confirmable_runs)
        if self.findings.effect_closed_remote_doubts:
            lines.append(
                "kept as they are - REMOTE_UNCONFIRMED obligations closed with an EFFECT_* answer:"
            )
            lines.extend(f"  {rid}" for rid in self.findings.effect_closed_remote_doubts)
        if self.findings.unregistered_cancel_losses:
            lines.append(
                "reported only - attempts of cancelled runs lost after T2 without an obligation:"
            )
            lines.extend(f"  {aid}" for aid in self.findings.unregistered_cancel_losses)
        return "\n".join(lines)


@dataclass(frozen=True)
class UpgradeResult:
    """Report the outcome of the confirmed offline upgrade and identify the preserved backup.

    Args:
        committed: True only when the schema upgrade transaction committed; False when confirmation was declined.
        report: Locked UpgradeReport the operator confirmed or declined.
        backup_path: Verified pre-upgrade backup retained in either outcome.

    Example:
        Declining the locked report yields ``committed=False`` and leaves the database at its previous schema while retaining ``backup_path``."""

    committed: bool
    report: UpgradeReport
    backup_path: Path


def _report(database: Path, *, locked: bool, connection=None) -> UpgradeReport:  # type: ignore[no-untyped-def]
    """Read schema version, logical state, and content gates from one report snapshot.

    Args:
        database: Workspace database path.
        locked: Whether this snapshot is read under connection A's write lock.
        connection: Optional existing locked connection; omitted means open and close a separate read-only reader.

    Returns:
        UpgradeReport with schema version, complete LogicalState, pre-R16 faults, and findings for v7 refusal/reporting.

    Example:
        ``pre = _report(database, locked=False)`` is compared with ``_report(database, locked=True, connection=connection_a)`` before backup; only the locked report is used for confirmation."""
    own = connection is None
    reader = open_reader(database) if own else connection
    try:
        return UpgradeReport(
            database=database,
            locked=locked,
            schema_version=read_schema_version(reader),
            state=read_logical_state(reader),
            r16_faults=pre_r16_faults(reader),
            findings=upgrade_findings(reader),
        )
    finally:
        if own:
            reader.close()


def upgrade(
    database: Path,
    *,
    no_other_process: bool,
    confirm: Callable[[UpgradeReport], bool],
    backup_directory: Path | None = None,
    backup_deadline_s: float = 120.0,
    after_pre_report: Callable[[], None] | None = None,
    now_us: Callable[[], int] = lambda: int(time.time() * 1_000_000),
) -> UpgradeResult:
    """Run the offline schema upgrade under a lock, verified backup, and explicit user confirmation.

    Startup never calls this routine implicitly. The caller must stop other processes and select a V2_OUTDATED database. Connection A disables foreign keys before BEGIN because v6-to-v7 and v7-to-v8 rebuild referenced tables; the participant re-proves constraints and structural/logical integrity before commit.

    Args:
        database: Existing v2 workspace database path to upgrade.
        no_other_process: Operator statement that no MainAgent process or Worker uses the database.
        confirm: Callback shown the locked report; false declines without modifying source rows.
        backup_directory: Optional directory for the timestamped verified backup.
        backup_deadline_s: Time limit for child-process backup.
        after_pre_report: Optional seam between read-only report and lock, used to detect a changed database.
        now_us: Microsecond clock passed to schema migration participant.

    Returns:
        UpgradeResult with locked report and backup path; committed is False when confirmation declines and True after successful schema transaction commit.

    Raises:
        UpgradeRefused: Wrong database kind, missing no-other-process assertion, content refusal, or schema version not upgradable.
        SnapshotChanged: Logical state changed between pre-report and lock.
        BackupFailed: Child backup failed verification or differs logically from locked connection A.
        Upgrade/schema errors: The participant fails content, foreign-key, integrity, or structural fingerprint validation; the transaction rolls back.

    Example:
        The offline CLI calls ``upgrade(database, no_other_process=True, confirm=ask)`` only for V2_OUTDATED; if ``ask`` accepts the locked findings, v5/v6 databases advance through v6, v7, and current schema in one transaction."""
    database = Path(database).resolve()
    kind = classify_workspace_database(database).kind
    if kind is not DatabaseKind.V2_OUTDATED:
        raise UpgradeRefused(f"{database} is {kind}; the upgrade needs a V2_OUTDATED database")
    if not no_other_process:
        raise UpgradeRefused("state that no main_agent process or Worker uses this database")
    pre = _report(database, locked=False)
    if pre.refused:
        raise UpgradeRefused(pre.describe())
    if after_pre_report is not None:
        after_pre_report()
    connection = open_locked(database, foreign_keys=False)
    try:
        locked = _report(database, locked=True, connection=connection)
        if locked.state != pre.state:
            raise SnapshotChanged("the database changed after the pre-report; run the tool again")
        if locked.schema_version not in UPGRADABLE_FROM or locked.refused:
            raise UpgradeRefused(locked.describe())
        backup = _backup(database, backup_directory, deadline_s=backup_deadline_s)
        if logical_state_of(backup) != read_logical_state(connection):
            os.replace(backup, backup.with_name(backup.name + ".invalid"))
            raise BackupFailed("the backup does not match the locked database")
        if not confirm(locked):
            connection.execute("ROLLBACK")
            return UpgradeResult(False, locked, backup)
        upgrade_participant(connection, now_us=now_us())
        connection.execute("COMMIT")
        return UpgradeResult(True, locked, backup)
    except BaseException:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def _backup(database: Path, directory: Path | None, *, deadline_s: float) -> Path:
    """Take a uniquely named, deadline-bounded, integrity-checked backup before schema changes.

    Args:
        database: Existing source workspace path held stable by connection A.
        directory: Optional output directory; defaults to database parent.
        deadline_s: Maximum time allowed for backup child.

    Returns:
        Path to the timestamped verified backup file; the caller also compares its logical state to the locked database.

    Raises:
        BackupFailed: Backup child or integrity check fails.

    Example:
        A v6 upgrade creates a name containing ``.pre-v2-upgrade-`` and verifies that copy before asking for confirmation."""
    folder = directory or database.parent
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path = folder / f"{database.name}.pre-v2-upgrade-{stamp}-{uuid.uuid4().hex[:8]}.backup"
    bounded_backup(database, path, deadline_s=deadline_s)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Run the offline v2 schema-upgrade CLI and return its process status.

    Args:
        argv: Optional argument token sequence; None reads process arguments. Requires exactly one of --report or --upgrade.

    Returns:
        0 for a successful report or committed upgrade, 1 when confirmation is declined, and 2 for an upgrade refusal, changed snapshot, or backup failure.

    Example:
        ``main(["story", "--report"])`` prints the read-only schema/logical-state report and returns 0."""
    parser = argparse.ArgumentParser(description="Upgrade a v2 workspace database offline.")
    parser.add_argument("workspace", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--report", action="store_true", help="show what would be upgraded")
    group.add_argument("--upgrade", action="store_true", help="upgrade the database")
    parser.add_argument(
        "--no-other-process", action="store_true",
        help="state that no main_agent process or Worker uses this workspace's database",
    )
    arguments = parser.parse_args(argv)
    database = SessionStore.workspace_database_path(arguments.workspace)
    if arguments.report:
        print(_report(Path(database).resolve(), locked=False).describe())
        print("(pre-report, read without the lock: for information only)")
        return 0

    def ask(report: UpgradeReport) -> bool:
        """Display the locked upgrade report and confirm only on the exact word UPGRADE.

        Args:
            report: Locked UpgradeReport including schema version and content findings.

        Returns:
            True when stripped input is exactly ``"UPGRADE"``; otherwise False.

        Example:
            The CLI prints the v6 findings and verified backup, then ``ask`` returns True only if the operator types ``UPGRADE``."""
        print(report.describe())
        return input("Type UPGRADE to confirm: ").strip() == "UPGRADE"

    try:
        result = upgrade(database, no_other_process=arguments.no_other_process, confirm=ask)
    except (UpgradeRefused, SnapshotChanged, BackupFailed) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    if not result.committed:
        print(f"not confirmed; nothing was written. Backup kept at {result.backup_path}")
        return 1
    print(f"upgraded; verified backup at {result.backup_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "SnapshotChanged",
    "UpgradeRefused",
    "UpgradeReport",
    "UpgradeResult",
    "main",
    "upgrade",
]
