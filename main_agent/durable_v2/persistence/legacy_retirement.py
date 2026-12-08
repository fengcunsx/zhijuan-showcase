"""Reads, participants and the bounded backup of the legacy retirement tool (phase-6 pre-check C.1).

Everything here that touches SQLite for the retirement lives in this module, so
the tool itself (``main_agent.durable_v2.retire_legacy``) holds no SQL:

* :func:`open_locked` opens connection A and takes the write lock with
  ``BEGIN IMMEDIATE``; nothing is written through it before the final step;
* :func:`read_snapshot` reads everything the report and the user's confirmation
  rest on — inside A's transaction when called after the lock;
* :func:`bounded_backup` copies the database through a *second* connection in a
  child process, under a deadline (a backup through the lock holder hangs, and
  CPython's ``backup`` has no timeout of its own);
* :func:`drop_legacy_tables_participant` removes the legacy tables inside A's
  transaction.

The session-side batch, the durable schema installation and the audit record
are written by their own participants (``SessionEventLog.append_many_participant``,
``durable_control.schema.bootstrap.install_participant``,
``retirement_audit.record_retirement_participant``), all on connection A. None
of them opens, commits or rolls back a transaction, and none uses
``executescript``.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from main_agent.durable_v2.legacy_schema import (
    LEGACY_OPEN_BLOCKER_STATE,
    LEGACY_REAPED_GROUP_STATE,
    LEGACY_TABLES,
    LEGACY_TERMINAL_RUN_STATES,
    LEGACY_TIME_COLUMNS,
)

#: How long the backup child may take before it is killed.
BACKUP_DEADLINE_S = 120.0


class BackupFailed(RuntimeError):
    """Report that the pre-retirement backup could not be created or verified.

    The retirement flow refuses to drop legacy tables unless the bounded child-process backup returns a verified SHA-256 digest.

    Example:
        If SQLite integrity_check fails on the backup, ``bounded_backup`` raises ``BackupFailed`` and the source workspace remains untouched."""


@dataclass(frozen=True)
class LegacySnapshot:
    """Capture the legacy/session database state used by the retirement report and audit record.

    Args:
        tables: Sorted names of all non-internal SQLite tables.
        runs: Mapping of every legacy run ID to its stored state.
        non_terminal_runs: Full rows for legacy runs outside the terminal-state set.
        unreaped_groups: Full execution-group rows whose state is not REAPED.
        open_blockers: Full unresolved legacy recovery-blocker rows.
        unknown_effects: Tool-journal rows still execution_started or uncertain.
        open_suspensions: Mapping from open suspension IDs to their run IDs.
        session_revisions: Mapping from session IDs to current event-stream revisions.
        newest_legacy_instant: Greatest recognized legacy timestamp in Unix seconds, or None when no timestamped legacy record exists.

    Example:
        A report snapshot records ``tables`` before retirement and includes the non-terminal run, open blocker, uncertain effect, and open suspension rows that require explicit operator review."""

    tables: tuple[str, ...]
    runs: dict[str, str] = field(default_factory=dict)
    non_terminal_runs: tuple[dict[str, Any], ...] = ()
    unreaped_groups: tuple[dict[str, Any], ...] = ()
    open_blockers: tuple[dict[str, Any], ...] = ()
    unknown_effects: tuple[dict[str, Any], ...] = ()
    open_suspensions: dict[str, str] = field(default_factory=dict)
    session_revisions: dict[str, int] = field(default_factory=dict)
    newest_legacy_instant: float | None = None

    def payload(self) -> dict[str, Any]:
        """Return a JSON-ready copy of this snapshot for the retirement audit record.

        Returns:
            Mapping with all nine snapshot fields; tuples become lists, row mappings and ID/revision maps are copied, and newest_legacy_instant remains a number or None.

        Example:
            A snapshot with one open suspension ``susp-12`` for ``run-tcjbf-ch12`` yields ``payload()["open_suspensions"] == {"susp-12": "run-tcjbf-ch12"}``; the audit can serialize that result as JSON."""
        return {
            "tables": list(self.tables),
            "runs": dict(self.runs),
            "non_terminal_runs": [dict(row) for row in self.non_terminal_runs],
            "unreaped_groups": [dict(row) for row in self.unreaped_groups],
            "open_blockers": [dict(row) for row in self.open_blockers],
            "unknown_effects": [dict(row) for row in self.unknown_effects],
            "open_suspensions": dict(self.open_suspensions),
            "session_revisions": dict(self.session_revisions),
            "newest_legacy_instant": self.newest_legacy_instant,
        }


def open_locked(
    path: Path, *, busy_timeout_s: float = 5.0, foreign_keys: bool = True
) -> sqlite3.Connection:
    """Open connection A, configure it, and acquire SQLite's write reservation without changing database rows.

    Args:
        path: Existing workspace database path to lock; this does not create a missing source database.
        busy_timeout_s: Maximum seconds SQLite waits for another writer before raising its OperationalError.
        foreign_keys: Whether SQLite enforces foreign keys on this connection; the schema-7 retirement upgrade sets False before BEGIN because it must drop mutually referencing tables.

    Returns:
        Row-producing SQLite connection after ``BEGIN IMMEDIATE``; caller owns commit/rollback and close.

    Raises:
        sqlite3.OperationalError: A competing writer prevents the lock from being acquired.

    Example:
        The retirement command calls ``connection = open_locked(workspace_db)`` before its final confirmation/report comparison; it holds the write lock while the backup child reads the last committed state."""
    connection = sqlite3.connect(path, isolation_level=None, timeout=busy_timeout_s)
    connection.row_factory = sqlite3.Row
    connection.execute(f"PRAGMA foreign_keys = {'ON' if foreign_keys else 'OFF'}")
    connection.execute("BEGIN IMMEDIATE")
    return connection


def open_reader(path: Path) -> sqlite3.Connection:
    """Open a row-producing SQLite connection through a read-only URI for preflight/reporting.

    Args:
        path: Existing database file to inspect.

    Returns:
        SQLite connection opened with ``mode=ro`` and ``sqlite3.Row`` results; caller closes it.

    Example:
        ``reader = open_reader(workspace_db)`` lets the retirement report inspect session revisions without acquiring a write transaction."""
    connection = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def read_snapshot(connection: sqlite3.Connection, *, legacy: bool) -> LegacySnapshot:
    """Read the full retirement comparison snapshot through one SQLite connection.

    Args:
        connection: Read connection, or connection A after the retirement lock has been acquired; reads stay inside its transaction snapshot.
        legacy: True when legacy tables are expected; false for the install-only session database path.

    Returns:
        LegacySnapshot with sorted tables and session revisions. For legacy input it also captures runs, non-terminal rows, unreaped groups, blockers, uncertain effects, open suspensions, and newest legacy timestamp; install-only leaves those legacy collections empty.

    Example:
        Before retiring the chapter workspace, ``read_snapshot(connection, legacy=True)`` supplies the report's run/blocker/effect summary; the tool compares this locked snapshot with the user's confirmed pre-lock report before dropping tables."""
    tables = tuple(
        sorted(
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        )
    )
    sessions = {
        str(row["session_id"]): int(row["current_revision"])
        for row in connection.execute("SELECT session_id, current_revision FROM sessions")
    }
    if not legacy:
        return LegacySnapshot(tables=tables, session_revisions=sessions)
    runs = {str(row["run_id"]): str(row["state"]) for row in connection.execute("SELECT run_id, state FROM durable_runs")}
    marks = ",".join("?" for _ in LEGACY_TERMINAL_RUN_STATES)
    return LegacySnapshot(
        tables=tables,
        runs=runs,
        non_terminal_runs=_rows(
            connection,
            f"SELECT * FROM durable_runs WHERE state NOT IN ({marks}) ORDER BY run_id",
            tuple(sorted(LEGACY_TERMINAL_RUN_STATES)),
        ),
        unreaped_groups=_rows(
            connection,
            "SELECT * FROM durable_execution_groups WHERE state <> ? ORDER BY execution_group_id",
            (LEGACY_REAPED_GROUP_STATE,),
        ),
        open_blockers=_rows(
            connection,
            "SELECT * FROM durable_recovery_blockers WHERE state = ? ORDER BY blocker_id",
            (LEGACY_OPEN_BLOCKER_STATE,),
        ),
        unknown_effects=_journal(connection, tables),
        open_suspensions=_suspensions(connection, tables),
        session_revisions=sessions,
        newest_legacy_instant=_newest_instant(connection),
    )


def _rows(connection: sqlite3.Connection, sql: str, parameters: tuple[Any, ...]) -> tuple[dict[str, Any], ...]:
    """Materialize query rows as independent dictionaries on the supplied connection.

    Args:
        connection: SQLite connection whose cursor results support named Row access.
        sql: Internal query text with placeholders; values must be bound through ``parameters``.
        parameters: Positional SQLite bind values matching the query placeholders.

    Returns:
        Tuple of dictionaries, one per returned row, preserving the column names and values; empty when the query has no matches.

    Example:
        The snapshot reader querying unfinished legacy Runs receives a tuple whose first mapping includes that row's ``run_id`` and ``state`` columns."""
    return tuple(dict(row) for row in connection.execute(sql, parameters))


def _journal(connection: sqlite3.Connection, tables: tuple[str, ...]) -> tuple[dict[str, Any], ...]:
    """Return journal rows whose external-effect outcome may still be unknown.

    Args:
        connection: Snapshot connection for the candidate workspace.
        tables: Discovered table names, used to handle databases without the optional effect journal.

    Returns:
        Ordered tuple of full journal rows in ``execution_started`` or ``uncertain`` state; empty if the table is absent or no unresolved effects remain.

    Example:
        A chapter run whose process stopped after a non-idempotent tool start appears in this tuple as an ``execution_started`` row and blocks silent retirement."""
    if "tool_execution_journal" not in tables:
        return ()
    return _rows(
        connection,
        "SELECT * FROM tool_execution_journal WHERE state IN ('execution_started', 'uncertain') ORDER BY execution_id",
        (),
    )


def _suspensions(connection: sqlite3.Connection, tables: tuple[str, ...]) -> dict[str, str]:
    """Return currently open suspension IDs and their owning Run IDs when that table exists.

    Args:
        connection: Snapshot connection to the candidate database.
        tables: Discovered table names used to detect absence of v2 suspension storage.

    Returns:
        Mapping ``suspension_id -> run_id`` for rows with status ``open``; empty mapping if the table is absent or has no open suspension.

    Example:
        An open approval wait for the chapter-12 Run appears as ``{"susp-12": "run-tcjbf-ch12"}`` in the retirement report snapshot."""
    if "runtime_suspensions" not in tables:
        return {}
    return {
        str(row["suspension_id"]): str(row["run_id"])
        for row in connection.execute("SELECT suspension_id, run_id FROM runtime_suspensions WHERE status = 'open'")
    }


def _newest_instant(connection: sqlite3.Connection) -> float | None:
    """Find the greatest timestamp across the configured legacy time columns.

    Args:
        connection: Read connection whose legacy tables match the known legacy schema.

    Returns:
        Maximum timestamp converted to float, or None when all inspected timestamp columns are empty.

    Example:
        If the newest legacy chapter-run event stores Unix time ``1791451200.0``, this helper returns that float for retirement timing/audit context."""
    newest: float | None = None
    for table, columns in LEGACY_TIME_COLUMNS.items():
        for column in columns:
            value = connection.execute(f'SELECT MAX("{column}") FROM "{table}"').fetchone()[0]
            if value is not None and (newest is None or float(value) > newest):
                newest = float(value)
    return newest


def drop_legacy_tables_participant(connection: sqlite3.Connection) -> None:
    """Drop every known legacy durable table on the caller's connection.

    Legacy tables contain cyclic foreign-key references, so this participant enables deferred foreign-key checking for the transaction and drops the complete set; enforcement is checked when the caller commits.

    Args:
        connection: Connection A inside the retirement transaction, with foreign-key enforcement configured before BEGIN as required by the selected schema operation.

    Returns:
        None; only the caller's transaction contains the DROP statements until it commits.

    Example:
        Once the confirmed report and backup digest are validated, the retirement tool applies this participant on connection A, then writes v2 schema and audit records before one commit."""
    connection.execute("PRAGMA defer_foreign_keys = ON")
    for table in LEGACY_TABLES:
        connection.execute(f'DROP TABLE "{table}"')


# --------------------------------------------------------------------------- #
# The bounded backup, taken through a second connection in a child process
# --------------------------------------------------------------------------- #


def bounded_backup(source: Path, destination: Path, *, deadline_s: float = BACKUP_DEADLINE_S) -> str:
    """Create and verify an online database backup through a child process with a hard deadline.

    Args:
        source: Existing workspace database being protected.
        destination: Backup path, which must not already exist.
        deadline_s: Maximum seconds allowed for the backup child; on timeout it is killed and any partial destination is renamed with ``.invalid``.

    Returns:
        Lowercase hexadecimal SHA-256 digest of the verified backup file after SQLite ``integrity_check`` returns ``"ok"``.

    Raises:
        BackupFailed: Destination already exists, child times out/fails, or integrity check rejects the backup. The source database is never modified by this function.

    Example:
        Before dropping legacy tables, ``digest = bounded_backup(workspace_db, backup_path)`` records the verified file digest in the retirement report; only a successful digest permits proceeding."""
    if destination.exists():
        raise BackupFailed(f"{destination} already exists")
    command = [sys.executable, "-m", __name__, str(source), str(destination)]
    process = subprocess.Popen(  # noqa: S603 - fixed interpreter and module
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        cwd=str(Path(__file__).resolve().parents[3]),
    )
    try:
        _out, err = process.communicate(timeout=deadline_s)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        _invalidate(destination)
        raise BackupFailed(f"the backup did not finish within {deadline_s} s") from None
    if process.returncode != 0:
        _invalidate(destination)
        raise BackupFailed(f"the backup failed: {err.strip()[-500:]}")
    check = sqlite3.connect(f"{destination.resolve().as_uri()}?mode=ro", uri=True)
    try:
        verdict = str(check.execute("PRAGMA integrity_check").fetchone()[0])
    finally:
        check.close()
    if verdict != "ok":
        _invalidate(destination)
        raise BackupFailed(f"the backup failed its integrity check: {verdict}")
    return hashlib.sha256(destination.read_bytes()).hexdigest()


def _invalidate(destination: Path) -> None:
    """Rename a partial backup file so it cannot be mistaken for a valid backup.

    Args:
        destination: Candidate backup file produced by a failed child or integrity check.

    Returns:
        None; if the file exists it is atomically renamed to the same name plus ``.invalid``; if absent nothing changes.

    Example:
        A timed-out ``workspace.sqlite3.backup`` is renamed ``workspace.sqlite3.backup.invalid`` before BackupFailed is raised."""
    if destination.exists():
        os.replace(destination, destination.with_name(destination.name + ".invalid"))


def _backup_child(source: str, destination: str) -> int:
    """Copy the source database to the destination using SQLite's online backup API in the child process.

    Args:
        source: Source database path encoded as a string.
        destination: New destination path encoded as a string.

    Returns:
        Process exit code 0 after the backup API completes and both connections close; SQLite errors propagate to the child process exit status.

    Example:
        The parent launches this module with the source workspace and a new backup path; a successful child exits 0, after which the parent independently runs ``PRAGMA integrity_check``."""
    reader = sqlite3.connect(f"{Path(source).resolve().as_uri()}?mode=ro", uri=True)
    target = sqlite3.connect(destination)
    try:
        reader.backup(target)
    finally:
        target.close()
        reader.close()
    return 0


def file_digest(path: Path) -> str:
    """Compute the SHA-256 digest of a file's exact bytes.

    Args:
        path: Existing file whose content identity is being recorded.

    Returns:
        64-character lowercase hexadecimal SHA-256 digest.

    Example:
        After the online backup passes integrity_check, ``file_digest(backup_path)`` returns the same digest used to bind the operator's retirement confirmation to that backup."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value: Any) -> str:
    """Serialize JSON-ready audit data with sorted keys and compact separators.

    Args:
        value: Snapshot/audit data representable by JSON; non-JSON objects are converted with ``str``.

    Returns:
        Deterministic compact JSON text for equal mapping content regardless of insertion order.

    Example:
        ``canonical({"world_id": "W0", "chapter_id": "ch.00012"})`` returns ``'{"chapter_id":"ch.00012","world_id":"W0"}'`` for stable report hashing."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


__all__ = [
    "BACKUP_DEADLINE_S",
    "BackupFailed",
    "LegacySnapshot",
    "bounded_backup",
    "canonical",
    "drop_legacy_tables_participant",
    "file_digest",
    "open_locked",
    "open_reader",
    "read_snapshot",
]


if __name__ == "__main__":
    raise SystemExit(_backup_child(sys.argv[1], sys.argv[2]))
