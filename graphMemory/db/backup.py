"""Database backup and restore via neo4j-admin.

Backup: online via `neo4j-admin database backup` (Enterprise), no stop needed.
Restore: offline via `neo4j-admin database restore`, requires stop.
"""

import json
import logging
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import graphMemory.config as config

logger = logging.getLogger(__name__)

BACKUP_SUFFIX = ".backup"


def create_backup(label="", backup_dir=None) -> dict:
    """Create an online Neo4j database backup and register it in the backup index.

The database remains online during ``neo4j-admin database backup``. The helper creates the destination directory, ensures Java is discoverable, selects the newest matching ``.backup`` file, and appends its metadata to ``index.json``. The backup file is created before the index write; an index failure can therefore leave a valid but unregistered backup file.

    Args:
        label: Human-readable reason for the snapshot, such as ``before-chapter-12-key-extraction``.
        backup_dir: Optional destination directory; defaults to the configured backup directory. A novel-scoped folder such as ``data/backups/tcjbf`` keeps snapshots identifiable by project.

    Returns:
        Mapping with ``ok=True``, generated UTC ``backup_id``, backup filename, supplied label, and ISO-8601 UTC timestamp.

    Raises:
        RuntimeError: If Java or ``neo4j-admin`` cannot be located, the command fails, or no matching backup file appears after the command.

    Example:
        create_backup(label="before-chapter-12-key-extraction", backup_dir="data/backups/tcjbf") returns the indexable snapshot metadata for the graph state before chapter 12 extraction writes."""
    db = config.NEO4J_DATABASE
    if backup_dir is None:
        backup_dir = config.BACKUP_DIR
    backup_dir = str(Path(backup_dir).resolve())
    os.makedirs(backup_dir, exist_ok=True)

    _ensure_java_home()

    backup_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    timestamp = datetime.now(timezone.utc).isoformat()

    logger.info("Starting online backup...")
    args = ["database", "backup", "--to-path", backup_dir, db]
    _run_neo4j_admin(*args)

    # neo4j-admin names the file: neo4j-2026-06-10T12-07-37.backup
    backup_files = sorted(
        Path(backup_dir).glob(f"{db}-*{BACKUP_SUFFIX}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not backup_files:
        raise RuntimeError(f"No backup file found in {backup_dir} after backup")
    backup_file = backup_files[0].name

    _add_to_index(backup_dir, {
        "backup_id": backup_id,
        "label": label,
        "file": backup_file,
        "timestamp": timestamp,
        "database": db,
    })

    logger.info(f"Backup created: {backup_id} → {backup_file}")
    return {
        "ok": True,
        "backup_id": backup_id,
        "file": backup_file,
        "label": label,
        "timestamp": timestamp,
    }


def restore_backup(backup_id_or_path, backup_dir=None, dry_run=False) -> dict:
    """Restore a Neo4j database from an indexed backup ID or a direct ``.backup`` path.

    A dry run only resolves the file and reports its path. A real restore stops Neo4j, invokes ``neo4j-admin database restore --overwrite-destination=true``, and attempts to start Neo4j in a ``finally`` block even when the restore command fails.

    Args:
        backup_id_or_path: ID from ``list_backups`` or an existing backup file path; for example, the ID recorded before chapter-12 extraction.
        backup_dir: Directory containing the backup and ``index.json``; defaults to the configured backup directory.
        dry_run: When true, validate path resolution without stopping or modifying the database; use this to verify that the chapter-12 pre-extraction snapshot is available.

    Returns:
        Mapping with ``ok``, the supplied backup identifier/path in ``backup_id``, and a message naming the resolved path or completed restore.

    Raises:
        FileNotFoundError: If the requested ID/path or its indexed backup file is missing.
        RuntimeError: If neo4j-admin fails during restore; Neo4j restart is still attempted.

    Example:
        restore_backup("20261008_093000", backup_dir="data/backups/tcjbf", dry_run=True) returns ``ok=True`` and a message naming the file without stopping the graph used by the chapter writer."""
    db = config.NEO4J_DATABASE
    if backup_dir is None:
        backup_dir = config.BACKUP_DIR

    backup_path = _resolve_backup_path(backup_id_or_path, backup_dir)

    if dry_run:
        return {
            "ok": True,
            "backup_id": backup_id_or_path,
            "message": f"Dry run: would restore from {backup_path}",
        }

    _ensure_java_home()

    logger.info("Stopping Neo4j for restore...")
    _stop_neo4j()

    try:
        args = [
            "database", "restore",
            "--from-path", backup_path,
            "--overwrite-destination=true",
            db,
        ]
        _run_neo4j_admin(*args)
    finally:
        logger.info("Starting Neo4j after restore...")
        _start_neo4j()

    logger.info(f"Database restored from {backup_path}")
    return {
        "ok": True,
        "backup_id": backup_id_or_path,
        "message": f"Database restored from {backup_path}",
    }


def list_backups(backup_dir=None) -> list[dict]:
    """List the backup records stored in ``index.json``.

    Args:
        backup_dir: Directory containing the backup index; defaults to the configured backup directory.

    Returns:
        List of index mappings. Each created-backup record has ``backup_id``, ``label``, ``file``, ``timestamp``, and ``database``; an absent index yields an empty list.

    Example:
        list_backups("data/backups/tcjbf") returns the snapshots available before or after chapter 12 graph extraction."""
    if backup_dir is None:
        backup_dir = config.BACKUP_DIR
    index = _load_index(backup_dir)
    return index.get("backups", [])


# ── helpers ──────────────────────────────────────────────────

def _resolve_backup_path(backup_id_or_path, backup_dir):
    """Resolve a backup identifier or direct path to an existing absolute file path.

    Args:
        backup_id_or_path: Existing path, or ``backup_id`` from an index entry such as the snapshot taken before chapter 12 extraction.
        backup_dir: Directory containing ``index.json`` and the indexed backup file.

    Returns:
        Absolute filesystem path as a string. Direct existing paths take precedence; indexed IDs are resolved against the recorded filename.

    Raises:
        FileNotFoundError: If the path does not exist, the ID is not indexed, or the indexed file has been moved or deleted.

    Example:
        _resolve_backup_path("20261008_093000", "data/backups/tcjbf") returns the absolute path of that indexed snapshot before restore_backup passes it to Neo4j."""
    path = Path(backup_id_or_path)
    if path.exists():
        return str(path.resolve())

    index = _load_index(backup_dir)
    for entry in index.get("backups", []):
        if entry["backup_id"] == backup_id_or_path:
            p = Path(backup_dir) / entry["file"]
            if p.exists():
                return str(p.resolve())
            raise FileNotFoundError(
                f"Backup file '{entry['file']}' not found in {backup_dir}. "
                f"The file may have been moved or deleted."
            )

    raise FileNotFoundError(
        f"Backup '{backup_id_or_path}' not found. "
        f"Use list_backups() to see available backups."
    )


def _ensure_java_home():
    """Ensure ``JAVA_HOME`` is available to the Neo4j administration scripts.

    If the environment variable is already set, this function leaves it unchanged. Otherwise it searches the Neo4j Desktop runtime folders associated with ``NEO4J_HOME`` and selects the latest matching Zulu runtime directory.

    Returns:
        None. Sets ``os.environ["JAVA_HOME"]`` only when a runtime is discovered.

    Raises:
        RuntimeError: If neither ``JAVA_HOME`` nor a discoverable runtime under ``NEO4J_HOME`` is available.

    Example:
        Before creating the chapter-12 pre-extraction database snapshot, create_backup calls this helper so its PowerShell invocation can locate ``java.exe``."""
    if os.environ.get("JAVA_HOME"):
        return

    candidates = []
    neo4j_home = config.NEO4J_HOME
    if neo4j_home:
        desktop_root = Path(neo4j_home).parent.parent.parent
        runtime_dir = desktop_root / "Cache" / "runtime"
        if runtime_dir.exists():
            candidates = sorted(runtime_dir.glob("zulu*-win_x64"), reverse=True)

    if not candidates:
        raise RuntimeError(
            "Cannot find JAVA_HOME. Set JAVA_HOME environment variable "
            "or NEO4J_HOME to point to your Neo4j DBMS installation."
        )

    java_home = str(candidates[0])
    os.environ["JAVA_HOME"] = java_home
    logger.info(f"Auto-detected JAVA_HOME={java_home}")


def _find_neo4j_admin():
    """Find the configured ``neo4j-admin`` executable or PowerShell script.

    The search uses ``NEO4J_BIN`` when configured, otherwise ``NEO4J_HOME / "bin"``; within that directory it prefers ``neo4j-admin.ps1``, then ``.bat``, then the extensionless executable.

    Returns:
        Filesystem path string for the first matching command.

    Raises:
        RuntimeError: If neither configuration points to a directory containing a supported script.

    Example:
        _run_neo4j_admin uses this path when it creates the graph snapshot labelled before chapter 12 extraction."""
    if config.NEO4J_BIN:
        bin_dir = Path(config.NEO4J_BIN)
    elif config.NEO4J_HOME:
        bin_dir = Path(config.NEO4J_HOME) / "bin"
    else:
        bin_dir = None

    if bin_dir:
        for name in ["neo4j-admin.ps1", "neo4j-admin.bat", "neo4j-admin"]:
            p = bin_dir / name
            if p.exists():
                return str(p)

    raise RuntimeError(
        "Cannot find neo4j-admin. Set NEO4J_HOME or NEO4J_BIN in config."
    )


def _run_neo4j_admin(*args, timeout=300):
    """Run ``neo4j-admin`` with the supplied arguments and return its standard output.

    The command is executed through PowerShell with the current environment and a captured text result. A nonzero exit status is converted to ``RuntimeError`` containing the available stderr or stdout text.

    Args:
        args: Ordered command arguments, such as ``("database", "backup", "--to-path", "data/backups/tcjbf", "neo4j")`` for an online backup.
        timeout: Maximum subprocess duration in seconds; defaults to 300.

    Returns:
        Standard output text from the successful Neo4j administration command.

    Raises:
        RuntimeError: If the command returns a nonzero exit status.
        subprocess.TimeoutExpired: If the command exceeds ``timeout``.

    Example:
        _run_neo4j_admin("database", "backup", "--to-path", "data/backups/tcjbf", "neo4j") runs the pre-chapter-12 graph snapshot command and returns the tool's output."""
    script = _find_neo4j_admin()
    env = os.environ.copy()
    cmd = ["powershell.exe", "-NoProfile", "-NonInteractive",
           "-ExecutionPolicy", "Bypass", "-File", script, *args]
    logger.debug(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True,
                           env=env, timeout=timeout)
    if result.returncode != 0:
        stderr = result.stderr or result.stdout or ""
        raise RuntimeError(f"neo4j-admin failed (exit {result.returncode}):\n{stderr.strip()}")
    return result.stdout


def _stop_neo4j(timeout=60):
    """Stop the Neo4j process before an offline database restore.

    The helper kills processes identified as Neo4j and then polls for shutdown. Its ``timeout`` argument is currently not forwarded: the shutdown poll uses a fixed 30-second limit.

    Args:
        timeout: Accepted compatibility parameter; it does not change the fixed polling limit used by this implementation.

    Returns:
        None. Failure to identify or confirm shutdown is logged by the lower-level helpers rather than raised here.

    Example:
        restore_backup calls _stop_neo4j before replacing the configured graph database from a chapter-12 backup."""
    _kill_neo4j_process()
    _wait_for_shutdown(timeout=30)


def _start_neo4j(timeout=60):
    """Launch the configured Neo4j management script with its ``start`` command.

    The subprocess receives the inherited environment and is allowed up to ``timeout`` seconds; after it returns, this helper waits eight seconds but does not verify that the database is ready or inspect the process return code.

    Args:
        timeout: Maximum subprocess duration in seconds; defaults to 60.

    Returns:
        None after issuing the start command and fixed readiness delay.

    Raises:
        subprocess.TimeoutExpired: If the management script exceeds ``timeout``.

    Example:
        restore_backup invokes _start_neo4j in its ``finally`` block after attempting to restore the chapter-12 graph snapshot."""
    script = _find_neo4j_script()
    env = os.environ.copy()
    cmd = ["powershell.exe", "-NoProfile", "-NonInteractive",
           "-ExecutionPolicy", "Bypass", "-File", script, "start"]
    subprocess.run(cmd, capture_output=True, text=True,
                   env=env, timeout=timeout)
    logger.info("Neo4j start initiated, waiting for ready state...")
    time.sleep(8)


def _find_neo4j_script():
    """Find the configured Neo4j management script used to start the database.

    The search uses ``NEO4J_BIN`` when configured, otherwise ``NEO4J_HOME / "bin"``, and checks ``neo4j.ps1``, ``neo4j.bat``, then ``neo4j``.

    Returns:
        Filesystem path string for the first matching script.

    Raises:
        RuntimeError: If the configuration is missing or no supported script exists in the selected directory.

    Example:
        _start_neo4j uses this path when restore_backup restarts the database after replacing its graph store."""
    if config.NEO4J_BIN:
        bin_dir = Path(config.NEO4J_BIN)
    elif config.NEO4J_HOME:
        bin_dir = Path(config.NEO4J_HOME) / "bin"
    else:
        raise RuntimeError("Cannot find neo4j script. Set NEO4J_HOME.")

    for name in ["neo4j.ps1", "neo4j.bat", "neo4j"]:
        p = bin_dir / name
        if p.exists():
            return str(p)

    raise RuntimeError(f"neo4j script not found in {bin_dir}")


def _kill_neo4j_process():
    """Terminate Java processes identified as Neo4j during offline restore.

    On Windows, the helper first searches command lines for Neo4j and falls back to the largest Java process if none match; it then issues ``taskkill`` and waits briefly. Exceptions are caught and logged as warnings.

    Returns:
        None. Matching process IDs are terminated on a best-effort basis.

    Example:
        _stop_neo4j invokes this helper before restoring a graph snapshot so Neo4j no longer holds the database files open."""
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive",
             "-ExecutionPolicy", "Bypass", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='java.exe'\" | "
             "Select-Object ProcessId, CommandLine | "
             "ForEach-Object { if($_.CommandLine -like '*neo4j*' -or "
             "$_.CommandLine -like '*Neo4j*') { $_.ProcessId } }"],
            capture_output=True, text=True, timeout=15,
        )
        pids = [line.strip() for line in result.stdout.splitlines() if line.strip().isdigit()]
        if not pids:
            # Fallback: find java processes with large memory (likely Neo4j)
            result2 = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive",
                 "-ExecutionPolicy", "Bypass", "-Command",
                 "Get-CimInstance Win32_Process -Filter \"Name='java.exe'\" | "
                 "Select-Object ProcessId, WorkingSetSize | "
                 "Sort-Object WorkingSetSize -Descending | "
                 "Select-Object -First 1 | ForEach-Object { $_.ProcessId }"],
                capture_output=True, text=True, timeout=15,
            )
            pids = [line.strip() for line in result2.stdout.splitlines() if line.strip().isdigit()]
        for pid in pids:
            logger.info(f"Killing Neo4j process (PID {pid})...")
            subprocess.run(["taskkill", "/PID", pid, "/F"],
                          capture_output=True, timeout=10)
        if pids:
            time.sleep(3)
    except Exception as e:
        logger.warning(f"Failed to kill Neo4j process: {e}")


def _wait_for_shutdown(timeout=30):
    """Poll Windows process information until no Neo4j command line remains or the timeout expires.

    Args:
        timeout: Maximum polling duration in seconds; defaults to 30.

    Returns:
        None. Logs confirmation when shutdown is observed; on timeout it logs a warning and returns without raising.

    Example:
        _stop_neo4j calls _wait_for_shutdown(timeout=30) after terminating Neo4j before the offline restore command."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive",
                 "-ExecutionPolicy", "Bypass", "-Command",
                 "Get-CimInstance Win32_Process -Filter \"Name='java.exe'\" | "
                 "Where-Object { $_.CommandLine -like '*neo4j*' -or "
                 "$_.CommandLine -like '*Neo4j*' }"],
                capture_output=True, text=True, timeout=10,
            )
            if "neo4j" not in result.stdout.lower():
                logger.info("Neo4j shut down confirmed")
                return
        except Exception:
            pass
        time.sleep(2)
    logger.warning("Could not confirm Neo4j shutdown within timeout")


# ── index management ──────────────────────────────────────────

def _load_index(backup_dir):
    """Load ``index.json`` from a backup directory, using an empty index when absent.

    Args:
        backup_dir: Directory containing the backup index, such as ``data/backups/tcjbf``.

    Returns:
        Parsed JSON value expected to be a mapping with a ``backups`` list. A missing index returns ``{"backups": []}``; an existing index is not schema-validated.

    Raises:
        json.JSONDecodeError: The existing index is not valid JSON.
        OSError: The index cannot be read.

    Example:
        ``_load_index("data/backups/tcjbf")`` returns the saved backup records, or ``{"backups": []}`` before a backup has been indexed."""
    index_path = Path(backup_dir) / "index.json"
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"backups": []}


def _save_index(backup_dir, index_data):
    """Write the backup index through a temporary file and replace the prior index.

    Args:
        backup_dir: Directory where ``index.json`` is stored.
        index_data: Complete JSON-serializable index mapping, normally containing the existing ``backups`` list plus the newly created snapshot record.

    Returns:
        None after ``index.json.tmp`` is written and replaced into ``index.json``.

    Raises:
        OSError: If the temporary write or replace fails.
        TypeError: If ``index_data`` cannot be serialized as JSON.

    Example:
        _save_index("data/backups/tcjbf", {"backups": [{"backup_id": "20261008_093000", "label": "before-chapter-12-key-extraction", "file": "neo4j-chapter12.backup", "timestamp": "2026-10-08T09:30:00+00:00", "database": "neo4j"}]}) records a snapshot for later list_backups and restore_backup calls."""
    index_path = Path(backup_dir) / "index.json"
    tmp_path = index_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(index_data, f, ensure_ascii=False, indent=2)
    tmp_path.replace(index_path)


def _add_to_index(backup_dir, entry):
    """Append one completed backup record to the backup index.

    Args:
        backup_dir: Directory containing ``index.json``.
        entry: Metadata mapping for the completed backup, including generated ID, label, filename, timestamp, and database name.

    Returns:
        None after the existing index is loaded, the record is appended, and the complete index is saved. The helper does not deduplicate IDs.

    Raises:
        OSError: The index cannot be read, written, or replaced.
        json.JSONDecodeError: An existing index is invalid JSON.
        TypeError: The updated index is not JSON-serializable.

    Example:
        After Neo4j writes a backup for the TCJBF database, passing its generated ID, backup filename, timestamp, and label to ``_add_to_index("data/backups/tcjbf", entry)`` makes the record available to ``list_backups``."""
    index = _load_index(backup_dir)
    index.setdefault("backups", []).append(entry)
    _save_index(backup_dir, index)
