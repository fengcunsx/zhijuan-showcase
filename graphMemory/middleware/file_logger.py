import json
import logging
import os
from datetime import datetime
from logging.handlers import RotatingFileHandler

import graphMemory.config as config

_memory_logger: logging.Logger = None


def setup_file_logger(log_dir: str = None) -> logging.Logger:
    """Initialize the shared rotating writer log on first use.

    The first call creates the log directory and attaches one UTF-8 rotating
    handler. Later calls return the same process-wide logger and ignore a new
    ``log_dir`` argument.

    Args:
        log_dir: Optional directory for ``memory_writer.log``; when omitted, uses ``graphMemory.config.LOG_DIR``.

    Returns:
        The configured ``memory_writer`` logger. It logs INFO records as JSON lines and retains five 10 MiB backups.

    Example:
        During ``MemorySystem`` startup, ``setup_file_logger("logs/tcjbf")`` configures the writer audit file once; subsequent write batches reuse that logger."""
    global _memory_logger
    if _memory_logger is not None:
        return _memory_logger

    log_dir = log_dir or config.LOG_DIR
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger("memory_writer")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    handler = RotatingFileHandler(
        os.path.join(log_dir, "memory_writer.log"),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)

    _memory_logger = logger
    return logger


def get_file_logger() -> logging.Logger:
    """Return the process-wide graph-memory writer logger, creating it if needed.

    Returns:
        The logger configured by ``setup_file_logger``; it writes UTF-8 JSON records to the rotating memory-writer log.

    Example:
        ``logger = get_file_logger()`` lets the transaction layer emit a warning when post-commit audit logging fails."""
    global _memory_logger
    if _memory_logger is None:
        return setup_file_logger()
    return _memory_logger


def log_write_operation(batch_id: str, operation: str, target_uid: str, target_type: str, detail: dict):
    """Append one graph-write audit record to the configured writer log.

    Args:
        batch_id: WritePlan batch identifier, such as ``"extract-tcjbf-ch12"``.
        operation: Operation label recorded for the graph mutation, such as ``"entity_create"``.
        target_uid: Stable UID of the affected graph entity or relationship, such as ``"uid-linye-01"``.
        target_type: Graph target category, such as ``"Entity"`` or ``"KNOWS"``.
        detail: JSON-serializable operation details, such as ``{"novel_id": "tcjbf", "world_id": "W0", "chapter_id": "ch.00012"}``.

    Returns:
        ``None``; writes a JSON object with these fields and an ISO timestamp to the logger.

    Example:
        After the chapter-12 graph transaction commits, ``log_write_operation("extract-tcjbf-ch12", "entity_create", "uid-linye-01", "Entity", {"novel_id": "tcjbf", "world_id": "W0"})`` records the committed operation for audit."""
    logger = get_file_logger()
    logger.info(json.dumps({
        "batch_id": batch_id,
        "operation": operation,
        "target_uid": target_uid,
        "target_type": target_type,
        "detail": detail,
        "timestamp": datetime.now().isoformat(),
    }, ensure_ascii=False))
