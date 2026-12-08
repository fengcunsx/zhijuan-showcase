"""One typed, immutable terminal record shared by Waits and notifications."""

from __future__ import annotations

import sqlite3

from durable_control.errors import PreconditionFailed
from durable_control.model.enums import ResultKind, RunStage, StorageKind
from durable_control.model.evidence import canonical_json
from durable_control.persistence.internals import ResultBody


def terminal_record_body(run_row: sqlite3.Row) -> ResultBody:
    """Build the stable EVIDENCE body used by terminal publication, Waits and notifications.

    Args:
        run_row: Persisted Run row with ``stage=TERMINAL``, verdict,
            ``terminal_reason_code``, version, id and nullable business ``result_ref``.

    Returns:
        Deterministic inline EVIDENCE ``ResultBody`` whose ref is
        ``runterminal:v1:<run_id>`` and whose canonical JSON body contains the Run
        id, terminal version, verdict, terminal reason and nullable business result
        ref. Rebuilding from the same terminal row produces the same body.

    Raises:
        PreconditionFailed: If stage is not TERMINAL, or the terminal row lacks its verdict or terminal reason.

    Example:
        For terminal Run ``run-novel7-ch12-export`` at version 8 with SUCCESS and
        HANDLER_SUCCESS, the body ref is
        ``runterminal:v1:run-novel7-ch12-export``; its payload records version 8 and
        the separate business output ref ``result:run-novel7-ch12-export``."""
    if RunStage(str(run_row["stage"])) is not RunStage.TERMINAL:
        raise PreconditionFailed("a terminal record needs a terminal Run")
    if run_row["verdict"] is None or run_row["terminal_reason_code"] is None:
        raise PreconditionFailed("a terminal record needs a verdict and reason")
    run_id = str(run_row["run_id"])
    return ResultBody(
        result_ref=f"runterminal:v1:{run_id}",
        result_kind=ResultKind.EVIDENCE,
        storage_kind=StorageKind.INLINE,
        payload_json=canonical_json({
            "run_id": run_id,
            "terminal_version": int(run_row["version"]),
            "verdict": str(run_row["verdict"]),
            "terminal_reason": str(run_row["terminal_reason_code"]),
            "result_ref": None if run_row["result_ref"] is None else str(run_row["result_ref"]),
        }),
    )


def require_business_result(body: ResultBody) -> None:
    """Reject terminal evidence when a command expects a Run's business result.

    Args:
        body: Candidate result referenced by the Run. Only ``RUN_OUTPUT`` and
            ``RUN_ERROR`` represent business output or failure content;
            ``EVIDENCE`` carries terminal state separately.

    Returns:
        None when body.result_kind is RUN_OUTPUT or RUN_ERROR, allowing the caller to bind its result_ref. It performs no database write.

    Raises:
        PreconditionFailed: If body uses EVIDENCE or any other non-business result kind.

    Example:
        Sealing ``run-novel7-ch12-export`` may reference a ``RUN_OUTPUT`` body such
        as ``result:run-novel7-ch12-export`` containing the exported chapter path;
        passing its ``runterminal:v1:run-novel7-ch12-export`` EVIDENCE body instead
        raises ``PreconditionFailed``."""
    if body.result_kind not in (ResultKind.RUN_OUTPUT, ResultKind.RUN_ERROR):
        raise PreconditionFailed("a business result must use RUN_OUTPUT or RUN_ERROR")
