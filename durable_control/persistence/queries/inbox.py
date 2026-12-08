"""Read-only views of the notification inbox and of open reconciliations."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from durable_control.model.enums import (
    NotificationState,
    ReconciliationState,
    Verdict,
)
from durable_control.persistence.queries.paging import Page, ScanWindow, page_of


@dataclass(frozen=True, slots=True)
class NotificationCandidate:
    """One PENDING inbox row, cited rather than copied.

    Args:
        notification_id: Stable inbox row identity consumed by the recipient Run.
        source_run_id: Run whose terminal verdict produced this notification.
        verdict: Persisted terminal verdict of the source Run.
        result_ref: Optional reference to the immutable published result body.
        created_order: Monotonic inbox order used to deliver older results first.
        created_at_us: Persisted creation instant in Unix microseconds.
        terminal_reason: Source Run's terminal reason code, or None if it has no
            such reason.

    Example:
        A chapter parent receiving a completed extraction child sees its child
        Run id, SUCCESS verdict, immutable result reference and inbox order; this
        row is only a candidate until the consume command commits delivery.
    """

    notification_id: str
    source_run_id: str
    verdict: Verdict
    result_ref: str | None
    created_order: int
    created_at_us: int
    terminal_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ReconciliationCandidate:
    """One OPEN uncertain-effect occurrence.

    Args:
        reconciliation_id: Identity of this OPEN uncertain-effect occurrence.
        effect_intent_id: Effect intent whose observed outcome remains uncertain.
        run_id: Run still blocked by this unresolved occurrence unless waived.
        source_attempt_id: Sealed Attempt that reported or exposed the uncertain
            effect.
        created_at_us: Persisted occurrence instant used for stable paging order.

    Example:
        If a chapter extraction Attempt reports that an alias write may have
        committed before the worker failed, this candidate identifies that effect
        and the Run that cannot automatically retry until it is resolved.
    """

    reconciliation_id: str
    effect_intent_id: str
    run_id: str
    source_attempt_id: str
    created_at_us: int


def pending_notifications(
    connection: sqlite3.Connection,
    *,
    recipient_run_id: str,
    count_limit: int = 20,
    byte_limit: int = 64_000,
) -> tuple[NotificationCandidate, ...]:
    """Read a recipient's PENDING inbox in stable order, bounded twice.

        Both a count and an estimated byte budget bound one read, so a large backlog
        or an oversized result cannot fill a context in one go — and because the
        order is stable and per-row state is the only fact, the oldest entries are
        never permanently starved.

        This is a read: it takes no claim and no long-lived cursor.

    Args:
        connection: Open read connection; this function neither claims nor
            consumes any notification.
        recipient_run_id: Run whose private inbox is being inspected; sharing an
            Agent implementation does not share inbox rows.
        count_limit: Maximum SQL rows considered for this batch.
        byte_limit: Approximate cumulative budget of result-reference and
            notification-id characters; the first row is retained even if it
            alone exceeds this budget.

    Returns:
        Notification candidates ordered by ``(created_order, notification_id)``, truncated at
        whichever bound is reached first.

    Example:
        The parent chapter Run reads its oldest pending extraction result first;
        a later consume command marks delivery, so a restart can safely read the
        same candidate again until consumption commits.
    """
    rows = connection.execute(
        """
        SELECT n.notification_id, n.source_run_id, n.verdict, n.result_ref,
               n.created_order, n.created_at_us,
               u.terminal_reason_code AS terminal_reason
          FROM durable_notifications AS n
          JOIN durable_runs AS u ON u.run_id = n.source_run_id
         WHERE n.recipient_run_id = ? AND n.state = ?
         ORDER BY n.created_order, n.notification_id
         LIMIT ?
        """,
        (recipient_run_id, str(NotificationState.PENDING), count_limit),
    ).fetchall()
    selected: list[NotificationCandidate] = []
    used = 0
    for row in rows:
        estimated = len(str(row["result_ref"] or "")) + len(str(row["notification_id"]))
        if selected and used + estimated > byte_limit:
            break
        used += estimated
        selected.append(
            NotificationCandidate(
                notification_id=str(row["notification_id"]),
                source_run_id=str(row["source_run_id"]),
                verdict=Verdict(str(row["verdict"])),
                result_ref=None if row["result_ref"] is None else str(row["result_ref"]),
                created_order=int(row["created_order"]),
                created_at_us=int(row["created_at_us"]),
                terminal_reason=(None if row["terminal_reason"] is None
                                 else str(row["terminal_reason"])),
            )
        )
    return tuple(selected)


def open_reconciliations(
    connection: sqlite3.Connection,
    *,
    window: ScanWindow = ScanWindow(),
    run_id: str | None = None,
) -> Page[ReconciliationCandidate]:
    """Read OPEN occurrences, optionally narrowed to one Run.

        An open occurrence blocks that Run's automatic recovery. It never expires on
        its own, and the Run it came from may already have ended in FAILURE: the fact
        outlives the execution that produced it.

    Args:
        connection: Open read connection for the durable reconciliation table.
        window: Maximum scan size and exclusive cursor over creation instant/id.
        run_id: Optional Run filter; None pages unresolved effects across Runs.

    Returns:
        Page of OPEN reconciliation candidates ordered by creation instant then
        id, with a continuation cursor when the scan limit is reached.

    Example:
        An operator listing all unresolved novel-writing effects passes no Run
        filter and follows each returned page cursor; filtering by one chapter Run
        exposes only effects that block that Run's retry.
    """
    if window.cursor is None:
        created_at, identity = -1, ""
    else:
        created_at, identity = int(window.cursor[0]), str(window.cursor[1])  # type: ignore[arg-type]
    rows = connection.execute(
        """
        SELECT reconciliation_id, effect_intent_id, run_id, source_attempt_id,
               created_at_us
          FROM durable_reconciliations
         WHERE state = ?
           AND (? IS NULL OR run_id = ?)
           AND (created_at_us, reconciliation_id) > (?, ?)
         ORDER BY created_at_us, reconciliation_id
         LIMIT ?
        """,
        (
            str(ReconciliationState.OPEN),
            run_id,
            run_id,
            created_at,
            identity,
            window.scan_limit,
        ),
    ).fetchall()
    candidates = tuple(
        ReconciliationCandidate(
            reconciliation_id=str(row["reconciliation_id"]),
            effect_intent_id=str(row["effect_intent_id"]),
            run_id=str(row["run_id"]),
            source_attempt_id=str(row["source_attempt_id"]),
            created_at_us=int(row["created_at_us"]),
        )
        for row in rows
    )
    return page_of(
        candidates,
        scan_limit=window.scan_limit,
        cursor_of=lambda item: (item.created_at_us, item.reconciliation_id),
    )
