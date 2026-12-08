"""Archiving a session on the v2 path, under the durable archive gate (Q17).

Ruling Q17 (2026-09-23): a session may not be archived while it has an OPEN
reconciliation obligation or a Run that is not TERMINAL; there is no hand-over
protocol yet, so the only answer is to refuse. The gate itself is a trigger
``durable_control`` installs on ``session_events``: it runs in the very
transaction that appends ``SessionArchived``, so every write path meets it.
This module is the explicit operation on top of it, translating the trigger's
abort into a typed refusal.

The production composition root exposes it as ``TurnCoordinator.archive``.
"""

from __future__ import annotations

from durable_control.schema.triggers import is_archive_refusal
from main_agent.events import EventType
from main_agent.session_store import SessionStore


class SessionArchiveRefused(Exception):
    """The session still has an OPEN obligation or a non-terminal Run.

    Example:
        ``archive_session`` raises this when the durable gate finds an open
        reconciliation or non-terminal Run and leaves the session unarchived.
    """


def archive_session(store: SessionStore, session_id: str, *, actor: str = "host") -> None:
    """Append ``SessionArchived``, or refuse under the durable archive gate.

    Args:
        store: SessionStore whose event log shares the durable control database.
        session_id: Session being archived, e.g. ``"session-novel-17"``.
        actor: Event actor recorded for the archival request, normally
            ``"host"``.

    Raises:
        SessionArchiveRefused: If the gate refused; nothing was written.

    Returns:
        ``None`` after appending ``SessionArchived``. If the database archive
        trigger refuses because work remains active, no archive event commits.

    Example:
        ``archive_session(store, "session-novel-17")`` appends the archive event
        only after durable state has no open reconciliation or non-terminal Run.
    """
    try:
        store.append(session_id, EventType.SESSION_ARCHIVED, {}, actor=actor)
    except Exception as error:
        if is_archive_refusal(error):
            raise SessionArchiveRefused(
                f"session {session_id!r} has open reconciliation obligations or non-terminal runs"
            ) from error
        raise
