"""Serialization, time, and errors shared by Session repositories."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from control_plane import SessionNotFound


def utc_now() -> str:
    """Return the current UTC instant in ISO 8601 text with microseconds.

    Returns:
        Timezone-aware UTC timestamp string, such as
        ``"2026-10-09T12:34:56.123456+00:00"``. Session event and snapshot
        writers persist this representation for ordering and audit.

    Example:
        A ``SessionEventLog.append`` call uses this value as ``occurred_at``
        when a chapter-outline turn starts.
    """
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def canonical_json(value: Any) -> str:
    """Serialize JSON-compatible session data to deterministic compact JSON.

    Args:
        value: JSON-serializable value to persist, commonly a session-event
            payload or a materialized state snapshot. Mapping keys are sorted,
            Unicode is preserved, and separators contain no extra spaces.

    Returns:
        Canonical JSON text. For a chapter turn payload
        ``{"turn_id": "turn-outline-50", "chapter_id": "ch.00050"}``, the
        result is ``'{"chapter_id":"ch.00050","turn_id":"turn-outline-50"}'``.
        Unsupported values raise ``TypeError`` as ``json.dumps`` does.

    Example:
        ``canonical_json({"turn_id": "turn-outline-50", "chapter_id": "ch.00050"})``
        gives the same text regardless of mapping insertion order.
    """
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest_text(value: str) -> str:
    """Compute the lowercase SHA-256 hex digest of persisted text.

    Args:
        value: Exact UTF-8 text to fingerprint, typically canonical JSON for a
            session snapshot. Whitespace and key order are significant unless
            the caller first uses ``canonical_json``.

    Returns:
        A 64-character lowercase hexadecimal digest. The snapshot repository
        stores this alongside the JSON and checks it before trusting the
        snapshot during recovery.

    Example:
        ``digest_text('{"revision":12,"session_id":"session-novel-17"}')``
        returns the SHA-256 fingerprint used to validate those exact snapshot
        bytes after loading.
    """
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def expired(expires_at: str, now: str) -> bool:
    """Compare an expiry timestamp with a supplied current timestamp.

    Args:
        expires_at: ISO 8601 timestamp for a grant or lease deadline; a naive
            timestamp is interpreted as UTC. A session grant might expire at
            ``"2026-10-09T12:00:00+00:00"``.
        now: ISO 8601 comparison instant, also interpreted as UTC when naive;
            for example, ``"2026-10-09T12:01:00+00:00"``.

    Returns:
        ``True`` when the deadline is at or before the comparison instant, or
        when either timestamp has invalid ISO 8601 syntax. Otherwise returns
        ``False``. Non-string inputs raise ``AttributeError`` rather than being
        coerced.

    Example:
        A grant expiring at noon is expired at 12:01:
        ``expired("2026-10-09T12:00:00+00:00", "2026-10-09T12:01:00+00:00")``
        returns ``True``.
    """
    try:
        expiry = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
        current = datetime.fromisoformat(now.replace("Z", "+00:00"))
        if expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        return expiry <= current
    except ValueError:
        return True


class RevisionConflict(RuntimeError):
    """An optimistic revision check observed stale state.

    Example:
        ``item = RevisionConflict()``
    """


class IdempotencyConflict(RuntimeError):
    """An existing event ID was reused with different event data.

    Example:
        ``item = IdempotencyConflict()``
    """
