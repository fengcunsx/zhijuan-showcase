"""Triggers this schema installs: the archive gate and the Q23 audit guards.

The archive gate (open design question Q17, ruled 2026-09-23; ADR-0029 §19):
a session may not be archived while it has an OPEN reconciliation obligation or
a Run that is not TERMINAL. The check runs as a ``BEFORE INSERT`` trigger on
``session_events``, so it is in the very transaction that would append
``SessionArchived`` — every write path, including a direct append, meets it —
and ``durable_control`` still never imports the application. Together with
``create_run`` refusing any Run in an archived session, an archived session can
never hold an OPEN obligation that nobody waived.

Version 6 (Q23 design W2, §2.2, §2.3, §5.3) changes the gate in one respect: an
OPEN obligation a person has explicitly waived no longer blocks archiving. It
stays OPEN — its effect is still unknown — so every other reader of
``state = 'OPEN'`` (recovery claims, C17) keeps blocking on it. The remaining
triggers guard the new audit rows:

* a waiver may only be inserted for an OPEN obligation on a TERMINAL Run whose
  reason is not ``REMOTE_UNCONFIRMED``, and is never updated or deleted;
* a conflict record is append-only;
* an obligation is closed with a typed ``closed_by_kind``, and
  ``decision_event_id`` is present exactly for a human decision; neither is
  set while OPEN nor changed once RESOLVED.
"""

from __future__ import annotations

from durable_control.persistence.session_authority import EVENTS_TABLE, SESSION_ARCHIVED

#: Message the trigger aborts with; the application translates it.
ARCHIVE_REFUSED = "durable_control: session has open reconciliation obligations or non-terminal runs"

#: Messages of the Q23 guards.
WAIVER_INELIGIBLE = (
    "durable_control: a waiver needs an OPEN obligation on a TERMINAL run "
    "whose reason is not REMOTE_UNCONFIRMED"
)
#: Version 7's eligibility message (Q24 S3): a remote-stop doubt may be waived
#: only once its Run is TERMINAL and, for a confirmable stop, ended
#: FAILURE / REMOTE_STOP_UNCONFIRMED.
WAIVER_INELIGIBLE_V7 = (
    "durable_control: a waiver needs an OPEN obligation on a TERMINAL run; an "
    "unconfirmed confirmable remote stop only after FAILURE / REMOTE_STOP_UNCONFIRMED"
)
WAIVER_IMMUTABLE = "durable_control: a waiver is never updated or deleted"
CONFLICT_IMMUTABLE = "durable_control: a conflict record is never updated or deleted"
CLOSURE_UNTYPED = (
    "durable_control: an obligation is closed with a typed closed_by_kind, and "
    "decision_event_id exactly for a human decision"
)
REMOTE_STOP_DEADLINE_INVALID = (
    "durable_control: a remote-stop deadline exists exactly for a REMOTE_UNCONFIRMED "
    "obligation of a REMOTE_CONFIRMABLE run, and never changes"
)
REMOTE_STOP_CLOSURE_INVALID = (
    "durable_control: a REMOTE_UNCONFIRMED obligation closes only as "
    "REMOTE_STOP_CONFIRMED by ADAPTER_PROBE, and nothing else closes that way"
)

#: The archive gate as version 5 installed it. Kept so the offline upgrade can
#: recognise a genuine version-5 database; never installed by this version.
V5_ARCHIVE_GATE = f"""
    CREATE TRIGGER durable_session_archive_gate
    BEFORE INSERT ON {EVENTS_TABLE}
    WHEN NEW.event_type = '{SESSION_ARCHIVED}'
     AND (
        EXISTS (
            SELECT 1 FROM durable_reconciliations AS r
              JOIN durable_runs AS u ON u.run_id = r.run_id
             WHERE u.session_id = NEW.session_id AND r.state = 'OPEN'
        )
        OR EXISTS (
            SELECT 1 FROM durable_runs
             WHERE session_id = NEW.session_id AND stage <> 'TERMINAL'
        )
     )
    BEGIN
        SELECT RAISE(ABORT, '{ARCHIVE_REFUSED}');
    END
    """

#: Every trigger version 5 installed, by the statement that created it.
V5_TRIGGER_STATEMENTS: tuple[str, ...] = (V5_ARCHIVE_GATE,)

#: Triggers of version 5 that version 6 drops and recreates with new text.
V6_REPLACED_TRIGGERS: tuple[str, ...] = ("durable_session_archive_gate",)

_ARCHIVE_GATE = f"""
    CREATE TRIGGER durable_session_archive_gate
    BEFORE INSERT ON {EVENTS_TABLE}
    WHEN NEW.event_type = '{SESSION_ARCHIVED}'
     AND (
        EXISTS (
            SELECT 1 FROM durable_reconciliations AS r
              JOIN durable_runs AS u ON u.run_id = r.run_id
             WHERE u.session_id = NEW.session_id AND r.state = 'OPEN'
               AND NOT EXISTS (
                   SELECT 1 FROM durable_reconciliation_waivers AS w
                    WHERE w.reconciliation_id = r.reconciliation_id
               )
        )
        OR EXISTS (
            SELECT 1 FROM durable_runs
             WHERE session_id = NEW.session_id AND stage <> 'TERMINAL'
        )
     )
    BEGIN
        SELECT RAISE(ABORT, '{ARCHIVE_REFUSED}');
    END
    """

_WAIVER_ELIGIBILITY = f"""
    CREATE TRIGGER durable_reconciliation_waiver_eligibility
    BEFORE INSERT ON durable_reconciliation_waivers
    WHEN NOT EXISTS (
        SELECT 1 FROM durable_reconciliations AS r
          JOIN durable_runs AS u ON u.run_id = r.run_id
         WHERE r.reconciliation_id = NEW.reconciliation_id
           AND r.state = 'OPEN'
           AND r.reason_code <> 'REMOTE_UNCONFIRMED'
           AND u.stage = 'TERMINAL'
    )
    BEGIN
        SELECT RAISE(ABORT, '{WAIVER_INELIGIBLE}');
    END
    """

#: Version 7 (Q24 S3, R9 revised). Inside ``EXISTS`` a NULL comparison drops the
#: row, so an incomplete row is refused rather than admitted (S20).
_WAIVER_ELIGIBILITY_V7 = f"""
    CREATE TRIGGER durable_reconciliation_waiver_eligibility
    BEFORE INSERT ON durable_reconciliation_waivers
    WHEN NOT EXISTS (
        SELECT 1 FROM durable_reconciliations AS r
          JOIN durable_runs AS u ON u.run_id = r.run_id
         WHERE r.reconciliation_id = NEW.reconciliation_id
           AND r.state = 'OPEN'
           AND u.stage = 'TERMINAL'
           AND (r.reason_code <> 'REMOTE_UNCONFIRMED'
                OR u.cap_cancellation <> 'REMOTE_CONFIRMABLE'
                OR (u.verdict = 'FAILURE'
                    AND u.terminal_reason_code = 'REMOTE_STOP_UNCONFIRMED'))
    )
    BEGIN
        SELECT RAISE(ABORT, '{WAIVER_INELIGIBLE_V7}');
    END
    """

_WAIVER_NO_UPDATE = f"""
    CREATE TRIGGER durable_reconciliation_waiver_no_update
    BEFORE UPDATE ON durable_reconciliation_waivers
    BEGIN
        SELECT RAISE(ABORT, '{WAIVER_IMMUTABLE}');
    END
    """

_WAIVER_NO_DELETE = f"""
    CREATE TRIGGER durable_reconciliation_waiver_no_delete
    BEFORE DELETE ON durable_reconciliation_waivers
    BEGIN
        SELECT RAISE(ABORT, '{WAIVER_IMMUTABLE}');
    END
    """

_CONFLICT_NO_UPDATE = f"""
    CREATE TRIGGER durable_reconciliation_conflict_no_update
    BEFORE UPDATE ON durable_reconciliation_conflicts
    BEGIN
        SELECT RAISE(ABORT, '{CONFLICT_IMMUTABLE}');
    END
    """

_CONFLICT_NO_DELETE = f"""
    CREATE TRIGGER durable_reconciliation_conflict_no_delete
    BEFORE DELETE ON durable_reconciliation_conflicts
    BEGIN
        SELECT RAISE(ABORT, '{CONFLICT_IMMUTABLE}');
    END
    """

_CLOSURE_TYPED = f"""
    CREATE TRIGGER durable_reconciliation_closure_typed
    BEFORE UPDATE ON durable_reconciliations
    WHEN (NEW.state = 'OPEN'
          AND (NEW.closed_by_kind IS NOT NULL OR NEW.decision_event_id IS NOT NULL))
      OR (OLD.state = 'OPEN' AND NEW.state = 'RESOLVED'
          AND (NEW.closed_by_kind IS NULL
               OR (NEW.closed_by_kind = 'HUMAN_DECISION')
                  <> (NEW.decision_event_id IS NOT NULL)))
      OR (OLD.state = 'RESOLVED'
          AND (NEW.closed_by_kind IS NOT OLD.closed_by_kind
               OR NEW.decision_event_id IS NOT OLD.decision_event_id))
    BEGIN
        SELECT RAISE(ABORT, '{CLOSURE_UNTYPED}');
    END
    """

#: The remote-stop deadline exists exactly for a confirmable remote-stop doubt
#: (Q24 §2.2) and is written once, in the registering seal. Every operand is
#: non-NULL by construction (``IS``, ``EXISTS``, NOT NULL columns), so the
#: ``WHEN`` is always true or false (S20).
_REMOTE_STOP_DEADLINE_ON_INSERT = f"""
    CREATE TRIGGER durable_reconciliation_remote_stop_deadline
    BEFORE INSERT ON durable_reconciliations
    WHEN (NEW.remote_stop_deadline_at_us IS NOT NULL)
      <> (NEW.reason_code IS 'REMOTE_UNCONFIRMED'
          AND EXISTS (SELECT 1 FROM durable_runs AS u
                       WHERE u.run_id = NEW.run_id
                         AND u.cap_cancellation = 'REMOTE_CONFIRMABLE'))
    BEGIN
        SELECT RAISE(ABORT, '{REMOTE_STOP_DEADLINE_INVALID}');
    END
    """

_REMOTE_STOP_DEADLINE_FIXED = f"""
    CREATE TRIGGER durable_reconciliation_remote_stop_deadline_fixed
    BEFORE UPDATE ON durable_reconciliations
    WHEN NEW.remote_stop_deadline_at_us IS NOT OLD.remote_stop_deadline_at_us
    BEGIN
        SELECT RAISE(ABORT, '{REMOTE_STOP_DEADLINE_INVALID}');
    END
    """

#: Pairing and closer (Q24 S6, S9): a remote-stop doubt closes only as
#: REMOTE_STOP_CONFIRMED by ADAPTER_PROBE, and those values close nothing else.
#: A trigger, not a table CHECK: it judges the closing write only, so a version-6
#: row closed with an EFFECT_* answer stays as it is (design §9, U-6).
_REMOTE_STOP_CLOSURE = f"""
    CREATE TRIGGER durable_reconciliation_remote_stop_closure
    BEFORE UPDATE ON durable_reconciliations
    WHEN OLD.state = 'OPEN' AND NEW.state = 'RESOLVED'
     AND ((OLD.reason_code IS 'REMOTE_UNCONFIRMED')
            <> (NEW.resolution_kind IS 'REMOTE_STOP_CONFIRMED')
          OR (OLD.reason_code IS 'REMOTE_UNCONFIRMED')
            <> (NEW.closed_by_kind IS 'ADAPTER_PROBE'))
    BEGIN
        SELECT RAISE(ABORT, '{REMOTE_STOP_CLOSURE_INVALID}');
    END
    """

#: Every trigger version 6 installed, by the statement that created it. Kept so
#: the offline upgrade can recognise a genuine version-6 database.
V6_TRIGGER_STATEMENTS: tuple[str, ...] = (
    _ARCHIVE_GATE,
    _WAIVER_ELIGIBILITY,
    _WAIVER_NO_UPDATE,
    _WAIVER_NO_DELETE,
    _CONFLICT_NO_UPDATE,
    _CONFLICT_NO_DELETE,
    _CLOSURE_TYPED,
)

#: Every trigger a fresh installation of the current version creates, and the
#: text an upgraded database ends with.
TRIGGER_STATEMENTS: tuple[str, ...] = (
    _ARCHIVE_GATE,
    _WAIVER_ELIGIBILITY_V7,
    _WAIVER_NO_UPDATE,
    _WAIVER_NO_DELETE,
    _CONFLICT_NO_UPDATE,
    _CONFLICT_NO_DELETE,
    _CLOSURE_TYPED,
    _REMOTE_STOP_DEADLINE_ON_INSERT,
    _REMOTE_STOP_DEADLINE_FIXED,
    _REMOTE_STOP_CLOSURE,
)


def is_archive_refusal(error: BaseException) -> bool:
    """Return whether SQLite rejected a SessionArchived append at the durable archive gate.

    The archive trigger raises ``sqlite3.IntegrityError`` containing
    ``"durable_control: session has open reconciliation obligations or non-terminal runs"``. The
    application uses this predicate to translate only this specific gate refusal;
    unrelated constraint failures must keep their original meaning.

    Args:
        error: Exception raised while appending to the application-owned session
            event stream.

    Returns:
        True only for sqlite3.IntegrityError whose message contains
        ARCHIVE_REFUSED; false for other integrity errors and other exception types.

    Example:
        Attempting to append SessionArchived while a chapter Run is still nonterminal
        raises the trigger's archive message, so this predicate returns True. A
        unique event-id collision is also an IntegrityError but returns False."""
    import sqlite3

    return isinstance(error, sqlite3.IntegrityError) and ARCHIVE_REFUSED in str(error)


#: The minimal stand-in the in-memory reference schema needs to create the
#: trigger; it is not one of this package's objects.
REFERENCE_EVENTS_STUB = (
    f"CREATE TABLE {EVENTS_TABLE}(session_id TEXT, revision INTEGER, event_type TEXT, "
    "actor TEXT, turn_id TEXT, payload_json TEXT)"
)
