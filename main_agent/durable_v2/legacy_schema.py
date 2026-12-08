"""What the retired durable schema looked like, frozen as data (phase-6 pre-check A.1).

The legacy package is deleted in phase 6, but a workspace database written by it
may be retired long afterwards, so the few facts the startup classifier and the
retirement tool need are kept here as plain data. Nothing here imports, aliases
or reproduces the legacy model: there are no legacy types, states or rules,
only names to recognise and remove.

This module and the retirement tool are the only places in the repository where
these table names may appear; an architecture test holds that allowlist.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

#: The thirteen tables of the last legacy durable schema.
LEGACY_TABLES: tuple[str, ...] = (
    "durable_attempts",
    "durable_cancellation_members",
    "durable_cancellation_requests",
    "durable_cancellations",
    "durable_control_events",
    "durable_execution_groups",
    "durable_recovery_blockers",
    "durable_recovery_decisions",
    "durable_restart_requests",
    "durable_results",
    "durable_run_ownership",
    "durable_runs",
    "durable_waits",
)

#: Columns whose presence identifies the last legacy shape. They are the ones
#: the legacy package itself required before it would open a database, so an
#: older development shape that lacks them is not "the legacy schema" either.
LEGACY_REQUIRED_COLUMNS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "durable_runs": frozenset(
            {
                "admission_state",
                "active_cancellation_id",
                "verdict_kind",
                "verdict_at",
                "recovery_policy_json",
                "retry_budget_used",
            }
        ),
        "durable_attempts": frozenset(
            {
                "outcome_kind",
                "result_ref",
                "finalized_at",
                "execution_reason",
                "recovery_decision_id",
                "retry_ordinal",
            }
        ),
        "durable_execution_groups": frozenset({"execution_group_id", "state"}),
        "durable_cancellations": frozenset({"cancellation_id", "state"}),
        "durable_waits": frozenset({"human_purpose_json"}),
        "durable_recovery_decisions": frozenset(
            {
                "recovery_decision_id",
                "source_attempt_id",
                "state",
                "resolved_action",
                "claimed_at",
                "expired_at",
            }
        ),
        "durable_cancellation_requests": frozenset({"disposition"}),
    }
)

#: Every wall-clock column (float Unix seconds) of every legacy table. The
#: retirement tool's reboot evidence needs the newest instant the legacy schema
#: ever recorded.
LEGACY_TIME_COLUMNS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "durable_attempts": (
            "lease_expires_at", "started_at", "heartbeat_at", "finished_at", "finalized_at",
        ),
        "durable_cancellation_members": ("grace_deadline", "drained_at"),
        "durable_cancellation_requests": ("grace_deadline", "created_at"),
        "durable_cancellations": (
            "cutoff_at", "grace_deadline", "lease_expires_at", "completed_at",
            "created_at", "updated_at",
        ),
        "durable_control_events": ("occurred_at",),
        "durable_execution_groups": (
            "reaper_lease_expires_at", "created_at", "updated_at", "exited_at", "reaped_at",
        ),
        "durable_recovery_blockers": ("created_at", "resolved_at"),
        "durable_recovery_decisions": (
            "ready_at", "deadline_at", "created_at", "decided_at", "applied_at",
            "claimed_at", "expired_at",
        ),
        "durable_restart_requests": ("created_at",),
        "durable_results": ("created_at",),
        "durable_run_ownership": ("created_at", "released_at"),
        "durable_runs": ("ready_at", "verdict_at", "created_at", "updated_at"),
        "durable_waits": ("deadline_at", "created_at", "settled_at"),
    }
)

#: Legacy Run states that are not terminal.
LEGACY_TERMINAL_RUN_STATES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})

#: The legacy Group state that needs no evidence: its containment was proven empty.
LEGACY_REAPED_GROUP_STATE = "reaped"

#: Legacy recovery-blocker state that is still unresolved.
LEGACY_OPEN_BLOCKER_STATE = "open"


__all__ = [
    "LEGACY_OPEN_BLOCKER_STATE",
    "LEGACY_REAPED_GROUP_STATE",
    "LEGACY_REQUIRED_COLUMNS",
    "LEGACY_TABLES",
    "LEGACY_TERMINAL_RUN_STATES",
    "LEGACY_TIME_COLUMNS",
]
