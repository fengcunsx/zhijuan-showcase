"""Durable Runtime v2 control plane.

This package is the phase 1-2 rebuild described by
``doc/durable-runtime-core-model-design.md`` and
``doc/durable-runtime-schema-design.md``. It owns the 13 authoritative control
tables, the closed model types over them, the narrow unit-of-work commands that
are the only writers, and the read-only Engine queries.

Since the phase-6 cutover it is the only durable runtime in the repository; the
legacy package it replaced has been deleted.
"""

from durable_control.errors import (
    DurableControlError,
    FenceRejected,
    IdempotencyConflict,
    InvariantViolation,
    PreconditionFailed,
    SchemaVersionMismatch,
    SessionAuthorityMissing,
)
from durable_control.ports import (
    Clock,
    ContextAppender,
    FaultPoints,
    IdFactory,
    NullFaultPoints,
    SystemClock,
    UuidIdFactory,
)

__all__ = [
    "Clock",
    "ContextAppender",
    "DurableControlError",
    "FaultPoints",
    "FenceRejected",
    "IdFactory",
    "IdempotencyConflict",
    "InvariantViolation",
    "NullFaultPoints",
    "PreconditionFailed",
    "SchemaVersionMismatch",
    "SessionAuthorityMissing",
    "SystemClock",
    "UuidIdFactory",
]
