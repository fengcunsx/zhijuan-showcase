"""Read-only inspection of the durable part of a control database, before startup.

The control database is shared with the application's Session schema, and the
composition root has to decide what kind of database it is looking at before it
builds anything that would initialise or write it (phase-6 pre-check A.1). This
module answers only for the durable part and only with reads: it never creates,
repairs or migrates anything, and it names no table outside this package's own
schema. Recognising the Session schema, and any older durable shape, is the
application's job.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from enum import StrEnum

from durable_control.schema.bootstrap import (
    SCHEMA_VERSION,
    expected_structural_fingerprint,
    read_schema_version,
    structural_fingerprint,
)
from durable_control.schema.ddl import TABLE_NAMES
from durable_control.schema.upgrades import is_upgradable

#: Every table of this schema, and of any other durable schema, starts with it.
DURABLE_TABLE_PREFIX = "durable_"


class DurableSchemaState(StrEnum):
    """Classification of the durable schema portion discovered by a read-only inspection.

    ABSENT means no durable-prefixed table exists. FOREIGN means durable tables
    exist without this package's metadata table. V2_COMPLETE is the complete current
    schema and fingerprint. V2_MISMATCH is a malformed/unknown installation;
    V2_OUTDATED is a pristine supported version-5 installation eligible for the
    offline upgrade path, though production startup still refuses it.

    Example:
        A fresh control database with the current version-8 durable tables and the
        archive trigger classifies as V2_COMPLETE; a database with an edited
        trigger is V2_MISMATCH."""

    ABSENT = "ABSENT"
    """No table carries the durable prefix."""

    V2_COMPLETE = "V2_COMPLETE"
    """Exactly this schema's tables, at this version, with this structure."""

    V2_MISMATCH = "V2_MISMATCH"
    """This schema's version table is present, but something does not match."""

    V2_OUTDATED = "V2_OUTDATED"
    """An untampered version-5 installation: the offline upgrade may bring it to
    the current version (Q23 design §9, R14). Production startup still refuses it."""

    FOREIGN = "FOREIGN"
    """Durable tables are present, but not this schema's version table."""


@dataclass(frozen=True, slots=True)
class DurableSchemaInspection:
    """Read-only report for the durable tables in a shared control database.

    ``detail`` explains mismatches or supported outdated versions; it is empty for
    ABSENT, FOREIGN and V2_COMPLETE. The inspector never creates, repairs or
    migrates tables.

    Attributes:
        state: One DurableSchemaState classification.
        durable_tables: Sorted names of all tables beginning with
            ``durable_``, for example ``("durable_attempts", "durable_runs")``.
        detail: Diagnostic strings for missing/extra tables, wrong version or
            fingerprint mismatch; empty when no detail applies.

    Example:
        Inspecting a database with current durable tables but a removed archive
        trigger returns state V2_MISMATCH and a detail naming the structural
        fingerprint difference."""

    state: DurableSchemaState
    durable_tables: tuple[str, ...]
    detail: tuple[str, ...] = ()


def inspect_durable_schema(connection: sqlite3.Connection) -> DurableSchemaInspection:
    """Classify the durable portion of a shared control database without writing.

    The connection must have sqlite3.Row as its row factory because structural
    fingerprinting addresses columns by name. The result is complete only when the
    exact durable table set, current version, and table/index/trigger fingerprint
    all match. A pristine supported version-5 database is reported separately as
    V2_OUTDATED for the explicit offline upgrader; this function never upgrades it.

    Args:
        connection: Readable SQLite connection configured with sqlite3.Row; it may
            also contain the application-owned sessions and session_events tables.

    Returns:
        DurableSchemaInspection with sorted durable table names, a classification,
        and diagnostic detail for a mismatch or outdated schema. A current database
        returns V2_COMPLETE and empty detail.

    Example:
        Before host construction, inspecting a version-8 database with all durable
        tables and the archive-gate trigger returns V2_COMPLETE. Removing that
        trigger leaves the version unchanged but returns V2_MISMATCH with a
        fingerprint diagnostic; no repair is attempted."""
    names = {
        str(row[0])
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }
    durable = tuple(sorted(name for name in names if name.startswith(DURABLE_TABLE_PREFIX)))
    if not durable:
        return DurableSchemaInspection(DurableSchemaState.ABSENT, durable)
    if "durable_runtime_meta" not in names:
        return DurableSchemaInspection(DurableSchemaState.FOREIGN, durable)
    detail: list[str] = []
    expected = set(TABLE_NAMES)
    missing = sorted(expected - set(durable))
    extra = sorted(set(durable) - expected)
    if missing:
        detail.append(f"missing durable tables: {', '.join(missing)}")
    if extra:
        detail.append(f"unexpected durable tables: {', '.join(extra)}")
    found = read_schema_version(connection)
    if found != SCHEMA_VERSION:
        detail.append(f"schema version {found}, expected {SCHEMA_VERSION}")
    if not missing and structural_fingerprint(connection) != expected_structural_fingerprint():
        detail.append("structural fingerprint differs from this code's schema")
    if detail:
        if is_upgradable(connection):
            return DurableSchemaInspection(DurableSchemaState.V2_OUTDATED, durable, tuple(detail))
        return DurableSchemaInspection(DurableSchemaState.V2_MISMATCH, durable, tuple(detail))
    return DurableSchemaInspection(DurableSchemaState.V2_COMPLETE, durable)


__all__ = [
    "DURABLE_TABLE_PREFIX",
    "DurableSchemaInspection",
    "DurableSchemaState",
    "inspect_durable_schema",
]
