"""DDL, indexes and bootstrap for the durable control database."""

from durable_control.schema.bootstrap import (
    SCHEMA_VERSION,
    InstallOutcome,
    InstallResult,
    expected_structural_fingerprint,
    install_durable_control_schema,
    open_database,
    read_schema_version,
    structural_fingerprint,
    validate_schema_version,
)
from durable_control.schema.ddl import DDL_STATEMENTS, TABLE_NAMES
from durable_control.schema.indexes import INDEX_STATEMENTS

__all__ = [
    "DDL_STATEMENTS",
    "INDEX_STATEMENTS",
    "INSTALL_OUTCOMES",
    "SCHEMA_VERSION",
    "TABLE_NAMES",
    "InstallOutcome",
    "InstallResult",
    "expected_structural_fingerprint",
    "install_durable_control_schema",
    "open_database",
    "read_schema_version",
    "structural_fingerprint",
    "validate_schema_version",
]

#: Convenience alias for callers that only need to branch on the outcome.
INSTALL_OUTCOMES = tuple(InstallOutcome)
