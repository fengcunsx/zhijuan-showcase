"""Fail-closed execution backends for host-owned builtin capabilities."""

from agent.execution.errors import ExecutionPolicyError, bounded_text
from agent.execution.filesystem import FilesystemBackend
from agent.execution.process import ProcessBackend, PythonBackend
from agent.execution.web import WebBackend, WebDocument, WebProvider

__all__ = [
    "ExecutionPolicyError",
    "FilesystemBackend",
    "ProcessBackend",
    "PythonBackend",
    "WebBackend",
    "WebDocument",
    "WebProvider",
    "bounded_text",
]
