"""Structured failures shared by fail-closed builtin execution backends."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping

ErrorKind = Literal["fix_arguments", "change_strategy", "retry_later"]


@dataclass(frozen=True)
class ToolFailureDisposition:
    """Model-facing failure status and repair guidance.

    Attributes:
        status: ``Literal["failed", "denied"]`` outcome shown to the model;
            an out-of-scope file request is ``"denied"``.
        kind: ``ErrorKind | None`` next repair direction; e.g.
            ``"change_strategy"`` for a denied path or ``"fix_arguments"``
            for a malformed range.

    Example:
        When a Web provider is unavailable, the tool remains failed and asks
        the model to retry later::

            disposition = ToolFailureDisposition("failed", "retry_later")
            assert (disposition.status, disposition.kind) == ("failed", "retry_later")

    Args:
        status: ``Literal["failed", "denied"]`` result status.
        kind: ``ErrorKind | None`` recovery guidance, or ``None`` if unknown.
    """

    status: Literal["failed", "denied"]
    kind: ErrorKind | None


# Closed classifications: permission/eligibility is never overridable; malformed,
# missing or unsuitable inputs need argument repair; unavailable capacity/provider
# may recover later. Gateway state drift needs re-search, not a permission grant.
_SCOPE_DENIALS = frozenset({
    "path_outside_scope", "cwd_outside_scope", "command_not_allowed",
    "environment_not_allowed", "network_denied", "private_network_denied",
    "domain_denied", "url_scheme_denied", "url_credentials_denied",
    "content_type_denied", "python_import_denied", "python_call_denied",
    "python_introspection_denied",
})
_ARGUMENT_FAILURES = frozenset({
    "invalid_sandbox_request", "sandbox_unavailable", "invalid_path", "invalid_range", "invalid_limit", "invalid_pattern",
    "invalid_url", "invalid_timeout", "path_not_found", "not_a_file",
    "not_a_directory", "invalid_command", "command_not_found", "cwd_not_found",
    "unknown_process", "invalid_code", "code_too_large", "invalid_web_search",
    "output_too_large", "input_too_large", "path_exists", "invalid_edit",
    "edit_match_mismatch", "invalid_patch", "duplicate_patch_target",
    "bad_gateway_arguments", "bad_arguments_json",
})
_RETRYABLE_FAILURES = frozenset({"web_provider_unavailable", "process_limit"})
_GATEWAY_STRATEGY_FAILURES = frozenset({
    "capability_not_loaded", "stale_tool_view", "loaded_definition_stale",
    "capability_scope_released",
})
_FAILURE_DISPOSITIONS: Mapping[str, ToolFailureDisposition] = MappingProxyType({
    **dict.fromkeys(_SCOPE_DENIALS, ToolFailureDisposition("denied", "change_strategy")),
    **dict.fromkeys(_ARGUMENT_FAILURES, ToolFailureDisposition("failed", "fix_arguments")),
    **dict.fromkeys(_RETRYABLE_FAILURES, ToolFailureDisposition("failed", "retry_later")),
    **dict.fromkeys(_GATEWAY_STRATEGY_FAILURES, ToolFailureDisposition("failed", "change_strategy")),
})


def tool_failure_disposition(code: str, kind: ErrorKind | None = None) -> ToolFailureDisposition:
    """Classify a structured failure without changing its code or message.

        Known codes use the closed groups above at preparation, execution and receipt
        restoration. Scope denials always override caller-supplied repair guidance.
        Input size/shape, unavailable targets and invalid edits require argument
        changes; provider absence or process capacity can be retried later. Gateway
        drift remains failed and asks the model to refresh/re-search its route.

        For example, an Agent calling filesystem.read outside its workspace
        receives ``("denied", "change_strategy")``; a missing Web provider
        receives ``("failed", "retry_later")``.

    Returns:
            ``ToolFailureDisposition`` pair. ``"path_outside_scope"`` maps to
            ``("denied", "change_strategy")``; ``"invalid_range"`` maps to
            ``("failed", "fix_arguments")``; an unknown code stays failed and
            preserves the caller's explicit kind.

    Args:
        code: ``str`` stable backend code, e.g. ``"path_outside_scope"`` or
            ``"web_provider_unavailable"``.
        kind: ``ErrorKind | None`` caller guidance for an unclassified code;
            known codes use their closed classification.

    Example:
        ``tool_failure_disposition("path_outside_scope")`` returns ``ToolFailureDisposition("denied", "change_strategy")``.
    """
    return _FAILURE_DISPOSITIONS.get(code, ToolFailureDisposition("failed", kind))


class ToolCallRejected(ValueError):
    """Reject a call before authorization; the kind tells the model how to repair it.

    Args:
        code: ``str`` stable pre-authorization rejection code, e.g.
            ``"invalid_arguments"`` for malformed tool JSON.
        message: ``str`` safe explanation exposed to the model, e.g.
            ``"$.path is required"``.
        kind: ``ErrorKind`` repair direction, e.g. ``"fix_arguments"``.

    Example:
        A malformed file-read call is rejected before authorization so the
        model can repair its missing path argument::

            error = ToolCallRejected("invalid_arguments", "$.path is required", "fix_arguments")
            assert error.code == "invalid_arguments"
    """

    def __init__(self, code: str, message: str, kind: ErrorKind):
        """Create a pre-authorization rejection with stable model guidance.

        Args:
            code: ``str`` machine-readable failure code, e.g.
                ``"invalid_arguments"``.
            message: ``str`` safe explanation with the invalid JSON path.
            kind: ``ErrorKind`` instruction for the model, e.g.
                ``"fix_arguments"``.

        Returns:
            ``None``; Initializes the exception message and its ``code``, ``message``, and model-guidance ``kind`` fields.

        Example:
            ``error = ToolCallRejected("invalid_arguments", "$.path is required", "fix_arguments")``
            ``(error.code, error.message, error.kind) == ("invalid_arguments", "$.path is required", "fix_arguments")``
        """
        super().__init__(message)
        self.code = code
        self.message = message
        self.kind: ErrorKind = kind


class InvalidArguments(ToolCallRejected):
    """An argument contract violation at a deterministic JSON path.

    Args:
        path: ``str`` deterministic JSON argument path, e.g. ``"$.path"``.
        message: ``str`` validation reason, e.g. ``"must be non-empty text"``.

    Example:
        A file tool rejects an empty path with a location-specific repair
        message::

            error = InvalidArguments("$.path", "must be non-empty text")
            assert (error.code, error.kind) == ("invalid_arguments", "fix_arguments")
    """

    def __init__(self, path: str, message: str):
        """Create an argument rejection tied to a JSON path.

        Args:
            path: ``str`` JSON path of the bad tool argument, e.g. ``"$.path"``.
            message: ``str`` concrete constraint, e.g. ``"must be non-empty text"``.

        Returns:
            ``None``; Initializes the base rejection fields and stores the offending JSON path in ``self.path``.

        Example:
            ``error = InvalidArguments("$.path", "must be non-empty text")``
            ``(error.path, error.code, error.kind) == ("$.path", "invalid_arguments", "fix_arguments")``
        """
        super().__init__("invalid_arguments", f"{path}: {message}", "fix_arguments")
        self.path = path


class ActionDenied(ToolCallRejected):
    """An eligibility or resource denial that no permission grant can override.

    Args:
        code: ``str`` denial code, e.g. ``"path_outside_scope"``.
        message: ``str`` safe explanation, e.g. ``"path is outside the workspace root"``.

    Example:
        A file-write request outside the configured novel root is not an
        argument repair opportunity; it asks for a different allowed path::

            error = ActionDenied("path_outside_scope", "draft path is outside the workspace root")
            assert error.kind == "change_strategy"
    """

    def __init__(self, code: str, message: str):
        """Create an eligibility/resource denial.

        Args:
            code: ``str`` stable denial code, e.g. ``"path_outside_scope"``.
            message: ``str`` safe explanation that identifies the forbidden scope.

        Returns:
            ``None``; Initializes the denial code and message, with the routing hint fixed to ``change_strategy``.

        Example:
            ``error = ActionDenied("path_outside_scope", "draft path is outside the workspace root")``
            ``(error.code, error.kind) == ("path_outside_scope", "change_strategy")``
        """
        super().__init__(code, message, "change_strategy")


class ExecutionPolicyError(RuntimeError):
    """A stable, model-safe backend failure with no secret-bearing payload.

    Args:
        code: ``str`` stable backend failure code, e.g.
            ``"web_provider_unavailable"``.
        message: ``str`` safe summary, e.g. ``"no Web provider is configured"``.
        kind: ``ErrorKind | None`` optional caller-supplied repair hint; known
            codes are classified by ``tool_failure_disposition``.

    Example:
        When a chapter research request has no configured provider, the backend
        raises a stable error that the gateway can classify as retryable::

            error = ExecutionPolicyError(
                "web_provider_unavailable", "no Web provider is configured"
            )
            disposition = tool_failure_disposition(error.code)
            assert disposition.kind == "retry_later"
    """

    def __init__(self, code: str, message: str, kind: ErrorKind | None = None):
        """Create a backend policy failure with a safe structured code.

        Args:
            code: ``str`` stable backend code, e.g.
                ``"web_provider_unavailable"`` when Web is not configured.
            message: ``str`` safe explanation suitable for the model/tool result.
            kind: ``ErrorKind | None`` optional explicit hint; the closed map
                takes precedence for known codes.

        Returns:
            ``None``; Initializes the exception message, stable code, and optional explicit repair hint; classification remains the responsibility of the failure-disposition function.

        Example:
            ``error = ExecutionPolicyError("web_provider_unavailable", "no Web provider is configured")``
            ``error.code == "web_provider_unavailable"`` and ``tool_failure_disposition(error.code).kind == "retry_later"``
        """
        super().__init__(message)
        self.code = code
        self.message = message
        self.kind: ErrorKind | None = kind


def bounded_text(value: str | bytes, limit: int) -> tuple[str, bool]:
    """Decode output and truncate its UTF-8 bytes to a positive byte limit.

    Args:
        value: ``str | bytes`` provider or process output to bound, e.g.
            ``b"0123456789"`` from the Web test document.
        limit: Positive ``int`` maximum UTF-8 byte length, e.g. ``5`` for a
            short preview returned to the tool caller.

    Returns:
        ``tuple[str, bool]`` as ``(text, truncated)``. Bounding the test body
        to five bytes returns ``("01234", True)``; a shorter body returns
        ``(text, False)``.

    Raises:
        ValueError: If ``limit`` is not positive.

    Example:
        ``preview = bounded_text(b"0123456789", 5)`` returns ``("01234", True)``.
    """

    if limit <= 0:
        raise ValueError("output limit must be positive")
    raw = value.encode("utf-8") if isinstance(value, str) else value
    truncated = len(raw) > limit
    if truncated:
        raw = raw[:limit]
    return raw.decode("utf-8", errors="replace"), truncated
