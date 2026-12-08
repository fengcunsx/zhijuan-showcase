class SubAgentError(RuntimeError):
    """Stable, model-safe failure raised by the SubAgent control plane.

    Args:
        code: Stable machine-readable failure code such as ``"definition_drift"``.
        message: Human-readable explanation safe to expose to the calling agent.
        retryable: Whether the host may retry the failed control-plane operation;
            defaults to ``False``.

    Example:
        ``SubAgentError("required_capability_unavailable", "TaskBrief requires an unavailable capability")``
        retains that code and message while leaving ``retryable`` false.
    """

    def __init__(self, code: str, message: str, *, retryable: bool = False):
        """Create a stable, model-safe SubAgent control-plane failure.

        Args:
            code: Stable machine-readable failure code, such as
                ``"result_already_submitted"``.
            message: Human-readable control-plane failure explanation stored as the
                ``RuntimeError`` message.
            retryable: Whether the owning host may retry; defaults to ``False``.

        Returns:
            ``None``; initializes ``RuntimeError`` and exposes ``code``, ``message``,
            and ``retryable`` attributes.

            ``None``. Initializes the RuntimeError and public error attributes.

        Example:
            ``raise SubAgentError("result_missing", "No result submitted")``
        """
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


class DefinitionConflict(SubAgentError):
    """Raised when a published SubAgent definition version changes its digest.

    Example:
        ``error = DefinitionConflict("definition_drift", "outline-check digest changed")``
        sets ``error.code`` to ``"definition_drift"`` and the RuntimeError
        message to ``"outline-check digest changed"``; ``error.retryable`` is
        ``False``."""

    pass
