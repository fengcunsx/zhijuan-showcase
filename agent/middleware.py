"""Middleware 安装约定。

Hook 是底层生命周期机制；middleware 是安装一个或多个 Hook/wrapper 的可复用
横切能力单元。本模块不负责 Hook 调度。
"""
from typing import Protocol

from agent.hooks import HookRegistry


class Middleware(Protocol):
    """Define a reusable unit that installs lifecycle hooks on an Agent.

    The middleware composes behavior during Agent setup; HookRegistry remains
    responsible for storing and later dispatching those hooks.

    Example:
        ``logging_middleware.install(hooks)`` adds request tracing before the
        Agent begins processing a chapter."""
    def install(self, hooks: HookRegistry) -> None:
        """Register this middleware's hooks with the Agent's composition registry.

        Args:
            hooks: ``HookRegistry`` owned by the Agent being assembled, such
                as the registry receiving a ``before_model`` tracing callback.

        Returns:
            ``None``; subsequent Agent lifecycle dispatch uses the callbacks
            added to this registry. Registration errors propagate to setup.

        Example:
            ``middleware.install(hooks)`` installs the middleware before the
            ReAct loop invokes its first model turn."""
