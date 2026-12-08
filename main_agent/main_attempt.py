"""Build one process-local MainAgent attempt from durable Run identity."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol

from agent.agent_types import AgentInvocation
from main_agent.context_projection import SessionContextProjector
from main_agent.memory_models import MemoryScope
from main_agent.project_memory import ProjectMemoryProjector
from main_agent.runtime_contracts import MainAgentHost
from main_agent.session_store import SessionStore

BACKGROUND_TOOLS_INPUT = "background_tools_enabled"


class AttemptRun(Protocol):
    """Read-only identity and input required to rebuild a MainAgent attempt.

    A durable chapter Run uses this interface so an attempt can restore the
    original session and prompt after a process restart. A root Run has no
    delegated ``task_id``; a child Run carries one.

    Example:
        When rebuilding ``run-novel7-ch12``, the factory reads
        ``run.run_id == "run-novel7-ch12"``,
        ``run.session_id == "session-novel7"``, and
        ``run.input["prompt"] == "抽取第12章中的新人物"`` from the saved Run.
    """

    @property
    def run_id(self) -> str:
        """Return the stable logical Run identity.

        Returns:
            The ID used to correlate the reconstructed invocation with its
            durable Run, such as ``"run-novel7-ch12"``.

        Example:
            The chapter attempt factory uses ``run.run_id`` as the invocation's
            durable correlation ID, yielding ``"run-novel7-ch12"`` for that
            chapter Run.
        """
        ...

    @property
    def session_id(self) -> str:
        """Return the session that owns this Run.

        Returns:
            Owning session ID, for example ``"session-novel7"``; the factory
            uses it to restore the matching session projection.

        Example:
            Rebuilding ``run-novel7-ch12`` reads ``"session-novel7"`` here so
            the factory projects context from the correct novel session.
        """
        ...

    @property
    def turn_id(self) -> str | None:
        """Return the conversational turn that created this Run, if any.

        Returns:
            The owning turn ID, such as ``"turn-novel7-12"``, or ``None`` for
            Runs created outside a conversational turn.

        Example:
            The root chapter extraction Run returns ``"turn-novel7-12"`` so its
            invocation remains attached to the originating user turn.
        """
        ...

    @property
    def task_id(self) -> str | None:
        """Return the delegated Task identity, if this is a child Run.

        Returns:
            Delegated Task ID, such as ``"task-research-ch12"``, or ``None``
            for the root chapter extraction Run.

        Example:
            The root Run for chapter 12 returns ``None``; a SubAgent child Run
            created for ``task-research-ch12`` returns that Task ID.
        """
        ...

    @property
    def input(self) -> Mapping[str, Any]:
        """Return the immutable input recorded when this Run was created.

        Returns:
            A mapping containing at least ``prompt`` and ``invocation_id``.
            For chapter 12, a concrete value can be
            ``{"prompt": "抽取第12章中的新人物", "invocation_id": "invoke-novel7-ch12"}``.
            The factory reuses this saved prompt when it creates the invocation.

        Example:
            During recovery, ``run.input["prompt"]`` is still
            ``"抽取第12章中的新人物"`` even if a later turn has a different
            prompt; this keeps retries bound to the original Run request.
        """
        ...


class MainAgentAttemptFactory:
    """Reconstruct volatile Agent state without owning Turn or Run transitions.

        Durable execution decides *when* an Attempt runs.  This factory only maps the
        recorded Run input plus the current Session projection into a fresh Agent and
        provider-neutral invocation.

    Args:
        store: Reads the durable session projection for the Run's session.
            Shape: ``SessionStore``; for chapter 12 it loads
            ``session-novel7``.
        agent_factory: Creates a fresh host MainAgent for a session and turn.
            Shape: ``Callable[[str, str], MainAgentHost]``; for the chapter
            attempt it is called with ``("session-novel7", "turn-novel7-12")``.
        context_projector: Reconstructs conversational context from loaded
            session state. Shape: ``SessionContextProjector``.
        project_memory_projector: Optional projector for durable project
            memory. Shape: ``ProjectMemoryProjector | None``; ``None`` omits
            that projection.
        memory_scope: Optional scope used by the project-memory projector.
            Shape: ``MemoryScope | None``; ``None`` also omits project memory.

    Example:
        In production assembly, the factory is wired to the session store and
        context projector. Preparing ``run-novel7-ch12`` loads
        ``session-novel7``, restores its context, and creates an invocation
        using the Run's saved chapter prompt.
    """

    def __init__(
        self,
        *,
        store: SessionStore,
        agent_factory: Callable[[str, str], MainAgentHost],
        context_projector: SessionContextProjector,
        project_memory_projector: ProjectMemoryProjector | None = None,
        memory_scope: MemoryScope | None = None,
        legacy_agent_factory: Callable[[str, str], MainAgentHost] | None = None,
    ) -> None:
        """Store the ports used to rebuild a MainAgent attempt.

        Args:
            store: Session-state reader. Shape: ``SessionStore``; the
                chapter-12 Run reads ``session-novel7`` from it.
            agent_factory: Fresh host-Agent builder. Shape:
                ``Callable[[str, str], MainAgentHost]``; it receives the
                Run's session and turn IDs, for example
                ``("session-novel7", "turn-novel7-12")``.
            context_projector: Session-to-conversation projection port. Shape:
                ``SessionContextProjector``.
            project_memory_projector: Optional project-memory projection port.
                Shape: ``ProjectMemoryProjector | None``; pass ``None`` when
                this deployment does not attach project memory.
            memory_scope: Optional novel/project scope for that projection.
                Shape: ``MemoryScope | None``; pass ``None`` with no memory
                projector.
            legacy_agent_factory: Builder that retains the exact ToolView for
                Runs admitted before background tools were enabled.

        Returns:
            ``None``; stores the supplied ports for later Run reconstruction.

        Example:
            Assembly passes the shared session store, context projector, and
            host-Agent builder; no session is loaded until ``prepare`` receives
            a durable Run.

        The constructor retains these dependencies. It does not load session
        state or create an Agent until ``prepare`` is called for a Run.
        """
        self._store = store
        self._agent_factory = agent_factory
        self._context_projector = context_projector
        self._project_memory_projector = project_memory_projector
        self._memory_scope = memory_scope
        self._legacy_agent_factory = legacy_agent_factory

    def prepare(self, run: AttemptRun) -> tuple[MainAgentHost, AgentInvocation]:
        """Rebuild an Agent and invocation from one durable Run's saved input.

        Args:
            run: Read-only Run identity and saved input. For chapter 12 it
                supplies ``run_id="run-novel7-ch12"``,
                ``session_id="session-novel7"``,
                ``turn_id="turn-novel7-12"``, and the recorded prompt.
                Shape: ``AttemptRun``.

        Returns:
            ``(agent, invocation)``. The Agent has restored session and
            projection state; the invocation uses the saved prompt and ID and
            carries ``run_id``, ``root_run_id``, ``turn_id``, and ``task_id``
            metadata. The current session revision is recorded in
            ``agent.state["session_revision"]``.

        Example:
            ``agent, invocation = factory.prepare(chapter_run)`` reloads
            ``session-novel7`` and returns an invocation for the original
            chapter-12 prompt. Its metadata contains
            ``{"run_id": "run-novel7-ch12", "root_run_id": "run-novel7-ch12"}``.
        """
        value = dict(run.input)
        session_id = run.session_id
        turn_id = str(run.turn_id)
        prompt = str(value["prompt"])
        state = self._store.load_state(session_id)
        factory = self._agent_factory
        if self._legacy_agent_factory is not None and value.get(BACKGROUND_TOOLS_INPUT) is not True:
            factory = self._legacy_agent_factory
        agent = factory(session_id, turn_id)
        agent.state.update({
            "turn_id": turn_id,
            "active_task_id": run.task_id,
            "session_revision": state.session.event_revision,
        })
        projection = self._context_projector.project(state)
        memory = (
            self._project_memory_projector.project(self._memory_scope)
            if self._project_memory_projector is not None
            and self._memory_scope is not None
            else None
        )
        continuing = prompt.startswith("Resume the durable turn")
        agent.load_projection(
            projection,
            project_memory=memory,
            exclude_turn_id=None if continuing else turn_id,
        )
        if not continuing:
            message = state.messages.get(state.turns[turn_id].user_message_id or "")
            if message is not None and message.memory_reference is not None:
                prompt += message.memory_reference.as_model_context()
        invocation = agent.create_invocation(
            prompt,
            invocation_id=str(value["invocation_id"]),
            metadata={
                "turn_id": turn_id,
                "task_id": run.task_id,
                "host_session_id": session_id,
                "run_id": run.run_id,
                "root_run_id": run.run_id,
            },
        )
        return agent, invocation


__all__ = ["AttemptRun", "MainAgentAttemptFactory"]
