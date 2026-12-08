"""Rebuilding the Agents an attempt runs, inside a Worker, from persisted facts only.

A Worker process starts from its launch spec and its own trusted registry; it
inherits no object from the host (ruling Q18). Each attempt therefore rebuilds
what it runs from the Run's recorded input and the current session projection:

* a MainAgent attempt, through the same ``MainAgentAttemptFactory`` the legacy
  path used;
* a SubAgent attempt, from the definition and TaskBrief fixed in the Run's
  input, after proving neither has drifted — the checks the legacy supervisor
  made before every attempt;
* the parent Agent of a Tool Run, which owns the Tool binding the Tool Run
  executes.

The session is always the Run's own (ruling Q19); nothing here is bound to the
session a host happened to be composed for.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from agent.subagents.errors import SubAgentError
from agent.subagents.factory import IsolatedAgent, SubAgentFactory
from agent.subagents.models import SubAgentDefinition, SubAgentMode, TaskBrief
from agent.subagents.registry import SubAgentRegistry
from durable_control.adapters.contract import ExecutionContext
from durable_control.caller import RunReader
from durable_control.model.enums import RunKind
from durable_control.model.run import Run
from main_agent.durable_v2.agent import SubAgentAttempt
from main_agent.durable_v2.identity import derive_ref
from main_agent.main_attempt import MainAgentAttemptFactory


@dataclass(frozen=True, slots=True)
class AttemptRunView:
    """The fixed identity and decoded input used to rebuild an Agent attempt.

    Attributes:
        run_id: Durable Run identity. A chapter extraction Run can be named
            ``"run-novel7-ch12"``. Shape: ``str``.
        session_id: Session that owns the Run, such as ``"session-novel7"``.
            Shape: ``str``.
        turn_id: User turn that started this Run, or ``None`` when the Run has
            no conversational turn. Shape: ``str | None``.
        task_id: Delegated Task identity, or ``None`` for a root MainAgent Run.
            Shape: ``str | None``.
        input: JSON-decoded immutable Run input. A chapter request may carry
            ``{"prompt": "抽取第12章中的新人物", "chapter": 12}``.
            Shape: ``Mapping[str, Any]``.

    Example:
        ``view = AttemptRunView("run-novel7-ch12", "session-novel7",
        "turn-novel7-12", None, {"prompt": "抽取第12章中的新人物", "chapter": 12})``
        represents a root chapter Run. Its ``task_id`` is ``None`` because it
        was not delegated from another Task.

    Args:
        run_id: ``str``; example: ``"run-novel7-ch12"``.
        session_id: ``str``; example: ``"session-novel7"``.
        turn_id: ``str | None``; example: ``"turn-novel7-12"``.
        task_id: ``str | None``; example: ``None`` for the root chapter Run.
        input: ``Mapping[str, Any]``; example:
            ``{"prompt": "抽取第12章中的新人物", "chapter": 12}``.
    """

    run_id: str
    session_id: str
    turn_id: str | None
    task_id: str | None
    input: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def of_context(cls, context: ExecutionContext) -> "AttemptRunView":
        """Decode the immutable execution basis into the Agent-facing Run view.

        Args:
            context: Basis fixed when this attempt was claimed. The chapter-12
                attempt has ``run_id="run-novel7-ch12"`` and input JSON encoding
                its extraction prompt. Shape: ``ExecutionContext``.

        Returns:
            An ``AttemptRunView`` with the same Run/session/turn/Task identities
            and ``input`` decoded from ``context.input_json``. For the chapter
            scenario, ``view.input["chapter"]`` is ``12``.

        Example:
            ``view = AttemptRunView.of_context(context)`` creates the saved
            chapter-12 view; a retry decodes the same immutable request rather
            than reading a newer chapter request from the session.
        """
        return cls(context.run_id, context.session_id, context.turn_id, context.task_id,
                   json.loads(context.input_json))

    @classmethod
    def of_run(cls, run: Run) -> "AttemptRunView":
        """Decode a persisted Run's immutable input for attempt reconstruction.

        Args:
            run: Persisted logical Run loaded by the durable reader, such as
                ``run-novel7-ch12``. Shape: ``Run``.

        Returns:
            The view with ``input`` decoded from ``run.input_json``. If the
            persisted input identifies chapter 12, ``view.input["chapter"]``
            is ``12``.

        Example:
            ``view = AttemptRunView.of_run(reader.run("run-novel7-ch12"))``
            gives the attempt builder the Run's recorded input and owning turn
            without consulting current session state.
        """
        return cls(run.run_id, run.session_id, run.turn_id, run.task_id, json.loads(run.input_json))


class V2MainAgentAttempts:
    """Adapt the MainAgent attempt factory to the durable AgentAttemptFactory.

    Args:
        attempts: Factory that reconstructs the process-local MainAgent and
            invocation from an ``AttemptRunView``. For the chapter-12 Run, it
            restores the invocation associated with ``run-novel7-ch12``.
            Shape: ``MainAgentAttemptFactory``.

    Example:
        The durable registry wraps the configured MainAgent factory once; when
        a Worker later claims ``run-novel7-ch12``, ``build(context)`` asks that
        factory to restore the same Run's Agent and invocation.
    """

    def __init__(self, attempts: MainAgentAttemptFactory) -> None:
        """Bind the factory.

        Args:
            attempts: Factory that rebuilds the MainAgent and invocation from
                the durable Run view. Shape: ``MainAgentAttemptFactory``; in
                the chapter scenario, it receives the view for
                ``run-novel7-ch12``.

        Returns:
            ``None``; this adapter retains the factory for later ``build`` and
            ``agent_for`` calls.

        Example:
            The durable registry keeps this adapter to rebuild a chapter Run's
            process-local MainAgent after a Worker restart.
        """
        self._attempts = attempts

    def build(self, context: ExecutionContext) -> tuple[Any, Any]:
        """Return the Agent and the invocation a fresh start would run.

        Args:
            context: Claimed MainAgent Run's immutable basis. For a chapter-12
                extraction, ``context.run_id`` is ``"run-novel7-ch12"``.
                Shape: ``ExecutionContext``.

        Returns:
            Pair ``(agent, invocation)`` from the configured factory. The
            invocation carries the recorded chapter prompt and Run metadata so
            the Runner resumes the same logical chapter task.

        Example:
            ``agent, invocation = attempts.build(context)`` returns the
            MainAgent and invocation for ``run-novel7-ch12``; the invocation
            metadata retains that Run ID for durable correlation.
        """
        return self._attempts.prepare(AttemptRunView.of_context(context))

    def agent_for(self, run: AttemptRunView) -> Any:
        """Return the MainAgent that owns a Run's Tool bindings.

        Args:
            run: Run view whose MainAgent owns the Tool bindings, such as the
                chapter-12 extraction Run. Shape: ``AttemptRunView``.

        Returns:
            The process-local MainAgent prepared for this Run; it is the owner
            of the Tool bindings used by the durable attempt.

        Example:
            ``attempts.agent_for(chapter_run_view)`` returns the MainAgent
            prepared alongside that view's invocation.
        """
        return self._attempts.prepare(run)[0]


class V2SubAgentAttempts:
    """Adapt delegated durable Runs into isolated SubAgent attempts.

    Args:
        definitions: Registry that resolves the exact SubAgent definition
            version and digest saved when a Task was delegated. Shape:
            ``SubAgentRegistry``.
        factory: Builder that creates an isolated Agent and result collector
            for a saved TaskBrief. Shape: ``SubAgentFactory``.
        task_briefs: Provider factory indexed first by session ID and then by
            Task ID, used to detect TaskBrief drift. Shape:
            ``Callable[[str], Callable[[str], TaskBrief]]``.
        reader: Reader for Run lineage, used to attach root and parent Run IDs
            to the reconstructed invocation. Shape: ``RunReader``.
        current_revisions: Optional provider of current revisions for the
            chapter/workspace inputs named by a TaskBrief. A changed revision
            makes rebuilding fail closed. Shape:
            ``Callable[[TaskBrief], Mapping[str, str]] | None``.

    Transactions:
        Both ``build`` and ``agent_for`` read the saved Run and current Task
        through injected ports; neither owns a write transaction or performs
        lifecycle/application writes. The caller owns subsequent tool
        transactions. Declared review feedback arrives through the checkpoint's
        answer, never a replacement TaskBrief.

    Example:
        The durable composition wires the SubAgent registry, isolated-agent
        factory, session-scoped TaskBrief provider, and Run reader together.
        If a delegated chapter-research Task's inputs later change, the
        optional revision provider makes attempt reconstruction reject that
        stale delegation.
    """

    def __init__(
        self,
        definitions: SubAgentRegistry,
        factory: SubAgentFactory,
        task_briefs: Callable[[str], Callable[[str], TaskBrief]],
        reader: RunReader,
        *,
        current_revisions: Callable[[TaskBrief], Mapping[str, str]] | None = None,
        observe: Callable[[Any, TaskBrief], None] | None = None,
    ) -> None:
        """Bind the factory.

        Args:
            definitions: Exact-version definition registry. Shape:
                ``SubAgentRegistry``; it resolves the definition identity
                stored in a delegated Run.
            factory: Creates the isolated Agent and collector. Shape:
                ``SubAgentFactory``.
            task_briefs: Session-to-TaskBrief provider. Shape:
                ``Callable[[str], Callable[[str], TaskBrief]]``.
            reader: Reads Run lineage for invocation metadata. Shape:
                ``RunReader``.
            current_revisions: Optional current-input revision provider.
                Shape: ``Callable[[TaskBrief], Mapping[str, str]] | None``.
            observe: Optional hook installer called on each reconstructed isolated
                Agent before execution. It does not own Run lifecycle or checkpoints.

        The adapter stores these ports; actual identity and revision checks
        occur when a delegated attempt is rebuilt.

        Returns:
            ``None``; retains the registry, factory, providers, and Run reader.

        Example:
            Durable composition wires the TaskBrief provider for
            ``session-novel7`` together with the exact SubAgent registry and
            revision reader used when rebuilding its delegated Runs.
        """
        self._definitions = definitions
        self._factory = factory
        self._task_briefs = task_briefs
        self._reader = reader
        self._current_revisions = current_revisions
        self._observe = observe

    def build(self, context: ExecutionContext) -> SubAgentAttempt:
        """Rebuild the SubAgent attempt of a delegated Run.

        Args:
            context: Delegated Run's immutable execution basis. Its recorded
                input identifies the exact SubAgent definition and TaskBrief
                fixed at delegation. Shape: ``ExecutionContext``.

        Returns:
            ``SubAgentAttempt`` containing the isolated Agent, reconstructed
            invocation, structured-result reader, execution mode, and the
            saved TaskBrief timeout. The invocation metadata links the child
            Run to its root and parent Runs.

        Raises:
            SubAgentError: If the definition, the TaskBrief or the inputs
            drifted since delegation. The Adapter reports it as the
            attempt's business failure, as the legacy path did.

        Example:
            ``attempt = attempts.build(context)`` creates an invocation whose
            ``metadata["run_id"]`` equals ``context.run_id``. If the saved
            TaskBrief or its inputs drifted since delegation, this raises
            ``SubAgentError`` instead of silently running changed work.
        """
        view = AttemptRunView.of_context(context)
        isolated, brief, definition = self._isolated(view)
        run = self._reader.run(context.run_id)
        prompt = getattr(isolated.agent, "execution_prompt", None)
        invocation = isolated.agent.create_invocation(
            prompt() if prompt is not None else self._factory.invocation_message(brief),
            invocation_id=derive_ref("invocation", context.run_id),
            mode=brief.mode.value,
            metadata={
                "task_id": brief.task_id,
                "task_brief_digest": brief.digest,
                "definition_digest": definition.digest,
                "host_session_id": brief.session_id,
                "run_id": context.run_id,
                "root_run_id": run.root_run_id,
                "parent_run_id": brief.parent_agent_run_id,
            },
        )
        return SubAgentAttempt(
            agent=isolated.agent,
            invocation=invocation,
            structured_result=lambda: isolated.collector.result,
            execute_mode=brief.mode == SubAgentMode.EXECUTE,
            timeout_seconds=brief.timeout_seconds,
        )

    def agent_for(self, run: AttemptRunView) -> Any:
        """Return the isolated SubAgent that owns a Run's Tool bindings.

        Args:
            run: Delegated Run view with the saved definition and TaskBrief
                identity. Shape: ``AttemptRunView``.

        Returns:
            Isolated SubAgent instance created for that delegated Run; it does
            not reuse the host MainAgent or its Tool scope.

        Raises:
            SubAgentError: Saved delegation identity, current immutable Task
                fields or source revisions no longer match. For declared
                review Runs, mutable Task feedback is excluded from this check;
                the saved feedback remains part of the immutable Run input.

        Example:
            ``attempts.agent_for(child_run_view)`` returns the isolated Agent
            after verifying the same TaskBrief identity used for execution.
        """
        return self._isolated(run)[0].agent

    def _isolated(self, run: AttemptRunView) -> tuple[IsolatedAgent, TaskBrief, SubAgentDefinition]:
        """Prove the delegated identity still holds and build the isolated Agent.

        Args:
            run: Child Run identity and recorded delegation payload. The input
                must name the exact definition and TaskBrief fixed when the
                parent delegated the Task. Shape: ``AttemptRunView``.

        Returns:
            ``(isolated_agent, task_brief, definition)`` after checking the
            saved digests and, when configured, current input revisions. A
            chapter-research Task is rebuilt only while those identities still
            match; otherwise ``SubAgentError`` identifies the drift.

        Raises:
            SubAgentError: If anything drifted.

        Example:
            ``isolated, brief, definition = attempts._isolated(child_run_view)``
            verifies the delegation before returning the scoped Agent; the
            public ``build`` path uses these values to make the invocation.
        """
        identity = dict(run.input)
        try:
            definition = self._definitions.resolve_exact(
                str(identity["definition_id"]),
                str(identity["definition_version"]),
                str(identity["definition_digest"]),
            )
            brief = TaskBrief.from_identity_payload(dict(identity["task_brief"]))
            if brief.digest != str(identity["task_brief_digest"]):
                raise SubAgentError("task_brief_drift", "stored TaskBrief digest changed")
            current = self._current_delegation(brief)
            if current.digest != brief.digest:
                raise SubAgentError("task_brief_drift", "current TaskBrief identity changed")
            if self._current_revisions is not None:
                if dict(self._current_revisions(brief)) != dict(brief.input_revisions):
                    raise SubAgentError("input_revision_drift", "Task inputs changed")
        except KeyError as error:
            raise SubAgentError("task_brief_drift", f"delegation identity incomplete: {error}") from error
        isolated = self._factory.create(definition, brief, run.run_id)
        if self._observe is not None:
            self._observe(isolated.agent, brief)
        return isolated, brief, definition

    def _current_delegation(self, saved: TaskBrief) -> TaskBrief:
        """Compare immutable fields while keeping review feedback on its wait.

        The Task's rejection projection changes during the same declared review
        Run. Its new feedback is delivered by the authorized mailbox answer;
        feeding it into delegation validation would falsely reject that resume.
        Legacy tasks still compare feedback exactly, and every reconstruction
        instantiates the saved brief, including its original identity digest.
        This helper reads through the Task port and owns no transaction.
        """
        current = self._task_briefs(saved.session_id)(saved.task_id)
        if saved.parent_agent_run_id is not None:
            current = replace(current, parent_agent_run_id=saved.parent_agent_run_id)
        if saved.review_authority is not None:
            current = replace(current, revision_feedback=saved.revision_feedback)
        return current


class V2ToolParents:
    """Resolve the reconstructed Agent that owns a durable Tool Run.

    Args:
        reader: Loads the parent Run so its kind and immutable identity select
            the correct Agent factory. Shape: ``RunReader``.
        main: MainAgent attempt adapter for parents with kind MAIN_AGENT;
            optional only in compositions that cannot own Tools. Shape:
            ``V2MainAgentAttempts | None``.
        sub: SubAgent attempt adapter for parents with kind SUBAGENT;
            optional only in compositions that cannot own Tools. Shape:
            ``V2SubAgentAttempts | None``.

    Example:
        When a Tool Run names ``run-novel7-ch12`` as its parent, the resolver
        loads that Run, sees that it is a MAIN_AGENT, and returns its restored
        MainAgent so the Tool executes with the same owning bindings.
    """

    def __init__(
        self, reader: RunReader, main: V2MainAgentAttempts | None, sub: V2SubAgentAttempts | None
    ) -> None:
        """Bind the resolver.

        Args:
            reader: Parent Run reader. Shape: ``RunReader``; it loads the
                durable Run identified by the Tool's ``parent_run_id``.
            main: Factory for MAIN_AGENT parents. Shape:
                ``V2MainAgentAttempts | None``.
            sub: Factory for SUBAGENT parents. Shape:
                ``V2SubAgentAttempts | None``.

        The resolver stores the available factories; a Tool Run cannot use a
        missing factory or a parent whose kind is not MAIN_AGENT/SUBAGENT.

        Returns:
            ``None``; retains the Run reader and the available parent Agent
            factories.

        Example:
            The durable Tool adapter uses one resolver for chapter MainAgent
            parents and delegated SubAgent parents.
        """
        self._reader = reader
        self._main = main
        self._sub = sub

    def resolve(self, parent_run_id: str) -> Any:
        """Rebuild the parent Agent of a Tool Run.

        Args:
            parent_run_id: Parent Agent Run that authorized the Tool call.
                Shape: ``str``; for a chapter-12 Tool call it is
                ``"run-novel7-ch12"``.

        Returns:
            Restored MainAgent or isolated SubAgent that owns the Tool binding
            for this call.

        Raises:
            RuntimeError: If the parent is not an Agent Run.

        Example:
            ``resolver.resolve("run-novel7-ch12")`` returns the MainAgent
            restored for the chapter Run; a Tool child of a delegated Task Run
            resolves to that Task's isolated SubAgent instead.
        """
        run = self._reader.run(parent_run_id)
        view = AttemptRunView.of_run(run)
        if run.kind is RunKind.MAIN_AGENT and self._main is not None:
            return self._main.agent_for(view)
        if run.kind is RunKind.SUBAGENT and self._sub is not None:
            return self._sub.agent_for(view)
        raise RuntimeError(f"Run kind {run.kind} cannot own durable Tools")


__all__ = ["AttemptRunView", "V2MainAgentAttempts", "V2SubAgentAttempts", "V2ToolParents"]
