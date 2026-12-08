from __future__ import annotations

from agent.mailbox_tools import mailbox_bindings

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from agent.model import ModelGateway
from agent.react_agent import ReactAgent
from agent.progress_guard import ProgressGuardConfig
from agent.tools import AgentProfile, CapabilityRegistry, ToolRuntime

from .output_policy import OutputRetryPolicy, SubmissionGate
from .models import StructuredSubAgentResult, SubAgentDefinition, TaskBrief
from .permissions import compile_delegated_runtime
from .submission import SUBMISSION_CAPABILITY, SubmissionCollector
from .review import SubmissionReview


class BudgetedSubAgent(ReactAgent):
    """Workflow-scoped host configuration for the runner's existing recovery port."""

    def __init__(self, budget: OutputRetryPolicy, **kwargs):
        """Validate injected limits and reserve enough context for the expanded response."""
        self.max_output_tokens_ceiling = budget.ceiling_tokens
        self.truncation_budget_factor = budget.budget_factor
        self.max_truncation_retries = budget.truncation_retries
        self.recovery_prompt = budget.recovery_prompt
        super().__init__(max_output_tokens=budget.base_tokens, reserved_output_tokens=budget.ceiling_tokens, **kwargs)

    def truncation_recovery_prompt(self, attempt: int) -> str:
        """Narrow output after the runner expands once; grants no tool authority."""
        return self.recovery_prompt


class SubAgentResultSource(Protocol):
    """Read the structured completion retained by a child Run."""

    @property
    def result(self) -> StructuredSubAgentResult | None: ...


@dataclass
class IsolatedAgent:
    """Hold one per-Run ReactAgent plus the host submission collector and immutable delegation inputs.

    Args:
        agent: Newly constructed ReAct host configured with only the compiled delegated capability view.
        collector: Mode-aware SubmissionCollector that captures the model's structured result.
        brief: Host TaskBrief whose resources, limits, and session identity scope this attempt.
        definition: Versioned SubAgentDefinition selecting prompt, model, mode, and capability policy.

    Example:
        ``SubAgentFactory.create`` returns this bundle for ``task-outline-50``; the adapter runs ``agent`` while ``collector`` retains the submitted outline payload separately from parent Task acceptance."""

    agent: ReactAgent
    collector: SubAgentResultSource
    brief: TaskBrief
    definition: SubAgentDefinition


class SubAgentFactory:
    """Construct a fresh isolated ReAct Agent for every durable SubAgent Run.

    Definition and TaskBrief capabilities are intersected with the parent's ceiling; resource scope is enforced by wrapped policy analyzers. The result includes a host-owned structured submission tool, and the Agent/session state is keyed to the specific Run.

    Args:
        capabilities: Host CapabilityRegistry whose bindings are eligible for delegation.
        parent_profile: AgentProfile defining the parent ceiling and hard-denied capabilities.
        model_gateway_factory: Factory receiving definition, brief, and durable Run ID and returning that attempt's ModelGateway.
        progress_guard_config: Optional guard settings; absent means standard ProgressGuardConfig defaults.

    Example:
        Runtime composition gives the factory the MainAgent's eligible catalog and profile; ``factory.create(definition, brief, "run-subagent-task-outline-50")`` returns a child that cannot access resources outside the brief."""

    def __init__(
        self,
        capabilities: CapabilityRegistry,
        parent_profile: AgentProfile,
        model_gateway_factory: Callable[
            [SubAgentDefinition, TaskBrief, str], ModelGateway
        ],
        progress_guard_config: ProgressGuardConfig | None = None,
        submission_gate: Callable[[TaskBrief], SubmissionGate | None] | None = None,
        submission_review: Callable[[TaskBrief, str], SubmissionReview] | None = None,
        domain_factories: Mapping[str, Callable[[SubAgentDefinition, TaskBrief, str], IsolatedAgent]] | None = None,
    ) -> None:
        """Bind the eligible capability catalog, parent permission ceiling, and per-attempt model provider factory.

        Args:
            capabilities: Host capability registry from which the child view is selected.
            parent_profile: Parent Agent's default/extensible capabilities, hard denials, and permission profile.
            model_gateway_factory: Callable that creates an independent ModelGateway for one definition/brief/Run ID.
            progress_guard_config: Optional common guard configuration; None creates the default settings.
            submission_gate: Optional host workflow validation at result submission.
                Recovery budgets come only from the immutable TaskBrief.
            submission_review: Per-executor application review port factory;
                required when the immutable brief declares review authority.

        Returns:
            None; stores the collaborators used to build independent child Agents.

        Raises:
            None at construction; missing review composition is rejected by create.

        Transactions:
            Stores ports only. No model, storage or external call occurs here.

        Example:
            Runtime composition constructs ``SubAgentFactory(platform.registry, main_profile, gateway_factory)`` before dispatching the outline-review Task."""
        self.progress_guard_config = progress_guard_config or ProgressGuardConfig()
        self.capabilities = capabilities
        self.parent_profile = parent_profile
        self.model_gateway_factory = model_gateway_factory
        self.submission_gate = submission_gate
        self.submission_review = submission_review
        self.domain_factories = dict(domain_factories or {})

    def create(
        self,
        definition: SubAgentDefinition,
        brief: TaskBrief,
        agent_run_id: str,
    ) -> IsolatedAgent:
        """Build a fresh child Agent, scoped tool runtime, and result collector for one delegated Run.

        Args:
            definition: Versioned child configuration whose mode, capability allowlist, model, prompt, and iteration ceiling are enforced.
            brief: Host-created TaskBrief containing session/task identity, per-task capability ceiling, resource scopes, and iteration bound.
            agent_run_id: Durable child Run ID used to namespace child session and bind its checkpoint metadata.

        Returns:
            IsolatedAgent containing the configured ReactAgent, mode-aware SubmissionCollector, and the original brief/definition; the child profile adds only the host submission capability to its selected tools.

        Raises:
            SubAgentError: Definition and brief mismatch, missing required capability, forbidden write mode, unsupported nesting, or unavailable selected binding.
            ValueError: Review authority is declared without a composed review port.

        Transactions:
            Builds isolated ports/views; the runtime owns future journal writes
            and the application review port owns future candidate/check commits.

        Example:
            Creating the chapter-50 outline reviewer with a read-scoped brief returns a child whose profile exposes the allowed chapter readers plus ``subagent.submit_result``; its filesystem writer is rejected when outside ``brief.write_resources``."""
        domain_factory = self.domain_factories.get(definition.id)
        if domain_factory is not None:
            return domain_factory(definition, brief, agent_run_id)
        registry, profile = compile_delegated_runtime(
            self.capabilities, self.parent_profile, definition, brief
        )
        gate = self.submission_gate(brief) if self.submission_gate else None
        if brief.review_authority is not None and self.submission_review is None:
            raise ValueError('review-authorized brief requires a host SubmissionReview port')
        review = self.submission_review(brief, agent_run_id) if brief.review_authority is not None and self.submission_review else None
        collector = SubmissionCollector(definition.mode, brief.output_retry_policy, gate, review)
        # Submission is a host capability, so the model can finish only through
        # the mode-specific structured-result channel installed below.
        registry.register(collector.binding())
        communication = mailbox_bindings(child=True)
        communication_denied = self.parent_profile.hard_denied_capabilities | definition.hard_denied_capabilities
        for binding in communication:
            if binding.capability_id not in communication_denied:
                registry.register(binding)
        communication_ids = frozenset(binding.capability_id for binding in communication
            if binding.capability_id not in communication_denied)
        profile = AgentProfile(
            agent_id=profile.agent_id,
            default_capabilities=profile.default_capabilities | {SUBMISSION_CAPABILITY} | communication_ids,
            hard_denied_capabilities=profile.hard_denied_capabilities - communication_ids,
            default_permission_profile=profile.default_permission_profile,
        )
        runtime = ToolRuntime(registry, profile)
        work_limit = min(definition.max_turns, brief.max_iterations)
        policy = brief.output_retry_policy or OutputRetryPolicy()
        budget = policy if policy.truncation_retries else None
        construct = (lambda **kwargs: BudgetedSubAgent(budget, **kwargs)) if budget is not None else ReactAgent
        agent = construct(
            system_prompt=_budgeted_prompt(definition.system_prompt, work_limit, collector.max_extra_iterations),
            capabilities=registry,
            profile=profile,
            model_gateway=self.model_gateway_factory(definition, brief, agent_run_id),
            model=definition.model,
            max_iterations=work_limit,
            name=f"subagent-{definition.id}",
            session_id=f"{brief.session_id}:{agent_run_id}",
            tool_runtime=runtime,
            progress_guard_config=self.progress_guard_config,
            iteration_extension=collector,
        )
        agent.state.update({
            "agent_run_id": agent_run_id,
            "task_id": brief.task_id,
            "task_brief_digest": brief.digest,
            "definition_digest": definition.digest,
            "mode": definition.mode.value,
        })
        agent.empty_response_recovery = EmptyResponseRecovery(policy)
        agent.hooks.wrap("around_tool", collector.repair_submission)
        if policy.malformed_retries:
            agent.hooks.on("after_model", collector.require_submission)
        agent.hooks.on("after_tool", collector.finish_after_submission)
        return IsolatedAgent(agent=agent, collector=collector, brief=brief, definition=definition)

    @staticmethod
    def invocation_message(brief: TaskBrief, supplement: str = "") -> str:
        """Build the host-generated first user message from the TaskBrief and optional supplemental context.

        Args:
            brief: Structured host brief whose ``prompt_payload`` contains task/session/resource limits and required deliverable.
            supplement: Optional extra context appended inside ``<task_supplement>`` tags when non-whitespace.

        Returns:
            Complete prompt text ending with the instruction to use only scoped tools and submit the mode-specific structured result.

        Example:
            For the chapter-50 outline review, the returned message starts with ``brief.prompt_payload()`` and, when given ``"Check the cliffhanger against chapter 49."``, includes that sentence inside ``<task_supplement>`` before the structured submission instruction."""
        value = brief.prompt_payload()
        if supplement.strip():
            value += "\n<task_supplement>\n" + supplement + "\n</task_supplement>"
        value += "\nUse only the scoped tools and submit the mode-specific structured result."
        return value


def _budgeted_prompt(prompt: str, work_limit: int, correction_limit: int = 0) -> str:
    """State the effective host ceiling rather than only the TaskBrief's upper bound.

    The definition may impose a smaller limit than the brief. Source exploration
    must leave time for structured submission; correction rounds cannot perform
    more ordinary work. This text grants no capability or extra work round.

    Args:
        prompt: Definition-owned system instructions.
        work_limit: Effective minimum of definition and Task work limits.
        correction_limit: Declared format corrections plus any host hard-check allowance.

    Returns:
        System instructions with the actual work and correction boundaries.
    """
    return (prompt + f"\nHost work budget: {work_limit} model iterations total, including source reads and initial submission. "
            "Batch independent source reads early. Stop exploring with enough time left to produce and submit the result; "
            "aim to submit at least two iterations before this ceiling. Do not end with prose instead of the submission tool. "
            f"After a rejected submission, follow the Tool error. At most {correction_limit} extra correction-only rounds "
            "are available within the declared budgets; they cannot execute any other tool. "
            "Chapter hard checks can reject three submissions; submit a fourth complete draft for marked user review if needed.")


class EmptyResponseRecovery:
    """Bound empty-output corrections using the host's journaled domain state."""

    def __init__(self, policy: OutputRetryPolicy):
        self.policy = policy

    def recover(self, state: dict[str, Any]) -> str | None:
        """Spend one correction before the next accepted model request.

        Replay before that request starts with the old count and re-applies this
        pure transition; replay after it starts restores the incremented count.
        """
        used = int(state.get("empty_output_retries", 0))
        if used >= self.policy.empty_retries:
            return None
        state["empty_output_retries"] = used + 1
        return "The model returned no content or ToolCalls. " + self.policy.recovery_prompt
