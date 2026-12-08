"""Host communication tools with per-attempt injected mailbox authority."""

import json
from dataclasses import dataclass
from typing import Any, Unpack

from agent.mailbox import MailboxCommandFields, MailboxControl, MailboxPortConsumer, ToolQuestion, mail_identity
from agent.run_state import canonical_json
from agent.suspension_policies import suspension_policy
from agent.tool_effects import EffectVerification, ToolEffectKind, VerificationState
from agent.tools import ActionAssessment, ToolBinding, ToolDefinition, ToolPolicy


class MailboxTools:
    """Per-runtime backend; binding is explicit and never shared between child Runs."""

    def __init__(self) -> None:
        """Start unbound; only the current Attempt may later supply a Worker port."""
        self.port: MailboxControl | None = None

    def bind(self, port: MailboxControl) -> None:
        """Bind the current Worker once before starting or restoring the runner."""
        if self.port is not None and self.port is not port:
            raise RuntimeError('mailbox backend was shared between attempts')
        self.port = port

    def command(self, operation: str, call_id: str = '', **values: Unpack[MailboxCommandFields]) -> Any:
        """Use only the injected fenced port; never open storage or lifecycle APIs."""
        if self.port is None:
            return {'accepted': False, 'message': '当前没有 durable 信箱端口，请由用户在宿主恢复或审批入口处理。'}
        return json.loads(self.port.mailbox_command(canonical_json({'operation': operation, 'call_id': call_id, **values})))

    def send(self, target: str, message: str, *, _run_id: str, _call_id: str):
        """Queue a bounded notification under the injected caller's identity."""
        return self.command('send', _call_id, arguments={'target': target, 'message': message})

    def reply(self, request_id: str, decision: str, message: str = '', *, _run_id: str, _call_id: str):
        """Answer only a real pending request; model refusals return repair guidance."""
        return self.command('reply', _call_id, arguments={'request_id': request_id, 'decision': decision, 'message': message})

    def ask(self, question: str, allowed: list[str], context: dict | None = None, *, _run_id: str, _call_id: str):
        """Return intent only; no request can escape the suspension transaction."""
        choices = suspension_policy('agent_decision').allowed_decisions
        if not question.strip() or len(question) > 20000 or not allowed or len(set(allowed)) != len(allowed) or any(value not in choices for value in allowed):
            return {'accepted': False, 'message': 'question 必须非空且不超过20000字符；allowed 必须是非空不重复的 approve/reject/edit/respond/cancel/retry/confirm_effect 子集。'}
        check = self.command('check_ask')
        if not check['accepted']:
            return check
        return ToolQuestion(mail_identity(_run_id, _call_id), question, tuple(allowed), dict(context or {}))


@dataclass(frozen=True)
class MailboxCallArguments:
    """Inject identity and accept Worker ports independently of handler decorators."""

    backend: MailboxTools

    def __call__(self, arguments, context):
        """Map only validated arguments, then add the host's unforgeable call identity."""
        return {**arguments, '_run_id': context.run_id, '_call_id': context.tool_call_id}

    def bind_mailbox(self, port: MailboxControl) -> None:
        """Bind once through a named capability that host wrappers preserve."""
        self.backend.bind(port)


class MailboxVerifier:
    """Read back deterministic send/reply effects, retaining the original receipt."""

    def __init__(self, backend: MailboxTools, operation: str):
        """Retain the injected backend and send/reply identity without querying storage."""
        self.backend, self.operation = backend, operation

    def prepare(self, arguments, context):
        """Capture intended arguments before the effect marker, without doing I/O.

        Raises:
            RuntimeError: The trusted assembly did not bind a mailbox port.
        """
        self._require_port()
        return {'tool': self.operation, 'arguments': dict(arguments), 'call_id': context.tool_call_id}

    def verify(self, snapshot):
        """Return the original DONE receipt or NOT_DONE; never resend a message.

        Raises:
            RuntimeError: No port exists to verify the possibly executed effect.
            ValueError: A stored identity has incompatible content. Both failures
                propagate to the durable uncertain-effect recovery guard.
        """
        self._require_port()
        result = self.backend.command('verify', snapshot['call_id'], tool=snapshot['tool'], arguments=snapshot['arguments'])
        return EffectVerification(VerificationState.DONE, result) if result is not None else EffectVerification(VerificationState.NOT_DONE)

    def _require_port(self) -> None:
        if self.backend.port is None:
            raise RuntimeError('mailbox port is unavailable; effect verification cannot complete')


def _assessment(arguments, context):
    return ActionAssessment(effects=frozenset({'metadata'}), risk_level='low',
        summary='communicate with a directly related Agent', reversibility='not_applicable')


def mailbox_bindings(*, child: bool = False) -> tuple[ToolBinding, ...]:
    """Construct independent host-plane bindings; no world/resource authority added.

    Child communication is installed like the host submission channel. It cannot
    spawn, stop or read arbitrary Runs; the fenced participant checks direct
    parentage on every operation. Existing explicit hard denials remain enforced.
    """
    backend = MailboxTools()
    string = {'type': 'string'}
    schemas = {
        'send': ({'target': string, 'message': string}, ['target', 'message'], 'Send a notification to your direct parent/child Run. It queues while waiting and never answers or wakes a wait.'),
        'reply': ({'request_id': string, 'decision': string, 'message': string}, ['request_id', 'decision'], 'Answer one real pending_decisions request using an allowed decision. Legacy waits require user host resume/approval.'),
        'ask': ({'question': string, 'allowed': {'type': 'array', 'items': string}, 'context': {'type': 'object'}}, ['question', 'allowed'], 'Child only: ask your parent for a decision and suspend this ToolCall. The answer becomes this call result.'),
    }
    result = []
    for name in ('send', 'ask') if child else ('send', 'reply'):
        properties, required, description = schemas[name]
        # Legacy agent.send authorized generic resume. Notification-only send is
        # a distinct host capability; old hard denials remain intact.
        identifier = 'agent.mailbox.send' if name == 'send' else 'agent.' + name
        result.append(ToolBinding(identifier,
            ToolDefinition('agent.' + name, description, {'type': 'object', 'properties': properties,
                'required': required, 'additionalProperties': False}), getattr(backend, name),
            ToolPolicy(possible_effects=frozenset({'metadata'}), default_risk='low', analyzer=_assessment,
                idempotency='conditional'),
            provider='novelagi.builtin', handler_arguments=MailboxCallArguments(backend),
            effect_kind=ToolEffectKind.NONE if name == 'ask' else ToolEffectKind.QUERYABLE,
            effect_verifier=None if name == 'ask' else MailboxVerifier(backend, name)))
    return tuple(result)


def bind_mailbox(agent, port: MailboxControl) -> None:
    """Inject into only the Agent's own communication handlers before execution."""
    runtime = getattr(agent, 'tool_runtime', None)
    if runtime is None:
        return
    for identifier in runtime.registry.capability_ids():
        binding = runtime.registry.get(identifier)
        consumer = binding.handler_arguments if binding else None
        if isinstance(consumer, MailboxPortConsumer):
            consumer.bind_mailbox(port)
