"""Profile-only assessment and isolation text for the execution tool bindings."""
from __future__ import annotations

import hashlib
import json

from agent.execution.sandbox.contracts import SandboxStatus
from agent.execution.sandbox_session import SandboxInvocation
from agent.tools import ActionAssessment, ToolCallContext


def assess_invocation(invocation: SandboxInvocation, arguments: dict,
                      context: ToolCallContext) -> ActionAssessment:
    """Bind the actual host profile and complete arguments into exact approval.

    Scratch-only execution is medium risk independent of executable names.
    A writable workspace directory requires high-risk approval, including when
    the argv happens to name rg or git. No process is started here.
    """
    scope = invocation.approval_scope()
    write = invocation.request.writable_subdir
    resources = (f'filesystem:{invocation.request.workspace}/{write}',) if write else ()
    fingerprint = hashlib.sha256(json.dumps(
        [context.capability_id, arguments, scope], sort_keys=True, ensure_ascii=False,
    ).encode('utf-8')).hexdigest()
    return ActionAssessment(
        effects=frozenset({'read', 'write'} if write else {'read'}),
        resource_domains=frozenset({'process', 'local_filesystem'}),
        resolved_resources=resources, reversibility='unknown' if write else 'not_applicable',
        risk_flags=frozenset({'sandboxed'}), risk_level='high' if write else 'medium',
        summary='sandbox ' + json.dumps(scope, sort_keys=True, ensure_ascii=False),
        assessment_fingerprint=fingerprint,
        execution_mode='inline' if arguments.get('background') is True else 'durable',
    )


SANDBOXED_DESCRIPTIONS = {
    'shell.execute': (
        'Run an argv command in an isolated Linux sandbox; bash is available, e.g. '
        '["bash", "-c", "grep -rn foo notes | head"]. No network. The workspace is '
        'mounted read-only at /workspace and cwd is a workspace-relative POSIX path. '
        'Scratch files go to /scratch and are discarded; set write_dir to a workspace '
        'subdirectory to request approval for writing there. Time, memory and output are bounded.'),
    'python.execute': (
        'Run Python 3 code (standard library only) in an isolated Linux sandbox. No network. '
        'The working directory is /workspace, the read-only workspace; scratch files go to '
        '/scratch and are discarded. Time, memory and output are bounded.'),
}


def isolation_description(capability: str, original: str, status: SandboxStatus) -> str:
    """Describe what the model can do in the sandbox, or keep the restricted text.

    Without a sandbox the restricted description is kept verbatim and the
    reason is appended, so the model knows the tool is not isolated.
    """
    if status.available:
        return SANDBOXED_DESCRIPTIONS[capability]
    return original + ' 未隔离：' + status.reason + '。'
