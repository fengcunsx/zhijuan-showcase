"""Pure approval-authority revalidation against current durable state."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from agent.run_state import RunCheckpoint
from main_agent.approval_policies import ApprovalIdentityRoute, approval_policy
from main_agent.effect_approval import EffectApprovalSource
from main_agent.models import (
    ApprovalIdentity,
    ApprovalKind,
    ApprovalRecord,
    GrantRecord,
    SessionState,
    TaskStatus,
)
from main_agent.runtime_contracts import MainRunExecutor


GrantIdentityProvider = Callable[
    [ApprovalRecord | GrantRecord], ApprovalIdentity | bool | None
]


@dataclass(frozen=True)
class ApprovalValidation:
    """Report whether the saved approval identity still matches its checkpoint.

    Attributes:
        valid: ``bool`` field Shape: ``bool``; example value shape: ``True``.
        checkpoint: ``RunCheckpoint | None`` field Shape: ``RunCheckpoint | None``; example value shape: ``None``.

    Example:
        A pending ``tool_approval`` remains valid only when its saved capability, view, argument digest, and checkpoint identity still match; otherwise ``valid`` is false.

    Args:
        valid: Whether the saved approval identity still matches current authority.
        checkpoint: Owning MainAgent checkpoint when the approval is tied to an Agent suspension, or ``None`` for an external authority.
    """
    valid: bool
    checkpoint: RunCheckpoint | None


class ApprovalIdentityResolver:
    """Resolve current approval authority through the kind policy registry.

    Args:
        main_executor: Durable MainAgent execution boundary used to load the open checkpoint for an approval.
        external_identity: Optional callback that revalidates external grant approvals against their current authority.

    Example:
        MainAgent composition supplies its durable executor and, when external grants are enabled, the external identity callback.
    """

    def __init__(
        self,
        main_executor: MainRunExecutor,
        *,
        external_identity: GrantIdentityProvider | None = None,
        effect_approval: EffectApprovalSource | None = None,
    ) -> None:
        """Bind checkpoint and external identity providers.

        Args:
            main_executor: Durable MainAgent checkpoint access boundary used to read the open checkpoint named by an approval.
            external_identity: Optional callback for current external-grant identity; omitted when no external grant authority is configured.
            effect_approval: Read-only source for exact uncertain-effect authority;
                missing or stale authority fails closed.

        Returns:
            ``None`` after storing the MainRunExecutor and optional external-grant
            identity provider for later approval checks.

        Example:
            The runtime constructs the resolver with the same ``MainRunExecutor`` used to resume the approved run.
        """


        self.main_executor = main_executor
        self.external_identity = external_identity
        self.effect_approval = effect_approval

    def resolve(
        self, state: SessionState, approval: ApprovalRecord
    ) -> ApprovalValidation:
        """Revalidate one approval against its policy-selected authority.

        Args:
            state: Current Session projection containing the verifying Task and accepted candidate record.
            approval: Pending approval record whose identity is rechecked against its policy-selected authority.

        Returns:
            ``ApprovalValidation`` with ``valid`` set from the current identity match and the owning checkpoint when one exists.

            Validation status and any owning Agent checkpoint.

        Example:
            Before resuming a chapter write, ``resolver.resolve(session_state, pending_write_approval)`` confirms the saved Tool call still matches the open checkpoint.
        """

        route = approval_policy(approval.kind).identity_route
        if route == ApprovalIdentityRoute.TASK_ACCEPTANCE:
            current, checkpoint = self._resolve_task_acceptance(state, approval)
        elif route == ApprovalIdentityRoute.AGENT_CHECKPOINT:
            current, checkpoint = self._resolve_agent_checkpoint(approval)
        else:
            current, checkpoint = self._resolve_external(approval)
        valid = current is True or (
            isinstance(current, ApprovalIdentity)
            and approval.identity.matches(current)
        )
        return ApprovalValidation(valid, checkpoint)

    def _resolve_task_acceptance(
        self,
        state: SessionState,
        approval: ApprovalRecord,
    ) -> tuple[bool, RunCheckpoint | None]:
        """Validate an approval against the current accepted Task candidate.

        Args:
            state: Current Session projection containing the verifying Task and accepted candidate record.
            approval: User-approval record bound to the Task candidate digest and acceptance-spec digest.

        Returns:
            Pair of the Task acceptance validity flag and its open MainAgent checkpoint, if the approval carries an Agent run ID.

            Task validity and an optional owning MainAgent checkpoint.

        Example:
            For a chapter Task with a user-approved candidate and matching acceptance digest, ``resolver._resolve_task_acceptance(state, approval)`` returns ``(True, open_checkpoint)``.
        """

        task = state.tasks.get(approval.task_id or "")
        accepted = any(
            record.task_id == (approval.task_id or "")
            and record.decision.value == "accepted"
            and record.candidate_digest == approval.identity.subject_digest
            and record.acceptance_spec_digest
            == (task.acceptance_spec_digest if task is not None else "")
            for record in state.acceptances.values()
        )
        valid = bool(
            task is not None
            and task.status == TaskStatus.VERIFYING
            and task.candidate_digest == approval.identity.subject_digest
            and task.acceptance_spec.get("user_approval_required") is True
            and accepted
        )
        checkpoint = (
            self.main_executor.open_checkpoint(approval.agent_run_id)
            if approval.agent_run_id
            else None
        )
        return valid, checkpoint

    def _resolve_agent_checkpoint(
        self,
        approval: ApprovalRecord,
    ) -> tuple[ApprovalIdentity | None, RunCheckpoint | None]:
        """Load the exact Agent checkpoint represented by an approval.

        Args:
            approval: Tool or uncertain-effect approval carrying the checkpoint-bound Tool identity.

        Returns:
            Pair containing the current pending-tool identity and its open checkpoint; both are ``None`` when the run has no open checkpoint.

            Current checkpoint identity and the checkpoint itself.

        Example:
            When an approval names a suspended chapter-write run, this reads that run's open checkpoint and projects its pending Tool identity.
        """

        checkpoint = (
            self.main_executor.open_checkpoint(approval.agent_run_id)
            if approval.agent_run_id
            else None
        )
        if approval.kind is ApprovalKind.UNCERTAIN_EFFECT:
            if checkpoint is None or self.effect_approval is None:
                return None, checkpoint
            if (checkpoint.suspension.suspension_id != approval.approval_id
                    or checkpoint.current_tool_call.get('id') != approval.tool_call_id):
                return None, checkpoint
            try:
                authority = self.effect_approval.resolve(approval.session_id, checkpoint)
                return authority.identity(), checkpoint
            except ValueError:
                return None, checkpoint
        current = (
            None if checkpoint is None else checkpoint_approval_identity(checkpoint)
        )
        return current, checkpoint

    def _resolve_external(
        self,
        approval: ApprovalRecord,
    ) -> tuple[ApprovalIdentity | bool | None, None]:
        """Ask the configured external authority for current identity.

        Args:
            approval: External-grant approval to check with the configured grant identity provider.

        Returns:
            Current external identity or boolean validity plus ``None`` for the absent Agent checkpoint.

            External validation projection and no Agent checkpoint.

        Example:
            An external grant approval is checked by calling the configured provider with the saved ``ApprovalRecord``; no Agent checkpoint is returned.
        """

        current = (
            self.external_identity(approval)
            if self.external_identity is not None
            else None
        )
        return current, None


def checkpoint_approval_identity(checkpoint: RunCheckpoint) -> ApprovalIdentity:
    """Project a suspended Agent checkpoint into an approval identity.

    Args:
        checkpoint: Suspended checkpoint whose current Tool call contains the saved ``pending_approval`` identity and resource assessment.

    Returns:
        Exact ``ApprovalIdentity`` containing capability/view IDs, argument and assessment fingerprints, resolved resource scope, Skill ownership, and subject digest.

        Exact identity represented by the checkpoint.

    Example:
        For a suspended write call, ``checkpoint_approval_identity(checkpoint)`` returns the identity that a later approval decision must match before resume.
    """

    pending = dict(checkpoint.current_tool_call["pending_approval"])
    assessment = dict(pending.get("assessment") or {})
    return ApprovalIdentity(
        capability_id=str(pending["capability_id"]),
        tool_view_id=str(pending["tool_view_id"]),
        arguments_digest=str(pending["arguments_digest"]),
        assessment_fingerprint=str(pending["assessment_fingerprint"]),
        resource_scope=tuple(assessment.get("resolved_resources") or ()),
        owner_skill_id=pending.get("owner_skill_id"),
        owner_skill_digest=pending.get("owner_skill_digest"),
        subject_digest=checkpoint.suspension.subject_digest,
    )


__all__ = [
    "ApprovalIdentityResolver",
    "ApprovalValidation",
    "GrantIdentityProvider",
    "checkpoint_approval_identity",
]
