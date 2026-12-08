"""Effect-journal authority for human reconciliation, independent of permissions."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import json
from typing import Any, Protocol

from agent.run_state import RunCheckpoint, content_digest
from main_agent.continuation_models import ExecutionRecord, ExecutionState
from main_agent.models import ApprovalIdentity


class EffectApprovalRecords(Protocol):
    """Read immutable prepared authority from the application effect journal."""

    def get(self, execution_id: str) -> ExecutionRecord:
        """Read the execution, raising KeyError when no such execution exists."""
        ...


@dataclass(frozen=True)
class EffectApprovalAuthority:
    """Bind one prepared effect to the exact open human suspension version."""

    execution_id: str
    session_id: str
    run_id: str
    tool_call_id: str
    tool_name: str
    capability_id: str
    arguments_digest: str
    assessment_fingerprint: str
    tool_view_id: str
    suspension_id: str
    checkpoint_version: int
    checkpoint_digest: str

    def identity(self) -> ApprovalIdentity:
        """Return reconciliation authority; the digest binds every identity field."""
        return ApprovalIdentity(
            capability_id=self.capability_id,
            arguments_digest=self.arguments_digest,
            assessment_fingerprint=self.assessment_fingerprint,
            tool_view_id=self.tool_view_id,
            subject_digest=content_digest(asdict(self)),
        )


class EffectApprovalSource(Protocol):
    """Revalidate current journal authority without granting tool permissions."""

    def resolve(self, session_id: str, checkpoint: RunCheckpoint) -> EffectApprovalAuthority:
        """Return exact authority or raise ValueError for missing/stale bindings."""
        ...


class JournalEffectApprovalSource:
    """Project effect records through a read-only port; owns no transaction."""

    def __init__(self, records: EffectApprovalRecords) -> None:
        """Bind the same journal reader used by the execution coordinator."""
        self.records = records

    def resolve(self, session_id: str, checkpoint: RunCheckpoint) -> EffectApprovalAuthority:
        """Validate ownership and receipt version before projecting human authority.

        Args:
            session_id: Session publishing or deciding the reconciliation.
            checkpoint: Current open uncertain-effect checkpoint.

        Returns:
            Authority for this execution and checkpoint version only.

        Raises:
            ValueError: Journal authority is absent, incompatible, or mismatched.
        """
        try:
            execution_id = str(checkpoint.suspension.payload['execution_id'])
            record = self.records.get(execution_id)
            prepared = self._validated_prepared(session_id, checkpoint, record)
            return self._authority(checkpoint, record, prepared)
        except (KeyError, TypeError) as error:
            raise ValueError('Effect journal authority is missing or incompatible') from error

    @staticmethod
    def _validated_prepared(
        session_id: str, checkpoint: RunCheckpoint, record: ExecutionRecord,
    ) -> Mapping[str, Any]:
        current = checkpoint.current_tool_call
        contract = record.outcome['effect_contract']
        prepared = contract['prepared_tool']
        context = prepared['context']
        if (
            checkpoint.suspension.kind != 'uncertain_effect'
            or checkpoint.suspension.payload['execution_id'] != record.execution_id
            or record.state is not ExecutionState.UNCERTAIN
            or record.session_id != session_id
            or record.run_id != checkpoint.run_id
            or record.tool_call_id != current['id']
            or contract['version'] != 1
            or prepared['schema_version'] != 1
            or not JournalEffectApprovalSource._matches_call(checkpoint, prepared)
            or prepared['arguments_digest'] != content_digest(prepared['arguments'])
            or context['run_id'] != record.run_id
            or context['session_id'] != session_id
            or context['tool_call_id'] != record.tool_call_id
            or context['tool_view_id'] != checkpoint.tool_view_id
            or checkpoint.suspension.payload['tool_call_id'] != record.tool_call_id
            or checkpoint.suspension.payload['tool_name'] != current['name']
        ):
            raise ValueError('Effect journal does not match the current suspension')
        return prepared

    @staticmethod
    def _matches_call(checkpoint: RunCheckpoint, prepared: Mapping[str, Any]) -> bool:
        current = checkpoint.current_tool_call
        arguments = current['arguments']
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(arguments, Mapping):
            return False
        if current['name'] == 'tool.invoke':
            if (arguments.get('capability_id') != prepared['capability_id']
                    or arguments.get('extension_view_id') != checkpoint.tool_view_id):
                return False
            arguments = arguments.get('arguments')
        elif current['name'] != prepared['tool_name']:
            return False
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        return (isinstance(arguments, Mapping)
                and content_digest(arguments) == prepared['arguments_digest'])

    @staticmethod
    def _authority(
        checkpoint: RunCheckpoint, record: ExecutionRecord, prepared: Mapping[str, Any],
    ) -> EffectApprovalAuthority:
        return EffectApprovalAuthority(
            execution_id=record.execution_id, session_id=record.session_id,
            run_id=record.run_id, tool_call_id=record.tool_call_id,
            tool_name=str(prepared['tool_name']), capability_id=str(prepared['capability_id']),
            arguments_digest=str(prepared['arguments_digest']),
            assessment_fingerprint=str(prepared['assessment']['assessment_fingerprint']),
            tool_view_id=str(prepared['context']['tool_view_id']),
            suspension_id=checkpoint.suspension.suspension_id,
            checkpoint_version=checkpoint.version,
            checkpoint_digest=checkpoint.digest,
        )
