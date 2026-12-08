"""Join registered application lifecycle conditions to the original transaction."""

import sqlite3
from dataclasses import dataclass

from control_plane.database import ControlDatabase
from durable_control.adapters.registry import TrustedRegistry
from durable_control.model.enums import ResultKind, StorageKind, WaitResolutionKind, WaitSubmissionSource
from durable_control.model.evidence import canonical_json
from durable_control.persistence.commands.settle_wait import settle_wait_participant
from durable_control.persistence.internals import ResultBody
from durable_control.persistence.wait_mechanics import WaitSubmission
from durable_control.ports import ApplicationLifecycle


@dataclass(frozen=True)
class LifecycleParticipant:
    """Adapt an application observer to a database's pre-commit participant port."""

    application: ApplicationLifecycle

    def before_commit(self, connection: sqlite3.Connection) -> None:
        """Run application checks on the original connection, with a narrow answer port."""
        def answer(wait_id: str, answer_id: str, answer_json: str, now_us: int) -> None:
            settle_wait_participant(connection, WaitSubmission(wait_id=wait_id,
                resolution_kind=WaitResolutionKind.EXTERNAL_ACCEPTED,
                resolution_json=canonical_json({'answer_id': answer_id}),
                submission_source=WaitSubmissionSource.EXTERNAL, accepted_submission_id=answer_id,
                result_body=ResultBody(result_ref=answer_id, result_kind=ResultKind.RUN_OUTPUT,
                    storage_kind=StorageKind.INLINE, payload_json=answer_json)), now_us=now_us)
        self.application.complete_transaction(connection, answer)


def install_application_participants(database: ControlDatabase, registry: TrustedRegistry) -> None:
    """Install trusted optional observers during host/Worker assembly, without SQL.

    The registry deduplicates publishers shared by several bindings. Other
    adapters and databases without an observer retain their original behavior.
    """
    for application in registry.lifecycle_participants():
        database.add_transaction_participant(LifecycleParticipant(application))
