"""Explicit legal-transition policies for orchestration sagas."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Mapping

from orchestration.models import ChapterPhase


class InvalidSagaTransition(RuntimeError):
    """Raise when a requested lifecycle edge is not part of the accepted saga.

    Example:
        ``ChapterTransitionPolicy.require("PREPARED", ChapterPhase.GRAPH_PROJECTED)``
        raises ``InvalidSagaTransition`` with message
        ``"illegal chapter transition: PREPARED -> GRAPH_PROJECTED"``; the phase
        matrix permits PREPARED to advance only to DRAFTED.
    """


class ChapterResumeAction(str, Enum):
    """Classify how a chapter journal enters the saga.

    Attributes:
        START_NEW: No journal or graph marker exists; begin a new saga.
        CONTINUE: A matching journal is at a resumable phase.
        RETURN_FINALIZED: The matching journal is already finalized.
        RECOVER_FINALIZING: The journal is finalizing and graph-marker recovery is required.
        REPLAY_INCOMPLETE: The journal is in an incomplete write phase.
        CONFLICTING_JOURNAL: The journal belongs to a different request key.
        SUPERSEDE_FAILED: A different key may replace a positively rolled-back failure with no marker.
        ORPHAN_GRAPH_MARKER: A graph marker exists without a journal.

    Example:
        ``ChapterResumeAction.START_NEW.value`` is ``"start_new"``.
    """

    START_NEW = "start_new"
    CONTINUE = "continue"
    RETURN_FINALIZED = "return_finalized"
    RECOVER_FINALIZING = "recover_finalizing"
    REPLAY_INCOMPLETE = "replay_incomplete"
    CONFLICTING_JOURNAL = "conflicting_journal"
    SUPERSEDE_FAILED = "supersede_failed"
    ORPHAN_GRAPH_MARKER = "orphan_graph_marker"


class ChapterResumePolicy:
    """Classify durable chapter evidence before replay mutates either store.

    Attributes:
        _INCOMPLETE: Serialized write phases that require replay when a matching journal exists.

    Example:
        On a first chapter-12 request, ``ChapterOrchestrator.execute(request)`` reaches
        ``_prepare_chapter_attempt``. The orchestrator calls
        ``_idempotency_key(workspace_root, request)``, which hashes canonical JSON
        containing the case-folded Workspace path, ``novel_id``, ``primary_world_id``,
        ``active_world_ids``, ``volume``, ``chapter``, and request text with trailing
        newlines removed. With no journal and no graph marker, the derived key produces
        ``ChapterResumeAction.START_NEW``.
    """

    _INCOMPLETE = frozenset({
        ChapterPhase.CHECKPOINTED.value,
        ChapterPhase.TEXT_COMMITTED.value,
        ChapterPhase.GRAPH_PROJECTED.value,
        ChapterPhase.WORKSPACE_DERIVED.value,
        ChapterPhase.VERIFIED.value,
    })

    @classmethod
    def classify(
        cls,
        record: dict | None,
        *,
        idempotency_key: str,
        marker_exists: bool,
        previous_marker_exists: bool = True,
    ) -> ChapterResumeAction:
        """Choose a chapter entry action from the journal and graph-marker evidence.

        Args:
            record: Existing version-2 chapter journal mapping, or ``None`` when the
                chapter slot has never been attempted.
            idempotency_key: Key already derived by the orchestrator from the Workspace
                path and exact novel/world/chapter/text request. A mismatched saved
                key conflicts unless the failed-slot amendment positively applies.
            marker_exists: Whether GraphMemory contains the commit marker for this key.
            previous_marker_exists: Marker evidence for the saved key. Defaults to
                True so a caller lacking that read cannot authorize supersession.

        Returns:
            ``ChapterResumeAction``. No record and no marker means ``START_NEW``; a
            matching FINALIZED record means ``RETURN_FINALIZED``; FINALIZING requires
            marker recovery; incomplete write phases replay; a marker without its
            journal is ``ORPHAN_GRAPH_MARKER``.

        Example:
            For a first approved chapter-12 request, ``ChapterOrchestrator.execute(request)``
            reaches ``_prepare_chapter_attempt``, which calls
            ``_idempotency_key(workspace_root, request)``. It SHA-256 hashes canonical
            JSON containing the case-folded Workspace path, ``novel_id``,
            ``primary_world_id``, ``active_world_ids``, ``volume``, ``chapter``, and
            ``request.text.rstrip("\\n")``. The orchestrator passes that derived key to
            ``classify(record=None, idempotency_key=key, marker_exists=False)``, which
            returns ``ChapterResumeAction.START_NEW``.
        """
        if record is not None and record["idempotency_key"] != idempotency_key:
            if cls._supersedable(record) and not previous_marker_exists and not marker_exists:
                return ChapterResumeAction.SUPERSEDE_FAILED
            return ChapterResumeAction.CONFLICTING_JOURNAL
        if record is None and marker_exists:
            return ChapterResumeAction.ORPHAN_GRAPH_MARKER
        if record is None:
            return ChapterResumeAction.START_NEW
        phase = record["phase"]
        if phase == ChapterPhase.FINALIZED.value:
            return ChapterResumeAction.RETURN_FINALIZED
        if phase == ChapterPhase.FINALIZING.value:
            return ChapterResumeAction.RECOVER_FINALIZING
        if phase in cls._INCOMPLETE:
            return ChapterResumeAction.REPLAY_INCOMPLETE
        return ChapterResumeAction.CONTINUE

    @staticmethod
    def _supersedable(record: dict) -> bool:
        """Require positive whole-chapter restore evidence, never absence of an error."""
        report = record.get("report") or {}
        return (record.get("phase") == ChapterPhase.FAILED.value
                and record.get("status") == "rolled_back"
                and report.get("status") == "failed"
                and "workspace_restored" in report.get("recovery_actions", ()))


@dataclass(frozen=True)
class GraphCommitMarker:
    """Carry the Workspace and graph evidence staged together before graph commit.

    Attributes:
        idempotency_key: Request identity used to correlate the journal and graph marker.
        run_id: Orchestration or repair run identifier.
        chapter_id: Chapter or repair marker identity.
        novel_id: Novel tenant identifier.
        primary_world_id: Primary local world.
        active_world_ids: Ordered local worlds active for the operation.
        workspace_base: Full Git commit ID captured before Workspace writes.
        workspace_commit: Full Git commit ID containing verified Workspace outputs.
        change_digest: Digest binding graph changes to the Workspace commit.

    Example:
        The orchestration fake in ``test_orchestrator.py`` records its chapter-12 marker
        under test key ``tcjbf:ch.00012`` and chapter ID ``ch.00012``. In production,
        ``_prepare_chapter_attempt`` derives the key with ``_idempotency_key`` and
        ``_commit_workspace_and_graph`` passes that derived SHA-256 key into the marker.
    """

    idempotency_key: str
    run_id: str
    chapter_id: str
    novel_id: str
    primary_world_id: str
    active_world_ids: tuple[str, ...]
    workspace_base: str
    workspace_commit: str
    change_digest: str

    def write(self, graph) -> None:
        """Write this marker through an open GraphMemory unit of work.

        Args:
            graph: Open chapter-scoped GraphMemory unit of work. Its transaction
                belongs to the caller, which commits it after the marker and graph
                mutations have been staged.

        Returns:
            None. The marker is written in the caller-owned graph transaction.

        Example:
            During chapter 12's graph projection, ``marker.write(graph)`` stages the checkpoint/Workspace evidence in the same transaction as extracted graph changes; it does not commit that transaction itself."""

        graph.mark_commit(
            idempotency_key=self.idempotency_key,
            run_id=self.run_id,
            chapter_id=self.chapter_id,
            novel_id=self.novel_id,
            primary_world_id=self.primary_world_id,
            active_world_ids=self.active_world_ids,
            workspace_base=self.workspace_base,
            workspace_commit=self.workspace_commit,
            change_digest=self.change_digest,
        )


class RepairPhase(str, Enum):
    """Name the durable phases of a Memory Repair saga.

    Attributes:
        PREPARED: The repair is validated and ready for its graph write.
        FINALIZING: The graph marker and Workspace checkpoint are being committed.
        FINALIZED: The graph and Workspace repair is complete.

    Example:
        ``RepairPhase.PREPARED.value`` is ``"PREPARED"``.
    """

    PREPARED = "PREPARED"
    FINALIZING = "FINALIZING"
    FINALIZED = "FINALIZED"


class ChapterTransitionPolicy:
    """Validate legal Chapter saga progression, recovery rewinds, and failure exits.

    Attributes:
        _FORWARD: Mapping from serialized current phase to allowed next ChapterPhase values.

    Example:
        ``ChapterTransitionPolicy.require("PREPARED", ChapterPhase.DRAFTED)`` accepts the
        edge; a transition from FINALIZED back to TEXT_COMMITTED raises
        ``InvalidSagaTransition``.
    """

    _FORWARD: Mapping[str, frozenset[ChapterPhase]] = MappingProxyType(
        {
            "": frozenset({ChapterPhase.PREPARED}),
            ChapterPhase.PREPARED.value: frozenset({ChapterPhase.DRAFTED}),
            ChapterPhase.DRAFTED.value: frozenset({ChapterPhase.QUALITY_PASSED}),
            ChapterPhase.QUALITY_PASSED.value: frozenset(
                {ChapterPhase.PAUSED, ChapterPhase.USER_APPROVED}
            ),
            ChapterPhase.PAUSED.value: frozenset({ChapterPhase.USER_APPROVED}),
            ChapterPhase.USER_APPROVED.value: frozenset(
                {ChapterPhase.CHECKPOINTED, ChapterPhase.FAILED}
            ),
            ChapterPhase.CHECKPOINTED.value: frozenset(
                {ChapterPhase.TEXT_COMMITTED, ChapterPhase.USER_APPROVED, ChapterPhase.FAILED}
            ),
            ChapterPhase.TEXT_COMMITTED.value: frozenset(
                {ChapterPhase.GRAPH_PROJECTED, ChapterPhase.USER_APPROVED, ChapterPhase.FAILED}
            ),
            ChapterPhase.GRAPH_PROJECTED.value: frozenset(
                {ChapterPhase.WORKSPACE_DERIVED, ChapterPhase.USER_APPROVED, ChapterPhase.FAILED}
            ),
            ChapterPhase.WORKSPACE_DERIVED.value: frozenset(
                {ChapterPhase.VERIFIED, ChapterPhase.USER_APPROVED, ChapterPhase.FAILED}
            ),
            ChapterPhase.VERIFIED.value: frozenset(
                {ChapterPhase.FINALIZING, ChapterPhase.USER_APPROVED, ChapterPhase.FAILED}
            ),
            ChapterPhase.FINALIZING.value: frozenset(
                {ChapterPhase.FINALIZED, ChapterPhase.FAILED}
            ),
            ChapterPhase.FAILED.value: frozenset({ChapterPhase.USER_APPROVED}),
            ChapterPhase.FINALIZED.value: frozenset(),
        }
    )

    @classmethod
    def require(cls, current: str, target: ChapterPhase) -> None:
        """Require one legal Chapter transition before journal mutation.

        Args:
            current: Current serialized phase, or ``""`` for a new saga; e.g.
            ``"PREPARED"``.
            target: Requested ChapterPhase; e.g. ``ChapterPhase.DRAFTED``.

        Returns:
            None when the transition is legal.

        Raises:
            InvalidSagaTransition: If the requested edge is not legal.

        Example:
            ``ChapterTransitionPolicy.require("PREPARED", ChapterPhase.DRAFTED)``."""

        allowed = cls._FORWARD.get(current)
        if allowed is None or target not in allowed:
            raise InvalidSagaTransition(
                f"illegal chapter transition: {current or '<new>'} -> {target.value}"
            )


class RepairTransitionPolicy:
    """Validate Memory Repair journal progression and permitted replay rewinds.

    Attributes:
        _FORWARD: Mapping from serialized current phase to allowed next RepairPhase values.

    Example:
        ``RepairTransitionPolicy.require("PREPARED", RepairPhase.FINALIZING)`` permits a
        prepared single-writer repair to enter the graph-commit window; an undeclared
        edge raises ``InvalidSagaTransition``.
    """

    _FORWARD: Mapping[str, frozenset[RepairPhase]] = MappingProxyType(
        {
            "": frozenset({RepairPhase.PREPARED}),
            RepairPhase.PREPARED.value: frozenset(
                {RepairPhase.PREPARED, RepairPhase.FINALIZING}
            ),
            RepairPhase.FINALIZING.value: frozenset(
                {RepairPhase.PREPARED, RepairPhase.FINALIZED}
            ),
            RepairPhase.FINALIZED.value: frozenset(),
        }
    )

    @classmethod
    def require(cls, current: str, target: RepairPhase) -> None:
        """Require one legal Repair transition before journal mutation.

        Args:
            current: Current serialized journal phase, or ``""``; e.g. ``"PREPARED"``.
            target: Requested RepairPhase; e.g. ``RepairPhase.FINALIZING``.

        Returns:
            None when the transition is legal.

        Raises:
            InvalidSagaTransition: If the requested edge is not legal.

        Example:
            ``RepairTransitionPolicy.require("PREPARED", RepairPhase.FINALIZING)``."""

        allowed = cls._FORWARD.get(current)
        if allowed is None or target not in allowed:
            raise InvalidSagaTransition(
                f"illegal repair transition: {current or '<new>'} -> {target.value}"
            )


__all__ = [
    "ChapterResumeAction",
    "ChapterResumePolicy",
    "ChapterTransitionPolicy",
    "GraphCommitMarker",
    "InvalidSagaTransition",
    "RepairPhase",
    "RepairTransitionPolicy",
]
