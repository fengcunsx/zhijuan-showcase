"""Scope validation and deterministic routing for memory promotion."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Any

from main_agent.memory_models import (
    CandidateAction,
    CandidateModality,
    MemoryCandidate,
    MemoryScope,
    PromotionRequest,
    PromotionResult,
)
from workspace.memory_doc_store import ProjectMemoryEntry


def _canonical(value: Any) -> str:
    """Encode a payload as stable compact JSON for promotion digest binding.

    Mappings have sorted keys, Unicode remains literal, and separators omit spaces. Values the JSON encoder cannot serialize are represented with ``str``.

    Args:
        value: Promotion or candidate data to bind; for a chapter-memory promotion, ``{"content": "第12章发现旧宅钥匙", "chapter_id": "ch.00012"}`` is a JSON-compatible payload.

    Returns:
        Canonical JSON ``str``; the sample mapping becomes ``'{"chapter_id":"ch.00012","content":"第12章发现旧宅钥匙"}'``.

    Example:
        Reordering the fields in that mapping does not change ``_canonical(value)`` and therefore does not change the approval digest.
    """
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def promotion_digest(payload: Any) -> str:
    """Compute the SHA-256 identity of canonicalized promotion content.

    Args:
        payload: Payload whose exact content is reviewed; for a project-memory preference, ``{"content": "默认使用中文回复。"}``.

    Returns:
        Lowercase 64-character hexadecimal SHA-256 digest of the UTF-8 bytes of ``_canonical(payload)``.

    Example:
        ``promotion_digest({"content": "默认使用中文回复。"})`` is the ``subject_digest`` stored with that preference request; changing one character produces a different digest.
    """
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


_ROUTES = {
    "preference": "workspace.memory",
    "decision": "workspace.memory",
    "open_thread": "workspace.memory",
    "reference": "workspace.memory",
    "settings": "workspace.settings",
    "outline": "workspace.outline",
    "next_plan": "workspace.next_plan",
    "storyline": "workspace.storyline",
    "story_fact": "memory_edit",
    "chapter": "chapter_orchestrator",
}
_TRANSIENT = frozenset({"temporary_reasoning", "tool_log", "search_output"})


class MemoryCandidatePolicy:
    """Classify extracted memory candidates before host review or owner routing.

    This policy only labels candidates; it never writes memory or grants authority.

    Example:
        ``MemoryCandidatePolicy.assess(candidate) == "review_required"`` for a tentative chapter inference, so it cannot be auto-promoted as an explicit fact.
    """

    @staticmethod
    def assess(candidate: MemoryCandidate) -> str:
        """Classify candidate provenance, certainty, action, and target kind for promotion.

        Args:
            candidate: Candidate parsed from one source reference; for example, a user-stated chapter constraint uses ``REMEMBER_PROJECT``, kind ``"preference"``, and modality ``EXPLICIT``.

        Returns:
            One of ``"ignored"``, ``"rejected_assistant_only"``, ``"review_required"``, ``"invalid_route"``, or ``"eligible"``. The example user preference is ``"eligible"``; assistant-authored content is rejected, while tentative/inferred content requires review.

        Example:
            A ``MemoryCandidate`` for user text ``"本书不写后宫"`` with action ``REMEMBER_PROJECT``, kind ``"preference"``, and modality ``EXPLICIT`` returns ``"eligible"``; the same fact with ``TENTATIVE`` modality returns ``"review_required"``.
        """
        if candidate.action == CandidateAction.IGNORE:
            return "ignored"
        if candidate.source.source_role == "assistant":
            return "rejected_assistant_only"
        if candidate.modality in {CandidateModality.INFERRED, CandidateModality.TENTATIVE}:
            return "review_required"
        allowed = {
            CandidateAction.REMEMBER_PROJECT: {"preference", "decision", "open_thread", "reference"},
            CandidateAction.ROUTE_WORKSPACE: {"settings", "outline", "next_plan", "storyline"},
            CandidateAction.PROPOSE_GRAPH_EDIT: {"story_fact"},
        }
        if candidate.kind not in allowed.get(candidate.action, set()):
            return "invalid_route"
        return "eligible"


class MemoryBridge:
    """Enforce one bound memory scope and route durable writes to their owning subsystem.

    The bridge deliberately has no aggregate recall API. Project-memory reads and revision-checked updates go through the bound project-memory owner; graph facts, Workspace settings, outlines, chapter writes, and other domain targets are returned as routes for their owning services.

    Args:
        project_memory: Owner implementing ``read_index``, ``read_topic``, ``forget_entry``, and ``upsert_entry`` for the current novel's project-memory document.
        bound_scope: Maximum ``MemoryScope`` authorized for this bridge; every read and promotion request must be contained by it.

    Example:
        In the memory-bridge flow, ``MemoryBridge(workspace.memory, bound_scope=scope)`` permits bounded reads and revision-checked preference promotion without exposing an aggregate ``recall`` method.
    """

    def __init__(self, project_memory, *, bound_scope: MemoryScope):
        """Bind project-memory operations to a single maximum authorization scope.

        Args:
            project_memory: Workspace memory owner providing bounded index/topic reads, revision-checked forget, and entry upsert.
            bound_scope: Maximum allowed ``MemoryScope``; for the single-world novel, it can bind principal/project/workspace ``u1/p1/w1`` to novel ``n1`` and world ``W0``.

        Returns:
            ``None``; the bridge retains these references for all later scope checks and owner-routed operations.

        Example:
            ``bridge = MemoryBridge(workspace.memory, bound_scope=scope)`` binds promotion operations to the same novel workspace that owns its memory document.
        """
        self.project_memory = project_memory
        self.bound_scope = bound_scope

    def _require_scope(self, scope: MemoryScope) -> None:
        """Reject a requested scope that is not contained in the bridge's bound scope.

        Args:
            scope: Scope requested by the current memory read or promotion, including the same principal, project, workspace, and any constrained novel/world/Task identity.

        Returns:
            ``None`` when ``bound_scope.allows(scope)`` is true.

        Raises:
            PermissionError: The request changes a bound identity or asks for a novel/world/Task outside the authorization scope.

        Example:
            A bridge bound to principal ``u1`` rejects ``_scope(principal_id="u2")`` before calling the project-memory reader.
        """
        if not self.bound_scope.allows(scope):
            raise PermissionError("memory request is outside the bound scope")

    def read_project_memory(self, scope: MemoryScope) -> dict[str, Any]:
        """Read the size-bounded project-memory index after checking the requested scope.

        Args:
            scope: Requested memory scope; it must fit the bridge's bound scope.

        Returns:
            The owner's ``read_index()`` mapping, including ``content``, ``revision``, ``entries``, ``max_lines``, ``max_bytes``, and ``truncated``. The revision is the compare-and-swap token for later project-memory writes.

        Raises:
            PermissionError: The requested scope exceeds the bound scope. The owner may also raise its configured index-limit or storage errors.

        Example:
            ``index = bridge.read_project_memory(scope)`` supplies the bounded memory text and the exact ``index["revision"]`` to use when promoting a new chapter decision.
        """
        self._require_scope(scope)
        return self.project_memory.read_index()

    def read_project_topic(self, scope: MemoryScope, entry_id: str, *, max_chars: int = 20_000) -> dict[str, Any]:
        """Read one long-form project-memory topic after checking the requested scope.

        Args:
            scope: Requested memory scope; it must fit the bridge's bound scope.
            entry_id: Stable project-memory entry ID with a topic file, such as ``"chapter-12-old-key"``.
            max_chars: Returned content limit from 256 through 100,000; defaults to 20,000. Use ``5_000`` when the planner needs only a bounded excerpt of a long clue history.

        Returns:
            Owner mapping containing ``entry_id``, ``kind``, provenance, ``updated_at``, ``canonical_ref``, topic ``path``, returned ``content``, and ``truncated``. Truncation affects only returned text; it does not rewrite the topic file.

        Raises:
            PermissionError: The requested scope exceeds the bound scope.
            ValueError: ``max_chars`` is outside the owner's accepted range.
            KeyError: The entry is absent or has no topic file.

        Example:
            ``topic = bridge.read_project_topic(scope, "chapter-12-old-key", max_chars=5_000)`` fetches only that clue's topic instead of loading every topic into the index.
        """
        self._require_scope(scope)
        return self.project_memory.read_topic(entry_id, max_chars=max_chars)

    def forget_project_entry(self, scope: MemoryScope, entry_id: str, *, expected_revision: str) -> dict[str, Any]:
        """Remove one project-memory entry only against the exact revision reviewed by the caller.

        Args:
            scope: Requested scope; it must fit the bridge's bound scope.
            entry_id: Stable entry ID to forget, such as ``"chapter-12-old-key"``.
            expected_revision: Revision returned by the caller's earlier ``read_project_memory`` snapshot.

        Returns:
            Owner result mapping with the removed ``entry_id``, ``status="forgotten"``, and the new revision.

        Raises:
            PermissionError: The requested scope exceeds the bound scope.
            MemoryRevisionConflict: The document/topic revision changed after the caller read it.
            KeyError: No entry has the supplied ID; the store removes nothing.

        Example:
            After the Workspace foreshadowing registry becomes authoritative for the key clue, ``index = bridge.read_project_memory(scope); bridge.forget_project_entry(scope, "chapter-12-old-key", expected_revision=index["revision"])`` removes the duplicate entry through the owner.
        """
        self._require_scope(scope)
        return self.project_memory.forget_entry(entry_id, expected_revision=expected_revision)

    def preview_promotion(self, request: PromotionRequest) -> PromotionResult:
        """Validate a promotion's scope, content digest, source authority, and owner route without writing.

        Args:
            request: Typed request binding target, payload, scope, source reference, digest, optional revision, and host authorization. A request promoting ``{"content": "默认使用中文回复。"}`` as kind ``"preference"`` must carry ``promotion_digest(payload)``.

        Returns:
            ``PromotionResult``. Decision is ``"rejected"`` for assistant-only/transient content, ``"approval_required"`` for valid content without authorization, or ``"ready"`` for authorized valid content; supported targets include route ``workspace.memory`` for ``preference`` and ``memory_edit`` for ``story_fact``.

        Raises:
            PermissionError: Request scope exceeds the bridge's bound scope.
            ValueError: The digest does not match the payload or ``target_kind`` has no route.

        Example:
            A valid user-sourced ``preference`` request with ``authorized=False`` returns ``decision="approval_required"`` and ``route="workspace.memory"``; the method does not persist it.
        """
        self._require_scope(request.scope)
        if request.subject_digest != promotion_digest(request.payload):
            raise ValueError("promotion subject_digest does not match payload")
        if request.source.source_role == "assistant":
            return PromotionResult(
                request.promotion_id, "rejected", request.target_kind,
                payload={"reason": "assistant-only content is not promotable"},
            )
        if request.target_kind in _TRANSIENT:
            return PromotionResult(
                request.promotion_id, "rejected", request.target_kind,
                payload={"reason": "transient content is not promotable"},
            )
        route = _ROUTES.get(request.target_kind)
        if route is None:
            raise ValueError(f"unsupported promotion target_kind: {request.target_kind}")
        return PromotionResult(
            promotion_id=request.promotion_id,
            decision="ready" if request.authorized else "approval_required",
            target_kind=request.target_kind,
            route=route,
            payload={"key": request.key, **dict(request.payload)},
        )

    def apply_promotion(self, request: PromotionRequest, *, occurred_at: str) -> PromotionResult:
        """Apply a host-authorized promotion through its owning memory subsystem when supported.

        The exact payload digest and scope are revalidated first. A rejected preview is
        returned unchanged; a non-memory owner route returns ``decision="routed"`` for
        the domain service. Only ``workspace.memory`` is written here, using the caller's
        expected revision as a compare-and-swap token.

        Args:
            request: Reviewed promotion request with exact scope, source, payload digest, and ``authorized=True``. A project-memory preference can use key ``"pref-language"`` and payload ``{"content": "默认使用中文回复。"}``.
            occurred_at: Host-supplied durable update timestamp, e.g. ``"2026-10-08T10:30:00+08:00"``.

        Returns:
            ``PromotionResult`` with ``"rejected"`` if preview rejects, ``"routed"`` for another owner's route, or ``"applied"`` after project-memory upsert. Applied results set ``target_id`` to the request key and add the owner's new ``revision`` to payload.

        Raises:
            PermissionError: A valid, non-rejected request lacks exact host-verified authorization, or its scope is outside the bound scope.
            ValueError: Digest/target is invalid, a workspace-memory request lacks ``expected_revision``, or its content (``content`` falling back to ``value``) is blank.
            MemoryRevisionConflict: The stored memory changed since the expected revision was read; the newer document is not overwritten.
            MemoryIndexLimit: The owner refuses an index that would exceed configured storage bounds.

        Example:
            After reading ``index = bridge.read_project_memory(scope)``, an authorized preference request for ``"默认使用中文回复。"`` with ``expected_revision=index["revision"]`` is applied at a host timestamp; the returned result is ``"applied"`` and carries the new revision while preserving the workspace owner's human-authored memory text.
        """
        preview = self.preview_promotion(request)
        if preview.decision == "rejected":
            return preview
        if not request.authorized:
            raise PermissionError("promotion requires exact host-verified user authority")
        if preview.route != "workspace.memory":
            return replace(preview, decision="routed")
        if not request.expected_revision:
            raise ValueError("workspace.memory promotion requires expected_revision")
        content = str(request.payload.get("content", request.payload.get("value", ""))).strip()
        if not content:
            raise ValueError("workspace.memory promotion content is required")
        entry = ProjectMemoryEntry(
            entry_id=request.key,
            kind=request.target_kind,
            content=content,
            source={
                "type": request.source.source_type,
                "id": request.source.source_id,
                "revision": request.source.revision,
                "role": request.source.source_role,
                "session_id": request.source.session_id,
                "turn_id": request.source.turn_id,
                "task_id": request.source.task_id,
            },
            updated_at=occurred_at,
            canonical_ref=request.payload.get("canonical_ref"),
        )
        result = self.project_memory.upsert_entry(entry, expected_revision=request.expected_revision)
        return replace(
            preview, decision="applied", target_id=entry.entry_id,
            payload={**dict(preview.payload), "revision": result["revision"]},
        )


__all__ = ["MemoryBridge", "MemoryCandidatePolicy", "promotion_digest"]
