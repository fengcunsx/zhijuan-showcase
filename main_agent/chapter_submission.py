"""Chapter-specific submission validation and persisted evidence projection."""

from typing import Any, Mapping

from agent.subagents.models import TaskBrief
from agent.subagents.output_policy import HARD_CHECK_REJECTION_LIMIT, SubmissionAssessment
from main_agent.acceptance import CandidateEnvelope, content_digest
from main_agent.chapter_draft import hard_check


class ChapterSubmissionGate:
    """Evaluate prose before accepting a submission.

    Args:
        definition: Host chapter number and length-bound check definition.

    Returns:
        A gate bound to a copy of that definition.

    Raises:
        TypeError: Definition cannot be copied as a mapping.

    Transactions:
        Construction and assessment are pure; the caller owns journal commits.
    """

    def __init__(self, definition: Mapping[str, Any]):
        """Copy trusted policy; no transaction or external resource is opened."""
        self.definition = dict(definition)

    def assess(self, payload: Mapping[str, Any]) -> SubmissionAssessment:
        """Return deterministic evidence bound to both payload and host bounds.

        No effects occur here. The collector and runner own recording the result
        and correction count together, before the next model call or completion.

        Args:
            payload: Actual submitted chapter fields, including prose.

        Returns:
            Committability plus hard findings and content/policy digests.

        Raises:
            KeyError: Required host chapter/length configuration is missing.
            ValueError: Host length configuration cannot be interpreted.

        Transactions:
            Pure computation. Collector/runner own atomic evidence persistence.
        """
        candidate = CandidateEnvelope("submission", "submission", "submission", {"payload": payload})
        evidence = hard_check(candidate, self.definition)
        evidence.update(payload_digest=content_digest(dict(payload)), definition_digest=content_digest(self.definition))
        committable = all(isinstance(payload.get(key), str) and payload[key].strip()
                          for key in ("text", "title", "summary", "next_plan"))
        return SubmissionAssessment(bool(committable), evidence)


def chapter_submission_gate(brief: TaskBrief) -> ChapterSubmissionGate | None:
    """Select the immutable chapter check without I/O.

    Args:
        brief: Host-generated immutable delegation input.

    Returns:
        A chapter gate, or None for a non-chapter brief.

    Raises:
        TypeError: Persisted check definitions are not mappings.

    Transactions:
        Caller owns storage; selection never opens or modifies a transaction.
    """
    definition = next((check for check in brief.acceptance_spec.get("required_checks", ())
                       if check.get("check_id") == "chapter.draft.hard"), None)
    return ChapterSubmissionGate(definition) if definition else None


def submitted_hard_check(candidate: CandidateEnvelope, definition: Mapping[str, Any]) -> dict[str, Any]:
    """Project collector evidence without running hard checks again.

    Missing/mismatched evidence fails closed. Review override opens only the
    review gate; hard_passed and findings retain the actual failed check result.
    This field is written by the host collector and is absent from tool input.

    Args:
        candidate: Exact persisted proposal containing collector-owned evidence.
        definition: Host acceptance definition to bind the evidence to.

    Returns:
        Review eligibility, original hard_passed, and findings. Missing or stale
        evidence is a failed check; no semantic approval is inferred.

    Raises:
        TypeError: Persisted evidence is not a mapping.

    Transactions:
        Read-only projection over supplied values. Acceptance owns persistence.
    """
    evidence = dict(candidate.result.get("host_checks") or {})
    if (evidence.get("payload_digest") != content_digest(candidate.result.get("payload", {}))
            or evidence.get("definition_digest") != content_digest(dict(definition))):
        return {"passed": False, "findings": ["Host submission evidence is missing or stale; inspect the executor result instead of repeating task.verify."]}
    hard_passed = evidence.get("passed") is True
    override = evidence.get("review_override") is True and evidence.get("rejections") == HARD_CHECK_REJECTION_LIMIT
    return {**evidence, "passed": hard_passed or override, "hard_passed": hard_passed}
