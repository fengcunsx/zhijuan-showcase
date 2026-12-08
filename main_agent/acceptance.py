"""Digest-bound task acceptance contracts for the sequential MainAgent runtime."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping


def canonical_json(value: Any) -> str:
    """Encode a value as deterministic compact JSON text.

    Args:
        value: JSON-compatible value to encode; mapping keys are sorted, and unsupported objects use ``str`` as the fallback encoder. For example, a chapter candidate mapping with keys ``result`` and ``artifact_ids`` is serialized deterministically.

    Returns:
        Deterministic compact JSON text with sorted keys; ``{"a": 1, "b": 2}`` becomes ``"{\"a\":1,\"b\":2}"``.

        UTF-8-ready JSON string with no insignificant spaces; e.g.
        ``'{"a":1,"b":2}'``.

    Example:
        ``canonical_json({"b": 2, "a": 1})``
    """
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def content_digest(value: Any) -> str:
    """Compute the SHA-256 digest of a value's canonical JSON representation.

    Args:
        value: Value accepted by ``canonical_json``; a task identity example is ``{"task_id": "task-chapter-12", "attempt": 2}``.

    Returns:
        Deterministic compact JSON text with sorted keys; ``{"a": 1, "b": 2}`` becomes ``"{\"a\":1,\"b\":2}"``.

        Lowercase 64-character hexadecimal SHA-256 digest string.

    Example:
        ``digest = content_digest(candidate_payload)``
    """
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AcceptanceSpec:
    """Immutable completion contract shown to the worker and enforced by the host.

    Attributes:
        schema_version: Acceptance-spec wire schema version; current supported value is ``1``.
        required_outputs: Result keys or artifact IDs that must be present, such as ``("chapter_summary",)``.
        required_checks: Deterministic host checks, each with a ``check_id`` and optional ``mandatory`` flag; for example ``({"check_id": "chapter-evidence", "mandatory": True},)``.
        semantic_criteria: Reviewer criteria for the result, such as ``("Each name correction cites the chapter sentence.",)``.
        forbidden_changes: Changes the Task must not make, such as ``("Do not merge two character identities without evidence.",)``.
        user_approval_required: ``bool`` Shape: ``bool``; example value shape: ``True``.
        max_attempts: ``int`` Shape: ``int``; example value shape: ``1``.
        max_revisions: ``int`` Shape: ``int``; example value shape: ``1``.
        failure_policy: Action after acceptance failure; supported values are ``"pause"``, ``"fail"``, and ``"escalate"``.

    Example:
        A chapter-writing Task can require ``("chapter_text",)`` and the mandatory check ``({"check_id": "chapter-evidence", "mandatory": True},)``; set ``user_approval_required=True`` when the candidate needs a human gate.

    Args:
        schema_version: Supported wire schema version, currently ``1``.
        required_outputs: Result keys or artifact IDs that must be present, such as ``("chapter_text",)``.
        required_checks: Named deterministic host checks, for example ``({"check_id": "chapter-evidence", "mandatory": True},)``.
        semantic_criteria: Reviewer criteria that describe acceptable chapter content and evidence.
        forbidden_changes: Changes that invalidate the candidate, such as an unsupported entity merge.
        user_approval_required: ``bool``; for example: ``user_approval_required=True``.
        max_attempts: ``int``; for example: ``max_attempts=1``.
        max_revisions: ``int``; for example: ``max_revisions=1``.
        failure_policy: Supported acceptance-failure action: ``"pause"``, ``"fail"``, or ``"escalate"``.
    """

    schema_version: int = 1
    required_outputs: tuple[str, ...] = ()
    required_checks: tuple[Mapping[str, Any], ...] = ()
    semantic_criteria: tuple[str, ...] = ()
    forbidden_changes: tuple[str, ...] = ()
    user_approval_required: bool = False
    max_attempts: int = 3
    max_revisions: int = 2
    failure_policy: str = "pause"

    def __post_init__(self) -> None:
        """Validate the acceptance limits and freeze normalized check values.

Args:
    self: Acceptance policy record; check entries may be IDs or mappings.

Returns:
    ``None`` after validating the acceptance limits and normalizing check definitions.

Raises:
    ValueError: If schema version, attempt/revision limits, or failure
    policy is unsupported.

Example:
    ``AcceptanceSpec(required_checks=("lint",), max_attempts=3)``"""
        if self.schema_version != 1:
            raise ValueError("unsupported AcceptanceSpec schema version")
        if self.max_attempts <= 0 or self.max_revisions < 0:
            raise ValueError("invalid acceptance attempt/revision limits")
        if self.failure_policy not in {"pause", "fail", "escalate"}:
            raise ValueError("invalid acceptance failure policy")
        object.__setattr__(self, "required_outputs", tuple(self.required_outputs))
        normalized_checks = tuple(
            {"check_id": item, "mandatory": True}
            if isinstance(item, str)
            else dict(item)
            for item in self.required_checks
        )
        object.__setattr__(self, "required_checks", tuple(MappingProxyType(item) for item in normalized_checks))
        object.__setattr__(self, "semantic_criteria", tuple(self.semantic_criteria))
        object.__setattr__(self, "forbidden_changes", tuple(self.forbidden_changes))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any] | None) -> "AcceptanceSpec":
        """Parse an optional serialized acceptance policy mapping.

        Args:
            value: Serialized policy mapping, such as ``{"required_outputs": ["chapter_summary"], "max_attempts": 3}``, or ``None`` to use defaults.

        Returns:
            Validated immutable ``AcceptanceSpec`` with tuple fields normalized and check mappings frozen.

            Validated immutable ``AcceptanceSpec`` instance.

        Example:
            ``spec = AcceptanceSpec.from_dict(payload)``
        """
        return cls(**dict(value or {}))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the acceptance policy to its JSON-compatible wire shape.

        Returns:
            JSON-compatible report mapping containing the task and binding digests, ordered check results, gate flag, and classification.

            For a default policy, the mapping includes schema version ``1``, empty output/check lists, and failure policy ``"pause"``.

        Example:
            ``payload = spec.to_dict()``
        """
        return {
            "schema_version": self.schema_version,
            "required_outputs": list(self.required_outputs),
            "required_checks": [dict(item) for item in self.required_checks],
            "semantic_criteria": list(self.semantic_criteria),
            "forbidden_changes": list(self.forbidden_changes),
            "user_approval_required": self.user_approval_required,
            "max_attempts": self.max_attempts,
            "max_revisions": self.max_revisions,
            "failure_policy": self.failure_policy,
        }

    @property
    def digest(self) -> str:
        """Return the canonical digest of this specification's serialized form.

        Returns:
            Lowercase 64-character hexadecimal SHA-256 digest of this policy's serialized form.

        Example:
            ``spec_hash = spec.digest``
        """
        return content_digest(self.to_dict())


@dataclass(frozen=True)
class CandidateEnvelope:
    """Immutable worker proposal bound to a task and acceptance specification.

        ``result`` and ``self_assessment`` are object-shaped mappings; artifact IDs,
        claimed checks, and remaining risks are ordered sequences normalized to tuples.

    Example:
        A worker finishing the chapter-review Task returns ``CandidateEnvelope("task-chapter-review-12", brief.digest, spec.digest, {"findings": [{"claim": "Name spelling differs", "evidence": "林婉推开了门。"}]})``; the host later checks that both digests still match.

    Attributes:
        task_id: Task identity reviewed by the host, such as ``"task-chapter-review-12"``.
        task_brief_digest: Digest of the exact host-generated TaskBrief this worker received.
        acceptance_spec_digest: Digest of the reviewed acceptance specification.
        result: Worker proposal mapping, such as ``{"findings": [{"claim": "Name spelling differs", "evidence": "林婉推开了门。"}]}``.
        artifact_ids: IDs of saved artifacts referenced by the proposal; empty if the candidate only returns inline findings.
        claimed_checks: Checks the worker claims to have completed; the host does not trust these in place of harness checks.
        self_assessment: Worker-reported coverage metadata, kept separate from the host decision.
        remaining_risks: Outstanding concrete concerns, such as ``("The final paragraph still needs review.",)``.

    Args:
        task_id: Host-issued Task ID that was reviewed.
        task_brief_digest: Digest of the exact TaskBrief used for this run.
        acceptance_spec_digest: Digest of the exact reviewed spec.
        result: Proposal mapping, such as a findings list whose entries include the claim and chapter evidence.
        artifact_ids: IDs of saved artifacts used as candidate outputs.
        claimed_checks: Worker-reported check claims, not authoritative harness results.
        self_assessment: Worker-reported coverage metadata.
        remaining_risks: Unresolved risks retained with the reviewer decision.
    """
    task_id: str
    task_brief_digest: str
    acceptance_spec_digest: str
    result: Mapping[str, Any]
    artifact_ids: tuple[str, ...] = ()
    claimed_checks: tuple[Mapping[str, Any], ...] = ()
    self_assessment: Mapping[str, Any] = field(default_factory=dict)
    remaining_risks: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Require candidate identity and freeze nested mapping/sequence fields.

        Args:
            self: Candidate data containing task, brief/spec digests, result
            mapping, and optional artifact/check/risk sequences.

        Returns:
            ``None`` after validating candidate identity and freezing the result mapping and optional sequences.

        Raises:
            ValueError: If task ID or either binding digest is empty.

        Example:
            ``CandidateEnvelope("t1", "brief-hash", "spec-hash", {"answer": "ok"})``
        """

        if not self.task_id or not self.task_brief_digest or not self.acceptance_spec_digest:
            raise ValueError("candidate identity is incomplete")
        object.__setattr__(self, "result", MappingProxyType(dict(self.result)))
        object.__setattr__(self, "artifact_ids", tuple(self.artifact_ids))
        object.__setattr__(self, "claimed_checks", tuple(MappingProxyType(dict(item)) for item in self.claimed_checks))
        object.__setattr__(self, "self_assessment", MappingProxyType(dict(self.self_assessment)))
        object.__setattr__(self, "remaining_risks", tuple(self.remaining_risks))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the candidate envelope into JSON-compatible primitives.

        Returns:
            JSON-compatible report mapping containing the task and binding digests, ordered check results, gate flag, and classification.

            Mapping with task and digest IDs, result object, artifact/check lists,
            self-assessment object, and risk list; e.g.
            For an inline chapter finding, ``result`` is the findings mapping and ``artifact_ids`` is an empty list when no artifact was saved.

        Example:
            ``payload = candidate.to_dict()``
        """
        return {
            "task_id": self.task_id,
            "task_brief_digest": self.task_brief_digest,
            "acceptance_spec_digest": self.acceptance_spec_digest,
            "result": dict(self.result),
            "artifact_ids": list(self.artifact_ids),
            "claimed_checks": [dict(item) for item in self.claimed_checks],
            "self_assessment": dict(self.self_assessment),
            "remaining_risks": list(self.remaining_risks),
        }

    @property
    def digest(self) -> str:
        """Return the canonical digest of the complete serialized candidate.

        Returns:
            Lowercase 64-character hexadecimal SHA-256 digest of this policy's serialized form.

        Example:
            ``candidate_hash = candidate.digest``
        """
        return content_digest(self.to_dict())


@dataclass(frozen=True)
class AcceptanceReport:
    """Immutable deterministic-check results for one candidate and spec.

        Each check is a mapping with at least ``check_id``, ``mandatory``, and
        ``passed``; ``mandatory_passed`` is the aggregate gate result.

    Example:
        When a chapter candidate contains the required ``chapter_summary`` output and every mandatory check passes, the report stores the check rows and ``mandatory_passed=True``.

    Attributes:
        task_id: Task identity reviewed by the host, such as ``"task-chapter-review-12"``.
        acceptance_spec_digest: Digest of the reviewed acceptance specification.
        candidate_digest: Digest of the exact worker proposal under review.
        checks: Ordered check results with ``check_id``, ``mandatory``, and ``passed`` fields, plus optional details.
        mandatory_passed: ``bool`` Shape: ``bool``; example value shape: ``True``.
        classification: Empty when mandatory checks pass, otherwise the harness failure classification such as ``"repeated_check_failure"``.

    Args:
        task_id: Host-issued Task ID that was reviewed.
        acceptance_spec_digest: Digest of the exact reviewed spec.
        candidate_digest: Digest of the exact candidate under review.
        checks: Ordered deterministic check records, each carrying its identifier and pass/fail result.
        mandatory_passed: ``bool``; for example: ``mandatory_passed=True``.
        classification: Empty for a passing report or the failure classification assigned by the harness.
    """
    task_id: str
    acceptance_spec_digest: str
    candidate_digest: str
    checks: tuple[Mapping[str, Any], ...]
    mandatory_passed: bool
    classification: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report with check mappings represented as dictionaries.

        Returns:
            JSON-compatible report mapping containing the task and binding digests, ordered check results, gate flag, and classification.

            JSON-compatible mapping containing task/spec/candidate digests, ordered checks, ``mandatory_passed``, and classification.

        Example:
            ``report_payload = report.to_dict()``
        """
        return {
            "task_id": self.task_id,
            "acceptance_spec_digest": self.acceptance_spec_digest,
            "candidate_digest": self.candidate_digest,
            "checks": [dict(item) for item in self.checks],
            "mandatory_passed": self.mandatory_passed,
            "classification": self.classification,
        }

    @property
    def digest(self) -> str:
        """Return the canonical digest of this report's serialized form.

        Returns:
            Lowercase 64-character hexadecimal SHA-256 digest of this policy's serialized form.

        Example:
            ``report_hash = report.digest``
        """
        return content_digest(self.to_dict())


@dataclass(frozen=True)
class AcceptanceVerdict:
    """Reviewer decision bound to exact candidate, spec, and harness report digests.

        ``decision`` is one of ``accept``, ``needs_revision``, ``reject``, or
        ``escalate``; remaining risks are retained as an ordered tuple of strings.

    Example:
        A reviewer may return ``"accept"`` only after the candidate, spec, and harness-report digests match the current chapter Task; a stale digest is rejected before persistence.

    Attributes:
        task_id: Task identity reviewed by the host, such as ``"task-chapter-review-12"``.
        acceptance_spec_digest: Digest of the reviewed acceptance specification.
        candidate_digest: Digest of the exact worker proposal under review.
        harness_report_digest: Digest of deterministic host-check results for that candidate.
        decision: Reviewer outcome: ``"accept"``, ``"needs_revision"``, ``"reject"``, or ``"escalate"``.
        reason: Explanation bound to the decision, such as ``"All required chapter evidence checks passed."``.
        remaining_risks: Outstanding concrete concerns, such as ``("The final paragraph still needs review.",)``.

    Args:
        task_id: Host-issued Task ID that was reviewed.
        acceptance_spec_digest: Digest of the exact reviewed spec.
        candidate_digest: Digest of the exact candidate under review.
        harness_report_digest: Digest of the deterministic harness report.
        decision: One of the supported reviewer outcomes.
        reason: Concrete explanation for the reviewer outcome.
        remaining_risks: Unresolved risks retained with the reviewer decision.
    """
    task_id: str
    acceptance_spec_digest: str
    candidate_digest: str
    harness_report_digest: str
    decision: str
    reason: str
    remaining_risks: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate verdict identity and supported decision value.

        Args:
            self: Verdict with task/spec/candidate/report identifiers and decision.

        Returns:
            ``None`` after validating the verdict decision and required identity fields.

        Raises:
            ValueError: If decision is unsupported or any required identity value
            is empty.

        Example:
            ``AcceptanceVerdict("t1", "s", "c", "r", "accept", "passed")``
        """

        if self.decision not in {"accept", "needs_revision", "reject", "escalate"}:
            raise ValueError("invalid acceptance verdict")
        if not all((self.task_id, self.acceptance_spec_digest, self.candidate_digest, self.harness_report_digest)):
            raise ValueError("acceptance verdict identity is incomplete")


class AcceptanceHarness:
    """Run deterministic checks without trusting a worker's self-assessment.

    Args:
        checks: Optional mapping from required check IDs to host-owned functions that receive the candidate and check definition; ``None`` installs no extra handlers.

    Example:
        The host creates ``AcceptanceHarness({"chapter-evidence": verify_chapter_evidence})`` so the named deterministic check is run against each candidate.
    """

    def __init__(self, checks: Mapping[str, Callable[[CandidateEnvelope, Mapping[str, Any]], Any]] | None = None):
        """Build a deterministic harness with named check handlers.

        Args:
            checks: Optional mapping from check IDs to host functions accepting ``(CandidateEnvelope, check_definition_mapping)``, such as ``{"chapter-evidence": verify_chapter_evidence}``.

        Returns:
            ``None`` after copying the supplied check handlers into ``self.checks``.

        Example:
            ``harness = AcceptanceHarness({"lint": lint_candidate})``
        """

        self.checks = dict(checks or {})

    def verify(
        self,
        spec: AcceptanceSpec,
        candidate: CandidateEnvelope,
        *,
        artifacts: Mapping[str, Any] | None = None,
        current_input_revision: str | None = None,
        expected_input_revision: str | None = None,
    ) -> AcceptanceReport:
        """Run mandatory identity/output/artifact checks and configured checks.

        Args:
            spec: Immutable contract defining the outputs and deterministic checks required for the delegated chapter Task.
            candidate: Worker proposal bound to this Task and acceptance-spec digest.
            artifacts: Optional mapping of known artifact IDs to metadata/payload; Shape: ``Mapping[str, Any] | None``; example: ``artifacts=None``.
            For example, ``{"artifact-chapter-summary-12": {"path": "artifacts/ch12-summary.md", "revision": "rev-12"}}``.
            current_input_revision: Current revision string of the task read set, Shape: ``str | None``; example: ``current_input_revision=None``.
            when revision comparison is required.
            expected_input_revision: Revision string captured when work began; Shape: ``str | None``; example: ``expected_input_revision=None``.
            comparison is skipped when this is ``None``.

        Returns:
            ``AcceptanceReport`` with one result per identity/output/artifact/revision/required check and ``mandatory_passed`` set from the mandatory rows.

            ``AcceptanceReport`` containing ordered check mappings and a
            ``mandatory_passed`` boolean. Example check shape:
            ``{"check_id": "output:summary.md", "mandatory": true, "passed": true}``.

        Example:
            ``report = harness.verify(spec, candidate, artifacts=known_artifacts)``
        """
        results: list[dict[str, Any]] = []
        results.append({
            "check_id": "candidate_identity",
            "mandatory": True,
            "passed": (
                candidate.task_id != ""
                and candidate.acceptance_spec_digest == spec.digest
            ),
        })
        outputs = set(candidate.result)
        for name in spec.required_outputs:
            passed = name in outputs or name in candidate.artifact_ids
            results.append({"check_id": f"output:{name}", "mandatory": True, "passed": passed})
        known_artifacts = artifacts or {}
        for artifact_id in candidate.artifact_ids:
            passed = artifact_id in known_artifacts
            results.append({"check_id": f"artifact:{artifact_id}", "mandatory": True, "passed": passed})
        if expected_input_revision is not None:
            results.append({
                "check_id": "input_revision",
                "mandatory": True,
                "passed": current_input_revision == expected_input_revision,
            })
        for definition in spec.required_checks:
            check_id = str(definition.get("check_id", ""))
            mandatory = bool(definition.get("mandatory", True))
            handler = self.checks.get(check_id)
            if not check_id or handler is None:
                passed, details = False, {"error": "check_unavailable"}
            else:
                try:
                    value = handler(candidate, definition)
                    if isinstance(value, Mapping):
                        passed = bool(value.get("passed"))
                        details = dict(value)
                    else:
                        passed, details = bool(value), {}
                except Exception as exc:
                    passed, details = False, {"error": type(exc).__name__}
            results.append({"check_id": check_id, "mandatory": mandatory, "passed": passed, **details})
        mandatory_passed = all(item["passed"] for item in results if item["mandatory"])
        classification = "" if mandatory_passed else "repeated_check_failure"
        return AcceptanceReport(
            task_id=candidate.task_id,
            acceptance_spec_digest=spec.digest,
            candidate_digest=candidate.digest,
            checks=tuple(results),
            mandatory_passed=mandatory_passed,
            classification=classification,
        )


def validate_verdict(
    spec: AcceptanceSpec,
    candidate: CandidateEnvelope,
    report: AcceptanceReport,
    verdict: AcceptanceVerdict,
) -> None:
    """Ensure a verdict targets the exact current candidate and report.

Args:
    spec: Acceptance specification used for this reviewer decision.
    candidate: Candidate envelope currently under review.
    report: Harness report produced for the same candidate and specification.
    verdict: Reviewer decision whose task, spec, candidate, and report identities must match the supplied values.

Returns:
    ``None`` when verdict identity and mandatory-check validation succeed; failures raise ``ValueError``.

Raises:
    ValueError: If verdict identity is stale or it accepts a report with a
    failed mandatory check.

Example:
    ``validate_verdict(spec, candidate, report, verdict)``"""
    expected = (candidate.task_id, spec.digest, candidate.digest, report.digest)
    actual = (
        verdict.task_id,
        verdict.acceptance_spec_digest,
        verdict.candidate_digest,
        verdict.harness_report_digest,
    )
    if actual != expected:
        raise ValueError("stale acceptance verdict identity")
    if verdict.decision == "accept" and not report.mandatory_passed:
        raise ValueError("mandatory harness checks cannot be overridden")
