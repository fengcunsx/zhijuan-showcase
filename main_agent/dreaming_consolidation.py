"""Phase-two project-memory consolidation for the background dreaming run.

This module deliberately stops at the project-memory boundary.  The background
runner may give it phase-one session summaries and a captured Wiki diff, but it
must not receive (or attempt to discover) raw session messages.  The model can
only propose bounded project-memory notes.  A host-owned writer is injected for
the final CAS-protected apply so workspace locking, authorization, journaling,
and the consumed watermark remain outside this model-facing module.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence

from agent.model import ModelGateway


_ALLOWED_KINDS = frozenset({"preference", "decision", "open_thread", "reference"})
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_MAX_ARTIFACTS = 128
_MAX_CANDIDATES = 32
_MAX_REPORT_ITEMS = 64
_MAX_TEXT = 4_000
_MAX_PROMPT_CHARS = 120_000


class ConsolidationPlanError(ValueError):
    """Raised when a model plan cannot satisfy the consolidation contract."""


def _require_safe_id(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError(f"{field_name} must be a short stable identifier")
    return value


def _require_text(value: Any, field_name: str, *, max_length: int = _MAX_TEXT) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be text")
    value = value.strip()
    if not value:
        raise ValueError(f"{field_name} must not be empty")
    if len(value) > max_length:
        raise ValueError(f"{field_name} exceeds {max_length} characters")
    return value


def _unique_ids(values: Sequence[Any], field_name: str) -> tuple[str, ...]:
    result: list[str] = []
    for value in values:
        value = _require_safe_id(value, field_name)
        if value not in result:
            result.append(value)
    return tuple(result)


def _json_safe(value: Any, *, depth: int = 0) -> Any:
    """Return a bounded JSON-compatible projection of host-owned metadata."""

    if depth > 5:
        return "<depth-limited>"
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item, depth=depth + 1)
            for key, item in list(value.items())[:64]
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item, depth=depth + 1) for item in list(value)[:64]]
    return str(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _json_safe(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


@dataclass(frozen=True, slots=True)
class SessionMemoryArtifact:
    """One phase-one summary eligible for project-memory consolidation.

    ``source_ids`` are evidence identifiers emitted by phase one.  They are
    copied into a candidate so a host or later audit can explain why a note was
    proposed without exposing the underlying rollout to this module.
    """

    artifact_id: str
    session_id: str
    revision_from: int
    revision_to: int
    summary: str
    source_ids: tuple[str, ...] = ()
    chapter_id: str | None = None
    world_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "artifact_id", _require_safe_id(self.artifact_id, "artifact_id"))
        object.__setattr__(self, "session_id", _require_safe_id(self.session_id, "session_id"))
        if self.revision_from < 0 or self.revision_to < self.revision_from:
            raise ValueError("session artifact revisions must be ordered")
        object.__setattr__(self, "summary", _require_text(self.summary, "summary"))
        object.__setattr__(self, "source_ids", _unique_ids(self.source_ids, "source_id"))
        object.__setattr__(self, "world_ids", _unique_ids(self.world_ids, "world_id"))
        if self.chapter_id is not None:
            object.__setattr__(self, "chapter_id", _require_safe_id(self.chapter_id, "chapter_id"))

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible evidence metadata, never raw session text."""

        return {
            "artifact_id": self.artifact_id,
            "session_id": self.session_id,
            "revision_from": self.revision_from,
            "revision_to": self.revision_to,
            "summary": self.summary,
            "source_ids": list(self.source_ids),
            "chapter_id": self.chapter_id,
            "world_ids": list(self.world_ids),
        }

@dataclass(frozen=True, slots=True)
class WikiChangeArtifact:
    """One captured, bounded Wiki change supplied by the host."""

    path: str
    change: str
    before_digest: str | None = None
    after_digest: str | None = None
    source_id: str | None = None

    def __post_init__(self) -> None:
        path = self.path.replace("\\", "/").strip()
        if (
            not path
            or path.startswith("/")
            or path.startswith("./")
            or any(part in {"", ".", ".."} for part in path.split("/"))
            or any(ord(char) < 32 for char in path)
        ):
            raise ValueError("Wiki change path must be a normalized relative path")
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "change", _require_text(self.change, "change"))
        for field_name in ("before_digest", "after_digest"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, _require_text(value, field_name, max_length=256))
        if self.source_id is not None:
            object.__setattr__(self, "source_id", _require_safe_id(self.source_id, "source_id"))

    @property
    def evidence_id(self) -> str:
        """Return the stable evidence ID used by model candidates."""

        return self.source_id or f"wiki.{hashlib.sha256(self.path.encode()).hexdigest()[:24]}"

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible diff metadata."""

        return {
            "path": self.path,
            "change": self.change,
            "before_digest": self.before_digest,
            "after_digest": self.after_digest,
            "source_id": self.source_id,
            "evidence_id": self.evidence_id,
        }

@dataclass(frozen=True, slots=True)
class ConsolidationInput:
    """Immutable host snapshot passed to phase-two consolidation."""

    novel_id: str
    workspace_id: str
    memory_index: Mapping[str, Any]
    session_artifacts: tuple[SessionMemoryArtifact, ...] = ()
    wiki_changes: tuple[WikiChangeArtifact, ...] = ()
    now: str = ""
    wiki_paths: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "novel_id", _require_safe_id(self.novel_id, "novel_id"))
        object.__setattr__(self, "workspace_id", _require_safe_id(self.workspace_id, "workspace_id"))
        if not isinstance(self.memory_index, Mapping):
            raise ValueError("memory_index must be a mapping")
        revision = self.memory_index.get("revision")
        if revision is not None and (not isinstance(revision, str) or not revision.strip()):
            raise ValueError("memory_index.revision must be non-empty text")
        if len(self.session_artifacts) > _MAX_ARTIFACTS or len(self.wiki_changes) > _MAX_ARTIFACTS:
            raise ValueError("consolidation input contains too many artifacts")
        artifact_ids = [artifact.artifact_id for artifact in self.session_artifacts]
        if len(set(artifact_ids)) != len(artifact_ids):
            raise ValueError("session artifact IDs must be unique")
        evidence_ids = [change.evidence_id for change in self.wiki_changes]
        if len(set(evidence_ids)) != len(evidence_ids):
            raise ValueError("Wiki evidence IDs must be unique")
        if self.now:
            object.__setattr__(self, "now", _require_text(self.now, "now", max_length=128))

    @property
    def expected_revision(self) -> str:
        """Return the host memory revision used for CAS at apply time."""

        revision = self.memory_index.get("revision")
        return str(revision or "")

    @property
    def evidence_ids(self) -> tuple[str, ...]:
        """Return all phase-one and Wiki evidence IDs in input order."""

        return tuple(
            [source_id for item in self.session_artifacts for source_id in item.source_ids]
            + [change.evidence_id for change in self.wiki_changes]
        )

    def to_prompt_payload(self) -> dict[str, Any]:
        """Return the intentionally bounded model-visible input projection."""

        return {
            "novel_id": self.novel_id,
            "workspace_id": self.workspace_id,
            "now": self.now,
            "memory_index": _json_safe(self.memory_index),
            "session_summaries": [item.to_dict() for item in self.session_artifacts],
            "wiki_changes": [item.to_dict() for item in self.wiki_changes],
        }

@dataclass(frozen=True, slots=True)
class MemoryNoteCandidate:
    """One bounded project-memory note proposed by phase two.

    This is a candidate, not a write.  ``entry_id`` is stable across retries so
    the host writer can safely recognize a replayed operation.  A candidate's
    source IDs must refer to the phase-two input; unsupported or invented
    evidence is rejected before the host writer is called.
    """

    entry_id: str
    kind: str
    content: str
    source_ids: tuple[str, ...]
    reason: str = ""
    canonical_ref: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "entry_id", _require_safe_id(self.entry_id, "entry_id"))
        if self.kind not in _ALLOWED_KINDS:
            raise ValueError(f"unsupported project-memory kind: {self.kind!r}")
        object.__setattr__(self, "content", _require_text(self.content, "content"))
        source_ids = _unique_ids(self.source_ids, "source_id")
        if not source_ids:
            raise ValueError("candidate must cite at least one source ID")
        object.__setattr__(self, "source_ids", source_ids)
        if self.reason:
            object.__setattr__(self, "reason", _require_text(self.reason, "reason"))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible candidate without host-only state."""

        return {
            "entry_id": self.entry_id,
            "kind": self.kind,
            "content": self.content,
            "source_ids": list(self.source_ids),
            "reason": self.reason,
            "canonical_ref": self.canonical_ref,
        }


@dataclass(frozen=True, slots=True)
class ConsolidationPlan:
    """Validated, immutable write proposal returned by ``propose``."""

    operation_id: str
    expected_revision: str
    source_digest: str
    candidates: tuple[MemoryNoteCandidate, ...]
    report: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "operation_id", _require_safe_id(self.operation_id, "operation_id"))
        if not isinstance(self.expected_revision, str):
            raise ValueError("expected_revision must be text")
        object.__setattr__(self, "source_digest", _require_safe_id(self.source_digest, "source_digest"))
        if len(self.candidates) > _MAX_CANDIDATES:
            raise ValueError("consolidation plan contains too many candidates")
        candidate_ids = [candidate.entry_id for candidate in self.candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("candidate entry IDs must be unique")
        object.__setattr__(self, "report", _bounded_report(self.report))

    def to_dict(self) -> dict[str, Any]:
        """Return the exact plan payload safe to persist in durable state."""

        return {
            "operation_id": self.operation_id,
            "expected_revision": self.expected_revision,
            "source_digest": self.source_digest,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "report": list(self.report),
        }


@dataclass(frozen=True, slots=True)
class ConsolidationResult:
    """Validated proposal or model-side failure before publication."""

    status: str
    plan: ConsolidationPlan | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"proposed", "no_signal", "failed"}:
            raise ValueError(f"unsupported consolidation result status: {self.status!r}")
        if self.error is not None:
            object.__setattr__(self, "error", _require_text(self.error, "error", max_length=512))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible durable result."""

        return {
            "status": self.status,
            "plan": self.plan.to_dict() if self.plan else None,
            "error": self.error,
        }


class WikiReadPort(Protocol):
    """Bounded read-only Wiki adapter exposed to the phase-two ReAct loop.

    The host owns path normalization, workspace/scope checks, byte and result
    limits, and any VFS implementation.  These methods may be synchronous or
    asynchronous; the tool wrappers await an awaitable result when supplied.
    They must not expose raw session/rollout storage.
    """

    def list_documents(self, *, prefix: str = "", limit: int = 64) -> Sequence[Any]:
        """List bounded document metadata under the already-scoped Wiki."""

        ...

    def search_documents(
        self,
        query: str,
        *,
        prefix: str = "",
        limit: int = 16,
    ) -> Sequence[Any]:
        """Search bounded Wiki metadata/content under the already-scoped Wiki."""

        ...

    def read_document(
        self,
        path: str,
        *,
        offset: int = 0,
        limit: int = 12_000,
    ) -> Any:
        """Read one bounded document slice from the already-scoped Wiki."""

        ...


class _WikiReadTools:
    """ToolRuntime bindings for the one bounded Wiki read port."""

    def __init__(self, port: WikiReadPort) -> None:
        self._port = port

    def bindings(self):
        """Return only read/search/list bindings; no write or graph capability."""

        from agent.tools import ToolBinding, ToolDefinition, ToolPolicy

        read_policy = ToolPolicy(
            possible_effects=frozenset({"read"}),
            resource_domains=frozenset({"wiki"}),
            default_risk="low",
            reversibility="not_applicable",
        )
        return (
            ToolBinding(
                "dreaming.wiki.list",
                ToolDefinition(
                    "wiki_list",
                    "List bounded document paths and short metadata in the scoped Wiki. Never returns raw sessions.",
                    {
                        "type": "object",
                        "properties": {
                            "prefix": {"type": "string", "maxLength": 160},
                            "limit": {"type": "integer", "minimum": 1, "maximum": 64},
                        },
                        "additionalProperties": False,
                    },
                ),
                self.list_documents,
                read_policy,
                provider="dreaming",
            ),
            ToolBinding(
                "dreaming.wiki.search",
                ToolDefinition(
                    "wiki_search",
                    "Search the scoped Wiki for a bounded query and return matching paths/snippets. Use before reading a document.",
                    {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "minLength": 1, "maxLength": 240},
                            "prefix": {"type": "string", "maxLength": 160},
                            "limit": {"type": "integer", "minimum": 1, "maximum": 16},
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                ),
                self.search_documents,
                read_policy,
                provider="dreaming",
            ),
            ToolBinding(
                "dreaming.wiki.read",
                ToolDefinition(
                    "wiki_read",
                    "Read one bounded slice of a scoped Wiki document by normalized relative path. Never pass a session or rollout path.",
                    {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "minLength": 1, "maxLength": 240},
                            "offset": {"type": "integer", "minimum": 0, "maximum": 200_000},
                            "limit": {"type": "integer", "minimum": 1, "maximum": 12_000},
                        },
                        "required": ["path"],
                        "additionalProperties": False,
                    },
                ),
                self.read_document,
                read_policy,
                provider="dreaming",
            ),
        )

    async def list_documents(self, prefix: str = "", limit: int = 64) -> dict[str, Any]:
        prefix = _bounded_prefix(prefix)
        limit = _bounded_limit(limit, maximum=64)
        value = self._port.list_documents(prefix=prefix, limit=limit)
        if inspect.isawaitable(value):
            value = await value
        return {"documents": _bounded_items(value, limit)}

    async def search_documents(
        self,
        query: str,
        prefix: str = "",
        limit: int = 16,
    ) -> dict[str, Any]:
        query = _require_text(query, "query", max_length=240)
        prefix = _bounded_prefix(prefix)
        limit = _bounded_limit(limit, maximum=16)
        value = self._port.search_documents(query, prefix=prefix, limit=limit)
        if inspect.isawaitable(value):
            value = await value
        return {"matches": _bounded_items(value, limit)}

    async def read_document(
        self,
        path: str,
        offset: int = 0,
        limit: int = 12_000,
    ) -> dict[str, Any]:
        path = _normalize_wiki_path(path)
        if not isinstance(offset, int) or not 0 <= offset <= 200_000:
            raise ValueError("offset is outside the bounded Wiki read range")
        limit = _bounded_limit(limit, maximum=12_000)
        value = self._port.read_document(path, offset=offset, limit=limit)
        if inspect.isawaitable(value):
            value = await value
        return {"path": path, "content": _bounded_value(value, limit)}


class DreamingConsolidator:
    """Run the phase-two Agent and return its scope-checked note plan.

    The model receives a scoped Wiki read port and has no write authority.
    The application persists the returned plan and applies it through the
    project-note owner.
    """

    def __init__(
        self,
        gateway: ModelGateway,
        *,
        wiki_reader: WikiReadPort,
        max_output_tokens: int = 2_048,
        timeout_seconds: float = 90.0,
        redact: Callable[[str], str] | None = None,
        max_iterations: int = 6,
    ) -> None:
        if not isinstance(max_output_tokens, int) or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if not isinstance(max_iterations, int) or max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        self._gateway = gateway
        self._max_output_tokens = max_output_tokens
        self._timeout_seconds = timeout_seconds
        self._redact = redact or (lambda value: value)
        self._wiki_reader = wiki_reader
        self._max_iterations = max_iterations

    @staticmethod
    def _system_prompt() -> str:
        """Return the phase-two evidence and scoped read instructions."""
        return (
            "You are the Zhijuan background project-memory consolidator.\n"
            "You receive only phase-one session summaries, a bounded captured Wiki diff, "
            "and the current project-memory index. Never request or invent raw session "
            "messages. Never edit Graph, chapters, settings, outline, storylines, or Wiki "
            "files. Return JSON only with this shape: {\"candidates\":[{\"entry_id\": "
            "string,\"kind\":\"preference|decision|open_thread|reference\",\"content\":"
            "string,\"source_ids\":[string],\"reason\":string,\"canonical_ref\": "
            "string|null}],\"report\":[string]}.\n"
            "Only propose durable notes supported by the supplied evidence. Cite one or "
            "more exact source_ids. Reuse an existing entry_id for updates. Set canonical_ref "
            "to a known relative Wiki file path or null. When the evidence points to an existing "
            "formal Wiki file, inspect it if its content is not already provided. Skip claims "
            "already recorded there, including redundant reference notes. "
            "Put uncertainty, formal-setting conflicts, and suggestions "
            "that should not be persisted in report; do not turn them into candidates. "
            "An empty candidates list is valid. Keep each note to one plain-text line under 800 "
            "characters. Leave author-owned entries intact and report any conflict with them."
            " You may use wiki_list, wiki_search, and wiki_read to inspect the "
            "scoped Wiki when the captured diff is insufficient."
        )

    async def propose(
        self,
        source: ConsolidationInput,
        *,
        run_id: str = "",
    ) -> ConsolidationResult:
        """Ask the model for a validated plan, without applying any write.

        Provider failures, malformed output, and unsupported evidence become a
        serializable ``failed`` result.  The host decides whether to retry.
        """

        try:
            payload = await asyncio.wait_for(
                self._propose_with_react(source, run_id=run_id),
                timeout=self._timeout_seconds,
            )
            plan = self._plan_from_payload(source, payload)
            if not plan.candidates and not plan.report:
                return ConsolidationResult(status="no_signal", plan=plan)
            return ConsolidationResult(status="proposed", plan=plan)
        except Exception as exc:  # Provider errors are normalized at this boundary.
            return ConsolidationResult(status="failed", error=_safe_error(exc))

    async def _propose_with_react(
        self,
        source: ConsolidationInput,
        *,
        run_id: str,
    ) -> Mapping[str, Any]:
        """Run the standard AgentRunner loop with three read-only Wiki tools."""

        from agent.react_agent import ReactAgent
        from agent.tools import AgentProfile, CapabilityRegistry

        wiki_tools = _WikiReadTools(self._wiki_reader)
        capabilities = CapabilityRegistry()
        for binding in wiki_tools.bindings():
            capabilities.register(binding)
        profile = AgentProfile(
            agent_id="dreaming-consolidator",
            default_capabilities=frozenset(capabilities.capability_ids()),
        )
        session_id = f"dreaming:{source.novel_id}:{source.expected_revision or 'initial'}"
        agent = ReactAgent(
            system_prompt=self._system_prompt(),
            capabilities=capabilities,
            profile=profile,
            model_gateway=self._gateway,
            max_iterations=self._max_iterations,
            max_output_tokens=self._max_output_tokens,
            name="dreaming-consolidator",
            session_id=session_id,
        )
        payload = self._redact(_canonical_json(source.to_prompt_payload()))
        if len(payload) > _MAX_PROMPT_CHARS:
            raise ConsolidationPlanError("phase-two input exceeds prompt budget")
        invocation = agent.create_invocation(
            payload,
            invocation_id=run_id or f"dreaming:{source.novel_id}:{source.expected_revision}",
            mode="background",
            metadata={"run_id": run_id, "novel_id": source.novel_id},
        )
        result = await agent.invoke(invocation, verbose=False)
        if result.status != "completed":
            raise ConsolidationPlanError(
                f"phase-two ReAct run ended with status {result.status}"
            )
        return _parse_json_object(result.answer)

    def _plan_from_payload(
        self,
        source: ConsolidationInput,
        payload: Mapping[str, Any],
    ) -> ConsolidationPlan:
        if not isinstance(payload, Mapping):
            raise ConsolidationPlanError("model output must be a JSON object")
        raw_candidates = payload.get("candidates", ())
        if not isinstance(raw_candidates, list) or len(raw_candidates) > _MAX_CANDIDATES:
            raise ConsolidationPlanError("candidates must be a bounded JSON array")
        known_sources = set(source.evidence_ids)
        known_sources.update(
            [artifact.artifact_id for artifact in source.session_artifacts]
            + [source_id for artifact in source.session_artifacts for source_id in artifact.source_ids]
        )
        candidates = tuple(
            self._candidate_from_payload(item, known_sources, source)
            for item in raw_candidates
        )
        report = tuple(self._redact(item) for item in _bounded_report(payload.get("report", ())))
        source_digest = _source_digest(source)
        operation_id = "dreaming." + hashlib.sha256(
            f"{source.novel_id}\0{source.expected_revision}\0{source_digest}".encode("utf-8")
        ).hexdigest()[:32]
        return ConsolidationPlan(
            operation_id=operation_id,
            expected_revision=source.expected_revision,
            source_digest=source_digest,
            candidates=candidates,
            report=report,
        )

    def _candidate_from_payload(
        self,
        item: Any,
        known_sources: set[str],
        source: ConsolidationInput,
    ) -> MemoryNoteCandidate:
        if not isinstance(item, Mapping):
            raise ConsolidationPlanError("each candidate must be a JSON object")
        try:
            kind = item.get("kind")
            content = item.get("content")
            source_values = item.get("source_ids", ())
            if not isinstance(source_values, list):
                raise ConsolidationPlanError("candidate source_ids must be an array")
            source_ids = _unique_ids(source_values, "source_id")
            if any(source_id not in known_sources for source_id in source_ids):
                raise ConsolidationPlanError("candidate cites unknown evidence")
            if not source_ids:
                raise ConsolidationPlanError("candidate must cite evidence")
            if not isinstance(content, str):
                raise ConsolidationPlanError("candidate content must be text")
            if not isinstance(kind, str) or kind not in _ALLOWED_KINDS:
                raise ConsolidationPlanError("candidate kind is unsupported")
            content = self._redact(content)
            entry_id = item.get("entry_id")
            if entry_id is None or entry_id == "":
                entry_id = "dream." + hashlib.sha256(
                    f"{kind}\0{content}\0{','.join(source_ids)}".encode("utf-8")
                ).hexdigest()[:24]
            return MemoryNoteCandidate(
                entry_id=entry_id,
                kind=kind,
                content=content,
                source_ids=source_ids,
                reason=self._redact(item["reason"]) if isinstance(item.get("reason"), str) else "",
                canonical_ref=_canonical_wiki_reference(item.get("canonical_ref"), source),
            )
        except ConsolidationPlanError:
            raise
        except (TypeError, ValueError) as exc:
            raise ConsolidationPlanError(str(exc)) from exc


def _canonical_wiki_reference(value: Any, source: ConsolidationInput) -> str | None:
    """Link only a file in the trusted snapshot, leaving unsupported links unset."""
    if not isinstance(value, str):
        return None
    prefix = f"workspace://{source.novel_id}/"
    relative_path = value.strip().removeprefix(prefix)
    if relative_path not in source.wiki_paths:
        return None
    return prefix + relative_path


def _bounded_report(values: Any) -> tuple[str, ...]:
    if values is None:
        return ()
    if not isinstance(values, (list, tuple)):
        raise ConsolidationPlanError("report must be a JSON array")
    result: list[str] = []
    for value in values[:_MAX_REPORT_ITEMS]:
        result.append(_require_text(value, "report item", max_length=512))
    return tuple(result)


def _parse_json_object(content: str) -> Mapping[str, Any]:
    if not isinstance(content, str) or not content.strip():
        raise ConsolidationPlanError("model returned empty output")
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) < 3 or not lines[-1].strip().startswith("```"):
            raise ConsolidationPlanError("unterminated JSON code fence")
        text = "\n".join(lines[1:-1]).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConsolidationPlanError("model output is not valid JSON") from exc
    if not isinstance(value, Mapping):
        raise ConsolidationPlanError("model output must be a JSON object")
    return value


def _source_digest(source: ConsolidationInput) -> str:
    """Hash the exact bounded phase-two input used for planning."""

    return hashlib.sha256(_canonical_json(source.to_prompt_payload()).encode("utf-8")).hexdigest()


def _safe_error(exc: Exception) -> str:
    message = str(exc).strip().replace("\n", " ")
    if not message:
        message = exc.__class__.__name__
    return message[:512]


def _bounded_prefix(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("Wiki prefix must be text")
    return _normalize_wiki_path(value, allow_empty=True)


def _normalize_wiki_path(value: Any, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError("Wiki path must be text")
    value = value.replace("\\", "/").strip()
    if not value and allow_empty:
        return ""
    if (
        not value
        or value.startswith("/")
        or value.startswith("./")
        or any(part in {"", ".", ".."} for part in value.split("/"))
        or any(ord(char) < 32 for char in value)
    ):
        raise ValueError("Wiki path must be a normalized relative path")
    return value


def _bounded_limit(value: Any, *, maximum: int) -> int:
    if not isinstance(value, int) or not 1 <= value <= maximum:
        raise ValueError(f"Wiki result limit must be between 1 and {maximum}")
    return value


def _bounded_value(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return value[:limit]
    return _json_safe(value)


def _bounded_items(value: Any, limit: int) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError("Wiki adapter must return a bounded sequence")
    return [_bounded_value(item, _MAX_TEXT) for item in list(value)[:limit]]


__all__ = [
    "ConsolidationInput",
    "ConsolidationPlan",
    "ConsolidationPlanError",
    "ConsolidationResult",
    "DreamingConsolidator",
    "MemoryNoteCandidate",
    "SessionMemoryArtifact",
    "WikiReadPort",
    "WikiChangeArtifact",
]
