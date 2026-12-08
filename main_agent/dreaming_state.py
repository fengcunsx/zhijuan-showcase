"""Persist operational Dreaming inputs and the pending publication intent."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

from orchestration.journal_transaction import atomic_bytes


@dataclass(frozen=True, slots=True)
class WikiInputFile:
    """Record a Wiki file fingerprint and a bounded, redacted text sample."""

    digest: str
    text: str


@dataclass(frozen=True, slots=True)
class PendingDreamingBatch:
    """Bind a proposed write to the exact artifacts and Wiki snapshot it read."""

    batch_id: str
    inputs: tuple[str, ...]
    wiki: dict[str, WikiInputFile]
    wiki_inputs: tuple[str, ...]
    plan: dict[str, Any]


@dataclass(frozen=True, slots=True)
class DreamingBatchResult:
    """The persisted outcome of one bounded SERVICE scan."""

    status: str
    batch_id: str | None
    report: str

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe service result fields."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DreamingServiceReceipt:
    """Associate the last scan outcome with the immutable SERVICE batch identity."""

    service_batch_id: str
    result: DreamingBatchResult


@dataclass(slots=True)
class DreamingState:
    """Keep the two progress boundaries distinct across process shutdowns."""

    extracted: dict[str, int] = field(default_factory=dict)
    artifacts: dict[str, dict[str, Any]] = field(default_factory=dict)
    wiki: dict[str, WikiInputFile] | None = None
    pending: PendingDreamingBatch | None = None
    last_report: str = ""
    # The scheduler owns these fields, not the model-facing extraction state.
    # They make a host restart replay the same logical SERVICE Run instead of
    # submitting a second batch while the first Run may still be running.
    schedule_generation: int = 0
    scheduled_run_id: str | None = None
    scheduled_at: str | None = None
    service_receipt: DreamingServiceReceipt | None = None

    def record_extraction(
        self, session_id: str, revision: int, artifact: dict[str, Any] | None
    ) -> None:
        """Record a successful extraction, including a valid empty result."""
        self.extracted[session_id] = revision
        if artifact is not None:
            self.artifacts[f"{session_id}:{revision}"] = artifact

    def complete(self, wiki: dict[str, WikiInputFile], report: str) -> None:
        """Consume only the explicitly bound batch after note publication succeeds."""
        if self.pending is None:
            raise ValueError("no Dreaming batch is awaiting completion")
        for artifact_id in self.pending.inputs:
            self.artifacts.pop(artifact_id)
        self.wiki = wiki
        self.last_report = report
        self.pending = None

    def schedule(self, run_id: str, scheduled_at: str) -> None:
        """Record the exact durable Run before the host submits it.

        The scheduler writes this marker before calling the durable gateway. If
        the process dies between those two operations, the next scheduler can
        reconstruct and idempotently submit the same Run identity.
        """
        self.schedule_generation += 1
        self.scheduled_run_id = run_id
        self.scheduled_at = scheduled_at

    def clear_schedule(self) -> None:
        """Forget a terminal scheduler Run while preserving Dreaming evidence."""
        self.scheduled_run_id = None


class DreamingStateFile:
    """Publish one scoped state file atomically under the Dreaming worker slot.

    The caller holds the work slot from load until the last save. A failed
    write leaves the previous complete state readable. Malformed state raises
    instead of discarding pending work or silently repeating an applied batch.
    """

    def __init__(self, root: Path, principal: str, project: str, novel: str) -> None:
        scope = json.dumps([principal, project, novel], ensure_ascii=False)
        key = hashlib.sha256(scope.encode("utf-8")).hexdigest()
        self.path = root / ".novelagi" / "dreaming" / f"{key}.json"

    def load(self) -> DreamingState:
        """Load the current state, with an absent file representing a new scope."""
        try:
            payload = json.loads(self.path.read_bytes())
        except FileNotFoundError:
            return DreamingState()
        if payload.get("schema") != 1:
            raise ValueError("unsupported Dreaming state schema")
        data = payload["state"]
        wiki = data["wiki"]
        pending = data["pending"]
        receipt = data.get("service_receipt")
        return DreamingState(
            extracted=data["extracted"],
            artifacts=data["artifacts"],
            wiki=None if wiki is None else _wiki_files(wiki),
            pending=None if pending is None else PendingDreamingBatch(
                pending["batch_id"], tuple(pending["inputs"]),
                _wiki_files(pending["wiki"]), tuple(pending["wiki_inputs"]), pending["plan"],
            ),
            last_report=data["last_report"],
            schedule_generation=int(data.get("schedule_generation", 0)),
            scheduled_run_id=data.get("scheduled_run_id"),
            scheduled_at=data.get("scheduled_at"),
            service_receipt=None if receipt is None else DreamingServiceReceipt(
                receipt["service_batch_id"], DreamingBatchResult(**receipt["result"]),
            ),
        )

    def save(self, state: DreamingState) -> None:
        """Replace the whole state so artifacts and progress advance together."""
        payload = json.dumps({"schema": 1, "state": asdict(state)}, ensure_ascii=False)
        atomic_bytes(self.path, payload.encode("utf-8"))


def _wiki_files(values: dict[str, Any]) -> dict[str, WikiInputFile]:
    return {path: WikiInputFile(**value) for path, value in values.items()}
