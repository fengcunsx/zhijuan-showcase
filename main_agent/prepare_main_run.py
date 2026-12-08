"""Repeatable, novel-scoped three-chapter real-model fixture for MAIN-RUN-001."""

import argparse
import asyncio
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter
from typing import Callable, Protocol
from uuid import uuid4

from dotenv import load_dotenv

from agent.memory_agent import MemoryAgent
from graphMemory.config import resolve_model
from graphMemory import config as graph_config
from main_agent.chat_security import SecretRedactor
from main_agent.graph_connection import GraphConnection
from main_agent.production_providers import build
from orchestration import ChapterOrchestrator, ChapterRequest, ChapterReport
from workspace import WorkspaceManager


@dataclass(frozen=True)
class ImportFixture:
    """Persist only nonsecret fixture identity; reuse it for idempotent reruns."""

    workspace: str
    novel: str
    model: str


class ChapterExecutor(Protocol):
    """Canonical chapter execution port used by per-chapter evidence collection."""

    async def execute(self, request: ChapterRequest) -> ChapterReport: ...


@dataclass(frozen=True)
class ChapterImportEvidence:
    """One completed or failed attempt, separate from the orchestrator's journal."""

    chapter: int
    recorded_at: str
    elapsed_seconds: float
    model_calls: int
    response_models: list[str]
    report: dict | None
    error: str | None


@dataclass(frozen=True)
class ImportRun:
    """Bind one evidence destination, sanitized output, and assembly-owned clocks."""

    target: ImportFixture
    state: Path
    redactor: SecretRedactor
    clock: Callable[[], float]
    timestamp: Callable[[], str]

    @property
    def audit(self) -> Path:
        return self.state.with_suffix(".model-calls.jsonl")

    def calls(self) -> list[dict]:
        return [json.loads(line) for line in self.audit.read_text(encoding="utf-8").splitlines()] if self.audit.exists() else []

    def append(self, evidence: ChapterImportEvidence) -> None:
        with self.state.with_suffix(".imports.jsonl").open("a", encoding="utf-8") as sink:
            sink.write(self.redactor.redact(json.dumps(asdict(evidence), ensure_ascii=False)) + "\n")


def fixture(state: Path, source: Path, model: str) -> ImportFixture:
    """Create a fresh random novel or reload its exact immutable chapter inputs.

    Args:
        state: Nonsecret JSON identity file. Existing state is reused, never erased.
        source: Directory containing the sample novel's 1.txt through 3.txt.
        model: Explicitly resolved shared model choice.

    Returns:
        Fixture whose workspace lives outside the source repository. Input bytes
        are copied unchanged; subsequent runs reject changed source or model.

    Raises:
        ValueError: State has a non-fixture ID, changed model or source contents.
        OSError: Source/copy/state cannot be read or written.
    """
    if state.exists():
        result = ImportFixture(**json.loads(state.read_text(encoding="utf-8")))
    else:
        result = _create_fixture(state, source, model)
    _validate_fixture(result, source, model)
    return result


def _create_fixture(state: Path, source: Path, model: str) -> ImportFixture:
    root = Path(tempfile.mkdtemp(prefix="novelagi-main-run-k2b-")) / "workspace"
    (root / "txt").mkdir(parents=True)
    for chapter in range(1, 4):
        shutil.copy2(source / f"{chapter}.txt", root / "txt" / f"{chapter}.txt")
    result = ImportFixture(str(root), "main-run-k2b-" + uuid4().hex, model)
    WorkspaceManager(root).init_workspace("MAIN-RUN-001 disposable tcjbf chapters 1–3")
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def _validate_fixture(result: ImportFixture, source: Path, model: str) -> None:
    """Reject changed identity/inputs and workspace paths outside this fixture family.

    Raises:
        ValueError: Rerun would target a different model, input text or workspace.
            Nothing in this validation writes source/fixture/graph data.
    """
    if not result.novel.startswith("main-run-k2b-") or result.model != model:
        raise ValueError("fixture identity/model mismatch")
    root = Path(result.workspace).resolve()
    if (not root.is_relative_to(Path(tempfile.gettempdir()).resolve())
            or root.name != "workspace" or not root.parent.name.startswith("novelagi-main-run-k2b-")):
        raise ValueError("fixture workspace is outside the disposable temporary root")
    for chapter in range(1, 4):
        if (Path(result.workspace) / "txt" / f"{chapter}.txt").read_bytes() != (source / f"{chapter}.txt").read_bytes():
            raise ValueError("fixture chapter differs from source")


async def import_chapters(run: ImportRun, connection: GraphConnection) -> None:
    """Run the canonical orchestrator sequentially and persist safe per-attempt evidence.

    Args:
        run: Disposable identity, output paths, redactor and injected clocks.
        connection: Assembly-injected local connection; no credentials are serialized.

    Raises:
        Exception: Extraction/verification failures stop before the next chapter.
            No graph-wide cleanup or automatic retry is performed. Same-state reruns
            use the orchestrator's existing journal/commit idempotency protocol.
    """
    target = run.target
    providers = build({"model": target.model, "audit_path": str(run.audit.resolve())})
    def memory_agent(reader, writer, **scope):
        return MemoryAgent(reader, writer, **scope, model=target.model, cure=False,
                           model_gateway=providers.main_gateway("fixture"))
    captured = io.StringIO()
    try:
        with redirect_stdout(captured), redirect_stderr(captured), connection.memory() as memory:
            orchestrator = ChapterOrchestrator(WorkspaceManager(target.workspace), memory,
                                               memory_agent_factory=memory_agent)
            for chapter in range(1, 4):
                await _import_one(orchestrator, chapter, run)
    finally:
        with run.state.with_suffix(".diagnostics.txt").open("a", encoding="utf-8") as sink:
            sink.write(run.redactor.redact(captured.getvalue()))


async def _import_one(orchestrator: ChapterExecutor, chapter: int, run: ImportRun) -> None:
    """Persist elapsed/normalized-call evidence even when this chapter fails.

    Raises:
        Exception: Existing orchestrator failure or non-completed report. Evidence
            stores the redacted error; no retry is introduced by this adapter.
    """
    before, started = len(run.calls()), run.clock()
    report, error = None, None
    try:
        report = await orchestrator.execute(ChapterRequest(
            novel_id=run.target.novel, chapter=chapter, volume=1, title=f"样例第 {chapter} 章",
            text=(Path(run.target.workspace) / "txt" / f"{chapter}.txt").read_text(encoding="utf-8"),
            approved=True,
        ))
        if report.status != "completed":
            raise RuntimeError(f"chapter {chapter} did not complete: {report.status}")
    except Exception as failure:
        error = run.redactor.redact(f"{type(failure).__name__}: {failure}")
        raise
    finally:
        calls = run.calls()[before:]
        run.append(ChapterImportEvidence(chapter, run.timestamp(), round(run.clock() - started, 6),
            len(calls), sorted({call["response_model"] for call in calls}),
            report.to_dict() if report else None, error))


def main() -> int:
    """Resolve environment authority once and run only the disposable fixture.

    Returns:
        Zero after three completed imports/replays, one for redacted errors.
        No credentials or raw exception traceback are emitted.
    """
    load_dotenv()
    redactor = SecretRedactor.from_environment({**os.environ, "NEO4J_PASSWORD": graph_config.NEO4J_PASSWORD})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("story/tcjbf/txt"))
    parser.add_argument("--model")
    args = parser.parse_args()
    try:
        connection = GraphConnection.from_config()
        target = fixture(args.state, args.source, resolve_model(args.model))
        print(json.dumps(asdict(target), ensure_ascii=False), flush=True)
        run = ImportRun(target, args.state, redactor, perf_counter,
                        lambda: datetime.now(timezone.utc).isoformat())
        from graphMemory.embedding.service_lifecycle import ensure_embedding_service
        with ensure_embedding_service(connection.embedding_url):
            asyncio.run(import_chapters(run, connection))
        print("Three chapters completed; inspect the append-only imports/model-calls evidence.")
        return 0
    except Exception as error:
        print(redactor.redact(f"{type(error).__name__}: {error}"), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
