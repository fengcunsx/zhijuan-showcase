"""R6 evaluation command line entry point."""

from __future__ import annotations

import argparse
import asyncio
import shutil
import stat
import uuid
from pathlib import Path

from agent.smoke_memory import DeterministicSmokeEmbedder
from evaluation import (
    AgentCompletionEvaluator,
    ChapterInvariantEvaluator,
    EvaluationRegistry,
    EvaluationRunner,
    ModelOutputEvaluator,
    TenantGraphHealthEvaluator,
    ToolOutcomeEvaluator,
)
from evaluation.corpus_runner import CorpusAuditRunner, cleanup_novel, write_audit_report
from evaluation.manifest import CorpusManifest
from graphMemory import config
from graphMemory.memory_system import MemorySystem
from orchestration import ChapterOrchestrator
from workspace import WorkspaceManager


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "fixtures" / "tcjbf30.yaml"


def parse_args(argv=None):
    """Parse fixed-corpus audit command-line options.

    Args:
        argv: Optional argument strings; ``None`` reads process arguments.

    Example:
        ``["--chapters", "2", "--cleanup"]``.

    Returns:

        Namespace with manifest, chapter count, output, tenant, workspace, and cleanup fields.

    Example:
        ``args = parse_args(["--chapters", "2"])``."""
    parser = argparse.ArgumentParser(description="Zhijuan fixed-corpus evaluation")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--chapters", type=int, default=3)
    parser.add_argument("--output", default="")
    parser.add_argument("--novel-id", default="")
    parser.add_argument("--workspace", default="")
    retention = parser.add_mutually_exclusive_group()
    retention.add_argument(
        "--cleanup",
        action="store_true",
        help="delete the disposable Neo4j tenant and temporary Workspace after the run",
    )
    retention.add_argument(
        "--keep-data",
        dest="cleanup",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    parser.set_defaults(cleanup=False)
    return parser.parse_args(argv)


async def audit(args):
    """Run the fixed-corpus audit and optionally remove its tenant and workspace.

    Args:
        args: Namespace returned by ``parse_args`` with a valid manifest path,
            requested chapter count, optional output/tenant/workspace paths, and the
            cleanup flag. The manifest and each requested chapter text/gold entry must
            exist before the run starts.

    Returns:
        Exit code ``0`` when the aggregate decision is ``"pass"`` and ``1`` otherwise.

    Raises:
        RuntimeError: ``graphMemory.config.DEEPSEEK_API_KEY`` is not configured; the
            function raises ``RuntimeError("DEEPSEEK_API_KEY is not configured")``
            before loading the manifest or creating the workspace.

    Example:
        With ``DEEPSEEK_API_KEY`` configured and the bundled ``DEFAULT_MANIFEST``
        containing its first two chapter texts and gold files,
        ``args = parse_args(["--chapters", "2", "--cleanup"])`` followed by
        ``code = await audit(args)`` runs the live DeepSeek-backed audit. Without an
        explicit ``--novel-id``, it creates a unique ``eval-{corpus_id}-{12 hex}``
        tenant and a new workspace, writes progress/final JSON reports, and the
        ``--cleanup`` option removes the tenant and workspace afterward.
    """
    if not config.DEEPSEEK_API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY is not configured")
    manifest = CorpusManifest.load(args.manifest)
    suffix = uuid.uuid4().hex[:12]
    novel_id = args.novel_id or f"eval-{manifest.corpus_id}-{suffix}"
    workspace_root = (
        Path(args.workspace).resolve()
        if args.workspace
        else (ROOT / ".tmp" / f"{novel_id}-workspace").resolve()
    )
    output = (
        Path(args.output).resolve()
        if args.output
        else (ROOT / "evaluation" / "reports" / f"{manifest.corpus_id}-{args.chapters}ch.json")
    )
    workspace_root.mkdir(parents=True, exist_ok=False)
    memory = MemorySystem(embedder=DeterministicSmokeEmbedder())
    try:
        cleanup_novel(memory, novel_id)
        workspace = WorkspaceManager(workspace_root)
        workspace.init_workspace(manifest.title)
        evaluation_runner = EvaluationRunner(EvaluationRegistry([
            ModelOutputEvaluator(),
            ToolOutcomeEvaluator(),
            AgentCompletionEvaluator(),
            ChapterInvariantEvaluator(),
            TenantGraphHealthEvaluator(memory.inspector),
        ]))
        orchestrator = ChapterOrchestrator(
            workspace,
            memory,
            evaluation_runner=evaluation_runner,
        )
        payload = await CorpusAuditRunner(
            manifest=manifest,
            orchestrator=orchestrator,
            workspace=workspace,
            memory=memory,
            novel_id=novel_id,
        ).run(
            chapters=args.chapters,
            progress_callback=lambda progress: _write_progress(progress, output),
        )
        write_audit_report(payload, output)
        print(f"[evaluation] decision={payload['decision']}")
        print(f"[evaluation] chapters={payload['aggregate']['completed_chapters']}/{args.chapters}")
        print(f"[evaluation] report={output}")
        return 0 if payload["decision"] == "pass" else 1
    finally:
        if args.cleanup:
            cleanup_novel(memory, novel_id)
        memory.close()
        if args.cleanup:
            _safe_remove_workspace(workspace_root)


def _write_progress(payload, output):
    """Persist a progress snapshot and print its completion count.

    Args:
        payload: JSON-ready progress snapshot from ``CorpusAuditRunner.run`` with
            decision, status, requested chapter count, and aggregate completion count.
        output: Destination path for the progress report.

    Returns:
        None; writes the report and emits one progress line.

    Example:
        ``progress = {"decision": "pass", "status": "completed", "requested_chapters": 2, "aggregate": {"completed_chapters": 1}}``;
        ``_write_progress(progress, Path("run.json"))`` writes the snapshot and
        prints ``progress=1/2 status=completed``.
    """
    write_audit_report(payload, output)
    completed = payload["aggregate"]["completed_chapters"]
    requested = payload["requested_chapters"]
    print(
        f"[evaluation] progress={completed}/{requested} status={payload['status']}",
        flush=True,
    )


def _safe_remove_workspace(path: Path):
    """Remove a temporary evaluation workspace after checking its allowed location.

    Args:
        path: Workspace directory to remove; its parent must be ``ROOT/.tmp`` and
        its name must start with ``eval-``.

    Returns:

        None after recursive removal.

    Raises:
        RuntimeError: If the resolved path is outside the disposable evaluation scope.
        OSError: If removal fails.

    Example:
        ``_safe_remove_workspace(ROOT / ".tmp" / "eval-demo-workspace")``."""
    resolved = path.resolve()
    temp_root = (ROOT / ".tmp").resolve()
    if resolved.parent != temp_root or not resolved.name.startswith("eval-"):
        raise RuntimeError(f"refusing to remove non-evaluation workspace: {resolved}")
    shutil.rmtree(resolved, onerror=_remove_readonly)


def _remove_readonly(function, path, _error):
    """Retry shutil removal after making a read-only path writable.

    Args:
        function: Filesystem operation that failed, as supplied by ``shutil.rmtree``.
        path: Failed path string or path-like value; e.g. ``path=Path("novels/tcjbf")``.
        _error: ``shutil.rmtree`` error-info tuple ``(exception_type, exception, traceback)``; this callback ignores it and retries after chmod.

    Returns:

        None; chmods the path and retries ``function(path)``.

    Example:
        ``target = ROOT / ".tmp" / "eval-tcjbf30-workspace"`` and
        ``read_only_file = target / ".git" / "objects" / "ab" / "cdef"`` bind
        the disposable Workspace and a representative Git object. Create the parent
        directories and file, then call ``read_only_file.chmod(stat.S_IREAD)`` before
        ``shutil.rmtree(target, onerror=_remove_readonly)``. On a host where removing
        that read-only entry invokes the callback, ``shutil`` supplies the failed
        ``os.remove`` operation and file path."""
    Path(path).chmod(stat.S_IWRITE)
    function(path)


def main(argv=None):
    """Execute the evaluation CLI and exit with the audit result code.

    Args:
        argv: Optional command-line string sequence passed to ``parse_args``.

    Returns:

        Does not return normally; raises ``SystemExit`` with the audit code.

    Example:
        ``main(["--chapters", "2"])``."""
    raise SystemExit(asyncio.run(audit(parse_args(argv))))


if __name__ == "__main__":
    main()
