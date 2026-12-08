"""Project Agent HookCtx values into immutable evaluation bundles."""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any

from evaluation.contracts import EvaluationBundle, EvaluationPhase
from graphMemory.models.change_records import summarize_update_shape


class AgentEvaluationBridge:
    """Observe Agent lifecycle hooks and retain evaluation reports by run ID.

    The bridge maps the four Agent hook phases to evaluation phases. It records
    observer results but does not route or alter tool calls.

    Args:
        runner: Evaluation runner with async ``run(bundle)``; for example, the
        runner configured for chapter extraction evaluations.

    Example:
        ``bridge = AgentEvaluationBridge(runner)`` creates the observer later
        installed on the Agent's ``HookRegistry``."""

    _HOOK_MAP = {
        "before_agent": EvaluationPhase.BEFORE_AGENT,
        "after_model": EvaluationPhase.AFTER_MODEL,
        "after_tool": EvaluationPhase.AFTER_TOOL,
        "after_agent": EvaluationPhase.AFTER_AGENT,
    }

    def __init__(self, runner):
        """Bind the evaluator and initialize reports retained for this bridge.

        Args:
            runner: Object exposing async ``run(EvaluationBundle)``; for example,
            an ``EvaluationRunner`` configured with extraction evaluators.

        Returns:
            ``None``. The bridge starts with no reports and no registered hook IDs.

        Example:
            ``bridge = AgentEvaluationBridge(runner)`` binds the runner before
            ``bridge.install(agent.hooks)``."""
        self.runner = runner
        self._reports: dict[str, list] = {}
        self._installed = set()

    def install(self, hooks) -> None:
        """Register one observer for each supported Agent HookRegistry phase.

        Args:
            hooks: Hook registry exposing ``on(phase, callback)``; for example,
            ``agent.hooks`` from a ``ReactAgent``.

        Returns:
            ``None`` after registering observers for before-agent, after-model,
            after-tool, and after-agent phases.

        Raises:
            ValueError: If this same bridge is installed on the same registry
            object a second time.

        Example:
            ``bridge.install(agent.hooks)`` starts collecting bundles for each
            invocation lifecycle phase."""
        identity = id(hooks)
        if identity in self._installed:
            raise ValueError("evaluation bridge is already installed on this HookRegistry")
        for hook_phase, evaluation_phase in self._HOOK_MAP.items():
            hooks.on(hook_phase, self._callback(evaluation_phase))
        self._installed.add(identity)

    def reports(self, run_id: str | None = None):
        """Return in-memory evaluation reports for one run or every observed run.

        Args:
            run_id: Optional invocation/run identity, such as ``"run-1"``.
            ``None`` requests all runs.

        Returns:
            With a run ID, a tuple of reports for that run, such as
            ``(report,)``. Without one, a mapping from run IDs to report tuples,
            such as ``{"run-1": (report,)}``.

        Example:
            ``reports = bridge.reports("run-1")`` reads only the reports
            emitted by that extraction invocation."""
        if run_id is not None:
            return tuple(self._reports.get(run_id, ()))
        return {key: tuple(value) for key, value in self._reports.items()}

    def summary(self, *, issue_limit: int = 20) -> dict:
        """Build a bounded JSON-ready aggregate of retained evaluation findings.

        Hook reports stay in memory for inspection; this summary limits persisted
        issue details while keeping exact phase, decision, and finding counts.

        Args:
            issue_limit: Maximum non-pass findings included in ``issues``; for
            example, ``10`` for a durable chapter report.

        Returns:
            Mapping with ``schema_version``, overall ``decision``, ``report_count``,
            phase/decision/finding counts, bounded ``issues``, and
            ``issues_truncated``. With one passing before-agent report it contains
            ``{"decision": "pass", "report_count": 1, "issues": []}`` plus counts.

        Raises:
            ValueError: If ``issue_limit`` is negative.

        Example:
            ``payload = bridge.summary(issue_limit=10)`` produces a bounded
            projection suitable for a chapter audit report."""

        if issue_limit < 0:
            raise ValueError("issue_limit must be non-negative")
        reports = [report for items in self._reports.values() for report in items]
        phase_counts = Counter(report.phase.value for report in reports)
        decision_counts = Counter(report.decision for report in reports)
        finding_counts = Counter(
            finding.status.value
            for report in reports
            for finding in report.findings
        )
        issues = []
        issue_count = 0
        for report in reports:
            for finding in report.findings:
                if finding.status.value == "pass":
                    continue
                issue_count += 1
                if len(issues) < issue_limit:
                    issues.append({
                        "phase": report.phase.value,
                        "evaluator_id": finding.evaluator_id,
                        "dimension": finding.dimension,
                        "status": finding.status.value,
                        "required": finding.required,
                        "message": finding.message[:500],
                    })
        decision = (
            "fail" if decision_counts["fail"]
            else "warn" if decision_counts["warn"]
            else "pass"
        )
        return {
            "schema_version": 1,
            "decision": decision,
            "report_count": len(reports),
            "phase_counts": dict(sorted(phase_counts.items())),
            "decision_counts": dict(sorted(decision_counts.items())),
            "finding_counts": dict(sorted(finding_counts.items())),
            "issues": issues,
            "issues_truncated": max(0, issue_count - len(issues)),
        }

    def _callback(self, phase):
        """Create the async HookRegistry adapter for one evaluation phase.

        Args:
            phase: Phase selected from ``_HOOK_MAP``, such as
            ``EvaluationPhase.AFTER_TOOL``.

        Returns:
            Async callback accepting a ``HookCtx`` and returning ``None`` after
            awaiting the runner, storing its report under the run ID, and setting
            ``ctx.evaluation_reports`` to that run's report tuple.

        Example:
            ``callback = bridge._callback(EvaluationPhase.AFTER_TOOL)`` creates
            the observer that records tool status and capability identity."""
        async def callback(ctx):
            """Evaluate one HookCtx and attach reports accumulated for its run.

            Args:
                ctx: HookCtx delivered by the Agent after a tool completes; the after-tool case carries the selected tool call (for example, ``call-17`` / ``search_chapter``) and its result.
                carries the tool call, result, and call context.

            Returns:
                ``None`` after awaiting ``runner.run(bundle)`` and setting
                ``ctx.evaluation_reports`` to a tuple including the new report.

            Example:
                ``await callback(after_tool_ctx)`` adds the tool outcome to the
                report tuple for the current run."""
            bundle = self._bundle(phase, ctx)
            report = await self.runner.run(bundle)
            self._reports.setdefault(bundle.run_id, []).append(report)
            ctx.evaluation_reports = tuple(self._reports[bundle.run_id])
            return None

        return callback

    def _bundle(self, phase, ctx):
        """Project one hook phase into the immutable EvaluationBundle contract.

        Args:
            phase: Phase being evaluated, such as ``EvaluationPhase.AFTER_TOOL``.
            ctx: Phase-specific mutable ``HookCtx`` produced by the Agent runner; for ``AFTER_TOOL`` it includes the current ``search_chapter`` call and its completed result.
            An after-tool context includes the tool call and result.

        Returns:
            ``EvaluationBundle`` with run, novel, chapter, and world identity plus
            phase-specific artifacts. For after-tool, ``artifacts["tool"]`` has
            name, status, error code, and capability ID.

        Example:
            ``bundle = bridge._bundle(EvaluationPhase.AFTER_TOOL, after_tool_ctx)``
            records ``save_note`` success or pause under its run identity."""
        agent = ctx.agent
        run_state = ctx.get("run_state")
        invocation = ctx.get("invocation")
        run_id = str(getattr(run_state, "run_id", "") or getattr(invocation, "invocation_id", ""))
        artifacts: dict[str, Any] = {}

        if phase == EvaluationPhase.BEFORE_AGENT:
            content = str(getattr(getattr(invocation, "message", None), "content", ""))
            artifacts["invocation"] = {
                "mode": str(getattr(invocation, "mode", "")),
                "content_chars": len(content),
                "content_digest": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            }
        elif phase == EvaluationPhase.AFTER_MODEL:
            response = ctx.get("response")
            message = ctx.get("message")
            artifacts["model_output"] = {
                "has_content": bool(str(getattr(message, "content", "")).strip()),
                "tool_calls": len(getattr(message, "tool_calls", ()) or ()),
                "finish_reason": str(getattr(response, "finish_reason", "") or ""),
            }
            artifacts["usage"] = _usage(getattr(response, "usage", None))
        elif phase == EvaluationPhase.AFTER_TOOL:
            tool_call = ctx.get("tool_call")
            tool_result = ctx.get("tool_result")
            call_context = ctx.get("tool_call_context")
            artifacts["tool"] = {
                "name": str(getattr(tool_call, "name", "")),
                "status": str(getattr(tool_result, "status", "")),
                "error_code": str(getattr(tool_result, "error_code", "") or ""),
                "capability_id": str(getattr(call_context, "capability_id", "")),
            }
        elif phase == EvaluationPhase.AFTER_AGENT:
            result = ctx.get("result")
            output = dict(getattr(result, "output", {}) or {})
            changes = output.get("changes", ()) or ()
            artifacts["agent_result"] = {
                "status": str(getattr(result, "status", "")),
                "iterations": int(getattr(result, "iterations", 0) or 0),
                "change_counts": dict(Counter(type(item).__name__ for item in changes)),
                # `EntityUpdated` alone cannot distinguish a versioned state change
                # from a summary rewrite, which is the whole difference the update
                # path turns on (doc/issue/0808-update-path.md).
                "update_shape": summarize_update_shape(changes),
                "window_policy": output.get("window_policy", {}),
                "error_code": str(getattr(getattr(result, "error", None), "code", "") or ""),
            }
            artifacts["usage"] = _usage(getattr(result, "usage", None))

        active_world_ids = tuple(getattr(agent, "active_world_ids", ()) or ())
        primary_world_id = str(
            getattr(agent, "primary_world_id", "") or getattr(agent, "world_id", "") or ""
        )
        chapter_id = str(
            getattr(invocation, "metadata", {}).get("chapter_id", "")
            if invocation is not None else ""
        )
        return EvaluationBundle(
            phase=phase,
            run_id=run_id or "unbound-run",
            novel_id=str(getattr(agent, "novel_id", "") or ""),
            chapter_id=chapter_id,
            primary_world_id=primary_world_id,
            active_world_ids=active_world_ids or ((primary_world_id,) if primary_world_id else ()),
            artifacts=artifacts,
            metadata={"agent_id": str(getattr(getattr(agent, "profile", None), "agent_id", ""))},
        )


def _usage(value) -> dict[str, int]:
    """Normalize SDK usage objects and mappings for evaluation artifacts.

    Args:
        value: Provider usage object, numeric mapping, or ``None``. A mapping
        example is ``{"prompt_tokens": 20, "completion_tokens": 5}``.

    Returns:
        Integer counters. Mapping inputs retain numeric keys; SDK objects map
        ``prompt_tokens`` and ``completion_tokens`` to ``prompt`` and
        ``completion``. ``None`` returns ``{}``.

    Example:
        ``_usage({"prompt_tokens": 20, "completion_tokens": 5})`` returns
        ``{"prompt_tokens": 20, "completion_tokens": 5}`` for the bundle."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return {
            str(key): int(item or 0)
            for key, item in value.items()
            if isinstance(item, (int, float))
        }
    result = {}
    for source, target in (
        ("prompt_tokens", "prompt"),
        ("completion_tokens", "completion"),
        ("cache_hit_tokens", "cache_hit"),
        ("cache_miss_tokens", "cache_miss"),
    ):
        item = getattr(value, source, None)
        if item is not None:
            result[target] = int(item)
    return result
