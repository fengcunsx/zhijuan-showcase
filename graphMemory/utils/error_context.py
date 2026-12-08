"""Structured error context for LLM-callable failures.

When an LLM invocation fails (parse error, empty response, API error etc.),
construct an LLMErrorContext so the upper-layer LLM can see what went wrong
and improve its request on retry.
"""

import json
import logging
from dataclasses import asdict, dataclass

logger = logging.getLogger(__name__)

# ── Dataclass ──


@dataclass
class LLMErrorContext:
    """Bounded, structured description of one failed LLM operation.

    Attributes:
        step: ``str`` pipeline step, e.g. ``"extract_entities"`` when graph
        extraction receives a malformed model response.
        error_type: ``str`` stable category, such as ``"parse_error"`` for
        invalid JSON or ``"api_error"`` for a failed merge-judge call.
        prompt_snippet: ``str`` first 500 prompt characters sent for entity
        extraction, followed by an ellipsis if truncated.
        response_snippet: ``str`` first 500 raw response characters, empty
        when no response was received.
        error_detail: ``str`` parser/provider detail, e.g. ``"Expecting ',' delimiter"``.
        suggestion: ``str`` recovery guidance tailored to the failure, such as
        checking whether the extraction response followed its JSON schema.

    Example:
        If entity extraction returns malformed JSON, the context keeps the
        pipeline step, bounded prompt/response excerpts, parser message, and
        repair guidance together for structured logging::

        ctx = new_parse_error(
        "extract_entities",
        'Return entities as JSON: {"entities": []}',
        '{"entities": [}',
        "Expecting value at line 1 column 15",
        )
        assert ctx.error_type == "parse_error"
        assert ctx.response_snippet == '{"entities": [}'

    Args:
        step: ``str`` graph pipeline stage, e.g. ``"extract_entities"``.
        error_type: ``str`` stable error category, e.g. ``"parse_error"``.
        prompt_snippet: ``str`` bounded excerpt of the entity-extraction prompt.
        response_snippet: ``str`` bounded raw model response, possibly empty.
        error_detail: ``str`` parser or provider detail presented to the caller.
        suggestion: ``str`` recovery instruction for correcting or retrying the call."""
    step: str           # e.g. "extract_entities", "extract_relations", "entity_merge"
    error_type: str     # "parse_error" | "empty_response" | "unexpected_format" | "api_error"
    prompt_snippet: str # first ~500 chars of the prompt sent to the LLM
    response_snippet: str  # first ~500 chars of the raw LLM response
    error_detail: str   # exception message or specific failure description
    suggestion: str     # concrete suggestion for how the caller could fix the request

    def to_dict(self) -> dict:
        """Serialize the error context to its six-field dictionary shape.

        Returns:
            ``dict[str, str]`` with the six dataclass fields. For the malformed
            extraction response, ``payload["error_type"]`` is ``"parse_error"``
            and ``payload["response_snippet"]`` is ``'{"entities": [}'``.

        Example:
            ``payload = ctx.to_dict()`` returns the JSON-ready error fields for the entity extraction retry/logging path."""
        return asdict(self)

    def to_json(self) -> str:
        """Serialize the error context as a Unicode-preserving JSON string.

        Returns:
            Unicode-preserving JSON ``str`` containing the same six fields;
            for the malformed extraction example it includes
            ``"step":"extract_entities"`` and ``"error_type":"parse_error"``.

        Example:
            ``line = ctx.to_json()`` produces the single JSON log payload for ``log_error``."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


# ── Factory helpers ──


def new_parse_error(step: str, prompt: str, raw_response: str, error_detail: str) -> LLMErrorContext:
    """Build context for a response that could not be parsed.

    Args:
        step: ``str`` pipeline identifier, e.g. ``"extract_entities"``.
        prompt: ``str`` full extraction instruction submitted to the model.
        raw_response: ``str`` unparsed response, e.g. ``'{"entities": [}'``.
        error_detail: ``str`` parser failure, e.g.
        ``"Expecting value at line 1 column 15"``.

    Returns:
        ``LLMErrorContext`` with ``error_type="parse_error"``, at most 500
        characters from each input, and JSON-repair guidance.

    Example:
        ``ctx = new_parse_error("extract_entities", prompt, '{"entities": [}', "Expecting value at line 1 column 15")`` contains the malformed response excerpt and parse guidance."""
    return LLMErrorContext(
        step=step,
        error_type="parse_error",
        prompt_snippet=_snip(prompt),
        response_snippet=_snip(raw_response),
        error_detail=error_detail,
        suggestion=(
            "LLM 返回了无法解析的 JSON。检查以下几点："
            "1) 是否在 JSON 前后包含 markdown 代码块标记（```json），这些会被自动处理 "
            "2) JSON 中是否包含中文全角逗号或注释，这些也会自动修复 "
            "3) 如果仍然失败，可能是 LLM 输出格式与要求偏差过大，考虑简化输出 schema"
        ),
    )


def new_empty_response(step: str, prompt: str) -> LLMErrorContext:
    """Build context for a model call that returned no usable response.

    Args:
        step: ``str`` pipeline identifier, e.g. ``"extract_entities"``.
        prompt: ``str`` full extraction prompt submitted to the model.

    Returns:
        ``LLMErrorContext`` with ``error_type="empty_response"`` and an empty
        ``response_snippet`` so callers can distinguish no output from bad JSON.

    Example:
        ``ctx = new_empty_response("extract_entities", 'Return {"entities": []} for ch.00012.')`` has ``response_snippet == ""`` and guidance to check API reachability, prompt content, or safety filtering."""
    return LLMErrorContext(
        step=step,
        error_type="empty_response",
        prompt_snippet=_snip(prompt),
        response_snippet="",
        error_detail="LLM returned empty or None response",
        suggestion=(
            "LLM 返回了空响应。检查："
            "1) API 是否可达，key 是否有效 "
            "2) prompt 是否有意义（非空、格式正确） "
            "3) 是否触发了 API 的内容安全过滤"
        ),
    )


def new_unexpected_format(step: str, prompt: str, raw_response: str,
                          expected: str, actual: str) -> LLMErrorContext:
    """Build context for a response of the wrong top-level format.

    Args:
        step: ``str`` pipeline step, e.g. ``"entity_merge"``.
        prompt: ``str`` merge-judge prompt requesting a JSON object.
        raw_response: ``str`` model output, e.g. ``"I think these are the same entity."``.
        expected: ``str`` expected top-level format, e.g. ``"JSON object"``.
        actual: ``str`` observed format, e.g. ``"plain text"``.

    Returns:
        ``LLMErrorContext`` with ``error_type="unexpected_format"`` and an
        ``error_detail`` comparison such as ``"Expected JSON object, got plain text"``.

    Example:
        ``ctx = new_unexpected_format("entity_merge", prompt, "I think these are the same entity.", "JSON object", "plain text")`` captures the format mismatch for the merge-judge retry."""
    return LLMErrorContext(
        step=step,
        error_type="unexpected_format",
        prompt_snippet=_snip(prompt),
        response_snippet=_snip(raw_response),
        error_detail=f"Expected {expected}, got {actual}",
        suggestion=(
            f"LLM 返回了非预期格式。期望 {expected}，实际得到 {actual}。"
            "检查 prompt 中对输出格式的要求是否足够明确和显式。"
        ),
    )


def new_api_error(step: str, prompt: str, error_detail: str) -> LLMErrorContext:
    """Build context for a provider/API invocation failure.

    Args:
        step: ``str`` pipeline stage, e.g. ``"post_merge_judge"``.
        prompt: ``str`` prompt context, e.g. ``"judge Lin Yue against Lin"``.
        error_detail: ``str`` provider exception text, e.g. ``"rate limited"``.

    Returns:
        ``LLMErrorContext`` with ``error_type="api_error"`` and an empty
        response snippet because the provider call failed before returning text.

    Example:
        ``ctx = new_api_error("post_merge_judge", "judge Lin Yue against Lin", "rate limited")`` identifies the failed deduplication step and carries its prompt excerpt."""
    return LLMErrorContext(
        step=step,
        error_type="api_error",
        prompt_snippet=_snip(prompt),
        response_snippet="",
        error_detail=error_detail,
        suggestion=(
            "API 调用失败（网络、限流、鉴权等原因）。检查："
            "1) API endpoint 和 key 是否正确 "
            "2) 是否触发了 rate limit "
            "3) prompt 是否超出 token 限制"
        ),
    )


# ── Logging ──


def log_error(ctx: LLMErrorContext):
    """Log a structured LLM error as a single JSON line.

    Args:
        ctx: ``LLMErrorContext`` to serialize as one JSON log record, such as
        an ``api_error`` from ``post_merge_judge``.

    Returns:
        ``None``. Emits one error-level record containing ``ctx.to_json()``;
        it does not retry the LLM operation or alter the caller's context.

    Example:
        ``log_error(new_api_error("post_merge_judge", "judge Lin Yue against Lin", "rate limited"))`` emits one structured error log line."""
    logger.error(ctx.to_json())


# ── Internal ──


def _snip(text: str, max_len: int = 500) -> str:
    """Return bounded text with an ellipsis when the value exceeds the limit.

    Args:
        text: ``str`` prompt or raw model response. Entity-extraction errors
        retain only its first 500 characters by default.
        max_len: ``int`` maximum characters before appending ``"…"``, e.g.
        ``100`` when an error log should keep a shorter excerpt.

    Returns:
        ``str`` unchanged when it fits; otherwise the first ``max_len``
        characters followed by one ellipsis. Falsey input returns ``""``.

    Example:
        ``snippet = _snip('{"entities": [}', 100)`` returns the full malformed JSON because it is shorter than the limit; a long extraction prompt is truncated at 500 characters."""
    if not text:
        return ""
    t = str(text)
    return t[:max_len] if len(t) <= max_len else t[:max_len] + "…"
