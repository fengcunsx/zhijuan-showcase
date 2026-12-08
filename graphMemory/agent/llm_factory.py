"""LLM factory — single source of truth for creating ChatOpenAI instances.

Three tiers:
  opus   — deepseek-v4-pro   (heavy reasoning: entity/relation extraction)
  sonnet — deepseek-v4-flash  (pipeline workhorse: dedup/merge/edges/timeline/anchor)
  haiku  — deepseek-v4-flash  (reserved for future cheap model; not used in pipeline yet)

Design rules (from v1.93 baseline + v1.94 post-mortem):
  - json_mode defaults to False — NO response_format, to avoid suppressing thinking
  - enable_thinking defaults to tier config; only explicitly False sends thinking:disabled
  - max_tokens set per tier to prevent truncation (DeepSeek default 4096 is too small)
  - DeepSeek known bug: response_format={"type":"json_object"} + thinking:enabled = conflict
"""

import json
import logging

from langchain_openai import ChatOpenAI
from graphMemory.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    DEEPSEEK_MODEL_HAIKU,
    DEEPSEEK_MODEL_OPUS,
    LLM_MAX_TOKENS_FLASH,
    LLM_MAX_TOKENS_HAIKU,
    LLM_MAX_TOKENS_OPUS,
)
from graphMemory.utils.json_parser import parse_json_response

logger = logging.getLogger(__name__)

# ── Tier configuration ──────────────────────────────────────────────

_TIER_TABLE: dict[str, dict] = {
    "opus": {
        "model": DEEPSEEK_MODEL_OPUS,          # deepseek-v4-pro
        "max_tokens": LLM_MAX_TOKENS_OPUS,     # 16384 — entity extraction needs large output
        "enable_thinking": True,                # heavy reasoning tasks
    },
    "sonnet": {
        "model": DEEPSEEK_MODEL,                # deepseek-v4-flash
        "max_tokens": LLM_MAX_TOKENS_FLASH,     # 8192 — merge/dedup/timeline tasks
        "enable_thinking": True,                # reasoning helps even for medium tasks
    },
    "haiku": {
        "model": DEEPSEEK_MODEL_HAIKU,          # deepseek-v4-flash (reserved, model TBD)
        "max_tokens": LLM_MAX_TOKENS_HAIKU,     # 4096 — lightweight name/summary eval
        "enable_thinking": True,                # kept on for consistency
    },
}

# ── Public API ──────────────────────────────────────────────────────

def create_llm(
    tier: str,
    callbacks=None,
    temperature: float = 0.0,
    enable_thinking: bool | None = None,
    json_mode: bool = False,
) -> ChatOpenAI:
    """Create a ChatOpenAI instance for the given tier.

    Args:
        tier: One of "opus", "sonnet", "haiku"; e.g. ``tier="林越"``.
        callbacks: Optional list of langchain callback handlers (e.g. TokenTracker); e.g. ``callbacks=callbacks``.
        temperature: Model temperature (default 0.0); e.g. ``temperature=0.75``.
        enable_thinking: Override tier default. None = use tier default; e.g. ``enable_thinking=True``.
        False = explicitly disable thinking.
        json_mode: If True, sets response_format={"type":"json_object"}; e.g. ``json_mode=True``.
        Default False — DO NOT use with thinking models (DeepSeek bug).

    Returns:

        Configured ChatOpenAI instance.

    Example:
        ``result = create_llm(tier="tcjbf", callbacks=callbacks, temperature=0.5, enable_thinking=True, json_mode=True)``"""
    cfg = _TIER_TABLE[tier]

    kwargs: dict = {
        "model": cfg["model"],
        "base_url": DEEPSEEK_BASE_URL,
        "api_key": DEEPSEEK_API_KEY,
        "temperature": temperature,
        "max_tokens": cfg["max_tokens"],
        "callbacks": callbacks or [],
    }

    # json_mode: default False — do NOT add response_format
    _json_mode = json_mode if json_mode else cfg.get("json_mode", False)
    if _json_mode:
        kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}

    # enable_thinking: only send thinking:disabled when explicitly False
    # None → don't intervene (let API default, which is thinking=enabled for v4)
    _enable_thinking = (
        enable_thinking if enable_thinking is not None
        else cfg.get("enable_thinking")
    )
    if _enable_thinking is True:
        kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
    elif _enable_thinking is False:
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

    return ChatOpenAI(**kwargs)


def invoke_and_parse_json(
    llm: ChatOpenAI,
    prompt: str,
    max_retries: int = 2,
) -> dict:
    """Invoke LLM, parse JSON response, retry once on parse failure.

    Does NOT use response_format=json_object (must be configured on the LLM
    separately via json_mode=True if desired).  Designed to work with thinking
    models where json_object conflicts with DeepSeek's reasoning.

    Args:
        llm: Configured ChatOpenAI client; provide a model already configured for the desired provider and reasoning mode.
        prompt: Full JSON-request prompt containing the collision candidates or extraction task; e.g. a request to compare 林越 and 林掌柜 using chapter-12 evidence.
        max_retries: Total parse attempts, including the initial call; the default ``2`` permits one retry after invalid JSON.

    Returns:

        Parsed dict from the LLM JSON response.

    Raises:
        ValueError: All retries exhausted — JSON could not be parsed.

    Example:
        ``judgment = invoke_and_parse_json(judge_llm, "Return JSON deciding whether 林越 and 林掌柜 refer to the same entity in chapter 12.", max_retries=2)`` returns a parsed JSON mapping or raises after all attempts fail."""
    last_error = None
    for attempt in range(max_retries):
        try:
            response = llm.invoke(prompt)
            raw = response.content if hasattr(response, "content") else str(response)
            return parse_json_response(raw)
        except (json.JSONDecodeError, ValueError) as e:
            last_error = e
            if attempt < max_retries - 1:
                logger.warning(
                    "JSON parse failed (attempt %d/%d): %s. Retrying...",
                    attempt + 1, max_retries, str(e)[:120],
                )
    raise ValueError(
        f"Failed to parse JSON after {max_retries} attempts: {last_error}"
    )
