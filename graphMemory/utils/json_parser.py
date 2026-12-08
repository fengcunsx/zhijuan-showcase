"""JSON parser — shared utility for parsing LLM responses.

Handles markdown code blocks, Chinese punctuation, trailing commas,
// comments, and natural-language wrappers around JSON blocks.

For LLM invoke + parse + retry, use invoke_and_parse_json() from
graphMemory.agent.llm_factory.
"""

import json
import logging
import re

logger = logging.getLogger(__name__)


def parse_json_response(raw_text: str) -> dict:
    """Parse JSON from LLM response, handling markdown code blocks and common errors.

    Args:
        raw_text: ``str``

    Returns:

        ``dict`` value

    Example:
        ``result = parse_json_response(raw_text="林越在雨夜找到旧钥匙，决定返回旧城。")``"""
    text = raw_text.strip()
    # Handle ```json or ``` code blocks
    if text.startswith("```json"):
        end = text.find("```", 7)
        if end != -1:
            text = text[7:end].strip()
    elif text.startswith("```"):
        end = text.find("```", 3)
        if end != -1:
            text = text[3:end].strip()

    # Try strict parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fix common LLM JSON errors and retry
    text = text.replace("，", ",")           # Chinese full-width comma → ASCII comma
    text = re.sub(r",\s*(\}|\])", r"\1", text)  # trailing commas
    text = re.sub(r"//[^\n]*", "", text)        # // comments
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # LLM may have prepended/appended natural-language text.
    # Extract the first { ... } JSON object substring.
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start >= 0 and brace_end > brace_start:
        inner = text[brace_start:brace_end + 1]
        inner = inner.replace("，", ",")
        inner = re.sub(r",\s*(\}|\])", r"\1", inner)
        inner = re.sub(r"//[^\n]*", "", inner)
        try:
            return json.loads(inner)
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Failed to parse JSON from: {text[:300]}")
