"""Provider tool-name translation; durable and permission identities stay canonical."""

from dataclasses import dataclass, replace
import hashlib
import re
from typing import Mapping

from agent.model import ModelError, ModelRequest, ModelResponse


@dataclass(frozen=True)
class ProviderToolNames:
    """Request-local bijection for schemas, historical calls, and returned calls.

    Aliases are deterministic, ASCII, and at most 64 characters. Names already
    satisfying the provider grammar remain unchanged unless they collide with an
    encoded name; collisions fail closed before a request. Tool-call names are
    restored before runner persistence; aliases never become permission identities.
    """

    encoded: Mapping[str, str]
    decoded: Mapping[str, str]

    @classmethod
    def for_request(cls, request: ModelRequest) -> "ProviderToolNames":
        """Collect names from declared schemas and previous assistant calls.

        Args:
            request: Canonical model request, including any closed tool history.

        Returns:
            Reversible translation for this request only.

        Raises:
            ModelError: Two canonical names map to the same provider name.
        """
        names = {str(tool["function"]["name"]) for tool in request.tools}
        names.update(call.name for message in request.messages for call in message.tool_calls)
        encoded = {name: _alias(name) for name in names}
        decoded = {alias: name for name, alias in encoded.items()}
        if len(decoded) != len(encoded):
            raise ModelError("tool_name_collision", "Provider tool names collide")
        return cls(encoded, decoded)

    def request(self, request: ModelRequest) -> ModelRequest:
        """Encode schemas and historical calls together without changing arguments.

        Args:
            request: Canonical request used to build this mapping.

        Returns:
            A new wire request; original messages and schemas are untouched.
        """
        tools = tuple({**tool, "function": {**tool["function"],
                      "name": self.encoded[str(tool["function"]["name"])]}} for tool in request.tools)
        messages = tuple(replace(message, tool_calls=tuple(
            replace(call, name=self.encoded[call.name]) for call in message.tool_calls)) for message in request.messages)
        return replace(request, tools=tools, messages=messages)

    def response(self, response: ModelResponse) -> ModelResponse:
        """Restore canonical names before runner dispatch or checkpoint persistence.

        Args:
            response: Normalized provider response to this mapping's request.

        Returns:
            Equivalent response with known aliases restored. Unknown names stay
            unchanged so ToolRuntime can deny them against the current ToolView
            and return unknown_tool to the model. This grants no capability.
        """
        calls = tuple(replace(call, name=self.decoded.get(call.name, call.name)) for call in response.message.tool_calls)
        return replace(response, message=replace(response.message, tool_calls=calls))

    def undeclared_names(self, response: ModelResponse) -> tuple[str, ...]:
        """Return raw unmapped names for the assembly-owned diagnostic boundary.

        Returns:
            Names in response order, without changing calls or authorization.
            Callers must redact before truncating or writing these diagnostics.
        """
        return tuple(call.name for call in response.message.tool_calls if call.name not in self.decoded)


def _alias(name: str) -> str:
    """Produce a stable provider-compatible name; caller owns collision detection.

    Args:
        name: Canonical tool name, including names outside the provider grammar.

    Returns:
        Existing valid name, or a readable prefix plus truncated SHA-256 suffix,
        at most 64 characters. The digest is not a uniqueness proof:
        ProviderToolNames.for_request rejects collisions before sending anything.
    """
    if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
        return name
    readable = re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:43]
    return readable + "_" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:20]
