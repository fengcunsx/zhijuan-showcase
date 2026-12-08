"""Injected redaction policy shared by provider diagnostics and terminal output."""

from dataclasses import dataclass, field
import json
from typing import Mapping


@dataclass(frozen=True)
class SecretRedactor:
    """Snapshot of known secret values; never serialize this object into records."""

    values: tuple[str, ...] = field(default=(), repr=False)

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "SecretRedactor":
        """Capture secret values from an explicitly supplied environment snapshot.

        Args:
            environment: Composition-owned environment; this method reads no globals.

        Returns:
            Longest-first raw/trimmed values for credential-named variables, including
            JSON-escaped forms so quotes/newlines cannot bypass transcript redaction.
        """
        values = {part for key, value in environment.items()
                  if any(word in key.upper() for word in ("KEY", "TOKEN", "PASSWORD", "SECRET"))
                  for part in (value, value.strip()) if part}
        values.update(json.dumps(v, ensure_ascii=False)[1:-1] for v in tuple(values))
        return cls(tuple(sorted(values, key=len, reverse=True)))

    def redact(self, text: str) -> str:
        """Remove known secrets and the hidden-provider-field label from output.

        Args:
            text: Plain console/diagnostic text or serialized transcript JSON.

        Returns:
            Sanitized text; input and policy remain unchanged.
        """
        for value in self.values:
            text = text.replace(value, "[redacted]")
        return text.replace("reasoning_content", "[redacted]")
