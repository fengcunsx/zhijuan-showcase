"""A record selected in the novel's memory viewer for one chat message."""

import json
from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True)
class MemoryReference:
    """Identify a resolved item in the host-bound novel.

    The host verifies a viewer selection before admitting the message. This
    reference stays with the user message across replay and confers no write
    authority. Only the identifiers relevant to the selected kind are set.
    """

    kind: Literal["change", "wiki", "entity", "file"]
    label: str
    chapter: int | None = None
    change_id: str = ""
    path: str = ""
    uid: str = ""
    world_id: str = ""

    def to_dict(self) -> dict:
        """Return the selected item's identifiers and readable label."""
        return {key: value for key, value in asdict(self).items() if value not in (None, "")}

    def as_model_context(self) -> str:
        """Render the lookup context associated with the original user words."""
        data = json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))
        return f"\n\n[所选记忆条目，仅供定位] {data}"
