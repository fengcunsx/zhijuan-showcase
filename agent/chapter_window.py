"""Deterministic bounded chapter context used by MemoryAgent."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypedDict

from agent.context import ContextManager


class ChapterWindowItem(TypedDict):
    """JSON-safe durable shape for one chapter's prompt projection.

    Example:
        A projection for the chapter that introduced an alias can be stored as
        ``{"chapter": "ch.00012", "text": "Lin finds the brass key.",
        "log": "entity: Lin; alias: Lin Yue", "has_text": True,
        "world_ids": ["W0"]}``.

    Attributes:
        chapter: Chapter identifier. Shape: ``str``; e.g. ``"ch.00012"``.
        text: Chapter prose retained in the prompt window. Shape: ``str``; e.g.
            ``"Lin finds the brass key."``.
        log: Durable entity/event projection for the chapter. Shape: ``str``;
            e.g. ``"entity: Lin; alias: Lin Yue"``.
        has_text: Whether the row contains retained prose. Shape: ``bool``;
            ``True`` for a chapter with source text.
        world_ids: Worlds represented by the chapter. Shape: ``list[str]``;
            e.g. ``["W0"]`` for a single-world novel.
    """

    chapter: str
    text: str
    log: str
    has_text: bool
    world_ids: list[str]


WindowMessage = tuple[dict[str, str], str]


@dataclass(frozen=True)
class ChapterWindowPolicy:
    """Independent prose/log horizons plus their shared hard token ceiling.

    Example:
        ``policy = ChapterWindowPolicy("W0", raw_text_k=2, entity_log_k=8, pinned_token_cap=4000)``.

    Attributes:
        primary_world_id: Novel's primary world. Shape: ``str``; e.g.
            ``"W0"`` for a single-world novel.
        raw_text_k: Number of recent chapters whose prose stays in context.
            Shape: non-negative ``int``; e.g. ``2``.
        entity_log_k: Number of recent chapter entity logs retained. Shape:
            non-negative ``int``; e.g. ``8``.
        pinned_token_cap: Hard token ceiling for all pinned projections. Shape:
            positive ``int``; e.g. ``4000``.

    Args:
        primary_world_id: Primary world ID; e.g. ``primary_world_id="W0"``.
        raw_text_k: Raw prose horizon; e.g. ``raw_text_k=2`` recent chapters.
        entity_log_k: Entity-log horizon; e.g. ``entity_log_k=8`` chapters.
        pinned_token_cap: Maximum total pinned prompt tokens; e.g.
            ``pinned_token_cap=4000``.
    """

    primary_world_id: str
    raw_text_k: int
    entity_log_k: int
    pinned_token_cap: int

    def __post_init__(self) -> None:
        """Require non-negative horizons and a positive hard token limit.

            Returns:
                Returns ``None`` when the policy values pass validation.

                None when the configured policy is valid.

            Raises:
                ValueError: If either horizon is negative/non-integer or the token cap
                is not a positive integer.

            Example:
            ``ChapterWindowPolicy("W0", raw_text_k=2, entity_log_k=8, pinned_token_cap=4000)`` keeps prose for two recent chapters, logs for eight, and enforces the shared 4,000-token hard cap.
        """
        if not isinstance(self.raw_text_k, int) or self.raw_text_k < 0:
            raise ValueError("raw_text_k must be a non-negative integer")
        if not isinstance(self.entity_log_k, int) or self.entity_log_k < 0:
            raise ValueError("entity_log_k must be a non-negative integer")
        if not isinstance(self.pinned_token_cap, int) or self.pinned_token_cap <= 0:
            raise ValueError("pinned_token_cap must be a positive integer")


class ChapterWindow:
    """Own normalization, horizon eviction, token capping, and prompt projection.

        Knowledge evicted here is not deleted from the graph.  This component owns
        only the bounded model-facing projection, so the first hard-cap tier removes
        raw prose and the second removes the oldest durable-log projection.

    Example:
        ``window = ChapterWindow(policy, count_tokens=len)``.

    Args:
        policy: Per-novel retention and hard-cap policy. Shape:
            ``ChapterWindowPolicy``; e.g. a policy for primary world ``W0``.
        count_tokens: Token counter for projected message text. Shape:
            ``Callable[[str], int]``; e.g. ``len`` in deterministic tests.
        initial: Rows to normalize before first use. Shape:
            ``Iterable[Mapping[str, Any]]``; e.g. recent chapter rows containing
            ``chapter``, ``text``, ``log``, and ``world_ids``.
    """

    def __init__(
        self,
        policy: ChapterWindowPolicy,
        *,
        count_tokens: Callable[[str], int],
        initial: Iterable[Mapping[str, Any]] = (),
    ) -> None:
        """Normalize initial chapter rows and immediately enforce policy limits.

            Args:
                policy: Prose/log horizons and pinned-token ceiling; e.g. a ``W0``
                    policy retaining two prose chapters and eight logs.
                count_tokens: Callable used for the hard-cap check; e.g. ``len`` in
                    deterministic tests.
                initial: Prior normalized-source rows; e.g.
                    ``[{"chapter": "ch.00011", "text": "Lin enters the cellar.", "log": "Lin entered the cellar.", "world_ids": ["W0"]}]``.

            Returns:
                Returns ``None``; initializes the normalized chapter rows and enforces the configured horizons and token ceiling.

                None; normalized entries are available in ``items``.

            Example:
                With that row, ``ChapterWindow(policy, count_tokens=len, initial=rows)`` retains its prose and log when they fit the policy; ``window.messages()`` labels their messages ``chapter-text`` and ``entity-log`` respectively.
        """
        self.policy = policy
        self._count_tokens = count_tokens
        self.items: list[ChapterWindowItem] = [
            self._normalize(item) for item in initial if self._chapter(item)
        ]
        self.enforce()

    @staticmethod
    def _chapter(item: Mapping[str, Any]) -> str:
        """Return a stripped chapter identifier from a row mapping.

        Args:
            item: Source chapter row, which may contain a padded ``chapter``
                value; e.g. ``{"chapter": " ch.00012 "}``.

        Returns:
            Shape: ``str``; the example row returns ``"ch.00012"``.

            Stripped chapter string, or empty string when absent.

        Example:
            ``ChapterWindow._chapter({"chapter": " ch.00012 "})`` returns
            ``"ch.00012"`` after trimming whitespace.
        """
        return str(item.get("chapter", "")).strip()

    def _normalize(self, item: Mapping[str, Any]) -> ChapterWindowItem:
        """Project a source row to the window's normalized durable shape.

        Args:
            item: Source row for one chapter. Shape: ``Mapping[str, Any]``;
                e.g. ``{"chapter": "ch.00012", "text": "Lin finds a key.",
                "log": "entity: Lin", "world_ids": ["W0"]}``.

        Returns:
            Shape: ``ChapterWindowItem``; the example row is normalized with
            string fields, ``has_text=True``, and ``world_ids=["W0"]``.

            New ``ChapterWindowItem`` mapping with strings, boolean, and world ID list.

        Example:
            ``window._normalize({"chapter": "ch.00012", "text": "Lin finds a key.", "log": "entity: Lin", "world_ids": ["W0"]})`` returns that chapter's normalized five-field projection.
        """
        return {
            "chapter": self._chapter(item),
            "text": str(item.get("text", "")),
            "log": str(item.get("log", "")),
            "has_text": bool(item.get("has_text", True)),
            "world_ids": [
                str(world_id)
                for world_id in (
                    item.get("world_ids") or [self.policy.primary_world_id]
                )
            ],
        }

    def append(
        self,
        *,
        chapter: str,
        text: str,
        log: str,
        world_ids: Sequence[str],
    ) -> None:
        """Append one chapter projection and evict content outside configured bounds.

            Args:
                chapter: Chapter being added; e.g. ``"ch.00012"``.
                text: Raw prose to expose in the bounded window; e.g.
                    ``"Lin finds the brass key in the cellar."``.
                log: Durable entity/event facts for this chapter; e.g.
                    ``"Lin owns the brass key."``.
                world_ids: Worlds represented in the chapter; e.g. ``("W0",)``
                    for a single-world novel.

            Returns:
                Returns ``None`` after appending the chapter row and enforcing the window policy.

                None; mutates ``items`` and applies both horizon and token-cap rules.

            Example:
                ``window.append(chapter="ch.00012", text="Lin finds the brass key in the cellar.", log="Lin owns the brass key.", world_ids=("W0",))`` adds the chapter projection and immediately reapplies the configured horizon and token cap.
        """
        self.items.append({
            "chapter": chapter,
            "text": text,
            "log": log,
            "has_text": True,
            "world_ids": list(world_ids),
        })
        self.enforce()

    def enforce(self) -> None:
        "Apply each world's horizons, then the shared hard token cap.\n\n        Returns:\n            Returns ``None`` after trimming rows to the per-world horizons and pinned token cap.\n\n            None; prunes entries and may drop raw text before oldest logs.\n\n        Raises:\n            AssertionError: If the resulting pinned content still exceeds the hard cap.\n\n        Example:\n            ``window.enforce()``.\n        "

        self.items = [
            self._normalize(item) for item in self.items if self._chapter(item)
        ]
        keep_indices: set[int] = set()
        text_indices: set[int] = set()
        all_worlds = sorted({
            world_id for item in self.items for world_id in item["world_ids"]
        })
        for world_id in all_worlds:
            indices = [
                index
                for index, item in enumerate(self.items)
                if world_id in item["world_ids"]
            ]
            if self.policy.entity_log_k:
                keep_indices.update(indices[-self.policy.entity_log_k :])
            if self.policy.raw_text_k:
                text_indices.update(indices[-self.policy.raw_text_k :])

        text_chapters = {self.items[index]["chapter"] for index in text_indices}
        self.items = [
            item for index, item in enumerate(self.items) if index in keep_indices
        ]
        for item in self.items:
            item["has_text"] = item["chapter"] in text_chapters

        while self.token_count() > self.policy.pinned_token_cap:
            victim = next((item for item in self.items if item["has_text"]), None)
            if victim is not None:
                victim["has_text"] = False
            elif self.items:
                self.items.pop(0)
            else:
                break

        if self.token_count() > self.policy.pinned_token_cap:
            raise AssertionError("pinned chapter context exceeded its hard cap")

    def messages(self) -> Iterator[WindowMessage]:
        """Yield model-facing messages with their projection-kind labels.

        Yields:
            ``(message, kind)`` pairs for retained prose and its entity log.
            Each message is a provider-style user mapping with string ``role`` and
            ``content`` values; kinds are ``"chapter-text"`` and ``"entity-log"``.

        Example:
            For chapter ``ch.00012`` with retained text ``"Lin finds a key."`` and
            log ``"entity: Lin"``, iterating the window yields the labeled chapter
            text message followed by the labeled entity-log message.
        """
        for item in self.items:
            if item["has_text"]:
                yield ({
                    "role": "user",
                    "content": f"【{item['chapter']} 原文】\n{item['text']}",
                }, "chapter-text")
            yield ({"role": "user", "content": item["log"]}, "entity-log")

    def token_count(self) -> int:
        """Count tokens over all currently projected prompt messages.

            Returns:
                Returns the sum of injected token counts over the messages currently yielded by ``messages()``.

                Non-negative integer sum from the injected ``count_tokens`` callable.

            Example:
                ``count = window.token_count()``.
        """
        return sum(
            self._count_tokens(message["content"])
            for message, _kind in self.messages()
        )

    def load_into(self, context: ContextManager) -> None:
        """Append projected messages to a context manager as pinned records.

            Args:
                context: Agent context that receives each prompt projection as a
                    pinned record; e.g. the ``ContextManager`` used by a
                    ``MemoryAgent`` chapter run.

            Returns:
                Returns ``None`` after adding the window messages to the context as pinned records.

                None; appends each projected message to the supplied context.

            Raises:
                AssertionError: If current pinned content exceeds the configured cap.

            Example:
                ``window.load_into(memory_agent.cm)`` appends the retained chapter
                prose and entity-log messages as pinned context records.
        """
        if self.token_count() > self.policy.pinned_token_cap:
            raise AssertionError("cannot load pinned chapter context above hard cap")
        for message, kind in self.messages():
            context.add_pinned(message, kind=kind)

    def export(self) -> list[dict[str, Any]]:
        """Return the established JSON-safe compatibility shape.

        Returns:
            Shape: ``list[ChapterWindowItem]`` containing copied chapter rows.

            For one retained chapter, the result contains a copied mapping such
            as ``{"chapter": "ch.00012", "text": "Lin finds a key.",
            "log": "entity: Lin", "has_text": True, "world_ids": ["W0"]}``.

        Example:
            ``window.export()`` returns the normalized rows currently retained
            after horizon and token-cap eviction.
        """

        return [dict(item) for item in self.items]


__all__ = [
    "ChapterWindow",
    "ChapterWindowItem",
    "ChapterWindowPolicy",
    "WindowMessage",
]
