"""Durable conversation storage for the Agent context plane."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class ConversationRecord:
    """One durable message plus eviction metadata.

        ``pinned`` and ``kind`` are harness-owned metadata and are never sent to the
        model. The message itself keeps the provider-neutral dictionary shape used by
        ToolRuntime and the existing Skill/MemoryAgent integrations.

    Example:
        Retain the chapter question during compression with
        ``ConversationRecord({"role": "user", "content": "Summarize ch.00012."}, pinned=True, kind="chapter-task")``. The pin and kind remain host metadata and are not included in the provider message.

    Attributes:
        message: Provider-neutral message dictionary. Shape:
            ``dict[str, Any]``; e.g. ``{"role": "user", "content":
            "Summarize ch.00012."}``.
        pinned: Whether compression must retain it. Shape: ``bool``; ``True``
            for a chapter instruction that must remain visible.
        kind: Host-side context category. Shape: ``str``; e.g.
            ``"chapter-task"``.

    Args:
        message: Provider message; e.g. ``message={"role": "user",
            "content": "Summarize ch.00012."}``.
        pinned: Retention flag; e.g. ``pinned=True`` for the chapter task.
        kind: Host record category; e.g. ``kind="chapter-task"``.
    """

    message: dict[str, Any]
    pinned: bool = False
    kind: str = "message"

    def __post_init__(self) -> None:
        """Require a dictionary message with a role and non-empty kind.

            Returns:
                Returns ``None`` when ``message`` is a dictionary containing ``role`` and ``kind`` is non-empty.

                None when the record satisfies the durable message contract.

            Raises:
                TypeError: If ``message`` is not a dictionary.
                ValueError: If ``kind`` is empty or the message has no ``role`` key.

            Example:
                ``ConversationRecord({"role": "assistant", "content": "ok"})``.
        """
        if not isinstance(self.message, dict):
            raise TypeError("conversation record message must be a dict")
        if not self.kind:
            raise ValueError("conversation record kind must not be empty")
        if "role" not in self.message:
            raise ValueError("conversation record message requires a role")

    def as_legacy_dict(self) -> dict[str, Any]:
        """Return the compatibility wrapper used by pre-R2 diagnostics.

        Returns:
            Shape: ``dict[str, Any]`` with the compatibility keys ``msg``,
            ``pin``, and ``kind``.

            Mapping with ``msg`` message dictionary, ``pin`` boolean, and ``kind`` string.

        Example:
            For the pinned chapter question, ``record.as_legacy_dict()`` returns
            ``{"msg": {"role": "user", "content": "Summarize ch.00012."},
            "pin": True, "kind": "chapter-task"}``.
        """
        return {"msg": self.message, "pin": self.pinned, "kind": self.kind}


class Conversation:
    """Own only the durable, model-visible conversation history.

    Example:
        A new ``Conversation()`` has zero records; after the user asks
        ``"Summarize ch.00012."``, its message list contains that user message.

    Args:
        records: Existing ordered conversation records to restore. Shape:
            ``Iterable[ConversationRecord]``; e.g. a saved chapter question and
            its assistant response for ``ch.00012``.
    """

    def __init__(self, records: Iterable[ConversationRecord] = ()):
        """Initialize with an optional iterable of already-validated records.

            Args:
                records: Restored records in model-visible order; defaults to
                    empty. Shape: ``Iterable[ConversationRecord]``; e.g. a saved
                    chapter question followed by its assistant response.

            Returns:
                Returns ``None`` after copying the supplied ordered records into the mutable internal history.

                None; stores a mutable internal list.

            Example:
                Restoring ``Conversation([question_record])`` makes
                ``len(conversation) == 1`` and retains the saved question as the
                first model-visible record.
        """
        from agent.journal import ConversationJournal, TransientConversationJournal

        self.journal: ConversationJournal = TransientConversationJournal()
        self._records = list(records)

    @property
    def records(self) -> tuple[ConversationRecord, ...]:
        """Expose the current ordered records as an immutable tuple snapshot.

        Returns:
            Shape: ``tuple[ConversationRecord, ...]``; e.g. after appending the
            user's chapter question and an assistant answer, the snapshot has
            two ordered records.

            Tuple of ``ConversationRecord`` objects.

        Example:
            ``records = conversation.records``.
        """
        return tuple(self._records)

    @property
    def messages(self) -> list[dict[str, Any]]:
        """Return message dictionaries in conversation order.

        Returns:
            Shape: ``list[dict[str, Any]]``; e.g. ``[{"role": "user",
            "content": "Summarize ch.00012."}]`` for a one-message history.

            New list containing each record's message mapping.

        Example:
            ``messages = conversation.messages``.
        """
        return [record.message for record in self._records]

    def append(
        self,
        message: Mapping[str, Any],
        *,
        pinned: bool = False,
        kind: str = "message",
    ) -> ConversationRecord:
        """Append one provider-neutral message with eviction metadata.

        Args:
            message: Provider-neutral message with at least a ``role`` field.
                Shape: ``Mapping[str, Any]``; e.g. ``{"role": "user",
                "content": "Summarize ch.00012."}``.
            pinned: Whether compression must retain this record. Shape:
                ``bool``; set ``True`` for an entity-log message that must stay
                in the active prompt.
            kind: Record category used by prompt projection. Shape: ``str``;
                e.g. ``"user"`` for the chapter question.

        Returns:
            Shape: ``ConversationRecord`` with the supplied message, pin flag,
            and category.

            The validated ``ConversationRecord`` appended to the history.

        Example:
            ``conversation.append({"role": "user", "content": "Summarize ch.00012."}, kind="user")`` returns the appended record with that message and ``pinned=False``.
        """
        record = ConversationRecord(dict(message), pinned=pinned, kind=kind)
        self.journal.change("append", (record,))
        self._records.append(record)
        return record

    def replace(self, records: Iterable[ConversationRecord]) -> None:
        """Replace the complete history with an iterable of records.

            Args:
                records: Ordered records to install, such as a checkpoint's
                    transcript for ``ch.00012``. Shape:
                    ``Iterable[ConversationRecord]``.

            Returns:
                Returns ``None`` after replacing the complete history with the supplied record order.

                None; replaces the internal record list.

            Example:
                After ``conversation.replace(checkpoint_records)``,
                ``conversation.records`` contains the restored checkpoint records
                in the same order.
        """
        replacement = list(records)
        self.journal.change("replace", tuple(replacement))
        self._records = replacement

    def clear(self) -> None:
        """Remove every durable message from this conversation.

            Returns:
                Returns ``None`` after clearing the in-memory record list; ``len(conversation)`` then returns zero.

                None; the record count becomes zero.

            Example:
                ``conversation.clear()``.
        """
        self.journal.change("clear", ())
        self._records.clear()

    def legacy_records(self) -> list[dict[str, Any]]:
        """Read-only-shape compatibility for pre-R2 diagnostics/tests.

        Returns:
            Shape: ``list[dict[str, Any]]`` where each wrapper has ``msg``,
            ``pin``, and ``kind`` keys.

            For a pinned chapter question, the result includes
            ``{"msg": {"role": "user", "content": "Summarize ch.00012."},
            "pin": True, "kind": "chapter-task"}``.

        Example:
            ``conversation.legacy_records()`` projects each stored record into
            the compatibility wrapper while preserving transcript order.
        """

        return [record.as_legacy_dict() for record in self._records]

    def __len__(self) -> int:
        """Return the number of durable conversation records.

            Returns:
                Returns the number of records currently stored; an empty or cleared conversation returns ``0``.

                Non-negative integer record count.

            Example:
                ``message_count = len(conversation)``.
        """
        return len(self._records)
