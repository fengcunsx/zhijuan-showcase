"""Deterministic prompt assembly independent of storage and budget policy."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

from agent.conversation import Conversation


@dataclass(frozen=True)
class SystemInstructionBlock:
    """One replaceable instruction block supplied by a host or skill.

    Attributes:
        id: ``str`` stable replacement key, e.g. ``"skill:planner"`` so a
            refreshed planner instruction replaces the earlier block.
        content: ``str`` included in the assembled system messages, e.g.
            ``"Keep chapter events consistent with the outline."``.
        source: ``str`` owner label used by prompt-budget attribution, e.g.
            ``"skill"`` or ``"host"``.
        priority: ``int`` ordering key; lower values come first, e.g. host
            rules at ``10`` before skill guidance at ``200``.
        content_digest: ``str`` optional owner-supplied content identity, such
            as a skill package digest used to detect refreshed instructions.

    Example:
        The prompt component can replace a skill's old block by reusing its ID::

            planner = SystemInstructionBlock(
                id="skill:planner",
                content="Track the chapter outline before drafting.",
                source="skill",
                priority=200,
            )
            assert planner.id == "skill:planner"

    Args:
        id: ``str`` stable key, e.g. ``"skill:planner"``.
        content: ``str`` instruction text for the chapter-writing request.
        source: ``str`` owner used in budget source names, e.g. ``"skill"``.
        priority: ``int`` order, e.g. ``200`` for skill text after host policy.
        content_digest: ``str`` optional digest supplied by the skill owner.
    """

    id: str
    content: str
    source: str
    priority: int = 100
    content_digest: str = ""

    def __post_init__(self) -> None:
        """Validate the block identifier, source label, and text content.

        Raises:
            ValueError: If id or source is empty.
            TypeError: If content is not a string.

        Returns:
            ``None`` after validation. The frozen block remains an immutable
            value for replacement under its stable ID.

        Example:
            Constructing the host's chapter block validates its required fields::

                chapter_rules = SystemInstructionBlock(
                    id="host:chapter-rules",
                    content="Preserve established character facts.",
                    source="host",
                    priority=10,
                )
                assert chapter_rules.source == "host"
        """
        if not self.id:
            raise ValueError("instruction block id must not be empty")
        if not self.source:
            raise ValueError("instruction block source must not be empty")
        if not isinstance(self.content, str):
            raise TypeError("instruction block content must be text")


class PromptAssembler:
    """Order prompt instructions and assemble the transient provider request.

    Example:
        For a chapter-12 request, host policy precedes skill guidance, the
        summary and durable transcript follow, and the current chapter state
        is appended only to this request::

            conversation = Conversation()
            conversation.append({"role": "user", "content": "Revise ch.00012."}, kind="user")
            assembler = PromptAssembler("Write from the established outline.", summary="The team reached the archive.")
            assembler.set_instruction_block(SystemInstructionBlock(
                "host:continuity", "Preserve character facts.", "host", priority=10
            ))
            messages = assembler.assemble(
                conversation, {"chapter_id": "ch.00012", "world_id": "W0"}
            )
            assert messages[1]["content"] == "Preserve character facts."
            assert "<state>" in messages[-1]["content"]

    Args:
        system_prompt: ``str`` base system instruction used for chapter writing.
        summary: ``str`` current durable summary included after instruction blocks.
    """

    def __init__(self, system_prompt: str, *, summary: str = ""):
        """Create an assembler with base prompt and optional summary.

        Args:
            system_prompt: ``str`` base instruction, e.g.
                ``"Write from the established outline."``.
            summary: ``str`` durable story summary, e.g.
                ``"The team reached the archive."``.

        Raises:
            TypeError: If ``system_prompt`` is not text.

        Returns:
            ``None``; Stores the base system prompt and summary, then initializes an empty instruction-block index.

        Example:
            ``assembler = PromptAssembler("Write ch.00012.", summary="The team reached the archive.")``
            ``(assembler.system_prompt, assembler.summary) == ("Write ch.00012.", "The team reached the archive.")``
        """
        if not isinstance(system_prompt, str):
            raise TypeError("system prompt must be text")
        self.system_prompt = system_prompt
        self.summary = summary
        self._instruction_blocks: dict[str, SystemInstructionBlock] = {}

    @property
    def instruction_blocks(self) -> tuple[SystemInstructionBlock, ...]:
        """Return configured instruction blocks in priority order.

        Returns:
            ``tuple[SystemInstructionBlock, ...]`` ordered from lowest to
            highest priority. For the chapter prompt, the host continuity block
            appears before the skill planner block.

        Example:
            After installing the host and skill guidance, the property returns
            both blocks in their prompt order::

                assembler = PromptAssembler("Draft ch.00012.")
                assembler.set_instruction_block(SystemInstructionBlock(
                    "skill:planner", "Follow the outline.", "skill", priority=200
                ))
                assembler.set_instruction_block(SystemInstructionBlock(
                    "host:continuity", "Preserve character facts.", "host", priority=10
                ))
                blocks = assembler.instruction_blocks
                assert [block.id for block in blocks] == ["host:continuity", "skill:planner"]
        """
        return self.ordered_instruction_blocks()

    def ordered_instruction_blocks(
        self,
        additional: tuple[SystemInstructionBlock, ...] = (),
    ) -> tuple[SystemInstructionBlock, ...]:
        """Merge extra blocks by ID and order the result by priority.

        Args:
            additional: ``tuple[SystemInstructionBlock, ...]`` request-local
                blocks that replace configured blocks with the same ID; for
                example a chapter-specific outline note supplied for ch.00012.

        Returns:
            ``tuple[SystemInstructionBlock, ...]`` merged by ID and sorted by
            priority, with each ID appearing once.

        Example:
            A refreshed request-local planner block with the same ID replaces
            configured skill text while host continuity policy remains first::

                assembler = PromptAssembler("Draft ch.00012.")
                assembler.set_instruction_block(SystemInstructionBlock(
                    "host:continuity", "Preserve character facts.", "host", priority=10
                ))
                assembler.set_instruction_block(SystemInstructionBlock(
                    "skill:planner", "Follow the outline.", "skill", priority=200
                ))
                refreshed_planner = SystemInstructionBlock(
                    "skill:planner", "Keep the archive reveal for the ending.",
                    "skill", priority=200,
                )
                ordered = assembler.ordered_instruction_blocks((refreshed_planner,))
                assert [block.id for block in ordered] == ["host:continuity", "skill:planner"]
                assert ordered[1].content == "Keep the archive reveal for the ending."
        """
        blocks = dict(self._instruction_blocks)
        blocks.update((block.id, block) for block in additional)
        return tuple(sorted(blocks.values(), key=lambda block: block.priority))

    def get_instruction_block(self, block_id: str) -> SystemInstructionBlock | None:
        """Look up a block by stable identifier.

        Args:
            block_id: ``str`` stable owner key, e.g. ``"skill:planner"``.

        Returns:
            ``SystemInstructionBlock | None``: the configured skill block or
            ``None`` after that skill is removed/refreshed without reinsertion.

        Example:
            A refreshed planner block can be retrieved by its owner key::

                assembler = PromptAssembler("Draft ch.00012.")
                planner_block = SystemInstructionBlock(
                    "skill:planner", "Follow the outline.", "skill"
                )
                assembler.set_instruction_block(planner_block)
                assert assembler.get_instruction_block("skill:planner") == planner_block
        """
        return self._instruction_blocks.get(block_id)

    def set_instruction_block(self, block: SystemInstructionBlock) -> None:
        """Insert or replace a block using its identifier as the key.

        Args:
            block: ``SystemInstructionBlock`` to insert or replace; use the
                same ``id`` when refreshing a skill's chapter guidance.

        Returns:
            ``None``. The in-memory block keyed by ``block.id`` is inserted or
            replaced; no conversation record is written.

        Example:
            Refresh the host's continuity rule before assembling the next
            chapter request::

                assembler = PromptAssembler("Draft ch.00012.")
                chapter_rules = SystemInstructionBlock(
                    "host:continuity", "Preserve character facts.", "host", priority=10
                )
                assembler.set_instruction_block(chapter_rules)
        """
        self._instruction_blocks[block.id] = block

    def remove_instruction_block(self, block_id: str) -> bool:
        """Remove one block by ID if it exists.

        Args:
            block_id: ``str`` stable key to remove, e.g. ``"skill:planner"``
                when that skill is no longer active.

        Returns:
            ``bool``: ``True`` if a block with that ID existed and was removed;
            otherwise ``False``.

        Example:
            Remove a skill block when that skill is no longer active; the
            method reports whether the key existed::

                assembler.set_instruction_block(SystemInstructionBlock(
                    "skill:planner", "Follow the outline.", "skill"
                ))
                removed = assembler.remove_instruction_block("skill:planner")
                assert removed is True
        """
        return self._instruction_blocks.pop(block_id, None) is not None

    @staticmethod
    def state_message(state: Mapping[str, Any]) -> dict[str, str]:
        """Serialize state as a user-role message delimited by ``<state>`` tags.

        Args:
            state: ``Mapping[str, Any]`` JSON-serializable request state, e.g.
                ``{"chapter_id": "ch.00012", "world_id": "W0"}``.

        Returns:
            ``dict[str, str]`` provider message with ``role="user"`` and
            content containing the JSON state between ``<state>`` tags; the
            example content includes both chapter ``ch.00012`` and world ``W0``.

        Example:
            Serialize the current chapter and world into the transient provider
            message, then inspect its role and payload fields::

                state_msg = PromptAssembler.state_message(
                    {"chapter_id": "ch.00012", "world_id": "W0"}
                )
                assert state_msg["role"] == "user"
                assert state_msg["content"].startswith("<state>")
                assert '"chapter_id": "ch.00012"' in state_msg["content"]
                assert state_msg["content"].endswith("</state>")
        """

        # Canonical storage reorders mappings on recovery. Rendering must not
        # depend on the original insertion order, including nested domain state.
        from html import escape
        values = dict(state)
        pending = values.pop('pending_decisions', [])
        body = json.dumps(values, ensure_ascii=False, sort_keys=True)
        content = f"<state>\n{body}\n</state>"
        if pending:
            content += '\n<pending_decisions>\n' + escape(json.dumps(pending, ensure_ascii=False, sort_keys=True)) + '\n回答请用 agent.reply(request_id, decision, message)。\n</pending_decisions>'
        return {"role": "user", "content": content}

    def assemble(
        self,
        conversation: Conversation,
        state: Mapping[str, Any],
        *,
        additional_instruction_blocks: tuple[SystemInstructionBlock, ...] = (),
    ) -> list[dict[str, Any]]:
        """Assemble base prompt, instructions, summary, history, and transient state.

        Args:
            conversation: ``Conversation`` durable transcript, such as the
                user request and prior assistant/tool records for ch.00012.
            state: ``Mapping[str, Any]`` current state, e.g.
                ``{"chapter_id": "ch.00012", "world_id": "W0"}``.
            additional_instruction_blocks: ``tuple[SystemInstructionBlock, ...]``
                request-local guidance, e.g. the active skill's outline note.

        Returns:
            ``list[dict[str, Any]]`` provider messages ordered as base system
            prompt, priority-sorted instructions, optional summary, conversation
            history, and a final transient state message.

        Example:
            Assemble a user turn with the chapter summary and transient IDs::

                conversation = Conversation()
                conversation.append(
                    {"role": "user", "content": "Revise ch.00012."}, kind="user"
                )
                assembler = PromptAssembler(
                    "Write from the outline.", summary="The team reached the archive."
                )
                messages = assembler.assemble(
                    conversation, {"chapter_id": "ch.00012", "world_id": "W0"}
                )
                assert messages[0] == {"role": "system", "content": "Write from the outline."}
                assert messages[-2] == {"role": "user", "content": "Revise ch.00012."}
                assert "<state>" in messages[-1]["content"]
        """
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt}
        ]
        messages.extend(
            {"role": "system", "content": block.content}
            for block in self.ordered_instruction_blocks(
                additional_instruction_blocks
            )
        )
        if self.summary:
            messages.append({"role": "system", "content": self.summary})
        messages.extend(conversation.messages)
        messages.append(self.state_message(state))
        return messages

    def source_texts(
        self,
        conversation: Conversation,
        state: Mapping[str, Any],
        *,
        tools: list[dict[str, Any]] | None = None,
        additional_instruction_blocks: tuple[SystemInstructionBlock, ...] = (),
    ) -> dict[str, str]:
        """Build text grouped by prompt source for budget attribution.

        Args:
            conversation: ``Conversation`` whose durable chapter messages are
                serialized under the ``"history"`` source.
            state: ``Mapping[str, Any]`` state encoded under ``"state"``, e.g.
                the current chapter and world IDs.
            tools: ``list[dict[str, Any]] | None`` schemas counted under
                ``"tools"``, such as the ``notes_write`` function.
            additional_instruction_blocks: ``tuple[SystemInstructionBlock, ...]``
                request-local instructions grouped under their ``source`` label.

        Returns:
            ``dict[str, str]`` mapping budget source IDs to their text. It
            includes ``"base_system"``, one ``"instruction:<source>"`` per
            instruction owner, ``"summary"``, serialized ``"history"`` and
            ``"state"``, and ``"tools"`` when schemas were supplied.

        Example:
            Attribute the active skill and function schema separately when
            comparing prompt sources against the model's context window::

                conversation = Conversation()
                conversation.append(
                    {"role": "user", "content": "Revise ch.00012."}, kind="user"
                )
                assembler = PromptAssembler("Write from the outline.")
                assembler.set_instruction_block(SystemInstructionBlock(
                    "skill:planner", "Follow the chapter outline.", "skill", priority=200
                ))
                tools = [{"type": "function", "function": {"name": "notes_write"}}]
                sources = assembler.source_texts(
                    conversation,
                    {"chapter_id": "ch.00012", "world_id": "W0"},
                    tools=tools,
                )
                assert sources["instruction:skill"] == "Follow the chapter outline."
                assert '"name":"notes_write"' in sources["tools"]
        """
        grouped: dict[str, list[str]] = {}
        for block in self.ordered_instruction_blocks(
            additional_instruction_blocks
        ):
            grouped.setdefault(block.source, []).append(block.content)
        texts = {
            "base_system": self.system_prompt,
            **{
                f"instruction:{source}": "\n".join(contents)
                for source, contents in grouped.items()
            },
            "summary": self.summary,
            "history": json.dumps(
                conversation.messages,
                ensure_ascii=False,
                separators=(",", ":"),
                default=str,
            ),
            "state": json.dumps(
                state,
                ensure_ascii=False,
                separators=(",", ":"),
                default=str,
            ),
        }
        if tools:
            texts["tools"] = json.dumps(
                tools,
                ensure_ascii=False,
                separators=(",", ":"),
                default=str,
            )
        return texts
