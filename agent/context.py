"""Compatibility facade for the decomposed Agent context plane.

R2 separates three concerns:

- ``Conversation`` owns durable model-visible history and pin metadata;
- ``PromptAssembler`` owns system/Skill/summary/state prompt composition;
- ``BudgetPolicy`` owns compression trigger, hysteresis, and safe prefix cuts.

``ContextManager`` remains the public integration surface used by ReactAgent,
MemoryAgent, and SkillRuntime. It delegates rather than duplicating their state.
"""
from __future__ import annotations

import json
from typing import Any, Literal, Mapping, Sequence

from agent.context_budget import (
    BudgetSlice,
    ContextBudgetManager,
    ContextBudgetReport,
)
from agent.context_policy import BudgetPolicy
from agent.context_reprojection import ContextReprojector, ReprojectionDiagnostic
from agent.conversation import Conversation, ConversationRecord
from agent.model import ModelRequest
from agent.prompt_assembler import PromptAssembler, SystemInstructionBlock
from agent.providers.openai_compatible import ensure_model_gateway


class ContextManager:
    """Compose durable conversation, prompt, compression, and budget components.

        The manager preserves the host-facing context API while delegating transcript
        storage, prompt assembly, token accounting, and compression policy.

    Example:
        ``context = ContextManager("Extract chapter facts without merging identities.")``
        followed by ``context.add_user("Extract entities from ch.00012.")``
        makes ``context.msgs`` contain the user-role request while preserving
        that prompt for the model assembly path.

    Args:
        system_prompt: Base instruction text used in every model request. Shape:
            ``str``; e.g. ``"Extract chapter facts without merging identities."``.
        summarizer: Optional async history summarizer. Shape: callable receiving
            evicted messages and state and returning summary text; e.g. the
            configured model-backed chapter-history summarizer.
        trigger_tokens: Prompt-size threshold for considering compression.
            Shape: positive ``int``; default ``200000``.
        keep_recent_tokens: Approximate recent-history budget after compression.
            Shape: non-negative ``int``; default ``80000``.
        compress_gap_tokens: Target token gap removed during compression.
            Shape: non-negative ``int``; default ``20000``.
        budget_manager: Optional token accounting service. Shape:
            ``ContextBudgetManager | None``; provide one when the host owns its
            tokenizer/model limits.
        conversation: Optional durable transcript store. Shape:
            ``Conversation | None``; pass a restored conversation to resume a
            session.
        prompt_assembler: Optional prompt-composition service. Shape:
            ``PromptAssembler | None``; its system prompt must equal
            ``system_prompt``.
        budget_policy: Optional compression and retention policy. Shape:
            ``BudgetPolicy | None``; omit to construct one from the three token
            thresholds above.
        reprojector: Optional host-owned projection rebuilder. Shape:
            ``ContextReprojector | None``; use when entity/tool context must be
            regenerated after compression.
        reprojection_threshold_tokens: Rebuild trigger for growing owned
            context. Shape: positive ``int``; default ``32000``.
        reprojection_margin_tokens: Optional warning margin above that trigger.
            Shape: non-negative ``int`` or ``None``; ``None`` selects one
            quarter of the threshold, with a minimum of one token.
    """

    def __init__(
        self,
        system_prompt,
        summarizer=None,
        trigger_tokens=200_000,
        keep_recent_tokens=80_000,
        compress_gap_tokens=20_000,
        budget_manager: ContextBudgetManager | None = None,
        *,
        conversation: Conversation | None = None,
        prompt_assembler: PromptAssembler | None = None,
        budget_policy: BudgetPolicy | None = None,
        reprojector: ContextReprojector | None = None,
        reprojection_threshold_tokens: int = 32_000,
        reprojection_margin_tokens: int | None = None,
    ):
        """Build the manager and validate injected component agreement.

        Args:
            system_prompt: Base model instruction; e.g.
                ``"Extract chapter facts without merging identities."``. If
                an assembler is injected, the two prompts must match.
            summarizer: Optional async summarizer used for evicted transcript
                records; e.g. the host's model-backed history summarizer.
            trigger_tokens: Compression consideration threshold; e.g.
                ``200000`` tokens.
            keep_recent_tokens: Recent-history retention target; e.g.
                ``80000`` tokens.
            compress_gap_tokens: Approximate amount removed; e.g.
                ``20000`` tokens.
            budget_manager: Optional shared budget service; e.g. the manager
                configured for the selected model's context window.
            conversation: Optional restored transcript; e.g. a saved
                ``Conversation`` for the same session.
            prompt_assembler: Optional shared assembler whose system prompt is
                exactly ``system_prompt``.
            budget_policy: Optional shared compression policy; otherwise built
                from the three token thresholds.
            reprojector: Optional host callback that rebuilds entity/tool
                projections from current state.
            reprojection_threshold_tokens: Positive rebuild threshold; e.g.
                ``32000`` tokens of owned context.
            reprojection_margin_tokens: Optional warning margin; e.g.
                ``8000`` tokens, or ``None`` for the quarter-threshold default.

        Raises:
            ValueError: If a reprojection limit is invalid or the assembler's system
            prompt differs from ``system_prompt``.

        Example:
            ``context = ContextManager("Extract chapter facts.", trigger_tokens=200000, keep_recent_tokens=80000, compress_gap_tokens=20000)`` exposes ``context.trigger_tokens == 200000`` and starts with an empty conversation.

        Returns:
            Shape: ``None`` for ``__init__``; the constructed manager owns the
            selected conversation, prompt assembler, budget policy, and token
            manager.
        """
        if reprojection_threshold_tokens <= 0:
            raise ValueError("reprojection_threshold_tokens must be positive")
        if reprojection_margin_tokens is not None and reprojection_margin_tokens < 0:
            raise ValueError("reprojection_margin_tokens must be non-negative")
        self.reprojector = reprojector
        self.reprojection_threshold_tokens = reprojection_threshold_tokens
        self.reprojection_margin_tokens = (
            max(1, reprojection_threshold_tokens // 4)
            if reprojection_margin_tokens is None else reprojection_margin_tokens
        )
        self.last_rebuilt_owned_tokens = 0
        self._reprojection_diagnostics: list[ReprojectionDiagnostic] = []
        self.conversation = (
            conversation if conversation is not None else Conversation()
        )
        self.prompt_assembler = (
            prompt_assembler
            if prompt_assembler is not None
            else PromptAssembler(system_prompt)
        )
        if self.prompt_assembler.system_prompt != system_prompt:
            raise ValueError("prompt assembler system prompt does not match context")
        self.budget_policy = (
            budget_policy
            if budget_policy is not None
            else BudgetPolicy(
                trigger_tokens=trigger_tokens,
                keep_recent_tokens=keep_recent_tokens,
                compress_gap_tokens=compress_gap_tokens,
            )
        )
        self.budget = (
            budget_manager
            if budget_manager is not None
            else ContextBudgetManager()
        )
        self.summarizer = summarizer
        self.compress_count = 0

    # ---- compatibility views; authoritative state lives in components ----

    @property
    def system_prompt(self) -> str:
        """Return system instruction text.

        Returns:
            Shape: ``str``; returns the configured base instruction verbatim.

            For a chapter extraction manager configured with
            ``"Extract chapter facts without merging identities."``, returns
            that exact string.

        Example:
            ``context.system_prompt`` reads the prompt supplied at construction; it is a property access, not a method call.
        """
        return self.prompt_assembler.system_prompt

    @property
    def trigger_tokens(self) -> int:
        """Return the compression threshold.

        Returns:
            Shape: ``int``; returns the configured compression threshold.

            A manager created with ``trigger_tokens=200000`` returns
            ``200000``.

        Example:
            ``context.trigger_tokens`` reads the configured threshold as a property.
        """
        return self.budget_policy.trigger_tokens

    @property
    def keep_recent_tokens(self) -> int:
        """Return the retained-history target.

        Returns:
            Shape: ``int``; returns the configured recent-history target.

            The default policy returns ``80000`` recent-history tokens.

        Example:
            ``context.keep_recent_tokens`` reads that target as a property.
        """
        return self.budget_policy.keep_recent_tokens

    @property
    def compress_gap_tokens(self) -> int:
        """Return the removed-history target.

        Returns:
            Shape: ``int``; returns the configured removal target.

            The default policy returns ``20000`` tokens.

        Example:
            ``context.compress_gap_tokens`` reads that target as a property.
        """
        return self.budget_policy.compress_gap_tokens

    @property
    def summary(self) -> str:
        """Return the current prompt summary.

        Returns:
            Shape: ``str``; returns the current summary text.

            Returns ``""`` before the first summary; after compression it may
            contain a concise account such as ``"Lin found the brass key in ch.00012."``.

        Example:
            ``context.summary`` reads the current prompt summary as a property.
        """
        return self.prompt_assembler.summary

    @summary.setter
    def summary(self, value: str) -> None:
        """Replace prompt summary text.

            Args:
                value: Replacement summary text. Shape: ``str``; e.g.
                    ``"Lin found the brass key in ch.00012."`` after summarizing
                    earlier turns.

            Returns:
                Returns ``None`` after replacing the prompt text; the conversation records and compression counters are unchanged.

                ``None``.

            Example:
                Assigning ``context.summary = "Lin found the brass key in ch.00012."`` replaces the prompt summary and returns ``None``.
        """
        self.prompt_assembler.summary = value

    @property
    def _records(self) -> list[dict[str, Any]]:
        """Return the legacy diagnostic view of conversation records.

        Returns:
            Shape: ``list[dict[str, Any]]`` in the legacy ``msg``/``pin``/``kind``
            wrapper format.

            For one chapter request, contains a wrapper whose ``msg`` is
            ``{"role": "user", "content": "Summarize ch.00012."}``.

        Example:
            ``context._records`` is a compatibility property exposing the transcript's legacy diagnostic view.
        """

        return self.conversation.legacy_records()

    @property
    def _last_compress_tokens(self) -> int | None:
        """Return the last compression prompt size.

        Returns:
            Shape: ``int | None``; ``None`` before compression has recorded a
            baseline, otherwise the measured prompt token count.

            For example, returns ``120000`` after recording that many prompt
            tokens, or ``None`` before any compression.

        Example:
            ``context._last_compress_tokens`` reads this compatibility property.
        """
        return self.budget_policy.last_compress_tokens

    @_last_compress_tokens.setter
    def _last_compress_tokens(self, value: int | None) -> None:
        """Set or clear the compression baseline.

            Args:
                value: Prompt-token baseline or ``None`` to clear it. Shape:
                    ``int | None``; e.g. ``120000`` after a compression pass.

            Returns:
                Returns ``None`` after setting or clearing the compatibility view of the compression baseline.

                ``None``.

            Example:
                Setting ``context._last_compress_tokens = None`` clears the prior baseline and returns ``None``.
        """
        self.budget_policy.last_compress_tokens = value

    # ---- durable conversation --------------------------------------------

    def add_user(self, text):
        """Append user text as a conversation record.

            Args:
                text: User message content. Shape: ``str`` in the current caller;
                    e.g. ``"Summarize ch.00012."``.

            Returns:
                Returns ``None`` after appending one user-kind record to the conversation.

                ``None``; the conversation is updated in place.

            Example:
                After the user asks about a chapter, ``context.add_user("Summarize ch.00012.")`` appends ``{"role": "user", "content": "Summarize ch.00012."}`` to the durable conversation and returns ``None``.
        """
        self.conversation.append(
            {"role": "user", "content": text}, kind="user"
        )

    def add_assistant(self, msg_dict):
        """Append a provider-style assistant message.

            Args:
                msg_dict: Provider-style assistant message mapping. Shape:
                    ``Mapping[str, Any]``; e.g. ``{"role": "assistant",
                    "content": "Lin finds the brass key."}``.

            Returns:
                Returns ``None`` after appending the provider-style assistant record.

                ``None``; the conversation is updated in place.

            Example:
                After a model answer, ``context.add_assistant({"role": "assistant", "content": "Lin finds the brass key."})`` appends the assistant message and returns ``None``.
        """
        self.conversation.append(msg_dict, kind="assistant")

    def add_tool(self, tool_call_id, content):
        """Append a tool result associated with its assistant call.

            Args:
                tool_call_id: Provider ID for the assistant's tool request. Shape:
                    ``str``; e.g. ``"call-17"``.
                content: Tool result content to append to the transcript. Shape:
                    ``str``; e.g. ``"Found two matching passages in ch.00012."``.

            Returns:
                Returns ``None`` after appending a tool-kind record with the supplied call ID.

                ``None``; a tool-role conversation record is appended.

            Example:
                ``context.add_tool("call-17", "Found two matching passages in ch.00012.")`` appends a ``role="tool"`` record associated with ``call-17`` and returns ``None``.
        """
        self.conversation.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": content,
            },
            kind="tool",
        )

    def add_pinned(self, msg_dict, kind="entity-log"):
        """Append a pinned message that compression retains.

            Args:
                msg_dict: Message mapping to preserve through compression. Shape:
                    ``Mapping[str, Any]``; e.g. ``{"role": "system",
                    "content": "Known alias: Lin Yue is Lin."}``.
                kind: Record category used for projection diagnostics. Shape:
                    ``str``; e.g. ``"entity-log"`` for durable identity context.

            Returns:
                Returns ``None`` after appending a record that compression keeps pinned.

                ``None``; the record is appended with its pinned flag set.

            Example:
                ``context.add_pinned({"role": "system", "content": "Known alias: Lin Yue is Lin."}, kind="entity-log")`` appends a pinned entity-log record that history compression retains.
        """
        self.conversation.append(msg_dict, pinned=True, kind=kind)

    @property
    def msgs(self):
        """Return provider-message dictionaries from the conversation.

        Returns:
            Shape: ``list[dict[str, Any]]`` of provider-message mappings in
            conversation order.

            After the chapter request is added, returns
            ``[{"role": "user", "content": "Summarize ch.00012."}]``.

        Example:
            ``context.msgs`` reads the provider-message list as a property.
        """
        return self.conversation.messages

    @property
    def last_prompt_tokens(self) -> int | None:
        """Return the last reported prompt size, or ``None`` if unavailable.

        Returns:
            Shape: ``int | None``; ``None`` if the provider has not reported
            prompt usage yet, otherwise its latest prompt count.

            After recording 1,234 provider prompt tokens, returns ``1234``.

        Example:
            ``context.last_prompt_tokens`` reads the last provider-reported prompt size.
        """
        return self.budget.last_actual_prompt_tokens

    # ---- instructions and prompt assembly --------------------------------

    @property
    def instruction_blocks(self) -> tuple[SystemInstructionBlock, ...]:
        """Return configured system instruction blocks in their stored order.

        Returns:
            Shape: ordered tuple of configured ``SystemInstructionBlock`` values.

            If one chapter-extraction rule is configured, returns the
            one-element tuple containing that rule.

        Example:
            ``context.instruction_blocks`` reads the configured blocks as a property.
        """
        return self.prompt_assembler.instruction_blocks

    def _ordered_instruction_blocks(
        self,
        additional: tuple[SystemInstructionBlock, ...] = (),
    ) -> tuple[SystemInstructionBlock, ...]:
        """Return base and extra instruction blocks in assembly order.

        Args:
            additional: Extra blocks appended after configured instructions.
                Shape: ``tuple[SystemInstructionBlock, ...]``; e.g.
                ``(chapter_rule,)`` for one chapter-specific rule.

        Returns:
            Shape: ordered tuple of configured and additional instruction blocks.

            With a session rule and one chapter rule, returns
            ``(session_rule, chapter_rule)``.

        Example:
            ``context._ordered_instruction_blocks((chapter_rule,))`` returns the configured blocks followed by that chapter-specific instruction block.
        """
        return self.prompt_assembler.ordered_instruction_blocks(additional)

    def get_instruction_block(self, block_id: str) -> SystemInstructionBlock | None:
        """Look up an instruction block by stable identifier.

        Args:
            block_id: Stable key assigned to the instruction block. Shape:
                ``str``; e.g. ``"chapter-extraction"``.

        Returns:
            Shape: ``SystemInstructionBlock | None``; returns ``None`` when no
            block is registered under that key.

            The block registered for chapter extraction, or ``None`` if absent.

        Example:
            ``context.get_instruction_block("chapter-extraction")`` returns the block registered under that stable ID, or ``None`` if the ID is absent.
        """
        return self.prompt_assembler.get_instruction_block(block_id)

    def set_instruction_block(self, block: SystemInstructionBlock) -> None:
        """Insert or replace an instruction block by its identifier.

            Args:
                block: Instruction block to add or replace. Shape:
                    ``SystemInstructionBlock``; e.g. the configured rule requiring
                    identity search before entity creation.

            Returns:
                Returns ``None`` after the prompt assembler inserts or replaces the block keyed by its ID.

                ``None``.

            Example:
                Setting a ``SystemInstructionBlock`` with ID ``"chapter-extraction"`` replaces any existing block with that ID and returns ``None``.
        """
        self.prompt_assembler.set_instruction_block(block)

    def remove_instruction_block(self, block_id: str) -> bool:
        """Remove a configured block if present.

            Args:
                block_id: Stable instruction key to remove. Shape: ``str``; e.g.
                    ``"chapter-extraction"``.

            Returns:
                Returns ``True`` only when the prompt assembler had a block under that ID; a missing ID returns ``False``.

                ``True`` if a block was removed, otherwise ``False``.

            Example:
                Removing the configured ``"chapter-extraction"`` block returns ``True``; repeating the removal returns ``False``.
        """
        return self.prompt_assembler.remove_instruction_block(block_id)

    @staticmethod
    def _state_message(state):
        """Render domain state as the host-owned state message.

        Args:
            state: JSON-serializable session state to expose to the model.
                Shape: ``Mapping[str, Any]``; e.g.
                ``{"chapter_id": "ch.00012", "world_id": "W0"}``.

        Returns:
            Shape: provider message mapping with role ``"user"`` and content
            wrapping the JSON state in ``<state>`` tags.

            For the example state, the result has ``role="user"`` and content
            containing the serialized chapter and world IDs inside ``<state>``.

        Example:
            ``ContextManager._state_message({"chapter": "ch.00012", "world_id": "W0"})`` returns a user-role message whose content wraps that JSON in ``<state>`` tags.
        """
        return PromptAssembler.state_message(state)

    def assemble(
        self,
        state,
        *,
        additional_instruction_blocks: tuple[SystemInstructionBlock, ...] = (),
    ):
        """Assemble the provider message sequence for one state snapshot.

        Args:
            state: Current JSON-serializable application state. Shape:
                ``Mapping[str, Any]``; e.g.
                ``{"chapter_id": "ch.00012", "world_id": "W0"}``.
            additional_instruction_blocks: Additional blocks for this request.
                Shape: ``tuple[SystemInstructionBlock, ...]``; e.g.
                ``(chapter_rule,)`` for the current extraction instruction.

        Returns:
            Shape: ordered ``list[dict[str, Any]]`` provider messages, beginning
            with system instructions and ending with the transient state message.

            For the chapter example, the list ends with a user message whose
            content contains the serialized ``chapter_id`` and ``world_id``
            inside ``<state>`` tags.

        Example:
            ``context.assemble({"chapter_id": "ch.00012", "world_id": "W0"})`` returns the system prompt, transcript and final transient state message for that extraction turn.
        """
        return self.prompt_assembler.assemble(
            self.conversation,
            state,
            additional_instruction_blocks=additional_instruction_blocks,
        )

    def instruction_usage(
        self,
        source: str,
        *,
        additional_instruction_blocks: tuple[SystemInstructionBlock, ...] = (),
    ) -> BudgetSlice:
        """Count the instruction text contributed by one source.

        Args:
            source: Source label assigned to instruction blocks. Shape:
                ``str``; e.g. ``"session"`` for session-level constraints.
            additional_instruction_blocks: Extra blocks to include before
                counting. Shape: ``tuple[SystemInstructionBlock, ...]``; e.g.
                ``(chapter_rule,)`` for the current extraction turn.

        Returns:
            Shape: ``BudgetSlice`` containing the character count and estimated
            token count for the selected instruction text.

            If the selected instruction text has 42 characters, ``chars`` is
            ``42`` and ``token_count`` is the configured counter's estimate for
            that same text.

        Example:
            ``context.instruction_usage("session")`` measures only blocks tagged with source ``"session"`` and returns their character/token contribution.
        """
        text = "\n".join(
            block.content
            for block in self.prompt_assembler.ordered_instruction_blocks(
                additional_instruction_blocks
            )
            if block.source == source
        )
        return BudgetSlice(chars=len(text), token_count=self.budget.count_text(text))

    def budget_report(
        self,
        state,
        *,
        tools: list[dict] | None = None,
        additional_instruction_blocks: tuple[SystemInstructionBlock, ...] = (),
    ) -> ContextBudgetReport:
        """Measure assembled prompt size, tools, and source contribution.

        Args:
            state: Current JSON-serializable state. Shape:
                ``Mapping[str, Any]``; e.g.
                ``{"chapter_id": "ch.00012", "world_id": "W0"}``.
            tools: Optional provider function schemas. Shape:
                ``list[dict] | None``; pass the ``search_chapter`` schema when
                measuring that request, or ``None`` when tools are disabled.
            additional_instruction_blocks: Extra instructions included in the
                prompt. Shape: ``tuple[SystemInstructionBlock, ...]``; e.g.
                ``(chapter_rule,)``.

        Returns:
            Shape: ``ContextBudgetReport`` with total prompt counts and per-source
            character/token slices.

            For the chapter request, the report includes counts for the assembled
            system prompt, transcript, state and each included tool schema.

        Example:
            ``context.budget_report({"chapter_id": "ch.00012", "world_id": "W0"})`` returns measured prompt counts for the same message sequence that will be sent for this chapter turn.
        """
        messages = self.assemble(
            state,
            additional_instruction_blocks=additional_instruction_blocks,
        )
        source_texts = self.prompt_assembler.source_texts(
            self.conversation,
            state,
            tools=tools,
            additional_instruction_blocks=additional_instruction_blocks,
        )
        return self.budget.measure(
            messages,
            tools=tools,
            source_texts=source_texts,
        )

    def record_usage(self, prompt_tokens):
        """Record provider-reported prompt usage for subsequent budget reports.

            Args:
                prompt_tokens: Provider-reported non-negative prompt-token count,
                    or ``None`` to clear the last report. Shape: ``int | None``;
                    e.g. ``1234`` after a model request.

            Returns:
                Returns ``None`` after updating the latest provider-usage value in the budget manager.

                ``None``.

            Example:
                ``context.record_usage(1234)`` records the latest provider prompt size and returns ``None``; ``context.last_prompt_tokens`` then returns ``1234``.
        """
        self.budget.record_actual(prompt_tokens)

    def reset(self, *, clear_summary: bool = False):
        """Clear history, usage, compression state, and pending diagnostics.

            Args:
                clear_summary: Whether to clear the compressed session summary too.
                    Shape: ``bool``; pass ``True`` when starting a new novel
                    session, or ``False`` to retain the current summary.

            Returns:
                Returns ``None`` after clearing transcript, usage, compression state, and pending reprojection diagnostics.

                ``None``; transcript and budget state are reset in place.

            Example:
                ``context.reset(clear_summary=True)``
        """

        self.conversation.clear()
        if clear_summary:
            self.summary = ""
        self.budget.record_actual(None)
        self.budget_policy.reset()
        self.last_rebuilt_owned_tokens = 0
        self._reprojection_diagnostics.clear()

    # ---- compression ------------------------------------------------------

    def _pick_cut(self, keep_tokens):
        """Return the first record index retained under a token budget.

        Args:
            keep_tokens: Non-negative recent-history token target. Shape:
                ``int``; e.g. ``80000`` for the configured history-retention
                budget.

        Returns:
            Shape: ``int`` index into ``conversation.records``.

            Index of the first retained record; ``len(records)`` means every
            record is eligible for eviction.

        Example:
            ``cut = context._pick_cut(80000)``
        """

        return self.budget_policy.pick_cut(
            self.conversation.records,
            self.budget,
            keep_recent_tokens=keep_tokens,
        )

    async def maybe_compress(
        self,
        state,
        *,
        current_prompt_tokens: int | None = None,
    ):
        """Compress ordinary history or independently rebuild growing owned context.

            Only real summarization marks compression hysteresis. Owned context uses
            its own post-rebuild size plus a configurable margin (default one quarter
            of the threshold, rounded down with a minimum of one token).

        Args:
            state: Current JSON-serializable agent state supplied to the
                summarizer/reprojector; e.g.
                ``{"chapter_id": "ch.00012", "world_id": "W0"}``.
            current_prompt_tokens: Optional measured prompt size overriding
                the last provider report. Shape: ``int | None``; e.g.
                ``210000`` after assembling a large extraction prompt.

        Returns:
            Shape: ``Literal["compressed", "rebuilt", "no_evict"]`` or a
            budget-policy decision string such as ``"below_threshold"``.

            ``compressed`` after a summary, ``rebuilt`` after only projection
            replacement, otherwise the budget decision or ``no_evict``.

        Example:
            ``await context.maybe_compress({"chapter_id": "ch.00012", "world_id": "W0"}, current_prompt_tokens=210000)`` returns ``"compressed"`` when ordinary transcript records are summarized, ``"rebuilt"`` when only host-owned projections are refreshed, and the policy's decision when no compression occurs.
        """
        observed_tokens = (
            current_prompt_tokens
            if current_prompt_tokens is not None
            else self.last_prompt_tokens
        )
        previous_compress_tokens = self.budget_policy.last_compress_tokens
        decision = self.budget_policy.decide(
            observed_tokens,
            compression_enabled=self.summarizer is not None,
        )
        if decision != "compress":
            if self._owned_context_exceeds_threshold():
                self._replace_reprojected(self.conversation.records)
                self.budget_policy.last_compress_tokens = previous_compress_tokens
                return "rebuilt"
            return decision
        outcome = await self.compress(state)
        if outcome == "compressed":
            assert observed_tokens is not None
            self.budget_policy.mark_compressed(observed_tokens)
            return "compressed"
        if outcome == "rebuilt":
            self.budget_policy.last_compress_tokens = previous_compress_tokens
        return outcome

    async def compress(self, state) -> Literal["compressed", "rebuilt", "no_evict"]:
        """Summarize evicted ordinary records, then replace the full layout once.

            Owned records never enter the summary. If summarization raises, neither
            Conversation, summary nor the host projection cursor changes.

        Args:
            state: Current agent state passed to the configured summarizer.
                Shape: ``Mapping[str, Any]``; e.g.
                ``{"chapter_id": "ch.00012", "world_id": "W0"}``.

        Returns:
            Shape: ``Literal["compressed", "rebuilt", "no_evict"]``.

            ``compressed`` if ordinary records were summarized, ``rebuilt`` if
            only owned records were replaced, or ``no_evict`` if nothing changed.
            A rebuild never increments the summary compression count.

        Raises:
            Exception: Propagates summarizer errors before any context mutation.

        Example:
            For a transcript with evictable ordinary chat and an installed summarizer, ``await context.compress(state)`` returns ``"compressed"`` after publishing the retained layout and updated summary. With only host-owned records and a reprojector, it returns ``"rebuilt"``.
        """

        evicted, retained = self.budget_policy.partition(
            self.conversation.records,
            self.budget,
        )
        owned = self.reprojector.owned_kinds if self.reprojector else frozenset()
        evicted = [record for record in evicted if record.kind not in owned]
        if not evicted and self.reprojector is None:
            return "no_evict"
        if not evicted:
            self._replace_reprojected(retained)
            return "rebuilt"
        if evicted and self.summarizer is None:
            return "no_evict"
        summary = await self._summarize_evicted(evicted, state)
        self._replace_reprojected(retained)
        self.summary = summary
        self.compress_count += 1
        return "compressed"

    def _owned_context_exceeds_threshold(self) -> bool:
        """Check whether owned prompt content grew past its rebuild threshold.

            Returns:
                Returns ``True`` only when a reprojector is installed and its owned-token count exceeds both the configured threshold and growth margin.

                ``True`` when current size exceeds threshold and growth margin;
                otherwise ``False``.

            Example:
                Returns ``True`` when projected entity/tool context exceeds the configured threshold and growth margin; without a reprojector it returns ``False``.
        """
        if self.reprojector is None:
            return False
        return self._owned_tokens() > max(
            self.reprojection_threshold_tokens,
            self.last_rebuilt_owned_tokens + self.reprojection_margin_tokens,
        )

    def _owned_tokens(self) -> int:
        """Count currently projected messages owned by the host reprojector.

            Returns:
                Returns the measured token count for messages whose kinds belong to the installed reprojector; returns ``0`` when there are none.

                Token estimate for currently projected host-owned messages; returns
                ``0`` when no reprojector is installed or no owned messages exist.

            Example:
                If owned entity messages total 245 estimated tokens, ``context._owned_tokens()`` returns ``245``; an empty owned projection returns ``0``.
        """
        if self.reprojector is None:
            return 0
        messages = [record.message for record in self.conversation.records
                    if record.kind in self.reprojector.owned_kinds]
        return self.budget.token_counter.count_messages(
            messages, model_id=self.budget.model_id,
        ).tokens if messages else 0

    def drain_reprojection_diagnostics(self) -> tuple[ReprojectionDiagnostic, ...]:
        """Consume pending reprojection warnings once for host trace output.

        Returns:
            Shape: tuple of pending ``ReprojectionDiagnostic`` records; empty
            when no warning is queued.

            If rebuilt content exceeded its 32,000-token threshold at 40,000
            tokens, returns that diagnostic once and clears the queue.

        Example:
            Draining the same warning queue a second time returns ``()``.
        """
        pending = tuple(self._reprojection_diagnostics)
        self._reprojection_diagnostics.clear()
        return pending

    def rebuild_context(self, records: Sequence[ConversationRecord]) -> None:
        """Publish a host-rebuilt layout and remember its owned size without summary.

            Args:
                records: Candidate retained transcript after the host rebuild,
                    including owned context kinds. Shape:
                    ``Sequence[ConversationRecord]``; e.g. the reconstructed
                    chapter window plus the retained user/assistant turns.

            Raises:
                Exception: Propagates host rebuild errors before replacing Conversation.

            Returns:
                Returns ``None`` after publishing the rebuilt layout and refreshing the owned-token baseline.


            Example:
                ``context.rebuild_context(rebuilt_records)`` publishes the supplied layout and refreshes owned-token accounting; it returns ``None``.
        """
        self._replace_reprojected(records)

    async def _summarize_evicted(self, evicted: Sequence[ConversationRecord], state) -> str:
        """Merge evicted records into the current summary through the summarizer.

        Args:
            evicted: Ordinary transcript records selected for eviction. Shape:
                ``Sequence[ConversationRecord]``; e.g. the user's older
                chapter question and the assistant's previous response.
            state: Current state supplied with the summary request. Shape:
                ``Mapping[str, Any]``; e.g.
                ``{"chapter_id": "ch.00012", "world_id": "W0"}``.

        Returns:
            Shape: summary ``str`` returned by the configured summarizer.

            Updated four-section session summary using the configured
            ``## Goal``, ``## Constraints``, ``## Progress``, and
            ``## Key Decisions`` headings.

        Example:
            When older chapter turns are evicted, the summarizer receives their message mappings and current chapter state, then returns the updated summary text.
        """
        if not evicted:
            return self.summary
        assert self.summarizer is not None
        return await self.summarizer.merge(
            self.summary, [record.message for record in evicted], state,
        )

    def _replace_reprojected(self, records: Sequence[ConversationRecord]) -> None:
        """Replace transcript records with the complete reprojected layout.

            Args:
                records: Candidate transcript to publish. Shape:
                    ``Sequence[ConversationRecord]``; e.g. retained chat records
                    combined with refreshed entity-log projection records.

            Returns:
                Returns ``None`` after rebuilding and replacing the conversation layout; a rebuild failure occurs before the replacement.

                ``None``; conversation and reprojector diagnostics are updated in place.

            Example:
                ``context._replace_reprojected(retained_records)`` runs the host rebuild before replacing the conversation and returns ``None``.
        """
        layout = self.reprojector.rebuild(records) if self.reprojector else records
        self.conversation.replace(layout)
        if self.reprojector is not None:
            self.last_rebuilt_owned_tokens = self._owned_tokens()
            if self.last_rebuilt_owned_tokens > self.reprojection_threshold_tokens:
                self._reprojection_diagnostics.append(ReprojectionDiagnostic(
                    self.last_rebuilt_owned_tokens, self.reprojection_threshold_tokens,
                ))


def _render(msgs):
    """Render provider messages as compact role-labeled summary input.

    Args:
        msgs: Provider-style conversation messages to pass to the summarizer.
            Shape: ``Sequence[Mapping[str, Any]]``; e.g.
            ``[{"role": "user", "content": "Summarize ch.00012."}]``.

    Returns:
        Shape: newline-separated ``str`` with one labeled line per supported
        user, assistant, assistant-tool-call, or tool-result message.

        The example input renders as ``"[用户] Summarize ch.00012."``.

    Example:
        A ``search_chapter`` call for ``ch.00012`` is rendered as
        ``[助手→工具] search_chapter({"chapter_id":"ch.00012"})``; its later
        result appears on a separate ``[工具结果]`` line.
    """
    lines = []
    for message in msgs:
        role = message["role"]
        if role == "user":
            lines.append(f"[用户] {message.get('content')}")
        elif role == "assistant":
            if message.get("content"):
                lines.append(f"[助手] {message['content']}")
            for tool_call in message.get("tool_calls") or []:
                function = tool_call["function"]
                lines.append(
                    f"[助手→工具] {function['name']}({function['arguments']})"
                )
        elif role == "tool":
            lines.append(f"[工具结果] {message.get('content')}")
    return "\n".join(lines)


class ConversationSummarizer:
    """Incrementally merge evicted history into a four-field anchor summary.

    Args:
        llm: Model or gateway used to generate the updated summary. Shape:
            model-gateway-compatible object exposing ``complete``; e.g. the
            same configured gateway used by the Agent runtime.

    Example:
        ``summarizer = ConversationSummarizer(summary_gateway)`` retains the
        gateway for later merges of evicted chapter turns into the four-section
        session summary.
    """

    SYS = (
        "你是上下文压缩器。把被淘汰的对话片段增量合并进现有的锚点摘要，"
        "只保留本次会话产生、且持久化层（graph/workspace）里没有的信息。"
        "严格保持四字段结构：## Goal / ## Constraints / ## Progress / ## Key Decisions。"
        "Goal 基本不变；Constraints 只增不删；Progress 合并更新；Key Decisions 推翻旧的则替换。"
        "只输出更新后的摘要本身，不要解释。"
    )

    def __init__(self, llm):
        """Create a summarizer backed by an LLM-compatible model.

        Args:
            llm: Model or gateway exposing the normalized completion interface;
                e.g. the Agent's configured model gateway.

        Returns:
            ``None``; the model gateway is retained for later ``merge`` calls.

        Example:
            Passing the configured summary gateway allows later ``merge`` calls to return normalized summary text; initialization itself returns ``None``.
        """
        self.llm = llm
        self.model_gateway = ensure_model_gateway(
            llm,
            model=getattr(llm, "model", "summary-model"),
        )

    async def merge(self, prev_summary, evicted_msgs, state):
        """Merge evicted conversation messages into the four-section summary.

        Args:
            prev_summary: Existing four-section session summary, or empty text
                before the first compression. Shape: ``str``; e.g. the current
                ``## Goal`` / ``## Constraints`` / ``## Progress`` /
                ``## Key Decisions`` summary.
            evicted_msgs: Provider messages selected for removal from recent
                context. Shape: ``Sequence[Mapping[str, Any]]``; e.g. a user
                question about ``ch.00011`` and the assistant's answer.
            state: Current state serialized alongside the old turns. Shape:
                JSON-serializable mapping; e.g.
                ``{"chapter_id": "ch.00012", "world_id": "W0"}``.

        Returns:
            Shape: ``str`` containing the model's updated summary.

            The model's response text, following the four required headings.
            For this workflow, its updated progress can record that the clue was
            found in ``ch.00012`` while retaining the extraction goal and
            identity constraints.

        Example:
            When older chapter turns are evicted, ``await summarizer.merge(previous_summary, evicted_messages, {"chapter_id": "ch.00012", "world_id": "W0"})`` returns the gateway's updated four-section summary; if the response content is empty, it retains ``previous_summary``.
        """
        prompt = (
            f"# 现有锚点摘要\n{prev_summary or '（空，尚未建立）'}\n\n"
            f"# 新被淘汰的对话片段（需合并进摘要）\n{_render(evicted_msgs)}\n\n"
            f"# 当前 state（最新真相，字段冲突以此为准）\n"
            f"{json.dumps(state, ensure_ascii=False)}\n\n"
            "输出更新后的四字段锚点摘要："
        )
        request = ModelRequest.from_dicts(
            [
                {"role": "system", "content": self.SYS},
                {"role": "user", "content": prompt},
            ],
            model=self.model_gateway.model,
        )
        response = await self.model_gateway.complete(request)
        return response.message.content or prev_summary
