"""Safe orchestration for disposable mutation-based Memory Edit fixtures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol
from uuid import uuid4

from evaluation.edit_gold import EditGoldCase, payload_digest
from graphMemory.models.correction_records import MemoryEditRequest


class MutationFixtureAdapter(Protocol):
    """Domain port for creating, inspecting, corrupting, and deleting disposable edit fixtures.

    Implementations write through GraphMemory Writer and Workspace Store APIs. The builder resolves every gold symbol to a distinct runtime UID, snapshots before/after injection, and cleans up if construction fails.

    Args:
        None; this Protocol declares adapter operations and has no runtime constructor contract.

    Returns:
        Structural interface implemented by case-specific fixture adapters.

    Example:
        ``SplitPropertySlotAdapter`` implements this port for 林弦's chapter-8 split employment slot."""

    def seed(self, case: EditGoldCase, *, novel_id: str) -> None:
        """Create baseline graph/workspace state for one gold case and disposable tenant.

        Args:
            case: Loaded gold case whose symbols and corruption identify the fixture.
            novel_id: Unique ``edit-eval-`` tenant ID shared by graph and Workspace records.

        Returns:
            None; writes baseline state through domain ports.

        Example:
            The split-slot adapter seeds 林弦 with ``职业=设计师`` at chapter 7 before adding the erroneous ``职位`` slot."""
        ...
    def resolve_symbols(
        self, case: EditGoldCase, *, novel_id: str
    ) -> Mapping[str, str]:
        """Resolve each gold symbol to a runtime graph UID inside the fixture tenant.

        Args:
            case: Gold case declaring entity/property/fact/event symbols.
            novel_id: Exact disposable tenant to inspect.

        Returns:
            Mapping from every declared symbol to a unique UID; the builder rejects incomplete or duplicate bindings.

        Example:
            The 林弦 split-slot case resolves its entity and both employment property symbols to three distinct UIDs."""
        ...
    def snapshot(self, case: EditGoldCase, *, novel_id: str) -> Mapping[str, Any]:
        """Capture the case-relevant graph state before or after corruption.

        Args:
            case: Gold case selecting the state dimensions to observe.
            novel_id: Exact disposable tenant being inspected.

        Returns:
            Mapping of selected graph state, hashed by the builder to detect whether injection changed the fixture.

        Example:
            The split-slot snapshot includes 林弦's property keys/UIDs, so adding the second ``职位`` slot changes its digest."""
        ...
    def inject_corruption(
        self,
        case: EditGoldCase,
        *,
        novel_id: str,
        resolved_symbols: Mapping[str, str],
    ) -> Mapping[str, Any]:
        """Apply the case's intentional corruption through domain write ports.

        Args:
            case: Gold case specifying corruption kind and target symbol.
            novel_id: Exact disposable tenant to mutate.
            resolved_symbols: Complete mapping from case symbols to runtime graph UIDs.

        Returns:
            Mapping describing the injected corruption, such as the immutable raw change ID needed by the repair.

        Example:
            The chapter-8 adapter adds the erroneous 林弦 ``职位`` slot while keeping the original ``职业`` slot."""
        ...
    def cleanup(self, *, novel_id: str) -> None:
        """Delete data owned by the exact disposable fixture tenant.

        Args:
            novel_id: ID previously allocated by the builder; never pass a normal novel ID.

        Returns:
            None after adapter cleanup.

        Example:
            Builder cleanup forwards the receipt's generated ``edit-eval-...`` tenant ID to this method."""
        ...


@dataclass(frozen=True)
class EditFixtureReceipt:
    """Identify a built disposable fixture and prove corruption changed its state.

    Attributes:
        case_id: Gold case identifier.
        novel_id: Unique disposable tenant ID.
        resolved_symbols: Gold-symbol-to-runtime-UID bindings.
        before_digest: Snapshot digest before corruption.
        corrupted_digest: Snapshot digest after corruption; differs from before.
        corruption: Adapter report describing the injected change.

    Args:
        case_id: Selected case ID.
        novel_id: Allocated disposable tenant ID.
        resolved_symbols: Unique runtime UID for each gold symbol.
        before_digest: Canonical digest of the clean baseline state.
        corrupted_digest: Canonical digest after intentional mutation.
        corruption: Details returned by the injection hook.

    Returns:
        Immutable receipt later used to clean the exact tenant.

    Example:
        A chapter-8 split-slot receipt includes 林弦 and both property UIDs and unequal before/corrupted digests."""
    case_id: str
    novel_id: str
    resolved_symbols: Mapping[str, str]
    before_digest: str
    corrupted_digest: str
    corruption: Mapping[str, Any]


class EditFixtureBuilder:
    """Coordinate a safe disposable edit-fixture lifecycle through one case adapter.

    Args:
        adapter: ``MutationFixtureAdapter`` implementation for the selected corruption scenario.

    Returns:
        Builder that creates a unique tenant, verifies symbol bindings and mutation, and cleans up on build failure.

    Example:
        ``EditFixtureBuilder(split_slot_adapter)`` binds the lifecycle for the tcjbf chapter-8 林弦 fixture."""
    PREFIX = "edit-eval-"

    def __init__(self, adapter: MutationFixtureAdapter):
        """Retain the domain adapter used by subsequent build/cleanup calls.

        Args:
            adapter: Port implementing seed, symbol resolution, snapshots, corruption injection, and exact-tenant cleanup.

        Returns:
            None; stores the adapter on this builder.

        Example:
            ``EditFixtureBuilder(split_slot_adapter)`` provides the fixture lifecycle used to stage the chapter-8 case."""
        self.adapter = adapter

    def build(self, case: EditGoldCase) -> EditFixtureReceipt:
        """Create a unique tenant, seed it, inject corruption, and verify state changed.

        Args:
            case: Validated gold case implemented by the configured adapter.

        Returns:
            ``EditFixtureReceipt`` with tenant ID, resolved symbols, before/after digests, and corruption details.

        Raises:
            ValueError: Symbols are missing/empty/duplicated, or corruption leaves the snapshot digest unchanged.
            BaseException: Construction failure triggers cleanup for the newly allocated tenant and then propagates; cleanup failure can replace the original exception.

        Example:
            Building ``property-split-employment-slot-ch8`` stages 林弦's second ``职位`` slot and returns unequal clean/corrupted digests."""
        novel_id = f"{self.PREFIX}{case.case_id}-{uuid4().hex[:12]}"
        self._require_disposable(novel_id)
        try:
            self.adapter.seed(case, novel_id=novel_id)
            resolved = dict(self.adapter.resolve_symbols(case, novel_id=novel_id))
            if set(resolved) != set(case.symbols) or any(not uid for uid in resolved.values()):
                raise ValueError("fixture did not resolve every symbolic identity")
            if len(resolved.values()) != len(set(resolved.values())):
                raise ValueError("fixture resolved multiple symbols to the same UID")
            before = dict(self.adapter.snapshot(case, novel_id=novel_id))
            corruption = dict(self.adapter.inject_corruption(
                case,
                novel_id=novel_id,
                resolved_symbols=resolved,
            ))
            corrupted = dict(self.adapter.snapshot(case, novel_id=novel_id))
            before_digest = payload_digest(before)
            corrupted_digest = payload_digest(corrupted)
            if before_digest == corrupted_digest:
                raise ValueError("corruption did not change the fixture state")
            return EditFixtureReceipt(
                case_id=case.case_id,
                novel_id=novel_id,
                resolved_symbols=resolved,
                before_digest=before_digest,
                corrupted_digest=corrupted_digest,
                corruption=corruption,
            )
        except BaseException:
            self.adapter.cleanup(novel_id=novel_id)
            raise

    def cleanup(self, receipt: EditFixtureReceipt) -> None:
        """Clean the disposable tenant named in a prior receipt.

        Args:
            receipt: Receipt returned by this builder's successful ``build`` call.

        Returns:
            None after the adapter deletes the receipt's tenant.

        Raises:
            ValueError: Tenant ID is outside the builder's ``edit-eval-`` namespace; adapter cleanup is not called.

        Example:
            After chapter-8 fixture assertions, ``builder.cleanup(receipt)`` deletes exactly ``receipt.novel_id``."""
        self._require_disposable(receipt.novel_id)
        self.adapter.cleanup(novel_id=receipt.novel_id)

    @classmethod
    def _require_disposable(cls, novel_id: str) -> None:
        """Require the configured disposable prefix and a non-empty suffix before mutation/cleanup.

        Args:
            novel_id: Tenant identifier to validate.

        Returns:
            None for IDs beginning ``edit-eval-`` with at least one character after the prefix.

        Raises:
            ValueError: ID could identify a user novel or is only the bare prefix.

        Example:
            Generated ``edit-eval-property-split-employment-slot-ch8-a1b2c3`` passes; ``tcjbf`` is refused."""
        if not novel_id.startswith(cls.PREFIX) or len(novel_id) <= len(cls.PREFIX):
            raise ValueError("refusing to mutate or clean a non-disposable novel scope")


def build_edit_request(
    case: EditGoldCase,
    *,
    novel_id: str,
    resolved_symbols: Mapping[str, str],
) -> MemoryEditRequest:
    """Bind a gold request's symbolic targets to runtime UIDs for one disposable tenant.

    Args:
        case: Validated case containing instruction, correction type, symbols, and scope fields.
        novel_id: Exact tenant ID allocated for this fixture.
        resolved_symbols: Mapping from gold symbol names to runtime graph UIDs.

    Returns:
        ``MemoryEditRequest`` with resolved target/allowed UIDs and normalized world, chapter, and affected-layer tuples.

    Raises:
        ValueError: A case symbol has not been resolved; field lookup/conversion errors propagate for malformed request data.

    Example:
        In the chapter-8 split-slot case, the request targets ``property.lin_xian.employment_split`` while allowing the entity and surviving property UIDs in chapter 8."""

    missing = sorted(set(case.symbols) - set(resolved_symbols))
    if missing:
        raise ValueError(f"unresolved edit symbols: {missing}")
    request = case.request
    target_symbols = tuple(str(item) for item in request.get("target_symbols", ()))
    allowed_symbols = tuple(str(item) for item in request.get("allowed_symbols", ()))
    worlds = tuple(str(item) for item in request.get("active_world_ids", ("W0",)))
    return MemoryEditRequest(
        novel_id=novel_id,
        instruction=str(request["instruction"]),
        correction_type=str(request["correction_type"]),
        primary_world_id=worlds[0],
        active_world_ids=worlds,
        target_uids=tuple(resolved_symbols[symbol] for symbol in target_symbols),
        target_chapters=tuple(int(item) for item in request.get("target_chapters", ())),
        allowed_uids=tuple(resolved_symbols[symbol] for symbol in allowed_symbols),
        allowed_chapters=tuple(int(item) for item in request.get("allowed_chapters", ())),
        allow_creates=bool(request.get("allow_creates", False)),
        affected_layers=tuple(str(item) for item in request.get("affected_layers", ("graph",))),
    )
