"""One canonical rendering of a request, and one declaration of what it means.

Two independent reviews found the same defect in three more places: a command's
content digest covered a fragment of its request, so a resubmission that changed
an uncovered field was answered from the receipt as though it were identical.
Each occurrence was a separately hand-written dictionary that forgot a field.

The remedy is not another hand-written dictionary. A request is rendered by one
recursive walker, and every leaf it produces must be declared exactly once as
*identity*, as *content*, or as an explicitly justified *exclusion*. A field
added later and left undeclared makes the coverage assertion fail; it cannot
quietly drop out of the comparison.

The declaration lives here, in production code, rather than in the test suite.
If the tests held their own copy, the two could drift, and the round that
introduced the drift would be the round that stopped catching it.

Classification is per command, not per type. The same field means different
things to different commands: ``lease_epoch`` addresses the submission for
``worker_ready`` and identifies the submitter for ``seal_attempt``. Identity and
content therefore overlap freely and are not required to partition the fields.
"""

from __future__ import annotations

import enum
import sys
from dataclasses import dataclass, field, fields, is_dataclass
from types import UnionType
from typing import Any, Mapping, Union, get_args, get_origin, get_type_hints

from durable_control.errors import InvariantViolation
from durable_control.model.evidence import canonical_json, digest_of

#: A dotted path to one leaf of a rendered request. Sequence elements collapse
#: to a single ``*`` segment, so ``children`` of any length contribute the one
#: path ``children.*.input_json`` rather than a new field name per index.
Path = str

#: The synthetic leaf naming which member of a closed union is present.
KIND_LEAF = "@kind"

#: Resolved annotations per dataclass; resolution is the walker's only slow step.
_HINT_CACHE: dict[type, Mapping[str, Any]] = {}


def _hints(cls: type) -> Mapping[str, Any]:
    """Resolve and cache the annotated fields of a request dataclass.

    Args:
        cls: Dataclass type whose nested fields the canonical walker must inspect.

    Returns:
        Mapping from field name to resolved Python annotation, including forward references.

    Example:
        When ``ConsumeSubmission`` contains a ``WorkerFence``, resolving its
        annotations lets the walker discover ``fence.run_id`` rather than treating
        the fence as an opaque object."""
    cached = _HINT_CACHE.get(cls)
    if cached is None:
        module = sys.modules[cls.__module__]
        cached = get_type_hints(cls, globalns=vars(module))
        _HINT_CACHE[cls] = cached
    return cached


def union_members(annotation: Any) -> tuple[type, ...]:
    """Return concrete alternatives for a closed union annotation.

    Args:
        annotation: Declared field annotation, such as ``OutcomeBody``.

    Returns:
        Concrete member types when the annotation is a union with at least two
        non-None members; otherwise an empty tuple. ``T | None`` is represented by
        leaf presence/absence and is not tagged as a closed union.

    Example:
        If ``OutcomeBody`` is ``Succeeded | Failed``, the result names those two
        classes so rendering adds ``@kind`` to distinguish their fields."""
    if get_origin(annotation) not in (Union, UnionType):
        return ()
    members = tuple(arg for arg in get_args(annotation) if arg is not type(None))
    return members if len(members) > 1 else ()


def _render(value: Any, annotation: Any) -> Any:
    """Convert a supported value into a nested JSON-safe request tree.

    Args:
        value: Enum, scalar, list/tuple, or dataclass instance being rendered.
        annotation: Declared annotation used to identify closed union members.

    Returns:
        Nested dictionaries, lists and JSON scalar values. A dataclass in a closed
        union receives an ``@kind`` entry naming its concrete member.

    Raises:
        InvariantViolation: If the value is not a supported scalar, sequence,
            enum, or dataclass instance.

    Example:
        Rendering a consume-notifications request preserves its nested
        ``fence.run_id`` and ``context_submission_id`` fields; adding an unrenderable
        opaque field fails closed instead of omitting it from a receipt digest."""
    if isinstance(value, enum.Enum):
        # Before the scalar branch: the closed enums subclass ``str``, and the
        # member is what the comparison means, not its backing value.
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (tuple, list)):
        args = get_args(annotation)
        element = args[0] if args else Any
        return [_render(item, element) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        rendered: dict[str, Any] = {}
        if union_members(annotation):
            rendered[KIND_LEAF] = type(value).__name__
        hints = _hints(type(value))
        for member in fields(value):
            rendered[member.name] = _render(
                getattr(value, member.name), hints.get(member.name, Any)
            )
        return rendered
    raise InvariantViolation(
        f"no canonical rendering for {type(value).__name__}; "
        "declare it or give it a renderable type"
    )


def _flatten(node: Any, prefix: str) -> dict[Path, Any]:
    """Collapse a rendered request tree into stable dotted leaf paths.

    Args:
        node: JSON-safe dictionary/list/scalar produced by ``_render``.
        prefix: Path of this node; the root starts with an empty string.

    Returns:
        Mapping from leaf paths to scalar values. Repeated list elements collect
        values under one ``*`` path, so indices never become field names.

    Example:
        Flattening two chapter child requests returns
        ``{"children.*.input_json": ["{}", '{"chapter_id":"ch.00012"}']}``;
        both values share the wildcard path and preserve child order."""
    if isinstance(node, dict):
        flat: dict[Path, Any] = {}
        for key, child in node.items():
            child_prefix = f"{prefix}.{key}" if prefix else key
            flat.update(_flatten(child, child_prefix))
        return flat
    if isinstance(node, list):
        merged: dict[Path, list[Any]] = {}
        for element in node:
            for path, value in _flatten(element, f"{prefix}.*").items():
                merged.setdefault(path, []).append(value)
        # An empty sequence contributes no leaf at all. Its absence is already
        # the difference: a request with one child produces that child's leaves
        # and a request with none does not, so the two never compare equal.
        return dict(merged)
    return {prefix: node}


def leaf_paths(annotation: Any, prefix: str = "") -> frozenset[Path]:
    """Find every leaf path admitted by a type's annotations.

    This static walk includes all closed-union branches and optional nested forms,
    even if no current request instance exercises them. Submission contracts use it
    to detect a newly added field that lacks a declared meaning.

    Args:
        annotation: Request type or nested field annotation to expand.
        prefix: Existing path prefix for a nested dataclass or sequence element.

    Returns:
        Frozen set of reachable dotted leaf paths, including ``@kind`` for union tags.

    Example:
        For a request containing ``fence: WorkerFence``, the discovered paths include
        ``fence.run_id`` and the other fence fields, so a digest cannot ignore a new
        member added to ``WorkerFence``."""
    members = union_members(annotation)
    if members:
        paths = {f"{prefix}.{KIND_LEAF}" if prefix else KIND_LEAF}
        for member in members:
            paths |= leaf_paths(member, prefix)
        return frozenset(paths)
    optional = get_origin(annotation) in (Union, UnionType) and type(None) in get_args(
        annotation
    )
    if optional:
        concrete = [arg for arg in get_args(annotation) if arg is not type(None)]
        paths = {prefix} if prefix else set()
        for arg in concrete:
            paths |= leaf_paths(arg, prefix)
        return frozenset(paths)
    origin = get_origin(annotation)
    if origin in (tuple, list):
        args = [arg for arg in get_args(annotation) if arg is not Ellipsis]
        element = args[0] if args else Any
        return leaf_paths(element, f"{prefix}.*")
    if is_dataclass(annotation) and isinstance(annotation, type):
        hints = _hints(annotation)
        paths = set()
        for member in fields(annotation):
            child = f"{prefix}.{member.name}" if prefix else member.name
            paths |= leaf_paths(hints.get(member.name, Any), child)
        return frozenset(paths)
    return frozenset({prefix})


def union_sites(annotation: Any, prefix: str = "") -> dict[Path, frozenset[str]]:
    """Map each closed-union tag path to the member names admitted there.

    Args:
        annotation: Request or nested field annotation to inspect.
        prefix: Dotted path of the nested value being inspected.

    Returns:
        Mapping from synthetic ``@kind`` path to a frozen set of concrete type names.

    Example:
        If an outcome field admits ``Succeeded`` or ``Failed``, the map records its
        ``outcome.@kind`` site and both names, enabling coverage checks for both
        receipt branches even when only success is constructed by a fixture."""
    sites: dict[Path, frozenset[str]] = {}
    members = union_members(annotation)
    if members:
        tag = f"{prefix}.{KIND_LEAF}" if prefix else KIND_LEAF
        sites[tag] = frozenset(member.__name__ for member in members)
        for member in members:
            sites.update(union_sites(member, prefix))
        return sites
    if get_origin(annotation) in (Union, UnionType):
        for arg in get_args(annotation):
            if arg is not type(None):
                sites.update(union_sites(arg, prefix))
        return sites
    if get_origin(annotation) in (tuple, list):
        args = [arg for arg in get_args(annotation) if arg is not Ellipsis]
        return union_sites(args[0] if args else Any, f"{prefix}.*")
    if is_dataclass(annotation) and isinstance(annotation, type):
        hints = _hints(annotation)
        for member in fields(annotation):
            child = f"{prefix}.{member.name}" if prefix else member.name
            sites.update(union_sites(hints.get(member.name, Any), child))
    return sites


def optional_sites(annotation: Any, prefix: str = "") -> frozenset[Path]:
    """Find optional nested dataclass paths whose presence changes the tree.

    Args:
        annotation: Request or nested annotation to inspect.
        prefix: Dotted path of the nested value being inspected.

    Returns:
        Frozen set of optional dataclass paths. Optional scalar leaves are omitted
        because ``None`` and a value already occupy the same leaf.

    Example:
        An optional nested completion receipt contributes its parent path, allowing
        contract tests to require both the absent and present chapter-completion
        forms; an optional string contributes no parent-structure site."""
    found: set[Path] = set()
    origin = get_origin(annotation)
    if origin in (Union, UnionType) and type(None) in get_args(annotation):
        concrete = [arg for arg in get_args(annotation) if arg is not type(None)]
        if any(is_dataclass(arg) for arg in concrete) and prefix:
            found.add(prefix)
        for arg in concrete:
            found |= optional_sites(arg, prefix)
        return frozenset(found)
    if origin in (tuple, list):
        args = [arg for arg in get_args(annotation) if arg is not Ellipsis]
        return optional_sites(args[0] if args else Any, f"{prefix}.*")
    if is_dataclass(annotation) and isinstance(annotation, type):
        hints = _hints(annotation)
        for member in fields(annotation):
            child = f"{prefix}.{member.name}" if prefix else member.name
            found |= optional_sites(hints.get(member.name, Any), child)
    return frozenset(found)


def leaves(request: Any) -> dict[Path, Any]:
    """Render one request dataclass and return all of its leaf values by path.

    Args:
        request: Concrete command request instance to flatten.

    Returns:
        Mapping from dotted request path to rendered JSON-safe value. This includes
        undeclared paths; the contract layer rejects them rather than discarding them.

    Example:
        Flattening a consume-notifications submission exposes
        ``fence.run_id`` and ``context_submission_id`` as separately comparable
        values, instead of digesting an opaque nested fence object."""
    return _flatten(_render(request, type(request)), "")


@dataclass(frozen=True, slots=True)
class OmittedDefault:
    """Declare a content path whose default must preserve older receipts.

    When a schema adds a content field, listing its historical default here keeps
    requests that omit the new meaning compatible with receipts created before the
    field existed. Non-default values remain part of the canonical digest.

    Attributes:
        default: Rendered default value omitted from the canonical content.
        reason: Schema/version rationale explaining which old receipts rely on omission.

    Example:
        A newly added optional chapter metadata path can omit its default ``None``
        so an older consume receipt replays; a populated metadata value still changes
        the digest."""

    default: Any
    reason: str


@dataclass(frozen=True, slots=True)
class SubmissionContract:
    """Declare which request leaves identify, describe, or are excluded from a command.

    Every annotation-derived leaf must be accounted for. Identity and content may
    overlap; exclusions require a reason. ``of`` derives content paths from the
    complete request type, so adding a field cannot silently leave it unhashed.

    Attributes:
        command_kind: Command whose request meaning this declaration describes.
        request_type: Request dataclass used to discover all possible leaf paths.
        identity_paths: Ordered identity components; alternatives are allowed when
            exactly one branch path applies.
        content_paths: Request leaves that distinguish submissions with the same identity.
        exclusions: Paths intentionally carrying no business meaning and their rationale.
        omitted_when_default: Newly added content paths whose historical default
            must remain absent from older canonical receipt bodies.

    Example:
        The consume-notifications contract identifies a submission by
        ``fence.run_id`` and ``context_submission_id``; notification IDs remain
        content, so a replay that changes the requested notification set conflicts."""

    command_kind: str
    request_type: type
    identity_paths: tuple[Path | tuple[Path, ...], ...]
    """One entry per identity component, in key order. An entry may name
    several alternative paths, for a request whose identity sits under a
    different union branch each time — exactly one alternative must be present,
    so the key never silently shortens or doubles up."""
    content_paths: frozenset[Path]
    exclusions: Mapping[Path, str]
    """Path to the reason it carries no business meaning. A field is excluded
    by an argued decision recorded here, never by being forgotten."""
    omitted_when_default: Mapping[Path, "OmittedDefault"] = field(default_factory=dict)
    """Content paths added after a version whose receipts must keep replaying
    (Q24 design §9.1, D9). Such a leaf is compared like any other content, but
    when it holds its declared default it contributes no leaf at all, so a
    request the older version could express keeps that version's digest. The
    walker itself is unchanged: an unlisted ``None`` still renders as a leaf."""

    @classmethod
    def of(
        cls,
        *,
        command_kind: str,
        request_type: type,
        identity_paths: tuple[Path | tuple[Path, ...], ...],
        exclusions: Mapping[Path, str],
        omitted_when_default: Mapping[Path, "OmittedDefault"] | None = None,
    ) -> "SubmissionContract":
        """Build a contract from every request-type leaf minus explicit exclusions.

        Content comes from annotations instead of a manually maintained list.
        Omitted defaults must be content paths and retain their explicit migration reason.

        Args:
            command_kind: Registered command name, such as ``consume_notifications``.
            request_type: Command request dataclass, such as ``ConsumeSubmission``.
            identity_paths: Ordered paths or alternative path tuples identifying one submission.
            exclusions: Mapping of intentionally non-business paths to rationale.
            omitted_when_default: Optional compatibility rules for new content defaults.

        Returns:
            Validated ``SubmissionContract`` with content paths derived from the
            request type's annotation tree.

        Raises:
            InvariantViolation: If an omitted-default path is not a content path.

        Example:
            The consume command contract derives all paths from ``ConsumeSubmission``;
            it identifies by ``fence.run_id`` and ``context_submission_id`` and leaves
            requested notification IDs in the replay-comparison content."""
        content_paths = leaf_paths(request_type) - frozenset(exclusions)
        omitted = dict(omitted_when_default or {})
        stray = sorted(set(omitted) - content_paths)
        if stray:
            raise InvariantViolation(
                f"{command_kind} omits paths that are not content: {stray}"
            )
        return cls(
            command_kind=command_kind,
            request_type=request_type,
            identity_paths=identity_paths,
            content_paths=content_paths,
            exclusions=exclusions,
            omitted_when_default=omitted,
        )

    def declared(self) -> frozenset[Path]:
        """Return every request path accounted for by identity, content, or exclusion.

        Returns:
            Frozen set of all declared paths. Identity alternatives are included so
            the contract can validate each union branch without requiring all branches
            to appear in one request instance.

        Example:
            For the consume contract, the set includes the fence identity path,
            context submission identity, notification selection, and any declared
            kind tag for union fields."""
        identity = frozenset(
            path
            for entry in self.identity_paths
            for path in ((entry,) if isinstance(entry, str) else entry)
        )
        return identity | self.content_paths | frozenset(self.exclusions)

    def identity_components(self, request: Any) -> tuple[Any, ...]:
        """Extract the ordered identity values from a concrete request.

        Args:
            request: Concrete request whose canonical leaves are inspected.

        Returns:
            Tuple with one value per declared identity entry, in contract order.

        Raises:
            InvariantViolation: If an identity entry matches zero paths or multiple
                alternatives, indicating an incomplete or ambiguous request branch.

        Example:
            For a consume-notifications request, the identity tuple contains the
            Worker Run ID followed by its context-submission ID; changing notification
            selection does not change identity but does change content."""
        flat = leaves(request)
        components: list[Any] = []
        for entry in self.identity_paths:
            alternatives = (entry,) if isinstance(entry, str) else entry
            present = [path for path in alternatives if path in flat]
            if len(present) != 1:
                raise InvariantViolation(
                    f"{self.command_kind} identity component {alternatives} "
                    f"matched {len(present)} paths, expected exactly one"
                )
            components.append(flat[present[0]])
        return tuple(components)

    def content(self, request: Any) -> dict[Path, Any]:
        """Return declared non-default leaves that distinguish equal-identity submissions.

        Args:
            request: Concrete command request to render and validate.

        Returns:
            Mapping of declared content paths to values, excluding configured
            historical defaults. Nested paths stay independently visible.

        Raises:
            InvariantViolation: If the request produces an undeclared path.

        Example:
            For a consume-notifications submission, changing the selected
            notification IDs changes this mapping even when Run ID and context
            submission ID stay fixed, so replay detects the changed request."""
        flat = leaves(request)
        undeclared = sorted(set(flat) - self.declared())
        if undeclared:
            raise InvariantViolation(
                f"{self.command_kind} has undeclared request fields: {undeclared}"
            )
        return {
            path: value
            for path, value in flat.items()
            if path in self.content_paths and not self._omitted(path, value)
        }

    def _omitted(self, path: Path, value: Any) -> bool:
        """Check whether a declared default-valued content path should be absent.

        Args:
            path: Dotted content path being considered for canonical content.
            value: Rendered leaf value, or ordered values for a repeated ``*`` path.

        Returns:
            ``True`` only when an omission rule exists and every value equals its
            declared default; otherwise ``False``.

        Example:
            If ``chapter.metadata`` was added with default ``None``, that scalar is
            omitted for an older-compatible request; a list path with any non-default
            element stays present in the digest."""
        entry = self.omitted_when_default.get(path)
        if entry is None:
            return False
        if "*" in path.split("."):
            return all(item == entry.default for item in value)
        return value == entry.default

    def content_digest(self, request: Any) -> str:
        """Compute the canonical SHA-256 digest of a request's declared content.

        Args:
            request: Concrete command submission to validate and digest.

        Returns:
            64-character lowercase hexadecimal digest of canonical JSON for the
            content mapping, suitable for storing in a durable receipt.

        Raises:
            InvariantViolation: If rendering fails or the request contains an
                undeclared leaf.

        Example:
            The first accepted consume-notifications call stores the digest of its
            notification selection; retrying the same request reproduces it, while a
            changed selection yields a different digest and cannot replay the receipt."""
        return digest_of(canonical_json(self.content(request)))
