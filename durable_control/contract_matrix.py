"""Derive the idempotency matrix from the production contracts.

The second round declared its mutations by hand and the third review found
three fields nobody had thought to list. Listing is the defect: the person who
forgets a field while writing the command is the same person who forgets it
while writing the list, so the list agrees with the bug.

Nothing here is listed. The mutations are computed from the contract's own
content paths, so a field added to a request produces a new case automatically,
and a field that cannot be reached by any legal variant makes the coverage
assertion fail rather than quietly disappearing.
"""

from __future__ import annotations

import enum
import sys
from dataclasses import fields, is_dataclass, replace
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

from durable_control.errors import InvariantViolation
from durable_control.persistence.canonical import KIND_LEAF, Path, SubmissionContract

#: Marker for a leaf this variant cannot perturb, because it is absent here.
#: Presence and absence are covered by the variant matrix instead.
ABSENT = object()


# --------------------------------------------------------------------------- #
# Output side: a replay must return the first call's business result
#
# The third round closed the *input* side and left the results to hand-written
# codecs, two of which quietly dropped a field and explained why in a comment.
# The comparison below is the counterpart of the input-side derivation: it walks
# whatever the command returns, so a field added to a result is compared without
# anyone remembering to compare it.
# --------------------------------------------------------------------------- #


#: One requirement on a result type: a path, and the state it must be seen in.
#: ``"present"`` / ``"absent"`` for an optional, or a member name for a union.
Branch = tuple[Path, str]

#: Result branches no legal baseline can produce, keyed by
#: ``(command_kind, result_path, branch)`` and carrying the argument for why.
#:
#: Checked in both directions: an entry naming a branch that does not exist, an
#: empty reason, or an entry for a branch some baseline *does* reach are all
#: failures. Without the last check this would slowly become a list of things
#: nobody tests any more.
UNREACHABLE_RESULT_BRANCHES: dict[tuple[str, Path, str], str] = {
    (
        "cancel_wait_generation",
        "round_outcome.winner_wait_id",
        "present",
    ): (
        "A withdrawal closes the round with a literal "
        "BarrierConclusion(CANCELLED, None, ()) — only a satisfied ANY round "
        "ever names a winner, and a withdrawal is never satisfied."
    ),
    (
        "cancel_wait_generation",
        "round_outcome.result_ref",
        "absent",
    ): (
        "close_round binds the round's one immutable outcome body "
        "unconditionally, so a withdrawn round always cites a typed body "
        "rather than nothing. The absent state belongs to a round that has "
        "not concluded, which a withdrawal by definition has."
    ),
    (
        "progress_cancellation",
        "terminal.completed_cancellation_id",
        "absent",
    ): (
        "A completion folds a publication in only when the member's Run is not "
        "yet TERMINAL, and a non-TERMINAL Run can only be completed through its "
        "own non-delegated member: a delegated member stays blocked until the "
        "operation it delegates to has completed, and completing that operation "
        "is what publishes the Run. The publication therefore always finds the "
        "active member it is completing and names its operation."
    ),
}


def result_branches(result_type: type) -> frozenset[Branch]:
    """Enumerate result variants and optional-presence states that receipt tests must observe.

Args:
    result_type: Command result dataclass whose nested union/optional fields are inspected.

Returns:
    Frozenset of (field_path, branch_name) requirements. Paths descend through dataclasses and use .* for tuple/list members; CommandOutcome is deliberately excluded because its envelope is checked separately.

Example:
    Calling result_branches(ReapResult) includes the terminal path's present/absent branches, so baselines must exercise both a reap that publishes terminal and one still blocked by an OPEN reconciliation."""
    return _branches(result_type, "")


def _branches(annotation: Any, prefix: str) -> frozenset[Branch]:
    """Recursively derive observable branch requirements from one result annotation.

Args:
    annotation: Dataclass, optional, union, tuple/list, or scalar type annotation.
    prefix: Current result path; an empty prefix denotes the root result.

Returns:
    Frozenset of (path, branch) pairs for nested concrete dataclass variants and optional states; scalar annotations add no branch.

Example:
    Expanding TerminalizeResult | None at path terminal records terminal absent and terminal present, then descends into the concrete TerminalizeResult fields."""
    from durable_control.persistence.commands.base import CommandOutcome

    if annotation is CommandOutcome:
        return frozenset()  # The envelope is checked by its own four rules.
    found: set[Branch] = set()
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, UnionType):
        concrete = [arg for arg in args if arg is not type(None)]
        if type(None) in args and prefix:
            found |= {(prefix, "present"), (prefix, "absent")}
        if len(concrete) > 1:
            found |= {(prefix, member.__name__) for member in concrete}
        for arg in concrete:
            found |= _branches(arg, prefix)
        return frozenset(found)
    if origin in (tuple, list):
        element = next((arg for arg in args if arg is not Ellipsis), Any)
        return _branches(element, f"{prefix}.*")
    if is_dataclass(annotation) and isinstance(annotation, type):
        hints = get_type_hints(annotation, globalns=vars(sys.modules[annotation.__module__]))
        for member in fields(annotation):
            child = f"{prefix}.{member.name}" if prefix else member.name
            found |= _branches(hints.get(member.name, Any), child)
    return frozenset(found)


def observed_branches(result: Any) -> frozenset[Branch]:
    """Collect the result branches represented by one actual command result.

Args:
    result: Concrete dataclass result returned by a command, not its annotation.

Returns:
    Frozenset of observed (field_path, branch) pairs. An absent optional records absent and has no nested value branches.

Example:
    A ReapResult from a chapter Run that still has an OPEN reconciliation records terminal as absent; a successful final reap supplies the present terminal result baseline."""
    return _observed(result, "")


def _observed(value: Any, prefix: str) -> frozenset[Branch]:
    """Walk one result value and record its concrete union and optional states.

Args:
    value: Concrete result subtree.
    prefix: Dotted path of that subtree; empty at the root and .* for sequence elements.

Returns:
    Frozenset of branch pairs observed below this subtree; CommandOutcome is excluded for dedicated envelope validation.

Example:
    Visiting a tuple of terminalized Wait IDs under settled_wait_ids records each item under settled_wait_ids.*."""
    from durable_control.persistence.commands.base import CommandOutcome

    if isinstance(value, CommandOutcome):
        return frozenset()
    found: set[Branch] = set()
    if is_dataclass(value) and not isinstance(value, type):
        if prefix:
            found.add((prefix, type(value).__name__))
        for member in fields(value):
            child = getattr(value, member.name)
            path = f"{prefix}.{member.name}" if prefix else member.name
            found.add((path, "absent" if child is None else "present"))
            found |= _observed(child, path)
        return frozenset(found)
    if isinstance(value, (tuple, list)):
        for item in value:
            found |= _observed(item, f"{prefix}.*")
            if item is not None:
                found.add((f"{prefix}.*", "present"))
        return frozenset(found)
    return frozenset(found)


def assert_replay_equivalent(first: Any, replay: Any, *, current_version: int) -> None:
    """Assert a receipt replay preserves the first call's business result and replay envelope rules.

Args:
    first: Result returned by the original accepted command submission.
    replay: Result returned by submitting identical content and identity again.
    current_version: Activity version after the replay attempt.

Raises:
    AssertionError: A business field changed, an envelope is not REPLAYED, replay wrote rows, or its activity version is wrong.

Returns:
    None when nested result values match and every CommandOutcome follows the replay contract.

Example:
    After opening a chapter Run, replaying the same create_run request returns the original Run/root IDs with a REPLAYED no-write envelope whose activity_version equals the current database version."""
    _compare(first, replay, current_version=current_version, path=type(first).__name__)


def _compare(first: Any, replay: Any, *, current_version: int, path: str) -> None:
    """Compare corresponding values recursively, applying special rules to command envelopes.

Args:
    first: Value from the original command result.
    replay: Value from the repeated submission.
    current_version: Activity version at time the replay was classified.
    path: Root/dotted path used to identify a failed comparison.

Raises:
    AssertionError: Types or business values differ, or a nested envelope violates the replay rules.

Returns:
    None when this subtree is equivalent.

Example:
    Comparing the original and replayed ReapResult checks the same attempt ID, terminal payload, and nested CommandOutcome instead of ignoring the receipt envelope."""
    if type(first) is not type(replay):
        raise AssertionError(
            f"{path}: replay returned {type(replay).__name__}, "
            f"first returned {type(first).__name__}"
        )
    if _is_envelope(first):
        _assert_envelope(first, replay, current_version=current_version, path=path)
        return
    if is_dataclass(first) and not isinstance(first, type):
        for member in fields(first):
            _compare(
                getattr(first, member.name),
                getattr(replay, member.name),
                current_version=current_version,
                path=f"{path}.{member.name}",
            )
        return
    if isinstance(first, (tuple, list)):
        if len(first) != len(replay):
            raise AssertionError(
                f"{path}: replay has {len(replay)} items, first had {len(first)}"
            )
        for index, (one, other) in enumerate(zip(first, replay)):
            _compare(
                one, other, current_version=current_version, path=f"{path}[{index}]"
            )
        return
    if first != replay:
        raise AssertionError(f"{path}: replay returned {replay!r}, first was {first!r}")


def _is_envelope(value: Any) -> bool:
    """Identify a command outcome envelope for dedicated replay validation.

Args:
    value: Any value encountered while traversing a command result.

Returns:
    True only for CommandOutcome; false for business dataclasses and scalar values.

Example:
    When _compare reaches ReapResult.outcome it returns true here and delegates the applied/replayed version rules to _assert_envelope."""
    from durable_control.persistence.commands.base import CommandOutcome

    return isinstance(value, CommandOutcome)


def _assert_envelope(first: Any, replay: Any, *, current_version: int, path: str) -> None:
    """Check the envelope invariants for one original/replayed CommandOutcome pair.

Args:
    first: Envelope returned by the original command commit.
    replay: Envelope returned by receipt classification.
    current_version: Database activity version after the replay attempt.
    path: Result path used in any assertion message.

Raises:
    AssertionError: Replay disposition is not REPLAYED, replay claims row writes, replay activity version differs from current_version, or its applied version differs from the original.

Returns:
    None when the receipt preserves original applied version while reporting the current replay version.

Example:
    Replaying create_run reports the original applied_activity_version, the database's latest activity_version, disposition REPLAYED, and wrote_rows false."""
    from durable_control.persistence.commands.base import CommandDisposition

    if replay.disposition is not CommandDisposition.REPLAYED:
        raise AssertionError(f"{path}.disposition is {replay.disposition}, not REPLAYED")
    if replay.wrote_rows:
        raise AssertionError(f"{path}.wrote_rows is True on a replay")
    if replay.activity_version != current_version:
        raise AssertionError(
            f"{path}.activity_version is {replay.activity_version}, "
            f"not the current {current_version}"
        )
    if replay.applied_activity_version != first.applied_activity_version:
        raise AssertionError(
            f"{path}.applied_activity_version is {replay.applied_activity_version}, "
            f"not the first commit's {first.applied_activity_version}"
        )


def mutable_paths(contract: SubmissionContract) -> tuple[Path, ...]:
    """List content leaves whose mutation should cause a same-identity receipt conflict.

Args:
    contract: Production SubmissionContract for the command under test.

Returns:
    Sorted tuple of content paths excluding identity fields and synthetic union-kind tags.

Example:
    For create_run, mutable paths include the authorization and binding fields; run_id is excluded because changing it addresses another receipt."""
    identity = {
        path
        for entry in contract.identity_paths
        for path in ((entry,) if isinstance(entry, str) else entry)
    }
    return tuple(
        sorted(
            path
            for path in contract.content_paths
            if path not in identity and not path.endswith(KIND_LEAF)
        )
    )


def identity_paths(contract: SubmissionContract) -> tuple[Path, ...]:
    """Flatten the identity components that select a command receipt.

Args:
    contract: Production SubmissionContract for the command.

Returns:
    Sorted tuple of every leaf path named in identity_paths, flattening alternatives when a contract has branch-specific identity components.

Example:
    The seal_attempt contract's identity paths include authority.fence.attempt_id and authority.fence.run_execution_epoch, so credential changes are compared as content rather than selecting another receipt."""
    return tuple(
        sorted(
            path
            for entry in contract.identity_paths
            for path in ((entry,) if isinstance(entry, str) else entry)
        )
    )


def _other_enum(value: enum.Enum) -> enum.Enum:
    """Choose a different member from the same Enum class for mutation testing.

Args:
    value: Current enum member at a content leaf.

Returns:
    First distinct member in the enum's declared iteration order.

Raises:
    ValueError: The enum contains no other member.

Example:
    Mutating a RunStage.READY content leaf selects another RunStage member, producing a same-type changed submission for conflict testing."""
    members = [member for member in type(value) if member is not value]
    if not members:
        raise ValueError(f"{type(value).__name__} has no second member")
    return members[0]


def _alternatives(value: object, *, path: Path) -> tuple[object, ...]:
    """Generate type-valid alternatives for one command-contract content leaf.

    Args:
        value: Current leaf value from a concrete submission, such as the
            ``max_retries`` field in a chapter Run's ``CreateRunRequest``.
        path: Ordered field path identifying that leaf; JSON-suffixed paths keep
            serialized request fields parseable after mutation.

    Returns:
        Distinct candidate values of the same broad type, in deterministic order.
        An absent value or a value with no supported safe mutation returns ``()``;
        enclosing dataclass invariants are checked later by ``mutate``.

    Raises:
        TypeError: The leaf type has no safe alternative, such as an unsupported
            mapping value that is neither a dataclass, scalar, nor enum.

    Example:
        For a create-run contract mutation of ``policy.max_retries``,
        ``_alternatives(3, path=("policy", "max_retries"))`` returns ``(4, 2)``;
        both candidates remain integers and differ from the accepted budget.
    """
    if value is None:
        return ()
    if isinstance(value, enum.Enum):
        return (_other_enum(value),)
    if isinstance(value, bool):
        return (not value,)
    if isinstance(value, int):
        return (value + 1, value - 1)
    if is_dataclass(value) and not isinstance(value, type):
        # A presence leaf: the optional body or spec is here, so the difference
        # to prove is that a resubmission omitting it must conflict.
        return (None,)
    if isinstance(value, str):
        if path.split(".")[-1].endswith("_json"):
            # Keep it parseable: several commands read these back as JSON, and
            # a conflict must be proven on content, not on a parse failure.
            return ('{"mutated": true}' if value != '{"mutated": true}' else "{}",)
        return (f"{value}-other",)
    raise TypeError(f"no alternative value for {type(value).__name__} at {path!r}")


def mutate(submission: Any, path: Path) -> Any:
    """Copy a request or payload with one selected content leaf changed.

Args:
    submission: Dataclass request/payload described by the production content contract.
    path: Dotted field path; .* selects an element inside a tuple/list.

Returns:
    Copy differing at that leaf, or ABSENT if no type-valid changed value can be built while satisfying the enclosing dataclass invariants.

Raises:
    TypeError: Path attempts to traverse a non-dataclass/non-sequence value or names a missing field.

Example:
    Mutating CreateRunRequest at binding.adapter_version changes only that content leaf while preserving run_id, so the same-identity replay test expects an idempotency conflict."""
    head, _, tail = path.partition(".")
    if head == "*":
        if not submission:
            return ABSENT
        first = mutate(submission[0], tail) if tail else _first_legal(
            submission[0], path=path
        )
        if first is ABSENT:
            return ABSENT
        return (first, *tuple(submission)[1:])
    if not is_dataclass(submission) or isinstance(submission, type):
        raise TypeError(f"cannot walk {path!r} into {type(submission).__name__}")
    if head not in {member.name for member in fields(submission)}:
        return ABSENT
    current = getattr(submission, head)
    if tail:
        if current is None:
            return ABSENT
        changed = mutate(current, tail)
        if changed is ABSENT:
            return ABSENT
        return replace(submission, **{head: changed})
    for candidate in _alternatives(current, path=path):
        try:
            return replace(submission, **{head: candidate})
        except InvariantViolation:
            continue
    return ABSENT


def _first_legal(value: Any, *, path: Path) -> Any:
    """Return the first type-valid alternate value for one leaf.

Args:
    value: Existing leaf value to replace.
    path: Content path used for JSON-aware candidate construction.

Returns:
    First candidate supplied by _alternatives, or ABSENT when no distinct candidate is available.

Example:
    For policy.max_retries=2, _first_legal returns 3; mutate then rebuilds the containing RunPlan only if its invariants still hold."""
    candidates = _alternatives(value, path=path)
    return candidates[0] if candidates else ABSENT
