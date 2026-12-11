"""Deterministic repair of uniquely recoverable ``tool.invoke`` envelopes.

The model occasionally nests the gateway envelope one level too deep. This
module repairs only shapes whose routing meaning is unambiguous; every target
argument value is preserved, and conflicting asserted routing fields are
refused instead of guessed. It performs no authorization and never validates a
target capability schema.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


ROOT_FIELDS = frozenset({
    "extension_view_id",
    "capability_id",
    "delivery",
    "arguments",
})
_ROUTING_FIELDS = ("extension_view_id", "capability_id", "delivery")
_REQUIRED_FIELDS = ("extension_view_id", "capability_id", "arguments")


class DuplicateJsonKeyError(ValueError):
    """Report a repeated key inside one JSON object.

    ``json.loads`` normally keeps the last value for a duplicated key, which
    silently drops model intent. The gateway parse uses this typed signal so
    the caller can return an actionable repair result instead.
    """


class InvokeEnvelopeError(ValueError):
    """Report a gateway envelope that cannot be repaired uniquely.

    Args:
        message: Trusted, value-free explanation for the model.

    Attributes:
        message: Same bounded explanation returned in the ToolResult.
    """

    def __init__(self, message: str) -> None:
        """Store the safe diagnostic without echoing supplied values."""
        super().__init__(message)
        self.message = message


def reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object while rejecting a repeated key.

    Args:
        pairs: Decoded ``(key, value)`` pairs for one JSON object, in source
            order; for example ``[("capability_id", "fs.write"),
            ("arguments", {})]``.

    Returns:
        The ordinary ``dict`` for a unique-key object.

    Raises:
        DuplicateJsonKeyError: One key appears more than once in this object.

    Example:
        ``json.loads('{"a": 1, "a": 2}', object_pairs_hook=reject_duplicate_json_keys)``
        raises ``DuplicateJsonKeyError`` instead of silently returning ``{"a": 2}``.
    """
    seen: set[str] = set()
    for key, _ in pairs:
        if key in seen:
            raise DuplicateJsonKeyError("duplicate JSON object key")
        seen.add(key)
    return dict(pairs)


def normalize_invoke_envelope(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return one root-level gateway envelope, repairing only unique shapes.

    Recognized recoveries are:

    * ``{"arguments": {extension_view_id, capability_id, delivery?,
      arguments}}`` (the whole envelope was wrapped once);
    * ``{"extension_view_id": ..., "arguments": {capability_id, delivery?,
      arguments}}`` (routing was split between the root and ``arguments``);
    * a correct root envelope whose ``arguments`` object is itself a redundant
      envelope with matching asserted routing fields.

    Args:
        value: Already-decoded model argument mapping; example
            ``{"extension_view_id": "v3", "arguments": {"capability_id":
            "fs.write", "arguments": {"path": "drafts/a.md"}}}``.

    Returns:
        A root mapping with ``extension_view_id``, ``capability_id``,
        ``arguments``, and optional ``delivery``. The target ``arguments``
        value is the original object, never rewritten. A call that still
        requires schema validation may contain wrong-typed routing values;
        those are reported by the caller's standard schema rejection.

    Raises:
        InvokeEnvelopeError: A root field is unknown, several repairs are
            possible, asserted routing fields conflict, or the wrapped
            container is not a recognizable envelope.
        ValueError: ``value`` is not a mapping.

    Example:
        ``normalize_invoke_envelope({"arguments": {"capability_id": "fs.write",
        "arguments": {"path": "a"}}})`` would be ambiguous because no
        ``extension_view_id`` is asserted; the supplied-view split shape below
        is uniquely recoverable:
        ``normalize_invoke_envelope({"extension_view_id": "v3", "arguments":
        {"capability_id": "fs.write", "arguments": {"path": "a"}}})`` returns
        ``{"extension_view_id": "v3", "capability_id": "fs.write",
        "arguments": {"path": "a"}}``.
    """
    if not isinstance(value, Mapping):
        raise InvokeEnvelopeError(
            "tool.invoke arguments must be one JSON object at the root."
        )
    _reject_unknown_fields(value, "root")
    arguments = value.get("arguments")

    if "extension_view_id" in value and "capability_id" in value:
        if "arguments" not in value:
            return dict(value)
        if _looks_like_wrapped_envelope(arguments):
            return _unwrap_redundant(value, arguments)
        return dict(value)

    if (
        "extension_view_id" in value
        and "capability_id" not in value
        and isinstance(arguments, Mapping)
        and _is_split_envelope(arguments)
    ):
        return _merge_split(value, arguments)

    if (
        "extension_view_id" not in value
        and "capability_id" not in value
        and isinstance(arguments, Mapping)
        and _is_full_envelope(arguments)
    ):
        return _merge_wrapped(value, arguments)

    raise InvokeEnvelopeError(_unrecoverable_reason(value))


def _reject_unknown_fields(value: Mapping[str, Any], container: str) -> None:
    """Reject a non-contract field at one envelope level.

    Args:
        value: Candidate root or inner envelope object.
        container: ``"root"`` or ``"inner"`` for the diagnostic wording.

    Raises:
        InvokeEnvelopeError: ``value`` contains a key outside
            ``ROOT_FIELDS``. The message lists allowed keys and never echoes
            the unknown key, whose name may contain user content.
    """
    if set(value) <= ROOT_FIELDS:
        return
    if container == "root":
        message = (
            "Unexpected root field; only extension_view_id, capability_id, "
            "delivery, and arguments are allowed."
        )
    else:
        message = (
            "Unexpected field inside the wrapped tool.invoke envelope; only "
            "extension_view_id, capability_id, delivery, and arguments are allowed."
        )
    raise InvokeEnvelopeError(message)


def _looks_like_wrapped_envelope(value: Any) -> bool:
    """Return whether an ``arguments`` value is itself a complete envelope.

    Args:
        value: Candidate value stored under root ``arguments``.

    Returns:
        ``True`` only when it is an object asserting both routing identities
        plus a nested ``arguments``. Requiring both identities keeps a target
        object that merely happens to contain ``arguments`` or one routing-
        named field from being rewritten as a gateway envelope.
    """
    return (
        isinstance(value, Mapping)
        and "arguments" in value
        and "extension_view_id" in value
        and "capability_id" in value
    )


def _is_full_envelope(value: Mapping[str, Any]) -> bool:
    """Return whether a value carries the three required envelope fields."""
    return (
        "extension_view_id" in value
        and "capability_id" in value
        and "arguments" in value
    )


def _is_split_envelope(value: Mapping[str, Any]) -> bool:
    """Return whether a split inner object carries capability and target args."""
    return "capability_id" in value and "arguments" in value


def _unwrap_redundant(
    outer: Mapping[str, Any], inner: Mapping[str, Any]
) -> dict[str, Any]:
    """Unwrap an inner envelope only when its asserted routing matches the root.

    Args:
        outer: Root object already asserting both routing identities.
        inner: Root ``arguments`` value that looks like a nested envelope.

    Returns:
        Root-shaped envelope whose ``arguments`` is the inner target object.

    Raises:
        InvokeEnvelopeError: Unknown inner fields, missing asserted routing
            identity, or a conflicting view/capability/delivery value.
    """
    _reject_unknown_fields(inner, "inner")
    if not _is_full_envelope(inner):
        raise InvokeEnvelopeError(
            "The nested tool.invoke arguments are ambiguous: the inner envelope "
            "must assert extension_view_id, capability_id, and arguments. Send "
            "one root object instead."
        )
    _require_matching(outer, inner)
    return _merged_envelope(
        extension_view_id=outer["extension_view_id"],
        capability_id=outer["capability_id"],
        arguments=inner["arguments"],
        outer_delivery=outer,
        inner_delivery=inner,
    )


def _merge_split(outer: Mapping[str, Any], inner: Mapping[str, Any]) -> dict[str, Any]:
    """Merge root view identity with an inner capability and target object.

    Args:
        outer: Root object with ``extension_view_id`` and no capability.
        inner: Root ``arguments`` object asserting ``capability_id``.

    Returns:
        Root-shaped envelope preserving both values and the target object.

    Raises:
        InvokeEnvelopeError: Unknown inner field or conflicting asserted view
            or delivery value.
    """
    _reject_unknown_fields(inner, "inner")
    if not _is_split_envelope(inner):
        raise InvokeEnvelopeError(
            "The wrapped tool.invoke arguments are ambiguous: put "
            "capability_id and the target arguments object under root "
            "'arguments', or send one root object."
        )
    if (
        "extension_view_id" in inner
        and inner["extension_view_id"] != outer["extension_view_id"]
    ):
        raise _conflict("extension_view_id")
    return _merged_envelope(
        extension_view_id=outer["extension_view_id"],
        capability_id=inner["capability_id"],
        arguments=inner["arguments"],
        outer_delivery=outer,
        inner_delivery=inner,
    )


def _merge_wrapped(outer: Mapping[str, Any], inner: Mapping[str, Any]) -> dict[str, Any]:
    """Unwrap one fully wrapped envelope while preserving all values.

    Args:
        outer: Root object containing only ``arguments`` (and optionally
            ``delivery``).
        inner: The fully formed envelope stored under root ``arguments``.

    Returns:
        The inner envelope with an optional outer delivery merged in.

    Raises:
        InvokeEnvelopeError: Unknown inner field or conflicting delivery.
    """
    _reject_unknown_fields(inner, "inner")
    if not _is_full_envelope(inner):
        raise InvokeEnvelopeError(
            "The wrapped tool.invoke arguments are ambiguous: root 'arguments' "
            "does not contain extension_view_id, capability_id, and arguments. "
            "Send one root object."
        )
    return _merged_envelope(
        extension_view_id=inner["extension_view_id"],
        capability_id=inner["capability_id"],
        arguments=inner["arguments"],
        outer_delivery=outer,
        inner_delivery=inner,
    )


def _merged_envelope(
    *,
    extension_view_id: Any,
    capability_id: Any,
    arguments: Any,
    outer_delivery: Mapping[str, Any],
    inner_delivery: Mapping[str, Any],
) -> dict[str, Any]:
    """Build one envelope after conflicting routing assertions are checked.

    Args:
        extension_view_id: Conservatively selected view value.
        capability_id: Conservatively selected capability value.
        arguments: Original target argument object, unchanged.
        outer_delivery: Root object whose ``delivery`` may be asserted.
        inner_delivery: Inner object whose ``delivery`` may be asserted.

    Returns:
        Mapping with the required fields plus ``delivery`` only when asserted.

    Raises:
        InvokeEnvelopeError: Both levels assert different delivery values.
    """
    if (
        "delivery" in outer_delivery
        and "delivery" in inner_delivery
        and outer_delivery["delivery"] != inner_delivery["delivery"]
    ):
        raise _conflict("delivery")
    result: dict[str, Any] = {
        "extension_view_id": extension_view_id,
        "capability_id": capability_id,
        "arguments": arguments,
    }
    delivery = outer_delivery.get("delivery", inner_delivery.get("delivery"))
    if delivery is not None:
        result["delivery"] = delivery
    return result


def _require_matching(outer: Mapping[str, Any], inner: Mapping[str, Any]) -> None:
    """Require every routing field asserted at both levels to agree.

    Args:
        outer: Root envelope assertions.
        inner: Nested envelope assertions.

    Raises:
        InvokeEnvelopeError: One asserted routing field differs.
    """
    for field in _ROUTING_FIELDS:
        if field in outer and field in inner and outer[field] != inner[field]:
            raise _conflict(field)


def _conflict(field: str) -> InvokeEnvelopeError:
    """Build a value-free conflict diagnostic for one routing field."""
    return InvokeEnvelopeError(
        f"The inner tool.invoke envelope conflicts on {field}; send one "
        "consistent view, capability, and delivery."
    )


def _unrecoverable_reason(value: Mapping[str, Any]) -> str:
    """Explain why no unique envelope repair applies.

    Args:
        value: Root mapping that matched no repair shape.

    Returns:
        Bounded actionable text naming missing trusted field names only.
    """
    missing = [field for field in _REQUIRED_FIELDS if field not in value]
    if missing:
        detail = "; ".join(
            f"$.{field}: required field is missing" for field in missing
        )
        return (
            f"tool.invoke root is invalid: {detail}. "
            'Send {"extension_view_id": "...", "capability_id": "...", '
            '"arguments": {...}} at the root.'
        )
    nested = value.get("arguments")
    if isinstance(nested, Mapping) and "arguments" in nested:
        return (
            "tool.invoke arguments are ambiguous. Send the routing fields and "
            "the target object once at the root; do not wrap another envelope."
        )
    return (
        "tool.invoke arguments are ambiguous. Send exactly one root object with "
        "extension_view_id, capability_id, optional delivery, and arguments."
    )
