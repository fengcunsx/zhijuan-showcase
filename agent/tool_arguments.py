"""Deterministic schema definition checks and lossless argument normalization."""

from dataclasses import dataclass
import json
import math
from typing import Any, Mapping


@dataclass(frozen=True)
class NormalizedArguments:
    """Normalized result and audit paths from one argument normalization pass.

    Attributes:
        arguments: Resulting argument dictionary; with an object schema its root is fresh and matching nested dict/list containers are copied. For ``{"enabled": True}``, the input object remains unchanged.
        paths: Tuple of changed JSON paths in traversal order, with no value data; converting ``"TRUE"`` at ``$.enabled`` records ``("$.enabled",)``.

    Example:
        Normalizing ``{"enabled": "TRUE"}`` with a boolean property produces ``NormalizedArguments(arguments={"enabled": True}, paths=("$.enabled",))``.
    """

    arguments: dict
    paths: tuple[str, ...]


def validate_schema_definition(schema: Mapping[str, Any]) -> None:
    """Validate the JSON-Schema-like keywords supported by the argument normalizer.

    This checks the definition only; it does not inspect argument values. Supported
    ``type`` values are object, array, string, integer, number, boolean, and null.
    Object child definitions and array ``items`` are validated recursively. Unknown
    keywords are ignored by this runtime subset.

    Args:
        schema: Mapping describing a value, such as ``{"type": "object", "properties": {"chapter": {"type": "string"}}, "required": ["chapter"]}``.

    Returns:
        ``None`` if each supported keyword and nested schema has a valid shape.

    Raises:
        ValueError: If ``type`` is unsupported, ``enum`` is empty or not a list, or an object/child schema container is malformed.

    Example:
        ``validate_schema_definition({"type": "array", "items": {"type": "integer"}})`` returns ``None``; an ``items`` value of ``"integer"`` raises ``ValueError``.
    """
    expected = schema.get("type")
    if expected not in (None, "object", "array", "string", "integer", "number", "boolean", "null"):
        raise ValueError(f"unsupported schema type: {expected!r}")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise ValueError("schema enum must be a non-empty list")
    if expected == "object":
        _validate_object_definition(schema)
    if "items" in schema:
        _validate_child_definition(schema["items"])


def _validate_child_definition(child: Any) -> None:
    """Validate one nested schema definition before it is used recursively.

    Args:
        child: Value from an object property's schema or an array's ``items`` entry; for a list of chapter identifiers, use ``{"type": "integer"}``.

    Returns:
        ``None`` when ``child`` is a mapping whose supported schema keywords are valid.

    Raises:
        ValueError: If ``child`` is not a mapping or recursive schema validation finds a malformed supported keyword.

    Example:
        ``_validate_child_definition({"type": "string", "enum": ["draft", "final"]})`` returns ``None``; passing ``["string"]`` raises ``ValueError``.
    """
    if not isinstance(child, Mapping):
        raise ValueError("child schema must be an object")
    validate_schema_definition(child)


def _validate_object_definition(schema: Mapping[str, Any]) -> None:
    """Validate the container-valued keywords of an object schema.

    The ``properties`` value must be a mapping, ``required`` must be a list of
    strings, and ``additionalProperties`` must be a bool or nested schema mapping.
    Every property schema and schema-valued ``additionalProperties`` entry is
    validated recursively. This function validates definition shape, not whether a
    particular argument contains required keys.

    Args:
        schema: Object schema with ``type == "object"``, for example ``{"type": "object", "properties": {"chapter": {"type": "string"}}, "required": ["chapter"], "additionalProperties": False}``.

    Returns:
        ``None`` when those containers and every nested definition are valid.

    Raises:
        ValueError: If ``properties``/``required`` have the wrong container shape, a required entry is not a string, ``additionalProperties`` is neither bool nor mapping, or any nested definition is invalid.

    Example:
        ``_validate_object_definition({"type": "object", "properties": {"chapter": {"type": "string"}}, "required": ["chapter"], "additionalProperties": False})`` returns ``None``.
    """
    properties, required = schema.get("properties", {}), schema.get("required", [])
    if not isinstance(properties, Mapping) or not isinstance(required, list):
        raise ValueError("invalid object schema")
    if any(not isinstance(name, str) for name in required):
        raise ValueError("schema required entries must be strings")
    additional = schema.get("additionalProperties", True)
    if not isinstance(additional, (bool, Mapping)):
        raise ValueError("invalid additionalProperties schema")
    for child in properties.values():
        _validate_child_definition(child)
    if isinstance(additional, Mapping):
        _validate_child_definition(additional)


def normalize_arguments(arguments: dict, schema: Mapping[str, Any]) -> NormalizedArguments:
    """Return a fresh argument object with only schema-authorized safe coercions applied.

    Objects and arrays are recursively copied when their value matches the declared
    container type. Boolean strings accept only true/false (case-insensitive).
    Numeric strings must be valid JSON number tokens; integer schemas accept integer
    tokens only. A string may be corrected to an enum spelling only when exactly
    one string enum member matches case-insensitively. Other values remain as given.
    The schema definition is validated before traversal, and the caller's input is
    not mutated.

    Args:
        arguments: Tool argument dictionary. For a chapter lookup tool, ``{"chapter": "12", "include_summary": "TRUE"}`` contains the two strings eligible for integer and boolean coercion.
        schema: Supported schema for the root object, such as ``{"type": "object", "properties": {"chapter": {"type": "integer"}, "include_summary": {"type": "boolean"}}}``.

    Returns:
        ``NormalizedArguments`` containing the fresh normalized dictionary and a tuple of changed JSON paths. With the values above, it contains ``{"chapter": 12, "include_summary": True}`` and ``("$.chapter", "$.include_summary")``.

    Raises:
        ValueError: If the schema definition has a malformed supported keyword; this happens before any value normalization.

    Example:
        ``normalize_arguments({"chapter": "12", "include_summary": "TRUE"}, {"type": "object", "properties": {"chapter": {"type": "integer"}, "include_summary": {"type": "boolean"}}})`` returns ``NormalizedArguments(arguments={"chapter": 12, "include_summary": True}, paths=("$.chapter", "$.include_summary"))``; the original dict still contains the two strings.
    """
    validate_schema_definition(schema)
    paths: list[str] = []
    result = _normalize_value(arguments, schema, "$", paths)
    return NormalizedArguments(result, tuple(paths))


def _normalize_value(value: Any, schema: Mapping[str, Any], path: str, paths: list[str]) -> Any:
    """Recursively copy a value's matching object/list containers and normalize leaves.

    A child schema is selected from ``properties`` by object key or from ``items``
    by array index. The accumulator is mutated by appending a path only when a leaf
    changes type or value; containers themselves do not add paths. This helper
    assumes the schema definition was already checked by ``validate_schema_definition``.

    Args:
        value: Current input node; for example, ``{"chapter": "12"}`` under an object schema.
        schema: Schema for that node, such as ``{"type": "object", "properties": {"chapter": {"type": "integer"}}}``.
        path: JSON path identifying this node; the root starts at ``"$"`` and the chapter child is ``"$.chapter"``.
        paths: Mutable list shared with the traversal; it receives ``"$.chapter"`` if the string chapter value becomes integer ``12``.

    Returns:
        A recursively copied dict/list when the value matches the declared object/array type, otherwise the normalized scalar or original value. For the example inputs it returns ``{"chapter": 12}``.

    Example:
        Starting with ``paths = []``, ``_normalize_value({"chapter": "12"}, {"type": "object", "properties": {"chapter": {"type": "integer"}}}, "$", paths)`` returns ``{"chapter": 12}`` and leaves ``paths == ["$.chapter"]``.
    """
    expected = schema.get("type")
    if expected == "object" and isinstance(value, dict):
        properties = schema.get("properties", {})
        return {name: _normalize_value(child, properties.get(name, {}), f"{path}.{name}", paths)
                for name, child in value.items()}
    if expected == "array" and isinstance(value, list):
        return [_normalize_value(child, schema.get("items", {}), f"{path}[{index}]", paths)
                for index, child in enumerate(value)]
    normalized = _normalize_scalar(value, schema)
    if type(normalized) is not type(value) or normalized != value:
        paths.append(path)
    return normalized


def _normalize_scalar(value: Any, schema: Mapping[str, Any]) -> Any:
    """Apply the permitted scalar coercions to one value without changing containers.

    Only string inputs are candidates. Boolean conversion recognizes case-insensitive
    ``true`` and ``false``. Integer and number conversion uses ``json.loads``; integer
    schemas require an exact ``int`` result, while number schemas also accept finite
    floats. If numeric parsing is not safe, the original string is retained. Finally,
    a unique case-insensitive match against string enum members returns the schema's
    original spelling; ambiguous or absent matches are left unchanged.

    Args:
        value: Scalar input; a tool's ``"TRUE"`` flag value can become ``True``.
        schema: Scalar schema, for example ``{"type": "boolean"}`` or ``{"type": "integer"}``.

    Returns:
        Coerced bool/int/finite float or the original value. With ``"12"`` and ``{"type": "integer"}``, returns integer ``12``; with ``"012"`` it preserves the string because it is not a JSON number token.

    Example:
        ``_normalize_scalar("TRUE", {"type": "boolean"})`` returns ``True``; ``_normalize_scalar("012", {"type": "integer"})`` returns ``"012"``.
    """
    if not isinstance(value, str):
        return value
    expected = schema.get("type")
    if expected == "boolean" and value.casefold() in {"true", "false"}:
        return value.casefold() == "true"
    if expected in {"integer", "number"}:
        try:
            number = json.loads(value)
        except (ValueError, OverflowError):
            return value
        if type(number) is int or (expected == "number" and type(number) is float and math.isfinite(number)):
            return number
    matches = [item for item in schema.get("enum", ())
               if isinstance(item, str) and item.casefold() == value.casefold()]
    return matches[0] if len(matches) == 1 else value
