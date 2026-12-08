"""Versioned, mutation-based gold contracts for Memory Edit evaluation.

Edit gold is deliberately separate from extraction gold.  Each case describes a
known committed corruption, the authority available to the edit planner, and the
observable repair outcome.  Runtime graph UIDs never appear in checked-in gold;
symbolic identities are resolved inside each disposable fixture.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import yaml

from evaluation.manifest import CorpusManifest


SUPPORTED_CORRUPTIONS = frozenset({
    "wrong_property_value",
    "split_property_slot",
    "wrong_property_effective_chapter",
    "wrong_property_metadata",
    "premature_reveal",
    "wrong_entity_identity",
    "wrong_relation",
    "missing_relation_invalidation",
    "wrong_event",
})


def _canonical(value: Any) -> str:
    """Encode a value as compact, key-sorted, Unicode-preserving JSON.

    Args:
        value: JSON-compatible payload; mapping keys sort while Unicode text is preserved.
    Returns:

        Deterministic JSON string using compact separators.

    Example:
        The edit digest canonicalizes ``{"case_id": "property-split-employment-slot-ch8", "through_chapter": 8}`` before SHA-256 hashing."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def payload_digest(value: Any) -> str:
    """Compute a SHA-256 digest of the canonical JSON representation.

    Args:
        value: JSON-compatible case/fixture payload; map order is canonicalized but sequence order matters.
    Returns:

        Lowercase 64-character hexadecimal digest.

    Example:
        ``payload_digest(case.to_dict())`` supplies the stable digest stored on a validated chapter-8 edit case."""
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def combined_case_digest(paths) -> str:
    """Hash ordered case filenames and bytes into a corpus digest.

    Args:
        paths: Case YAML paths in manifest order; basenames and exact raw file bytes both affect the digest.
    Returns:

        Lowercase 64-character SHA-256 digest incorporating names and contents.

    Raises:
        OSError: If any case file cannot be read.

    Example:
        The tcjbf edit manifest hashes its 16 case YAML files in declared ``case_ids`` order; changing bytes or order changes the digest."""
    digest = hashlib.sha256()
    for path in paths:
        path = Path(path)
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _mapping(value: Any, *, field_name: str) -> dict[str, Any]:
    """Require a mapping and copy it to a mutable dictionary.

    Args:
        value: Value expected to be a Mapping, such as case YAML ``request``.
            field_name: Dotted YAML path used in errors, e.g. ``"request"``.
    Returns:

        New dictionary containing the mapping's key/value pairs.

    Raises:
        ValueError: If value is not a mapping.

    Example:
        Loading the split-slot fixture copies its ``request`` YAML mapping before the dataclass freezes it."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    return dict(value)


def _strings(value: Any, *, field_name: str) -> tuple[str, ...]:
    """Require a non-empty list of unique non-blank strings.

    Args:
        value: Non-empty list/tuple converted to stripped strings; duplicates/blanks are rejected.
            field_name: Dotted YAML path, e.g. ``"request.allowed_symbols"``.
    Returns:

        Tuple of stripped, unique strings preserving input order.

    Raises:
        ValueError: If input is not a non-empty sequence or has duplicates/blanks.

    Example:
        The split-slot request normalizes its three allowed symbol names to an ordered tuple."""
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{field_name} must be a non-empty list")
    result = tuple(str(item).strip() for item in value)
    if any(not item for item in result) or len(result) != len(set(result)):
        raise ValueError(f"{field_name} must contain unique non-empty strings")
    return result


def _validate_symbolic_uids(value: Any, symbols: Mapping[str, Any], *, path: str) -> None:
    """Reject checked-in runtime UIDs while allowing explicit symbolic bindings.

    Args:
        value: Nested expected-plan data to inspect for UID fields.
            symbols: Declared gold symbols used to validate marker names.
            path: Dotted/index prefix identifying invalid nested values.
    Returns:

        None when every UID-like field is an explicitly declared symbol marker.

    Raises:
        ValueError: If a UID field contains a runtime value or unknown symbol marker.

    Example:
        The split-slot expected ``property_uid`` uses ``{"$symbol": "property.lin_xian.employment"}``; a literal graph UID is rejected."""

    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if str(key) == "uid" or str(key).endswith("_uid"):
                if not (
                    isinstance(child, Mapping)
                    and set(child) == {"$symbol"}
                    and str(child["$symbol"]) in symbols
                ):
                    raise ValueError(
                        f"{child_path} must use {{$symbol: ...}}, not a runtime UID"
                    )
            _validate_symbolic_uids(child, symbols, path=child_path)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _validate_symbolic_uids(child, symbols, path=f"{path}[{index}]")


@dataclass(frozen=True)
class EditGoldCase:
    """Validated mutation/correction/expected-state contract for one edit case.

    Returns:
        EditGoldCase instance containing the validated fields described above.

    Example:
        ``EditGoldCase.load(Path("evaluation/fixtures/edit/cases/property-split-employment-slot-ch8.yaml"))`` loads 林弦’s chapter-8-only correction with symbolic UIDs.
    Attributes:
        case_path: ``Path``
        schema_version: ``int``
        case_id: ``str``
        title: ``str``
        through_chapter: ``int``
        symbols: ``Mapping[str, Mapping[str, Any]]``
        corruption: ``Mapping[str, Any]``
        request: ``Mapping[str, Any]``
        authority: ``tuple[Mapping[str, Any], ...]``
        expected: ``Mapping[str, Any]``
        notes: ``tuple[str, ...]``
        case_digest: ``str``

    Args:
        case_path: YAML source path.
            schema_version: Fixture format version.
            case_id: Stable manifest/adapter identifier.
            title: Non-empty corruption description.
            through_chapter: Highest chapter available.
            symbols: Gold entity/property/fact/event specs without runtime UIDs.
            corruption: Supported corruption kind and symbolic target.
            request: Instruction and authorized symbols/chapters/worlds.
            authority: Prose, user-instruction, or ADR evidence.
            expected: Expected operation contract and final-state oracle.
            notes: Optional limitations.
            case_digest: Computed SHA-256 of the contract."""
    case_path: Path
    schema_version: int
    case_id: str
    title: str
    through_chapter: int
    symbols: Mapping[str, Mapping[str, Any]]
    corruption: Mapping[str, Any]
    request: Mapping[str, Any]
    authority: tuple[Mapping[str, Any], ...]
    expected: Mapping[str, Any]
    notes: tuple[str, ...] = ()
    case_digest: str = field(init=False)

    def __post_init__(self) -> None:
        """Resolve case path, freeze payload mappings, compute digest, and validate.

        Args:
            None; this operation has no input parameters.

        Returns:

            None; nested case mappings become immutable snapshots and digest is stored.

        Raises:
            ValueError: If the case violates schema, symbol, scope, authority, plan,
            or expected-state rules.

        Example:
            Loading that chapter-8 case freezes its nested maps and computes ``case_digest`` before validating symbols and authority."""
        object.__setattr__(self, "case_path", Path(self.case_path).resolve())
        object.__setattr__(
            self,
            "symbols",
            MappingProxyType({
                str(name): MappingProxyType(dict(spec))
                for name, spec in self.symbols.items()
            }),
        )
        for name in ("corruption", "request", "expected"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(
            self,
            "authority",
            tuple(MappingProxyType(dict(item)) for item in self.authority),
        )
        object.__setattr__(self, "notes", tuple(self.notes))
        object.__setattr__(self, "case_digest", payload_digest(self.to_dict()))
        self._validate()

    @classmethod
    def load(cls, path) -> "EditGoldCase":
        """Load one YAML case and validate its complete gold contract.

        Args:
            path: Case YAML path; e.g. ``path=Path("novels/tcjbf")``.

        Returns:

            Validated EditGoldCase with resolved case_path and stable digest.

        Raises:
            OSError: If the file cannot be read.
            ValueError: If YAML fields or case invariants are invalid.

        Example:
            Loading ``property-split-employment-slot-ch8.yaml`` returns a case whose ``request["allowed_chapters"]`` is ``[8]``."""
        path = Path(path).resolve()
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls(
            case_path=path,
            schema_version=int(payload.get("schema_version", 0)),
            case_id=str(payload.get("case_id", "")).strip(),
            title=str(payload.get("title", "")).strip(),
            through_chapter=int(payload.get("through_chapter", 0)),
            symbols=_mapping(payload.get("symbols"), field_name="symbols"),
            corruption=_mapping(payload.get("corruption"), field_name="corruption"),
            request=_mapping(payload.get("request"), field_name="request"),
            authority=tuple(payload.get("authority") or ()),
            expected=_mapping(payload.get("expected"), field_name="expected"),
            notes=tuple(str(item) for item in payload.get("notes") or ()),
        )

    def _validate(self) -> None:
        """Run independent Edit-gold validation rule families in order.

        Args:
            None; this operation has no input parameters.

        Returns:

            None when every case contract is valid.

        Raises:
            ValueError: If any header, symbol, corruption, request, authority, plan,
            or state contract is invalid.

        Example:
            Manifest loading calls this before returning the split-slot case and checks its symbol, authority, plan, and state contracts."""

        self._validate_header()
        self._validate_symbols()
        self._validate_corruption()
        correction_type, allowed_symbols = self._validate_request()
        self._validate_authority()
        self._validate_expected(correction_type, allowed_symbols)

    def _validate_header(self) -> None:
        """Validate fixture schema identity and chapter bounds.

        Args:
            None; this operation has no input parameters.

        Returns:

            None when the schema version, case identity, title, and chapter bound are valid.

        Raises:
            ValueError: If schema version is unsupported, identity fields are blank,
            or through_chapter is not positive.

        Example:
            The chapter-8 fixture passes schema 1 and ``through_chapter=8``; a zero chapter bound is rejected."""

        if self.schema_version != 1:
            raise ValueError(f"unsupported edit gold schema: {self.schema_version}")
        if not self.case_id or not self.title:
            raise ValueError("edit case requires case_id and title")
        if self.through_chapter <= 0:
            raise ValueError("through_chapter must be positive")

    def _validate_symbols(self) -> None:
        """Validate symbolic identities without accepting runtime UIDs.

        Args:
            None; this operation has no input parameters.

        Returns:

            None when symbols are declared with supported kinds and owner references.

        Raises:
            ValueError: If no symbols exist, a kind is unsupported, a runtime UID is
            embedded, or a property has no declared entity owner.

        Example:
            ``property.lin_xian.employment`` is valid because its owner points to declared entity symbol ``entity.lin_xian``."""

        if not self.symbols:
            raise ValueError("edit case requires symbolic identities")
        for symbol, spec in self.symbols.items():
            if not symbol or spec.get("kind") not in {"entity", "property", "fact", "event"}:
                raise ValueError(f"invalid symbolic identity: {symbol!r}")
            if any(str(key) == "uid" or str(key).endswith("_uid") for key in spec):
                raise ValueError(f"symbol {symbol!r} must not contain a runtime UID")
            if spec.get("kind") == "property":
                owner = str(spec.get("entity", ""))
                if owner not in self.symbols or self.symbols[owner].get("kind") != "entity":
                    raise ValueError(f"property symbol {symbol!r} requires an entity symbol")

    def _validate_corruption(self) -> None:
        """Validate the seeded corruption kind and symbolic target.

        Args:
            None; this operation has no input parameters.

        Returns:

            None when the corruption kind and target symbol are supported.

        Raises:
            ValueError: If the kind is not supported or target is undeclared.

        Example:
            The fixture declares supported ``split_property_slot`` corruption targeting ``property.lin_xian.employment_split``."""

        kind = str(self.corruption.get("kind", ""))
        if kind not in SUPPORTED_CORRUPTIONS:
            raise ValueError(f"unsupported edit corruption: {kind!r}")
        target = str(self.corruption.get("target", ""))
        if target not in self.symbols:
            raise ValueError("corruption target must reference a declared symbol")

    def _validate_request(self) -> tuple[str, tuple[str, ...]]:
        """Validate correction authority scope requested by the fixture.

        Args:
            None; this operation has no input parameters.

        Returns:

            Correction type and normalized allowed symbolic identities.

        Example:
            The split-slot case returns ``extraction_error`` plus its three ordered allowed symbols and allows only chapter 8."""

        correction_type = str(self.request.get("correction_type", ""))
        if correction_type not in {
            "extraction_error", "prose_revision", "later_reveal", "reveal_sync"
        }:
            raise ValueError(f"unsupported edit correction_type: {correction_type!r}")
        instruction = str(self.request.get("instruction", "")).strip()
        if not instruction:
            raise ValueError("edit request requires an instruction")
        allowed_symbols = _strings(
            self.request.get("allowed_symbols"), field_name="request.allowed_symbols"
        )
        if not set(allowed_symbols) <= set(self.symbols):
            raise ValueError("request.allowed_symbols contains an unknown symbol")
        target_symbols = _strings(
            self.request.get("target_symbols"), field_name="request.target_symbols"
        )
        if not set(target_symbols) <= set(self.symbols):
            raise ValueError("request.target_symbols contains an unknown symbol")
        if not set(target_symbols) <= set(allowed_symbols):
            raise ValueError("request.target_symbols must be within allowed_symbols")
        chapters = self.request.get("allowed_chapters")
        if not isinstance(chapters, list) or not chapters or any(
            not isinstance(chapter, int) or chapter <= 0 for chapter in chapters
        ):
            raise ValueError("request.allowed_chapters must contain positive integers")
        if any(chapter > self.through_chapter for chapter in chapters):
            raise ValueError("allowed chapter exceeds fixture through_chapter")
        return correction_type, allowed_symbols

    def _validate_authority(self) -> None:
        """Validate every evidence source used as correction authority.

        Args:
            None; this operation has no input parameters.

        Returns:

            None when all source kinds, chapter bounds, and prose anchors are valid.

        Raises:
            ValueError: If evidence is missing, has unsupported source kind, invalid
            chapter, or lacks a prose text anchor.

        Example:
            The split-slot case validates its appointment prose anchor in chapter 8, within ``through_chapter=8``."""

        if not self.authority:
            raise ValueError("edit case requires authority evidence")
        for item in self.authority:
            source_kind = str(item.get("source_kind", ""))
            if source_kind not in {"prose", "user_instruction", "adr"}:
                raise ValueError(f"unsupported authority source_kind: {source_kind!r}")
            chapter = item.get("chapter")
            if chapter is not None and (
                not isinstance(chapter, int) or not 0 < chapter <= self.through_chapter
            ):
                raise ValueError("authority chapter is outside the fixture")
            if source_kind == "prose" and not str(item.get("text_anchor", "")).strip():
                raise ValueError("prose authority requires text_anchor")

    def _validate_expected(
        self,
        correction_type: str,
        allowed_symbols: tuple[str, ...],
    ) -> None:
        """Validate the expected plan and state oracle declarations.

        Args:
            correction_type: Validated request correction type from this case.
            allowed_symbols: Ordered, normalized symbol names authorized by the request.
        Returns:

            None when the plan operation list and extra-operation policy are valid.

        Raises:
            ValueError: If plan/state/operations or extra-operation declarations are invalid.

        Example:
            The split-slot gold plan validates deletion of the erroneous slot and update of the existing 林弦 employment slot."""

        plan = self.expected.get("plan")
        state = self.expected.get("state")
        if not isinstance(plan, Mapping) or not isinstance(state, Mapping):
            raise ValueError("expected.plan and expected.state are required")
        operations = plan.get("operations")
        if not isinstance(operations, list) or not operations:
            raise ValueError("expected.plan.operations must be a non-empty list")
        for operation in operations:
            self._validate_expected_operation(
                operation,
                correction_type=correction_type,
                allowed_symbols=allowed_symbols,
            )
        allowed_extra_ops = plan.get("allowed_extra_ops", [])
        if not isinstance(allowed_extra_ops, list) or any(
            not isinstance(op, str) or not op.strip() for op in allowed_extra_ops
        ) or len(allowed_extra_ops) != len(set(allowed_extra_ops)):
            raise ValueError("expected.plan.allowed_extra_ops must be unique strings")

    def _validate_expected_operation(
        self,
        operation: Mapping,
        *,
        correction_type: str,
        allowed_symbols: tuple[str, ...],
    ) -> None:
        """Validate one expected correction operation declaration.

        Args:
            operation: One expected-operation mapping from ``expected.plan.operations``.
                correction_type: Validated correction type used for later-reveal rules.
                allowed_symbols: Normalized symbol names authorized by the case request.
        Returns:

            None when operation target, allowed ops, temporal fields, and symbolic
            argument references satisfy the case scope.

        Raises:
            ValueError: If the operation is malformed, out of scope, or uses invalid IDs.

        Example:
            The first split-slot operation targets ``property.lin_xian.employment_split`` and its UID fields must use declared ``$symbol`` markers."""

        if not isinstance(operation, Mapping):
            raise ValueError("expected operation must be a mapping")
        allowed_ops = operation.get("allowed_ops")
        if not isinstance(allowed_ops, list) or not allowed_ops:
            raise ValueError("expected operation requires allowed_ops")
        target = operation.get("target")
        projection_only = all(
            str(op).startswith("projection.") for op in allowed_ops
        )
        if target is None and not projection_only:
            raise ValueError("expected non-projection operation requires a target")
        if target is not None and target not in self.symbols:
            raise ValueError("expected operation targets an unknown symbol")
        if target is not None and target not in allowed_symbols:
            raise ValueError("expected operation target is outside allowed_symbols")
        self._validate_operation_chapters(operation, correction_type)
        _validate_symbolic_uids(
            operation.get("arguments_contains", {}),
            self.symbols,
            path="expected.plan.operations.arguments_contains",
        )

    def _validate_operation_chapters(
        self,
        operation: Mapping,
        correction_type: str,
    ) -> None:
        """Validate origin, effective, and reveal chapter semantics.

        Args:
            operation: Expected operation mapping with origin/effective chapter fields.
                correction_type: Validated correction type; ``later_reveal`` requires reveal and effective chapters to match.
        Returns:

            None when origin/effective chapters are in range and later-reveal timing matches.

        Raises:
            ValueError: If required chapter fields are absent/out of range or reveal timing
            disagrees with effective_chapter.

        Example:
            A later reveal of 许依依 must be effective at chapter 23, not the chapter-19 identity reference; mismatched reveal/effective chapters fail."""

        for chapter_key in ("origin_chapter", "effective_chapter"):
            chapter = operation.get(chapter_key)
            if (
                not isinstance(chapter, int)
                or chapter <= 0
                or chapter > self.through_chapter
            ):
                raise ValueError(f"expected operation requires {chapter_key}")
        if correction_type == "later_reveal":
            reveal = operation.get("reveal_chapter")
            if reveal != operation.get("effective_chapter"):
                raise ValueError("later_reveal must be effective at reveal_chapter")

    def to_dict(self) -> dict[str, Any]:
        """Return the case in a JSON/YAML-ready form without runtime UIDs.

        Args:
            None; this operation has no input parameters.

        Returns:

            Mapping with schema, identity, symbols, corruption, request, authority,
            expected result, and notes fields; nested top-level mappings are copied.

        Example:
            For the split-slot case, ``case.to_dict()["request"]["allowed_chapters"]`` is ``[8]`` and UID references remain symbolic."""
        return {
            "schema_version": self.schema_version,
            "case_id": self.case_id,
            "title": self.title,
            "through_chapter": self.through_chapter,
            "symbols": {name: dict(spec) for name, spec in self.symbols.items()},
            "corruption": dict(self.corruption),
            "request": dict(self.request),
            "authority": [dict(item) for item in self.authority],
            "expected": dict(self.expected),
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class EditGoldManifest:
    """Validated versioned index of edit cases and their base extraction corpus.

    Returns:
        EditGoldManifest instance containing the validated fields described above.

    Example:
        ``EditGoldManifest.load(Path("evaluation/fixtures/edit/tcjbf-edit-v1.yaml"))`` validates 16 tcjbf edit cases against their base prose.
    Attributes:
        manifest_path: ``Path``
        schema_version: ``int``
        corpus_id: ``str``
        version: ``str``
        base_manifest: ``Path``
        cases_dir: ``Path``
        case_ids: ``tuple[str, ...]``
        cases_digest: ``str``
        known_limitations: ``tuple[str, ...]``

    Args:
        manifest_path: Versioned manifest YAML path.
            schema_version: Manifest format version.
            corpus_id: Base corpus ID (``tcjbf`` for checked-in fixtures).
            version: Edit-gold version string.
            base_manifest: Resolved base corpus manifest path.
            cases_dir: Resolved case YAML directory.
            case_ids: Unique IDs in digest/evaluation order.
            cases_digest: Optional expected SHA-256 for ordered case files.
            known_limitations: Optional interpretation constraints."""
    manifest_path: Path
    schema_version: int
    corpus_id: str
    version: str
    base_manifest: Path
    cases_dir: Path
    case_ids: tuple[str, ...]
    cases_digest: str
    known_limitations: tuple[str, ...] = ()

    @classmethod
    def load(cls, path) -> "EditGoldManifest":
        """Load manifest YAML, resolve relative paths, and validate all cases.

        Args:
            path: Edit manifest YAML path; e.g. ``path=Path("novels/tcjbf")``.

        Returns:

            Validated manifest with absolute base/case paths and ordered case IDs.

        Raises:
            OSError: If manifest or case files cannot be read.
            ValueError: If manifest fields, cases, anchors, or configured digest fail.
            FileNotFoundError: If the base manifest, case directory, or case file is absent.

        Example:
            Loading the checked-in manifest resolves paths, validates all 16 cases/anchors, and returns their declared case order."""
        path = Path(path).resolve()
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        root = path.parent
        manifest = cls(
            manifest_path=path,
            schema_version=int(payload.get("schema_version", 0)),
            corpus_id=str(payload.get("corpus_id", "")).strip(),
            version=str(payload.get("version", "")).strip(),
            base_manifest=(root / str(payload.get("base_manifest", ""))).resolve(),
            cases_dir=(root / str(payload.get("cases_dir", ""))).resolve(),
            case_ids=tuple(str(item) for item in payload.get("case_ids") or ()),
            cases_digest=str(payload.get("cases_digest", "")).strip(),
            known_limitations=tuple(
                str(item) for item in payload.get("known_limitations") or ()
            ),
        )
        manifest._validate()
        return manifest

    def case_path(self, case_id: str) -> Path:
        """Resolve a listed case ID to its YAML path.

        Args:
            case_id: Case ID declared in this manifest; e.g. ``case_id="林越"``.

        Returns:

            Path to the corresponding case YAML file.

        Raises:
            KeyError: If case_id is not listed in this manifest.

        Example:
            ``manifest.case_path("property-split-employment-slot-ch8")`` resolves the chapter-8 林弦 fixture under ``cases_dir``."""
        if case_id not in self.case_ids:
            raise KeyError(f"unknown edit case: {case_id}")
        return self.cases_dir / f"{case_id}.yaml"

    def cases(self) -> tuple[EditGoldCase, ...]:
        """Load all cases in manifest order.

        Args:
            None; this operation has no input parameters.

        Returns:

            Tuple of validated EditGoldCase objects.

        Example:
            The checked-in tcjbf manifest returns 16 validated cases in order, including ``property-split-employment-slot-ch8``."""
        return tuple(EditGoldCase.load(self.case_path(case_id)) for case_id in self.case_ids)

    def _validate(self) -> None:
        """Validate manifest metadata, case ordering, authority anchors, and digest.

        Args:
            None; this operation has no input parameters.

        Returns:

            None when all indexed cases match the base corpus and manifest.

        Raises:
            ValueError: If schema/IDs/order/chapter bounds/authority anchors/digest fail.
            FileNotFoundError: If a referenced manifest, directory, or case file is absent.

        Example:
            Loading the manifest confirms the chapter-8 appointment anchor exists in chapter 8 and its ordered file digest matches."""
        if self.schema_version != 1:
            raise ValueError(f"unsupported edit manifest schema: {self.schema_version}")
        if not self.corpus_id or not self.version:
            raise ValueError("edit manifest requires corpus_id and version")
        if not self.base_manifest.is_file():
            raise FileNotFoundError(f"base manifest not found: {self.base_manifest}")
        if not self.cases_dir.is_dir():
            raise FileNotFoundError(f"edit cases directory not found: {self.cases_dir}")
        if not self.case_ids or len(self.case_ids) != len(set(self.case_ids)):
            raise ValueError("edit manifest requires unique case_ids")
        paths = [self.cases_dir / f"{case_id}.yaml" for case_id in self.case_ids]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"edit case files are missing: {missing}")
        cases = [EditGoldCase.load(path) for path in paths]
        loaded_ids = [case.case_id for case in cases]
        if loaded_ids != list(self.case_ids):
            raise ValueError("edit case_id does not match manifest filename/order")
        base = CorpusManifest.load(self.base_manifest)
        for case in cases:
            if case.through_chapter > base.chapter_count:
                raise ValueError(
                    f"edit case {case.case_id} exceeds base corpus chapter count"
                )
            for authority in case.authority:
                if authority.get("source_kind") != "prose":
                    continue
                chapter = int(authority["chapter"])
                anchor = str(authority["text_anchor"])
                prose = base.text_path(chapter).read_text(encoding="utf-8")
                if anchor not in prose:
                    raise ValueError(
                        f"authority anchor not found for {case.case_id} ch.{chapter}: "
                        f"{anchor!r}"
                    )
        actual = combined_case_digest(paths)
        if self.cases_digest and actual != self.cases_digest:
            raise ValueError(f"edit cases digest mismatch: {actual}")

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-ready edit manifest metadata.

        Args:
            None; this operation has no input parameters.

        Returns:

            Mapping with schema, corpus/version, base/case paths, case ID list,
            digest, and known limitations.

        Example:
            ``manifest.to_dict()["case_ids"]`` lists the 16 runnable edit-case IDs in evaluation order."""
        return {
            "schema_version": self.schema_version,
            "corpus_id": self.corpus_id,
            "version": self.version,
            "base_manifest": str(self.base_manifest),
            "cases_dir": str(self.cases_dir),
            "case_ids": list(self.case_ids),
            "cases_digest": self.cases_digest,
            "known_limitations": list(self.known_limitations),
        }
