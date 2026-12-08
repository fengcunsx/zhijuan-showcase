"""Versioned corpus manifests for reproducible live evaluation inputs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CorpusManifest:
    """
    Validated paths and identity metadata for one immutable evaluation corpus.

    The YAML fixture pins the corpus ID/version, title, chapter count, volume, world scope, input directories, and optional content digests. ``load`` resolves input directories relative to the manifest file and checks every numbered chapter file before returning.

    Attributes:
        manifest_path: Resolved manifest YAML path.
        schema_version: Supported manifest schema version, currently 1.
        corpus_id: Stable corpus identifier such as ``"tcjbf30"``.
        version: Version label such as ``"2026-08-08"``.
        title: Human-readable corpus title.
        text_dir: Resolved directory containing numbered ``<chapter>.txt`` inputs.
        gold_dir: Resolved directory containing ``ch<chapter>.yaml`` gold records.
        chapter_count: Positive number of chapters required by validation.
        volume: Positive volume assigned to the corpus run.
        primary_world_id: Primary world, which must be in ``active_world_ids``.
        active_world_ids: Ordered world scope used for chapter extraction.
        text_digest: Optional digest expected for ordered text-file bytes.
        gold_digest: Optional digest expected for ordered gold-file bytes.
        known_limitations: Corpus caveats carried into evaluation metadata.

    Args:
        manifest_path: Path of the YAML file describing the corpus.
        schema_version: Integer schema version read from YAML.
        corpus_id: Nonblank report identity.
        version: Nonblank gold/corpus version label.
        title: Display title for the novel corpus.
        text_dir: Resolved chapter-text directory.
        gold_dir: Resolved chapter-gold directory.
        chapter_count: Expected count of numbered text and gold files.
        volume: Volume number passed to chapter orchestration.
        primary_world_id: Primary extraction world.
        active_world_ids: Tuple of extraction worlds containing the primary world.
        text_digest: Optional SHA-256 digest of ordered text file names and contents.
        gold_digest: Optional SHA-256 digest of ordered gold file names and contents.
        known_limitations: Tuple of caveats to include with evaluation outputs.

    Returns:
        CorpusManifest value consumed by the corpus runner; construction itself does not validate fields, while ``load`` does.

    Example:
        ``CorpusManifest.load(Path("evaluation/fixtures/tcjbf30.yaml"))`` loads the 30-chapter ``天才俱乐部`` fixture with volume 1 and world W0.
    """

    manifest_path: Path
    schema_version: int
    corpus_id: str
    version: str
    title: str
    text_dir: Path
    gold_dir: Path
    chapter_count: int
    volume: int
    primary_world_id: str
    active_world_ids: tuple[str, ...]
    text_digest: str
    gold_digest: str
    known_limitations: tuple[str, ...] = ()

    @classmethod
    def load(cls, path):
        """
        Load, resolve, and validate a YAML corpus manifest.

        Args:
            path: YAML manifest path. ``text_dir`` and ``gold_dir`` values are resolved relative to the manifest's directory.

        Returns:
            Validated CorpusManifest with absolute input directories and YAML metadata converted to the declared Python types.

        Raises:
            OSError: The manifest or one of its content files cannot be read.
            ValueError: Schema version, required identity/count fields, world scope, or a configured digest is invalid.
            FileNotFoundError: A configured text/gold directory or any numbered chapter input is absent. YAML parser errors propagate from PyYAML.

        Example:
            ``manifest = CorpusManifest.load("evaluation/fixtures/tcjbf30.yaml")`` resolves the fixture's ``../../story/tcjbf/txt`` and ``../../story/tcjbf/extract`` paths and validates all 30 chapters.
        """
        path = Path(path).resolve()
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        root = path.parent
        manifest = cls(
            manifest_path=path,
            schema_version=int(payload.get("schema_version", 0)),
            corpus_id=str(payload.get("corpus_id", "")).strip(),
            version=str(payload.get("version", "")).strip(),
            title=str(payload.get("title", "")).strip(),
            text_dir=(root / str(payload.get("text_dir", ""))).resolve(),
            gold_dir=(root / str(payload.get("gold_dir", ""))).resolve(),
            chapter_count=int(payload.get("chapter_count", 0)),
            volume=int(payload.get("volume", 1)),
            primary_world_id=str(payload.get("primary_world_id", "")).strip(),
            active_world_ids=tuple(str(item) for item in payload.get("active_world_ids", ())),
            text_digest=str(payload.get("text_digest", "")).strip(),
            gold_digest=str(payload.get("gold_digest", "")).strip(),
            known_limitations=tuple(str(item) for item in payload.get("known_limitations", ())),
        )
        manifest._validate()
        return manifest

    def _validate(self):
        """
        Enforce manifest schema, corpus identity, world scope, input existence, and configured digests.

        Args:
            None; validation reads this manifest's fields and the referenced files without changing them.

        Returns:
            None when schema version is 1, corpus/version are nonblank, chapter count and volume are positive, the primary world is active, all numbered files exist, and any supplied digests match.

        Raises:
            ValueError: A required field, world-scope invariant, or configured text/gold digest is invalid.
            FileNotFoundError: Either directory or any numbered text/gold chapter file is missing.

        Example:
            After loading ``evaluation/fixtures/tcjbf30.yaml``, ``manifest._validate()`` confirms its W0 scope and all 30 text/gold pairs; changing ``chapter_count`` to 31 makes it report the missing chapter inputs.
        """
        if self.schema_version != 1:
            raise ValueError(f"unsupported corpus manifest schema: {self.schema_version}")
        if not self.corpus_id or not self.version:
            raise ValueError("corpus_id and version are required")
        if self.chapter_count <= 0 or self.volume <= 0:
            raise ValueError("chapter_count and volume must be positive")
        if not self.text_dir.is_dir() or not self.gold_dir.is_dir():
            raise FileNotFoundError("manifest text_dir and gold_dir must exist")
        if not self.primary_world_id or self.primary_world_id not in self.active_world_ids:
            raise ValueError("primary_world_id must be present in active_world_ids")
        text_files = [self.text_path(number) for number in range(1, self.chapter_count + 1)]
        gold_files = [self.gold_path(number) for number in range(1, self.chapter_count + 1)]
        missing = [str(path) for path in (*text_files, *gold_files) if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"manifest inputs are missing: {missing[:5]}")
        actual_text = combined_digest(text_files)
        actual_gold = combined_digest(gold_files)
        if self.text_digest and actual_text != self.text_digest:
            raise ValueError(f"text corpus digest mismatch: {actual_text}")
        if self.gold_digest and actual_gold != self.gold_digest:
            raise ValueError(f"gold corpus digest mismatch: {actual_gold}")

    def text_path(self, chapter: int) -> Path:
        """
        Return the text input path for a one-based chapter number.

        Args:
            chapter: One-based chapter number within the manifest's configured corpus.

        Returns:
            Path ``text_dir/<chapter>.txt``. This method constructs the path but does not check that the file exists.

        Example:
            For ``tcjbf30.yaml``, ``manifest.text_path(12)`` is the chapter-12 text file ``story/tcjbf/txt/12.txt`` after directory resolution.
        """
        return self.text_dir / f"{chapter}.txt"

    def gold_path(self, chapter: int) -> Path:
        """
        Return the YAML gold path for a one-based chapter number.

        Args:
            chapter: One-based chapter number within the manifest's configured corpus.

        Returns:
            Path ``gold_dir/ch<chapter>.yaml``. This method constructs the path but does not check that the file exists.

        Example:
            For ``tcjbf30.yaml``, ``manifest.gold_path(12)`` is ``story/tcjbf/extract/ch12.yaml`` after directory resolution.
        """
        return self.gold_dir / f"ch{chapter}.yaml"

    def to_dict(self):
        """
        Project public corpus metadata into a JSON-serializable mapping.

        Args:
            None; this projection does not include the resolved filesystem paths.

        Returns:
            Mapping with schema/corpus/version/title/count/volume/world/digest fields and lists for ``active_world_ids`` and ``known_limitations``. ``manifest_path``, ``text_dir``, and ``gold_dir`` are omitted.

        Example:
            For the ``tcjbf30`` fixture, ``manifest.to_dict()["active_world_ids"]`` is ``["W0"]`` and ``manifest.to_dict()["chapter_count"]`` is 30.
        """
        return {
            "schema_version": self.schema_version,
            "corpus_id": self.corpus_id,
            "version": self.version,
            "title": self.title,
            "chapter_count": self.chapter_count,
            "volume": self.volume,
            "primary_world_id": self.primary_world_id,
            "active_world_ids": list(self.active_world_ids),
            "text_digest": self.text_digest,
            "gold_digest": self.gold_digest,
            "known_limitations": list(self.known_limitations),
        }


def combined_digest(paths) -> str:
    """
    Hash ordered input file names and bytes into one SHA-256 corpus digest.

    Args:
        paths: Iterable of Paths in corpus order. Each filename, a NUL separator, file bytes, and another NUL separator contribute to the digest; changing order or contents changes the result.

    Returns:
        Lowercase 64-character hexadecimal SHA-256 digest.

    Raises:
        OSError: Any input path cannot be read.

    Example:
        ``combined_digest([Path("story/tcjbf/txt/1.txt"), Path("story/tcjbf/txt/2.txt")])`` computes the ordered two-chapter text digest used to pin an evaluation manifest.
    """
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
