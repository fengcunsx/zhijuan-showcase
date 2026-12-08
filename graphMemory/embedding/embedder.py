from abc import ABC, abstractmethod
from pathlib import Path

import graphMemory.config as config


_embedder_instance = None


class Embedder(ABC):
    """Port for one or many text embeddings used by graph read/write layers.

    Implementations return vectors with the configured embedding dimension.
    Batch output preserves input order and contains one vector per input string.

    Example:
        ``vector = embedder.embed("林弦")``"""

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Embed one text string.

        Args:
            text: Input text to represent, e.g. ``"林弦是修士"``.

        Returns:

            One-dimensional list of floating-point embedding components.

        Example:
            ``vector = embedder.embed("林弦是修士")``"""
        ...

    @abstractmethod
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of strings in input order.

        Args:
            texts: List of text strings, e.g. ``["林弦", "珂珂"]``.

        Returns:

            List of vectors with one vector per input string.

        Example:
            ``vectors = embedder.embed_batch(["林弦", "珂珂"])``"""
        ...


class OpenAIEmbedder(Embedder):
    """Embed text through the configured OpenAI-compatible embeddings API.

    The client and model are loaded from ``graphMemory.config`` at construction.

    Example:
        ``embedder = OpenAIEmbedder()``"""

    def __init__(self):
        """Create an OpenAI embedding client from GraphMemory configuration.

        Returns:

            ``None``. Stores a client and configured embedding model.

        Example:
            ``embedder = OpenAIEmbedder()``"""
        from openai import OpenAI

        self._client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL or None,
        )
        self._model = config.EMBEDDING_MODEL

    def embed(self, text: str) -> list[float]:
        """Request one embedding vector from the configured OpenAI model.

        Args:
            text: Text string to embed, e.g. ``"林弦是修士"``.

        Returns:

            List of floating-point vector components returned by the provider.

        Example:
            ``vector = embedder.embed("林弦是修士")``"""
        result = self._client.embeddings.create(model=self._model, input=text)
        return result.data[0].embedding

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Request embeddings for a list of strings in the same order.

        Args:
            texts: List of text strings, e.g. ``["林弦", "珂珂"]``.

        Returns:

            List of provider vectors aligned with the input list.

        Example:
            ``vectors = embedder.embed_batch(["林弦", "珂珂"])``"""
        result = self._client.embeddings.create(model=self._model, input=texts)
        return [d.embedding for d in result.data]


class LocalEmbedder(Embedder):
    """Embed text with the configured local SentenceTransformer model.

    Output vectors are normalized and retain input order for batch calls.

    Example:
        ``embedder = LocalEmbedder()``"""

    def __init__(self):
        """Load unchanged model weights exclusively from disk/cache.

        Raises:
            RuntimeError: The configured model is unavailable locally. Download
                it explicitly before starting the application; no download or
                remote version check is attempted by this loader.
        """
        from sentence_transformers import SentenceTransformer
        from huggingface_hub import snapshot_download

        try:
            model = config.EMBEDDING_MODEL
            local_path = model if Path(model).is_dir() else snapshot_download(model, local_files_only=True)
            self._model = SentenceTransformer(local_path, local_files_only=True)
        except OSError as error:
            raise RuntimeError(
                "Local embedding model is unavailable in the cache; "
                "download the configured EMBEDDING_MODEL before starting (offline loading)."
            ) from error

    def embed(self, text: str) -> list[float]:
        """Encode one text and return its normalized embedding vector.

        Args:
            text: Text string to embed, e.g. ``"林弦是修士"``.

        Returns:

            List of floating-point normalized vector components.

        Example:
            ``vector = embedder.embed("林弦是修士")``"""
        return self._model.encode(text, normalize_embeddings=True).tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Encode a list of strings into normalized vectors in input order.

        Args:
            texts: List of text strings, e.g. ``["林弦", "珂珂"]``.

        Returns:

            List of normalized vectors, one per input string.

        Example:
            ``vectors = embedder.embed_batch(["林弦", "珂珂"])``"""
        return self._model.encode(
            texts, normalize_embeddings=True
        ).tolist()


def get_embedder() -> Embedder:
    """Return the lazily initialized process-wide embedding implementation.

    Returns:

        Cached ``Embedder`` selected by ``config.EMBEDDING_PROVIDER``.

    Example:
        ``embedder = get_embedder()``"""
    global _embedder_instance
    if _embedder_instance is None:
        provider = config.EMBEDDING_PROVIDER
        if provider == "openai":
            _embedder_instance = OpenAIEmbedder()
        else:
            _embedder_instance = LocalEmbedder()
    return _embedder_instance


def set_embedder(embedder: Embedder) -> None:
    """Set the process-wide embedder used by readers and write middleware.

    Args:
        embedder: Implementation providing callable ``embed(text)`` and
        ``embed_batch(texts)`` methods.

    Returns:

        ``None``. Subsequent ``get_embedder`` calls return this instance.

    Raises:
        TypeError: If either embedding method is missing or not callable.

    Example:
        ``set_embedder(FakeEmbedder())``"""

    if not callable(getattr(embedder, "embed", None)):
        raise TypeError("embedder must implement embed(text)")
    if not callable(getattr(embedder, "embed_batch", None)):
        raise TypeError("embedder must implement embed_batch(texts)")
    global _embedder_instance
    _embedder_instance = embedder
