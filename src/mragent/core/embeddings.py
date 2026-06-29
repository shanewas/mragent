"""
Embedding backends for MRAgent-OSS v0.1.

Two implementations of the :class:`Embeddings` protocol:

* :class:`OpenAIEmbeddings` — ``text-embedding-3-small`` (1536-d) by default;
  switchable to ``text-embedding-3-large`` (3072-d) via the *model* argument.
* :class:`LocalEmbeddings` — ``sentence-transformers/all-MiniLM-L6-v2`` via
  a *lazy* import of the optional ``sentence-transformers`` package.

Both return **L2-normalised** numpy arrays, so downstream cosine similarity
collapses to a dot product — this is what the retrieval loop wants.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class Embeddings(ABC):
    """Embedding backend protocol.

    Implementations must return L2-normalised float32 arrays.
    """

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed *texts* into an ``(N, D)`` float32 array."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Embedding dimensionality."""


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------


class OpenAIEmbeddings(Embeddings):
    """OpenAI embedding backend (also works against OpenAI-compatible hosts).

    Parameters
    ----------
    model:
        Embedding model name. Default ``text-embedding-3-small`` (1536-d).
        Pass ``text-embedding-3-large`` for 3072-d.
    api_key:
        OpenAI API key. Defaults to ``OPENAI_API_KEY`` env var.
    base_url:
        Optional OpenAI-compatible base URL (OpenRouter, vLLM, …).
    dimensions:
        Force a specific output dimensionality. ``None`` uses the model's
        native dimensionality.
    """

    DEFAULT_MODEL = "text-embedding-3-small"
    KNOWN_DIMS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        dimensions: Optional[int] = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self.dimensions = dimensions
        self._client = None  # lazy

    @property
    def dim(self) -> int:
        if self.dimensions is not None:
            return int(self.dimensions)
        if self.model in self.KNOWN_DIMS:
            return self.KNOWN_DIMS[self.model]
        return 1536  # safe default

    def _get_client(self):  # pragma: no cover (network)
        if self._client is None:
            from openai import OpenAI  # type: ignore
            kwargs = {}
            if self.api_key:
                kwargs["api_key"] = self.api_key
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs)
        return self._client

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        client = self._get_client()
        kwargs = {"model": self.model, "input": list(texts)}
        if self.dimensions is not None:
            kwargs["dimensions"] = int(self.dimensions)
        resp = client.embeddings.create(**kwargs)
        arr = np.asarray([d.embedding for d in resp.data], dtype=np.float32)
        return _l2_normalize(arr)


# ---------------------------------------------------------------------------
# Local (sentence-transformers)
# ---------------------------------------------------------------------------


class LocalEmbeddings(Embeddings):
    """Local sentence-transformers backend.

    Requires the optional ``sentence-transformers`` package — install with::

        pip install "mragent[embeddings-local]"

    The model is loaded once on first call to :py:meth:`embed`.
    """

    DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    DEFAULT_DIM = 384

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        self.model = model
        self._model = None
        # Determine dim from the model name if it's a known alias; otherwise
        # we discover it lazily on first embed().
        self._dim_hint: Optional[int] = None
        if "MiniLM-L6" in self.model:
            self._dim_hint = 384
        elif "mpnet" in self.model.lower():
            self._dim_hint = 768

    @property
    def dim(self) -> int:
        if self._dim_hint is not None:
            return self._dim_hint
        if self._model is not None:
            return int(self._model.get_sentence_embedding_dimension())
        return self.DEFAULT_DIM

    def _load(self):  # pragma: no cover (heavy)
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "LocalEmbeddings requires the 'sentence-transformers' package. "
                    "Install with: pip install 'mragent[embeddings-local]'"
                ) from exc
            self._model = SentenceTransformer(self.model)
            try:
                self._dim_hint = int(self._model.get_sentence_embedding_dimension())
            except Exception:
                pass

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        self._load()
        # sentence-transformers handles batch encoding.
        arr = self._model.encode(  # pragma: no cover
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(arr, dtype=np.float32)


# ---------------------------------------------------------------------------
# Deterministic (for tests)
# ---------------------------------------------------------------------------


class DeterministicEmbeddings(Embeddings):
    """Hash-based deterministic embedding for tests. No API key required.

    Maps each text to a fixed-dim vector via a stable hash. The output
    is L2-normalised so cosine similarity is well-defined.
    """

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in t.lower().split():
                h = hash(tok) % (2**32)
                # Spread across multiple dims with a small stride.
                for k in range(4):
                    idx = (h + k * 7919) % self._dim
                    sign = 1.0 if (h >> k) & 1 else -1.0
                    out[i, idx] += sign
        return _l2_normalize(out)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return (arr / norms).astype(np.float32)


def make_embeddings(
    backend: str = "openai",
    model: Optional[str] = None,
    **kwargs,
) -> Embeddings:
    """Factory mirroring :func:`make_storage` for embeddings."""
    b = (backend or "openai").lower()
    if b == "openai":
        return OpenAIEmbeddings(model=model or OpenAIEmbeddings.DEFAULT_MODEL, **kwargs)
    if b in ("local", "sentence-transformers", "st"):
        return LocalEmbeddings(model=model or LocalEmbeddings.DEFAULT_MODEL)
    if b in ("deterministic", "hash", "test"):
        dim = int(kwargs.pop("dim", 64))
        return DeterministicEmbeddings(dim=dim)
    raise ValueError(f"unknown embeddings backend: {backend!r}")
