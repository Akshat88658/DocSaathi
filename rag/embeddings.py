"""Local Sentence Transformers embedding wrapper (offline-only at runtime).

Models must be pre-downloaded into ``config.embeddings.model_cache_dir`` using
``scripts/download_models.py``. At runtime we strictly pass
``local_files_only=True`` so no remote Hugging Face call can ever happen.
"""

from __future__ import annotations

import hashlib
import importlib
import math
from pathlib import Path
from typing import Any, Protocol

from rag.config import EmbeddingSettings


def expected_embedding_dir(settings: EmbeddingSettings) -> Path:
    """Return the exact local folder under ``models/`` for the embedding model."""
    safe_name = settings.model_name.replace("/", "__")
    return settings.model_cache_dir / safe_name


def is_embedding_model_downloaded(settings: EmbeddingSettings) -> bool:
    """Return ``True`` if the local embedding model directory exists and is non-empty."""
    model_dir = expected_embedding_dir(settings)
    return model_dir.is_dir() and any(model_dir.iterdir())


class EmbeddingProvider(Protocol):
    """Interface shared by local SentenceTransformers and test doubles."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks (no query instruction prefix)."""

    def embed_query(self, query: str) -> list[float]:
        """Embed a user search query (applies configured query prefix)."""

    def get_tokenizer(self) -> Any:
        """Return a tokenizer exposing ``encode(text)`` and ``decode(ids)``."""


class _HFTokenizerAdapter:
    """Adapts a Hugging Face tokenizer to :class:`rag.chunking.TokenCounter`."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def decode(self, token_ids: list[int]) -> str:
        return str(self._tokenizer.decode(token_ids, skip_special_tokens=True))


class LocalEmbeddingModel:
    """Offline Sentence Transformers wrapper reading strictly from local disk."""

    def __init__(self, settings: EmbeddingSettings) -> None:
        self._settings = settings
        self._model: Any = None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            st_mod = importlib.import_module("sentence_transformers")
        except ImportError as exc:
            raise RuntimeError(
                "Missing Python package 'sentence-transformers'. "
                "Install it in your Python 3.11 .venv before embedding."
            ) from exc

        model_dir = expected_embedding_dir(self._settings)
        if not is_embedding_model_downloaded(self._settings):
            raise FileNotFoundError(
                f"Local embedding model '{self._settings.model_name}' not found at "
                f"'{model_dir}'. Run `python scripts/download_models.py` once while online "
                f"to save models into models/."
            )
        self._model = st_mod.SentenceTransformer(
            str(model_dir),
            device=self._settings.device,
            local_files_only=True,
        )
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Encode document chunks in configured batches (normalized if set)."""
        if not texts:
            return []
        model = self._ensure_loaded()
        vectors = model.encode(
            texts,
            batch_size=self._settings.batch_size,
            normalize_embeddings=self._settings.normalize_embeddings,
            show_progress_bar=False,
        )
        return [list(map(float, row)) for row in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Encode one user query with ``embeddings.query_prefix`` prepended."""
        model = self._ensure_loaded()
        prefixed = f"{self._settings.query_prefix}{query}".strip()
        vector = model.encode(
            [prefixed],
            batch_size=1,
            normalize_embeddings=self._settings.normalize_embeddings,
            show_progress_bar=False,
        )[0]
        return [float(x) for x in vector]

    def get_tokenizer(self) -> _HFTokenizerAdapter:
        """Expose the loaded embedding model's exact local tokenizer."""
        model = self._ensure_loaded()
        return _HFTokenizerAdapter(model.tokenizer)


class HashEmbeddingModel:
    """Deterministic offline bag-of-words hash embedder for unit tests ONLY.

    Never used in production; lets the full ingest -> store -> retrieve -> CLI
    pipeline be tested without PyTorch or downloaded model weights.
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = [t.lower().strip(".,!?;:\"'()[]{}") for t in text.split()]
        for tok in tokens:
            if not tok:
                continue
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)

    def get_tokenizer(self) -> Any:
        from rag.chunking import WhitespaceTokenizer

        return WhitespaceTokenizer()
