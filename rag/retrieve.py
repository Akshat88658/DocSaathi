"""Dense semantic retrieval (ChromaDB) and BM25 keyword baseline."""

from __future__ import annotations

import importlib
import re

from rag.config import RetrievalSettings
from rag.embeddings import EmbeddingProvider
from rag.models import DocumentChunk, RetrievedChunk
from rag.store import VectorStore

_WORD_RE = re.compile(r"[a-z0-9]+")
_RRF_K = 60


def reciprocal_rank_fusion(
    dense_hits: list[RetrievedChunk],
    bm25_hits: list[RetrievedChunk],
    top_k: int,
    *,
    rrf_k: int = _RRF_K,
) -> list[RetrievedChunk]:
    """Fuse dense and BM25 rankings using Reciprocal Rank Fusion (RRF).

    ``score(chunk) = sum(1 / (rrf_k + rank_i))`` — combines semantic meaning
    with exact keyword hits (e.g. ``abstract`` or author names) cleanly.
    """
    scores: dict[str, float] = {}
    chunks: dict[str, DocumentChunk] = {}

    for hit_list in (dense_hits, bm25_hits):
        # Skip zero-score BM25 misses so non-matching docs never get an RRF boost.
        valid_hits = [
            h for h in hit_list if not (h.retriever == "bm25" and h.score <= 0.0)
        ]
        for rank, hit in enumerate(valid_hits, start=1):
            cid = hit.chunk.metadata.chunk_id
            scores[cid] = scores.get(cid, 0.0) + (1.0 / float(rrf_k + rank))
            chunks[cid] = hit.chunk

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return [
        RetrievedChunk(
            chunk=chunks[cid],
            score=float(score),
            retriever="hybrid",
        )
        for cid, score in ranked
    ]


_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
        "for", "from", "how", "in", "is", "it", "of", "on", "or", "that",
        "the", "their", "this", "to", "was", "were", "what", "when", "where",
        "which", "who", "whom", "why", "will", "with",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with stopword filtering for BM25."""
    tokens = _WORD_RE.findall(text.lower())
    filtered = [t for t in tokens if t not in _STOPWORDS]
    return filtered if filtered else tokens


class BM25Retriever:
    """Keyword-based baseline retriever using ``rank_bm25`` (BM25Okapi)."""

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self._chunks = chunks
        self._bm25 = None
        if chunks:
            try:
                rank_bm25 = importlib.import_module("rank_bm25")
            except ImportError as exc:
                raise RuntimeError(
                    "Missing Python package 'rank_bm25'. "
                    "Install it in your Python 3.11 .venv before using BM25 search."
                ) from exc
            corpus = [tokenize_for_bm25(c.text) for c in chunks]
            self._bm25 = rank_bm25.BM25Okapi(corpus)

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Return up to ``top_k`` chunks ranked by BM25 keyword relevance."""
        if not self._chunks or self._bm25 is None:
            return []
        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            enumerate(scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:top_k]
        return [
            RetrievedChunk(
                chunk=self._chunks[idx],
                score=float(score),
                retriever="bm25",
            )
            for idx, score in ranked
        ]


class Retriever:
    """Unified retriever supporting ``semantic`` (default) and ``bm25`` modes."""

    def __init__(
        self,
        store: VectorStore,
        embedder: EmbeddingProvider,
        settings: RetrievalSettings,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._settings = settings

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "semantic",
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant chunks for ``query`` using the requested mode."""
        clean_query = query.strip()
        if not clean_query:
            return []

        if mode == "semantic":
            k = top_k if top_k is not None else self._settings.top_k
            query_vec = self._embedder.embed_query(clean_query)
            return self._store.query(query_vec, top_k=k)

        if mode == "bm25":
            k = top_k if top_k is not None else self._settings.bm25_top_k
            chunks = self._store.get_all_chunks()
            return BM25Retriever(chunks).retrieve(clean_query, top_k=k)

        if mode == "hybrid":
            k = top_k if top_k is not None else self._settings.top_k
            pool = max(k * 2, 10)
            query_vec = self._embedder.embed_query(clean_query)
            dense_hits = self._store.query(query_vec, top_k=pool)
            chunks = self._store.get_all_chunks()
            bm25_hits = BM25Retriever(chunks).retrieve(clean_query, top_k=pool)
            return reciprocal_rank_fusion(dense_hits, bm25_hits, top_k=k)

        raise ValueError(
            f"Unsupported retrieval mode {mode!r}; expected 'semantic', 'bm25', or 'hybrid'."
        )
