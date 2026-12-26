"""Persistent local ChromaDB store with telemetry disabled.

Provides deduplication by SHA-256 ``file_hash``, chunk persistence, file
listing/deletion, full chunk export (for rebuilding the BM25 baseline), and
cosine similarity search returning :class:`RetrievedChunk` objects.
"""

from __future__ import annotations

import gc
import importlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag.config import RetrievalSettings
from rag.models import ChunkMetadata, DocumentChunk, FileType, RetrievedChunk


@dataclass(frozen=True)
class IndexedFileSummary:
    """Summary of one indexed file stored in the local vector database."""

    file_hash: str
    file_name: str
    file_type: str
    chunk_count: int


def _metadata_from_dict(raw: dict[str, Any]) -> ChunkMetadata:
    """Reconstruct a validated :class:`ChunkMetadata` from ChromaDB storage."""
    return ChunkMetadata(
        file_name=str(raw["file_name"]),
        file_type=FileType(str(raw["file_type"])),
        file_hash=str(raw["file_hash"]),
        chunk_id=str(raw["chunk_id"]),
        page=int(raw["page"]) if "page" in raw else None,
        heading=str(raw["heading"]) if "heading" in raw else None,
        paragraph=int(raw["paragraph"]) if "paragraph" in raw else None,
        start_time=float(raw["start_time"]) if "start_time" in raw else None,
        end_time=float(raw["end_time"]) if "end_time" in raw else None,
        source_note=str(raw["source_note"]) if "source_note" in raw else None,
    )


class VectorStore:
    """Wrapper over a persistent local ChromaDB collection."""

    def __init__(
        self,
        persist_dir: Path | str,
        settings: RetrievalSettings,
        *,
        anonymized_telemetry: bool = False,
        collection: Any | None = None,
    ) -> None:
        self._persist_dir = Path(persist_dir)
        self._settings = settings
        self._anonymized_telemetry = anonymized_telemetry
        self._client: Any | None = None
        self._collection = collection

    def _get_collection(self) -> Any:
        if self._collection is not None:
            return self._collection
        try:
            chromadb = importlib.import_module("chromadb")
            chroma_cfg = importlib.import_module("chromadb.config")
        except ImportError as exc:
            raise RuntimeError(
                "Missing Python package 'chromadb'. "
                "Install it in your Python 3.11 .venv before using vector storage."
            ) from exc

        self._persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self._persist_dir),
            settings=chroma_cfg.Settings(
                anonymized_telemetry=self._anonymized_telemetry,
                allow_reset=False,
            ),
        )
        self._collection = self._client.get_or_create_collection(
            name=self._settings.collection_name,
            metadata={"hnsw:space": self._settings.distance_metric},
        )
        return self._collection

    def close(self) -> None:
        """Release the local ChromaDB client reference (helps clean teardown on Windows)."""
        self._collection = None
        self._client = None
        gc.collect()

    def count(self) -> int:
        """Return total number of stored chunks."""
        return int(self._get_collection().count())

    def has_file_hash(self, file_hash: str) -> bool:
        """Return ``True`` if any chunk with this SHA-256 hash is already stored."""
        result = self._get_collection().get(
            where={"file_hash": file_hash},
            include=[],
        )
        return bool(result.get("ids"))

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Store aligned chunks and embedding vectors in ChromaDB."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return 0
        self._get_collection().upsert(
            ids=[c.metadata.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata.to_chroma_dict() for c in chunks],
            embeddings=embeddings,
        )
        return len(chunks)

    def get_all_chunks(self) -> list[DocumentChunk]:
        """Load all stored chunks (used to rebuild the in-memory BM25 index)."""
        result = self._get_collection().get(include=["documents", "metadatas"])
        docs = result.get("documents") or []
        metas = result.get("metadatas") or []
        return [
            DocumentChunk(text=str(doc), metadata=_metadata_from_dict(meta))
            for doc, meta in zip(docs, metas)
        ]

    def list_indexed_files(self) -> list[IndexedFileSummary]:
        """Return grouped summary counts for every indexed file."""
        result = self._get_collection().get(include=["metadatas"])
        grouped: dict[str, dict[str, Any]] = {}
        for meta in result.get("metadatas") or []:
            fhash = str(meta["file_hash"])
            entry = grouped.get(fhash)
            if entry is None:
                grouped[fhash] = {
                    "file_hash": fhash,
                    "file_name": str(meta["file_name"]),
                    "file_type": str(meta["file_type"]),
                    "chunk_count": 1,
                }
            else:
                entry["chunk_count"] += 1
        return [
            IndexedFileSummary(**item)
            for item in sorted(grouped.values(), key=lambda x: x["file_name"].lower())
        ]

    def delete_file(self, file_hash_or_prefix: str) -> int:
        """Delete all chunks matching a full SHA-256 hash or unique prefix."""
        prefix = file_hash_or_prefix.strip().lower()
        if not prefix:
            raise ValueError("file_hash_or_prefix must not be empty")
        matches = [
            f.file_hash
            for f in self.list_indexed_files()
            if f.file_hash.lower().startswith(prefix)
        ]
        if not matches:
            return 0
        if len(matches) > 1:
            raise ValueError(
                f"Hash prefix {prefix!r} matches {len(matches)} files; provide more characters."
            )
        target_hash = matches[0]
        existing = self._get_collection().get(where={"file_hash": target_hash}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self._get_collection().delete(ids=ids)
        return len(ids)

    def query(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        """Return up to ``top_k`` chunks ranked by cosine similarity."""
        total = self.count()
        if total == 0:
            return []
        n_results = min(top_k, total)
        raw = self._get_collection().query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for doc, meta, dist in zip(docs, metas, dists):
            # Chroma cosine distance = 1 - cosine_similarity -> invert cleanly.
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            chunk = DocumentChunk(text=str(doc), metadata=_metadata_from_dict(meta))
            results.append(
                RetrievedChunk(chunk=chunk, score=similarity, retriever="semantic")
            )
        return results


class InMemoryCollection:
    """Tiny local ChromaDB-compatible collection for unit tests ONLY.

    Supports ``count``, ``get``, ``upsert``, ``delete``, and cosine ``query``
    matching ChromaDB's return structure so store/retrieve/ingest/CLI tests run
    cleanly even before ``chromadb`` is installed.
    """

    def __init__(self) -> None:
        self._items: dict[str, tuple[str, dict[str, Any], list[float]]] = {}

    def count(self) -> int:
        return len(self._items)

    def upsert(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        for cid, doc, meta, emb in zip(ids, documents, metadatas, embeddings):
            self._items[cid] = (doc, dict(meta), list(emb))

    def get(
        self,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, list[Any]]:
        inc = set(include or [])
        ids: list[str] = []
        docs: list[str] = []
        metas: list[dict[str, Any]] = []
        for cid, (doc, meta, _emb) in self._items.items():
            if where and not all(meta.get(k) == v for k, v in where.items()):
                continue
            ids.append(cid)
            if "documents" in inc:
                docs.append(doc)
            if "metadatas" in inc:
                metas.append(dict(meta))
        return {"ids": ids, "documents": docs, "metadatas": metas}

    def delete(self, ids: list[str]) -> None:
        for cid in ids:
            self._items.pop(cid, None)

    @staticmethod
    def _cosine_distance(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 1.0
        return max(0.0, 1.0 - (dot / (na * nb)))

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int,
        include: list[str] | None = None,
    ) -> dict[str, list[list[Any]]]:
        q_emb = query_embeddings[0]
        scored = [
            (self._cosine_distance(q_emb, emb), doc, meta)
            for doc, meta, emb in self._items.values()
        ]
        scored.sort(key=lambda item: item[0])
        top = scored[:n_results]
        return {
            "documents": [[item[1] for item in top]],
            "metadatas": [[dict(item[2]) for item in top]],
            "distances": [[item[0] for item in top]],
        }
