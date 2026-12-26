"""Application service facade keeping all RAG logic out of ``app.py``.

The Streamlit UI calls only this module so business logic (offline env setup,
safe upload handling, SHA-256 deduplication, deletion, readiness checks, and
error-handled querying) remains cleanly testable without launching Streamlit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rag.config import AppConfig, load_config
from rag.embeddings import (
    EmbeddingProvider,
    LocalEmbeddingModel,
    expected_embedding_dir,
    is_embedding_model_downloaded,
)
from rag.extractors import expected_whisper_dir, is_whisper_model_downloaded
from rag.generate import (
    GenerationError,
    generate_answer,
    is_ollama_model_pulled,
    list_local_ollama_models,
)
from rag.ingest import IngestResult, ingest_file
from rag.models import AnswerResult, ChunkMetadata, FileType
from rag.offline import apply_offline_env
from rag.retrieve import Retriever
from rag.store import IndexedFileSummary, VectorStore
from rag.utils import ensure_project_dirs

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


@dataclass(frozen=True)
class ReadinessStatus:
    """Status snapshot for local models and Ollama shown in the UI sidebar."""

    embedding_ready: bool
    embedding_message: str
    whisper_ready: bool
    whisper_message: str
    ollama_ready: bool
    ollama_message: str


def sanitize_filename(raw_name: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    basename = Path(raw_name.replace("\\", "/")).name
    cleaned = _SAFE_NAME_RE.sub("_", basename).strip(" .")
    if not cleaned:
        raise ValueError("Uploaded file has an invalid or empty filename.")
    return cleaned


def describe_location(meta: ChunkMetadata) -> str:
    """Return a readable location string (page, heading/para, timestamp, or OCR)."""
    if meta.file_type == FileType.PDF and meta.page is not None:
        base = f"Page {meta.page}"
        return f"{base} ({meta.source_note})" if meta.source_note else base
    if meta.file_type in (FileType.DOCX, FileType.DOC):
        parts: list[str] = []
        if meta.heading:
            parts.append(f"Section: {meta.heading}")
        if meta.paragraph is not None:
            parts.append(f"Paragraph {meta.paragraph}")
        if meta.source_note:
            parts.append(meta.source_note)
        return " · ".join(parts) or "Document"
    if meta.file_type == FileType.AUDIO and (
        meta.start_time is not None or meta.end_time is not None
    ):
        start = meta.start_time or 0.0
        end = meta.end_time if meta.end_time is not None else start
        return f"{int(start // 60):02d}:{int(start % 60):02d}–{int(end // 60):02d}:{int(end % 60):02d}"
    return meta.source_note or meta.file_type.value.upper()


class RAGService:
    """High-level offline RAG facade consumed by ``app.py``."""

    def __init__(
        self,
        config: AppConfig,
        store: VectorStore,
        embedder: EmbeddingProvider,
    ) -> None:
        self.config = config
        self.store = store
        self.embedder = embedder
        self.retriever = Retriever(store, embedder, config.retrieval)

    @classmethod
    def from_config(cls, config_path: Path | str | None = None) -> RAGService:
        """Create a service instance configured strictly for offline operation."""
        config = load_config(config_path)
        apply_offline_env(config.offline)
        ensure_project_dirs(config)
        store = VectorStore(
            config.app.chroma_dir,
            config.retrieval,
            anonymized_telemetry=config.offline.chroma_anonymized_telemetry,
        )
        embedder = LocalEmbeddingModel(config.embeddings)
        return cls(config, store, embedder)

    def supported_upload_extensions(self) -> list[str]:
        """Return flat list of file extensions without leading dots for Streamlit."""
        exts: list[str] = []
        for group in self.config.ingestion.supported_extensions.values():
            for ext in group:
                clean = ext.lstrip(".").lower()
                if clean not in exts:
                    exts.append(clean)
        return exts

    def check_readiness(self) -> ReadinessStatus:
        """Inspect local ``models/`` and local Ollama without making remote calls."""
        emb_dir = expected_embedding_dir(self.config.embeddings)
        emb_ready = is_embedding_model_downloaded(self.config.embeddings)
        emb_msg = (
            f"Ready ({self.config.embeddings.model_name})"
            if emb_ready
            else f"Missing at {emb_dir}. Run: python scripts/download_models.py"
        )

        wh_dir = expected_whisper_dir(self.config.ingestion)
        wh_ready = is_whisper_model_downloaded(self.config.ingestion)
        wh_msg = (
            f"Ready (Whisper {self.config.ingestion.whisper_model_size})"
            if wh_ready
            else f"Missing at {wh_dir}. Run: python scripts/download_models.py"
        )

        model_name = self.config.llm.model_name
        try:
            pulled = list_local_ollama_models(
                self.config.llm.base_url,
                timeout_seconds=1,
                allowed_hosts=self.config.offline.allowed_hosts,
            )
            if is_ollama_model_pulled(model_name, pulled):
                ol_ready = True
                ol_msg = f"Ready ({model_name})"
            else:
                ol_ready = False
                ol_msg = f"Model '{model_name}' not pulled. Run: ollama pull {model_name}"
        except GenerationError as exc:
            ol_ready = False
            ol_msg = f"{exc} (then run: ollama pull {model_name})"

        return ReadinessStatus(
            embedding_ready=emb_ready,
            embedding_message=emb_msg,
            whisper_ready=wh_ready,
            whisper_message=wh_msg,
            ollama_ready=ol_ready,
            ollama_message=ol_msg,
        )

    def ingest_uploaded_bytes(
        self,
        raw_filename: str,
        content: bytes,
    ) -> IngestResult:
        """Safely write uploaded bytes locally, ingest, and clean up if skipped/failed."""
        safe_name = sanitize_filename(raw_filename)
        uploads_dir = self.config.app.uploads_dir
        uploads_dir.mkdir(parents=True, exist_ok=True)
        dest = uploads_dir / safe_name

        # Avoid overwriting an existing file with the same name before hashing.
        if dest.exists():
            stem = dest.stem
            suffix = dest.suffix
            counter = 1
            while dest.exists():
                dest = uploads_dir / f"{stem}_{counter}{suffix}"
                counter += 1

        dest.write_bytes(content)
        result = ingest_file(dest, self.config, self.store, self.embedder)
        if result.status != "indexed" and dest.exists():
            dest.unlink(missing_ok=True)
        return result

    def list_files(self) -> list[IndexedFileSummary]:
        """List all indexed files stored in ChromaDB."""
        return self.store.list_indexed_files()

    def delete_file(self, file_hash: str) -> int:
        """Delete an indexed file's chunks from ChromaDB by hash or prefix."""
        return self.store.delete_file(file_hash)

    def ask(
        self,
        question: str,
        *,
        mode: str = "semantic",
        top_k: int | None = None,
    ) -> AnswerResult:
        """Retrieve relevant chunks and generate a cited answer locally."""
        clean_q = question.strip()
        if not clean_q:
            raise ValueError("Please enter a question.")
        retrieved = self.retriever.retrieve(clean_q, mode=mode, top_k=top_k)
        return generate_answer(
            clean_q,
            retrieved,
            self.config.llm,
            self.config.retrieval,
            allowed_hosts=self.config.offline.allowed_hosts,
        )
