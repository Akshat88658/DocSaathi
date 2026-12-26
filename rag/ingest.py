"""End-to-end ingestion pipeline: dedupe -> extract -> chunk -> embed -> store."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rag.chunking import chunk_records
from rag.config import AppConfig
from rag.embeddings import EmbeddingProvider
from rag.extractors import extract_file, has_usable_text
from rag.models import ExtractedRecord, FileType
from rag.store import VectorStore
from rag.utils import compute_file_hash, detect_file_type, ensure_project_dirs

ExtractorFn = Callable[[Path, str, AppConfig], list[ExtractedRecord]]


def _empty_text_message(file_name: str, file_type: FileType) -> str:
    """Return a clear, modality-specific message when no usable text was found."""
    if file_type == FileType.IMAGE:
        return f"No usable text could be extracted by OCR from '{file_name}'."
    if file_type == FileType.AUDIO:
        return f"No usable speech text was transcribed from '{file_name}'."
    if file_type == FileType.PDF:
        return (
            f"No usable text found in '{file_name}' "
            "(checked native PDF text and scanned-page OCR)."
        )
    return f"No usable text found in '{file_name}'."


@dataclass(frozen=True)
class IngestResult:
    """Outcome summary for ingesting a single file."""

    file_path: Path
    file_name: str
    file_hash: str | None
    status: str  # "indexed" | "skipped_duplicate" | "skipped_unsupported" | "empty" | "error"
    chunk_count: int = 0
    message: str = ""


def ingest_file(
    file_path: Path | str,
    config: AppConfig,
    store: VectorStore,
    embedder: EmbeddingProvider,
    *,
    extractor: ExtractorFn | None = None,
) -> IngestResult:
    """Ingest one file, skipping it immediately if its SHA-256 hash is indexed."""
    path = Path(file_path)
    if not path.is_file():
        return IngestResult(
            file_path=path,
            file_name=path.name,
            file_hash=None,
            status="error",
            message=f"File not found: {path}",
        )

    try:
        file_type = detect_file_type(path, config.ingestion)
    except ValueError as exc:
        return IngestResult(
            file_path=path,
            file_name=path.name,
            file_hash=None,
            status="skipped_unsupported",
            message=str(exc),
        )

    file_hash = compute_file_hash(path)
    if store.has_file_hash(file_hash):
        return IngestResult(
            file_path=path,
            file_name=path.name,
            file_hash=file_hash,
            status="skipped_duplicate",
            message="Already indexed (matching SHA-256 hash).",
        )

    ensure_project_dirs(config)
    extract_fn = extractor or extract_file
    try:
        records = extract_fn(path, file_hash, config)
    except Exception as exc:
        return IngestResult(
            file_path=path,
            file_name=path.name,
            file_hash=file_hash,
            status="error",
            message=str(exc),
        )

    usable_records = [r for r in records if has_usable_text(r.text)]
    if not usable_records:
        return IngestResult(
            file_path=path,
            file_name=path.name,
            file_hash=file_hash,
            status="empty",
            message=_empty_text_message(path.name, file_type),
        )

    tokenizer = embedder.get_tokenizer()
    chunks = chunk_records(usable_records, config.chunking, tokenizer=tokenizer)
    if not chunks:
        return IngestResult(
            file_path=path,
            file_name=path.name,
            file_hash=file_hash,
            status="empty",
            message=_empty_text_message(path.name, file_type),
        )

    embeddings = embedder.embed_documents([c.text for c in chunks])
    stored = store.add_chunks(chunks, embeddings)
    return IngestResult(
        file_path=path,
        file_name=path.name,
        file_hash=file_hash,
        status="indexed",
        chunk_count=stored,
        message=f"Indexed {stored} chunk(s).",
    )


def ingest_path(
    target: Path | str,
    config: AppConfig,
    store: VectorStore,
    embedder: EmbeddingProvider,
    *,
    extractor: ExtractorFn | None = None,
) -> list[IngestResult]:
    """Ingest a single file or recursively ingest all files inside a directory."""
    path = Path(target)
    if path.is_file():
        return [ingest_file(path, config, store, embedder, extractor=extractor)]
    if path.is_dir():
        results: list[IngestResult] = []
        for child in sorted(p for p in path.rglob("*") if p.is_file()):
            results.append(ingest_file(child, config, store, embedder, extractor=extractor))
        return results
    return [
        IngestResult(
            file_path=path,
            file_name=path.name,
            file_hash=None,
            status="error",
            message=f"Path does not exist: {path}",
        )
    ]
