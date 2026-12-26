"""Small reusable helpers for hashing, chunk IDs, file types, and directories."""

from __future__ import annotations

import hashlib
from pathlib import Path

from rag.config import AppConfig, IngestionSettings
from rag.models import FileType

_HASH_BUFFER_SIZE = 65536


def compute_file_hash(file_path: Path | str) -> str:
    """Compute the SHA-256 hex digest of a file in streaming chunks."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {path}")

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(_HASH_BUFFER_SIZE)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def make_chunk_id(file_hash: str, chunk_index: int) -> str:
    """Build a deterministic chunk ID from the file hash and chunk index."""
    if not file_hash.strip():
        raise ValueError("file_hash must not be empty")
    if chunk_index < 0:
        raise ValueError("chunk_index must be non-negative")
    return f"{file_hash[:12]}_{chunk_index:04d}"


def detect_file_type(
    file_path: Path | str, ingestion: IngestionSettings
) -> FileType:
    """Map a file extension to its :class:`FileType` using ``config.yaml``."""
    ext = Path(file_path).suffix.lower()
    for type_name, extensions in ingestion.supported_extensions.items():
        if ext in extensions:
            return FileType(type_name)
    raise ValueError(f"Unsupported file extension: {ext!r}")


def ensure_project_dirs(config: AppConfig) -> None:
    """Create local runtime directories defined in ``config.yaml``."""
    for directory in (
        config.app.data_dir,
        config.app.uploads_dir,
        config.app.chroma_dir,
        config.app.temp_dir,
        config.app.logs_dir,
        config.embeddings.model_cache_dir,
        config.ingestion.whisper_model_cache_dir,
        config.evaluation.results_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
