"""Typed configuration loader reading all settings from ``config.yaml``.

Keeping every path, threshold, and model name in one YAML file lets students
swap models or tune chunking without editing Python source code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@dataclass(frozen=True)
class AppSettings:
    """General application metadata and local storage paths."""

    name: str
    project_id: str
    data_dir: Path
    uploads_dir: Path
    chroma_dir: Path
    temp_dir: Path
    logs_dir: Path


@dataclass(frozen=True)
class OfflineSettings:
    """Environment flags and host allowlist enforcing offline operation."""

    hf_hub_offline: bool
    transformers_offline: bool
    hf_datasets_offline: bool
    chroma_anonymized_telemetry: bool
    streamlit_gather_usage_stats: bool
    allowed_hosts: tuple[str, ...]


@dataclass(frozen=True)
class IngestionSettings:
    """Supported formats and settings for OCR, DOC conversion, and Whisper."""

    supported_extensions: dict[str, tuple[str, ...]]
    max_file_size_mb: int
    libreoffice_path: str | None
    tesseract_path: str | None
    ocr_language: str
    ocr_pdf_dpi: int
    ocr_preprocess: bool
    whisper_model_size: str
    whisper_model_cache_dir: Path
    whisper_device: str
    whisper_compute_type: str


@dataclass(frozen=True)
class ChunkingSettings:
    """Token-based splitting parameters aligned with the embedding model limit."""

    target_tokens: int
    overlap_tokens: int
    max_tokens: int
    min_tokens: int


@dataclass(frozen=True)
class EmbeddingSettings:
    """Local Sentence Transformers embedding configuration."""

    model_name: str
    model_cache_dir: Path
    query_prefix: str
    batch_size: int
    normalize_embeddings: bool
    device: str


@dataclass(frozen=True)
class RetrievalSettings:
    """Vector store (ChromaDB) and keyword baseline (BM25) parameters."""

    collection_name: str
    top_k: int
    bm25_top_k: int
    distance_metric: str
    min_similarity_score: float


@dataclass(frozen=True)
class LLMSettings:
    """Local Ollama LLM generation configuration."""

    provider: str
    base_url: str
    model_name: str
    fallback_model_name: str | None
    temperature: float
    num_ctx: int
    timeout_seconds: int
    not_found_message: str
    system_prompt: str


@dataclass(frozen=True)
class EvaluationSettings:
    """Evaluation settings for Precision@K, Recall@K, MRR, and reporting."""

    k_values: tuple[int, ...]
    results_dir: Path


@dataclass(frozen=True)
class AppConfig:
    """Top-level immutable configuration object for the whole pipeline."""

    root_dir: Path
    app: AppSettings
    offline: OfflineSettings
    ingestion: IngestionSettings
    chunking: ChunkingSettings
    embeddings: EmbeddingSettings
    retrieval: RetrievalSettings
    llm: LLMSettings
    evaluation: EvaluationSettings


def _require_section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    """Return a required YAML mapping section or raise ``ValueError``."""
    section = raw.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"Missing or invalid config section: '{name}'")
    return section


def _require_key(section: dict[str, Any], key: str, section_name: str) -> Any:
    """Return a required key from a config section or raise ``ValueError``."""
    if key not in section:
        raise ValueError(f"Missing required key '{section_name}.{key}' in config.yaml")
    return section[key]


def _resolve_path(root_dir: Path, value: str) -> Path:
    """Resolve relative config paths against ``root_dir``."""
    path = Path(value)
    return path if path.is_absolute() else (root_dir / path).resolve()


def _validate_config(config: AppConfig) -> None:
    """Validate logical invariants across configuration values."""
    ch = config.chunking
    if ch.target_tokens <= 0:
        raise ValueError("chunking.target_tokens must be positive")
    if ch.max_tokens <= 0 or ch.target_tokens > ch.max_tokens:
        raise ValueError("chunking.target_tokens must be > 0 and <= max_tokens")
    if not (0 <= ch.overlap_tokens < ch.target_tokens):
        raise ValueError("chunking.overlap_tokens must be >= 0 and < target_tokens")
    if ch.min_tokens < 0 or ch.min_tokens > ch.target_tokens:
        raise ValueError("chunking.min_tokens must be >= 0 and <= target_tokens")
    if config.retrieval.top_k <= 0 or config.retrieval.bm25_top_k <= 0:
        raise ValueError("retrieval.top_k and retrieval.bm25_top_k must be positive")
    if not (0.0 <= config.retrieval.min_similarity_score <= 1.0):
        raise ValueError("retrieval.min_similarity_score must be between 0.0 and 1.0")
    if config.ingestion.ocr_pdf_dpi <= 0:
        raise ValueError("ingestion.ocr_pdf_dpi must be positive")
    if not config.embeddings.model_name.strip():
        raise ValueError("embeddings.model_name must not be empty")
    if config.embeddings.batch_size <= 0:
        raise ValueError("embeddings.batch_size must be positive")
    if not config.llm.model_name.strip():
        raise ValueError("llm.model_name must not be empty")
    if config.llm.num_ctx <= 0:
        raise ValueError("llm.num_ctx must be positive")
    if config.ingestion.max_file_size_mb <= 0:
        raise ValueError("ingestion.max_file_size_mb must be positive")
    if not config.offline.allowed_hosts:
        raise ValueError("offline.allowed_hosts must contain at least one local host")
    if any(k <= 0 for k in config.evaluation.k_values):
        raise ValueError("evaluation.k_values must contain only positive integers")


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """Load, parse, and validate ``config.yaml`` into an :class:`AppConfig`.

    Parameters
    ----------
    config_path:
        Optional path to a YAML config file. Defaults to ``config.yaml`` at the
        repository root.
    """
    path = Path(config_path).resolve() if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError("config.yaml must contain a top-level YAML mapping")

    root_dir = path.parent

    app_raw = _require_section(raw, "app")
    offline_raw = _require_section(raw, "offline")
    ingestion_raw = _require_section(raw, "ingestion")
    chunking_raw = _require_section(raw, "chunking")
    embeddings_raw = _require_section(raw, "embeddings")
    retrieval_raw = _require_section(raw, "retrieval")
    llm_raw = _require_section(raw, "llm")
    eval_raw = _require_section(raw, "evaluation")

    raw_exts = _require_key(ingestion_raw, "supported_extensions", "ingestion")
    if not isinstance(raw_exts, dict):
        raise ValueError("ingestion.supported_extensions must be a mapping")
    normalized_exts: dict[str, tuple[str, ...]] = {
        str(file_type).lower(): tuple(str(ext).lower() for ext in exts)
        for file_type, exts in raw_exts.items()
    }

    fallback_model = llm_raw.get("fallback_model_name")
    # Optional env override (e.g. D:\OfflineRAG\models on laptops with tight C: space).
    models_root_env = os.environ.get("RAG_MODELS_DIR", "").strip()
    if models_root_env:
        models_root = Path(models_root_env).resolve()
        emb_cache_dir = models_root / "embeddings"
        whisper_cache_dir = models_root / "whisper"
    else:
        emb_cache_dir = _resolve_path(
            root_dir, str(_require_key(embeddings_raw, "model_cache_dir", "embeddings"))
        )
        whisper_cache_dir = _resolve_path(
            root_dir,
            str(_require_key(ingestion_raw, "whisper_model_cache_dir", "ingestion")),
        )

    config = AppConfig(
        root_dir=root_dir,
        app=AppSettings(
            name=str(_require_key(app_raw, "name", "app")),
            project_id=str(_require_key(app_raw, "project_id", "app")),
            data_dir=_resolve_path(root_dir, str(_require_key(app_raw, "data_dir", "app"))),
            uploads_dir=_resolve_path(
                root_dir, str(_require_key(app_raw, "uploads_dir", "app"))
            ),
            chroma_dir=_resolve_path(
                root_dir, str(_require_key(app_raw, "chroma_dir", "app"))
            ),
            temp_dir=_resolve_path(root_dir, str(_require_key(app_raw, "temp_dir", "app"))),
            logs_dir=_resolve_path(root_dir, str(_require_key(app_raw, "logs_dir", "app"))),
        ),
        offline=OfflineSettings(
            hf_hub_offline=bool(_require_key(offline_raw, "hf_hub_offline", "offline")),
            transformers_offline=bool(
                _require_key(offline_raw, "transformers_offline", "offline")
            ),
            hf_datasets_offline=bool(
                _require_key(offline_raw, "hf_datasets_offline", "offline")
            ),
            chroma_anonymized_telemetry=bool(
                _require_key(offline_raw, "chroma_anonymized_telemetry", "offline")
            ),
            streamlit_gather_usage_stats=bool(
                _require_key(offline_raw, "streamlit_gather_usage_stats", "offline")
            ),
            allowed_hosts=tuple(
                str(h).lower() for h in _require_key(offline_raw, "allowed_hosts", "offline")
            ),
        ),
        ingestion=IngestionSettings(
            supported_extensions=normalized_exts,
            max_file_size_mb=int(
                _require_key(ingestion_raw, "max_file_size_mb", "ingestion")
            ),
            libreoffice_path=ingestion_raw.get("libreoffice_path"),
            tesseract_path=ingestion_raw.get("tesseract_path"),
            ocr_language=str(_require_key(ingestion_raw, "ocr_language", "ingestion")),
            ocr_pdf_dpi=int(ingestion_raw.get("ocr_pdf_dpi", 200)),
            ocr_preprocess=bool(ingestion_raw.get("ocr_preprocess", True)),
            whisper_model_size=str(
                _require_key(ingestion_raw, "whisper_model_size", "ingestion")
            ),
            whisper_model_cache_dir=whisper_cache_dir,
            whisper_device=str(_require_key(ingestion_raw, "whisper_device", "ingestion")),
            whisper_compute_type=str(
                _require_key(ingestion_raw, "whisper_compute_type", "ingestion")
            ),
        ),
        chunking=ChunkingSettings(
            target_tokens=int(_require_key(chunking_raw, "target_tokens", "chunking")),
            overlap_tokens=int(_require_key(chunking_raw, "overlap_tokens", "chunking")),
            max_tokens=int(_require_key(chunking_raw, "max_tokens", "chunking")),
            min_tokens=int(_require_key(chunking_raw, "min_tokens", "chunking")),
        ),
        embeddings=EmbeddingSettings(
            model_name=str(_require_key(embeddings_raw, "model_name", "embeddings")),
            model_cache_dir=emb_cache_dir,
            query_prefix=str(embeddings_raw.get("query_prefix", "")),
            batch_size=int(_require_key(embeddings_raw, "batch_size", "embeddings")),
            normalize_embeddings=bool(
                _require_key(embeddings_raw, "normalize_embeddings", "embeddings")
            ),
            device=str(_require_key(embeddings_raw, "device", "embeddings")),
        ),
        retrieval=RetrievalSettings(
            collection_name=str(_require_key(retrieval_raw, "collection_name", "retrieval")),
            top_k=int(_require_key(retrieval_raw, "top_k", "retrieval")),
            bm25_top_k=int(_require_key(retrieval_raw, "bm25_top_k", "retrieval")),
            distance_metric=str(_require_key(retrieval_raw, "distance_metric", "retrieval")),
            min_similarity_score=float(retrieval_raw.get("min_similarity_score", 0.30)),
        ),
        llm=LLMSettings(
            provider=str(_require_key(llm_raw, "provider", "llm")),
            base_url=str(_require_key(llm_raw, "base_url", "llm")).rstrip("/"),
            model_name=str(_require_key(llm_raw, "model_name", "llm")),
            fallback_model_name=str(fallback_model) if fallback_model else None,
            temperature=float(_require_key(llm_raw, "temperature", "llm")),
            num_ctx=int(_require_key(llm_raw, "num_ctx", "llm")),
            timeout_seconds=int(_require_key(llm_raw, "timeout_seconds", "llm")),
            not_found_message=str(
                llm_raw.get(
                    "not_found_message",
                    "I could not find the answer in the uploaded documents.",
                )
            ),
            system_prompt=str(_require_key(llm_raw, "system_prompt", "llm")),
        ),
        evaluation=EvaluationSettings(
            k_values=tuple(int(k) for k in _require_key(eval_raw, "k_values", "evaluation")),
            results_dir=_resolve_path(
                root_dir, str(_require_key(eval_raw, "results_dir", "evaluation"))
            ),
        ),
    )
    _validate_config(config)
    return config
