"""One-time setup script to download local models into ``models/``.

This is the ONLY script in the repository allowed to download models from the
internet. At runtime, the app enforces ``HF_HUB_OFFLINE=1`` and loads models
strictly from ``models/`` (failing clearly if any model is missing).

Usage:
    python scripts/download_models.py               # download missing models + check Ollama
    python scripts/download_models.py --check-only  # offline check only (no downloads)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Allow running directly as `python scripts/download_models.py` from repo root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.config import AppConfig, load_config
from rag.embeddings import expected_embedding_dir, is_embedding_model_downloaded
from rag.extractors import expected_whisper_dir, is_whisper_model_downloaded
from rag.generate import (
    GenerationError,
    is_ollama_model_pulled,
    list_local_ollama_models,
)


def download_embedding_model(config: AppConfig) -> Path:
    """Download the configured Sentence Transformers model into ``models/``."""
    target_dir = expected_embedding_dir(config.embeddings)
    if is_embedding_model_downloaded(config.embeddings):
        print(f"[ok] Embedding model already present: {target_dir}")
        return target_dir

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Missing package 'sentence-transformers'. Install it in your Python 3.11 .venv first."
        ) from exc

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {config.embeddings.model_name} -> {target_dir}")
    model = SentenceTransformer(config.embeddings.model_name, device="cpu")
    model.save(str(target_dir))
    print(f"[ok] Saved embedding model to {target_dir}")
    return target_dir


def download_whisper_model(config: AppConfig) -> Path:
    """Download the configured faster-whisper model into ``models/``."""
    target_dir = expected_whisper_dir(config.ingestion)
    if is_whisper_model_downloaded(config.ingestion):
        print(f"[ok] Whisper model already present: {target_dir}")
        return target_dir

    try:
        from faster_whisper import download_model
    except ImportError as exc:
        raise RuntimeError(
            "Missing package 'faster-whisper'. Install it in your Python 3.11 .venv first."
        ) from exc

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] Whisper '{config.ingestion.whisper_model_size}' -> {target_dir}")
    download_model(
        config.ingestion.whisper_model_size,
        output_dir=str(target_dir),
    )
    print(f"[ok] Saved Whisper model to {target_dir}")
    return target_dir


def check_ollama_status(config: AppConfig) -> bool:
    """Verify the configured Ollama model is pulled locally; print pull command if not."""
    primary = config.llm.model_name
    fallback = config.llm.fallback_model_name
    try:
        pulled = list_local_ollama_models(
            config.llm.base_url,
            allowed_hosts=config.offline.allowed_hosts,
        )
    except GenerationError as exc:
        print(f"[warn] {exc}")
        print(f"       After starting Ollama, run: ollama pull {primary}")
        if fallback:
            print(f"       Optional smaller fallback:  ollama pull {fallback}")
        return False

    ok = is_ollama_model_pulled(primary, pulled)
    if ok:
        print(f"[ok] Ollama model '{primary}' is pulled locally.")
    else:
        print(f"[missing] Ollama model '{primary}' is NOT pulled locally.")
        print(f"          Run: ollama pull {primary}")

    if fallback:
        if is_ollama_model_pulled(fallback, pulled):
            print(f"[ok] Fallback Ollama model '{fallback}' is pulled locally.")
        else:
            print(f"[info] Optional fallback '{fallback}' not pulled.")
            print(f"       Run: ollama pull {fallback}")
    return ok


def main(argv: list[str] | None = None) -> int:
    """Download configured local models (unless ``--check-only``) and check Ollama."""
    parser = argparse.ArgumentParser(
        description="Download local embedding + Whisper models into models/ and check Ollama."
    )
    parser.add_argument("--config", default=None, help="Optional path to config.yaml.")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check local models/ and Ollama without downloading anything.",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    had_error = False

    if args.check_only:
        emb_dir = expected_embedding_dir(config.embeddings)
        if is_embedding_model_downloaded(config.embeddings):
            print(f"[ok] Embedding model found: {emb_dir}")
        else:
            print(f"[missing] Embedding model not found: {emb_dir}")
            had_error = True

        wh_dir = expected_whisper_dir(config.ingestion)
        if is_whisper_model_downloaded(config.ingestion):
            print(f"[ok] Whisper model found: {wh_dir}")
        else:
            print(f"[missing] Whisper model not found: {wh_dir}")
            had_error = True
    else:
        # Only this setup script is allowed to enable Hugging Face downloads.
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        try:
            download_embedding_model(config)
        except Exception as exc:
            print(f"[error] Embedding download failed: {exc}", file=sys.stderr)
            had_error = True
        try:
            download_whisper_model(config)
        except Exception as exc:
            print(f"[error] Whisper download failed: {exc}", file=sys.stderr)
            had_error = True

    ollama_ok = check_ollama_status(config)
    if not ollama_ok:
        had_error = True
    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
