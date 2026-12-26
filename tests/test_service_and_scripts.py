"""Tests for scripts/download_models.py, models/-only enforcement, and rag/service.py."""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import http.server
import io
import json
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from rag.config import load_config
from rag.embeddings import (
    HashEmbeddingModel,
    LocalEmbeddingModel,
    expected_embedding_dir,
)
from rag.extractors import MissingToolError, _default_whisper_loader, expected_whisper_dir
from rag.generate import is_ollama_model_pulled
from rag.models import ChunkMetadata, ExtractedRecord, FileType
from rag.offline import block_non_local_sockets
from rag.service import RAGService, describe_location, sanitize_filename
from rag.store import InMemoryCollection, VectorStore
from scripts import download_models


class _MockTagsHandler(http.server.BaseHTTPRequestHandler):
    pulled_models: list[str] = ["qwen2.5:1.5b"]

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/api/tags":
            payload = {"models": [{"name": m} for m in self.pulled_models]}
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, _format: str, *_args: object) -> None:
        return


def _start_tags_server() -> tuple[http.server.ThreadingHTTPServer, str]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockTagsHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


class TestModelsOnlyEnforcement(unittest.TestCase):
    """Ensure the app refuses to load models outside models/."""

    def test_embedding_loader_fails_cleanly_when_missing_from_models(self) -> None:
        cfg = load_config()
        with tempfile.TemporaryDirectory() as tmp:
            emb_cfg = dataclasses.replace(cfg.embeddings, model_cache_dir=Path(tmp) / "emb")
            model = LocalEmbeddingModel(emb_cfg)
            fake_st = types.SimpleNamespace(SentenceTransformer=object)
            with patch("rag.embeddings.importlib.import_module", return_value=fake_st):
                with self.assertRaises(FileNotFoundError) as ctx:
                    model._ensure_loaded()
            self.assertIn("download_models.py", str(ctx.exception))
            self.assertIn("models/", str(ctx.exception))

    def test_whisper_loader_fails_cleanly_when_missing_from_models(self) -> None:
        cfg = load_config()
        with tempfile.TemporaryDirectory() as tmp:
            ing_cfg = dataclasses.replace(cfg.ingestion, whisper_model_cache_dir=Path(tmp) / "wh")
            with self.assertRaises(MissingToolError) as ctx:
                _default_whisper_loader(ing_cfg)
            self.assertIn("download_models.py", str(ctx.exception))
            self.assertIn("models/", str(ctx.exception))


class TestDownloadModelsScript(unittest.TestCase):
    """Verify check-only mode and Ollama pull-command reporting."""

    def test_is_ollama_model_pulled(self) -> None:
        self.assertTrue(is_ollama_model_pulled("qwen2.5:1.5b", ["qwen2.5:1.5b"]))
        self.assertTrue(is_ollama_model_pulled("llama3.2", ["llama3.2:latest"]))
        self.assertFalse(is_ollama_model_pulled("qwen2.5:1.5b", ["mistral:7b"]))

    def test_check_ollama_prints_pull_command_when_missing(self) -> None:
        cfg = load_config()
        server, url = _start_tags_server()
        _MockTagsHandler.pulled_models = ["some-other:1b"]
        local_cfg = dataclasses.replace(
            cfg,
            llm=dataclasses.replace(cfg.llm, base_url=url),
        )
        try:
            out = io.StringIO()
            with block_non_local_sockets():
                with contextlib.redirect_stdout(out):
                    ok = download_models.check_ollama_status(local_cfg)
            self.assertFalse(ok)
            self.assertIn(f"ollama pull {cfg.llm.model_name}", out.getvalue())
        finally:
            server.shutdown()
            server.server_close()

    def test_check_only_reports_missing_and_present_models(self) -> None:
        cfg = load_config()
        server, url = _start_tags_server()
        _MockTagsHandler.pulled_models = [cfg.llm.model_name]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                emb_dir = root / "models" / "embeddings"
                wh_dir = root / "models" / "whisper"
                fake_cfg = dataclasses.replace(
                    cfg,
                    embeddings=dataclasses.replace(cfg.embeddings, model_cache_dir=emb_dir),
                    ingestion=dataclasses.replace(cfg.ingestion, whisper_model_cache_dir=wh_dir),
                    llm=dataclasses.replace(cfg.llm, base_url=url),
                )
                # First run: both models missing
                out_missing = io.StringIO()
                with patch("scripts.download_models.load_config", return_value=fake_cfg):
                    with contextlib.redirect_stdout(out_missing):
                        rc_missing = download_models.main(["--check-only"])
                self.assertEqual(rc_missing, 1)
                self.assertIn("[missing] Embedding model", out_missing.getvalue())
                self.assertIn("[missing] Whisper model", out_missing.getvalue())

                # Create fake non-empty local model dirs -> should pass
                (expected_embedding_dir(fake_cfg.embeddings)).mkdir(parents=True)
                (expected_embedding_dir(fake_cfg.embeddings) / "config.json").write_text("{}", encoding="utf-8")
                (expected_whisper_dir(fake_cfg.ingestion)).mkdir(parents=True)
                (expected_whisper_dir(fake_cfg.ingestion) / "model.bin").write_bytes(b"0")

                out_ok = io.StringIO()
                with patch("scripts.download_models.load_config", return_value=fake_cfg):
                    with contextlib.redirect_stdout(out_ok):
                        rc_ok = download_models.main(["--check-only"])
                self.assertEqual(rc_ok, 0)
                self.assertIn("[ok] Embedding model found", out_ok.getvalue())
                self.assertIn("[ok] Whisper model found", out_ok.getvalue())
                self.assertIn(f"[ok] Ollama model '{cfg.llm.model_name}'", out_ok.getvalue())
        finally:
            server.shutdown()
            server.server_close()


class TestServiceAndAppSyntax(unittest.TestCase):
    """Verify RAGService logic and that app.py stays clean UI with valid syntax."""

    def test_sanitize_filename_blocks_path_traversal(self) -> None:
        self.assertEqual(sanitize_filename("../../evil/secret?.pdf"), "secret_.pdf")
        self.assertEqual(sanitize_filename(r"C:\tmp\report 1.docx"), "report 1.docx")
        with self.assertRaises(ValueError):
            sanitize_filename("...")

    def test_describe_location_formats_all_modalities(self) -> None:
        pdf = ChunkMetadata("a.pdf", FileType.PDF, "h", "c1", page=3)
        self.assertEqual(describe_location(pdf), "Page 3")
        docx = ChunkMetadata("b.docx", FileType.DOCX, "h", "c2", heading="Scope", paragraph=2)
        self.assertEqual(describe_location(docx), "Section: Scope · Paragraph 2")
        aud = ChunkMetadata("c.wav", FileType.AUDIO, "h", "c3", start_time=75.0, end_time=125.0)
        self.assertEqual(describe_location(aud), "01:15–02:05")
        img = ChunkMetadata("d.png", FileType.IMAGE, "h", "c4", source_note="OCR")
        self.assertEqual(describe_location(img), "OCR")

    def test_service_upload_list_delete_and_duplicate_cleanup(self) -> None:
        cfg = load_config()
        embedder = HashEmbeddingModel()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local_cfg = dataclasses.replace(
                cfg,
                app=dataclasses.replace(
                    cfg.app,
                    data_dir=root / "data",
                    uploads_dir=root / "data" / "uploads",
                    chroma_dir=root / "data" / "chroma",
                    temp_dir=root / "data" / "temp",
                    logs_dir=root / "logs",
                ),
            )
            store = VectorStore(
                local_cfg.app.chroma_dir,
                local_cfg.retrieval,
                anonymized_telemetry=False,
                collection=InMemoryCollection(),
            )
            service = RAGService(local_cfg, store, embedder)

            def _fake_extract(path: Path, fhash: str, _c: object) -> list[ExtractedRecord]:
                return [ExtractedRecord("Local RAG test text.", path.name, FileType.PDF, fhash, page=1)]

            with patch("rag.ingest.extract_file", side_effect=_fake_extract):
                r1 = service.ingest_uploaded_bytes("../dir/sample.pdf", b"same-bytes")
                r2 = service.ingest_uploaded_bytes("copy.pdf", b"same-bytes")

            self.assertEqual(r1.status, "indexed")
            self.assertEqual(r2.status, "skipped_duplicate")
            self.assertEqual(len(service.list_files()), 1)
            # Duplicate upload should not leave an orphan file in uploads_dir.
            self.assertEqual(len(list(local_cfg.app.uploads_dir.iterdir())), 1)

            removed = service.delete_file(r1.file_hash)  # type: ignore[arg-type]
            self.assertEqual(removed, 1)
            self.assertEqual(service.list_files(), [])

    def test_app_py_has_valid_syntax_and_no_remote_urls(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        source = app_path.read_text(encoding="utf-8")
        ast.parse(source)
        self.assertNotIn("http://", source)
        self.assertNotIn("https://", source)
        self.assertIn("STREAMLIT_BROWSER_GATHER_USAGE_STATS", source)
        self.assertIn("RAGService", source)
        self.assertIn("_render_readiness_banners", source)
        self.assertIn("delete_flash", source)
        self.assertIn("Clear Chat", source)


if __name__ == "__main__":
    unittest.main()
