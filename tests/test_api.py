"""API tests for backend/main.py matching docs/API_CONTRACT.md."""

from __future__ import annotations

import dataclasses
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.jobs import JobCoordinator
from backend.main import create_app
from rag.config import load_config
from rag.embeddings import HashEmbeddingModel
from rag.generate import GenerationError
from rag.models import ExtractedRecord, FileType
from rag.offline import block_non_local_sockets
from rag.service import RAGService, ReadinessStatus
from rag.store import InMemoryCollection, VectorStore


def _make_service(root: Path) -> RAGService:
    cfg = load_config()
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
        ingestion=dataclasses.replace(cfg.ingestion, max_file_size_mb=1),
    )
    store = VectorStore(
        local_cfg.app.chroma_dir,
        local_cfg.retrieval,
        anonymized_telemetry=False,
        collection=InMemoryCollection(),
    )
    return RAGService(local_cfg, store, HashEmbeddingModel())


def _ready_status() -> ReadinessStatus:
    return ReadinessStatus(
        embedding_ready=True,
        embedding_message="Ready",
        whisper_ready=True,
        whisper_message="Ready",
        ollama_ready=True,
        ollama_message="Ready",
    )


def _wait_job(client: TestClient, job_id: str, headers: dict[str, str] | None = None) -> dict[str, object]:
    for _ in range(50):
        resp = client.get(f"/api/jobs/{job_id}", headers=headers or {})
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish in time")


class TestFastAPIBackend(unittest.TestCase):
    """Verify endpoints, validation, single-job lock, citation rules, LAN auth, and SPA."""

    def test_health_upload_list_delete_and_ask_rules_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = _make_service(root)
            dist = root / "dist"
            (dist / "assets").mkdir(parents=True)
            (dist / "index.html").write_text("<html><body>RAG SPA</body></html>", encoding="utf-8")

            app = create_app(service=service, lan_password="", frontend_dist=dist)
            client = TestClient(app)

            def _fake_extract(path: Path, fhash: str, _cfg: object) -> list[ExtractedRecord]:
                if "solar" in path.name:
                    return [ExtractedRecord("Solar panels rated at 450 watts.", path.name, FileType.PDF, fhash, page=1)]
                return [ExtractedRecord("Archive solar room is C-108.", path.name, FileType.PDF, fhash, page=2)]

            with block_non_local_sockets():
                with patch.object(service, "check_readiness", return_value=_ready_status()):
                    h = client.get("/api/health")
                    self.assertEqual(h.status_code, 200)
                    self.assertTrue(h.json()["authenticated"])
                    self.assertFalse(h.json()["auth_required"])

                # SPA serves cleanly
                spa = client.get("/")
                self.assertEqual(spa.status_code, 200)
                self.assertIn("RAG SPA", spa.text)

                # Validation: unsupported extension, empty file, oversize file
                self.assertEqual(
                    client.post("/api/files", files=[("files", ("video.mp4", b"abc", "video/mp4"))]).status_code,
                    400,
                )
                self.assertEqual(
                    client.post("/api/files", files=[("files", ("empty.pdf", b"", "application/pdf"))]).status_code,
                    400,
                )
                self.assertEqual(
                    client.post("/api/files", files=[("files", ("big.pdf", b"x" * (1024 * 1024 + 1), "application/pdf"))]).status_code,
                    413,
                )

                # Valid multi-file upload + job polling
                with patch("rag.ingest.extract_file", side_effect=_fake_extract):
                    up = client.post(
                        "/api/files",
                        files=[
                            ("files", ("solar.pdf", b"solar-bytes", "application/pdf")),
                            ("files", ("archive.pdf", b"archive-bytes", "application/pdf")),
                        ],
                    )
                    self.assertEqual(up.status_code, 202)
                    job = _wait_job(client, up.json()["job_id"])
                self.assertEqual(job["status"], "completed")
                self.assertEqual(job["completed"], 2)

                files = client.get("/api/files").json()["files"]
                self.assertEqual(len(files), 2)

                # Ask: cited [1] only -> [2] goes to retrieved_context
                with patch("rag.generate.call_ollama_chat", return_value="Rated at 450 watts [1]."):
                    a_cited = client.post("/api/ask", json={"question": "solar watts", "top_k": 2})
                self.assertEqual(a_cited.status_code, 200)
                body = a_cited.json()
                self.assertEqual(body["citation_status"], "cited")
                self.assertEqual(len(body["citations"]), 1)
                self.assertEqual(len(body["retrieved_context"]), 1)

                # Ask: uncited answer -> citations empty, status=uncited
                with patch("rag.generate.call_ollama_chat", return_value="450 watts without citation."):
                    a_unc = client.post("/api/ask", json={"question": "solar watts", "top_k": 2})
                self.assertEqual(a_unc.json()["citation_status"], "uncited")
                self.assertEqual(a_unc.json()["citations"], [])
                self.assertEqual(len(a_unc.json()["retrieved_context"]), 2)

                # Ask: refusal -> NO citations and NO retrieved_context
                with patch(
                    "rag.generate.call_ollama_chat",
                    return_value=service.config.llm.not_found_message,
                ):
                    a_ref = client.post("/api/ask", json={"question": "solar watts", "top_k": 2})
                self.assertEqual(a_ref.json()["citation_status"], "refusal")
                self.assertEqual(a_ref.json()["citations"], [])
                self.assertEqual(a_ref.json()["retrieved_context"], [])

                # Ask: Ollama unreachable -> 503
                with patch("rag.generate.call_ollama_chat", side_effect=GenerationError("Ollama down")):
                    self.assertEqual(
                        client.post("/api/ask", json={"question": "solar"}).status_code,
                        503,
                    )

                # Delete + 404
                target_hash = files[0]["file_hash"]
                self.assertEqual(client.delete(f"/api/files/{target_hash}").status_code, 200)
                self.assertEqual(client.delete(f"/api/files/{target_hash}").status_code, 404)

    def test_single_job_lock_returns_409_when_busy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            service = _make_service(Path(tmp))
            coord = JobCoordinator()
            self.assertTrue(coord.try_acquire("ingest:fake"))
            try:
                app = create_app(service=service, lan_password="", coordinator=coord)
                client = TestClient(app)
                self.assertEqual(
                    client.post("/api/ask", json={"question": "hello"}).status_code,
                    409,
                )
                self.assertEqual(
                    client.post("/api/files", files=[("files", ("a.pdf", b"data", "application/pdf"))]).status_code,
                    409,
                )
                self.assertEqual(client.delete("/api/files/abcdef12").status_code, 409)
            finally:
                coord.release()

    def test_lan_password_mode_protects_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            service = _make_service(Path(tmp))
            app = create_app(service=service, lan_password="secret-lan-password")
            client = TestClient(app)

            # Unauthenticated health hides internal details
            h_unauth = client.get("/api/health").json()
            self.assertTrue(h_unauth["auth_required"])
            self.assertFalse(h_unauth["authenticated"])
            self.assertIsNone(h_unauth["readiness"])

            # Protected endpoints reject missing/bad password
            self.assertEqual(client.get("/api/files").status_code, 401)
            self.assertEqual(
                client.post("/api/auth/verify", json={"password": "wrong"}).status_code,
                401,
            )

            # Valid password unlocks
            self.assertEqual(
                client.post("/api/auth/verify", json={"password": "secret-lan-password"}).status_code,
                200,
            )
            self.assertEqual(
                client.get("/api/files", headers={"X-API-Password": "secret-lan-password"}).status_code,
                200,
            )


if __name__ == "__main__":
    unittest.main()
