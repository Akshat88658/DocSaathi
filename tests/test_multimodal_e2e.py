"""Tests for image OCR preprocessing, timestamped audio, empty-text reporting, and cross-file QA.

Generates real PNG (Pillow) and WAV (stdlib ``wave``) sample files inside a
temporary directory and pushes both through the exact same ingest -> chunk ->
embed -> store -> retrieve -> generate pipeline.
"""

from __future__ import annotations

import dataclasses
import http.server
import json
import tempfile
import threading
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from rag.config import load_config
from rag.embeddings import HashEmbeddingModel
from rag.extractors import (
    extract_audio,
    extract_image,
    has_usable_text,
    preprocess_image_for_ocr,
)
from rag.generate import generate_answer
from rag.ingest import ingest_file
from rag.models import ExtractedRecord, FileType
from rag.offline import block_non_local_sockets
from rag.retrieve import Retriever
from rag.service import describe_location
from rag.store import InMemoryCollection, VectorStore


def _write_sample_png(path: Path, text: str, size: tuple[int, int] = (400, 120)) -> None:
    """Create a real RGBA PNG image containing sample text."""
    img = Image.new("RGBA", size, (245, 245, 245, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), text, fill=(15, 15, 15, 255))
    img.save(path)


def _write_sample_wav(path: Path, duration_seconds: float = 1.0, rate: int = 16000) -> None:
    """Create a real 16-bit mono PCM WAV file using stdlib ``wave``."""
    num_frames = int(duration_seconds * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * num_frames)


class _CrossFileOllamaHandler(http.server.BaseHTTPRequestHandler):
    """Echoes citations when both image and audio sources appear in context."""

    last_user_prompt: str = ""

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        _CrossFileOllamaHandler.last_user_prompt = payload["messages"][1]["content"]
        reply = {
            "message": {
                "role": "assistant",
                "content": (
                    "The project deadline is March 15 [1] and the final viva room is B-204 [2]."
                ),
            }
        }
        body = json.dumps(reply).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: object) -> None:
        return


def _start_cross_file_server() -> tuple[http.server.ThreadingHTTPServer, str]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CrossFileOllamaHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


class TestMultimodalPipeline(unittest.TestCase):
    """Verify preprocessing, single-file image & audio ingest, empty reporting, and cross-file QA."""

    def test_preprocess_image_converts_grayscale_and_upscales_small_image(self) -> None:
        small = Image.new("RGBA", (400, 120), (220, 220, 220, 255))
        processed = preprocess_image_for_ocr(small)
        self.assertEqual(processed.mode, "L")
        self.assertEqual(processed.size, (1000, 300))

        large = Image.new("RGB", (1800, 900), (255, 255, 255))
        processed_large = preprocess_image_for_ocr(large)
        self.assertEqual(processed_large.mode, "L")
        self.assertEqual(processed_large.size, (1800, 900))

    def test_has_usable_text_filters_noise_and_punctuation(self) -> None:
        self.assertFalse(has_usable_text(""))
        self.assertFalse(has_usable_text("   ... --- !!!  "))
        self.assertFalse(has_usable_text("a"))
        self.assertTrue(has_usable_text("Room B-204"))
        self.assertTrue(has_usable_text("42"))

    def test_empty_ocr_and_silent_audio_report_clear_messages(self) -> None:
        cfg = load_config()
        embedder = HashEmbeddingModel()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = VectorStore(
                root / "chroma",
                cfg.retrieval,
                anonymized_telemetry=False,
                collection=InMemoryCollection(),
            )
            blank_png = root / "blank.png"
            silent_wav = root / "silence.wav"
            _write_sample_png(blank_png, "")
            _write_sample_wav(silent_wav)

            # Image yields punctuation-only OCR garbage -> treated as no usable text.
            fake_ocr_noise = types.SimpleNamespace(
                pytesseract=types.SimpleNamespace(tesseract_cmd=""),
                Output=types.SimpleNamespace(DICT="dict"),
                image_to_string=lambda _img, lang: " ... -- ! ",
                image_to_data=lambda _img, lang, output_type: {"text": [], "conf": []},
            )
            with patch("rag.extractors.find_executable", return_value=Path("tesseract")):
                with patch(
                    "rag.extractors._import_optional",
                    side_effect=lambda m, _p: fake_ocr_noise if m == "pytesseract" else __import__(m, fromlist=["*"]),
                ):
                    res_img = ingest_file(blank_png, cfg, store, embedder)

            # Audio yields only punctuation/silence -> treated as no usable speech text.
            class _SilentWhisper:
                def transcribe(self, _path: str, vad_filter: bool = True) -> tuple[list[object], object]:
                    return [types.SimpleNamespace(text="...", start=0.0, end=1.0)], object()

            with patch(
                "rag.extractors.extract_audio",
                side_effect=lambda p, h, ing, file_name=None: extract_audio(
                    p, h, ing, file_name=file_name, model_loader=lambda _i: _SilentWhisper()
                ),
            ):
                res_aud = ingest_file(silent_wav, cfg, store, embedder)

            self.assertEqual(res_img.status, "empty")
            self.assertIn("OCR", res_img.message)
            self.assertIn("blank.png", res_img.message)
            self.assertEqual(res_aud.status, "empty")
            self.assertIn("speech", res_aud.message.lower())
            self.assertIn("silence.wav", res_aud.message)
            self.assertEqual(store.count(), 0)

    def test_image_sample_audio_sample_and_cross_file_question(self) -> None:
        cfg = load_config()
        embedder = HashEmbeddingModel()
        server, mock_url = _start_cross_file_server()
        local_llm = dataclasses.replace(cfg.llm, base_url=mock_url)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                store = VectorStore(
                    root / "chroma",
                    cfg.retrieval,
                    anonymized_telemetry=False,
                    collection=InMemoryCollection(),
                )
                img_path = root / "whiteboard.png"
                aud_path = root / "meeting.wav"
                _write_sample_png(img_path, "Deadline March 15")
                _write_sample_wav(aud_path, duration_seconds=2.0)

                seen_ocr_mode: list[str] = []

                def _fake_image_to_string(img: Image.Image, lang: str) -> str:
                    seen_ocr_mode.append(img.mode)
                    return "Project submission deadline is March 15 for all teams."

                fake_pytesseract = types.SimpleNamespace(
                    pytesseract=types.SimpleNamespace(tesseract_cmd=""),
                    Output=types.SimpleNamespace(DICT="dict"),
                    image_to_string=_fake_image_to_string,
                    image_to_data=lambda _img, lang, output_type: {
                        "text": ["Project", "deadline", "March", "15"],
                        "conf": ["92", "89", "95", "91"],
                    },
                )

                class _FakeWhisper:
                    def transcribe(self, _path: str, vad_filter: bool = True) -> tuple[list[object], object]:
                        return [
                            types.SimpleNamespace(
                                text="The final viva presentation will be held in room B-204.",
                                start=12.0,
                                end=18.5,
                            ),
                            types.SimpleNamespace(
                                text="Bring printed slides for supervisor review.",
                                start=18.5,
                                end=24.0,
                            ),
                        ], object()

                def _dispatch_fake_tools(path: Path, fhash: str, c: object) -> list[ExtractedRecord]:
                    if path.suffix == ".png":
                        with patch("rag.extractors.find_executable", return_value=Path("tesseract")):
                            with patch(
                                "rag.extractors._import_optional",
                                side_effect=lambda m, _p: fake_pytesseract
                                if m == "pytesseract"
                                else __import__(m, fromlist=["*"]),
                            ):
                                return extract_image(path, fhash, c.ingestion)  # type: ignore[attr-defined]
                    return extract_audio(
                        path,
                        fhash,
                        c.ingestion,  # type: ignore[attr-defined]
                        model_loader=lambda _i: _FakeWhisper(),
                    )

                with block_non_local_sockets():
                    r_img = ingest_file(img_path, cfg, store, embedder, extractor=_dispatch_fake_tools)
                    r_aud = ingest_file(aud_path, cfg, store, embedder, extractor=_dispatch_fake_tools)

                    self.assertEqual(r_img.status, "indexed")
                    self.assertEqual(r_aud.status, "indexed")
                    self.assertEqual(seen_ocr_mode, ["L"])  # Confirms preprocessing ran!

                    hits = Retriever(store, embedder, cfg.retrieval).retrieve(
                        "deadline March 15 final viva room B-204", top_k=2
                    )
                    self.assertEqual(len(hits), 2)
                    hit_types = {h.chunk.metadata.file_type for h in hits}
                    self.assertEqual(hit_types, {FileType.IMAGE, FileType.AUDIO})

                    audio_hit = next(h for h in hits if h.chunk.metadata.file_type == FileType.AUDIO)
                    self.assertEqual(audio_hit.chunk.metadata.start_time, 12.0)
                    self.assertEqual(audio_hit.chunk.metadata.end_time, 24.0)
                    self.assertEqual(describe_location(audio_hit.chunk.metadata), "00:12–00:24")

                    answer = generate_answer(
                        "When is the project deadline and which room is the final viva in?",
                        hits,
                        local_llm,
                        cfg.retrieval,
                    )

                self.assertIn("[1]", answer.answer)
                self.assertIn("[2]", answer.answer)
                legend = " | ".join(answer.citations)
                self.assertIn("whiteboard.png", legend)
                self.assertIn("meeting.wav", legend)
                self.assertIn("00:12-00:24", legend)
                self.assertIn("March 15", _CrossFileOllamaHandler.last_user_prompt)
                self.assertIn("B-204", _CrossFileOllamaHandler.last_user_prompt)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
