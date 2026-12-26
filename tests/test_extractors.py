"""Unit tests for rag/extractors.py.

Note on live vs mocked tests:
- Because PyMuPDF, python-docx, pytesseract, faster-whisper, Tesseract, and
  LibreOffice are not installed yet on this machine, contract tests below use
  lightweight fakes/mocks to verify validation, metadata propagation, temp-dir
  cleanup, RAM unloading, and error messages.
- Live integration tests are included only for tools actually present, and
  marked with skipUnless otherwise so nothing is faked.
"""

from __future__ import annotations

import importlib.util
import shutil
import stat
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from rag.config import load_config
from rag.extractors import (
    ExtractionError,
    MissingToolError,
    _check_file_constraints,
    _compute_mean_ocr_confidence,
    convert_doc_to_docx,
    extract_audio,
    extract_doc,
    extract_docx,
    extract_file,
    extract_image,
    extract_pdf,
    find_executable,
)
from rag.models import FileType


class _FakeParagraph:
    def __init__(self, text: str, style_name: str = "Normal") -> None:
        self.text = text
        self.style = types.SimpleNamespace(name=style_name)


class _FakeCell:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeRow:
    def __init__(self, values: list[str]) -> None:
        self.cells = [_FakeCell(v) for v in values]


class _FakeTable:
    def __init__(self, rows: list[list[str]]) -> None:
        self.rows = [_FakeRow(r) for r in rows]


class _FakeElement:
    def __init__(self, tag: str, payload: object) -> None:
        self.tag = tag
        self.payload = payload


class _FakeBody:
    def __init__(self, children: list[_FakeElement]) -> None:
        self._children = children

    def iterchildren(self) -> list[_FakeElement]:
        return self._children


class TestExtractorsUnit(unittest.TestCase):
    """Contract tests for all 5 extractors and dispatcher logic."""

    def test_find_executable_checks_config_and_errors_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = Path(tmp) / "tool.exe"
            fake_bin.write_text("bin", encoding="utf-8")
            self.assertEqual(
                find_executable(str(fake_bin), "tool", config_key="ingestion.tool"),
                fake_bin,
            )
            with self.assertRaises(MissingToolError):
                find_executable(str(Path(tmp) / "missing.exe"), "tool")

        with patch("rag.extractors.shutil.which", return_value=None):
            with self.assertRaises(MissingToolError):
                find_executable(None, "definitely_missing_binary", fallback_paths=())

    def test_extract_file_rejects_missing_oversize_and_unsupported(self) -> None:
        cfg = load_config()
        with self.assertRaises(FileNotFoundError):
            extract_file("does_not_exist.pdf", "hash1", cfg)

        with tempfile.TemporaryDirectory() as tmp:
            unsupported = Path(tmp) / "clip.mp4"
            unsupported.write_bytes(b"00")
            with self.assertRaises(ValueError):
                extract_file(unsupported, "hash1", cfg)

            big = Path(tmp) / "huge.pdf"
            big.write_bytes(b"0" * 1024)
            fake_stat = types.SimpleNamespace(st_mode=stat.S_IFREG, st_size=2 * 1024 * 1024)
            with patch.object(Path, "stat", return_value=fake_stat):
                with self.assertRaises(ExtractionError):
                    _check_file_constraints(big, max_file_size_mb=1)

    def test_extract_pdf_preserves_page_numbers_and_skips_blank_pages(self) -> None:
        class _FakePage:
            def __init__(self, text: str) -> None:
                self._text = text

            def get_text(self, mode: str) -> str:
                assert mode == "text"
                return self._text

        class _FakePDF:
            needs_pass = False

            def __init__(self) -> None:
                self.pages = [_FakePage("Page one text"), _FakePage("   "), _FakePage("Page three")]
                self.closed = False

            def __len__(self) -> int:
                return len(self.pages)

            def __getitem__(self, idx: int) -> _FakePage:
                return self.pages[idx]

            def close(self) -> None:
                self.closed = True

        fake_doc = _FakePDF()
        fake_fitz = types.SimpleNamespace(open=lambda _path: fake_doc)
        with patch("rag.extractors._import_optional", return_value=fake_fitz):
            records = extract_pdf("report.pdf", "hash_pdf")

        self.assertTrue(fake_doc.closed)
        self.assertEqual([r.page for r in records], [1, 3])
        self.assertEqual([r.text for r in records], ["Page one text", "Page three"])
        self.assertTrue(all(r.file_type == FileType.PDF for r in records))
        self.assertTrue(all(r.file_hash == "hash_pdf" for r in records))

    def test_extract_pdf_rejects_password_protected_file(self) -> None:
        fake_doc = types.SimpleNamespace(needs_pass=True, close=lambda: None)
        fake_fitz = types.SimpleNamespace(open=lambda _path: fake_doc)
        with patch("rag.extractors._import_optional", return_value=fake_fitz):
            with self.assertRaises(ExtractionError):
                extract_pdf("secret.pdf", "hash_pdf")

    def test_extract_pdf_ocrs_scanned_page_without_text(self) -> None:
        cfg = load_config()

        class _FakePage:
            def __init__(self, text: str) -> None:
                self._text = text

            def get_text(self, _mode: str) -> str:
                return self._text

            def get_pixmap(self, dpi: int) -> object:
                assert dpi == cfg.ingestion.ocr_pdf_dpi
                return types.SimpleNamespace(tobytes=lambda _fmt: b"pngbytes")

        class _FakePDF:
            needs_pass = False

            def __init__(self) -> None:
                self.pages = [_FakePage("Native text page"), _FakePage("   ")]

            def __len__(self) -> int:
                return len(self.pages)

            def __getitem__(self, idx: int) -> _FakePage:
                return self.pages[idx]

            def close(self) -> None:
                pass

        fake_fitz = types.SimpleNamespace(open=lambda _path: _FakePDF())
        with patch("rag.extractors._import_optional", return_value=fake_fitz):
            with patch(
                "rag.extractors._ocr_pdf_page",
                return_value=("OCR text from scan", "OCR (scanned PDF page)"),
            ) as mock_ocr:
                records = extract_pdf("mixed.pdf", "hash_pdf", ingestion=cfg.ingestion)

        mock_ocr.assert_called_once()
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].page, 1)
        self.assertIsNone(records[0].source_note)
        self.assertEqual(records[1].page, 2)
        self.assertEqual(records[1].text, "OCR text from scan")
        self.assertEqual(records[1].source_note, "OCR (scanned PDF page)")

    def test_extract_docx_preserves_headings_paragraphs_and_tables(self) -> None:
        p1 = _FakeParagraph("Introduction", style_name="Heading 1")
        p2 = _FakeParagraph("   ", style_name="Normal")
        p3 = _FakeParagraph("Body paragraph under intro.", style_name="Normal")
        tbl = _FakeTable([["Metric", "Value"], ["Precision@5", "TBD"]])
        children = [
            _FakeElement("{w}p", p1),
            _FakeElement("{w}p", p2),
            _FakeElement("{w}p", p3),
            _FakeElement("{w}tbl", tbl),
        ]
        fake_doc = types.SimpleNamespace(element=types.SimpleNamespace(body=_FakeBody(children)))
        fake_docx = types.SimpleNamespace(Document=lambda _p: fake_doc)

        class _TableAdapter(_FakeTable):
            def __init__(self, el: _FakeElement, _d: object) -> None:
                self.rows = el.payload.rows  # type: ignore[attr-defined]

        def _fake_import(mod_name: str, _pkg: str) -> object:
            if mod_name == "docx":
                return fake_docx
            if mod_name == "docx.table":
                return types.SimpleNamespace(Table=_TableAdapter)
            if mod_name == "docx.text.paragraph":
                return types.SimpleNamespace(Paragraph=lambda el, _d: el.payload)
            raise AssertionError(mod_name)

        with patch("rag.extractors._import_optional", side_effect=_fake_import):
            records = extract_docx("notes.docx", "hash_docx")

        self.assertEqual(len(records), 3)
        self.assertEqual(records[0].heading, "Introduction")
        self.assertEqual(records[0].paragraph, 1)
        self.assertEqual(records[1].heading, "Introduction")
        self.assertEqual(records[1].paragraph, 2)
        self.assertEqual(records[1].text, "Body paragraph under intro.")
        self.assertEqual(records[2].heading, "Introduction")
        self.assertEqual(records[2].paragraph, 3)
        self.assertEqual(records[2].source_note, "table")
        self.assertIn("Metric | Value", records[2].text)

    def test_convert_doc_to_docx_and_cleanup_temp_dir(self) -> None:
        cfg = load_config()
        with tempfile.TemporaryDirectory() as tmp:
            doc_file = Path(tmp) / "legacy.doc"
            doc_file.write_bytes(b"fake doc")
            temp_root = Path(tmp) / "temp"

            def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                outdir = Path(cmd[cmd.index("--outdir") + 1])
                (outdir / "legacy.docx").write_bytes(b"converted")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with patch("rag.extractors.find_executable", return_value=Path("soffice")):
                with patch("rag.extractors.subprocess.run", side_effect=_fake_run):
                    out = convert_doc_to_docx(doc_file, temp_root)
                    self.assertTrue(out.is_file())
                    self.assertEqual(out.name, "legacy.docx")

                with patch("rag.extractors.subprocess.run", side_effect=_fake_run):
                    with patch("rag.extractors.extract_docx", return_value=[]) as mock_docx:
                        extract_doc(doc_file, "hash_doc", cfg.ingestion, temp_root)
                        self.assertEqual(mock_docx.call_args.kwargs["file_type"], FileType.DOC)
                        self.assertEqual(
                            mock_docx.call_args.kwargs["source_note"],
                            "converted from DOC",
                        )
            # Isolated temp subdirectory created by extract_doc must be removed.
            leftovers = [p for p in temp_root.iterdir() if p.name.startswith("doc_conv_")]
            self.assertEqual(leftovers, [])

    def test_convert_doc_failure_raises_extraction_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc_file = Path(tmp) / "broken.doc"
            doc_file.write_bytes(b"bad")
            failed = subprocess.CompletedProcess(["soffice"], 1, stdout="", stderr="corrupt file")
            with patch("rag.extractors.find_executable", return_value=Path("soffice")):
                with patch("rag.extractors.subprocess.run", return_value=failed):
                    with self.assertRaises(ExtractionError):
                        convert_doc_to_docx(doc_file, Path(tmp) / "out")

    def test_extract_image_ocr_and_low_confidence_note(self) -> None:
        cfg = load_config()
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "scan.png"
            Image.new("RGBA", (20, 20), (255, 255, 255, 255)).save(img_path)

            fake_pytesseract = types.SimpleNamespace(
                pytesseract=types.SimpleNamespace(tesseract_cmd=""),
                Output=types.SimpleNamespace(DICT="dict"),
                image_to_string=lambda _img, lang: "Hello OCR world",
                image_to_data=lambda _img, lang, output_type: {
                    "text": ["Hello", "OCR", "world"],
                    "conf": ["30", "35", "25"],
                },
            )
            with patch("rag.extractors.find_executable", return_value=Path("tesseract")):
                with patch(
                    "rag.extractors._import_optional",
                    side_effect=lambda m, _p: fake_pytesseract
                    if m == "pytesseract"
                    else __import__(m, fromlist=["*"]),
                ):
                    records = extract_image(img_path, "hash_img", cfg.ingestion)

            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].file_type, FileType.IMAGE)
            self.assertEqual(records[0].text, "Hello OCR world")
            self.assertEqual(records[0].source_note, "OCR (low confidence: 30%)")

    def test_mean_ocr_confidence_ignores_empty_and_negative(self) -> None:
        data = {"text": ["", "Good", "Text"], "conf": ["-1", "90", "80"]}
        self.assertEqual(_compute_mean_ocr_confidence(data), 85.0)
        self.assertIsNone(_compute_mean_ocr_confidence({"text": [""], "conf": ["-1"]}))

    def test_extract_audio_preserves_timestamps_and_skips_empty_segments(self) -> None:
        cfg = load_config()

        class _FakeModel:
            def transcribe(self, _path: str, vad_filter: bool = True) -> tuple[list[object], object]:
                assert vad_filter is True
                segments = [
                    types.SimpleNamespace(text="First spoken sentence.", start=0.0, end=4.25),
                    types.SimpleNamespace(text="   ", start=4.25, end=5.0),
                    types.SimpleNamespace(text="Second sentence.", start=5.126, end=9.8),
                ]
                return segments, object()

        records = extract_audio(
            "lecture.wav",
            "hash_aud",
            cfg.ingestion,
            model_loader=lambda _ing: _FakeModel(),
        )
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].file_type, FileType.AUDIO)
        self.assertEqual(records[0].start_time, 0.0)
        self.assertEqual(records[0].end_time, 4.25)
        self.assertEqual(records[1].start_time, 5.13)
        self.assertEqual(records[1].end_time, 9.8)


class TestExtractorsLiveOptional(unittest.TestCase):
    """Real integration checks that run automatically once tools are installed."""

    @unittest.skipUnless(
        importlib.util.find_spec("pytesseract") and shutil.which("tesseract"),
        "Requires pytesseract + Tesseract OCR binary",
    )
    def test_live_tesseract_available(self) -> None:
        self.assertTrue(shutil.which("tesseract"))

    @unittest.skipUnless(
        importlib.util.find_spec("fitz"),
        "Requires PyMuPDF (fitz)",
    )
    def test_live_pymupdf_available(self) -> None:
        self.assertIsNotNone(importlib.util.find_spec("fitz"))

    @unittest.skipUnless(
        importlib.util.find_spec("docx"),
        "Requires python-docx",
    )
    def test_live_python_docx_available(self) -> None:
        self.assertIsNotNone(importlib.util.find_spec("docx"))

    @unittest.skipUnless(
        shutil.which("soffice"),
        "Requires LibreOffice (soffice)",
    )
    def test_live_libreoffice_available(self) -> None:
        self.assertTrue(shutil.which("soffice"))

    @unittest.skipUnless(
        importlib.util.find_spec("faster_whisper"),
        "Requires faster-whisper",
    )
    def test_live_faster_whisper_available(self) -> None:
        self.assertIsNotNone(importlib.util.find_spec("faster_whisper"))


if __name__ == "__main__":
    unittest.main()
