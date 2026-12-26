"""Tests for shared extraction records, chunk metadata, and citations."""

from __future__ import annotations

import unittest

from rag.models import ChunkMetadata, DocumentChunk, ExtractedRecord, FileType


class TestModels(unittest.TestCase):
    """Verify ExtractedRecord, ChunkMetadata, Chroma serialization, and citations."""

    def test_extracted_record_valid_and_invalid(self) -> None:
        rec = ExtractedRecord(
            text="Sample PDF page text",
            file_name="paper.pdf",
            file_type=FileType.PDF,
            file_hash="abc123",
            page=2,
        )
        self.assertEqual(rec.page, 2)
        with self.assertRaises(ValueError):
            ExtractedRecord(
                text="   ",
                file_name="paper.pdf",
                file_type=FileType.PDF,
                file_hash="abc123",
                page=1,
            )

    def test_pdf_metadata_and_citation(self) -> None:
        meta = ChunkMetadata(
            file_name="paper.pdf",
            file_type=FileType.PDF,
            file_hash="abc123",
            chunk_id="abc123_0000",
            page=4,
        )
        self.assertEqual(meta.format_citation(), "[paper.pdf, p. 4]")
        chroma = meta.to_chroma_dict()
        self.assertEqual(chroma["file_type"], "pdf")
        self.assertEqual(chroma["page"], 4)
        self.assertNotIn("heading", chroma)
        self.assertNotIn("start_time", chroma)

    def test_docx_and_doc_metadata_and_citation(self) -> None:
        meta = ChunkMetadata(
            file_name="notes.docx",
            file_type=FileType.DOCX,
            file_hash="def456",
            chunk_id="def456_0001",
            heading="Methodology",
            paragraph=3,
        )
        self.assertEqual(
            meta.format_citation(), "[notes.docx, section: Methodology, para 3]"
        )
        doc_meta = ChunkMetadata(
            file_name="legacy.doc",
            file_type=FileType.DOC,
            file_hash="def789",
            chunk_id="def789_0000",
            heading="Intro",
            paragraph=1,
            source_note="converted from DOC",
        )
        self.assertEqual(
            doc_meta.format_citation(),
            "[legacy.doc, section: Intro, para 1, converted from DOC]",
        )

    def test_audio_metadata_and_citation(self) -> None:
        meta = ChunkMetadata(
            file_name="lecture.wav",
            file_type=FileType.AUDIO,
            file_hash="ghi789",
            chunk_id="ghi789_0002",
            start_time=65.2,
            end_time=125.7,
        )
        self.assertEqual(meta.format_citation(), "[lecture.wav, 01:05-02:06]")

    def test_image_metadata_does_not_duplicate_ocr_label(self) -> None:
        meta = ChunkMetadata(
            file_name="slide.png",
            file_type=FileType.IMAGE,
            file_hash="jkl012",
            chunk_id="jkl012_0000",
            source_note="OCR",
        )
        self.assertEqual(meta.format_citation(), "[slide.png, OCR]")

    def test_invalid_metadata_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ChunkMetadata(
                file_name="",
                file_type=FileType.PDF,
                file_hash="abc",
                chunk_id="abc_0000",
            )
        with self.assertRaises(ValueError):
            ChunkMetadata(
                file_name="lecture.wav",
                file_type=FileType.AUDIO,
                file_hash="abc",
                chunk_id="abc_0000",
                start_time=10.0,
                end_time=5.0,
            )

    def test_empty_chunk_text_rejected(self) -> None:
        meta = ChunkMetadata(
            file_name="paper.pdf",
            file_type=FileType.PDF,
            file_hash="abc",
            chunk_id="abc_0000",
            page=1,
        )
        with self.assertRaises(ValueError):
            DocumentChunk(text="   ", metadata=meta)


if __name__ == "__main__":
    unittest.main()
