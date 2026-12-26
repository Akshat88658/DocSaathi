"""Tests for text cleaning and token-aware chunking."""

from __future__ import annotations

import unittest

from rag.chunking import WhitespaceTokenizer, chunk_records, clean_text
from rag.config import ChunkingSettings
from rag.models import ExtractedRecord, FileType


class TestChunking(unittest.TestCase):
    """Verify cleaning, token limits, overlap, and modality metadata."""

    def test_clean_text_fixes_hyphenation_and_noise(self) -> None:
        raw = "Infor-\nmation\x00   retrieval\r\n\r\n\r\nNext   line.\t"
        self.assertEqual(clean_text(raw), "Information retrieval\n\nNext line.")

    def test_chunking_respects_max_tokens_and_overlap(self) -> None:
        tok = WhitespaceTokenizer()
        settings = ChunkingSettings(
            target_tokens=20,
            overlap_tokens=5,
            max_tokens=25,
            min_tokens=3,
        )
        words = [f"w{i}" for i in range(55)]
        rec = ExtractedRecord(
            text=" ".join(words),
            file_name="long.pdf",
            file_type=FileType.PDF,
            file_hash="abcdef1234567890",
            page=3,
        )
        chunks = chunk_records([rec], settings, tokenizer=tok)
        self.assertGreaterEqual(len(chunks), 3)
        for idx, chunk in enumerate(chunks):
            self.assertLessEqual(len(tok.encode(chunk.text)), settings.max_tokens)
            self.assertEqual(chunk.metadata.page, 3)
            self.assertEqual(chunk.metadata.chunk_id, f"abcdef123456_{idx:04d}")
        # Adjacent chunks must share overlapping tail/head tokens.
        first_tail = set(chunks[0].text.split()[-5:])
        second_head = set(chunks[1].text.split()[:5])
        self.assertTrue(first_tail & second_head)

    def test_pdf_chunks_never_cross_pages(self) -> None:
        settings = ChunkingSettings(target_tokens=50, overlap_tokens=10, max_tokens=60, min_tokens=1)
        recs = [
            ExtractedRecord("Page one short text.", "a.pdf", FileType.PDF, "h1", page=1),
            ExtractedRecord("Page two short text.", "a.pdf", FileType.PDF, "h1", page=2),
        ]
        chunks = chunk_records(recs, settings, tokenizer=WhitespaceTokenizer())
        self.assertEqual(len(chunks), 2)
        self.assertEqual([c.metadata.page for c in chunks], [1, 2])

    def test_docx_groups_same_heading_and_breaks_on_change(self) -> None:
        settings = ChunkingSettings(target_tokens=50, overlap_tokens=5, max_tokens=60, min_tokens=1)
        recs = [
            ExtractedRecord("First intro line.", "n.docx", FileType.DOCX, "h2", heading="Intro", paragraph=1),
            ExtractedRecord("Second intro line.", "n.docx", FileType.DOCX, "h2", heading="Intro", paragraph=2),
            ExtractedRecord("Method line here.", "n.docx", FileType.DOCX, "h2", heading="Method", paragraph=3),
        ]
        chunks = chunk_records(recs, settings, tokenizer=WhitespaceTokenizer())
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].metadata.heading, "Intro")
        self.assertIn("First intro line.", chunks[0].text)
        self.assertIn("Second intro line.", chunks[0].text)
        self.assertEqual(chunks[1].metadata.heading, "Method")

    def test_audio_groups_segments_preserving_timestamps(self) -> None:
        settings = ChunkingSettings(target_tokens=10, overlap_tokens=3, max_tokens=12, min_tokens=1)
        recs = [
            ExtractedRecord("one two three four", "l.wav", FileType.AUDIO, "h3", start_time=0.0, end_time=3.0),
            ExtractedRecord("five six seven", "l.wav", FileType.AUDIO, "h3", start_time=3.0, end_time=6.0),
            ExtractedRecord("eight nine ten eleven", "l.wav", FileType.AUDIO, "h3", start_time=6.0, end_time=10.0),
        ]
        chunks = chunk_records(recs, settings, tokenizer=WhitespaceTokenizer())
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].metadata.start_time, 0.0)
        self.assertEqual(chunks[0].metadata.end_time, 6.0)
        # Trailing whole segment ("five six seven", 3 tokens) carried into chunk 2.
        self.assertEqual(chunks[1].metadata.start_time, 3.0)
        self.assertEqual(chunks[1].metadata.end_time, 10.0)

    def test_empty_records_returns_empty_list(self) -> None:
        settings = ChunkingSettings(target_tokens=400, overlap_tokens=60, max_tokens=512, min_tokens=20)
        self.assertEqual(chunk_records([], settings), [])


if __name__ == "__main__":
    unittest.main()
