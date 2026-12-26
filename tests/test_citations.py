"""Tests for refusal citation suppression, selective [n] citations, and uncited labels."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cli
from rag.config import load_config
from rag.embeddings import HashEmbeddingModel
from rag.generate import extract_cited_indices, generate_answer, is_refusal_answer
from rag.ingest import ingest_file
from rag.models import ChunkMetadata, DocumentChunk, ExtractedRecord, FileType, RetrievedChunk
from rag.store import InMemoryCollection, VectorStore


def _hit(name: str, text: str, page: int = 1, score: float = 0.8) -> RetrievedChunk:
    meta = ChunkMetadata(name, FileType.PDF, "h", f"{name}_{page}", page=page)
    return RetrievedChunk(chunk=DocumentChunk(text, meta), score=score, retriever="semantic")


class TestCitationRules(unittest.TestCase):
    """Verify Rules 1, 2, and 3 across generate_answer() and CLI output."""

    def test_extract_cited_indices_handles_single_grouped_duplicates_and_oob(self) -> None:
        self.assertEqual(extract_cited_indices("Facts [2] and [1] and [2].", max_index=3), [1, 2])
        self.assertEqual(extract_cited_indices("Combined [1, 3] and invalid [9].", max_index=3), [1, 3])
        self.assertEqual(extract_cited_indices("No tags here at all.", max_index=3), [])
        self.assertEqual(extract_cited_indices("Only invalid [99].", max_index=2), [])

    def test_is_refusal_answer_variants(self) -> None:
        msg = "I could not find the answer in the uploaded documents."
        self.assertTrue(is_refusal_answer(msg, msg))
        self.assertTrue(is_refusal_answer('"i could not find the answer in the uploaded documents"', msg))
        self.assertTrue(is_refusal_answer("I could not find the answer in the uploaded files.", msg))
        self.assertFalse(is_refusal_answer("The solar panels are rated at 450 watts [1].", msg))

    def test_rule1_llm_refusal_shows_no_citations(self) -> None:
        cfg = load_config()
        hits = [_hit("a.pdf", "Solar panels.", page=1), _hit("b.pdf", "Battery.", page=2)]
        with patch(
            "rag.generate.call_ollama_chat",
            return_value=cfg.llm.not_found_message,
        ):
            res = generate_answer("Stock price of Apple?", hits, cfg.llm, cfg.retrieval)
        self.assertTrue(res.is_refusal)
        self.assertEqual(res.citation_status, "refusal")
        self.assertEqual(res.cited_indices, [])
        self.assertEqual(res.citations, [])
        # Retrieved chunks remain intact for diagnostics, but never listed as citations.
        self.assertEqual(len(res.retrieved_chunks), 2)

    def test_rule1_weak_context_refusal_shows_no_citations(self) -> None:
        cfg = load_config()
        weak_hits = [_hit("a.pdf", "Solar panels.", score=0.05)]
        with patch("rag.generate.call_ollama_chat") as mock_call:
            res = generate_answer("Unrelated?", weak_hits, cfg.llm, cfg.retrieval)
            mock_call.assert_not_called()
        self.assertTrue(res.is_refusal)
        self.assertEqual(res.citation_status, "refusal")
        self.assertEqual(res.citations, [])

    def test_rule2_only_referenced_sources_listed_as_citations(self) -> None:
        cfg = load_config()
        hits = [
            _hit("first.pdf", "Unused chunk one.", page=1),
            _hit("second.pdf", "Archive room is C-108.", page=2),
            _hit("third.pdf", "Unused chunk three.", page=3),
        ]
        with patch(
            "rag.generate.call_ollama_chat",
            return_value="The archive room is C-108 [2].",
        ):
            res = generate_answer("Which room?", hits, cfg.llm, cfg.retrieval)
        self.assertFalse(res.is_refusal)
        self.assertEqual(res.citation_status, "cited")
        self.assertEqual(res.cited_indices, [2])
        self.assertEqual(res.citations, ["[2] second.pdf, p. 2"])

    def test_rule3_missing_tag_is_labeled_uncited(self) -> None:
        cfg = load_config()
        hits = [_hit("img.png", "Science fair April 22."), _hit("lec.wav", "Lab 3.")]
        with patch(
            "rag.generate.call_ollama_chat",
            return_value="The science fair is April 22 and the club meets in Lab 3.",
        ):
            res = generate_answer("Fair and club?", hits, cfg.llm, cfg.retrieval)
        self.assertFalse(res.is_refusal)
        self.assertEqual(res.citation_status, "uncited")
        self.assertEqual(res.cited_indices, [])
        self.assertEqual(res.citations, [])

    def test_cli_outputs_citations_retrieved_context_uncited_and_refusal_cleanly(self) -> None:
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
            f1 = root / "one.pdf"
            f2 = root / "two.pdf"
            f1.write_bytes(b"1")
            f2.write_bytes(b"2")
            ingest_file(
                f1,
                cfg,
                store,
                embedder,
                extractor=lambda p, h, _c: [ExtractedRecord("Alpha solar watts fact.", p.name, FileType.PDF, h, page=1)],
            )
            ingest_file(
                f2,
                cfg,
                store,
                embedder,
                extractor=lambda p, h, _c: [ExtractedRecord("Beta solar battery note.", p.name, FileType.PDF, h, page=2)],
            )

            # Case A: answer cites [1] only -> [2] appears under Retrieved context.
            out_cited = io.StringIO()
            with patch("rag.generate.call_ollama_chat", return_value="Solar fact [1]."):
                with contextlib.redirect_stdout(out_cited):
                    cli.main(["query", "solar"], store=store, embedder=embedder)
            txt_cited = out_cited.getvalue()
            self.assertIn("Citations:", txt_cited)
            self.assertIn("Retrieved context:", txt_cited)
            self.assertIn("status=cited", txt_cited)

            # Case B: answer has no [n] tag -> labeled [uncited].
            out_uncited = io.StringIO()
            with patch("rag.generate.call_ollama_chat", return_value="Solar fact without tag."):
                with contextlib.redirect_stdout(out_uncited):
                    cli.main(["query", "solar"], store=store, embedder=embedder)
            txt_uncited = out_uncited.getvalue()
            self.assertIn("[uncited]", txt_uncited)
            self.assertNotIn("Citations:", txt_uncited)
            self.assertIn("Retrieved context:", txt_uncited)
            self.assertIn("status=uncited", txt_uncited)

            # Case C: LLM refusal -> NO Citations section at all.
            out_ref = io.StringIO()
            with patch("rag.generate.call_ollama_chat", return_value=cfg.llm.not_found_message):
                with contextlib.redirect_stdout(out_ref):
                    cli.main(["query", "solar"], store=store, embedder=embedder)
            txt_ref = out_ref.getvalue()
            self.assertNotIn("Citations:", txt_ref)
            self.assertNotIn("Retrieved context:", txt_ref)
            self.assertIn("status=refusal", txt_ref)


if __name__ == "__main__":
    unittest.main()
