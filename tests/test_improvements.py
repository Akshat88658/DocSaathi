"""Tests for context budget trimming, casing-preserving overlap, and RRF hybrid search."""

from __future__ import annotations

import dataclasses
import unittest

from rag.chunking import WhitespaceTokenizer, chunk_records
from rag.config import ChunkingSettings, load_config
from rag.generate import trim_chunks_to_context_budget
from rag.models import ChunkMetadata, DocumentChunk, ExtractedRecord, FileType, RetrievedChunk
from rag.retrieve import reciprocal_rank_fusion


def _make_hit(cid: str, text: str, retriever: str = "semantic") -> RetrievedChunk:
    meta = ChunkMetadata("paper.pdf", FileType.PDF, "h", cid, page=1)
    return RetrievedChunk(chunk=DocumentChunk(text, meta), score=0.7, retriever=retriever)


class TestContextBudgetAndHybrid(unittest.TestCase):
    """Verify prompt budget cap, WordPiece-safe overlap, and hybrid RRF fusion."""

    def test_trim_chunks_keeps_top_chunks_within_num_ctx(self) -> None:
        cfg = load_config()
        # Simulate Top-K=10 large chunks (~450 words each -> >3500 tokens total).
        big_text = " ".join(["renal"] * 300)
        hits = [_make_hit(f"c{i}", big_text) for i in range(10)]
        llm_cfg = dataclasses.replace(cfg.llm, num_ctx=2048)

        trimmed = trim_chunks_to_context_budget(hits, "what is the abstract?", llm_cfg)
        self.assertGreaterEqual(len(trimmed), 1)
        self.assertLess(len(trimmed), 10)
        # Always retains highest-ranked chunk first.
        self.assertEqual(trimmed[0].chunk.metadata.chunk_id, "c0")

    def test_overlap_preserves_original_casing_and_email_punctuation(self) -> None:
        class _LowercasingTokenizer(WhitespaceTokenizer):
            def decode(self, token_ids: list[int]) -> str:
                # Simulates uncased WordPiece mangling if decode() were ever called.
                return "MANGLED " + super().decode(token_ids).lower()

        settings = ChunkingSettings(target_tokens=15, overlap_tokens=4, max_tokens=20, min_tokens=1)
        text = (
            "Ensemble CT framework by Akshat Shandilya and Anurag Narayan. "
            "Contact anurag.narayan@kiet.edu regarding (CT) Abstract results and evaluation metrics."
        )
        rec = ExtractedRecord(text, "paper.pdf", FileType.PDF, "hash123", page=3)
        chunks = chunk_records([rec], settings, tokenizer=_LowercasingTokenizer())
        self.assertGreaterEqual(len(chunks), 2)
        joined = " ".join(c.text for c in chunks)
        self.assertNotIn("MANGLED", joined)
        self.assertIn("anurag.narayan@kiet.edu", joined)
        self.assertIn("(CT)", joined)
        self.assertIn("Abstract", joined)

    def test_reciprocal_rank_fusion_promotes_overlap_item(self) -> None:
        a = _make_hit("a", "turnitin cover")
        b = _make_hit("b", "abstract authors")
        c = _make_hit("c", "appendix acks")
        fused = reciprocal_rank_fusion(
            dense_hits=[c, b, a],
            bm25_hits=[b, a],
            top_k=3,
        )
        # Chunk 'b' ranks #2 in dense and #1 in BM25 -> must win fused #1!
        self.assertEqual(fused[0].chunk.metadata.chunk_id, "b")
        self.assertEqual(fused[0].retriever, "hybrid")
        self.assertGreater(fused[0].score, 0.0)

    def test_rrf_ignores_zero_score_bm25_misses(self) -> None:
        bm25_match = RetrievedChunk(
            chunk=DocumentChunk("real abstract text", ChunkMetadata("paper.pdf", FileType.PDF, "h", "p3", page=3)),
            score=2.2,
            retriever="bm25",
        )
        bm25_zero = RetrievedChunk(
            chunk=DocumentChunk("unrelated question bank", ChunkMetadata("cn.pdf", FileType.PDF, "h", "cn1", page=1)),
            score=0.0,
            retriever="bm25",
        )
        dense_cn = _make_hit("cn1", "unrelated question bank", retriever="semantic")
        fused = reciprocal_rank_fusion(
            dense_hits=[dense_cn],
            bm25_hits=[bm25_match, bm25_zero],
            top_k=2,
        )
        scores_by_id = {h.chunk.metadata.chunk_id: h.score for h in fused}
        # 'cn1' only got its dense rank (zero-score BM25 must NOT boost it!).
        expected_single_rank_score = 1.0 / (60 + 1)
        self.assertAlmostEqual(scores_by_id["cn1"], expected_single_rank_score)
        self.assertAlmostEqual(scores_by_id["p3"], expected_single_rank_score)


if __name__ == "__main__":
    unittest.main()
