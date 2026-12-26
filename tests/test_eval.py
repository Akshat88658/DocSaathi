"""Unit tests for source-location evaluation metrics and JSONL eval harness."""

from __future__ import annotations

import csv
import dataclasses
import http.server
import json
import threading
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from eval.metrics import (
    aggregate_metrics,
    evaluate_source_relevances,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
    source_location_matches,
)
from eval.run_eval import DEFAULT_QUESTIONS_PATH, load_questions_jsonl, run_evaluation
from rag.config import load_config
from rag.embeddings import HashEmbeddingModel
from rag.ingest import ingest_file
from rag.models import ChunkMetadata, DocumentChunk, ExtractedRecord, FileType, RetrievedChunk
from rag.store import InMemoryCollection, VectorStore


def _make_hit(
    file_name: str,
    chunk_id: str,
    *,
    file_type: FileType = FileType.PDF,
    page: int | None = None,
    heading: str | None = None,
    paragraph: int | None = None,
    start_time: float | None = None,
    end_time: float | None = None,
    text: str = "sample chunk text",
) -> RetrievedChunk:
    meta = ChunkMetadata(
        file_name=file_name,
        file_type=file_type,
        file_hash="hash",
        chunk_id=chunk_id,
        page=page,
        heading=heading,
        paragraph=paragraph,
        start_time=start_time,
        end_time=end_time,
    )
    return RetrievedChunk(chunk=DocumentChunk(text, meta), score=0.8, retriever="dense")


class _EvalMockOllamaHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        body = json.dumps(
            {"message": {"role": "assistant", "content": "Mock cited answer [1]."}}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: object) -> None:
        return


class TestSourceLocationMetrics(unittest.TestCase):
    """Verify source-location matching survives re-chunking and K=1,3,5 math."""

    def test_source_location_survives_rechunking(self) -> None:
        # Different chunk_id after re-chunking, same PDF page -> still matches!
        pdf_old = _make_hit("paper.pdf", "old_0001", page=3)
        pdf_new = _make_hit("paper.pdf", "new_0007", page=3)
        pdf_wrong_page = _make_hit("paper.pdf", "new_0008", page=4)
        target_pdf = {"file_name": "paper.pdf", "page": 3}
        self.assertTrue(source_location_matches(pdf_old.chunk.metadata, target_pdf))
        self.assertTrue(source_location_matches(pdf_new.chunk.metadata, target_pdf))
        self.assertFalse(source_location_matches(pdf_wrong_page.chunk.metadata, target_pdf))

        # Audio interval overlap survives different chunk boundaries.
        aud_split = _make_hit("lec.wav", "c9", file_type=FileType.AUDIO, start_time=15.0, end_time=28.0)
        aud_miss = _make_hit("lec.wav", "c10", file_type=FileType.AUDIO, start_time=40.0, end_time=55.0)
        target_aud = {"file_name": "lec.wav", "start_time": 10.0, "end_time": 20.0}
        self.assertTrue(source_location_matches(aud_split.chunk.metadata, target_aud))
        self.assertFalse(source_location_matches(aud_miss.chunk.metadata, target_aud))

        # DOCX heading + paragraph matching.
        docx_hit = _make_hit(
            "notes.docx",
            "d1",
            file_type=FileType.DOCX,
            heading="2. Methodology",
            paragraph=4,
        )
        self.assertTrue(
            source_location_matches(
                docx_hit.chunk.metadata,
                {"file_name": "notes.docx", "heading": "methodology", "paragraph": 4},
            )
        )
        self.assertFalse(
            source_location_matches(
                docx_hit.chunk.metadata,
                {"file_name": "notes.docx", "heading": "methodology", "paragraph": 9},
            )
        )

    def test_precision_recall_and_mrr_for_k_1_3_5(self) -> None:
        hits = [
            _make_hit("other.pdf", "c0", page=1),
            _make_hit("a.pdf", "c1", page=2),       # covers target 0
            _make_hit("a.pdf", "c2", page=2),       # duplicate of target 0
            _make_hit("other2.pdf", "c3", page=1),
            _make_hit("b.wav", "c4", file_type=FileType.AUDIO, start_time=12.0, end_time=25.0),  # target 1
        ]
        targets = [
            {"file_name": "a.pdf", "page": 2},
            {"file_name": "b.wav", "start_time": 10.0, "end_time": 20.0},
        ]
        flags, matched_sets = evaluate_source_relevances(hits, targets)
        self.assertEqual(flags, [False, True, True, False, True])

        self.assertAlmostEqual(precision_at_k(flags, 1), 0.0)
        self.assertAlmostEqual(precision_at_k(flags, 3), 2.0 / 3.0)
        self.assertAlmostEqual(precision_at_k(flags, 5), 3.0 / 5.0)

        self.assertAlmostEqual(recall_at_k(matched_sets, 2, 1), 0.0)
        self.assertAlmostEqual(recall_at_k(matched_sets, 2, 3), 0.5)
        self.assertAlmostEqual(recall_at_k(matched_sets, 2, 5), 1.0)

        self.assertAlmostEqual(reciprocal_rank_at_k(flags, 1), 0.0)
        self.assertAlmostEqual(reciprocal_rank_at_k(flags, 3), 0.5)
        self.assertAlmostEqual(reciprocal_rank_at_k(flags, 5), 0.5)

    def test_shipped_questions_jsonl_template_loads_and_includes_paraphrased(self) -> None:
        questions = load_questions_jsonl(DEFAULT_QUESTIONS_PATH)
        self.assertGreaterEqual(len(questions), 5)
        self.assertTrue(all(q.get("is_example") is True for q in questions))
        self.assertTrue(any(q.get("paraphrased") is True for q in questions))
        self.assertTrue(any(q.get("relevant_sources") == [] for q in questions))

    def test_aggregate_metrics_computes_all_k_values(self) -> None:
        agg = aggregate_metrics(
            [
                {
                    "relevant_sources": [{"file_name": "a.pdf", "page": 1}],
                    "paraphrased": True,
                    "retrieval_ms": 12.0,
                    "generation_s": 1.2,
                    "precision@1": 1.0,
                    "recall@1": 1.0,
                    "mrr@1": 1.0,
                    "precision@3": 1.0 / 3.0,
                    "recall@3": 1.0,
                    "mrr@3": 1.0,
                    "precision@5": 0.2,
                    "recall@5": 1.0,
                    "mrr@5": 1.0,
                }
            ],
            k_values=(1, 3, 5),
        )
        self.assertEqual(agg["paraphrased_queries"], 1)
        self.assertAlmostEqual(agg["mrr@5"], 1.0)
        self.assertAlmostEqual(agg["avg_generation_s"], 1.2)


class TestRunEvaluationJsonlOffline(unittest.TestCase):
    """Run dense vs BM25 evaluation on the same chunks strictly offline."""

    def test_eval_compares_dense_vs_bm25_with_llm_and_exports_csv(self) -> None:
        cfg = load_config()
        embedder = HashEmbeddingModel()
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _EvalMockOllamaHandler)
        mock_url = f"http://127.0.0.1:{server.server_address[1]}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        class _FakeBM25:
            def __init__(self, corpus: list[list[str]]) -> None:
                self.corpus = corpus

            def get_scores(self, query_tokens: list[str]) -> list[float]:
                q = set(query_tokens)
                return [float(len(q & set(doc))) for doc in self.corpus]

        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                eval_cfg = dataclasses.replace(
                    cfg,
                    evaluation=dataclasses.replace(
                        cfg.evaluation,
                        k_values=(1, 3, 5),
                        results_dir=root / "results",
                    ),
                    llm=dataclasses.replace(cfg.llm, base_url=mock_url),
                )
                store = VectorStore(
                    root / "chroma",
                    eval_cfg.retrieval,
                    anonymized_telemetry=False,
                    collection=InMemoryCollection(),
                )
                p1 = root / "alpha.pdf"
                p2 = root / "beta.wav"
                p1.write_bytes(b"a")
                p2.write_bytes(b"b")
                ingest_file(
                    p1,
                    eval_cfg,
                    store,
                    embedder,
                    extractor=lambda p, h, _c: [
                        ExtractedRecord("ChromaDB stores persistent vectors offline.", p.name, FileType.PDF, h, page=2)
                    ],
                )
                ingest_file(
                    p2,
                    eval_cfg,
                    store,
                    embedder,
                    extractor=lambda p, h, _c: [
                        ExtractedRecord("Whisper transcribes speech with timestamps.", p.name, FileType.AUDIO, h, start_time=10.0, end_time=25.0)
                    ],
                )

                jsonl_path = root / "questions.jsonl"
                lines = [
                    {
                        "id": "q1",
                        "paraphrased": False,
                        "question": "ChromaDB vectors",
                        "expected_answer": "ChromaDB stores vectors offline.",
                        "relevant_sources": [{"file_name": "alpha.pdf", "page": 2}],
                    },
                    {
                        "id": "q2",
                        "paraphrased": True,
                        "question": "Whisper speech timestamps",
                        "expected_answer": "Whisper records timestamps.",
                        "relevant_sources": [{"file_name": "beta.wav", "start_time": 12.0, "end_time": 18.0}],
                    },
                ]
                jsonl_path.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")

                fake_mod = types.SimpleNamespace(BM25Okapi=_FakeBM25)
                with patch("rag.retrieve.importlib.import_module", return_value=fake_mod):
                    report, paths = run_evaluation(
                        jsonl_path,
                        eval_cfg,
                        store,
                        embedder,
                        with_llm=True,
                        enforce_offline=True,
                    )

                self.assertTrue(report["offline_passed"])
                self.assertEqual(report["chunk_count"], 2)
                self.assertEqual(report["summary"]["dense"]["mrr@1"], 1.0)
                self.assertEqual(report["summary"]["bm25"]["mrr@5"], 1.0)
                self.assertIn("avg_generation_s", report["summary"]["dense"])
                self.assertEqual(report["paraphrased_summary"]["dense"]["total_queries"], 1)

                with paths["scoring_csv"].open("r", encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 4)
                self.assertTrue(all(r["correctness_score_0_to_2"] == "" for r in rows))
                self.assertTrue(all(r["citation_correct_y_n"] == "" for r in rows))
                self.assertTrue(all(r["generated_answer"] == "Mock cited answer [1]." for r in rows))
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
