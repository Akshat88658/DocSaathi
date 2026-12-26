"""Evaluation harness comparing Dense (ChromaDB) vs BM25 on the SAME chunks.

Reads ``eval/questions.jsonl`` (one JSON object per line with ``question``,
``expected_answer``, and ``relevant_sources`` location entries so labels survive
re-chunking). Computes Precision@K, Recall@K, and MRR@K for K = 1, 3, 5 (from
``config.yaml``), plus retrieval and generation latency, and a separate breakdown
for paraphrased questions.

Outputs saved to ``eval/results/`` (git-ignored):
- ``eval_report_<timestamp>.json``
- ``eval_summary_<timestamp>.csv``
- ``answers_for_scoring_<timestamp>.csv`` (blank manual correctness columns)

Usage:
    python -m eval.run_eval
    python -m eval.run_eval --dataset eval/questions.jsonl --with-llm
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import (  # noqa: E402
    aggregate_metrics,
    evaluate_source_relevances,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)
from rag.config import AppConfig, load_config  # noqa: E402
from rag.embeddings import EmbeddingProvider, LocalEmbeddingModel  # noqa: E402
from rag.generate import generate_answer  # noqa: E402
from rag.models import RetrievedChunk  # noqa: E402
from rag.offline import apply_offline_env, block_non_local_sockets  # noqa: E402
from rag.retrieve import BM25Retriever  # noqa: E402
from rag.service import describe_location  # noqa: E402
from rag.store import VectorStore  # noqa: E402

DEFAULT_QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.jsonl"


def load_questions_jsonl(jsonl_path: Path | str) -> list[dict[str, Any]]:
    """Load and validate evaluation questions from a ``.jsonl`` file."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation JSONL file not found: {path}")

    questions: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not isinstance(item, dict) or "question" not in item:
                raise ValueError(f"Line {line_no} in {path} must be a JSON object with 'question'.")
            if "relevant_sources" not in item or not isinstance(item["relevant_sources"], list):
                raise ValueError(
                    f"Line {line_no} in {path} must include a 'relevant_sources' list."
                )
            questions.append(item)

    if not questions:
        raise ValueError(f"No evaluation questions found in {path}.")
    return questions


def _format_retrieved_locations(hits: list[RetrievedChunk]) -> str:
    return " | ".join(
        f"[{i}] {h.chunk.metadata.file_name} ({describe_location(h.chunk.metadata)})"
        for i, h in enumerate(hits, start=1)
    )


def _evaluate_mode(
    questions: list[dict[str, Any]],
    *,
    mode: str,
    retrieve_fn: Any,
    config: AppConfig,
    k_values: tuple[int, ...],
    with_llm: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    max_k = max(k_values)
    rows: list[dict[str, Any]] = []

    for idx, item in enumerate(questions, start=1):
        qid = str(item.get("id", f"q{idx}"))
        question = str(item["question"])
        expected_answer = str(item.get("expected_answer", ""))
        paraphrased = bool(item.get("paraphrased", False))
        relevant_sources = list(item.get("relevant_sources") or [])

        t0 = time.perf_counter()
        hits: list[RetrievedChunk] = retrieve_fn(question, max_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        flags, matched_sets = evaluate_source_relevances(hits, relevant_sources)
        row: dict[str, Any] = {
            "id": qid,
            "mode": mode,
            "paraphrased": paraphrased,
            "question": question,
            "expected_answer": expected_answer,
            "relevant_sources": relevant_sources,
            "retrieved_locations": _format_retrieved_locations(hits),
            "retrieval_ms": round(retrieval_ms, 2),
            "generated_answer": "",
            "generation_s": None,
        }
        for k in k_values:
            row[f"precision@{k}"] = round(precision_at_k(flags, k), 4)
            row[f"recall@{k}"] = round(recall_at_k(matched_sets, len(relevant_sources), k), 4)
            row[f"mrr@{k}"] = round(reciprocal_rank_at_k(flags, k), 4)

        if with_llm:
            ans = generate_answer(
                question,
                hits,
                config.llm,
                config.retrieval,
                allowed_hosts=config.offline.allowed_hosts,
            )
            row["generated_answer"] = ans.answer
            row["generation_s"] = round(ans.latency_seconds, 3)
            if not relevant_sources:
                row["refused_properly"] = (
                    config.llm.not_found_message.lower() in ans.answer.lower()
                )
        rows.append(row)

    overall = aggregate_metrics(rows, k_values)
    para_rows = [r for r in rows if r["paraphrased"]]
    paraphrased_summary = aggregate_metrics(para_rows, k_values) if para_rows else {}
    return rows, overall, paraphrased_summary


def write_outputs(report: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    """Write JSON report, Dense vs BM25 CSV summary, and blank scoring CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = output_dir / f"eval_report_{stamp}.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary_csv = output_dir / f"eval_summary_{stamp}.csv"
    dense_sum = report["summary"]["dense"]
    bm25_sum = report["summary"]["bm25"]
    dense_para = report["paraphrased_summary"].get("dense", {})
    bm25_para = report["paraphrased_summary"].get("bm25", {})
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subset", "metric", "dense", "bm25"])
        for name in dense_sum:
            writer.writerow(["all", name, dense_sum.get(name, ""), bm25_sum.get(name, "")])
        for name in dense_para:
            writer.writerow(["paraphrased", name, dense_para.get(name, ""), bm25_para.get(name, "")])

    scoring_csv = output_dir / f"answers_for_scoring_{stamp}.csv"
    with scoring_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "id",
                "mode",
                "paraphrased",
                "question",
                "expected_answer",
                "generated_answer",
                "retrieved_locations",
                "retrieval_ms",
                "generation_s",
                "correctness_score_0_to_2",
                "citation_correct_y_n",
                "grader_notes",
            ]
        )
        for mode in ("dense", "bm25"):
            for row in report["details"][mode]:
                writer.writerow(
                    [
                        row["id"],
                        mode,
                        row["paraphrased"],
                        row["question"],
                        row["expected_answer"],
                        row["generated_answer"],
                        row["retrieved_locations"],
                        row["retrieval_ms"],
                        "" if row["generation_s"] is None else row["generation_s"],
                        "",  # Left blank for manual correctness scoring.
                        "",
                        "",
                    ]
                )

    return {
        "json": json_path,
        "summary_csv": summary_csv,
        "scoring_csv": scoring_csv,
    }


def run_evaluation(
    dataset_path: Path | str,
    config: AppConfig,
    store: VectorStore,
    embedder: EmbeddingProvider,
    *,
    with_llm: bool = False,
    enforce_offline: bool = True,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Compare dense ChromaDB retrieval vs BM25 over the exact same chunk set."""
    apply_offline_env(config.offline)
    questions = load_questions_jsonl(dataset_path)
    k_values = tuple(sorted(config.evaluation.k_values))

    # Build BM25 from the exact same chunks currently stored in ChromaDB.
    same_chunks = store.get_all_chunks()
    bm25 = BM25Retriever(same_chunks)

    guard = (
        block_non_local_sockets(config.offline.allowed_hosts)
        if enforce_offline
        else nullcontext()
    )
    offline_passed = True
    with guard:
        dense_rows, dense_sum, dense_para = _evaluate_mode(
            questions,
            mode="dense",
            retrieve_fn=lambda q, k: store.query(embedder.embed_query(q), top_k=k),
            config=config,
            k_values=k_values,
            with_llm=with_llm,
        )
        bm25_rows, bm25_sum, bm25_para = _evaluate_mode(
            questions,
            mode="bm25",
            retrieve_fn=lambda q, k: bm25.retrieve(q, top_k=k),
            config=config,
            k_values=k_values,
            with_llm=with_llm,
        )

    example_count = sum(1 for q in questions if q.get("is_example"))
    report: dict[str, Any] = {
        "project_id": config.app.project_id,
        "dataset": str(dataset_path),
        "example_rows_detected": example_count,
        "chunk_count": len(same_chunks),
        "embedding_model": config.embeddings.model_name,
        "llm_model": config.llm.model_name if with_llm else None,
        "with_llm": with_llm,
        "offline_guard_enabled": enforce_offline,
        "offline_passed": offline_passed,
        "k_values": list(k_values),
        "summary": {
            "dense": dense_sum,
            "bm25": bm25_sum,
        },
        "paraphrased_summary": {
            "dense": dense_para,
            "bm25": bm25_para,
        },
        "details": {
            "dense": dense_rows,
            "bm25": bm25_rows,
        },
    }
    paths = write_outputs(report, config.evaluation.results_dir)
    return report, paths


def _print_report(report: dict[str, Any], paths: dict[str, Path]) -> None:
    if report["example_rows_detected"] > 0:
        print(
            f"[warning] {report['example_rows_detected']} row(s) are marked 'is_example': true. "
            "Replace them with your team's real gold labels before reporting results!"
        )
    print(
        f"\nEval ({report['project_id']}) · chunks={report['chunk_count']} · "
        f"offline_passed={report['offline_passed']}"
    )
    dense = report["summary"]["dense"]
    bm25 = report["summary"]["bm25"]
    print(f"{'Metric':<24} {'Dense':>12} {'BM25':>12}")
    print("-" * 50)
    for key in dense:
        print(f"{key:<24} {str(dense.get(key, '')):>12} {str(bm25.get(key, '')):>12}")
    if report["paraphrased_summary"]["dense"]:
        dp = report["paraphrased_summary"]["dense"]
        bp = report["paraphrased_summary"]["bm25"]
        print("\nParaphrased subset:")
        for key in dp:
            if key.startswith(("precision@", "recall@", "mrr@")):
                print(f"{key:<24} {str(dp.get(key, '')):>12} {str(bp.get(key, '')):>12}")
    print("\nSaved outputs:")
    for label, p in paths.items():
        print(f"  {label}: {p}")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the offline evaluation harness."""
    parser = argparse.ArgumentParser(
        description="Compare Dense (ChromaDB) vs BM25 on the same chunks using eval/questions.jsonl."
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_QUESTIONS_PATH),
        help="Path to JSONL evaluation file (default: eval/questions.jsonl).",
    )
    parser.add_argument("--config", default=None, help="Optional path to config.yaml.")
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Generate answers via local Ollama and record generation latency.",
    )
    parser.add_argument(
        "--no-offline-guard",
        action="store_true",
        help="Disable non-localhost socket blocking (not recommended).",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    store = VectorStore(
        config.app.chroma_dir,
        config.retrieval,
        anonymized_telemetry=config.offline.chroma_anonymized_telemetry,
    )
    embedder = LocalEmbeddingModel(config.embeddings)
    report, paths = run_evaluation(
        args.dataset,
        config,
        store,
        embedder,
        with_llm=args.with_llm,
        enforce_offline=not args.no_offline_guard,
    )
    _print_report(report, paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
