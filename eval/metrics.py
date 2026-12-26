"""Source-location evaluation metrics for Offline Multimodal RAG (PCSE28-005).

Judging relevance by **source location** (file name + PDF page, DOCX heading/
paragraph, image file, or overlapping audio time interval) ensures gold labels
survive re-chunking whenever chunk size or overlap changes.

Metrics (computed for K = 1, 3, 5 by default):
- Precision@K
- Recall@K (unique gold source locations matched)
- MRR@K (Mean Reciprocal Rank within top K)
- Retrieval & generation latency aggregation
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rag.models import ChunkMetadata, RetrievedChunk


def _norm(value: str) -> str:
    return " ".join(value.strip().lower().split())


def source_location_matches(
    meta: ChunkMetadata,
    target: dict[str, Any],
) -> bool:
    """Return ``True`` if a chunk's metadata matches a gold source location.

    Supported target fields (all optional except ``file_name``):
    - ``file_name``: case-insensitive exact match.
    - ``page``: exact 1-indexed PDF page match.
    - ``heading``: case-insensitive substring match against chunk heading.
    - ``paragraph``: exact 1-indexed paragraph match.
    - ``start_time`` / ``end_time``: interval overlap check for audio chunks.
    """
    gold_file = str(target.get("file_name", "")).strip()
    if not gold_file or _norm(meta.file_name) != _norm(gold_file):
        return False

    if target.get("page") is not None:
        if meta.page is None or int(meta.page) != int(target["page"]):
            return False

    if target.get("heading"):
        gold_heading = _norm(str(target["heading"]))
        if not meta.heading or gold_heading not in _norm(meta.heading):
            return False

    if target.get("paragraph") is not None:
        if meta.paragraph is None or int(meta.paragraph) != int(target["paragraph"]):
            return False

    has_start = target.get("start_time") is not None
    has_end = target.get("end_time") is not None
    if has_start or has_end:
        if meta.start_time is None and meta.end_time is None:
            return False
        gold_start = float(target["start_time"]) if has_start else 0.0
        gold_end = float(target["end_time"]) if has_end else float("inf")
        chunk_start = float(meta.start_time or 0.0)
        chunk_end = float(meta.end_time if meta.end_time is not None else chunk_start)
        if chunk_end < gold_start or chunk_start > gold_end:
            return False

    return True


def evaluate_source_relevances(
    hits: Sequence[RetrievedChunk],
    relevant_sources: Sequence[dict[str, Any]],
) -> tuple[list[bool], list[set[int]]]:
    """Match each retrieved chunk against all gold source locations.

    Returns ``(flags, matched_target_indices)`` where ``flags[i]`` is ``True``
    if ``hits[i]`` matches at least one target, and ``matched_target_indices[i]``
    contains the set of gold target indices covered by that chunk (so Recall@K
    correctly handles a single chunk spanning two overlapping gold ranges).
    """
    flags: list[bool] = []
    matched_sets: list[set[int]] = []
    for hit in hits:
        matched = {
            idx
            for idx, target in enumerate(relevant_sources)
            if source_location_matches(hit.chunk.metadata, target)
        }
        flags.append(bool(matched))
        matched_sets.append(matched)
    return flags, matched_sets


def precision_at_k(relevances: Sequence[bool], k: int) -> float:
    """Fraction of top-``k`` retrieved chunks that match a gold source location."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = list(relevances[:k])
    return sum(1 for flag in top if flag) / float(k)


def recall_at_k(
    matched_target_sets: Sequence[set[int]],
    num_relevant_sources: int,
    k: int,
) -> float:
    """Fraction of unique gold source locations covered within the top-``k`` hits."""
    if k <= 0:
        raise ValueError("k must be positive")
    if num_relevant_sources <= 0:
        return 0.0
    covered: set[int] = set()
    for target_set in matched_target_sets[:k]:
        covered.update(target_set)
    return len(covered) / float(num_relevant_sources)


def reciprocal_rank_at_k(relevances: Sequence[bool], k: int) -> float:
    """Return ``1 / rank`` (1-indexed) of the first relevant hit within top-``k``."""
    if k <= 0:
        raise ValueError("k must be positive")
    for rank, flag in enumerate(relevances[:k], start=1):
        if flag:
            return 1.0 / float(rank)
    return 0.0


def mean_metric(values: Sequence[float]) -> float:
    """Arithmetic mean returning ``0.0`` for an empty sequence."""
    if not values:
        return 0.0
    return sum(values) / float(len(values))


def aggregate_metrics(
    query_rows: Sequence[dict[str, Any]],
    k_values: Sequence[int],
) -> dict[str, Any]:
    """Aggregate P@K, R@K, MRR@K, and latency across a set of query rows."""
    answerable = [row for row in query_rows if row.get("relevant_sources")]
    summary: dict[str, Any] = {
        "total_queries": len(query_rows),
        "answerable_queries": len(answerable),
        "paraphrased_queries": sum(1 for r in answerable if r.get("paraphrased")),
        "avg_retrieval_ms": round(
            mean_metric([float(r["retrieval_ms"]) for r in query_rows]), 2
        ),
    }
    for k in k_values:
        summary[f"precision@{k}"] = round(
            mean_metric([float(r[f"precision@{k}"]) for r in answerable]), 4
        )
        summary[f"recall@{k}"] = round(
            mean_metric([float(r[f"recall@{k}"]) for r in answerable]), 4
        )
        summary[f"mrr@{k}"] = round(
            mean_metric([float(r[f"mrr@{k}"]) for r in answerable]), 4
        )

    gen_times = [
        float(r["generation_s"])
        for r in query_rows
        if r.get("generation_s") is not None
    ]
    if gen_times:
        summary["avg_generation_s"] = round(mean_metric(gen_times), 3)

    unanswerable = [row for row in query_rows if not row.get("relevant_sources")]
    if unanswerable and all("refused_properly" in r for r in unanswerable):
        summary["refusal_accuracy"] = round(
            mean_metric([1.0 if r["refused_properly"] else 0.0 for r in unanswerable]),
            4,
        )
    return summary
