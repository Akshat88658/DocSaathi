"""Command-line entry point for Offline Multimodal RAG.

Examples:
    python cli.py ingest path/to/folder
    python cli.py query "What are the objectives of the project?"
    python cli.py query "exact phrase" --mode bm25 --top-k 3
    python cli.py list
    python cli.py delete a1b2c3d4
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from rag.config import AppConfig, load_config
from rag.embeddings import EmbeddingProvider, LocalEmbeddingModel
from rag.generate import generate_answer
from rag.ingest import ingest_path
from rag.offline import apply_offline_env
from rag.retrieve import Retriever
from rag.store import VectorStore


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="Offline Multimodal RAG CLI (PDF, DOCX, DOC, images, audio).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to config.yaml (defaults to repo root).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest a file or folder into ChromaDB.")
    p_ingest.add_argument("target", help="Path to a supported file or directory.")

    p_query = sub.add_parser("query", help="Ask a question over indexed documents.")
    p_query.add_argument("question", help="Natural-language question to answer.")
    p_query.add_argument(
        "--mode",
        choices=("semantic", "bm25", "hybrid"),
        default="semantic",
        help="Retrieval mode: semantic (ChromaDB), bm25 (keyword), or hybrid (RRF).",
    )
    p_query.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override retrieval.top_k from config.yaml.",
    )

    sub.add_parser("list", help="List indexed files in ChromaDB.")

    p_delete = sub.add_parser("delete", help="Delete an indexed file by hash or prefix.")
    p_delete.add_argument("file_hash", help="Full SHA-256 hash or unique prefix.")
    return parser


def _default_components(
    config: AppConfig,
) -> tuple[VectorStore, EmbeddingProvider]:
    store = VectorStore(
        config.app.chroma_dir,
        config.retrieval,
        anonymized_telemetry=config.offline.chroma_anonymized_telemetry,
    )
    embedder = LocalEmbeddingModel(config.embeddings)
    return store, embedder


def main(
    argv: Sequence[str] | None = None,
    *,
    store: VectorStore | None = None,
    embedder: EmbeddingProvider | None = None,
) -> int:
    """Run the CLI command and return a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    config = load_config(args.config)
    apply_offline_env(config.offline)

    if store is None or embedder is None:
        default_store, default_embedder = _default_components(config)
        store = store if store is not None else default_store
        embedder = embedder if embedder is not None else default_embedder

    if args.command == "ingest":
        results = ingest_path(args.target, config, store, embedder)
        had_error = False
        for res in results:
            hash_short = res.file_hash[:12] if res.file_hash else "-"
            print(f"[{res.status}] {res.file_name} (hash={hash_short}) — {res.message}")
            if res.status == "error":
                had_error = True
        return 1 if had_error else 0

    if args.command == "list":
        files = store.list_indexed_files()
        if not files:
            print("No files indexed yet.")
            return 0
        for item in files:
            print(
                f"{item.file_hash[:12]}  {item.file_type:<5}  "
                f"{item.chunk_count:>4} chunks  {item.file_name}"
            )
        return 0

    if args.command == "delete":
        try:
            removed = store.delete_file(args.file_hash)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if removed == 0:
            print(f"No indexed file matched hash prefix {args.file_hash!r}.")
            return 1
        print(f"Deleted {removed} chunk(s) matching {args.file_hash!r}.")
        return 0

    if args.command == "query":
        retriever = Retriever(store, embedder, config.retrieval)
        retrieved = retriever.retrieve(
            args.question,
            mode=args.mode,
            top_k=args.top_k,
        )
        result = generate_answer(
            args.question,
            retrieved,
            config.llm,
            config.retrieval,
            allowed_hosts=config.offline.allowed_hosts,
        )
        print(result.answer)
        if result.citation_status == "uncited":
            print("\n[uncited] This answer has no [n] source tags.")
        elif result.citations:
            print("\nCitations:")
            for cite in result.citations:
                print(f"  {cite}")

        if not result.is_refusal and result.retrieved_chunks:
            cited_set = set(result.cited_indices)
            other_ctx = [
                (idx, hit)
                for idx, hit in enumerate(result.retrieved_chunks, start=1)
                if idx not in cited_set
            ]
            if other_ctx:
                print("\nRetrieved context:")
                for idx, hit in other_ctx:
                    label = hit.chunk.metadata.format_citation().strip("[]")
                    print(f"  [{idx}] {label}")

        print(
            f"\n(status={result.citation_status}, model={result.model_name}, "
            f"mode={args.mode}, latency={result.latency_seconds:.2f}s)"
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
