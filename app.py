"""Streamlit UI for Offline Multimodal RAG 

All extraction, chunking, embedding, vector storage, retrieval, and Ollama
calls live inside ``rag/``. This module handles only UI layout and display.
"""

from __future__ import annotations

import os

# Disable telemetry and remote Hugging Face checks before importing Streamlit/ML.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
os.environ["DO_NOT_TRACK"] = "1"

import streamlit as st  # noqa: E402

from rag.service import RAGService, ReadinessStatus, describe_location  # noqa: E402


@st.cache_resource(show_spinner=False)
def _get_service() -> RAGService:
    """Build one shared offline RAGService per Streamlit server process."""
    return RAGService.from_config()


def _render_readiness_banners(status: ReadinessStatus) -> None:
    """Show prominent, actionable banners when Ollama or a local model is missing."""
    if not status.embedding_ready:
        st.error(
            f"**Embedding model missing:** {status.embedding_message}",
        )
    if not status.ollama_ready:
        st.error(
            f"**Ollama / LLM unavailable:** {status.ollama_message}",
        )
    if not status.whisper_ready:
        st.warning(
            f"**Audio transcription unavailable:** {status.whisper_message}",
        )


def _render_sidebar(service: RAGService, status: ReadinessStatus) -> tuple[str, int]:
    """Render status, retrieval settings, multi-file upload, and indexed files."""
    st.sidebar.title(service.config.app.name)
    st.sidebar.caption(f"Project {service.config.app.project_id} · Offline Local Mode")

    # Local model & Ollama status
    with st.sidebar.expander("System Status", expanded=not (status.embedding_ready and status.ollama_ready)):
        (st.success if status.embedding_ready else st.error)(
            f"Embeddings: {status.embedding_message}"
        )
        (st.success if status.whisper_ready else st.warning)(
            f"Audio (Whisper): {status.whisper_message}"
        )
        (st.success if status.ollama_ready else st.error)(
            f"LLM (Ollama): {status.ollama_message}"
        )
        if st.button("Refresh Status", use_container_width=True):
            st.rerun()

    # Search controls
    st.sidebar.subheader("Retrieval Settings")
    mode = st.sidebar.radio(
        "Retriever",
        options=("semantic", "hybrid", "bm25"),
        format_func=lambda m: (
            "Semantic (ChromaDB)"
            if m == "semantic"
            else "Hybrid (Dense + BM25)"
            if m == "hybrid"
            else "Keyword (BM25)"
        ),
        horizontal=False,
    )
    top_k = st.sidebar.slider(
        "Top-K Sources",
        min_value=1,
        max_value=10,
        value=service.config.retrieval.top_k,
    )

    # Multi-file upload with progress bar
    st.sidebar.subheader("Upload Files")
    uploaded_files = st.sidebar.file_uploader(
        "PDF, DOCX, DOC, Images, or Audio",
        type=service.supported_upload_extensions(),
        accept_multiple_files=True,
    )
    if uploaded_files and st.sidebar.button(
        "Ingest Uploaded Files",
        type="primary",
        use_container_width=True,
    ):
        progress = st.sidebar.progress(0.0, text="Starting ingestion...")
        results_box = st.sidebar.container()
        total = len(uploaded_files)
        for idx, up_file in enumerate(uploaded_files, start=1):
            progress.progress(
                (idx - 1) / total,
                text=f"Processing {up_file.name} ({idx}/{total})...",
            )
            try:
                res = service.ingest_uploaded_bytes(up_file.name, up_file.getvalue())
                if res.status == "indexed":
                    results_box.success(f"{res.file_name}: {res.message}")
                elif res.status == "skipped_duplicate":
                    results_box.info(f"{res.file_name}: {res.message}")
                elif res.status in ("empty", "skipped_unsupported"):
                    results_box.warning(f"{res.file_name}: {res.message}")
                else:
                    results_box.error(f"{res.file_name}: {res.message}")
            except Exception as exc:
                results_box.error(f"{up_file.name}: {exc}")
            progress.progress(idx / total, text=f"Finished {idx}/{total}")
        progress.empty()

    # Indexed files list + per-file delete buttons
    st.sidebar.subheader("Indexed Files")
    flash = st.session_state.pop("delete_flash", None)
    if flash:
        st.sidebar.info(flash)

    try:
        indexed = service.list_files()
    except Exception as exc:
        st.sidebar.error(f"Could not read index: {exc}")
        indexed = []

    if not indexed:
        st.sidebar.caption("No files indexed yet.")
    else:
        for item in indexed:
            col_info, col_del = st.sidebar.columns([4, 1])
            col_info.markdown(
                f"**{item.file_name}**  \n"
                f"`{item.file_type.upper()}` · {item.chunk_count} chunks · `{item.file_hash[:8]}`"
            )
            if col_del.button(
                "Del",
                key=f"del_{item.file_hash}",
                help=f"Delete {item.file_name}",
            ):
                try:
                    removed = service.delete_file(item.file_hash)
                    st.session_state["delete_flash"] = (
                        f"Deleted {removed} chunk(s) from {item.file_name}."
                    )
                    st.rerun()
                except Exception as exc:
                    st.sidebar.error(f"Delete failed: {exc}")

    if st.sidebar.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    return mode, top_k


def _render_chunk_list(items: list[dict[str, object]]) -> None:
    """Render a list of numbered source or retrieved-context chunk entries."""
    for src in items:
        st.markdown(
            f"**[{src['num']}] {src['file_name']}** — {src['location']} "
            f"(`{src['retriever']}` score: `{src['score']:.3f}`)"
        )
        st.text(str(src["text"]))
        st.divider()


def _render_sources(
    cited_sources: list[dict[str, object]],
    retrieved_context: list[dict[str, object]],
    citation_status: str,
) -> None:
    """Render citations separately from non-cited retrieved context.

    - Refusals show NO citations.
    - Answers without ``[n]`` tags show an explicit ``uncited`` warning label.
    - Only referenced ``[n]`` sources appear under ``Citations``; all other
      retrieved chunks appear separately under ``Retrieved context``.
    """
    if citation_status == "refusal":
        return

    if citation_status == "uncited":
        st.warning(
            "**Uncited:** This answer contains no `[n]` source tags and is not "
            "explicitly tied to a retrieved chunk."
        )
    elif cited_sources:
        with st.expander(f"Citations ({len(cited_sources)})", expanded=False):
            _render_chunk_list(cited_sources)

    if retrieved_context:
        with st.expander(f"Retrieved context ({len(retrieved_context)})", expanded=False):
            _render_chunk_list(retrieved_context)


def main() -> None:
    """Render the Offline Multimodal RAG chat interface."""
    st.set_page_config(
        page_title="Offline Multimodal RAG",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    try:
        service = _get_service()
    except Exception as exc:
        st.error(f"Configuration or initialization error: {exc}")
        st.stop()

    status = service.check_readiness()
    mode, top_k = _render_sidebar(service, status)

    st.header("Offline Multimodal RAG")
    st.caption(
        "Answers come only from your locally indexed files with [1], [2] citations. "
        "No cloud APIs or external network calls are used at runtime."
    )
    _render_readiness_banners(status)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_sources(
                    msg.get("cited_sources", []),
                    msg.get("retrieved_context", []),
                    msg.get("citation_status", "refusal"),
                )
                if msg.get("meta"):
                    st.caption(msg["meta"])

    question = st.chat_input("Ask a question about your uploaded files...")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching local index and generating answer..."):
            try:
                result = service.ask(question, mode=mode, top_k=top_k)
            except FileNotFoundError as exc:
                error_msg = f"Local model missing: {exc}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg, "sources": [], "meta": ""}
                )
                return
            except Exception as exc:
                error_msg = f"Unable to answer right now: {exc}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg, "sources": [], "meta": ""}
                )
                return

        cited_set = set(result.cited_indices)
        cited_sources: list[dict[str, object]] = []
        retrieved_context: list[dict[str, object]] = []
        if not result.is_refusal:
            for idx, hit in enumerate(result.retrieved_chunks, start=1):
                meta = hit.chunk.metadata
                entry: dict[str, object] = {
                    "num": idx,
                    "file_name": meta.file_name,
                    "location": describe_location(meta),
                    "retriever": hit.retriever,
                    "score": hit.score,
                    "text": hit.chunk.text,
                }
                if idx in cited_set:
                    cited_sources.append(entry)
                else:
                    retrieved_context.append(entry)

        meta_caption = (
            f"Status: {result.citation_status} · "
            f"Response time: {result.latency_seconds:.2f}s · "
            f"Model: {result.model_name} · Retriever: {mode}"
        )
        st.markdown(result.answer)
        _render_sources(cited_sources, retrieved_context, result.citation_status)
        st.caption(meta_caption)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "cited_sources": cited_sources,
                "retrieved_context": retrieved_context,
                "citation_status": result.citation_status,
                "meta": meta_caption,
            }
        )


if __name__ == "__main__":
    main()
