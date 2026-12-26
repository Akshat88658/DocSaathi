# System Architecture (`PCSE28-005`)

Aligned with Figure 1 of the project synopsis (*Design and Build a Multimodal Retrieval-Augmented Generation (RAG) System for Offline Information Retrieval*).

## End-to-End Architecture & Offline Boundary

```mermaid
flowchart TB
    subgraph Setup["One-Time Online Setup (scripts/download_models.py ONLY)"]
        DL["Download BAAI/bge-small-en-v1.5 + Whisper base"] --> MD["models/ (git-ignored)"]
        OP["ollama pull qwen2.5:1.5b"] --> OL[("Local Ollama Server<br/>127.0.0.1:11434")]
    end

    subgraph Runtime["Strictly Offline Runtime (HF_HUB_OFFLINE=1, Telemetry OFF, No Non-Localhost Sockets)"]
        subgraph Ingest["Indexing Pipeline"]
            U["User Upload / CLI<br/>PDF, DOCX, DOC, Images, Audio"] --> ING["rag/ingest.py<br/>Validate + SHA-256 Dedupe"]
            ING --> EXT["rag/extractors.py<br/>PyMuPDF + Scanned-PDF OCR<br/>python-docx + LibreOffice<br/>Tesseract + Pillow Preproc<br/>faster-whisper (int8, unload)"]
            EXT --> REC["list[ExtractedRecord]<br/>(file, type, hash, page/heading/time)"]
            REC --> CHK["rag/chunking.py<br/>Clean + 400 tok / 60 overlap<br/>max 512 tok"]
            CHK --> EMB1["rag/embeddings.py<br/>Local BGE-small-en-v1.5"]
            EMB1 --> DB[("rag/store.py<br/>ChromaDB Persistent<br/>data/chroma/")]
        end

        subgraph Query["Querying Pipeline"]
            Q["User Question<br/>(app.py / cli.py)"] --> RET["rag/retrieve.py"]
            EMB2["Query Embedding<br/>(same BGE model + prefix)"] --> DB
            RET --> EMB2
            DB -->|"Top-K Dense"| HITS["RetrievedChunk list"]
            DB -->|"Same chunk snapshot"| BM25["BM25 Baseline<br/>(rank_bm25)"]
            RET --> BM25
            BM25 -->|"Top-K BM25"| HITS
            HITS --> GEN["rag/generate.py<br/>Weak-context refusal<br/>XML data framing + escape<br/>No-proxy localhost HTTP"]
            GEN <--> OL
            GEN --> ANS["Answer + [1], [2] Citations<br/>+ Expandable Sources + Latency"]
        end

        MD -.->|"local_files_only=True"| EMB1
        MD -.->|"local_files_only=True"| EXT
    end

    subgraph UI["Presentation & Evaluation"]
        ANS --> APP["app.py (Streamlit, 127.0.0.1:8501)<br/>via rag/service.py"]
        DB --> EV["eval/run_eval.py<br/>Dense vs BM25 on eval/questions.jsonl<br/>P@K, R@K, MRR@K (K=1,3,5) + CSV"]
        GEN --> EV
    end
```

## Module Responsibilities

| File | Responsibility |
|---|---|
| `config.yaml` | Single source of truth for paths, models, chunk sizes, thresholds, and offline flags |
| `rag/config.py` | Immutable typed YAML loader & invariant validator |
| `rag/offline.py` | Sets `HF_HUB_OFFLINE=1` / telemetry flags off; `block_non_local_sockets()` guard |
| `rag/models.py` | Shared dataclasses: `ExtractedRecord`, `ChunkMetadata`, `DocumentChunk`, `RetrievedChunk`, `AnswerResult` |
| `rag/utils.py` | Streaming SHA-256 hashing, deterministic `chunk_id`, extension detection, dir setup |
| `rag/extractors.py` | PDF (+ scanned-page OCR), DOCX (paras + tables), DOC (LibreOffice temp dir), image OCR (+ Pillow preprocessing), audio (`faster-whisper` with timestamps & RAM unload) |
| `rag/chunking.py` | Text cleaning + token-aware chunking (`400` / `60` / hard cap `512`) preserving metadata |
| `rag/embeddings.py` | Strict `models/`-only Sentence Transformers wrapper (`query_prefix` on queries only) |
| `rag/store.py` | Persistent ChromaDB wrapper (`anonymized_telemetry=False`), SHA-256 dedupe, cosine similarity |
| `rag/retrieve.py` | Dense semantic search + `rank_bm25` keyword baseline |
| `rag/ingest.py` | Orchestrates validation → dedupe → extract → chunk → embed → store; clear `empty` messages |
| `rag/generate.py` | Localhost-only, proxy-bypassing Ollama HTTP client, `[1]`/`[2]` citations, weak-context refusal, prompt-injection escaping |
| `rag/service.py` | Business-logic facade isolating all RAG logic from Streamlit |
| `app.py` | Thin offline Streamlit UI (upload + progress, list/delete, chat, expandable sources, banners) |
| `cli.py` | Command-line interface (`ingest`, `query`, `list`, `delete`) |
| `scripts/download_models.py` | Only script permitted to download models into `models/` and verify Ollama |
| `eval/metrics.py` | Source-location relevance matching (survives re-chunking) + P@K, R@K, MRR@K |
| `eval/run_eval.py` | Compares Dense vs BM25 on the same chunks using `eval/questions.jsonl` |

---

## Local Web Deployment (FastAPI + React/Vite)

Added after core pipeline verification while keeping legacy `app.py` (Streamlit) working:
- **Backend (`backend/`)** — FastAPI wrapping `rag/service.py` (zero duplicated RAG logic), single-job CPU lock (`backend/jobs.py`), request/response validation (`backend/schemas.py`), optional password-protected LAN mode (`RAG_LAN_PASSWORD` / `X-API-Password`), and static serving of `frontend/dist` on one port (`127.0.0.1:8000` by default).
- **Frontend (`frontend/`)** — React + Vite with zero CDNs, zero web fonts, system font stack, multi-file upload with progress bar, job polling, indexed file list + delete, chat, separate **Citations** and **Retrieved context** disclosures, explicit **Uncited** warning badge, and zero citations on refusal.
- **Contract:** [docs/API_CONTRACT.md](API_CONTRACT.md)
- **Scripts:** `scripts/dev.ps1` (dev mode: `:8000` + `:5173`), `scripts/run.ps1` (single-port production mode + optional `-Lan` with manual firewall instructions; `-Streamlit` runs legacy `app.py`).
