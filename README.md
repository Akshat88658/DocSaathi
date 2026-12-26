# Offline Multimodal RAG 

**Title:** Design and Build a Multimodal Retrieval-Augmented Generation (RAG) System for Offline Information Retrieval  


A local, privacy-first application that ingests **PDF (including scanned pages via OCR), DOCX, DOC, images (OCR with preprocessing), and audio recordings (Whisper with timestamps)** and answers natural-language questions with grounded **`[1]`, `[2]` citations** — with **no cloud APIs, CDNs, LangChain, or LlamaIndex**.



## Architecture Overview
See the full diagram and module table in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```mermaid
flowchart LR
    A["PDF / DOCX / DOC / Image / Audio"] --> B["rag/extractors.py<br/>PyMuPDF, python-docx, LibreOffice,<br/>Tesseract+Pillow, faster-whisper"]
    B --> C["rag/chunking.py<br/>400 tok / 60 overlap (max 512)"]
    C --> D["rag/embeddings.py<br/>BAAI/bge-small-en-v1.5 (local)"]
    D --> E[("rag/store.py<br/>ChromaDB (local)")]
    Q["User Question"] --> R["rag/retrieve.py<br/>Dense vs BM25"]
    E <--> R
    R --> G["rag/generate.py<br/>Local Ollama + [1]/[2] Citations"]
    G --> UI["app.py (Streamlit) / cli.py"]
```

## Folder Structure
```text
├── app.py                        # Offline Streamlit UI (telemetry disabled, bound to 127.0.0.1)
├── cli.py                        # CLI entry point (ingest, query, list, delete)
├── config.yaml                   # All settings, paths, thresholds, and model names
├── requirements.txt              # Verified pins + pending Python 3.11 installs
├── .streamlit/config.toml        # gatherUsageStats = false, server.address = 127.0.0.1
├── rag/
│   ├── config.py                 # Typed YAML loader & validator
│   ├── offline.py                # HF_HUB_OFFLINE=1, telemetry off, block_non_local_sockets()
│   ├── models.py                 # ExtractedRecord, ChunkMetadata, DocumentChunk, AnswerResult
│   ├── utils.py                  # SHA-256 hashing, deterministic chunk IDs, file types
│   ├── extractors.py             # 5-modality extraction + scanned-PDF OCR + Pillow preprocessing
│   ├── chunking.py               # Cleaning + token-aware chunking preserving metadata
│   ├── embeddings.py             # Strict models/-only Sentence Transformers wrapper
│   ├── store.py                  # Persistent ChromaDB (anonymized_telemetry=False)
│   ├── retrieve.py               # Dense semantic + rank_bm25 keyword baseline
│   ├── ingest.py                 # Dedupe -> extract -> chunk -> embed -> store
│   ├── generate.py               # Localhost-only, no-proxy Ollama client + prompt-injection defense
│   └── service.py                # Facade keeping business logic out of app.py
├── scripts/
│   └── download_models.py        # ONLY script allowed to download models into models/
├── eval/
│   ├── questions.jsonl           # Template JSONL with clearly marked EXAMPLE rows
│   ├── metrics.py                # Source-location matching + P@K, R@K, MRR@K (K=1,3,5)
│   └── run_eval.py               # Dense vs BM25 on same chunks + CSV export
├── tests/                        # Unit + socket-blocking offline E2E tests
└── docs/
    ├── ARCHITECTURE.md           # Full architecture diagram & module map
    ├── EXPLAIN.md                # Design rationale & viva Q&A for every phase
    └── OFFLINE_CHECKLIST.md      # Printable manual airplane-mode verification checklist
```

## Detected Hardware Profile (Current Laptop)
- **OS:** Windows 11 Home Single Language 64-bit (`10.0.26300`)
- **CPU:** AMD Ryzen 5 3500U (4 cores / 8 threads)
- **RAM:** **5.9 GB usable** (~8 GB minus 2 GB reserved for integrated Vega graphics)
- **GPU:** Integrated AMD Radeon Graphics (no CUDA GPU)
- **Disk:** `C:` **14.0 GB free** | `D:` **163.7 GB free** *(use `D:\ollama_models` for Ollama)*
- **Configured Ollama models:** primary **`qwen2.5:1.5b`**, fallback **`qwen2.5:0.5b`** (editable in `config.yaml` for stronger machines like 16 GB laptops).

## Setup & Usage (Windows 11)
```powershell
# 1. Run repeatable setup script (keeps venv, models, caches, and Ollama models on D:)
.\scripts\setup.ps1

# 2. Verify offline readiness (zero downloads)
$env:RAG_MODELS_DIR = "D:\OfflineRAG\models"
D:\OfflineRAG\.venv\Scripts\python.exe scripts/download_models.py --check-only

# 3. Run full test suite (all 69 tests including live checks & socket blocking)
D:\OfflineRAG\.venv\Scripts\python.exe -m pytest -v

# 4. Launch the app offline anytime
.\scripts\run.ps1

# 5. CLI usage
D:\OfflineRAG\.venv\Scripts\python.exe cli.py ingest path/to/folder
D:\OfflineRAG\.venv\Scripts\python.exe cli.py query "Your question here"

# 6. Evaluate Dense vs BM25 (after replacing EXAMPLE rows in eval/questions.jsonl)
D:\OfflineRAG\.venv\Scripts\python.exe -m eval.run_eval --dataset eval/questions.jsonl --with-llm
```

## Offline Guarantees
- Only [scripts/download_models.py](scripts/download_models.py) may enable downloads.
- Runtime enforces `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `ANONYMIZED_TELEMETRY=False`, `STREAMLIT_BROWSER_GATHER_USAGE_STATS=false`, and `DO_NOT_TRACK=1`.
- Models load **strictly** from `models/` with `local_files_only=True`.
- Ollama HTTP calls verify localhost and use `urllib.request.ProxyHandler({})` to bypass system HTTP/HTTPS proxies.
- Document text is framed in `<context>` / `<source>` tags with closing tags escaped so embedded text is treated strictly as **data, never instructions**.
- Printable airplane-mode verification steps: [docs/OFFLINE_CHECKLIST.md](docs/OFFLINE_CHECKLIST.md).

## Running the App (FastAPI + React, Offline)
```powershell
# Production single-port mode (builds frontend/dist if needed, binds 127.0.0.1:8000)
.\scripts\run.ps1

# Optional LAN mode (binds 0.0.0.0:8000, requires password via X-API-Password)
.\scripts\run.ps1 -Lan
# Firewall is NEVER modified automatically. If LAN devices cannot connect, run once as Admin:
#   New-NetFirewallRule -DisplayName 'OfflineRAG LAN 8000' -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Private

# Development mode (FastAPI --reload on :8000 + Vite HMR on :5173)
.\scripts\dev.ps1

# Legacy Streamlit UI (kept working during transition)
.\scripts\run.ps1 -Streamlit
```

See [docs/API_CONTRACT.md](docs/API_CONTRACT.md) for the full REST API contract and [AGENTS.md](AGENTS.md) for project rules.

## Verified Runtime & Environment (2026-12-26)
- **System tools installed:** `Python 3.11.9`, `Node.js v24.13.0` (`npm 11.6.2`), `Tesseract-OCR 5.4.0`, `LibreOffice 26.8.4.1`, `Ollama 0.40.26`, `Git 2.55.0.windows.4`
- **Virtual environment (on `D:`):** `D:\OfflineRAG\.venv` (all pinned packages in [requirements.txt](requirements.txt), including `torch==2.16.0+cpu`, `Pillow==13.0.0`, `fastapi==0.168.5`)
- **Models on `D:`:**
  - `D:\OfflineRAG\models\embeddings\BAAI__bge-small-en-v1.5` + `D:\OfflineRAG\models\whisper\base` (269.1 MB)
  - `D:\ollama_models` (`qwen2.5:1.5b`, 940.4 MB)
- **Automated tests:** `79 passed` (0 skipped, 0 failed) in `D:\OfflineRAG\.venv` — includes FastAPI API tests, single-job lock (`409`), LAN password auth (`401`/`200`), citation rules (`cited` / `uncited` / `refusal`), and socket-blocking offline tests
- **Frontend build:** `frontend/dist` built offline (`0.41 kB` HTML, `6.02 kB` CSS, `234.72 kB` JS; zero `http(s)://` URLs in HTML/CSS)
- **Live FastAPI + Ollama HTTP E2E check (`http://127.0.0.1:8000`):** SPA `200`, `/api/health` ready, upload `synthetic_sample.pdf` (`202` → `completed`, `2 chunks`), `/api/ask` cited Page 1 (`score: 0.932`, `status: cited`) with Page 2 under `retrieved_context`, delete `200` (`deleted_chunks: 2`)
- **Interactive Chrome test:** Pending — Chrome remote debugging (`chrome://inspect/#remote-debugging`) was not enabled on this machine (`DevToolsActivePort ENOENT`)

## Known Limitations (Honest Assessment)
1. **Tight laptop hardware & latency:** 5.9 GB usable RAM (CPU-only Ryzen 5 3500U) limits local Ollama to small quantized models (`qwen2.5:1.5b` / `qwen2.5:0.5b`). Observed CPU response times on `qwen2.5:1.5b`: `~47.7s` cold first query, `~12.8–22.7s` warm queries. `C:` has ~10.1 GB free (can reclaim `940.4 MB` by manually removing `C:\Users\DELL\.ollama\models` after confirming `D:\ollama_models` works).
2. **Small-LLM citation consistency:** In the real 5-modality test, `qwen2.5:1.5b` cited `[1]` on single-source PDF and DOC questions and refused unrelated stock-price queries cleanly, but omitted inline `[1]`/`[2]` tags on the combined image+audio answer even though both sources were accurately stated and listed in the citation legend.
3. **Similarity threshold calibration:** `retrieval.min_similarity_score: 0.30` allowed an unrelated query (*Apple stock price*) to reach Ollama before Ollama correctly refused; raising it after calibrating on your real corpus will save unnecessary CPU latency.
4. **Windows ChromaDB temp teardown lock:** ChromaDB `1.5.9` keeps an internal SQLite handle open on Windows, so deleting a temp directory immediately in the same Python process raises `WinError 32` even after `VectorStore.close()` (harmless for persistent `data/chroma/`).
5. **OneDrive sync risk:** Keeping the repo inside `OneDrive\Desktop\Major-Project` can cause SQLite locking errors on `data/chroma/` or unintentionally sync local documents if OneDrive isn't paused for `data/`.
6. **PyMuPDF deprecation warning:** `PyMuPDF 2.3` prints a `FutureWarning` that `import fitz` is deprecated in favor of `import pymupdf`.
7. **English-only default models:** `BAAI/bge-small-en-v1.5` and `ocr_language: "eng"` target English text; Hindi/multilingual queries need a different embedding model and Tesseract language pack.
8. **No handwriting or complex diagram guarantees:** Per synopsis Section 8, Tesseract OCR degrades on cursive handwriting, skewed photos, heavy noise, and charts/diagrams.
9. **Legacy `.doc` conversion limits:** LibreOffice headless handles standard `.doc` prose well, but macros, embedded objects, or complex layouts may lose formatting.
10. **Audio transcription accuracy & diarization:** `faster-whisper` (`base`, `int8`, CPU) can mishear technical jargon, strong accents, or noisy recordings, and does not perform speaker diarization.
11. **No real benchmark metrics yet:** `eval/questions.jsonl` contains only clearly marked `[EXAMPLE - REPLACE]` template rows; no fabricated P@K, Recall@K, or MRR numbers are claimed.
12. **`docs/synopsis.docx` not stored in repo yet:** Copy the `.docx` file into `docs/synopsis.docx` so it stays versioned alongside the code.

## Scope Out-of-Scope Boundaries
Model training from scratch, video processing/summarization, real-time speech-to-speech, cloud multi-user deployment, handwriting guarantees, and full visual diagram understanding remain out of scope per synopsis Section 8.
