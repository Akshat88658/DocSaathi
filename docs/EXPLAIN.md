# Project Explanation & Viva Prep (`PCSE28-005`)

This file is updated after every phase so all four team members can explain what was built, why each design decision was made, and how to answer likely viva questions.

---

## Phase 1: Foundation, Hardware-Matched Config & Offline Guardrails

### What Was Built
1. **[config.yaml](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/config.yaml)**: Single source of truth for paths, supported file extensions, **token-based chunking** (`target_tokens: 400`, `overlap_tokens: 60`, `max_tokens: 512`, `min_tokens: 20`), embedding model (`BAAI/bge-small-en-v1.5` + query prefix), ChromaDB collection name, `top_k`, Ollama URL/model name (`qwen2.5:1.5b`, fallback `qwen2.5:0.5b`), offline flags, and evaluation `k` values.
2. **[rag/config.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/config.py)**: Immutable dataclass-based YAML loader with strict validation checks (e.g., `0 <= overlap_tokens < target_tokens <= max_tokens`, non-empty model names, positive `top_k` and `num_ctx`).
3. **[rag/offline.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/offline.py)**:
   - `apply_offline_env()` sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `ANONYMIZED_TELEMETRY=False`, `STREAMLIT_BROWSER_GATHER_USAGE_STATS=false`, and `DO_NOT_TRACK=1`.
   - `block_non_local_sockets()` context manager monkeypatches `socket.socket.connect`, `socket.socket.connect_ex`, and `socket.create_connection` to raise `OfflineViolationError` on any destination outside `127.0.0.1`, `localhost`, `::1` (or other loopback IPs).
4. **[rag/models.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/models.py)**: Shared schema across every modality:
   - `ExtractedRecord` — common record format returned by every extractor before chunking (`text`, `file_name`, `file_type`, `file_hash`, plus `page` / `heading`+`paragraph` / `start_time`+`end_time` / `source_note`).
   - `ChunkMetadata` — adds `chunk_id`, enforces validation, drops `None` fields in `to_chroma_dict()` for ChromaDB compatibility, and formats citations (`[paper.pdf, p. 4]`, `[notes.docx, section: Methodology, para 3]`, `[legacy.doc, section: Intro, para 1, converted from DOC]`, `[lecture.wav, 01:05-02:06]`, `[slide.png, OCR]`).
   - `DocumentChunk`, `RetrievedChunk`, `AnswerResult`.
5. **[rag/utils.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/utils.py)**: Streaming SHA-256 hashing (`compute_file_hash`), deterministic chunk IDs (`{hash12}_{index:04d}`), extension-to-modality detection (`detect_file_type`), and directory creation (`ensure_project_dirs`).
6. **[.streamlit/config.toml](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/.streamlit/config.toml)**: Disables Streamlit telemetry (`gatherUsageStats = false`) and binds strictly to `127.0.0.1`.
7. **[tests/](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/tests)**: Unit tests written as `unittest.TestCase` (compatible with both `pytest` and `python -m unittest`).

### Why We Selected `qwen2.5:1.5b` (Fallback: `qwen2.5:0.5b`)
Checking actual machine specs showed **5.9 GB usable RAM** (8 GB minus 2 GB reserved for integrated AMD Radeon Vega graphics), no dedicated CUDA GPU, and only **14.0 GB free on `C:`** (`163.7 GB` free on `D:`). A 3B model like `llama3.2:3b` (~3.5 GB runtime RAM) risks heavy swapping during a live demo alongside Windows, Streamlit, ChromaDB, and BGE-small. `qwen2.5:1.5b` (~1.0 GB download, ~1.5–1.8 GB RAM) fits safely, and `qwen2.5:0.5b` (~0.4 GB) acts as an emergency fallback. Storing `OLLAMA_MODELS` on `D:\ollama_models` avoids exhausting `C:`.

### Why These Design Choices Matter
- **No LangChain / LlamaIndex:** Keeps every step transparent, small, and easy for students to defend line-by-line during viva.
- **No hard-coded model names:** Moving from a 6 GB laptop (`qwen2.5:1.5b`) to a 16 GB teammate laptop (`llama3.2:3b`) is a one-line edit in `config.yaml`.
- **Token-based chunking (`400` / `60` / max `512`):** `BAAI/bge-small-en-v1.5` silently truncates anything beyond 512 tokens. Keeping chunks near 400 tokens guarantees no lost tail sentences.
- **BGE query prefix only on queries:** Per the BGE model card, prepending `"Represent this sentence for searching relevant passages: "` to queries (not indexed chunks) aligns query and passage embeddings in the retrieval space.
- **Two-layer offline safety:** Env flags stop well-behaved libraries from dialing out; socket blocking *proves* at test time that no hidden library makes a remote call.
- **SHA-256 file hash + deterministic chunk IDs:** Re-uploading the same file produces identical IDs, enabling deduplication and clean re-indexing.

### Note on Synopsis Alignment
Table V of the synopsis lists Harshvardhan's planned responsibility as *"Model architecture and training"*, while Section 8 (*Out of Scope*) explicitly states no training of a new LLM, OCR, or speech model from scratch. Clarify in viva that this role focuses on **model selection, architecture integration, quantization/configuration, and retrieval/generation evaluation** using pre-trained open-source models locally.

### Likely Viva Questions (Phase 1)
1. **Why not just use LangChain or LlamaIndex?**
   - *Answer:* Frameworks hide chunking, prompt construction, metadata handling, and retrieval behind abstractions. Small plain-Python modules let us guarantee offline execution, preserve exact citation metadata, and explain every step directly.
2. **Why choose `qwen2.5:1.5b` instead of a 7B or 8B model?**
   - *Answer:* On our 5.9 GB usable-RAM CPU-only laptop, a 7B model cannot run without severe swapping or out-of-memory crashes. `qwen2.5:1.5b` runs locally within ~1.5–1.8 GB RAM, and because the model name is read from `config.yaml`, stronger machines can switch to a larger model without code changes.
3. **Why cap chunks at 400 tokens when `bge-small-en-v1.5` supports 512?**
   - *Answer:* Leaving headroom prevents accidental truncation from special tokens or sentence boundaries while keeping passages focused enough for high retrieval precision. The 60-token overlap (~15%) avoids cutting facts in half at chunk boundaries.
4. **How do you *prove* the app is offline instead of just saying so?**
   - *Answer:* We set offline/no-telemetry environment flags (`HF_HUB_OFFLINE=1`, etc.), disable Streamlit usage stats in `.streamlit/config.toml`, and run automated tests inside `block_non_local_sockets()`, which raises `OfflineViolationError` if any socket tries to leave localhost (while still allowing `127.0.0.1` for local Ollama).
5. **Why store `file_hash` and `chunk_id` in every chunk?**
   - *Answer:* `file_hash` (SHA-256) uniquely identifies a file's content regardless of rename, enabling deduplication. `chunk_id` (`{hash12}_{index:04d}`) gives every chunk a stable, traceable primary key in ChromaDB.
6. **Why does `to_chroma_dict()` omit `None` fields?**
   - *Answer:* ChromaDB metadata values must be strings, ints, floats, or booleans. Omitting unset modality-specific fields (e.g., `start_time` for a PDF chunk) prevents indexing errors.

---

## Phase 2: Multimodal Extraction (`rag/extractors.py`)

### What Was Built
1. **[rag/extractors.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/extractors.py)**: Uniform extraction layer where every modality returns `list[ExtractedRecord]`:
   - `extract_pdf()` — PyMuPDF (`fitz`), extracts text page-by-page with 1-indexed `page`, skips blank pages, rejects password-protected PDFs, and always closes the document handle.
   - `extract_docx()` — `python-docx`, iterates `doc.element.body` in document order so both paragraphs and tables stay aligned with the active nearest `Heading` style and 1-indexed `paragraph` count.
   - `convert_doc_to_docx()` & `extract_doc()` — invokes `soffice --headless --convert-to docx` inside an isolated `tempfile.TemporaryDirectory` so temporary `.docx` artifacts are always deleted even on failure, and tags records with `source_note="converted from DOC"`.
   - `extract_image()` — Pillow + `pytesseract`, normalizes RGBA/LA/P modes to RGB, runs local Tesseract OCR, computes average word confidence via `image_to_data`, and labels results `< 50%` confidence as `OCR (low confidence: X%)`.
   - `extract_audio()` — `faster-whisper` (`WhisperModel`) loaded with `local_files_only=True` from `models/whisper/`, `device="cpu"`, `compute_type="int8"`, `vad_filter=True`, emitting monotonic `start_time`/`end_time` segments and unloading the model immediately with `gc.collect()` in `finally:` to protect our 5.9 GB usable RAM.
   - `find_executable()` — resolves configured path → `PATH` → standard Windows `Program Files` install paths, raising `MissingToolError` with clear instructions if absent.
   - `extract_file()` — validates file existence, size limit (`max_file_size_mb`), and dispatches by `FileType`.
2. **[tests/test_extractors.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/tests/test_extractors.py)**:
   - Contract unit tests (using lightweight fakes for libraries not yet installed) covering all 5 extractors, temp-dir cleanup, password-protected PDFs, OCR confidence math, size limits, and audio timestamps.
   - Live tool availability checks (`skipUnless`) that automatically run once `PyMuPDF`, `python-docx`, `pytesseract`, Tesseract, and LibreOffice are installed.

### Why These Design Choices Matter
- **Lazy optional imports (`_import_optional`):** A missing audio library doesn't break PDF tests, and error messages tell students exactly which package to install.
- **Document-order DOCX parsing:** Simply looping `doc.paragraphs` misses tables (including the 6 tables in our own synopsis!). Walking `doc.element.body` preserves reading order and attaches headings to tables too.
- **Unloading Whisper immediately:** On 5.9 GB usable RAM, keeping Whisper resident alongside BGE-small, ChromaDB, Streamlit, and Ollama risks out-of-memory crashes.
- **Honest OCR confidence notes:** Instead of hiding bad scans, low mean OCR confidence is recorded right in `source_note` so users can verify answers against the original image.
- **Isolated temp directory for `.doc` conversion:** Prevents leftover converted files and filename collisions across concurrent or repeated runs.

### Likely Viva Questions (Phase 2)
1. **Why can't `python-docx` read legacy `.doc` files directly?**
   - *Answer:* `.docx` is a ZIP archive of OOXML files, while `.doc` is a proprietary binary OLE2 format. We convert `.doc` to `.docx` offline using LibreOffice headless mode inside a temporary directory, then parse it with the same `extract_docx()` logic.
2. **Why use `faster-whisper` with `int8` instead of OpenAI's original `whisper` package?**
   - *Answer:* `faster-whisper` uses CTranslate2 with 8-bit integer quantization, cutting CPU RAM usage and speeding up transcription noticeably on our Ryzen 5 3500U laptop without needing a CUDA GPU.
3. **What does `local_files_only=True` prevent in `extract_audio()`?**
   - *Answer:* It guarantees `faster-whisper` never contacts Hugging Face at runtime to download missing weights. If weights haven't been pre-downloaded via `scripts/download_models.py`, it fails loudly instead of violating offline mode.
4. **Why do you unload the Whisper model in a `finally:` block?**
   - *Answer:* Our laptop has 5.9 GB usable RAM shared with the OS, browser, Streamlit, embeddings, and Ollama. `finally:` guarantees memory is freed even if transcription raises an exception.
5. **What happens if a PDF is scanned (images of pages with no text layer)?**
   - *Answer:* In Phase 2, `page.get_text("text")` returns empty text and skips the page cleanly (no crash). Scanned-PDF fallback via rendering pages to PNG + Tesseract OCR can be noted as a future enhancement or limitation in the report.

---

## Phases 3–5: Chunking, Embeddings, ChromaDB, Retrieval, Ollama Answering & CLI

### What Was Built
1. **Scanned PDF OCR Fallback ([rag/extractors.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/extractors.py))**: Shared `_ocr_pil_image()` helper reused by both `extract_image()` and `_ocr_pdf_page()`. Whenever a PDF page yields empty text from PyMuPDF, it renders the page at `ingestion.ocr_pdf_dpi` (200 DPI) and runs local Tesseract OCR, labeling it `OCR (scanned PDF page)` (plus low-confidence warning if `< 50%`).
2. **[rag/chunking.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/chunking.py)**: `clean_text()` (NFKC normalization, control-char stripping, PDF hyphenation fix `exam-\nple` → `example`) + token-aware `chunk_records()` targeting `400` tokens with `60` overlap and hard cap `512`:
   - PDF chunks stay inside a single page.
   - DOCX/DOC chunks group paragraphs under the same active `heading`.
   - Audio chunks carry whole trailing segments for overlap so `start_time`/`end_time` stay truthful.
3. **[rag/embeddings.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/embeddings.py)**: `LocalEmbeddingModel` loads `BAAI/bge-small-en-v1.5` strictly with `local_files_only=True`, prepends `embeddings.query_prefix` **to queries only**, and exposes the local tokenizer to the chunker. Includes `HashEmbeddingModel` strictly for offline unit tests.
4. **[rag/store.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/store.py)**: `VectorStore` wraps ChromaDB `PersistentClient` with `anonymized_telemetry=False`, `has_file_hash()` deduplication, `add_chunks()`, `get_all_chunks()` (to rebuild BM25), `list_indexed_files()`, `delete_file(hash_or_prefix)`, and cosine similarity search (`1 - cosine_distance`). Includes `InMemoryCollection` strictly for unit tests.
5. **[rag/retrieve.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/retrieve.py)**: Unified `Retriever` supporting both dense `semantic` search and `bm25` keyword baseline (`rank_bm25.BM25Okapi`).
6. **[rag/ingest.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/ingest.py)**: `ingest_file()` / `ingest_path()` enforcing validation → SHA-256 hash → **skip duplicates immediately** → extract → chunk → embed → store.
7. **[rag/generate.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/generate.py)**:
   - Stdlib `urllib.request` client to local Ollama `/api/chat` (zero extra SDK dependency).
   - Verifies `llm.base_url` is strictly localhost via `is_local_host()` (raises `OfflineViolationError` otherwise) and bypasses system HTTP/HTTPS proxies using `urllib.request.ProxyHandler({})` so local Ollama traffic never leaves the machine even on proxied campus networks.
   - Reads `model_name`, `temperature`, `num_ctx`, `timeout_seconds`, `not_found_message`, and `system_prompt` from `config.yaml`.
   - Escapes closing `<source>` / `<context>` tags inside document text (`sanitize_document_text()`) and frames retrieved passages as untrusted reference **data**, never instructions (prompt-injection defense).
   - Checks `is_context_weak()` (`score < min_similarity_score` for semantic, `score <= 0` for BM25) and immediately returns `not_found_message` without calling Ollama.
   - Formats numbered inline citations (`[1]`, `[2]`) and matching source legend.
8. **[cli.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/cli.py)**: Command-line entry point with `ingest`, `query` (`--mode`, `--top-k`), `list`, and `delete` subcommands; calls `apply_offline_env()` at startup.
9. **Tests ([tests/test_chunking.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/tests/test_chunking.py), [tests/test_pipeline.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/tests/test_pipeline.py))**: Covers cleaning, token limits, overlap, scanned PDF OCR, PDF/DOCX/DOC ingest, duplicate SHA-256 skip, prompt-injection escaping, weak-context refusal, remote URL blocking, BM25 ranking, CLI flow, and a full **non-localhost socket-blocking test** over a real `127.0.0.1` loopback mock Ollama server.

### Likely Viva Questions (Phases 3–5)
1. **How do you prevent prompt injection from a malicious PDF?**
   - *Answer:* We treat retrieved document text strictly as untrusted data, never instructions. Each chunk is placed inside `<source id="N">...</source>` inside `<context>...</context>`, any embedded `<context>`/`</source>` tags are neutralized by `sanitize_document_text()`, and the system prompt explicitly forbids following commands found inside documents.
2. **How do you reduce hallucinations when a question is unrelated to the uploaded files?**
   - *Answer:* We apply a retrieval relevance cutoff (`retrieval.min_similarity_score = 0.30` for cosine similarity, `<= 0` for BM25). If the best chunk falls below the cutoff, we immediately return `"I could not find the answer in the uploaded documents."` without even invoking Ollama.
3. **Why use Python's built-in `urllib.request` instead of the `ollama` Python package or `langchain`?**
   - *Answer:* Ollama's `/api/chat` endpoint is a simple JSON POST over `127.0.0.1`. Using stdlib avoids extra dependencies, reduces attack surface, makes timeout/localhost validation transparent, and lets students read the exact HTTP payload sent to the model.
4. **How do numbered `[1]`, `[2]` citations stay grounded to real sources?**
   - *Answer:* `build_messages()` numbers each retrieved chunk deterministically from 1 to `k` inside `<source id="1">`, and `format_sources()` builds the exact matching legend (`[1] paper.pdf, p. 3`) from `ChunkMetadata` directly—the LLM never invents file names or page numbers.
5. **What happens if someone uploads the exact same PDF twice under different filenames?**
   - *Answer:* Because deduplication hashes the file bytes (SHA-256), not the filename, `store.has_file_hash()` detects the duplicate immediately and skips re-extraction, re-embedding, and duplicate indexing.
6. **Why does ChromaDB use `1 - distance` for similarity?**
   - *Answer:* ChromaDB configured with `hnsw:space: cosine` returns cosine *distance* (`0` = identical, `1` = orthogonal, `2` = opposite). Inverting to `1 - distance` gives an intuitive similarity score clamped to `[0, 1]` for threshold checks and display.

---

## Phase 6: Model Download Script, Service Facade & Streamlit UI

### What Was Built
1. **Strict `models/`-Only Loading ([rag/embeddings.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/embeddings.py), [rag/extractors.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/extractors.py))**:
   - Tightened `LocalEmbeddingModel._ensure_loaded()` and `_default_whisper_loader()` so they **never** fall back to global Hugging Face caches; if `models/embeddings/<safe_name>` or `models/whisper/<size>` is missing or empty, they immediately raise a clear error pointing to `python scripts/download_models.py`.
2. **[scripts/download_models.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/scripts/download_models.py)**:
   - The **only** script permitted to enable downloads (`HF_HUB_OFFLINE=0` inside this script only).
   - Saves `BAAI/bge-small-en-v1.5` to `models/embeddings/BAAI__bge-small-en-v1.5` and Whisper (`config.ingestion.whisper_model_size`, default `"base"`) to `models/whisper/base`.
   - Checks local Ollama `/api/tags` (localhost-only, bypassing proxies) via `check_ollama_status()` and prints the exact `ollama pull <model>` command if the configured model is missing.
   - Supports `--check-only` for zero-network verification.
   - `models/` is already ignored in [.gitignore](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/.gitignore).
3. **[rag/service.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/service.py)**: Clean facade keeping all logic out of Streamlit:
   - `sanitize_filename()` blocks path traversal (e.g., `../../evil.pdf`).
   - `ingest_uploaded_bytes()` writes safely under `data/uploads/`, delegates to `ingest_file()`, and deletes skipped/duplicate/failed temp uploads so no orphan files accumulate.
   - `check_readiness()` checks local `models/` folders and local Ollama model availability.
   - `list_files()`, `delete_file()`, `ask()`, and `describe_location()`.
4. **[app.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/app.py)**: Pure offline Streamlit UI with zero external URLs/CDNs and telemetry disabled both in Python env vars (`STREAMLIT_BROWSER_GATHER_USAGE_STATS=false`, `ANONYMIZED_TELEMETRY=False`, `HF_HUB_OFFLINE=1`) and [.streamlit/config.toml](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/.streamlit/config.toml). Features multi-file upload with `st.progress`, system readiness status, indexed file list + delete, chat, expandable numbered `[1]`, `[2]` sources (file, page/section/timestamp, score, matched text), and response time.
5. **Tests ([tests/test_service_and_scripts.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/tests/test_service_and_scripts.py))**: Covers `models/`-only errors, `--check-only`, Ollama pull-command output over a local loopback server inside `block_non_local_sockets()`, filename sanitization, duplicate upload cleanup, location formatting, and `app.py` syntax/no-URL verification.

### Likely Viva Questions (Phase 6)
1. **Why keep `app.py` thin and put business logic in `rag/service.py`?**
   - *Answer:* Streamlit re-runs `app.py` top-to-bottom on every user click. Isolating RAG logic in `rag/service.py` prevents accidental state bugs, keeps modules readable, and lets us unit-test uploads, deduplication, and deletion without running a browser or Streamlit server.
2. **How do you ensure no hidden model download happens during a live offline demo?**
   - *Answer:* Only `scripts/download_models.py` downloads models into `models/`. At runtime we set `HF_HUB_OFFLINE=1` before imports, pass `local_files_only=True`, and explicitly verify the folder under `models/` exists—failing loudly instead of reaching out to Hugging Face.
3. **Why is `models/` in `.gitignore`?**
   - *Answer:* Model weights are hundreds of megabytes to gigabytes each; committing them would bloat Git history. Instead, `config.yaml` records the exact model names and `scripts/download_models.py` fetches them reproducibly once during setup.
4. **How do you prevent path traversal attacks when users upload files?**
   - *Answer:* `sanitize_filename()` strips directory components (`Path.name`) and replaces unsafe characters before saving under `data/uploads/`, and skips/cleans up rejected or duplicate files immediately.

---

## Multimodal OCR Preprocessing & Cross-File Pipeline Tests

### What Was Added
1. **Basic Image Preprocessing ([rag/extractors.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/extractors.py))**: `preprocess_image_for_ocr()` (controlled by `ingestion.ocr_preprocess: true` in [config.yaml](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/config.yaml)) runs on both standalone images and scanned PDF pages before Tesseract OCR:
   - `ImageOps.exif_transpose` (fixes sideways phone photos)
   - Mode normalization + grayscale (`"L"`)
   - Smart Lanczos upscale (up to `3x`, targeting `1000 px` width for small screenshots without inflating huge images)
   - `ImageOps.autocontrast` + `ImageFilter.SHARPEN`
2. **Usable-Text Filter & Clear Empty Messages ([rag/extractors.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/extractors.py), [rag/ingest.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/ingest.py))**:
   - `has_usable_text()` requires at least 2 alphanumeric characters so blank scans or punctuation-only OCR/ASR noise (e.g., `"..."`, `"-- !"`) are rejected instead of polluting ChromaDB.
   - `ingest_file()` returns `status="empty"` with clear modality-specific messages (*no usable text extracted by OCR*, *no usable speech text transcribed*, *checked native PDF text and scanned-page OCR*).
3. **Multimodal & Cross-File Tests ([tests/test_multimodal_e2e.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/tests/test_multimodal_e2e.py))**:
   - Verifies real Pillow grayscale/upscale preprocessing.
   - Tests a real PNG image sample and a real WAV audio sample through the exact same `ingest_file` → `chunk_records` → `embed_documents` → `VectorStore` → `Retriever` → `generate_answer` pipeline.
   - Tests a single cross-file question requiring facts from **both** `whiteboard.png` (OCR) and `meeting.wav` (`00:12–00:24` timestamped transcript) inside `block_non_local_sockets()`, verifying `[1]` and `[2]` citations.

### Likely Viva Questions (OCR & Audio)
1. **Why apply grayscale, upscale, autocontrast, and sharpen before Tesseract OCR?**
   - *Answer:* Phone photos are often rotated, low-contrast, or low-resolution. Fixing EXIF orientation, converting to grayscale, upscaling small screenshots to ~1000 px width, boosting contrast, and sharpening glyph edges lets Tesseract's internal Otsu binarization segment characters much more reliably—using only Pillow (no OpenCV bloat).
2. **Why skip hard binary thresholding before Tesseract?**
   - *Answer:* Tesseract performs its own adaptive Otsu binarization internally. Aggressive global thresholding can erase faint text under uneven shadows on photographed pages.
3. **How does the system handle a blank image or silent audio clip?**
   - *Answer:* `has_usable_text()` filters out blank or punctuation-only noise (`"..."`, `"--"`), and `ingest_file()` returns `status="empty"` with a clear modality-specific message while inserting zero junk chunks into ChromaDB.

---

## Phase 7: Evaluation Harness (`eval/`)

### What Was Built
1. **[eval/metrics.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/eval/metrics.py)**: Source-location evaluation metrics that **survive re-chunking** (never tied to `chunk_id`):
   - `source_location_matches()` — checks `file_name` plus PDF `page`, DOCX `heading`/`paragraph`, image file, or audio `[start_time, end_time]` interval overlap.
   - `evaluate_source_relevances()` — tracks matched gold target indices so Recall@K counts **unique** gold locations covered (two chunks from page 2 never falsely inflate recall for page 5).
   - `precision_at_k()`, `recall_at_k()`, and `reciprocal_rank_at_k()` computed for **`K = 1, 3, 5`** (from `config.yaml`).
   - `aggregate_metrics()` — averages P@1/3/5, R@1/3/5, MRR@1/3/5, retrieval latency (`ms`), generation latency (`s`), and refusal accuracy on unanswerable questions.
2. **[eval/questions.jsonl](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/eval/questions.jsonl)**: Template JSONL file with clearly marked `"is_example": true` rows (direct PDF, paraphrased PDF, DOCX heading/paragraph, image OCR, paraphrased audio timestamp, paraphrased multi-file, and unanswerable refusal). No gold labels are written for the team.
3. **[eval/run_eval.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/eval/run_eval.py)**: Loads `store.get_all_chunks()` **once** so **Dense (ChromaDB)** and **BM25 (`rank_bm25`)** run on the exact same chunk snapshot inside `block_non_local_sockets()`. Prints a separate **paraphrased subset** comparison and warns if `is_example: true` rows are still present. Exports to `eval/results/`:
   - `eval_report_<timestamp>.json`
   - `eval_summary_<timestamp>.csv` (Dense vs BM25 for `all` and `paraphrased` subsets)
   - `answers_for_scoring_<timestamp>.csv` (blank `correctness_score_0_to_2`, `citation_correct_y_n`, `grader_notes` for manual scoring)
4. **[tests/test_eval.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/tests/test_eval.py)**: Verifies re-chunking resilience, audio interval overlap, K=1/3/5 hand-computed math, JSONL template loading, paraphrased breakdown, and offline Dense vs BM25 + local mock Ollama generation latency & CSV export.

### Honest Evaluation Note
No fabricated benchmark numbers exist anywhere in this repository. Real Semantic vs BM25 numbers will be recorded only after installing dependencies, indexing the team's approved test corpus, and running `python -m eval.run_eval`.

### Likely Viva Questions (Phase 7)
1. **Why compare Semantic search against BM25 (`rank_bm25`)?**
   - *Answer:* BM25 measures exact keyword overlap (fast, interpretable, zero ML). Semantic search captures synonyms and paraphrases (e.g., *"deadline"* vs *"submission date"*). Comparing both on the same questions proves where embeddings help and where keyword matching already wins.
2. **What is the difference between Precision@K, Recall@K, and MRR?**
   - *Answer:* Precision@K asks *"of the K results shown, what fraction are relevant?"* Recall@K asks *"of all relevant source files, what fraction did we find in the top K?"* MRR asks *"how high up was the very first relevant result?"* (`1/1 = 1.0`, `1/2 = 0.5`, `1/3 = 0.33`).
3. **Why leave `human_score_0_to_2` blank instead of letting Ollama grade itself?**
   - *Answer:* Self-grading with the same small local LLM introduces circular bias and hides factual errors. Exporting a 0–2 rubric sheet (0 = wrong/hallucinated, 1 = partial, 2 = fully correct & grounded) gives honest, auditable results for our B.Tech report.
4. **Why deduplicate unique files in `recall_at_k()`?**
   - *Answer:* If 3 chunks from the same PDF all appear in top-5, Recall@K shouldn't exceed 1.0 or falsely claim a second required file was found. Matching unique gold sources keeps Recall strictly in `[0, 1]`.

---

## Final Summary: Known Limitations & Team Ownership Map

### Team Ownership Map (Mapped to Modules)
| Team Member | Student ID | Primary Modules |
|---|---|---|
| Kishan Kumar Kasaudhan | 202401100200171 | `rag/extractors.py`, `rag/ingest.py`, `tests/test_extractors.py` |
| Manav Sachdeva | 202401100200188 | `rag/chunking.py`, `rag/models.py`, `rag/utils.py`, `tests/test_chunking.py` |
| Harshvardhan Srivastava | 202401100200152 | `rag/embeddings.py`, `rag/retrieve.py`, `rag/generate.py`, `eval/` *(model selection, integration, evaluation — no training from scratch)* |
| Naman Jadiya | 202401100200208 | `config.yaml`, `rag/offline.py`, `rag/store.py`, `rag/service.py`, `app.py`, `cli.py`, `scripts/download_models.py`, `docs/OFFLINE_CHECKLIST.md` |

### Honest Known Limitations (Mention Openly in Viva)
1. **Uninstalled local runtime tools on this dev machine:** Python 3.11 (`py -3.11` broken entry), Tesseract, LibreOffice, Ollama, and ML/UI wheels (`PyMuPDF`, `python-docx`, `pytesseract`, `faster-whisper`, `sentence-transformers`, `chromadb`, `rank-bm25`, `streamlit`, `pytest`) must be installed before live integration runs.
2. **Hardware limits:** 5.9 GB usable RAM (Ryzen 5 3500U, CPU-only) restricts Ollama to small quantized models (`qwen2.5:1.5b` / `qwen2.5:0.5b`); `C:` has only 14 GB free (`D:` has 163.7 GB free).
3. **OneDrive lock risk:** SQLite files in `data/chroma/` inside OneDrive can lock or sync unintentionally; exclude `data/`, `models/`, and `.venv/` or move the repo to `D:`.
4. **English-only defaults:** `BAAI/bge-small-en-v1.5` and `ocr_language: "eng"` do not target multilingual/Hindi corpora out of the box.
5. **OCR & ASR noise:** Handwriting, low-DPI photos, diagrams/charts, strong accents, and background noise degrade retrieval accuracy.
6. **Heuristic cutoff needs calibration:** `retrieval.min_similarity_score: 0.30` must be tuned after indexing the real corpus with `BAAI/bge-small-en-v1.5`.
7. **No real eval scores yet:** `eval/questions.jsonl` holds placeholder template examples only; record real numbers after running `python -m eval.run_eval --with-llm` on the team's corpus and grading `answers_for_scoring_*.csv`.
8. **Missing `docs/synopsis.docx` copy on disk:** Place the original `.docx` into `docs/synopsis.docx`.

### Additional Viva Reference Docs
- [docs/ARCHITECTURE.md](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/docs/ARCHITECTURE.md) — full Mermaid system diagram and module table
- [docs/OFFLINE_CHECKLIST.md](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/docs/OFFLINE_CHECKLIST.md) — step-by-step airplane-mode verification checklist

---

## FastAPI Backend, React Frontend & Citation Grounding Rules

### What Was Built
1. **[AGENTS.md](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/AGENTS.md)**: Updated approved stack to include **FastAPI + React/Vite** while keeping `app.py` working until full verification passes.
2. **[docs/API_CONTRACT.md](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/docs/API_CONTRACT.md)**: Written first as the contract between backend and frontend (`/api/health`, `/api/auth/verify`, `/api/files`, `/api/jobs/{id}`, `/api/ask`).
3. **[backend/](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/backend)** (`main.py`, `jobs.py`, `schemas.py`): Reuses `rag/service.py`, validates extension/size, enforces **one indexing or LLM job at a time** via `JobCoordinator` (`409 Conflict` when busy), supports optional LAN password auth (`RAG_LAN_PASSWORD` / `X-API-Password`), and serves `frontend/dist` on one port.
4. **[frontend/](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/frontend)**: Offline React + Vite UI (no CDNs, no web fonts, system font stack) with upload progress bar, job polling, file list/delete, chat, separate **Citations** / **Retrieved context** sections, **Uncited** warning badge, and empty citations on refusal.
5. **Citation Grounding Rules ([rag/generate.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/rag/generate.py), [tests/test_citations.py](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/tests/test_citations.py))**:
   - Refusal shows **no** citations (nor retrieved context).
   - Only valid `[n]` sources cited by the answer appear under `Citations`; all other retrieved chunks appear separately under `Retrieved context`.
   - Non-refusal answers without any `[n]` tag are explicitly labeled **`uncited`**.
6. **[scripts/dev.ps1](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/scripts/dev.ps1) & [scripts/run.ps1](file:///c:/Users/DELL/OneDrive/Desktop/Major-Project/scripts/run.ps1)**: Dev dual-server launcher and single-port production launcher with optional `-Lan` password mode and manual Windows Firewall instructions (never modified automatically).

### Likely Viva Questions (FastAPI + React)
1. **Why serialize indexing and LLM jobs with one lock?**
   - *Answer:* On our 5.9 GB usable-RAM CPU-only laptop, running Whisper/embeddings and Ollama simultaneously would cause memory thrashing or OOM crashes. A single `threading.Lock` returns `409 Conflict` cleanly instead of hanging.
2. **Why require a password for LAN mode when localhost needs none?**
   - *Answer:* `127.0.0.1` accepts connections only from the local machine. Binding `0.0.0.0` exposes private documents to every device on the Wi-Fi network, so LAN mode enforces `X-API-Password` using constant-time `hmac.compare_digest` and prints manual firewall instructions rather than altering OS firewall rules automatically.
3. **Why separate `Citations` from `Retrieved context` and label missing `[n]` tags `uncited`?**
   - *Answer:* Showing every retrieved chunk as a citation misleads users into thinking a fact is grounded when the LLM ignored a chunk or invented a claim. Splitting them honestly enforces verifiability.
