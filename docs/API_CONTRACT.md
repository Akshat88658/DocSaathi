# API Contract — Offline Multimodal RAG (`PCSE28-005`)

All endpoints are served under `/api` by FastAPI (`backend/main.py`) reusing `rag/service.py`.  
When LAN mode is enabled (`RAG_LAN_PASSWORD` is non-empty), every endpoint **except** `GET /api/health` (minimal response) and `POST /api/auth/verify` requires the header:

```http
X-API-Password: <password>
```

Missing or invalid password returns `401 Unauthorized` (`{"detail": "Invalid or missing API password."}`).

---

## 1. `GET /api/health`
Checks server health and local model readiness.
- **Auth:** Optional. When `auth_required` is `true` and the caller is unauthenticated, returns only `{ "status": "ok", "auth_required": true, "authenticated": false }` (does not leak internal paths or model details).
- **Authenticated / Localhost Response (`200 OK`):**
```json
{
  "status": "ok",
  "project_id": "PCSE28-005",
  "auth_required": false,
  "authenticated": true,
  "busy": false,
  "active_job": null,
  "supported_extensions": ["pdf", "docx", "doc", "png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp", "wav", "mp3", "m4a", "flac", "ogg"],
  "max_file_size_mb": 100,
  "model_name": "qwen2.5:1.5b",
  "readiness": {
    "embedding_ready": true,
    "embedding_message": "Ready (BAAI/bge-small-en-v1.5)",
    "whisper_ready": true,
    "whisper_message": "Ready (Whisper base)",
    "ollama_ready": true,
    "ollama_message": "Ready (qwen2.5:1.5b)"
  }
}
```

## 2. `POST /api/auth/verify`
Validates the LAN password before entering the UI.
- **Request (`application/json`):** `{ "password": "..." }`
- **Response (`200 OK`):** `{ "ok": true }`
- **Errors:** `401 Unauthorized` if password does not match.

## 3. `POST /api/files`
Uploads one or more files (`multipart/form-data`, field name **`files`**).
- **Validation (before queuing):**
  - Rejects empty upload (`400 Bad Request`).
  - Checks file extension against `config.yaml` (`400` if unsupported).
  - Checks file size against `ingestion.max_file_size_mb` (`413 Payload Too Large` if exceeded).
  - Sanitizes filename via `rag.service.sanitize_filename()` (blocks path traversal).
- **Single-job rule:** Queues one background indexing job; only one indexing or LLM job runs at a time. Returns `409 Conflict` if another job is already running.
- **Response (`202 Accepted`):**
```json
{
  "job_id": "ab12cd34ef56",
  "status": "queued",
  "total": 2,
  "files": ["notes.pdf", "lecture.wav"]
}
```

## 4. `GET /api/jobs/{job_id}` & `GET /api/jobs`
Reports indexing progress and per-file outcomes.
- **`GET /api/jobs/{job_id}` (`200 OK`, `404` if unknown):**
```json
{
  "job_id": "ab12cd34ef56",
  "kind": "ingest",
  "status": "running",
  "total": 2,
  "completed": 1,
  "current_file": "lecture.wav",
  "results": [
    {
      "file_name": "notes.pdf",
      "file_hash": "0123abcd...",
      "status": "indexed",
      "chunk_count": 4,
      "message": "Indexed 4 chunk(s)."
    }
  ],
  "error": null
}
```
- `status` values: `"queued" | "running" | "completed" | "failed"`.
- Per-file `results[].status` values: `"indexed" | "skipped_duplicate" | "skipped_unsupported" | "empty" | "error"`.

## 5. `GET /api/files`
Lists all indexed files stored in ChromaDB.
- **Response (`200 OK`):**
```json
{
  "files": [
    {
      "file_hash": "0123456789abcdef...",
      "file_name": "notes.pdf",
      "file_type": "pdf",
      "chunk_count": 4
    }
  ]
}
```

## 6. `DELETE /api/files/{file_hash}`
Deletes an indexed file by full SHA-256 hash or unique prefix.
- **Single-job rule:** Returns `409 Conflict` if an indexing or model job is currently running.
- **Response (`200 OK`):** `{ "deleted_chunks": 4, "file_hash": "0123456789abcdef" }`
- **Errors:** `404 Not Found` (no matching file), `400 Bad Request` (ambiguous prefix).

## 7. `POST /api/ask`
Answers a natural-language question using only locally indexed files.
- **Single-job rule:** Acquires the same single CPU job lock; returns `409 Conflict` (`{"detail": "Busy: another indexing or model job is currently running. Please retry shortly."}`) if locked.
- **Request (`application/json`):**
```json
{
  "question": "How many watts are the solar panels rated?",
  "mode": "semantic",
  "top_k": 5
}
```
  - `mode`: `"semantic"` (default) or `"bm25"`.
  - `top_k`: optional integer `1..10` (defaults to `config.yaml`).
- **Response (`200 OK`):**
```json
{
  "question": "How many watts are the solar panels rated?",
  "answer": "The solar panels are rated at 450 watts. [1]",
  "citation_status": "cited",
  "is_refusal": false,
  "citations": [
    {
      "num": 1,
      "file_name": "synthetic_sample.pdf",
      "file_type": "pdf",
      "location": "Page 1",
      "retriever": "semantic",
      "score": 0.742,
      "text": "..."
    }
  ],
  "retrieved_context": [
    {
      "num": 2,
      "file_name": "synthetic_sample.docx",
      "file_type": "docx",
      "location": "Section: Synthetic Sample Overview · Paragraph 1",
      "retriever": "semantic",
      "score": 0.518,
      "text": "..."
    }
  ],
  "model_name": "qwen2.5:1.5b",
  "mode": "semantic",
  "latency_seconds": 14.27
}
```
- **Citation rules:**
  - `citation_status === "refusal"` → `citations: []`, `retrieved_context: []`.
  - `citation_status === "uncited"` → `citations: []`, non-cited chunks in `retrieved_context`.
  - `citation_status === "cited"` → `citations` holds **only** chunks referenced by valid `[n]` tags; all other retrieved chunks appear in `retrieved_context`.
- **Errors:** `400 Bad Request` (empty question / invalid mode), `409 Conflict` (busy), `503 Service Unavailable` (missing local model or Ollama unreachable).

## Static Frontend Serving
When `frontend/dist/` exists:
- `/assets/*` serves bundled Vite assets locally (zero CDNs).
- Any non-`/api` GET path falls back to `frontend/dist/index.html` for React SPA routing.
