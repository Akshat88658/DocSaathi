# Manual Airplane-Mode Verification Checklist (`PCSE28-005`)

Use this printable checklist **before your viva / demo** to prove end-to-end offline operation on real hardware with zero internet access.

---

## A. One-Time Online Setup (Complete Before Turning Wi-Fi Off)
- [ ] **Disk check:** `OLLAMA_MODELS` points to `D:\ollama_models` (since `C:` has only ~14 GB free on this laptop; `D:` has ~164 GB free).
  ```powershell
  setx OLLAMA_MODELS "D:\ollama_models"
  ```
- [ ] **System tools installed & verified:**
  - [ ] `py -3.11 --version` (Python 3.11)
  - [ ] `tesseract --version` (Tesseract OCR)
  - [ ] `soffice --version` (LibreOffice headless)
  - [ ] `ollama --version` (Ollama)
- [ ] **Clean virtual environment ready:**
  ```powershell
  py -3.11 -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install PyYAML pytest PyMuPDF python-docx pytesseract faster-whisper sentence-transformers chromadb rank-bm25 streamlit
  # Pin exact installed versions into requirements.txt:
  pip freeze > requirements.lock.txt
  ```
- [ ] **Models downloaded locally into `models/` and Ollama:**
  - [ ] `ollama pull qwen2.5:1.5b` (primary for 5.9 GB usable RAM)
  - [ ] `ollama pull qwen2.5:0.5b` (optional smaller fallback)
  - [ ] `python scripts/download_models.py` (downloads `BAAI/bge-small-en-v1.5` and Whisper `base` into `models/`)
- [ ] **Offline readiness check passes before disconnecting:**
  - [ ] `python scripts/download_models.py --check-only` exits with code `0` (`[ok]` for Embeddings, Whisper, and Ollama).
- [ ] **Sample corpus ready locally** (1 PDF, 1 scanned PDF, 1 DOCX, 1 DOC, 1 PNG/JPG with readable text, 1 short WAV/MP3 speech clip, 1 blank PNG or silent WAV).

---

## B. Go Offline (Airplane Mode)
- [ ] Turn **ON Airplane Mode** in Windows (or disconnect Wi-Fi **and** unplug Ethernet).
- [ ] Confirm no internet access:
  ```powershell
  ping -n 1 8.8.8.8   # Expected: fails / unreachable
  ```
- [ ] Close browsers and heavy background apps (protects 5.9 GB usable RAM).
- [ ] Open Windows **Task Manager → Performance → Open Resource Monitor → Network** (keep visible to verify zero non-loopback connections during demo).

---

## C. Cold-Start Verification (Strict Offline)
- [ ] Start local Ollama: `ollama serve` (skip if already running as a Windows service).
- [ ] Run automated offline socket-blocking tests:
  ```powershell
  pytest tests/test_offline.py -v
  # Expected: all tests pass; remote sockets blocked; 127.0.0.1 allowed
  ```
- [ ] Launch Streamlit UI:
  ```powershell
  streamlit run app.py
  ```
- [ ] Verify browser opens **`http://127.0.0.1:8501`** (or `localhost:8501`) with **zero** failed CDN requests (check DevTools Network tab if desired).
- [ ] Confirm sidebar **System Status** shows green for **Embeddings**, **Audio (Whisper)**, and **LLM (Ollama)**.

---

## D. End-to-End Functional Checks (All 6 Synopsis Scenarios)
1. **PDF (native text):**
   - [ ] Upload a multi-page PDF → status shows `indexed` with chunk count.
   - [ ] Re-upload the exact same PDF (even renamed) → status shows `skipped_duplicate` (SHA-256 hash).
   - [ ] Ask a question answered on a specific page → answer includes `[1]` citation matching the correct **file name + Page N**.
2. **Scanned PDF (OCR fallback):**
   - [ ] Upload a scanned image-only PDF → extracts text via Tesseract OCR and labels source `OCR (scanned PDF page)`.
3. **DOCX & Legacy DOC:**
   - [ ] Upload a `.docx` file → citations show **Section heading + Paragraph number**.
   - [ ] Upload a `.doc` file → LibreOffice converts headlessly, indexes cleanly, labels `converted from DOC`, leaves no leftover files in `data/temp/`.
4. **Image (OCR + preprocessing):**
   - [ ] Upload a clear PNG/JPG photo of text → indexes with `OCR` label.
   - [ ] Upload a blank or solid-color image → reports clear `"No usable text could be extracted by OCR..."` warning (0 chunks added).
5. **Audio (Whisper + timestamps):**
   - [ ] Upload a short speech recording → transcribes offline, indexes with `MM:SS–MM:SS` timestamps.
   - [ ] Upload a silent clip → reports clear `"No usable speech text was transcribed..."` warning (0 chunks added).
   - [ ] Check Task Manager RAM stabilizes after transcription (Whisper unloads in `finally:`).
6. **Cross-file synthesis, grounding & security:**
   - [ ] Ask one question requiring facts from **two different file types** (e.g., PDF + audio or image + DOCX) → expandable `Sources` shows both files; answer cites `[1]` and `[2]`.
   - [ ] Ask an unrelated question (e.g., *"What is the weather in Tokyo today?"*) → refuses with `"I could not find the answer in the uploaded documents."`.
   - [ ] Switch Retriever toggle to **Keyword Baseline (BM25)** → returns keyword-ranked sources from the same indexed chunks.
   - [ ] Delete one file via sidebar **Del** button → confirmation persists after rerun and file disappears from index.
   - [ ] Run `python -m eval.run_eval --dataset eval/questions.jsonl --with-llm` (with your real gold labels) → completes with `offline_passed=True`.

---

## E. Sign-Off Record
| Check | Tester Name | Date | Result | Notes |
|---|---|---|---|---|
| Airplane mode + Resource Monitor check | | | ☐ Pass ☐ Fail | |
| All 6 synopsis scenarios | | | ☐ Pass ☐ Fail | |
| Live Ollama response time (`qwen2.5:1.5b`) | | | _____ s avg | |
| Missing-model / stopped-Ollama error check | | | ☐ Pass ☐ Fail | |
