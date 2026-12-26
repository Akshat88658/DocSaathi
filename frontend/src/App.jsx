import { useCallback, useEffect, useRef, useState } from "react";
import {
  askQuestion,
  deleteFile,
  getHealth,
  getJobStatus,
  listFiles,
  uploadFilesWithProgress,
  verifyPassword
} from "./api.js";

function SourceSection({ title, items }) {
  if (!items || items.length === 0) return null;
  return (
    <details className="source-box">
      <summary>
        {title} ({items.length})
      </summary>
      {items.map((src) => (
        <div className="source-card" key={`${src.num}-${src.file_name}-${src.location}`}>
          <div className="source-head">
            [{src.num}] {src.file_name} — {src.location} ({src.retriever}: {src.score.toFixed(3)})
          </div>
          <pre className="source-text">{src.text}</pre>
        </div>
      ))}
    </details>
  );
}

export default function App() {
  const [password, setPassword] = useState("");
  const [passwordInput, setPasswordInput] = useState("");
  const [authRequired, setAuthRequired] = useState(false);
  const [authenticated, setAuthenticated] = useState(false);
  const [authError, setAuthError] = useState("");

  const [health, setHealth] = useState(null);
  const [files, setFiles] = useState([]);
  const [globalError, setGlobalError] = useState("");

  const [selectedFiles, setSelectedFiles] = useState([]);
  const [uploadPct, setUploadPct] = useState(0);
  const [activeJob, setActiveJob] = useState(null);
  const [jobResults, setJobResults] = useState([]);
  const [uploading, setUploading] = useState(false);
  const fileInputRef = useRef(null);

  const [mode, setMode] = useState("semantic");
  const [topK, setTopK] = useState(5);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);

  const refreshState = useCallback(async (pwd = password) => {
    try {
      const h = await getHealth(pwd);
      setHealth(h);
      setAuthRequired(Boolean(h.auth_required));
      setAuthenticated(Boolean(h.authenticated));
      setGlobalError("");
      if (h.authenticated) {
        const f = await listFiles(pwd);
        setFiles(f.files || []);
      }
    } catch (err) {
      setGlobalError(err.message || "Could not reach backend API.");
    }
  }, [password]);

  useEffect(() => {
    refreshState("");
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Poll active background indexing job until completed/failed.
  useEffect(() => {
    if (!activeJob || activeJob.status === "completed" || activeJob.status === "failed") {
      return undefined;
    }
    const timer = setInterval(async () => {
      try {
        const updated = await getJobStatus(activeJob.job_id, password);
        setActiveJob(updated);
        if (updated.status === "completed" || updated.status === "failed") {
          setJobResults(updated.results || []);
          setUploading(false);
          setSelectedFiles([]);
          if (fileInputRef.current) fileInputRef.current.value = "";
          refreshState(password);
        }
      } catch (err) {
        setGlobalError(err.message);
        setUploading(false);
        clearInterval(timer);
      }
    }, 600);
    return () => clearInterval(timer);
  }, [activeJob, password, refreshState]);

  async function handleLogin(evt) {
    evt.preventDefault();
    setAuthError("");
    try {
      await verifyPassword(passwordInput);
      setPassword(passwordInput);
      setAuthenticated(true);
      await refreshState(passwordInput);
    } catch (err) {
      setAuthError(err.message || "Invalid password.");
    }
  }

  async function handleUpload() {
    if (!selectedFiles.length) return;
    setGlobalError("");
    setJobResults([]);
    setUploadPct(0);
    setUploading(true);
    try {
      const queued = await uploadFilesWithProgress(
        selectedFiles,
        password,
        (pct) => setUploadPct(pct)
      );
      setActiveJob({
        job_id: queued.job_id,
        status: queued.status,
        total: queued.total,
        completed: 0,
        current_file: queued.files[0] || null
      });
    } catch (err) {
      setGlobalError(err.message);
      setUploading(false);
    }
  }

  async function handleDelete(fileHash, fileName) {
    setGlobalError("");
    try {
      await deleteFile(fileHash, password);
      setJobResults([
        { file_name: fileName, status: "skipped_duplicate", message: "Removed from index." }
      ]);
      await refreshState(password);
    } catch (err) {
      setGlobalError(err.message);
    }
  }

  async function handleAsk(evt) {
    evt.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || asking) return;
    setGlobalError("");
    setQuestion("");
    setMessages((prev) => [...prev, { role: "user", content: trimmed }]);
    setAsking(true);
    try {
      const res = await askQuestion(trimmed, mode, topK, password);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.answer,
          citation_status: res.citation_status,
          citations: res.citations || [],
          retrieved_context: res.retrieved_context || [],
          model_name: res.model_name,
          mode: res.mode,
          latency_seconds: res.latency_seconds
        }
      ]);
    } catch (err) {
      const raw = err?.message || "Failed to generate answer.";
      const friendly = /NetworkError|Failed to fetch/i.test(raw)
        ? "Connection dropped or timed out while generating on CPU. Try Top-K 3–4, or wait a moment if Ollama is still finishing the previous request."
        : raw;
      setMessages((prev) => [...prev, { role: "error", content: friendly }]);
    } finally {
      setAsking(false);
    }
  }

  if (authRequired && !authenticated) {
    return (
      <div className="auth-screen">
        <form className="auth-card" onSubmit={handleLogin}>
          <h1>Offline Multimodal RAG</h1>
          <p>LAN mode is enabled. Enter the password configured by the host.</p>
          <input
            type="password"
            placeholder="Access password"
            value={passwordInput}
            onChange={(e) => setPasswordInput(e.target.value)}
            autoFocus
          />
          {authError && <div className="status-row status-err">{authError}</div>}
          <button className="btn btn-primary btn-full" type="submit">
            Unlock
          </button>
        </form>
      </div>
    );
  }

  const acceptAttr = health?.supported_extensions
    ? health.supported_extensions.map((e) => `.${e}`).join(",")
    : ".pdf,.docx,.doc,.png,.jpg,.jpeg,.wav,.mp3";

  const readiness = health?.readiness;
  const indexingPct =
    activeJob && activeJob.total > 0
      ? Math.round((activeJob.completed / activeJob.total) * 100)
      : uploadPct;

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <h1>Offline Multimodal RAG</h1>
          <p>
            {health?.project_id || "PCSE28-005"} · Local Offline Mode
          </p>
        </div>

        <section className="panel">
          <h2>System Status</h2>
          {readiness ? (
            <>
              <div className={`status-row ${readiness.embedding_ready ? "status-ok" : "status-err"}`}>
                Embeddings: {readiness.embedding_message}
              </div>
              <div className={`status-row ${readiness.whisper_ready ? "status-ok" : "status-warn"}`}>
                Audio: {readiness.whisper_message}
              </div>
              <div className={`status-row ${readiness.ollama_ready ? "status-ok" : "status-err"}`}>
                LLM: {readiness.ollama_message}
              </div>
            </>
          ) : (
            <div className="status-row status-info">Checking local services...</div>
          )}
          <button
            className="btn btn-full"
            style={{ marginTop: 8 }}
            type="button"
            onClick={() => refreshState(password)}
          >
            Refresh Status
          </button>
        </section>

        <section className="panel">
          <h2>Upload Files</h2>
          <input
            ref={fileInputRef}
            className="file-input"
            type="file"
            multiple
            accept={acceptAttr}
            disabled={uploading}
            onChange={(e) => setSelectedFiles(Array.from(e.target.files || []))}
          />
          <button
            className="btn btn-primary btn-full"
            type="button"
            disabled={!selectedFiles.length || uploading}
            onClick={handleUpload}
          >
            {uploading ? "Indexing..." : `Upload & Index (${selectedFiles.length})`}
          </button>
          {(uploading || (activeJob && activeJob.status === "running")) && (
            <div className="progress-wrap">
              <div className="progress-bar">
                <div className="progress-fill" style={{ width: `${indexingPct}%` }} />
              </div>
              <div className="progress-label">
                {activeJob
                  ? `${activeJob.completed}/${activeJob.total} complete${
                      activeJob.current_file ? ` — ${activeJob.current_file}` : ""
                    }`
                  : `Uploading ${uploadPct}%...`}
              </div>
            </div>
          )}
          {jobResults.map((r, i) => (
            <div
              key={`${r.file_name}-${i}`}
              className={`status-row ${
                r.status === "indexed"
                  ? "status-ok"
                  : r.status === "skipped_duplicate"
                  ? "status-info"
                  : r.status === "empty"
                  ? "status-warn"
                  : "status-err"
              }`}
              style={{ marginTop: 6 }}
            >
              <strong>{r.file_name}</strong>: {r.message}
            </div>
          ))}
        </section>

        <section className="panel">
          <h2>Retrieval Settings</h2>
          <div className="controls-row">
            <label htmlFor="retriever-select">Mode</label>
            <select
              id="retriever-select"
              value={mode}
              onChange={(e) => setMode(e.target.value)}
            >
              <option value="semantic">Semantic (ChromaDB)</option>
              <option value="hybrid">Hybrid (Dense + BM25)</option>
              <option value="bm25">Keyword (BM25)</option>
            </select>
          </div>
          <div className="controls-row" style={{ marginBottom: 0 }}>
            <label htmlFor="topk-input">Top-K</label>
            <input
              id="topk-input"
              type="number"
              min={1}
              max={10}
              value={topK}
              onChange={(e) =>
                setTopK(Math.max(1, Math.min(10, Number(e.target.value) || 5)))
              }
            />
          </div>
          {topK > 5 && (
            <div className="status-row status-warn" style={{ marginTop: 8 }}>
              On CPU, Top-K &gt; 5 is slower; extra chunks that exceed{" "}
              <code>num_ctx</code> are trimmed automatically.
            </div>
          )}
        </section>

        <section className="panel">
          <h2>Indexed Files ({files.length})</h2>
          {files.length === 0 ? (
            <div className="progress-label">No files indexed yet.</div>
          ) : (
            <div className="file-list">
              {files.map((f) => (
                <div className="file-item" key={f.file_hash}>
                  <div>
                    <div className="file-name">{f.file_name}</div>
                    <div className="file-meta">
                      {f.file_type.toUpperCase()} · {f.chunk_count} chunk(s) · {f.file_hash.slice(0, 8)}
                    </div>
                  </div>
                  <button
                    className="btn btn-danger"
                    type="button"
                    disabled={uploading || asking}
                    onClick={() => handleDelete(f.file_hash, f.file_name)}
                  >
                    Del
                  </button>
                </div>
              ))}
            </div>
          )}
        </section>
      </aside>

      <main className="main">
        <header className="header">
          <div>
            <h2>Chat with Your Local Files</h2>
            <span>
              Grounded answers from indexed PDF, DOCX, DOC, images, and audio · Model:{" "}
              {health?.model_name || "..."}
            </span>
          </div>
          <button
            className="btn"
            type="button"
            onClick={() => setMessages([])}
            disabled={messages.length === 0}
          >
            Clear Chat
          </button>
        </header>

        {globalError && (
          <div className="status-row status-err" style={{ margin: "12px 20px 0" }}>
            {globalError}
          </div>
        )}

        <div className="messages">
          {messages.length === 0 ? (
            <div className="empty-state">
              Upload one or more documents on the left, then ask a question here.
              Answers cite only referenced <code>[n]</code> sources and refuse when context is weak.
            </div>
          ) : (
            messages.map((m, idx) => (
              <div
                key={idx}
                className={`msg ${
                  m.role === "user"
                    ? "msg-user"
                    : m.role === "error"
                    ? "msg-error"
                    : "msg-assistant"
                }`}
              >
                <div className="msg-role">{m.role}</div>
                <div className="msg-body">{m.content}</div>
                {m.role === "assistant" && (
                  <>
                    {m.citation_status === "uncited" && (
                      <div className="uncited-banner">
                        <strong>Uncited:</strong> This answer has no [n] source tags.
                      </div>
                    )}
                    {m.citation_status === "cited" && (
                      <SourceSection title="Citations" items={m.citations} />
                    )}
                    {m.citation_status !== "refusal" && (
                      <SourceSection
                        title="Retrieved context"
                        items={m.retrieved_context}
                      />
                    )}
                    <div className="msg-footer">
                      <span className={`badge badge-${m.citation_status}`}>
                        {m.citation_status}
                      </span>
                      <span>{m.latency_seconds.toFixed(2)}s</span>
                      <span>{m.model_name}</span>
                      <span>{m.mode}</span>
                    </div>
                  </>
                )}
              </div>
            ))
          )}
          {asking && (
            <div className="msg msg-assistant">
              <div className="msg-role">assistant</div>
              <div className="msg-body">Searching local index and generating answer...</div>
            </div>
          )}
        </div>

        <form className="composer" onSubmit={handleAsk}>
          <input
            type="text"
            placeholder="Ask a question about your uploaded files..."
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            disabled={asking}
          />
          <button
            className="btn btn-primary"
            type="submit"
            disabled={asking || !question.trim()}
          >
            {asking ? "Thinking..." : "Ask"}
          </button>
        </form>
      </main>
    </div>
  );
}
