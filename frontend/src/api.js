// Thin client matching docs/API_CONTRACT.md (relative URLs only, zero external hosts).

function buildHeaders(password, extra = {}) {
  const headers = { ...extra };
  if (password) {
    headers["X-API-Password"] = password;
  }
  return headers;
}

async function parseError(response) {
  try {
    const data = await response.json();
    if (data && data.detail) {
      return typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail);
    }
  } catch {
    // Fall back to HTTP status text.
  }
  return `Request failed (HTTP ${response.status})`;
}

export async function getHealth(password = "") {
  const res = await fetch("/api/health", {
    headers: buildHeaders(password)
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function verifyPassword(password) {
  const res = await fetch("/api/auth/verify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ password })
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function listFiles(password = "") {
  const res = await fetch("/api/files", {
    headers: buildHeaders(password)
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export function uploadFilesWithProgress(fileList, password = "", onUploadProgress) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    for (const file of fileList) {
      form.append("files", file);
    }
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/files");
    if (password) {
      xhr.setRequestHeader("X-API-Password", password);
    }
    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable && typeof onUploadProgress === "function") {
        onUploadProgress(Math.round((evt.loaded / evt.total) * 100));
      }
    };
    xhr.onload = () => {
      let body = null;
      try {
        body = JSON.parse(xhr.responseText || "{}");
      } catch {
        body = null;
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(body);
      } else {
        const msg = (body && body.detail) || `Upload failed (HTTP ${xhr.status})`;
        reject(new Error(msg));
      }
    };
    xhr.onerror = () => reject(new Error("Network error while uploading files."));
    xhr.send(form);
  });
}

export async function getJobStatus(jobId, password = "") {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, {
    headers: buildHeaders(password)
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteFile(fileHash, password = "") {
  const res = await fetch(`/api/files/${encodeURIComponent(fileHash)}`, {
    method: "DELETE",
    headers: buildHeaders(password)
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function askQuestion(question, mode = "semantic", topK = 5, password = "") {
  const res = await fetch("/api/ask", {
    method: "POST",
    headers: buildHeaders(password, { "Content-Type": "application/json" }),
    body: JSON.stringify({ question, mode, top_k: topK })
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}
