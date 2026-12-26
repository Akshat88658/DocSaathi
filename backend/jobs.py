"""Single-job coordinator ensuring only one indexing or LLM job runs at a time.

Designed for CPU-only, low-RAM laptops (5.9 GB usable RAM): concurrent
embedding, Whisper transcription, or Ollama generation would thrash memory.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class JobRecord:
    """Mutable progress snapshot for one background indexing job."""

    job_id: str
    kind: str
    status: str  # "queued" | "running" | "completed" | "failed"
    total: int
    completed: int = 0
    current_file: str | None = None
    results: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "status": self.status,
            "total": self.total,
            "completed": self.completed,
            "current_file": self.current_file,
            "results": list(self.results),
            "error": self.error,
        }


class JobCoordinator:
    """Serializes heavy indexing, delete, and LLM query operations via one lock."""

    def __init__(self) -> None:
        self._cpu_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._active_job_label: str | None = None

    def is_busy(self) -> bool:
        """Return ``True`` if an indexing, delete, or model job currently holds the lock."""
        return self._cpu_lock.locked()

    def active_job(self) -> str | None:
        with self._state_lock:
            return self._active_job_label

    def try_acquire(self, label: str) -> bool:
        """Attempt to acquire the single CPU job lock without blocking."""
        acquired = self._cpu_lock.acquire(blocking=False)
        if acquired:
            with self._state_lock:
                self._active_job_label = label
        return acquired

    def release(self) -> None:
        with self._state_lock:
            self._active_job_label = None
        if self._cpu_lock.locked():
            self._cpu_lock.release()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._state_lock:
            rec = self._jobs.get(job_id)
            return rec.to_dict() if rec is not None else None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._state_lock:
            return [rec.to_dict() for rec in reversed(list(self._jobs.values()))]

    def start_ingest_job(
        self,
        items: list[tuple[str, bytes]],
        ingest_one: Callable[[str, bytes], dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Acquire the single job lock and process uploads sequentially in a thread.

        Returns ``None`` if another indexing or model job is already running.
        """
        job_id = uuid.uuid4().hex[:12]
        if not self.try_acquire(f"ingest:{job_id}"):
            return None

        record = JobRecord(
            job_id=job_id,
            kind="ingest",
            status="queued",
            total=len(items),
        )
        with self._state_lock:
            self._jobs[job_id] = record

        def _worker() -> None:
            try:
                with self._state_lock:
                    record.status = "running"
                for filename, payload in items:
                    with self._state_lock:
                        record.current_file = filename
                    try:
                        res = ingest_one(filename, payload)
                    except Exception as exc:
                        res = {
                            "file_name": filename,
                            "file_hash": None,
                            "status": "error",
                            "chunk_count": 0,
                            "message": str(exc),
                        }
                    with self._state_lock:
                        record.results.append(res)
                        record.completed += 1
                with self._state_lock:
                    record.current_file = None
                    record.status = "completed"
            except Exception as exc:
                with self._state_lock:
                    record.status = "failed"
                    record.error = str(exc)
                    record.current_file = None
            finally:
                self.release()

        thread = threading.Thread(target=_worker, name=f"rag-ingest-{job_id}", daemon=True)
        thread.start()
        return record.to_dict()
