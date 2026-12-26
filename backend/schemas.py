"""Pydantic API schemas matching docs/API_CONTRACT.md."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ReadinessPayload(BaseModel):
    embedding_ready: bool
    embedding_message: str
    whisper_ready: bool
    whisper_message: str
    ollama_ready: bool
    ollama_message: str


class HealthResponse(BaseModel):
    status: str = "ok"
    project_id: str | None = None
    auth_required: bool = False
    authenticated: bool = True
    busy: bool | None = None
    active_job: str | None = None
    supported_extensions: list[str] | None = None
    max_file_size_mb: int | None = None
    model_name: str | None = None
    readiness: ReadinessPayload | None = None


class AuthVerifyRequest(BaseModel):
    password: str


class AuthVerifyResponse(BaseModel):
    ok: bool


class FileItem(BaseModel):
    file_hash: str
    file_name: str
    file_type: str
    chunk_count: int


class FileListResponse(BaseModel):
    files: list[FileItem]


class DeleteFileResponse(BaseModel):
    deleted_chunks: int
    file_hash: str


class FileIngestResultItem(BaseModel):
    file_name: str
    file_hash: str | None = None
    status: str
    chunk_count: int = 0
    message: str = ""


class JobQueuedResponse(BaseModel):
    job_id: str
    status: str
    total: int
    files: list[str]


class JobStatusResponse(BaseModel):
    job_id: str
    kind: str
    status: Literal["queued", "running", "completed", "failed"]
    total: int
    completed: int
    current_file: str | None = None
    results: list[FileIngestResultItem] = Field(default_factory=list)
    error: str | None = None


class AskRequest(BaseModel):
    question: str
    mode: Literal["semantic", "bm25", "hybrid"] = "semantic"
    top_k: int | None = Field(default=None, ge=1, le=10)


class SourceEntry(BaseModel):
    num: int
    file_name: str
    file_type: str
    location: str
    retriever: str
    score: float
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    citation_status: Literal["cited", "uncited", "refusal"]
    is_refusal: bool
    citations: list[SourceEntry] = Field(default_factory=list)
    retrieved_context: list[SourceEntry] = Field(default_factory=list)
    model_name: str
    mode: str
    latency_seconds: float
