"""FastAPI backend wrapping ``rag/service.py`` (no duplicated RAG logic).

Run in development:
    uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

Run in production (serves built React app from ``frontend/dist`` on one port):
    .\\scripts\\run.ps1
"""

from __future__ import annotations

import hmac
import os
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.jobs import JobCoordinator
from backend.schemas import (
    AskRequest,
    AskResponse,
    AuthVerifyRequest,
    AuthVerifyResponse,
    DeleteFileResponse,
    FileItem,
    FileListResponse,
    HealthResponse,
    JobQueuedResponse,
    JobStatusResponse,
    ReadinessPayload,
    SourceEntry,
)
from rag.config import PROJECT_ROOT
from rag.generate import GenerationError
from rag.offline import OfflineViolationError, apply_offline_env
from rag.service import RAGService, describe_location, sanitize_filename

DEFAULT_FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


def _verify_password(candidate: str | None, expected: str) -> bool:
    if not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def _build_source_entry(idx: int, hit: Any) -> SourceEntry:
    meta = hit.chunk.metadata
    return SourceEntry(
        num=idx,
        file_name=meta.file_name,
        file_type=meta.file_type.value,
        location=describe_location(meta),
        retriever=hit.retriever,
        score=float(hit.score),
        text=hit.chunk.text,
    )


def create_app(
    *,
    service: RAGService | None = None,
    lan_password: str | None = None,
    frontend_dist: Path | None = None,
    coordinator: JobCoordinator | None = None,
) -> FastAPI:
    """Create the FastAPI application with optional test dependency injection."""
    rag_service = service if service is not None else RAGService.from_config()
    apply_offline_env(rag_service.config.offline)

    env_password = os.environ.get("RAG_LAN_PASSWORD", "").strip()
    required_password = (
        lan_password.strip() if lan_password is not None else env_password
    )
    jobs = coordinator if coordinator is not None else JobCoordinator()
    dist_dir = Path(frontend_dist) if frontend_dist is not None else DEFAULT_FRONTEND_DIST

    app = FastAPI(
        title="Offline Multimodal RAG API",
        version="1.0.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    # Allow local Vite dev server during development only (never wildcard origins).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Password"],
    )

    def require_auth(x_api_password: str | None = Header(default=None)) -> None:
        if not required_password:
            return
        if not _verify_password(x_api_password, required_password):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API password.",
            )

    @app.get("/api/health", response_model=HealthResponse)
    def health(x_api_password: str | None = Header(default=None)) -> HealthResponse:
        auth_required = bool(required_password)
        authenticated = (not auth_required) or _verify_password(
            x_api_password, required_password
        )
        if auth_required and not authenticated:
            return HealthResponse(
                status="ok",
                auth_required=True,
                authenticated=False,
            )

        readiness = rag_service.check_readiness()
        return HealthResponse(
            status="ok",
            project_id=rag_service.config.app.project_id,
            auth_required=auth_required,
            authenticated=True,
            busy=jobs.is_busy(),
            active_job=jobs.active_job(),
            supported_extensions=rag_service.supported_upload_extensions(),
            max_file_size_mb=rag_service.config.ingestion.max_file_size_mb,
            model_name=rag_service.config.llm.model_name,
            readiness=ReadinessPayload(
                embedding_ready=readiness.embedding_ready,
                embedding_message=readiness.embedding_message,
                whisper_ready=readiness.whisper_ready,
                whisper_message=readiness.whisper_message,
                ollama_ready=readiness.ollama_ready,
                ollama_message=readiness.ollama_message,
            ),
        )

    @app.post("/api/auth/verify", response_model=AuthVerifyResponse)
    def verify_auth(payload: AuthVerifyRequest) -> AuthVerifyResponse:
        if not required_password or _verify_password(payload.password, required_password):
            return AuthVerifyResponse(ok=True)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid password.",
        )

    @app.get("/api/files", response_model=FileListResponse, dependencies=[Depends(require_auth)])
    def list_files() -> FileListResponse:
        items = rag_service.list_files()
        return FileListResponse(
            files=[
                FileItem(
                    file_hash=f.file_hash,
                    file_name=f.file_name,
                    file_type=f.file_type,
                    chunk_count=f.chunk_count,
                )
                for f in items
            ]
        )

    @app.post(
        "/api/files",
        response_model=JobQueuedResponse,
        status_code=status.HTTP_202_ACCEPTED,
        dependencies=[Depends(require_auth)],
    )
    async def upload_files(files: list[UploadFile] = File(...)) -> JobQueuedResponse:
        if not files:
            raise HTTPException(status_code=400, detail="No files provided.")

        allowed_exts = set(rag_service.supported_upload_extensions())
        max_bytes = rag_service.config.ingestion.max_file_size_mb * 1024 * 1024

        prepared: list[tuple[str, bytes]] = []
        for upload in files:
            raw_name = upload.filename or ""
            try:
                safe_name = sanitize_filename(raw_name)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            ext = Path(safe_name).suffix.lstrip(".").lower()
            if ext not in allowed_exts:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Unsupported file type '.{ext}' for '{safe_name}'. "
                        f"Supported: {', '.join(sorted(allowed_exts))}."
                    ),
                )

            data = await upload.read()
            if not data:
                raise HTTPException(
                    status_code=400, detail=f"Uploaded file '{safe_name}' is empty."
                )
            if len(data) > max_bytes:
                size_mb = len(data) / (1024 * 1024)
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"File '{safe_name}' is {size_mb:.1f} MB, exceeding "
                        f"{rag_service.config.ingestion.max_file_size_mb} MB limit."
                    ),
                )
            prepared.append((safe_name, data))

        def _ingest_one(filename: str, payload: bytes) -> dict[str, Any]:
            res = rag_service.ingest_uploaded_bytes(filename, payload)
            return {
                "file_name": res.file_name,
                "file_hash": res.file_hash,
                "status": res.status,
                "chunk_count": res.chunk_count,
                "message": res.message,
            }

        job = jobs.start_ingest_job(prepared, _ingest_one)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Busy: another indexing or model job is currently running. Please wait.",
            )

        return JobQueuedResponse(
            job_id=job["job_id"],
            status=job["status"],
            total=job["total"],
            files=[name for name, _ in prepared],
        )

    @app.get(
        "/api/jobs",
        response_model=list[JobStatusResponse],
        dependencies=[Depends(require_auth)],
    )
    def list_jobs() -> list[JobStatusResponse]:
        return [JobStatusResponse(**job) for job in jobs.list_jobs()]

    @app.get(
        "/api/jobs/{job_id}",
        response_model=JobStatusResponse,
        dependencies=[Depends(require_auth)],
    )
    def get_job(job_id: str) -> JobStatusResponse:
        job = jobs.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return JobStatusResponse(**job)

    @app.delete(
        "/api/files/{file_hash}",
        response_model=DeleteFileResponse,
        dependencies=[Depends(require_auth)],
    )
    def delete_file(file_hash: str) -> DeleteFileResponse:
        if not jobs.try_acquire(f"delete:{file_hash[:8]}"):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Busy: cannot delete while an indexing or model job is running.",
            )
        try:
            removed = rag_service.delete_file(file_hash)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            jobs.release()

        if removed == 0:
            raise HTTPException(
                status_code=404, detail=f"No indexed file matched '{file_hash}'."
            )
        return DeleteFileResponse(deleted_chunks=removed, file_hash=file_hash)

    @app.post(
        "/api/ask",
        response_model=AskResponse,
        dependencies=[Depends(require_auth)],
    )
    def ask(payload: AskRequest) -> AskResponse:
        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question must not be empty.")

        if not jobs.try_acquire("ask"):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Busy: another indexing or model job is currently running. Please retry shortly.",
            )
        try:
            result = rag_service.ask(question, mode=payload.mode, top_k=payload.top_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (FileNotFoundError, GenerationError) as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        except OfflineViolationError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)
            ) from exc
        finally:
            jobs.release()

        cited_set = set(result.cited_indices)
        citations: list[SourceEntry] = []
        retrieved_context: list[SourceEntry] = []
        if not result.is_refusal:
            for idx, hit in enumerate(result.retrieved_chunks, start=1):
                entry = _build_source_entry(idx, hit)
                if idx in cited_set:
                    citations.append(entry)
                else:
                    retrieved_context.append(entry)

        return AskResponse(
            question=result.question,
            answer=result.answer,
            citation_status=result.citation_status,  # type: ignore[arg-type]
            is_refusal=result.is_refusal,
            citations=citations,
            retrieved_context=retrieved_context,
            model_name=result.model_name,
            mode=payload.mode,
            latency_seconds=round(result.latency_seconds, 3),
        )

    # Serve built React frontend locally when frontend/dist exists (zero CDNs).
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str, _req: Request) -> Any:
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        index_file = dist_dir / "index.html"
        if not index_file.is_file():
            raise HTTPException(
                status_code=404,
                detail="Frontend build not found. Run `npm run build` inside frontend/ or use `.\\scripts\\run.ps1`.",
            )
        candidate = (dist_dir / full_path).resolve()
        if full_path and candidate.is_file() and dist_dir.resolve() in candidate.parents:
            return FileResponse(str(candidate))
        return FileResponse(str(index_file))

    return app


app = create_app()
