"""Shared data models for extraction records, chunks, retrieval, and answers.

Every extractor (PDF, DOCX, DOC, image OCR, audio transcription) returns
``list[ExtractedRecord]``. Chunking transforms those records into
``list[DocumentChunk]``, each carrying ``ChunkMetadata`` for ChromaDB and
consistent inline citations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class FileType(str, Enum):
    """Supported input file modalities."""

    PDF = "pdf"
    DOCX = "docx"
    DOC = "doc"
    IMAGE = "image"
    AUDIO = "audio"


def _format_seconds(seconds: float) -> str:
    """Format seconds as ``MM:SS`` or ``HH:MM:SS`` for audio citations."""
    total_seconds = max(0, int(round(seconds)))
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _validate_identity_and_locations(
    *,
    file_name: str,
    file_type: FileType,
    file_hash: str,
    page: int | None,
    paragraph: int | None,
    start_time: float | None,
    end_time: float | None,
    label: str,
) -> None:
    """Shared validation for both ExtractedRecord and ChunkMetadata."""
    if not file_name.strip():
        raise ValueError(f"{label}.file_name must not be empty")
    if not file_hash.strip():
        raise ValueError(f"{label}.file_hash must not be empty")
    if not isinstance(file_type, FileType):
        raise ValueError(f"{label}.file_type must be a FileType enum value")
    if page is not None and page < 1:
        raise ValueError(f"{label}.page must be >= 1")
    if paragraph is not None and paragraph < 1:
        raise ValueError(f"{label}.paragraph must be >= 1")
    if start_time is not None and start_time < 0:
        raise ValueError(f"{label}.start_time must be >= 0")
    if end_time is not None and end_time < 0:
        raise ValueError(f"{label}.end_time must be >= 0")
    if start_time is not None and end_time is not None and end_time < start_time:
        raise ValueError(f"{label}.end_time must be >= start_time")


@dataclass(frozen=True)
class ExtractedRecord:
    """Common record format returned by every extractor before chunking.

    Each record represents one natural unit of extracted content:
    - PDF: one page (``page`` set)
    - DOCX/DOC: one non-empty paragraph (``heading`` and ``paragraph`` set)
    - Image: one OCR output (``source_note="OCR"``)
    - Audio: one timestamped segment (``start_time`` and ``end_time`` set)
    """

    text: str
    file_name: str
    file_type: FileType
    file_hash: str
    page: int | None = None
    heading: str | None = None
    paragraph: int | None = None
    start_time: float | None = None
    end_time: float | None = None
    source_note: str | None = None

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("ExtractedRecord.text must not be empty")
        _validate_identity_and_locations(
            file_name=self.file_name,
            file_type=self.file_type,
            file_hash=self.file_hash,
            page=self.page,
            paragraph=self.paragraph,
            start_time=self.start_time,
            end_time=self.end_time,
            label="ExtractedRecord",
        )


@dataclass(frozen=True)
class ChunkMetadata:
    """Traceability metadata stored alongside every chunk in ChromaDB.

    Required fields for all file types:
    - ``file_name``: original basename shown in citations.
    - ``file_type``: one of :class:`FileType` values.
    - ``file_hash``: SHA-256 hex digest used for deduplication and stable IDs.
    - ``chunk_id``: deterministic unique identifier for this chunk.
    """

    file_name: str
    file_type: FileType
    file_hash: str
    chunk_id: str
    page: int | None = None
    heading: str | None = None
    paragraph: int | None = None
    start_time: float | None = None
    end_time: float | None = None
    source_note: str | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Ensure required identity fields and valid location ranges."""
        if not self.chunk_id.strip():
            raise ValueError("ChunkMetadata.chunk_id must not be empty")
        _validate_identity_and_locations(
            file_name=self.file_name,
            file_type=self.file_type,
            file_hash=self.file_hash,
            page=self.page,
            paragraph=self.paragraph,
            start_time=self.start_time,
            end_time=self.end_time,
            label="ChunkMetadata",
        )

    def to_chroma_dict(self) -> dict[str, str | int | float]:
        """Serialize metadata to ChromaDB-compatible primitive values.

        ChromaDB metadata values cannot be ``None``, so unset optional fields
        are omitted.
        """
        data: dict[str, str | int | float] = {
            "file_name": self.file_name,
            "file_type": self.file_type.value,
            "file_hash": self.file_hash,
            "chunk_id": self.chunk_id,
        }
        if self.page is not None:
            data["page"] = self.page
        if self.heading is not None:
            data["heading"] = self.heading
        if self.paragraph is not None:
            data["paragraph"] = self.paragraph
        if self.start_time is not None:
            data["start_time"] = float(self.start_time)
        if self.end_time is not None:
            data["end_time"] = float(self.end_time)
        if self.source_note is not None:
            data["source_note"] = self.source_note
        return data

    def format_citation(self) -> str:
        """Return a concise human-readable source label for UI and LLM prompts."""
        parts: list[str] = [self.file_name]
        if self.file_type == FileType.PDF and self.page is not None:
            parts.append(f"p. {self.page}")
        elif self.file_type in (FileType.DOCX, FileType.DOC):
            if self.heading:
                parts.append(f"section: {self.heading}")
            if self.paragraph is not None:
                parts.append(f"para {self.paragraph}")
        elif self.file_type == FileType.AUDIO and (
            self.start_time is not None or self.end_time is not None
        ):
            start = _format_seconds(self.start_time or 0.0)
            end = _format_seconds(
                self.end_time if self.end_time is not None else self.start_time or 0.0
            )
            parts.append(f"{start}-{end}")
        elif self.file_type == FileType.IMAGE:
            parts.append("OCR")

        if self.source_note and self.source_note != "OCR":
            parts.append(self.source_note)
        elif self.source_note == "OCR" and self.file_type != FileType.IMAGE:
            parts.append(self.source_note)
        return "[" + ", ".join(parts) + "]"


@dataclass(frozen=True)
class DocumentChunk:
    """A single cleaned text chunk paired with its source metadata."""

    text: str
    metadata: ChunkMetadata

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("DocumentChunk.text must not be empty")


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by either semantic (ChromaDB) or keyword (BM25) search."""

    chunk: DocumentChunk
    score: float
    retriever: str


@dataclass(frozen=True)
class AnswerResult:
    """Final grounded answer returned by the offline RAG pipeline.

    ``citation_status`` is one of:
    - ``"cited"``: answer contains at least one valid ``[n]`` tag.
    - ``"uncited"``: answer is not a refusal, but contains no valid ``[n]`` tag.
    - ``"refusal"``: context was weak or the model refused to answer.

    ``citations`` lists ONLY the sources actually referenced by valid ``[n]``
    tags in ``answer`` (always empty for ``"refusal"`` and ``"uncited"``).
    """

    question: str
    answer: str
    model_name: str
    latency_seconds: float
    citations: list[str] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    cited_indices: list[int] = field(default_factory=list)
    is_refusal: bool = False
    citation_status: str = "cited"
