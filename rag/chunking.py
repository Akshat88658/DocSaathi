"""Text cleaning and token-aware chunking preserving source metadata.

Design choices aligned with ``BAAI/bge-small-en-v1.5`` (512-token input limit):
- Target ~400 tokens with ~60-token overlap, hard-capped at ``max_tokens``.
- PDF chunks never cross page boundaries so ``page`` citations stay exact.
- DOCX/DOC paragraphs are grouped under the same ``heading`` so section
  citations remain coherent.
- Audio segments are grouped whole, carrying trailing segments for overlap so
  ``start_time`` and ``end_time`` stay truthful.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Protocol

from rag.config import ChunkingSettings
from rag.models import ChunkMetadata, DocumentChunk, ExtractedRecord, FileType
from rag.utils import make_chunk_id

_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


class TokenCounter(Protocol):
    """Minimal tokenizer interface used by the chunker."""

    def encode(self, text: str) -> list[int]:
        """Convert text into token IDs (excluding model special tokens)."""

    def decode(self, token_ids: list[int]) -> str:
        """Convert token IDs back into readable text."""


class WhitespaceTokenizer:
    """Simple offline fallback tokenizer for unit tests without HF weights.

    Maps each unique whitespace-delimited token to an integer ID so tests can
    verify chunk lengths and overlap deterministically. Production ingestion
    passes the real local BGE tokenizer from :mod:`rag.embeddings`.
    """

    def __init__(self) -> None:
        self._id_to_word: list[str] = []
        self._word_to_id: dict[str, int] = {}

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in text.split():
            token_id = self._word_to_id.get(word)
            if token_id is None:
                token_id = len(self._id_to_word)
                self._word_to_id[word] = token_id
                self._id_to_word.append(word)
            ids.append(token_id)
        return ids

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(self._id_to_word[i] for i in token_ids)


def clean_text(text: str) -> str:
    """Normalize Unicode, fix PDF hyphenation wraps, and collapse noise."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _CONTROL_CHARS_RE.sub("", normalized)
    normalized = _HYPHEN_BREAK_RE.sub(r"\1\2", normalized)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def _token_len(text: str, tokenizer: TokenCounter) -> int:
    """Count tokens using the configured tokenizer."""
    return len(tokenizer.encode(text))


def _split_long_piece(
    text: str,
    tokenizer: TokenCounter,
    target_tokens: int,
    overlap_tokens: int,
    max_tokens: int,
) -> list[str]:
    """Slice a single oversized text span by token window without losing words."""
    ids = tokenizer.encode(text)
    if not ids:
        return []
    limit = min(target_tokens, max_tokens)
    step = max(1, limit - overlap_tokens)
    pieces: list[str] = []
    for start in range(0, len(ids), step):
        window = ids[start : start + limit]
        chunk_text = tokenizer.decode(window).strip()
        if chunk_text:
            pieces.append(chunk_text)
        if start + limit >= len(ids):
            break
    return pieces


def _split_text_to_windows(
    text: str,
    settings: ChunkingSettings,
    tokenizer: TokenCounter,
) -> list[str]:
    """Split text along paragraph/sentence boundaries up to ``target_tokens``."""
    cleaned = clean_text(text)
    if not cleaned:
        return []

    hard_cap = min(settings.target_tokens, settings.max_tokens)
    if _token_len(cleaned, tokenizer) <= hard_cap:
        return [cleaned]

    # Break into paragraphs first, then sentences for any paragraph over budget.
    units: list[str] = []
    for paragraph in cleaned.split("\n\n"):
        para = paragraph.strip()
        if not para:
            continue
        if _token_len(para, tokenizer) <= hard_cap:
            units.append(para)
        else:
            for sent in _SENTENCE_SPLIT_RE.split(para):
                s = sent.strip()
                if not s:
                    continue
                if _token_len(s, tokenizer) <= hard_cap:
                    units.append(s)
                else:
                    units.extend(
                        _split_long_piece(
                            s,
                            tokenizer,
                            settings.target_tokens,
                            settings.overlap_tokens,
                            settings.max_tokens,
                        )
                    )

    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for unit in units:
        unit_tokens = _token_len(unit, tokenizer)
        if current and current_tokens + unit_tokens > hard_cap:
            chunks.append("\n\n".join(current).strip())
            # Carry trailing tokens as overlap while staying below target budget.
            overlap_units: list[str] = []
            overlap_count = 0
            for prev in reversed(current):
                prev_tokens = _token_len(prev, tokenizer)
                if overlap_units and overlap_count + prev_tokens > settings.overlap_tokens:
                    break
                if prev_tokens > settings.overlap_tokens:
                    tail_ids = tokenizer.encode(prev)[-settings.overlap_tokens :]
                    tail_text = tokenizer.decode(tail_ids).strip()
                    if tail_text:
                        overlap_units.insert(0, tail_text)
                        overlap_count += len(tail_ids)
                    break
                overlap_units.insert(0, prev)
                overlap_count += prev_tokens
            current = overlap_units
            current_tokens = overlap_count

        current.append(unit)
        current_tokens += unit_tokens

    if current:
        tail = "\n\n".join(current).strip()
        if tail:
            # Enforce hard cap even if overlap + last unit nudged over slightly.
            if _token_len(tail, tokenizer) <= settings.max_tokens:
                chunks.append(tail)
            else:
                chunks.extend(
                    _split_long_piece(
                        tail,
                        tokenizer,
                        settings.target_tokens,
                        settings.overlap_tokens,
                        settings.max_tokens,
                    )
                )

    return chunks


def _build_chunk(
    text: str,
    template: ExtractedRecord,
    chunk_index: int,
    *,
    heading: str | None = None,
    paragraph: int | None = None,
    start_time: float | None = None,
    end_time: float | None = None,
) -> DocumentChunk:
    """Create a validated :class:`DocumentChunk` with deterministic ID."""
    meta = ChunkMetadata(
        file_name=template.file_name,
        file_type=template.file_type,
        file_hash=template.file_hash,
        chunk_id=make_chunk_id(template.file_hash, chunk_index),
        page=template.page,
        heading=heading if heading is not None else template.heading,
        paragraph=paragraph if paragraph is not None else template.paragraph,
        start_time=start_time if start_time is not None else template.start_time,
        end_time=end_time if end_time is not None else template.end_time,
        source_note=template.source_note,
    )
    return DocumentChunk(text=text, metadata=meta)


def _chunk_docx_group(
    records: list[ExtractedRecord],
    settings: ChunkingSettings,
    tokenizer: TokenCounter,
    start_index: int,
) -> list[DocumentChunk]:
    """Group consecutive DOCX/DOC paragraphs under the same heading."""
    chunks: list[DocumentChunk] = []
    idx = start_index
    hard_cap = min(settings.target_tokens, settings.max_tokens)

    buf_texts: list[str] = []
    buf_tokens = 0
    buf_anchor: ExtractedRecord | None = None

    def _flush() -> None:
        nonlocal idx, buf_texts, buf_tokens, buf_anchor
        if not buf_texts or buf_anchor is None:
            return
        combined = "\n\n".join(buf_texts).strip()
        if combined:
            for window in _split_text_to_windows(combined, settings, tokenizer):
                chunks.append(_build_chunk(window, buf_anchor, idx))
                idx += 1
        buf_texts = []
        buf_tokens = 0
        buf_anchor = None

    for rec in records:
        cleaned = clean_text(rec.text)
        if not cleaned:
            continue
        rec_tokens = _token_len(cleaned, tokenizer)

        same_group = (
            buf_anchor is not None
            and rec.heading == buf_anchor.heading
            and rec.source_note == buf_anchor.source_note
        )
        if buf_anchor is not None and (not same_group or buf_tokens + rec_tokens > hard_cap):
            # Preserve overlap across size-triggered splits inside the same heading.
            prev_tail = buf_texts[-1] if same_group and buf_texts else None
            _flush()
            if prev_tail and settings.overlap_tokens > 0:
                tail_ids = tokenizer.encode(prev_tail)[-settings.overlap_tokens :]
                tail_text = tokenizer.decode(tail_ids).strip()
                if tail_text and len(tail_ids) + rec_tokens <= hard_cap:
                    buf_texts = [tail_text]
                    buf_tokens = len(tail_ids)
                    buf_anchor = rec

        if buf_anchor is None:
            buf_anchor = rec
        buf_texts.append(cleaned)
        buf_tokens += rec_tokens

    _flush()
    return chunks


def _chunk_audio_group(
    records: list[ExtractedRecord],
    settings: ChunkingSettings,
    tokenizer: TokenCounter,
    start_index: int,
) -> list[DocumentChunk]:
    """Group whole Whisper segments, preserving exact ``start_time``/``end_time``."""
    chunks: list[DocumentChunk] = []
    idx = start_index
    hard_cap = min(settings.target_tokens, settings.max_tokens)

    buf: list[tuple[ExtractedRecord, str, int]] = []
    buf_tokens = 0

    def _flush() -> list[tuple[ExtractedRecord, str, int]]:
        nonlocal idx, buf, buf_tokens
        if not buf:
            return []
        text = " ".join(item[1] for item in buf).strip()
        first_rec = buf[0][0]
        last_rec = buf[-1][0]
        for window in _split_text_to_windows(text, settings, tokenizer):
            chunks.append(
                _build_chunk(
                    window,
                    first_rec,
                    idx,
                    start_time=first_rec.start_time,
                    end_time=last_rec.end_time,
                )
            )
            idx += 1
        # Carry trailing whole segments for overlap so timestamps stay accurate.
        carry: list[tuple[ExtractedRecord, str, int]] = []
        carry_tokens = 0
        for item in reversed(buf):
            if carry_tokens + item[2] > settings.overlap_tokens:
                break
            carry.insert(0, item)
            carry_tokens += item[2]
        buf = []
        buf_tokens = 0
        return carry

    for rec in records:
        cleaned = clean_text(rec.text)
        if not cleaned:
            continue
        tok = _token_len(cleaned, tokenizer)
        if buf and buf_tokens + tok > hard_cap:
            carry = _flush()
            # Only carry if adding the new segment still fits comfortably.
            if carry and sum(c[2] for c in carry) + tok <= hard_cap:
                buf = carry
                buf_tokens = sum(c[2] for c in carry)
        buf.append((rec, cleaned, tok))
        buf_tokens += tok

    _flush()
    return chunks


def chunk_records(
    records: list[ExtractedRecord],
    settings: ChunkingSettings,
    tokenizer: TokenCounter | None = None,
) -> list[DocumentChunk]:
    """Convert extracted records into token-bounded chunks with metadata.

    Parameters
    ----------
    records:
        Records extracted from a single file (all sharing ``file_hash``).
    settings:
        Token target, overlap, hard cap, and minimum token thresholds.
    tokenizer:
        Local tokenizer matching the embedding model. Falls back to
        :class:`WhitespaceTokenizer` only when explicitly omitted.
    """
    if not records:
        return []

    tok: TokenCounter = tokenizer if tokenizer is not None else WhitespaceTokenizer()
    file_type = records[0].file_type

    if file_type in (FileType.DOCX, FileType.DOC):
        raw_chunks = _chunk_docx_group(records, settings, tok, start_index=0)
    elif file_type == FileType.AUDIO:
        raw_chunks = _chunk_audio_group(records, settings, tok, start_index=0)
    else:
        # PDF (strictly one page per record) and Image (OCR) chunk per record.
        raw_chunks = []
        idx = 0
        for rec in records:
            for window in _split_text_to_windows(rec.text, settings, tok):
                raw_chunks.append(_build_chunk(window, rec, idx))
                idx += 1

    # Filter tiny fragments only when there are larger chunks available.
    if len(raw_chunks) > 1 and settings.min_tokens > 0:
        kept = [c for c in raw_chunks if _token_len(c.text, tok) >= settings.min_tokens]
        if kept:
            raw_chunks = kept

    # Reassign strictly sequential chunk IDs after any filtering.
    final_chunks: list[DocumentChunk] = []
    for final_idx, chunk in enumerate(raw_chunks):
        meta = chunk.metadata
        final_meta = ChunkMetadata(
            file_name=meta.file_name,
            file_type=meta.file_type,
            file_hash=meta.file_hash,
            chunk_id=make_chunk_id(meta.file_hash, final_idx),
            page=meta.page,
            heading=meta.heading,
            paragraph=meta.paragraph,
            start_time=meta.start_time,
            end_time=meta.end_time,
            source_note=meta.source_note,
        )
        final_chunks.append(DocumentChunk(text=chunk.text, metadata=final_meta))
    return final_chunks
