"""Format-specific multimodal extractors returning ``list[ExtractedRecord]``.

Supported modalities:
- PDF: page-by-page text via PyMuPDF (``fitz``)
- DOCX: paragraphs (with nearest Heading style) and tables via ``python-docx``
- DOC: headless LibreOffice conversion to temporary ``.docx``, then DOCX parser
- Image: offline OCR via Tesseract (``pytesseract`` + Pillow)
- Audio: offline transcription via ``faster-whisper`` with ``start``/``end`` times

Optional libraries and external binaries are imported/checked lazily so unit
tests and other modalities stay decoupled and missing tools raise clear errors.
"""

from __future__ import annotations

import gc
import importlib
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rag.config import AppConfig, IngestionSettings
from rag.models import ExtractedRecord, FileType
from rag.utils import detect_file_type

_WINDOWS_TESSERACT_CANDIDATES: tuple[Path, ...] = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)
_WINDOWS_LIBREOFFICE_CANDIDATES: tuple[Path, ...] = (
    Path(r"C:\Program Files\LibreOffice\program\soffice.exe"),
    Path(r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"),
)
_LOW_OCR_CONFIDENCE_THRESHOLD = 50.0
_OCR_MIN_WIDTH_PX = 1000
_OCR_MAX_UPSCALE = 3
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def has_usable_text(text: str) -> bool:
    """Return ``True`` if text contains at least two alphanumeric characters.

    Filters out blank strings and punctuation-only OCR/ASR noise like ``"..."``.
    """
    return len(_ALNUM_RE.findall(text)) >= 2


def preprocess_image_for_ocr(img: Any) -> Any:
    """Apply basic Tesseract-friendly preprocessing using Pillow.

    Steps:
    1. Fix orientation using EXIF tags (important for phone photos).
    2. Convert to grayscale (``"L"``).
    3. Upscale small images (up to 3x, targeting ~1000 px width) for crisp glyphs.
    4. Auto-contrast to improve foreground/background separation.
    5. Light sharpening to make small text edges clearer.
    """
    pil_ops = _import_optional("PIL.ImageOps", "Pillow")
    pil_filter = _import_optional("PIL.ImageFilter", "Pillow")
    pil_image = _import_optional("PIL.Image", "Pillow")

    # Apply EXIF rotation if present before converting modes.
    img = pil_ops.exif_transpose(img)
    if getattr(img, "mode", None) in ("RGBA", "LA", "P"):
        img = img.convert("RGB")
    img = img.convert("L")

    width, height = img.size
    if 0 < width < _OCR_MIN_WIDTH_PX:
        scale = min(_OCR_MAX_UPSCALE, max(1.0, _OCR_MIN_WIDTH_PX / float(width)))
        if scale > 1.05:
            resample = getattr(getattr(pil_image, "Resampling", pil_image), "LANCZOS")
            img = img.resize((int(round(width * scale)), int(round(height * scale))), resample)

    img = pil_ops.autocontrast(img)
    img = img.filter(pil_filter.SHARPEN)
    return img


class ExtractionError(RuntimeError):
    """Raised when extracting text from an input file fails."""


class MissingToolError(ExtractionError):
    """Raised when a required Python package or system binary is unavailable."""


def _import_optional(module_name: str, package_hint: str) -> Any:
    """Import an optional dependency or raise a clear :class:`MissingToolError`."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise MissingToolError(
            f"Missing Python package '{package_hint}' (import '{module_name}'). "
            f"Install it inside your Python 3.11 .venv before using this extractor."
        ) from exc


def find_executable(
    configured_path: str | None,
    binary_name: str,
    fallback_paths: tuple[Path, ...] = (),
    config_key: str = "",
) -> Path:
    """Locate an external binary via config path, ``PATH``, or OS defaults."""
    if configured_path:
        explicit = Path(configured_path)
        if explicit.is_file():
            return explicit
        raise MissingToolError(
            f"Configured {binary_name} path does not exist: {explicit} "
            f"(check '{config_key}' in config.yaml)."
        )

    on_path = shutil.which(binary_name)
    if on_path:
        return Path(on_path)

    for candidate in fallback_paths:
        if candidate.is_file():
            return candidate

    hint = f" or set '{config_key}' in config.yaml" if config_key else ""
    raise MissingToolError(
        f"'{binary_name}' was not found on PATH or standard install folders. "
        f"Install it locally{hint}."
    )


def _check_file_constraints(file_path: Path, max_file_size_mb: int) -> None:
    """Verify file exists, is a regular file, and stays within size limit."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Input file not found: {file_path}")
    size_bytes = file_path.stat().st_size
    max_bytes = max_file_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        size_mb = size_bytes / (1024 * 1024)
        raise ExtractionError(
            f"File '{file_path.name}' is {size_mb:.1f} MB, exceeding the "
            f"{max_file_size_mb} MB limit set in config.yaml."
        )


def _heading_style_name(paragraph: Any) -> str | None:
    """Return heading text if a ``python-docx`` paragraph uses a Heading style."""
    style = getattr(paragraph, "style", None)
    style_name = getattr(style, "name", "") or ""
    if style_name.lower().startswith("heading") or style_name.lower() == "title":
        text = str(getattr(paragraph, "text", "")).strip()
        return text or None
    return None


def _table_to_text(table: Any) -> str:
    """Flatten a ``python-docx`` table into pipe-separated readable rows."""
    lines: list[str] = []
    for row in getattr(table, "rows", []):
        cells = [
            " ".join(str(getattr(cell, "text", "")).split())
            for cell in getattr(row, "cells", [])
        ]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _merge_source_notes(*notes: str | None) -> str | None:
    """Join non-empty source notes with '; ' without duplicates."""
    parts: list[str] = []
    for note in notes:
        if note and note not in parts:
            parts.append(note)
    return "; ".join(parts) if parts else None


def _ocr_pil_image(
    img: Any,
    pytesseract: Any,
    ocr_language: str,
    *,
    base_label: str = "OCR",
    preprocess: bool = True,
) -> tuple[str, str]:
    """Run Tesseract OCR on a Pillow image and return ``(text, source_note)``."""
    if preprocess:
        try:
            img = preprocess_image_for_ocr(img)
        except MissingToolError:
            # Fall back to simple RGB conversion only if Pillow submodules aren't mocked/available.
            if getattr(img, "mode", None) in ("RGBA", "LA", "P"):
                img = img.convert("RGB")
    elif getattr(img, "mode", None) in ("RGBA", "LA", "P"):
        img = img.convert("RGB")

    ocr_text = str(pytesseract.image_to_string(img, lang=ocr_language) or "").strip()
    if not has_usable_text(ocr_text):
        return "", base_label

    mean_conf: float | None = None
    image_to_data = getattr(pytesseract, "image_to_data", None)
    output_enum = getattr(pytesseract, "Output", None)
    if callable(image_to_data) and output_enum is not None:
        data = image_to_data(img, lang=ocr_language, output_type=output_enum.DICT)
        if isinstance(data, dict):
            mean_conf = _compute_mean_ocr_confidence(data)

    source_note = base_label
    if mean_conf is not None and mean_conf < _LOW_OCR_CONFIDENCE_THRESHOLD:
        source_note = f"{base_label} (low confidence: {mean_conf:.0f}%)"
    return ocr_text, source_note


def _ocr_pdf_page(page: Any, ingestion: IngestionSettings) -> tuple[str, str]:
    """Render a scanned PDF page to a bitmap and extract text via Tesseract OCR."""
    import io

    pil_image = _import_optional("PIL.Image", "Pillow")
    pytesseract = _import_optional("pytesseract", "pytesseract")
    tesseract_bin = find_executable(
        ingestion.tesseract_path,
        "tesseract",
        fallback_paths=_WINDOWS_TESSERACT_CANDIDATES,
        config_key="ingestion.tesseract_path",
    )
    pytesseract.pytesseract.tesseract_cmd = str(tesseract_bin)

    pixmap = page.get_pixmap(dpi=ingestion.ocr_pdf_dpi)
    png_bytes = pixmap.tobytes("png")
    with pil_image.open(io.BytesIO(png_bytes)) as img:
        return _ocr_pil_image(
            img,
            pytesseract,
            ingestion.ocr_language,
            base_label="OCR (scanned PDF page)",
            preprocess=ingestion.ocr_preprocess,
        )


def extract_pdf(
    file_path: Path | str,
    file_hash: str,
    *,
    file_name: str | None = None,
    ingestion: IngestionSettings | None = None,
) -> list[ExtractedRecord]:
    """Extract one :class:`ExtractedRecord` per non-empty PDF page using PyMuPDF.

    If a page has no extractable text and ``ingestion`` settings are provided,
    the page is rendered at ``ingestion.ocr_pdf_dpi`` and processed with local
    Tesseract OCR.
    """
    path = Path(file_path)
    fitz = _import_optional("fitz", "PyMuPDF")
    display_name = file_name or path.name

    records: list[ExtractedRecord] = []
    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise ExtractionError(f"Failed to open PDF '{display_name}': {exc}") from exc

    try:
        if getattr(doc, "needs_pass", False):
            raise ExtractionError(
                f"PDF '{display_name}' is password-protected and cannot be indexed."
            )
        for page_index in range(len(doc)):
            page = doc[page_index]
            text = str(page.get_text("text") or "").strip()
            source_note: str | None = None
            if not text and ingestion is not None:
                text, ocr_note = _ocr_pdf_page(page, ingestion)
                if text:
                    source_note = ocr_note
            if not text:
                continue
            records.append(
                ExtractedRecord(
                    text=text,
                    file_name=display_name,
                    file_type=FileType.PDF,
                    file_hash=file_hash,
                    page=page_index + 1,
                    source_note=source_note,
                )
            )
    finally:
        close = getattr(doc, "close", None)
        if callable(close):
            close()

    return records


def extract_docx(
    file_path: Path | str,
    file_hash: str,
    *,
    file_name: str | None = None,
    file_type: FileType = FileType.DOCX,
    source_note: str | None = None,
) -> list[ExtractedRecord]:
    """Extract paragraphs and tables from a DOCX file in document order.

    Tracks the nearest active heading style so citations include both section
    heading and 1-indexed paragraph/block order.
    """
    path = Path(file_path)
    docx_mod = _import_optional("docx", "python-docx")
    table_mod = _import_optional("docx.table", "python-docx")
    para_mod = _import_optional("docx.text.paragraph", "python-docx")
    display_name = file_name or path.name

    try:
        doc = docx_mod.Document(str(path))
    except Exception as exc:
        raise ExtractionError(f"Failed to open Word file '{display_name}': {exc}") from exc

    records: list[ExtractedRecord] = []
    current_heading: str | None = None
    paragraph_number = 0

    body = getattr(getattr(doc, "element", None), "body", None)
    if body is not None:
        blocks: list[Any] = []
        for child in body.iterchildren():
            if child.tag.endswith("}p"):
                blocks.append(para_mod.Paragraph(child, doc))
            elif child.tag.endswith("}tbl"):
                blocks.append(table_mod.Table(child, doc))
    else:
        blocks = list(getattr(doc, "paragraphs", []))

    for block in blocks:
        if isinstance(block, table_mod.Table):
            table_text = _table_to_text(block).strip()
            if not table_text:
                continue
            paragraph_number += 1
            records.append(
                ExtractedRecord(
                    text=table_text,
                    file_name=display_name,
                    file_type=file_type,
                    file_hash=file_hash,
                    heading=current_heading,
                    paragraph=paragraph_number,
                    source_note=_merge_source_notes(source_note, "table"),
                )
            )
            continue

        text = str(getattr(block, "text", "") or "").strip()
        if not text:
            continue
        heading = _heading_style_name(block)
        if heading:
            current_heading = heading
        paragraph_number += 1
        records.append(
            ExtractedRecord(
                text=text,
                file_name=display_name,
                file_type=file_type,
                file_hash=file_hash,
                heading=current_heading,
                paragraph=paragraph_number,
                source_note=source_note,
            )
        )

    return records


def convert_doc_to_docx(
    doc_path: Path | str,
    output_dir: Path | str,
    *,
    libreoffice_path: str | None = None,
    timeout_seconds: int = 120,
) -> Path:
    """Convert a legacy ``.doc`` file to ``.docx`` via LibreOffice headless."""
    source = Path(doc_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    soffice = find_executable(
        libreoffice_path,
        "soffice",
        fallback_paths=_WINDOWS_LIBREOFFICE_CANDIDATES,
        config_key="ingestion.libreoffice_path",
    )

    cmd = [
        str(soffice),
        "--headless",
        "--convert-to",
        "docx",
        "--outdir",
        str(out_dir),
        str(source),
    ]
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ExtractionError(
            f"LibreOffice timed out after {timeout_seconds}s converting '{source.name}'."
        ) from exc
    except OSError as exc:
        raise ExtractionError(
            f"Failed to run LibreOffice ('{soffice}') on '{source.name}': {exc}"
        ) from exc

    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise ExtractionError(
            f"LibreOffice failed converting '{source.name}' "
            f"(exit {completed.returncode}): {detail}"
        )

    converted = out_dir / f"{source.stem}.docx"
    if not converted.is_file():
        raise ExtractionError(
            f"LibreOffice completed but did not produce '{converted.name}'."
        )
    return converted


def extract_doc(
    file_path: Path | str,
    file_hash: str,
    ingestion: IngestionSettings,
    temp_dir: Path | str,
    *,
    file_name: str | None = None,
) -> list[ExtractedRecord]:
    """Convert a legacy ``.doc`` file into an isolated temp dir and parse it."""
    source = Path(file_path)
    display_name = file_name or source.name
    base_temp = Path(temp_dir)
    base_temp.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="doc_conv_", dir=str(base_temp)) as work_dir:
        converted_docx = convert_doc_to_docx(
            source,
            work_dir,
            libreoffice_path=ingestion.libreoffice_path,
        )
        return extract_docx(
            converted_docx,
            file_hash,
            file_name=display_name,
            file_type=FileType.DOC,
            source_note="converted from DOC",
        )


def _compute_mean_ocr_confidence(ocr_data: dict[str, Any]) -> float | None:
    """Compute mean confidence (0-100) across recognized OCR tokens."""
    confs = ocr_data.get("conf", [])
    texts = ocr_data.get("text", [])
    valid: list[float] = []
    for text, conf in zip(texts, confs):
        if not str(text or "").strip():
            continue
        try:
            score = float(conf)
        except (TypeError, ValueError):
            continue
        if score >= 0:
            valid.append(score)
    if not valid:
        return None
    return sum(valid) / len(valid)


def extract_image(
    file_path: Path | str,
    file_hash: str,
    ingestion: IngestionSettings,
    *,
    file_name: str | None = None,
) -> list[ExtractedRecord]:
    """Extract text from an image using local Tesseract OCR."""
    path = Path(file_path)
    display_name = file_name or path.name
    pil_image = _import_optional("PIL.Image", "Pillow")
    pytesseract = _import_optional("pytesseract", "pytesseract")

    tesseract_bin = find_executable(
        ingestion.tesseract_path,
        "tesseract",
        fallback_paths=_WINDOWS_TESSERACT_CANDIDATES,
        config_key="ingestion.tesseract_path",
    )
    pytesseract.pytesseract.tesseract_cmd = str(tesseract_bin)

    try:
        with pil_image.open(path) as img:
            ocr_text, source_note = _ocr_pil_image(
                img,
                pytesseract,
                ingestion.ocr_language,
                base_label="OCR",
                preprocess=ingestion.ocr_preprocess,
            )
    except MissingToolError:
        raise
    except Exception as exc:
        raise ExtractionError(
            f"OCR failed for image '{display_name}': {exc}"
        ) from exc

    if not ocr_text:
        return []

    return [
        ExtractedRecord(
            text=ocr_text,
            file_name=display_name,
            file_type=FileType.IMAGE,
            file_hash=file_hash,
            source_note=source_note,
        )
    ]


def expected_whisper_dir(ingestion: IngestionSettings) -> Path:
    """Return the exact local folder under ``models/`` for the configured Whisper model."""
    return ingestion.whisper_model_cache_dir / ingestion.whisper_model_size


def is_whisper_model_downloaded(ingestion: IngestionSettings) -> bool:
    """Return ``True`` if the local Whisper model directory exists and is non-empty."""
    model_dir = expected_whisper_dir(ingestion)
    return model_dir.is_dir() and any(model_dir.iterdir())


def _default_whisper_loader(ingestion: IngestionSettings) -> Any:
    """Load a local ``faster-whisper`` model strictly from ``models/``."""
    model_dir = expected_whisper_dir(ingestion)
    if not is_whisper_model_downloaded(ingestion):
        raise MissingToolError(
            f"Local Whisper model '{ingestion.whisper_model_size}' not found at "
            f"'{model_dir}'. Run `python scripts/download_models.py` once while online "
            f"to save models into models/."
        )
    fw = _import_optional("faster_whisper", "faster-whisper")
    return fw.WhisperModel(
        str(model_dir),
        device=ingestion.whisper_device,
        compute_type=ingestion.whisper_compute_type,
        local_files_only=True,
    )


def extract_audio(
    file_path: Path | str,
    file_hash: str,
    ingestion: IngestionSettings,
    *,
    file_name: str | None = None,
    model_loader: Callable[[IngestionSettings], Any] | None = None,
) -> list[ExtractedRecord]:
    """Transcribe an audio file offline using ``faster-whisper``.

    Returns one :class:`ExtractedRecord` per non-empty segment with monotonic
    ``start_time`` and ``end_time`` values (in seconds). Releases the model
    immediately in a ``finally`` block to stay within tight laptop RAM limits.
    """
    path = Path(file_path)
    display_name = file_name or path.name
    loader = model_loader or _default_whisper_loader
    model: Any = None
    records: list[ExtractedRecord] = []

    try:
        model = loader(ingestion)
        segments, _info = model.transcribe(str(path), vad_filter=True)
        for seg in segments:
            text = str(getattr(seg, "text", "") or "").strip()
            if not has_usable_text(text):
                continue
            start = max(0.0, float(getattr(seg, "start", 0.0)))
            end = max(start, float(getattr(seg, "end", start)))
            records.append(
                ExtractedRecord(
                    text=text,
                    file_name=display_name,
                    file_type=FileType.AUDIO,
                    file_hash=file_hash,
                    start_time=round(start, 2),
                    end_time=round(end, 2),
                )
            )
    except MissingToolError:
        raise
    except Exception as exc:
        raise ExtractionError(
            f"Audio transcription failed for '{display_name}': {exc}"
        ) from exc
    finally:
        # Unload Whisper immediately to free RAM on low-memory laptops.
        model = None
        gc.collect()

    return records


def extract_file(
    file_path: Path | str,
    file_hash: str,
    config: AppConfig,
    *,
    file_name: str | None = None,
) -> list[ExtractedRecord]:
    """Validate and dispatch any supported file to its format extractor."""
    path = Path(file_path)
    _check_file_constraints(path, config.ingestion.max_file_size_mb)
    file_type = detect_file_type(path, config.ingestion)

    if file_type == FileType.PDF:
        return extract_pdf(
            path,
            file_hash,
            file_name=file_name,
            ingestion=config.ingestion,
        )
    if file_type == FileType.DOCX:
        return extract_docx(path, file_hash, file_name=file_name)
    if file_type == FileType.DOC:
        return extract_doc(
            path,
            file_hash,
            config.ingestion,
            config.app.temp_dir,
            file_name=file_name,
        )
    if file_type == FileType.IMAGE:
        return extract_image(path, file_hash, config.ingestion, file_name=file_name)
    if file_type == FileType.AUDIO:
        return extract_audio(path, file_hash, config.ingestion, file_name=file_name)

    raise ExtractionError(f"No extractor registered for file type: {file_type}")
