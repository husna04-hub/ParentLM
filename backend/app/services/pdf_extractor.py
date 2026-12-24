"""Page-aware PDF and text extraction with safe normalization for ParentLM."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED_TEXT_EXTENSIONS = frozenset({".txt", ".md", ".csv"})
SUPPORTED_EXTENSIONS = frozenset({".pdf", *SUPPORTED_TEXT_EXTENSIONS})

# Strip invisible artifacts while preserving newlines, tabs, and meaningful Unicode (including Devanagari/math).
_INVISIBLE_ARTIFACTS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad\u200b\ufeff]")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t]+")
_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")


class DocumentExtractionError(Exception):
    """Typed error raised when text extraction from an uploaded document fails."""

    def __init__(self, message: str, *, code: str = "extraction_error", status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class ExtractedPage:
    """Normalized text extracted from a single 1-indexed document page."""

    page_number: int
    text: str
    char_count: int
    is_empty: bool


@dataclass(frozen=True)
class ExtractedDocument:
    """Full page-aware extraction result preserving document identity and page numbers."""

    document_id: str
    document_name: str
    file_ext: str
    page_count: int
    pages: list[ExtractedPage]
    total_chars: int
    empty_page_numbers: list[int] = field(default_factory=list)
    status: Literal["extracted", "partial"] = "extracted"
    metadata: dict[str, Any] = field(default_factory=dict)


def normalize_extracted_text(raw_text: str, *, preserve_indentation: bool = False) -> str:
    """Normalize line endings and strip invisible artifacts without destroying structure."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = _INVISIBLE_ARTIFACTS_RE.sub("", text)

    normalized_lines: list[str] = []
    for line in text.split("\n"):
        if preserve_indentation:
            # Preserve leading indentation for nested Markdown lists and code blocks.
            stripped_right = line.rstrip(" \t")
            leading_len = len(stripped_right) - len(stripped_right.lstrip(" \t"))
            leading = stripped_right[:leading_len].replace("\t", "  ")
            body = _HORIZONTAL_SPACE_RE.sub(" ", stripped_right[leading_len:])
            normalized_lines.append(f"{leading}{body}")
        else:
            collapsed = _HORIZONTAL_SPACE_RE.sub(" ", line).strip()
            normalized_lines.append(collapsed)

    joined = "\n".join(normalized_lines)
    joined = _EXCESS_BLANK_LINES_RE.sub("\n\n", joined)
    return joined.strip()


def _extract_csv_content(raw_text: str) -> tuple[str, dict[str, Any]]:
    """Convert CSV rows into readable column-mapped lines while preserving structure."""
    cleaned_raw = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_raw = _INVISIBLE_ARTIFACTS_RE.sub("", cleaned_raw).strip()
    if not cleaned_raw:
        return "", {"format_parser": "csv", "csv_row_count": 0, "csv_column_count": 0}

    sample = cleaned_raw[:4096]
    dialect: type[csv.Dialect] | csv.Dialect = csv.excel
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel

    try:
        reader = csv.reader(io.StringIO(cleaned_raw, newline=""), dialect=dialect)
        rows = [
            [cell.strip() for cell in row]
            for row in reader
            if any(cell.strip() for cell in row)
        ]
    except csv.Error:
        return normalize_extracted_text(cleaned_raw), {
            "format_parser": "csv",
            "csv_fallback_raw": True,
            "csv_row_count": 0,
            "csv_column_count": 0,
        }

    if not rows:
        return "", {"format_parser": "csv", "csv_row_count": 0, "csv_column_count": 0}

    if len(rows) == 1:
        single_line = " | ".join(cell for cell in rows[0] if cell)
        return normalize_extracted_text(single_line), {
            "format_parser": "csv",
            "csv_row_count": 1,
            "csv_column_count": len(rows[0]),
            "csv_headers": [],
        }

    raw_headers = rows[0]
    headers = [h if h else f"Column {idx}" for idx, h in enumerate(raw_headers, start=1)]
    data_rows = rows[1:]

    lines = [f"Columns: {' | '.join(headers)}"]
    max_cols = max(len(headers), *(len(r) for r in data_rows))
    for row_idx, row in enumerate(data_rows, start=1):
        pairs: list[str] = []
        for col_idx, value in enumerate(row):
            if not value:
                continue
            label = headers[col_idx] if col_idx < len(headers) else f"Column {col_idx + 1}"
            # Flatten internal newlines inside quoted cells to keep each row readable.
            flat_value = _HORIZONTAL_SPACE_RE.sub(" ", value.replace("\n", " ")).strip()
            pairs.append(f"{label}: {flat_value}")
        if pairs:
            lines.append(f"Row {row_idx}: {' | '.join(pairs)}")

    formatted = normalize_extracted_text("\n".join(lines))
    return formatted, {
        "format_parser": "csv",
        "csv_headers": headers,
        "csv_row_count": len(data_rows),
        "csv_column_count": max_cols,
    }


def _count_non_whitespace(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace())


def extract_pdf_pages(
    file_path: Path,
    *,
    max_pdf_pages: int = 300,
    min_extracted_chars: int = 20,
) -> list[ExtractedPage]:
    """Extract normalized text page-by-page from a PDF using pypdf."""
    path = Path(file_path)
    if not path.is_file():
        raise DocumentExtractionError(
            "Stored document file could not be found.",
            code="file_not_found",
            status_code=404,
        )

    try:
        with path.open("rb") as fh:
            reader = PdfReader(fh, strict=False)
            if reader.is_encrypted:
                decrypt_result = reader.decrypt("")
                if not decrypt_result:
                    raise DocumentExtractionError(
                        "Encrypted or password-protected PDFs cannot be processed.",
                        code="pdf_encrypted",
                        status_code=400,
                    )

            num_pages = len(reader.pages)
            if num_pages <= 0:
                raise DocumentExtractionError(
                    "PDF contains no pages.",
                    code="empty_pdf",
                    status_code=400,
                )
            if num_pages > max_pdf_pages:
                raise DocumentExtractionError(
                    f"PDF exceeds the maximum allowed limit of {max_pdf_pages} pages.",
                    code="too_many_pages",
                    status_code=413,
                )

            pages: list[ExtractedPage] = []
            total_non_ws = 0

            for page_index, page in enumerate(reader.pages, start=1):
                raw_page_text = page.extract_text() or ""
                cleaned = normalize_extracted_text(raw_page_text)
                non_ws = _count_non_whitespace(cleaned)
                total_non_ws += non_ws
                pages.append(
                    ExtractedPage(
                        page_number=page_index,
                        text=cleaned,
                        char_count=len(cleaned),
                        is_empty=(non_ws == 0),
                    )
                )
    except DocumentExtractionError:
        raise
    except (PdfReadError, OSError, ValueError, KeyError, TypeError, AssertionError) as exc:
        raise DocumentExtractionError(
            "PDF file is corrupted or could not be extracted.",
            code="invalid_pdf",
            status_code=400,
        ) from exc

    if total_non_ws < min_extracted_chars:
        raise DocumentExtractionError(
            "No readable text was found in this PDF. It may be a scanned or image-only document.",
            code="no_extractable_text",
            status_code=422,
        )

    return pages


def extract_text_file_page(file_path: Path, *, file_ext: str = ".txt") -> tuple[list[ExtractedPage], dict[str, Any]]:
    """Read and normalize a UTF-8 text/Markdown/CSV file as a single page (page 1)."""
    path = Path(file_path)
    if not path.is_file():
        raise DocumentExtractionError(
            "Stored document file could not be found.",
            code="file_not_found",
            status_code=404,
        )

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise DocumentExtractionError(
            "Stored document file could not be read.",
            code="read_error",
            status_code=500,
        ) from exc

    if b"\x00" in raw_bytes[:1024]:
        raise DocumentExtractionError(
            "Text file appears to contain binary data and cannot be extracted.",
            code="invalid_text_file",
            status_code=400,
        )

    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    had_replacements = False
    try:
        decoded = raw_bytes.decode("utf-8-sig")
        encoding = "utf-8-sig" if has_bom else "utf-8"
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("utf-8", errors="replace")
        encoding = "utf-8-with-replacements"
        had_replacements = True

    ext = file_ext.strip().lower()
    format_metadata: dict[str, Any]
    if ext == ".csv":
        cleaned, format_metadata = _extract_csv_content(decoded)
    elif ext == ".md":
        cleaned = normalize_extracted_text(decoded, preserve_indentation=True)
        format_metadata = {"format_parser": "markdown"}
    else:
        cleaned = normalize_extracted_text(decoded)
        format_metadata = {"format_parser": "text"}

    if _count_non_whitespace(cleaned) == 0:
        raise DocumentExtractionError(
            "Uploaded text file contains no readable text.",
            code="no_extractable_text",
            status_code=422,
        )

    metadata: dict[str, Any] = {
        **format_metadata,
        "encoding": encoding,
        "utf8_bom_detected": has_bom,
        "had_decoding_replacements": had_replacements,
    }
    return [
        ExtractedPage(
            page_number=1,
            text=cleaned,
            char_count=len(cleaned),
            is_empty=False,
        )
    ], metadata


def extract_document_text(
    file_path: Path,
    *,
    document_id: str,
    document_name: str,
    file_ext: str,
    max_pdf_pages: int = 300,
    min_pdf_chars: int = 20,
) -> ExtractedDocument:
    """Extract page-aware text while preserving original document identity and page numbers."""
    ext = file_ext.strip().lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentExtractionError(
            f"Unsupported file type '{ext}'.",
            code="unsupported_file_type",
            status_code=415,
        )

    if ext == ".pdf":
        pages = extract_pdf_pages(
            file_path,
            max_pdf_pages=max_pdf_pages,
            min_extracted_chars=min_pdf_chars,
        )
        metadata: dict[str, Any] = {
            "format_parser": "pypdf",
            "min_pdf_chars": min_pdf_chars,
        }
    else:
        pages, metadata = extract_text_file_page(file_path, file_ext=ext)

    empty_pages = [page.page_number for page in pages if page.is_empty]
    total_chars = sum(page.char_count for page in pages)
    total_non_ws = sum(_count_non_whitespace(page.text) for page in pages)
    extraction_status: Literal["extracted", "partial"] = "partial" if empty_pages else "extracted"
    metadata.update(
        {
            "total_non_whitespace_chars": total_non_ws,
            "empty_page_count": len(empty_pages),
            "non_empty_page_count": len(pages) - len(empty_pages),
        }
    )

    return ExtractedDocument(
        document_id=document_id,
        document_name=document_name,
        file_ext=ext,
        page_count=len(pages),
        pages=pages,
        total_chars=total_chars,
        empty_page_numbers=empty_pages,
        status=extraction_status,
        metadata=metadata,
    )
