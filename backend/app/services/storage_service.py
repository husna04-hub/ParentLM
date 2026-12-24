"""Secure local file storage and upload validation for ParentLM documents."""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional

from pypdf import PdfReader
from pypdf.errors import PdfReadError

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
}

_PDF_MAGIC = b"%PDF-"
_PDF_MAGIC_SEARCH_BYTES = 1024
_READ_CHUNK_BYTES = 64 * 1024
_MAX_DISPLAY_NAME_LENGTH = 255
_CONTROL_AND_BIDI_RE = re.compile(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]")
_STORED_NAME_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\.(pdf|txt|md|csv)$")
_WINDOWS_DRIVE_RE = re.compile(r"^[a-zA-Z]:")
_WINDOWS_RESERVED_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)


class StorageError(Exception):
    """Base error for secure file storage operations."""

    def __init__(self, message: str, *, code: str = "storage_error", status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class StorageValidationError(StorageError):
    """Raised when an uploaded file fails security or format validation."""

    def __init__(self, message: str, *, code: str = "invalid_file", status_code: int = 400) -> None:
        super().__init__(message, code=code, status_code=status_code)


@dataclass(frozen=True)
class StoredFile:
    """Metadata produced after validating and persisting a file safely to disk."""

    document_id: str
    original_name: str
    stored_name: str
    content_type: str
    file_ext: str
    file_size_bytes: int
    sha256_hash: str
    page_count: int
    storage_path: Path


def sanitize_original_filename(raw_name: str) -> tuple[str, str]:
    """Return `(safe_display_name, canonical_ext)` without allowing path components."""
    if raw_name is None:
        raise StorageValidationError("Filename is required.", code="missing_filename")

    cleaned = _CONTROL_AND_BIDI_RE.sub("", str(raw_name)).strip()
    if not cleaned:
        raise StorageValidationError("Filename cannot be empty.", code="missing_filename")

    # Handle both POSIX and Windows separators regardless of host OS.
    basename = cleaned.replace("\\", "/").split("/")[-1].strip()
    basename = _WINDOWS_DRIVE_RE.sub("", basename).strip()
    if not basename or basename in {".", ".."}:
        raise StorageValidationError("Invalid filename.", code="invalid_filename")

    # Guard against trailing dots/spaces (Windows silently strips them).
    basename = basename.rstrip(". ")
    if not basename:
        raise StorageValidationError("Invalid filename.", code="invalid_filename")

    stem, ext = os.path.splitext(basename)
    ext = ext.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise StorageValidationError(
            f"Unsupported file type '{ext or 'unknown'}'. Allowed types: PDF, TXT, MD, CSV.",
            code="unsupported_file_type",
            status_code=415,
        )

    safe_stem = re.sub(r'[<>:"|?*]', "_", stem).strip(" .")
    if not safe_stem:
        safe_stem = "document"
    if safe_stem.upper() in _WINDOWS_RESERVED_STEMS:
        safe_stem = f"_{safe_stem}"

    max_stem_len = _MAX_DISPLAY_NAME_LENGTH - len(ext)
    if len(safe_stem) > max_stem_len:
        safe_stem = safe_stem[:max_stem_len].rstrip(" .") or "document"

    return f"{safe_stem}{ext}", ext


def _validate_stored_name(stored_name: str) -> str:
    cleaned = str(stored_name).strip()
    if not _STORED_NAME_RE.match(cleaned):
        raise StorageValidationError("Invalid stored filename.", code="invalid_stored_name")
    return cleaned


def _inspect_pdf_structure(file_path: Path, *, max_pdf_pages: int) -> int:
    """Validate PDF structure and page limit without performing text extraction."""
    try:
        with file_path.open("rb") as fh:
            reader = PdfReader(fh, strict=False)
            if reader.is_encrypted:
                # Reject password-protected PDFs rather than guessing credentials.
                decrypt_result = reader.decrypt("")
                if not decrypt_result:
                    raise StorageValidationError(
                        "Encrypted or password-protected PDFs are not supported.",
                        code="pdf_encrypted",
                        status_code=400,
                    )
            page_count = len(reader.pages)
    except StorageValidationError:
        raise
    except (PdfReadError, OSError, ValueError, KeyError, TypeError) as exc:
        raise StorageValidationError(
            "Uploaded PDF is corrupted or cannot be parsed.",
            code="invalid_pdf",
            status_code=400,
        ) from exc

    if page_count <= 0:
        raise StorageValidationError(
            "Uploaded PDF contains no pages.",
            code="empty_pdf",
            status_code=400,
        )
    if page_count > max_pdf_pages:
        raise StorageValidationError(
            f"PDF exceeds the maximum allowed limit of {max_pdf_pages} pages.",
            code="too_many_pages",
            status_code=413,
        )
    return page_count


def _validate_text_file_header(header: bytes) -> None:
    if b"\x00" in header:
        raise StorageValidationError(
            "Text file appears to contain binary data and was rejected.",
            code="invalid_text_file",
            status_code=400,
        )


def _unlink_quietly(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def _format_size_limit(num_bytes: int) -> str:
    mb = 1024 * 1024
    if num_bytes >= mb and num_bytes % mb == 0:
        return f"{num_bytes // mb} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} bytes"


class LocalFileStorage:
    """Stores validated uploads safely under a confined local directory using UUID names."""

    def __init__(
        self,
        uploads_dir: Path,
        *,
        max_upload_file_bytes: int = 20 * 1024 * 1024,
        max_pdf_pages: int = 300,
    ) -> None:
        self._uploads_dir = Path(uploads_dir).resolve()
        self._max_upload_file_bytes = max_upload_file_bytes
        self._max_pdf_pages = max_pdf_pages

    @property
    def uploads_dir(self) -> Path:
        return self._uploads_dir

    def ensure_dir(self) -> None:
        self._uploads_dir.mkdir(parents=True, exist_ok=True)

    def resolve_path(self, stored_name: str) -> Path:
        """Resolve a stored UUID filename and strictly assert containment in uploads_dir."""
        safe_stored_name = _validate_stored_name(stored_name)
        candidate = (self._uploads_dir / safe_stored_name).resolve()
        if not candidate.is_relative_to(self._uploads_dir):
            raise StorageValidationError("Path traversal attempt rejected.", code="invalid_path")
        return candidate

    def save_stream(
        self,
        stream: BinaryIO,
        *,
        original_filename: str,
        document_id: Optional[str] = None,
    ) -> StoredFile:
        """Validate and atomically save an uploaded file stream to local storage."""
        display_name, ext = sanitize_original_filename(original_filename)
        content_type = ALLOWED_EXTENSIONS[ext]

        if document_id is None:
            doc_id = str(uuid.uuid4())
        else:
            try:
                doc_id = str(uuid.UUID(str(document_id).strip(), version=4))
            except (ValueError, AttributeError) as exc:
                raise StorageValidationError("Invalid document ID.", code="invalid_document_id") from exc

        stored_name = _validate_stored_name(f"{doc_id}{ext}")
        self.ensure_dir()

        final_path = self.resolve_path(stored_name)
        temp_path = (self._uploads_dir / f".tmp_{doc_id}_{uuid.uuid4().hex}").resolve()
        if not temp_path.is_relative_to(self._uploads_dir):
            raise StorageValidationError("Path traversal attempt rejected.", code="invalid_path")

        hasher = hashlib.sha256()
        total_bytes = 0
        header_buffer = bytearray()

        try:
            with temp_path.open("wb") as out:
                while True:
                    chunk = stream.read(_READ_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > self._max_upload_file_bytes:
                        raise StorageValidationError(
                            f"File exceeds the maximum allowed size of "
                            f"{_format_size_limit(self._max_upload_file_bytes)}.",
                            code="file_too_large",
                            status_code=413,
                        )
                    if len(header_buffer) < _PDF_MAGIC_SEARCH_BYTES:
                        need = _PDF_MAGIC_SEARCH_BYTES - len(header_buffer)
                        header_buffer.extend(chunk[:need])
                    hasher.update(chunk)
                    out.write(chunk)

            if total_bytes == 0:
                raise StorageValidationError("Uploaded file is empty.", code="empty_file", status_code=400)

            header_bytes = bytes(header_buffer)
            if ext == ".pdf":
                if _PDF_MAGIC not in header_bytes:
                    raise StorageValidationError(
                        "File does not appear to be a valid PDF document.",
                        code="invalid_pdf_signature",
                        status_code=415,
                    )
                page_count = _inspect_pdf_structure(temp_path, max_pdf_pages=self._max_pdf_pages)
            else:
                _validate_text_file_header(header_bytes)
                page_count = 1

            os.replace(temp_path, final_path)
        except Exception:
            _unlink_quietly(temp_path)
            raise

        return StoredFile(
            document_id=doc_id,
            original_name=display_name,
            stored_name=stored_name,
            content_type=content_type,
            file_ext=ext,
            file_size_bytes=total_bytes,
            sha256_hash=hasher.hexdigest(),
            page_count=page_count,
            storage_path=final_path,
        )

    def delete_file(self, stored_name: str) -> bool:
        """Delete a stored file safely; returns False if it did not exist."""
        target = self.resolve_path(stored_name)
        if not target.exists():
            return False
        target.unlink()
        return True
