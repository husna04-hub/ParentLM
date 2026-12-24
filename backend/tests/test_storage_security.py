"""Security and validation tests for local document storage."""

from __future__ import annotations

import hashlib
import io
import uuid

import pytest
from pypdf import PdfWriter

from backend.app.services.storage_service import (
    LocalFileStorage,
    StorageValidationError,
    sanitize_original_filename,
)


def _make_pdf_bytes(num_pages: int = 2) -> bytes:
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_encrypted_pdf_bytes(password: str = "secret123") -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt(password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_save_valid_pdf_uses_uuid_filename_and_preserves_metadata(tmp_path):
    storage = LocalFileStorage(tmp_path / "uploads", max_pdf_pages=10)
    raw = _make_pdf_bytes(num_pages=3)

    stored = storage.save_stream(io.BytesIO(raw), original_filename="Physics Syllabus.pdf")

    assert stored.original_name == "Physics Syllabus.pdf"
    assert stored.stored_name == f"{stored.document_id}.pdf"
    assert stored.content_type == "application/pdf"
    assert stored.file_ext == ".pdf"
    assert stored.page_count == 3
    assert stored.file_size_bytes == len(raw)
    assert stored.sha256_hash == hashlib.sha256(raw).hexdigest()
    assert stored.storage_path.exists()
    assert stored.storage_path.parent == storage.uploads_dir
    assert "Physics" not in stored.stored_name


def test_save_valid_text_md_csv_files(tmp_path):
    storage = LocalFileStorage(tmp_path / "uploads")
    for name, content, expected_mime in [
        ("notes.txt", b"Algebra chapter 1 notes", "text/plain"),
        ("outline.md", b"# Midterm\n- Motion", "text/markdown"),
        ("grades.csv", b"subject,score\nMath,85\n", "text/csv"),
    ]:
        stored = storage.save_stream(io.BytesIO(content), original_filename=name)
        assert stored.content_type == expected_mime
        assert stored.page_count == 1
        assert stored.storage_path.read_bytes() == content


@pytest.mark.parametrize(
    "raw_name,expected_display,expected_ext",
    [
        ("../../etc/passwd.pdf", "passwd.pdf", ".pdf"),
        (r"C:\Windows\System32\report.pdf", "report.pdf", ".pdf"),
        ("folder/sub\\Exam\x00Schedule.PDF", "ExamSchedule.pdf", ".pdf"),
        ("CON.pdf", "_CON.pdf", ".pdf"),
        ("note\u202e.txt", "note.txt", ".txt"),
        ("गणित_रिपोर्ट.pdf", "गणित_रिपोर्ट.pdf", ".pdf"),
        ("   trailing.pdf...   ", "trailing.pdf", ".pdf"),
    ],
)
def test_sanitize_original_filename_blocks_traversal_and_special_chars(raw_name, expected_display, expected_ext):
    display, ext = sanitize_original_filename(raw_name)
    assert display == expected_display
    assert ext == expected_ext
    assert "/" not in display
    assert "\\" not in display
    assert ".." not in display
    assert "\x00" not in display


def test_rejects_unsupported_extensions_and_empty_files(tmp_path):
    storage = LocalFileStorage(tmp_path / "uploads")

    with pytest.raises(StorageValidationError) as exc_info:
        storage.save_stream(io.BytesIO(b"MZbinary"), original_filename="malware.exe")
    assert exc_info.value.code == "unsupported_file_type"
    assert exc_info.value.status_code == 415

    with pytest.raises(StorageValidationError) as exc_info:
        storage.save_stream(io.BytesIO(b""), original_filename="empty.pdf")
    assert exc_info.value.code == "empty_file"


def test_rejects_spoofed_pdf_magic_bytes_and_binary_text_file(tmp_path):
    storage = LocalFileStorage(tmp_path / "uploads")

    with pytest.raises(StorageValidationError) as exc_info:
        storage.save_stream(io.BytesIO(b"MZ\x90\x00not a real pdf"), original_filename="fake.pdf")
    assert exc_info.value.code == "invalid_pdf_signature"
    assert exc_info.value.status_code == 415

    with pytest.raises(StorageValidationError) as exc_info:
        storage.save_stream(io.BytesIO(b"hello\x00world"), original_filename="fake.txt")
    assert exc_info.value.code == "invalid_text_file"

    # No orphaned files left in uploads_dir after rejected uploads.
    assert list(storage.uploads_dir.iterdir()) == []


def test_rejects_corrupted_encrypted_and_over_page_limit_pdfs(tmp_path):
    storage = LocalFileStorage(tmp_path / "uploads", max_pdf_pages=2)

    with pytest.raises(StorageValidationError) as exc_info:
        storage.save_stream(io.BytesIO(b"%PDF-1.4\ncorrupted garbage"), original_filename="broken.pdf")
    assert exc_info.value.code == "invalid_pdf"

    with pytest.raises(StorageValidationError) as exc_info:
        storage.save_stream(io.BytesIO(_make_encrypted_pdf_bytes()), original_filename="locked.pdf")
    assert exc_info.value.code == "pdf_encrypted"

    with pytest.raises(StorageValidationError) as exc_info:
        storage.save_stream(io.BytesIO(_make_pdf_bytes(num_pages=3)), original_filename="huge.pdf")
    assert exc_info.value.code == "too_many_pages"
    assert exc_info.value.status_code == 413

    assert list(storage.uploads_dir.iterdir()) == []


def test_enforces_streaming_file_size_limit_with_no_leftover_temp_files(tmp_path):
    storage = LocalFileStorage(tmp_path / "uploads", max_upload_file_bytes=2048)
    oversized = b"A" * 5000

    with pytest.raises(StorageValidationError) as exc_info:
        storage.save_stream(io.BytesIO(oversized), original_filename="big.txt")
    assert exc_info.value.code == "file_too_large"
    assert exc_info.value.status_code == 413
    assert "KB" in exc_info.value.message
    assert list(storage.uploads_dir.iterdir()) == []


def test_resolve_path_and_delete_block_traversal(tmp_path):
    storage = LocalFileStorage(tmp_path / "uploads")
    storage.ensure_dir()

    for bad_name in [
        "../secret.pdf",
        "..\\secret.pdf",
        "not-a-uuid.pdf",
        f"{uuid.uuid4()}.exe",
        f"{uuid.uuid4()}.pdf/extra",
    ]:
        with pytest.raises(StorageValidationError):
            storage.resolve_path(bad_name)

    stored = storage.save_stream(io.BytesIO(b"hello world"), original_filename="safe.txt")
    assert storage.delete_file(stored.stored_name) is True
    assert not stored.storage_path.exists()
    assert storage.delete_file(stored.stored_name) is False
