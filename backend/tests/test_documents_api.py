"""Tests for secure document upload, indexing orchestration, status, listing, and deletion API."""

from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path
from typing import Sequence

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.db import DocumentDatabase
from backend.app.main import create_app
from backend.app.services.chroma_service import ChromaVectorStore
from backend.app.services.chunking_service import SimpleTokenCounter
from backend.app.services.embedding_service import EmbeddingError
from backend.app.services.storage_service import LocalFileStorage

from .conftest import make_gemini_success, make_settings


class _DeterministicFakeEmbedder:
    """Fast deterministic unit-normalized embedder for API unit tests."""

    def __init__(self, *, should_fail: bool = False, model_name: str = "fake-bge-small") -> None:
        self._should_fail = should_fail
        self._model_name = model_name
        self.calls = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dimension(self) -> int:
        return 8

    @property
    def max_seq_length(self) -> int:
        return 512

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> list[list[float]]:
        self.calls += 1
        if self._should_fail:
            raise EmbeddingError("Simulated embedding failure.", code="embedding_failed", status_code=503)
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            raw = [((b / 127.5) - 1.0) for b in digest[:8]]
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            vectors.append([v / norm for v in raw])
        return vectors


def _make_minimal_pdf_bytes(text: str = "Mathematics Midterm Syllabus Chapter 1 Linear Equations") -> bytes:
    """Build a valid single-page PDF containing extractable text without external tools."""
    safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_content = f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1")

    objects: list[bytes] = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream_content)} >> stream\n".encode("ascii")
            + stream_content
            + b"\nendstream endobj\n"
        ),
    ]

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return buf.getvalue()


def _build_rag_client(
    tmp_path: Path,
    *,
    embedder=None,
    token_counter=None,
    max_upload_file_bytes: int = 1024 * 1024,
    handler=None,
):
    data_dir = tmp_path / "data"
    settings = make_settings(
        data_dir=data_dir,
        max_upload_file_bytes=max_upload_file_bytes,
    )
    db = DocumentDatabase(settings.database_path)
    db.initialize()
    storage = LocalFileStorage(
        settings.uploads_dir,
        max_upload_file_bytes=settings.max_upload_file_bytes,
        max_pdf_pages=settings.max_pdf_pages,
    )
    vector_store = ChromaVectorStore(
        settings.chroma_dir,
        collection_name=settings.chroma_collection_name,
    )
    transport = httpx.MockTransport(handler or (lambda req: make_gemini_success("OK")))
    app = create_app(
        settings=settings,
        gemini_transport=transport,
        document_db=db,
        file_storage=storage,
        vector_store=vector_store,
        embedder=embedder or _DeterministicFakeEmbedder(),
        token_counter=token_counter or SimpleTokenCounter(),
    )
    return TestClient(app), db, storage, vector_store


def test_upload_txt_md_csv_and_pdf_succeeds_without_leaking_paths(tmp_path):
    client, db, storage, vector_store = _build_rag_client(tmp_path)

    uploads = [
        ("notes.txt", b"Photosynthesis converts light energy into chemical energy.", "text/plain"),
        ("outline.md", b"# Biology\n\n- Cell division\n- Mitosis phases", "text/markdown"),
        ("grades.csv", b"Subject,Score\nMath,85\nScience,90\n", "text/csv"),
        ("syllabus.pdf", _make_minimal_pdf_bytes("Exam schedule: Algebra midterm on May 12."), "application/pdf"),
    ]

    for filename, content, mime in uploads:
        resp = client.post("/api/documents", files={"file": (filename, content, mime)})
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["duplicate"] is False
        assert body["vector_count"] >= 1

        doc = body["document"]
        assert doc["original_name"] == filename
        assert doc["status"] == "ready"
        assert doc["stage"] == "completed"
        assert doc["page_count"] == 1
        assert doc["child_chunk_count"] == body["vector_count"]

        # Never expose internal stored filename or filesystem paths.
        assert "stored_name" not in doc
        assert "storage_path" not in doc
        assert str(tmp_path) not in resp.text

        assert vector_store.count_document_vectors(doc["id"]) == body["vector_count"]

    listing = client.get("/api/documents")
    assert listing.status_code == 200
    assert listing.json()["total"] == 4


def test_rejects_unsupported_fake_pdf_and_oversized_files(tmp_path):
    client, _, _, _ = _build_rag_client(tmp_path, max_upload_file_bytes=2048)

    bad_ext = client.post(
        "/api/documents",
        files={"file": ("malware.exe", b"MZ\x90\x00", "application/octet-stream")},
    )
    assert bad_ext.status_code == 415
    assert bad_ext.json()["code"] == "unsupported_file_type"

    fake_pdf = client.post(
        "/api/documents",
        files={"file": ("fake.pdf", b"not really a pdf document", "application/pdf")},
    )
    assert fake_pdf.status_code == 415
    assert fake_pdf.json()["code"] == "invalid_pdf_signature"

    oversized = client.post(
        "/api/documents",
        files={"file": ("big.txt", b"a" * 3000, "text/plain")},
    )
    assert oversized.status_code == 413
    assert oversized.json()["code"] == "file_too_large"


def test_duplicate_upload_returns_existing_without_duplicate_vectors(tmp_path):
    client, db, _, vector_store = _build_rag_client(tmp_path)
    content = b"Quadratic equations have the standard form ax^2 + bx + c = 0."

    first = client.post("/api/documents", files={"file": ("algebra.txt", content, "text/plain")})
    assert first.status_code == 201
    doc_id = first.json()["document"]["id"]
    vec_count = first.json()["vector_count"]

    second = client.post("/api/documents", files={"file": ("algebra-copy.txt", content, "text/plain")})
    assert second.status_code == 200
    body = second.json()
    assert body["duplicate"] is True
    assert body["document"]["id"] == doc_id
    assert body["vector_count"] == vec_count

    assert db.count_documents() == 1
    assert vector_store.collection_count() == vec_count


def test_failed_indexing_marks_failed_and_retries_cleanly(tmp_path):
    failing_embedder = _DeterministicFakeEmbedder(should_fail=True)
    client, db, _, vector_store = _build_rag_client(tmp_path, embedder=failing_embedder)
    content = b"Linear equations describe straight lines with constant slope."

    failed_resp = client.post("/api/documents", files={"file": ("lines.txt", content, "text/plain")})
    assert failed_resp.status_code == 503
    assert failed_resp.json()["code"] == "embedding_failed"

    docs = db.list_documents()
    assert len(docs) == 1
    doc_id = docs[0].id
    assert docs[0].status == "failed"
    assert vector_store.count_document_vectors(doc_id) == 0

    # Swap embedder back to working and retry via re-upload.
    client.app.state.embedder = _DeterministicFakeEmbedder(should_fail=False)
    retry_resp = client.post("/api/documents", files={"file": ("lines.txt", content, "text/plain")})
    assert retry_resp.status_code == 200
    retry_body = retry_resp.json()
    assert retry_body["duplicate"] is True
    assert retry_body["document"]["id"] == doc_id
    assert retry_body["document"]["status"] == "ready"
    assert retry_body["vector_count"] >= 1
    assert vector_store.count_document_vectors(doc_id) == retry_body["vector_count"]

    # Explicit reindex endpoint also works cleanly without duplicate vectors.
    reindex_resp = client.post(f"/api/documents/{doc_id}/reindex")
    assert reindex_resp.status_code == 200
    assert reindex_resp.json()["document"]["status"] == "ready"
    assert vector_store.count_document_vectors(doc_id) == retry_body["vector_count"]


def test_delete_cleans_up_sqlite_chroma_and_stored_file(tmp_path):
    client, db, storage, vector_store = _build_rag_client(tmp_path)
    resp = client.post(
        "/api/documents",
        files={"file": ("cleanup.txt", b"Water boils at 100 degrees Celsius at sea level.", "text/plain")},
    )
    assert resp.status_code == 201
    doc_id = resp.json()["document"]["id"]
    record = db.get_document(doc_id)
    assert record is not None
    stored_path = storage.resolve_path(record.stored_name)
    assert stored_path.exists()
    assert vector_store.count_document_vectors(doc_id) >= 1

    del_resp = client.delete(f"/api/documents/{doc_id}")
    assert del_resp.status_code == 200
    del_body = del_resp.json()
    assert del_body["deleted"] is True
    assert del_body["vectors_deleted"] >= 1
    assert del_body["file_deleted"] is True

    assert db.get_document(doc_id) is None
    assert db.list_parent_chunks(doc_id) == []
    assert db.list_child_chunks(doc_id) == []
    assert vector_store.count_document_vectors(doc_id) == 0
    assert not stored_path.exists()


def test_document_owner_workspace_isolation_and_invalid_id(tmp_path):
    client, _, _, _ = _build_rag_client(tmp_path)

    upload = client.post(
        "/api/documents",
        data={"owner_id": "owner_a", "workspace_id": "ws_a"},
        files={"file": ("private.txt", b"Confidential grade note for owner A only.", "text/plain")},
    )
    assert upload.status_code == 201
    doc_id = upload.json()["document"]["id"]

    # Other owner/workspace cannot list, get, reindex, or delete.
    assert client.get("/api/documents", params={"owner_id": "owner_b", "workspace_id": "ws_a"}).json()["total"] == 0
    assert client.get(f"/api/documents/{doc_id}", params={"owner_id": "owner_b", "workspace_id": "ws_a"}).status_code == 404
    assert client.post(f"/api/documents/{doc_id}/reindex", params={"owner_id": "owner_a", "workspace_id": "ws_b"}).status_code == 404
    assert client.delete(f"/api/documents/{doc_id}", params={"owner_id": "owner_b", "workspace_id": "ws_b"}).status_code == 404

    # Invalid UUID format rejected safely.
    assert client.get("/api/documents/not-a-uuid").status_code == 400
    assert client.delete("/api/documents/../../etc/passwd").status_code in {400, 404}
