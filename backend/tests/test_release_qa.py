"""Milestone 7 release-readiness QA tests covering restart persistence, recovery, and security."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from backend.app.db import DocumentDatabase
from backend.app.main import create_app
from backend.app.services.chroma_service import ChromaVectorStore

from .conftest import FAKE_TEST_KEY, make_gemini_success, make_settings


def test_app_version_and_restart_persistence_with_real_embeddings(tmp_path: Path):
    data_dir = tmp_path / "runtime_data"
    settings = make_settings(
        data_dir=data_dir,
        rag_enabled=True,
        rag_min_similarity=0.45,
        rag_top_k=4,
        rag_candidate_k=8,
    )

    # First backend instance: upload two documents.
    app1 = create_app(
        settings=settings,
        gemini_transport=httpx.MockTransport(lambda req: make_gemini_success("ok")),
    )
    with TestClient(app1) as client1:
        health = client1.get("/api/health")
        assert health.status_code == 200
        assert health.json()["version"] == "2.0.0"

        doc_a = client1.post(
            "/api/documents",
            files={
                "file": (
                    "physics_notes.md",
                    b"# Forces\n\nNewton's second law states that force equals mass times acceleration (F = m * a).",
                    "text/markdown",
                )
            },
        )
        assert doc_a.status_code == 201
        doc_a_id = doc_a.json()["document"]["id"]

        doc_b = client1.post(
            "/api/documents",
            files={
                "file": (
                    "scores.csv",
                    b"Subject,Score\nMathematics,78\nBiology,91\n",
                    "text/csv",
                )
            },
        )
        assert doc_b.status_code == 201
        doc_b_id = doc_b.json()["document"]["id"]

    # Second backend instance (simulates full server restart on same persistent data_dir).
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return make_gemini_success("Newton's second law is F = m * a (physics_notes.md, page 1).")

    app2 = create_app(
        settings=settings,
        gemini_transport=httpx.MockTransport(handler),
    )
    with TestClient(app2) as client2:
        listing = client2.get("/api/documents")
        assert listing.status_code == 200
        ids = {d["id"] for d in listing.json()["documents"]}
        assert ids == {doc_a_id, doc_b_id}
        assert str(tmp_path) not in listing.text

        chat_resp = client2.post(
            "/api/chat",
            json={"message": "What is Newton's second law?"},
        )
        assert chat_resp.status_code == 200
        body = chat_resp.json()
        assert body["rag_used"] is True
        assert body["has_sufficient_evidence"] is True
        assert any(c["document_id"] == doc_a_id and c["page_number"] == 1 for c in body["citations"])
        assert "mass times acceleration" in captured["body"]["systemInstruction"]["parts"][0]["text"]
        assert FAKE_TEST_KEY not in chat_resp.text


def test_startup_lifespan_recovers_interrupted_document_and_partial_vectors(tmp_path: Path):
    data_dir = tmp_path / "recovery_data"
    settings = make_settings(data_dir=data_dir)
    db = DocumentDatabase(settings.database_path)
    db.initialize()
    store = ChromaVectorStore(
        settings.chroma_dir,
        collection_name=settings.chroma_collection_name,
    )

    stuck_id = str(uuid.uuid4())
    db.create_document(
        document_id=stuck_id,
        original_name="crashed.txt",
        stored_name=f"{stuck_id}.txt",
        content_type="text/plain",
        file_ext=".txt",
        file_size_bytes=42,
        sha256_hash="0" * 64,
        status="processing",
        stage="embedding",
    )
    # Seed a partial vector that would be orphaned without recovery.
    store.upsert_vectors(
        ids=[f"{stuck_id}:p1:child0"],
        embeddings=[[1.0, 0.0, 0.0, 0.0]],
        documents=["Partial text"],
        metadatas=[
            {
                "document_id": stuck_id,
                "document_name": "crashed.txt",
                "child_chunk_id": f"{stuck_id}:p1:child0",
                "parent_chunk_id": f"{stuck_id}:p1:parent0",
                "page_number": 1,
                "child_index": 0,
                "owner_id": "local",
                "workspace_id": "default",
                "embedding_model": settings.embedding_model,
            }
        ],
    )
    assert store.count_document_vectors(stuck_id) == 1

    app = create_app(settings=settings)
    with TestClient(app) as client:
        resp = client.get(f"/api/documents/{stuck_id}")
        assert resp.status_code == 200
        doc = resp.json()
        assert doc["status"] == "failed"
        assert doc["error_code"] == "interrupted"

    assert store.count_document_vectors(stuck_id) == 0


def test_frontend_delete_confirmation_and_release_protections(tmp_path: Path):
    settings = make_settings(data_dir=tmp_path / "ui_data")
    app = create_app(settings=settings)
    with TestClient(app) as client:
        html = client.get("/").text

    assert "window.confirm(" in html
    assert "DOMPurify.sanitize(rawHtml, DOMPURIFY_CONFIG)" in html
    assert "ALLOW_DATA_ATTR: false" in html
    assert "document.createTextNode(`${docName} (p. ${pageNum})`)" in html
    assert "breaks: false" in html
    assert "gfm: true" in html
    assert ".prose .table-wrapper" in html
