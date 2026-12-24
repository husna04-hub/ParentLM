"""Tests for idempotent embedding & ChromaDB indexing pipeline and recovery."""

from __future__ import annotations

import io
import math
import uuid

import pytest

from backend.app.db import DocumentDatabase
from backend.app.services.chroma_service import ChromaStoreError, ChromaVectorStore
from backend.app.services.chunking_service import SimpleTokenCounter
from backend.app.services.document_processor import process_document_chunks
from backend.app.services.embedding_service import EmbeddingError, LocalEmbeddingService
from backend.app.services.indexing_service import (
    IndexingError,
    check_index_consistency,
    delete_document_index,
    index_document,
    recover_interrupted_indexing,
    reindex_document,
)
from backend.app.services.storage_service import LocalFileStorage

from .conftest import make_settings
from .test_pdf_extractor import build_text_pdf_bytes


class _DeterministicEmbedder:
    def __init__(self, *, dim: int = 8, fail_on_call: int | None = None, model_name: str = "BAAI/bge-small-en-v1.5"):
        self._dim = dim
        self._fail_on_call = fail_on_call
        self._model_name = model_name
        self.call_count = 0
        self.seen_texts: list[str] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dimension(self) -> int:
        return self._dim

    @property
    def max_seq_length(self) -> int:
        return 512

    def embed_texts(self, texts, *, batch_size: int = 32) -> list[list[float]]:
        self.call_count += 1
        if self._fail_on_call is not None and self.call_count == self._fail_on_call:
            raise EmbeddingError("Simulated embedding failure.", code="embedding_generation_failed")
        vectors = []
        for idx, text in enumerate(texts):
            self.seen_texts.append(text)
            raw = [0.0] * self._dim
            raw[idx % self._dim] = 1.0
            raw[(len(text) + idx) % self._dim] += 0.25
            norm = math.sqrt(sum(v * v for v in raw))
            vectors.append([v / norm for v in raw])
        return vectors


def _setup_env(tmp_path, *, batch_size: int = 2):
    settings = make_settings(data_dir=tmp_path / "data", embedding_batch_size=batch_size)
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
        distance_metric="cosine",
    )
    vector_store.initialize()
    return settings, db, storage, vector_store


def _store_and_chunk(db, storage, settings, data: bytes, filename: str, *, owner_id: str = "local", workspace_id: str = "default"):
    stored = storage.save_stream(io.BytesIO(data), original_filename=filename)
    db.create_document(
        document_id=stored.document_id,
        original_name=stored.original_name,
        stored_name=stored.stored_name,
        content_type=stored.content_type,
        file_ext=stored.file_ext,
        file_size_bytes=stored.file_size_bytes,
        sha256_hash=stored.sha256_hash,
        page_count=stored.page_count,
        owner_id=owner_id,
        workspace_id=workspace_id,
    )
    updated, chunked = process_document_chunks(
        document_id=stored.document_id,
        db=db,
        storage=storage,
        settings=settings,
        token_counter=SimpleTokenCounter(),
    )
    return updated, chunked


def test_successful_indexing_embeds_children_only_and_preserves_metadata(tmp_path):
    settings, db, storage, vector_store = _setup_env(tmp_path, batch_size=2)
    pdf_bytes = build_text_pdf_bytes(
        [
            "Mathematics Midterm covers linear equations and polynomials.",
            "Science Lab covers photosynthesis, chlorophyll, and respiration.",
            "History Unit covers the Renaissance and Industrial Revolution.",
        ]
    )
    doc, chunked = _store_and_chunk(db, storage, settings, pdf_bytes, "Syllabus.pdf", owner_id="parent-1", workspace_id="term-1")
    embedder = _DeterministicEmbedder()

    result = index_document(
        document_id=doc.id,
        db=db,
        vector_store=vector_store,
        settings=settings,
        embedder=embedder,
        chunked_document=chunked,
    )

    assert result.document.status == "ready"
    assert result.document.stage == "completed"
    assert result.document.indexed_at is not None
    assert result.vector_count == 3
    assert result.child_chunk_count == 3
    assert result.parent_chunk_count == 3
    assert result.reindexed is False
    assert result.stale_vectors_removed == 0
    assert embedder.call_count == 2  # batch_size=2 over 3 children -> 2 batches

    records = vector_store.get_document_vectors(doc.id, owner_id="parent-1", workspace_id="term-1")
    assert len(records) == 3
    for record, child in zip(records, chunked.children):
        assert record.id == child.id
        assert record.document == child.content
        assert record.metadata == {
            "document_id": doc.id,
            "document_name": "Syllabus.pdf",
            "child_chunk_id": child.id,
            "parent_chunk_id": child.parent_chunk_id,
            "page_number": child.page_number,
            "child_index": child.child_index,
            "owner_id": "parent-1",
            "workspace_id": "term-1",
            "embedding_model": settings.embedding_model,
        }

    assert check_index_consistency(db=db, vector_store=vector_store) == []
    vector_store.close()


def test_idempotent_reindexing_and_explicit_rebuild_create_no_duplicates(tmp_path):
    settings, db, storage, vector_store = _setup_env(tmp_path)
    doc, chunked = _store_and_chunk(db, storage, settings, b"Physics: Force equals mass times acceleration.", "physics.txt")
    embedder = _DeterministicEmbedder()

    first = index_document(document_id=doc.id, db=db, vector_store=vector_store, settings=settings, embedder=embedder, chunked_document=chunked)
    second = index_document(document_id=doc.id, db=db, vector_store=vector_store, settings=settings, embedder=embedder, chunked_document=chunked)
    third = reindex_document(document_id=doc.id, db=db, vector_store=vector_store, settings=settings, embedder=embedder, chunked_document=chunked)

    assert first.reindexed is False
    assert second.reindexed is True
    assert third.reindexed is True
    assert vector_store.collection_count() == 1
    assert delete_document_index(document_id=doc.id, vector_store=vector_store) == 1
    assert check_index_consistency(db=db, vector_store=vector_store) == [
        {"document_id": doc.id, "expected_vectors": 1, "actual_vectors": 0}
    ]
    vector_store.close()


def test_missing_chunks_and_parent_slice_fallback(tmp_path):
    settings, db, storage, vector_store = _setup_env(tmp_path)
    doc_id = str(uuid.uuid4())
    db.create_document(
        document_id=doc_id,
        original_name="empty.txt",
        stored_name=f"{doc_id}.txt",
        content_type="text/plain",
        file_ext=".txt",
        file_size_bytes=10,
        sha256_hash="e" * 64,
        page_count=1,
    )
    with pytest.raises(IndexingError) as exc:
        index_document(document_id=doc_id, db=db, vector_store=vector_store, settings=settings, embedder=_DeterministicEmbedder())
    assert exc.value.code == "missing_chunks"
    assert db.get_document(doc_id).status == "failed"

    # Single-parent chunk text can be safely verified from parent.content when storage is absent.
    doc, _ = _store_and_chunk(db, storage, settings, b"Biology notes about cell membranes and osmosis.", "bio.txt")
    res = index_document(document_id=doc.id, db=db, vector_store=vector_store, settings=settings, embedder=_DeterministicEmbedder())
    assert res.document.status == "ready"
    assert res.vector_count == 1
    vector_store.close()


def test_failure_rollbacks_for_embedding_chroma_and_sqlite(tmp_path, monkeypatch):
    settings, db, storage, vector_store = _setup_env(tmp_path, batch_size=1)
    pdf_bytes = build_text_pdf_bytes(["Page one academic notes text.", "Page two academic notes text."])
    doc, chunked = _store_and_chunk(db, storage, settings, pdf_bytes, "fail_cases.pdf")

    # 1) Embedding fails on second batch -> first batch rolled back from ChromaDB, SQLite marked failed.
    with pytest.raises(EmbeddingError):
        index_document(
            document_id=doc.id,
            db=db,
            vector_store=vector_store,
            settings=settings,
            embedder=_DeterministicEmbedder(fail_on_call=2),
            chunked_document=chunked,
        )
    assert vector_store.count_document_vectors(doc.id) == 0
    assert db.get_document(doc.id).status == "failed"
    assert db.get_document(doc.id).error_code == "embedding_generation_failed"

    # 2) ChromaDB upsert fails -> SQLite marked failed, no vectors left behind.
    def _broken_upsert(**kwargs):
        raise ChromaStoreError("Simulated disk error.", code="chroma_upsert_failed")

    monkeypatch.setattr(vector_store, "upsert_vectors", _broken_upsert)
    with pytest.raises(ChromaStoreError):
        index_document(
            document_id=doc.id,
            db=db,
            vector_store=vector_store,
            settings=settings,
            embedder=_DeterministicEmbedder(),
            chunked_document=chunked,
        )
    assert db.get_document(doc.id).status == "failed"
    assert db.get_document(doc.id).error_code == "chroma_upsert_failed"
    monkeypatch.undo()

    # 3) SQLite final status update fails AFTER ChromaDB upsert -> compensating rollback clears vectors.
    real_update = db.update_document_status

    def _fail_on_ready(doc_id, **kwargs):
        if kwargs.get("status") == "ready":
            raise RuntimeError("Simulated SQLite write lock")
        return real_update(doc_id, **kwargs)

    monkeypatch.setattr(db, "update_document_status", _fail_on_ready)
    with pytest.raises(IndexingError) as exc:
        index_document(
            document_id=doc.id,
            db=db,
            vector_store=vector_store,
            settings=settings,
            embedder=_DeterministicEmbedder(),
            chunked_document=chunked,
        )
    assert exc.value.code == "sqlite_status_update_failed"
    assert vector_store.count_document_vectors(doc.id) == 0
    monkeypatch.undo()
    assert db.get_document(doc.id).status == "failed"
    assert db.get_document(doc.id).error_code == "sqlite_status_update_failed"
    vector_store.close()


def test_recover_interrupted_indexing_removes_partial_vectors(tmp_path):
    settings, db, storage, vector_store = _setup_env(tmp_path)
    doc, chunked = _store_and_chunk(db, storage, settings, b"Chemistry periodic table study notes.", "chem.txt")
    index_document(document_id=doc.id, db=db, vector_store=vector_store, settings=settings, embedder=_DeterministicEmbedder(), chunked_document=chunked)
    # Simulate server crash mid-reindexing.
    db.update_document_status(doc.id, status="processing", stage="embedding")
    assert vector_store.count_document_vectors(doc.id) == 1

    recovered = recover_interrupted_indexing(db=db, vector_store=vector_store)
    assert recovered == 1
    assert vector_store.count_document_vectors(doc.id) == 0
    assert db.get_document(doc.id).status == "failed"
    assert db.get_document(doc.id).error_code == "interrupted"
    vector_store.close()


def test_end_to_end_real_cached_model_and_persistent_chromadb(tmp_path):
    settings, db, storage, vector_store = _setup_env(tmp_path, batch_size=4)
    embedder = LocalEmbeddingService(settings.embedding_model, device="cpu", local_files_only=True)
    try:
        embedder.embedding_dimension
    except EmbeddingError as exc:
        if exc.code == "embedding_model_unavailable":
            pytest.skip("Local BAAI/bge-small-en-v1.5 model cache not available.")
        raise

    pdf_bytes = build_text_pdf_bytes(
        [
            "Term 1 Mathematics Report: Algebra 88/100, Geometry 91/100. Strong problem solving.",
            "Term 1 Science Report: Physics 84/100, Biology 92/100. Practice circuit diagrams.",
        ]
    )
    stored = storage.save_stream(io.BytesIO(pdf_bytes), original_filename="Term1_Report.pdf")
    db.create_document(
        document_id=stored.document_id,
        original_name=stored.original_name,
        stored_name=stored.stored_name,
        content_type=stored.content_type,
        file_ext=stored.file_ext,
        file_size_bytes=stored.file_size_bytes,
        sha256_hash=stored.sha256_hash,
        page_count=stored.page_count,
    )
    # Full Milestone 3 using real cached tokenizer (no test double).
    process_document_chunks(
        document_id=stored.document_id,
        db=db,
        storage=storage,
        settings=settings,
    )

    # Full Milestone 4 resolving child texts via stored file (simulates post-restart indexing).
    result = index_document(
        document_id=stored.document_id,
        db=db,
        vector_store=vector_store,
        settings=settings,
        embedder=embedder,
        storage=storage,
    )
    assert result.document.status == "ready"
    assert result.embedding_dimension == 384
    assert result.vector_count == 2
    vector_store.close()

    # Reopen ChromaDB fresh and verify persistence + normalized 384-dim vectors.
    reopened = ChromaVectorStore(settings.chroma_dir, collection_name=settings.chroma_collection_name)
    records = reopened.get_document_vectors(stored.document_id, include_documents=True, include_embeddings=True)
    assert len(records) == 2
    assert len(records[0].embedding) == 384
    norm = math.sqrt(sum(v * v for v in records[0].embedding))
    assert 0.99 <= norm <= 1.01
    assert "Algebra 88/100" in records[0].document
    assert "Biology 92/100" in records[1].document
    reopened.close()


def test_reindexing_removes_stale_vectors_and_isolates_workspaces(tmp_path):
    settings, db, storage, vector_store = _setup_env(tmp_path)
    pdf_bytes = build_text_pdf_bytes(["Page one notes.", "Page two notes."])
    doc_a, chunked_a = _store_and_chunk(db, storage, settings, pdf_bytes, "a.pdf", owner_id="u1", workspace_id="w1")
    doc_b, chunked_b = _store_and_chunk(db, storage, settings, b"Other user private notes.", "b.txt", owner_id="u2", workspace_id="w2")
    embedder = _DeterministicEmbedder()

    index_document(document_id=doc_a.id, db=db, vector_store=vector_store, settings=settings, embedder=embedder, chunked_document=chunked_a)
    index_document(document_id=doc_b.id, db=db, vector_store=vector_store, settings=settings, embedder=embedder, chunked_document=chunked_b)

    # Insert a stale vector belonging to doc_a simulating an earlier chunking layout.
    stale_id = f"{doc_a.id}:p99:child999"
    vector_store.upsert_vectors(
        ids=[stale_id],
        embeddings=embedder.embed_texts(["stale text"]),
        documents=["stale text"],
        metadatas=[
            {
                "document_id": doc_a.id,
                "document_name": "a.pdf",
                "child_chunk_id": stale_id,
                "parent_chunk_id": f"{doc_a.id}:p99:parent99",
                "page_number": 99,
                "child_index": 999,
                "owner_id": "u1",
                "workspace_id": "w1",
                "embedding_model": settings.embedding_model,
            }
        ],
    )
    assert vector_store.count_document_vectors(doc_a.id) == 3

    reindexed = index_document(
        document_id=doc_a.id,
        db=db,
        vector_store=vector_store,
        settings=settings,
        embedder=embedder,
        chunked_document=chunked_a,
    )
    assert reindexed.stale_vectors_removed == 1
    assert reindexed.vector_count == 2
    assert vector_store.count_document_vectors(doc_a.id, owner_id="u1", workspace_id="w1") == 2
    assert vector_store.count_document_vectors(doc_a.id, owner_id="u2", workspace_id="w2") == 0
    assert vector_store.count_document_vectors(doc_b.id, owner_id="u2", workspace_id="w2") == 1
    vector_store.close()
