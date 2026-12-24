"""Integration tests for Milestone 3 extraction + parent-child chunk persistence & recovery."""

from __future__ import annotations

import io
import sqlite3
from dataclasses import replace

import pytest

from backend.app.db import DocumentDatabase
from backend.app.services.chunking_service import SimpleTokenCounter, load_token_counter
from backend.app.services.document_processor import process_document_chunks
from backend.app.services.pdf_extractor import DocumentExtractionError
from backend.app.services.storage_service import LocalFileStorage

from .conftest import make_settings
from .test_pdf_extractor import build_text_pdf_bytes


def _setup_env(tmp_path):
    settings = make_settings(data_dir=tmp_path / "data")
    db = DocumentDatabase(settings.database_path)
    db.initialize()
    storage = LocalFileStorage(
        settings.uploads_dir,
        max_upload_file_bytes=settings.max_upload_file_bytes,
        max_pdf_pages=settings.max_pdf_pages,
    )
    return settings, db, storage


def test_process_multipage_pdf_persists_parent_child_metadata_in_sqlite(tmp_path):
    settings, db, storage = _setup_env(tmp_path)
    pdf_bytes = build_text_pdf_bytes(
        [
            "Mathematics Midterm covers linear equations and quadratic formulas.",
            "",
            "Science Lab Report on photosynthesis is due November 5 with data tables.",
        ]
    )
    stored = storage.save_stream(io.BytesIO(pdf_bytes), original_filename="Academic_Guide.pdf")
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

    updated, chunked = process_document_chunks(
        document_id=stored.document_id,
        db=db,
        storage=storage,
        settings=settings,
        token_counter=SimpleTokenCounter(),
    )

    assert updated.status == "pending"
    assert updated.stage == "embedding"
    assert updated.page_count == 3
    assert updated.parent_chunk_count == len(chunked.parents) == 2
    assert updated.child_chunk_count == len(chunked.children) == 2
    assert updated.embedding_model == settings.embedding_model
    assert updated.child_chunk_tokens == 400
    assert updated.child_chunk_overlap_tokens == 80
    assert updated.parent_chunk_tokens == 1_000
    assert updated.error_code is None

    db_parents = db.list_parent_chunks(stored.document_id)
    db_children = db.list_child_chunks(stored.document_id)
    assert [p.page_number for p in db_parents] == [1, 3]
    assert [c.page_number for c in db_children] == [1, 3]
    assert db_children[0].parent_chunk_id == db_parents[0].id
    assert db_children[1].parent_chunk_id == db_parents[1].id
    assert db.get_parent_chunk(db_parents[0].id).content == db_parents[0].content
    assert db.get_child_chunk(db_children[1].id).document_name == "Academic_Guide.pdf"


def test_reprocessing_replaces_chunks_atomically_without_duplicates(tmp_path):
    settings, db, storage = _setup_env(tmp_path)
    stored = storage.save_stream(
        io.BytesIO(b"History notes: The Industrial Revolution began in Britain."),
        original_filename="history.txt",
    )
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

    process_document_chunks(
        document_id=stored.document_id, db=db, storage=storage, settings=settings, token_counter=SimpleTokenCounter()
    )
    process_document_chunks(
        document_id=stored.document_id, db=db, storage=storage, settings=settings, token_counter=SimpleTokenCounter()
    )

    assert len(db.list_parent_chunks(stored.document_id)) == 1
    assert len(db.list_child_chunks(stored.document_id)) == 1


def test_failed_extraction_marks_document_failed_and_clears_partial_chunks(tmp_path):
    settings, db, storage = _setup_env(tmp_path)
    stored = storage.save_stream(
        io.BytesIO(b"Valid text before corruption"),
        original_filename="will_fail.txt",
    )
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
    process_document_chunks(
        document_id=stored.document_id, db=db, storage=storage, settings=settings, token_counter=SimpleTokenCounter()
    )
    assert len(db.list_child_chunks(stored.document_id)) == 1

    # Remove stored file to simulate failure during re-processing.
    storage.delete_file(stored.stored_name)
    with pytest.raises(DocumentExtractionError) as exc:
        process_document_chunks(
            document_id=stored.document_id, db=db, storage=storage, settings=settings, token_counter=SimpleTokenCounter()
        )
    assert exc.value.code == "file_not_found"

    failed_doc = db.get_document(stored.document_id)
    assert failed_doc.status == "failed"
    assert failed_doc.stage == "failed"
    assert failed_doc.error_code == "file_not_found"
    assert failed_doc.parent_chunk_count == 0
    assert failed_doc.child_chunk_count == 0
    assert db.list_parent_chunks(stored.document_id) == []
    assert db.list_child_chunks(stored.document_id) == []


def test_recover_interrupted_documents_also_clears_partial_chunks(tmp_path):
    settings, db, storage = _setup_env(tmp_path)
    stored = storage.save_stream(
        io.BytesIO(b"Temporary chunked text before crash."),
        original_filename="interrupted.txt",
    )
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
    process_document_chunks(
        document_id=stored.document_id, db=db, storage=storage, settings=settings, token_counter=SimpleTokenCounter()
    )
    # Simulate server crash while processing.
    db.update_document_status(stored.document_id, status="processing", stage="chunking")
    assert len(db.list_child_chunks(stored.document_id)) == 1

    recovered = db.recover_interrupted_documents()
    assert recovered == 1

    recovered_doc = db.get_document(stored.document_id)
    assert recovered_doc.status == "failed"
    assert recovered_doc.error_code == "interrupted"
    assert recovered_doc.parent_chunk_count == 0
    assert recovered_doc.child_chunk_count == 0
    assert db.list_parent_chunks(stored.document_id) == []
    assert db.list_child_chunks(stored.document_id) == []


def test_commit_processed_chunks_rolls_back_on_foreign_key_error(tmp_path):
    settings, db, storage = _setup_env(tmp_path)
    stored = storage.save_stream(
        io.BytesIO(b"Original valid document text."),
        original_filename="rollback.txt",
    )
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
    updated, chunked = process_document_chunks(
        document_id=stored.document_id, db=db, storage=storage, settings=settings, token_counter=SimpleTokenCounter()
    )
    original_parent_id = chunked.parents[0].id
    assert len(db.list_parent_chunks(stored.document_id)) == 1

    # Attempt atomic commit with a valid new parent and an invalid orphan child.
    new_parent = replace(chunked.parents[0], id=f"{stored.document_id}:p1:parent_new")
    bad_child = replace(
        chunked.children[0],
        id=f"{stored.document_id}:p1:child_bad",
        parent_chunk_id="nonexistent-parent-id",
    )
    with pytest.raises(sqlite3.IntegrityError):
        db.commit_processed_chunks(
            stored.document_id,
            parent_chunks=[new_parent],
            child_chunks=[bad_child],
            page_count=1,
            embedding_model=settings.embedding_model,
            child_chunk_tokens=400,
            child_chunk_overlap_tokens=80,
            parent_chunk_tokens=1_000,
        )

    # Transaction must have rolled back completely, leaving previous chunks and status intact.
    parents_after = db.list_parent_chunks(stored.document_id)
    assert len(parents_after) == 1
    assert parents_after[0].id == original_parent_id
    doc_after = db.get_document(stored.document_id)
    assert doc_after.status == updated.status
    assert doc_after.parent_chunk_count == 1
    assert doc_after.child_chunk_count == 1


def test_missing_tokenizer_fails_cleanly_without_word_approximation(tmp_path):
    settings = make_settings(
        data_dir=tmp_path / "data",
        embedding_model="nonexistent-org/nonexistent-embedding-model",
    )
    db = DocumentDatabase(settings.database_path)
    db.initialize()
    storage = LocalFileStorage(settings.uploads_dir)
    stored = storage.save_stream(
        io.BytesIO(b"Sample academic text that must not use approximate tokenization."),
        original_filename="notes.txt",
    )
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

    with pytest.raises(DocumentExtractionError) as exc:
        process_document_chunks(
            document_id=stored.document_id,
            db=db,
            storage=storage,
            settings=settings,
        )
    assert exc.value.code == "tokenizer_unavailable"
    failed_doc = db.get_document(stored.document_id)
    assert failed_doc.status == "failed"
    assert failed_doc.error_code == "tokenizer_unavailable"
    assert db.list_parent_chunks(stored.document_id) == []
    assert db.list_child_chunks(stored.document_id) == []


def test_end_to_end_csv_and_real_tokenizer_pipeline(tmp_path):
    settings, db, storage = _setup_env(tmp_path)
    try:
        load_token_counter(settings.embedding_model, local_files_only=True)
    except Exception:
        pytest.skip("Local BAAI/bge-small-en-v1.5 tokenizer cache not available.")

    csv_bytes = (
        "\ufeffSubject,Score,Topic\n"
        + "\n".join(
            f"Math,8{i % 10},Linear equations and quadratic factorization problem set {i}"
            for i in range(40)
        )
    ).encode("utf-8")
    stored = storage.save_stream(io.BytesIO(csv_bytes), original_filename="scores.csv")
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

    updated, chunked = process_document_chunks(
        document_id=stored.document_id,
        db=db,
        storage=storage,
        settings=settings,
    )
    assert updated.status == "pending"
    assert updated.stage == "embedding"
    assert updated.embedding_model == "BAAI/bge-small-en-v1.5"
    assert chunked.tokenizer_model == "BAAI/bge-small-en-v1.5"
    assert chunked.extraction_metadata["format_parser"] == "csv"
    assert updated.parent_chunk_count == len(db.list_parent_chunks(stored.document_id))
    assert updated.child_chunk_count == len(db.list_child_chunks(stored.document_id))
    assert all(c.token_count <= 512 for c in db.list_child_chunks(stored.document_id))
