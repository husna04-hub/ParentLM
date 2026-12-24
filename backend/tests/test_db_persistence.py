"""Tests for SQLite persistence, schema relationships, association metadata, and crash recovery."""

from __future__ import annotations

import sqlite3
import uuid

import pytest

from backend.app.db import DocumentDatabase, utc_now_iso, validate_document_id


def _new_doc_kwargs(**overrides) -> dict:
    doc_id = str(uuid.uuid4())
    base = {
        "document_id": doc_id,
        "original_name": "Term1_Report.pdf",
        "stored_name": f"{doc_id}.pdf",
        "content_type": "application/pdf",
        "file_ext": ".pdf",
        "file_size_bytes": 12_345,
        "sha256_hash": "a" * 64,
        "page_count": 3,
    }
    base.update(overrides)
    return base


def test_database_initializes_expected_tables_and_indexes(tmp_path):
    db_path = tmp_path / "parentlm.db"
    db = DocumentDatabase(db_path)
    db.initialize()

    assert db.list_table_names() == {"documents", "parent_chunks", "child_chunks"}

    with sqlite3.connect(str(db_path)) as conn:
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
    assert {
        "idx_documents_status",
        "idx_documents_sha256",
        "idx_documents_owner_workspace",
        "idx_documents_created_at",
        "idx_parent_chunks_doc_page",
        "idx_child_chunks_doc_page",
        "idx_child_chunks_parent",
    }.issubset(indexes)


def test_document_persists_across_database_instances(tmp_path):
    db_path = tmp_path / "parentlm.db"
    db1 = DocumentDatabase(db_path)
    db1.initialize()

    kwargs = _new_doc_kwargs(owner_id="parent-1", workspace_id="term-1")
    created = db1.create_document(**kwargs)
    assert created.status == "pending"
    assert created.stage == "queued"
    assert created.owner_id == "parent-1"
    assert created.workspace_id == "term-1"

    # Re-open fresh repository instance pointing at the same SQLite file.
    db2 = DocumentDatabase(db_path)
    fetched = db2.get_document(created.id, owner_id="parent-1", workspace_id="term-1")
    assert fetched is not None
    assert fetched.original_name == "Term1_Report.pdf"
    assert fetched.stored_name == f"{created.id}.pdf"
    assert fetched.page_count == 3

    # Scoped lookup under a different owner must return None.
    assert db2.get_document(created.id, owner_id="other-user") is None
    assert db2.list_documents(owner_id="other-user") == []


def test_document_status_lifecycle_and_duplicate_hash_lookup(tmp_path):
    db = DocumentDatabase(tmp_path / "parentlm.db")
    db.initialize()

    doc = db.create_document(**_new_doc_kwargs(sha256_hash="f" * 64))
    assert db.find_document_by_hash("f" * 64).id == doc.id
    assert db.find_document_by_hash("f" * 64, owner_id="someone-else") is None

    processing = db.update_document_status(doc.id, status="processing", stage="extracting")
    assert processing.status == "processing"
    assert processing.stage == "extracting"

    now = utc_now_iso()
    ready = db.update_document_status(
        doc.id,
        status="ready",
        stage="completed",
        parent_chunk_count=2,
        child_chunk_count=5,
        embedding_model="BAAI/bge-small-en-v1.5",
        child_chunk_tokens=400,
        child_chunk_overlap_tokens=80,
        parent_chunk_tokens=1000,
        indexed_at=now,
    )
    assert ready.status == "ready"
    assert ready.stage == "completed"
    assert ready.parent_chunk_count == 2
    assert ready.child_chunk_count == 5
    assert ready.embedding_model == "BAAI/bge-small-en-v1.5"
    assert ready.indexed_at == now
    assert db.count_documents(status="ready") == 1


def test_recover_interrupted_documents_marks_pending_and_processing_failed(tmp_path):
    db = DocumentDatabase(tmp_path / "parentlm.db")
    db.initialize()

    pending_doc = db.create_document(**_new_doc_kwargs(sha256_hash="1" * 64, status="pending", stage="queued"))
    proc_doc = db.create_document(**_new_doc_kwargs(sha256_hash="2" * 64, status="processing", stage="embedding"))
    ready_doc = db.create_document(**_new_doc_kwargs(sha256_hash="3" * 64, status="ready", stage="completed"))

    recovered = db.recover_interrupted_documents()
    assert recovered == 2

    assert db.get_document(pending_doc.id).status == "failed"
    assert db.get_document(pending_doc.id).error_code == "interrupted"
    assert db.get_document(proc_doc.id).status == "failed"
    assert db.get_document(proc_doc.id).error_code == "interrupted"
    assert db.get_document(ready_doc.id).status == "ready"


def test_parent_child_foreign_keys_and_cascade_delete(tmp_path):
    db_path = tmp_path / "parentlm.db"
    db = DocumentDatabase(db_path)
    db.initialize()

    doc = db.create_document(**_new_doc_kwargs())
    parent_id = f"{doc.id}:p1:parent0"
    child_id = f"{doc.id}:p1:child0"
    now = utc_now_iso()

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            """
            INSERT INTO parent_chunks (id, document_id, document_name, page_number, parent_index, token_count, char_count, content, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (parent_id, doc.id, doc.original_name, 1, 0, 120, 500, "Parent context text", now),
        )
        conn.execute(
            """
            INSERT INTO child_chunks (id, document_id, parent_chunk_id, document_name, page_number, child_index, token_count, char_start, char_end, char_count, text_preview, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (child_id, doc.id, parent_id, doc.original_name, 1, 0, 60, 0, 200, 200, "Child preview", now),
        )
        # Orphaned parent foreign key must be rejected.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO child_chunks (id, document_id, parent_chunk_id, document_name, page_number, child_index, token_count, char_start, char_end, char_count, text_preview, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("bad-child", doc.id, "nonexistent-parent", doc.original_name, 1, 1, 10, 0, 10, 10, "x", now),
            )
        conn.commit()

    assert len(db.list_parent_chunks(doc.id)) == 1
    assert len(db.list_child_chunks(doc.id)) == 1
    assert db.list_child_chunks(doc.id)[0].parent_chunk_id == parent_id

    # Deleting the document cascades to both parent_chunks and child_chunks.
    assert db.delete_document(doc.id) is True
    assert db.get_document(doc.id) is None
    assert db.list_parent_chunks(doc.id) == []
    assert db.list_child_chunks(doc.id) == []
    assert db.delete_document(doc.id) is False


def test_invalid_document_id_and_scope_rejected(tmp_path):
    db = DocumentDatabase(tmp_path / "parentlm.db")
    db.initialize()

    with pytest.raises(ValueError, match="document ID"):
        validate_document_id("../../etc/passwd")

    with pytest.raises(ValueError, match="document ID"):
        db.get_document("not-a-uuid")

    with pytest.raises(ValueError, match="owner_id"):
        db.create_document(**_new_doc_kwargs(owner_id="bad owner/name"))
