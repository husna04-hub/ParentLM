"""Tests for persistent ChromaDB vector store service."""

from __future__ import annotations

import uuid

import pytest

from backend.app.services.chroma_service import (
    ChromaStoreError,
    ChromaVectorStore,
    build_vector_id,
    validate_metadata,
)


def _unit_vec(seed: int, dim: int = 8) -> list[float]:
    vec = [0.0] * dim
    vec[seed % dim] = 1.0
    return vec


def _make_meta(
    document_id: str,
    child_id: str,
    *,
    parent_id: str | None = None,
    page_number: int = 1,
    child_index: int = 0,
    owner_id: str = "local",
    workspace_id: str = "default",
    document_name: str = "Report.pdf",
    embedding_model: str = "BAAI/bge-small-en-v1.5",
) -> dict:
    return {
        "document_id": document_id,
        "document_name": document_name,
        "child_chunk_id": child_id,
        "parent_chunk_id": parent_id or f"{document_id}:p{page_number}:parent0",
        "page_number": page_number,
        "child_index": child_index,
        "owner_id": owner_id,
        "workspace_id": workspace_id,
        "embedding_model": embedding_model,
    }


def test_initialize_upsert_retrieve_and_persist_across_reopen(tmp_path):
    chroma_dir = tmp_path / "chroma"
    doc_id = str(uuid.uuid4())
    c0 = f"{doc_id}:p1:child0"
    c1 = f"{doc_id}:p2:child1"

    store1 = ChromaVectorStore(chroma_dir, collection_name="test_parentlm_chunks", distance_metric="cosine")
    store1.initialize()

    inserted = store1.upsert_vectors(
        ids=[build_vector_id(c0), build_vector_id(c1)],
        embeddings=[_unit_vec(0), _unit_vec(1)],
        documents=["Math midterm syllabus", "Science lab instructions"],
        metadatas=[
            _make_meta(doc_id, c0, page_number=1, child_index=0),
            _make_meta(doc_id, c1, page_number=2, child_index=1),
        ],
    )
    assert inserted == 2
    assert store1.collection_count() == 2
    store1.close()

    # Reopen a brand new persistent client against the same folder.
    store2 = ChromaVectorStore(chroma_dir, collection_name="test_parentlm_chunks", distance_metric="cosine")
    store2.initialize()
    records = store2.get_document_vectors(doc_id, include_documents=True, include_embeddings=True)
    assert len(records) == 2
    assert [r.id for r in records] == [c0, c1]
    assert records[0].document == "Math midterm syllabus"
    assert records[1].metadata["page_number"] == 2
    assert records[0].metadata["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert len(records[0].embedding) == 8
    store2.close()


def test_repeated_upsert_is_idempotent_without_duplicates(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma", collection_name="test_idempotent")
    doc_id = str(uuid.uuid4())
    c0 = f"{doc_id}:p1:child0"

    store.upsert_vectors(
        ids=[c0],
        embeddings=[_unit_vec(0)],
        documents=["Version 1"],
        metadatas=[_make_meta(doc_id, c0)],
    )
    store.upsert_vectors(
        ids=[c0],
        embeddings=[_unit_vec(2)],
        documents=["Version 2"],
        metadatas=[_make_meta(doc_id, c0)],
    )

    assert store.collection_count() == 1
    records = store.get_document_vectors(doc_id)
    assert len(records) == 1
    assert records[0].document == "Version 2"
    store.close()


def test_document_deletion_and_owner_workspace_isolation(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma", collection_name="test_scope")
    doc_a = str(uuid.uuid4())
    doc_b = str(uuid.uuid4())
    ca = f"{doc_a}:p1:child0"
    cb = f"{doc_b}:p1:child0"

    store.upsert_vectors(
        ids=[ca, cb],
        embeddings=[_unit_vec(0), _unit_vec(1)],
        documents=["Doc A", "Doc B"],
        metadatas=[
            _make_meta(doc_a, ca, owner_id="parent-a", workspace_id="ws-1"),
            _make_meta(doc_b, cb, owner_id="parent-b", workspace_id="ws-2"),
        ],
    )

    # Wrong owner sees zero vectors and deletes zero vectors.
    assert store.count_document_vectors(doc_a, owner_id="parent-b", workspace_id="ws-1") == 0
    assert store.delete_document_vectors(doc_a, owner_id="parent-b", workspace_id="ws-1") == 0
    assert store.count_document_vectors(doc_a, owner_id="parent-a", workspace_id="ws-1") == 1

    # Matching owner deletes only doc_a, leaving doc_b intact.
    assert store.delete_document_vectors(doc_a, owner_id="parent-a", workspace_id="ws-1") == 1
    assert store.count_document_vectors(doc_a) == 0
    assert store.count_document_vectors(doc_b, owner_id="parent-b", workspace_id="ws-2") == 1
    store.close()


def test_metadata_validation_and_error_cases(tmp_path):
    doc_id = str(uuid.uuid4())
    c0 = f"{doc_id}:p1:child0"

    with pytest.raises(ChromaStoreError) as exc:
        validate_metadata({"document_id": doc_id})
    assert exc.value.code == "invalid_vector_metadata"

    bad_meta = _make_meta(doc_id, c0)
    bad_meta["extra_list"] = ["not", "primitive"]
    with pytest.raises(ChromaStoreError) as exc:
        validate_metadata(bad_meta)
    assert exc.value.code == "invalid_vector_metadata"

    with pytest.raises(ChromaStoreError) as exc:
        ChromaVectorStore(tmp_path / "chroma", distance_metric="l2")
    assert exc.value.code == "invalid_distance_metric"

    store = ChromaVectorStore(tmp_path / "chroma", collection_name="test_errors")
    with pytest.raises(ChromaStoreError) as exc:
        store.upsert_vectors(
            ids=[c0, c0],
            embeddings=[_unit_vec(0), _unit_vec(1)],
            documents=["a", "b"],
            metadatas=[_make_meta(doc_id, c0), _make_meta(doc_id, c0)],
        )
    assert exc.value.code == "duplicate_vector_ids"

    with pytest.raises(ValueError, match="document ID"):
        store.get_document_vectors("not-a-valid-uuid")
    store.close()
