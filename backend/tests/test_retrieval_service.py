"""Unit tests for semantic retrieval, relevance filtering, isolation, and parent expansion."""

from __future__ import annotations

import math
import uuid

import pytest

from backend.app.db import DocumentDatabase, utc_now_iso
from backend.app.services.chroma_service import (
    ChromaStoreError,
    ChromaVectorStore,
    cosine_distance_to_similarity,
)
from backend.app.services.embedding_service import EmbeddingError
from backend.app.services.retrieval_service import (
    RetrievalError,
    embed_query,
    retrieve_relevant_context,
)

from .conftest import make_settings


class _KeywordEmbedder:
    """Deterministic 4-axis semantic fake for fast isolated unit tests."""

    model_name = "BAAI/bge-small-en-v1.5"
    embedding_dimension = 4
    max_seq_length = 512

    def __init__(self, *, fail_long: bool = True) -> None:
        self._fail_long = fail_long
        self.calls: list[str] = []

    def embed_texts(self, texts, *, batch_size: int = 32) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            self.calls.append(text)
            if self._fail_long and len(text.split()) > 512:
                raise EmbeddingError("Query exceeds 512 tokens.", code="embedding_input_too_long", status_code=422)
            low = text.lower()
            v = [
                1.0 if any(w in low for w in ("math", "algebra", "equation", "geometry")) else 0.02,
                1.0 if any(w in low for w in ("science", "biology", "cell", "photosynthesis")) else 0.02,
                1.0 if any(w in low for w in ("exam", "schedule", "date", "october")) else 0.02,
                1.0 if any(w in low for w in ("recipe", "cooking", "football", "unrelated")) else 0.02,
            ]
            norm = math.sqrt(sum(x * x for x in v))
            vectors.append([x / norm for x in v])
        return vectors


def _setup_env(tmp_path):
    settings = make_settings(
        data_dir=tmp_path / "data",
        rag_candidate_k=12,
        rag_top_k=6,
        rag_min_similarity=0.55,
    )
    db = DocumentDatabase(settings.database_path)
    db.initialize()
    store = ChromaVectorStore(settings.chroma_dir, collection_name=settings.chroma_collection_name)
    store.initialize()
    return settings, db, store


def _seed_doc_with_chunks(
    db: DocumentDatabase,
    store: ChromaVectorStore,
    embedder: _KeywordEmbedder,
    *,
    name: str,
    status: str = "ready",
    owner_id: str = "local",
    workspace_id: str = "default",
    pages: list[tuple[int, str, list[str]]],
) -> str:
    doc_id = str(uuid.uuid4())
    db.create_document(
        document_id=doc_id,
        original_name=name,
        stored_name=f"{doc_id}.pdf",
        content_type="application/pdf",
        file_ext=".pdf",
        file_size_bytes=1024,
        sha256_hash=uuid.uuid4().hex * 2,
        page_count=len(pages),
        owner_id=owner_id,
        workspace_id=workspace_id,
        status=status,
        stage="completed" if status == "ready" else "failed",
    )

    now = utc_now_iso()
    parent_rows = []
    child_rows = []
    vec_ids = []
    vec_docs = []
    vec_metas = []

    child_idx = 0
    for p_idx, (page_num, parent_text, child_texts) in enumerate(pages):
        parent_id = f"{doc_id}:p{page_num}:parent{p_idx}"

        class _P:
            pass

        p = _P()
        p.id = parent_id
        p.document_name = name
        p.page_number = page_num
        p.parent_index = p_idx
        p.token_count = len(parent_text.split())
        p.char_count = len(parent_text)
        p.content = parent_text
        parent_rows.append(p)

        for c_text in child_texts:
            child_id = f"{doc_id}:p{page_num}:child{child_idx}"

            class _C:
                pass

            c = _C()
            c.id = child_id
            c.parent_chunk_id = parent_id
            c.document_name = name
            c.page_number = page_num
            c.child_index = child_idx
            c.token_count = len(c_text.split())
            c.char_start = 0
            c.char_end = min(len(parent_text), len(c_text))
            c.char_count = len(c_text)
            c.text_preview = c_text[:200]
            child_rows.append(c)

            vec_ids.append(child_id)
            vec_docs.append(c_text)
            vec_metas.append(
                {
                    "document_id": doc_id,
                    "document_name": name,
                    "child_chunk_id": child_id,
                    "parent_chunk_id": parent_id,
                    "page_number": page_num,
                    "child_index": child_idx,
                    "owner_id": owner_id,
                    "workspace_id": workspace_id,
                    "embedding_model": embedder.model_name,
                }
            )
            child_idx += 1

    db.replace_document_chunks(doc_id, parent_rows, child_rows)
    if vec_ids:
        store.upsert_vectors(
            ids=vec_ids,
            embeddings=embedder.embed_texts(vec_docs),
            documents=vec_docs,
            metadatas=vec_metas,
        )
    return doc_id


def test_cosine_distance_conversion_and_validation():
    assert cosine_distance_to_similarity(0.0) == pytest.approx(1.0)
    assert cosine_distance_to_similarity(0.35) == pytest.approx(0.65)
    assert cosine_distance_to_similarity(1.0) == pytest.approx(0.0)
    assert cosine_distance_to_similarity(-1e-7) == pytest.approx(1.0)
    assert cosine_distance_to_similarity(2.0 + 1e-7) == pytest.approx(-1.0)

    with pytest.raises(ChromaStoreError):
        cosine_distance_to_similarity(float("nan"))


def test_query_embedding_validation_and_token_limit(tmp_path):
    settings, _, _ = _setup_env(tmp_path)
    embedder = _KeywordEmbedder()

    vec, model = embed_query("Explain algebra equations", settings=settings, embedder=embedder)
    assert model == "BAAI/bge-small-en-v1.5"
    assert len(vec) == 4
    assert math.sqrt(sum(x * x for x in vec)) == pytest.approx(1.0)

    with pytest.raises(RetrievalError) as exc:
        embed_query("   \t\n  ", settings=settings, embedder=embedder)
    assert exc.value.code == "empty_query"

    with pytest.raises(EmbeddingError) as exc:
        embed_query(" ".join(["word"] * 600), settings=settings, embedder=embedder)
    assert exc.value.code == "embedding_input_too_long"


def test_retrieval_parent_expansion_and_deduplication(tmp_path):
    settings, db, store = _setup_env(tmp_path)
    embedder = _KeywordEmbedder()

    doc_id = _seed_doc_with_chunks(
        db,
        store,
        embedder,
        name="Math_Report.pdf",
        pages=[
            (
                2,
                "Full parent context for Page 2: Algebra score is 88/100 and Geometry score is 91/100.",
                [
                    "Algebra equations chapter score 88/100.",
                    "Geometry and linear equation practice notes.",
                ],
            )
        ],
    )

    result = retrieve_relevant_context(
        query="What about algebra equations?",
        db=db,
        vector_store=store,
        settings=settings,
        embedder=embedder,
        top_k=4,
    )

    assert result.has_sufficient_evidence is True
    assert result.relevant_child_count == 2
    assert result.unique_parent_count == 1
    parent = result.parents[0]
    assert parent.document_id == doc_id
    assert parent.document_name == "Math_Report.pdf"
    assert parent.page_number == 2
    assert parent.supporting_child_count == 2
    assert parent.content.startswith("Full parent context for Page 2:")
    assert parent.citation.child_chunk_ids == parent.supporting_child_ids
    store.close()


def test_low_similarity_empty_and_non_ready_documents_excluded(tmp_path):
    settings, db, store = _setup_env(tmp_path)
    embedder = _KeywordEmbedder()

    # Empty collection returns explicit empty state.
    empty_res = retrieve_relevant_context(
        query="math equations",
        db=db,
        vector_store=store,
        settings=settings,
        embedder=embedder,
    )
    assert empty_res.has_sufficient_evidence is False
    assert empty_res.candidate_count == 0
    assert empty_res.parents == []

    # Ready math doc + failed math doc.
    ready_id = _seed_doc_with_chunks(
        db,
        store,
        embedder,
        name="Ready_Math.pdf",
        status="ready",
        pages=[(1, "Ready algebra notes.", ["Algebra equations notes."])],
    )
    _seed_doc_with_chunks(
        db,
        store,
        embedder,
        name="Failed_Math.pdf",
        status="failed",
        pages=[(1, "Failed algebra notes.", ["Algebra equations failed."])],
    )

    # Relevant query excludes failed document.
    rel_res = retrieve_relevant_context(
        query="algebra equations",
        db=db,
        vector_store=store,
        settings=settings,
        embedder=embedder,
    )
    assert rel_res.skipped_non_ready_count == 1
    assert [p.document_id for p in rel_res.parents] == [ready_id]

    # Irrelevant query gets filtered out below min_similarity=0.55.
    irrel_res = retrieve_relevant_context(
        query="chocolate cake recipe cooking",
        db=db,
        vector_store=store,
        settings=settings,
        embedder=embedder,
    )
    assert irrel_res.has_sufficient_evidence is False
    assert irrel_res.filtered_out_count >= 1
    assert irrel_res.parents == []
    store.close()


def test_document_filter_and_owner_workspace_isolation(tmp_path):
    settings, db, store = _setup_env(tmp_path)
    embedder = _KeywordEmbedder()

    doc_a = _seed_doc_with_chunks(
        db,
        store,
        embedder,
        name="UserA_Math.pdf",
        owner_id="user-a",
        workspace_id="ws-1",
        pages=[(1, "User A private math algebra report.", ["Math algebra score 90."])],
    )
    doc_b = _seed_doc_with_chunks(
        db,
        store,
        embedder,
        name="UserB_Math.pdf",
        owner_id="user-b",
        workspace_id="ws-2",
        pages=[(1, "User B private math algebra report.", ["Math algebra score 50."])],
    )
    doc_a2 = _seed_doc_with_chunks(
        db,
        store,
        embedder,
        name="UserA_Other.pdf",
        owner_id="user-a",
        workspace_id="ws-1",
        pages=[(1, "User A second math document.", ["Geometry math equations."])],
    )

    # User A cannot see User B's document even when requesting doc_b explicitly.
    cross_res = retrieve_relevant_context(
        query="math algebra",
        db=db,
        vector_store=store,
        settings=settings,
        embedder=embedder,
        owner_id="user-a",
        workspace_id="ws-1",
        document_ids=[doc_b],
    )
    assert cross_res.has_sufficient_evidence is False
    assert cross_res.parents == []

    # Document filter restricts strictly to doc_a (excluding doc_a2).
    filtered_res = retrieve_relevant_context(
        query="math algebra",
        db=db,
        vector_store=store,
        settings=settings,
        embedder=embedder,
        owner_id="user-a",
        workspace_id="ws-1",
        document_ids=[doc_a],
    )
    assert [p.document_id for p in filtered_res.parents] == [doc_a]
    assert doc_a2 not in [p.document_id for p in filtered_res.parents]
    store.close()


def test_missing_parent_and_cross_document_parent_mismatch_are_blocked(tmp_path):
    settings, db, store = _setup_env(tmp_path)
    embedder = _KeywordEmbedder()

    doc_1 = _seed_doc_with_chunks(
        db,
        store,
        embedder,
        name="Doc1.pdf",
        pages=[(1, "Doc 1 parent text.", ["Math algebra chunk 1."])],
    )
    doc_2 = _seed_doc_with_chunks(
        db,
        store,
        embedder,
        name="Doc2.pdf",
        pages=[(1, "Doc 2 parent text.", ["Science biology chunk 1."])],
    )

    doc2_parent_id = db.list_parent_chunks(doc_2)[0].id
    # Inject two invalid vectors under doc_1: one missing parent, one pointing to doc_2's parent.
    bad_missing = f"{doc_1}:p1:child_missing"
    bad_cross = f"{doc_1}:p1:child_cross"
    store.upsert_vectors(
        ids=[bad_missing, bad_cross],
        embeddings=embedder.embed_texts(["Math algebra missing.", "Math algebra cross."]),
        documents=["Math algebra missing.", "Math algebra cross."],
        metadatas=[
            {
                "document_id": doc_1,
                "document_name": "Doc1.pdf",
                "child_chunk_id": bad_missing,
                "parent_chunk_id": "nonexistent-parent",
                "page_number": 1,
                "child_index": 5,
                "owner_id": "local",
                "workspace_id": "default",
                "embedding_model": embedder.model_name,
            },
            {
                "document_id": doc_1,
                "document_name": "Doc1.pdf",
                "child_chunk_id": bad_cross,
                "parent_chunk_id": doc2_parent_id,
                "page_number": 1,
                "child_index": 6,
                "owner_id": "local",
                "workspace_id": "default",
                "embedding_model": embedder.model_name,
            },
        ],
    )

    res = retrieve_relevant_context(
        query="math algebra",
        db=db,
        vector_store=store,
        settings=settings,
        embedder=embedder,
    )
    assert res.skipped_invalid_count == 2
    assert [p.document_id for p in res.parents] == [doc_1]
    assert res.parents[0].content == "Doc 1 parent text."
    store.close()


def test_top_k_and_invalid_retrieval_parameters(tmp_path):
    settings, db, store = _setup_env(tmp_path)
    embedder = _KeywordEmbedder()

    _seed_doc_with_chunks(
        db,
        store,
        embedder,
        name="Multi.pdf",
        pages=[
            (1, "Algebra page 1", ["Math algebra 1"]),
            (2, "Algebra page 2", ["Math algebra 2"]),
            (3, "Algebra page 3", ["Math algebra 3"]),
        ],
    )

    res = retrieve_relevant_context(
        query="math algebra",
        db=db,
        vector_store=store,
        settings=settings,
        embedder=embedder,
        top_k=2,
        candidate_k=3,
    )
    assert res.relevant_child_count == 2
    assert res.unique_parent_count == 2

    with pytest.raises(RetrievalError, match="candidate_k"):
        retrieve_relevant_context(
            query="math",
            db=db,
            vector_store=store,
            settings=settings,
            embedder=embedder,
            top_k=5,
            candidate_k=2,
        )

    with pytest.raises(ValueError, match="document ID"):
        retrieve_relevant_context(
            query="math",
            db=db,
            vector_store=store,
            settings=settings,
            embedder=embedder,
            document_ids=["../escape"],
        )
    store.close()
