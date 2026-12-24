"""Deterministic academic retrieval evaluation & real BGE + ChromaDB + SQLite integration test."""

from __future__ import annotations

import io
from dataclasses import dataclass

import pytest

from backend.app.db import DocumentDatabase
from backend.app.services.chroma_service import ChromaVectorStore
from backend.app.services.context_builder import build_rag_context
from backend.app.services.document_processor import process_document_chunks
from backend.app.services.embedding_service import EmbeddingError, LocalEmbeddingService
from backend.app.services.indexing_service import index_document
from backend.app.services.retrieval_service import retrieve_relevant_context
from backend.app.services.storage_service import LocalFileStorage

from .conftest import make_settings
from .test_pdf_extractor import build_text_pdf_bytes


@dataclass(frozen=True)
class EvalCase:
    query: str
    expected_doc: str | None
    expected_page: int | None
    category: str


EVAL_CASES: list[EvalCase] = [
    # Mathematics queries
    EvalCase("What was the score in Algebra and Geometry?", "Math_Report.pdf", 1, "math"),
    EvalCase("Which trigonometry topics need more practice?", "Math_Report.pdf", 2, "math"),
    # Science queries
    EvalCase("What does Biology cover about photosynthesis and cellular respiration?", "Science_Syllabus.pdf", 1, "science"),
    EvalCase("Which Newton laws and force topics are in Physics?", "Science_Syllabus.pdf", 2, "science"),
    # Exam schedule queries
    EvalCase("When is the Mathematics midterm exam and what is the room number?", "Exam_Schedule.txt", 1, "schedule"),
    EvalCase("Are scientific calculators allowed in the exam hall?", "Exam_Schedule.txt", 1, "schedule"),
    # Out-of-scope / no-evidence queries
    EvalCase("Who won the FIFA World Cup in 1998?", None, None, "irrelevant"),
    EvalCase("How do I bake a chocolate sourdough cake at home?", None, None, "irrelevant"),
    EvalCase("What time does the school bus arrive at Oak Street stop?", None, None, "irrelevant"),
    EvalCase("What was the launch date of the Mars Perseverance rover?", None, None, "irrelevant"),
]


def _build_corpus_and_index(tmp_path):
    settings = make_settings(
        data_dir=tmp_path / "data",
        rag_min_similarity=0.55,
        rag_top_k=6,
        rag_candidate_k=12,
    )
    embedder = LocalEmbeddingService(settings.embedding_model, device="cpu", local_files_only=True)
    embedder.embedding_dimension  # triggers local cache check

    db = DocumentDatabase(settings.database_path)
    db.initialize()
    storage = LocalFileStorage(settings.uploads_dir)
    store = ChromaVectorStore(settings.chroma_dir, collection_name=settings.chroma_collection_name)
    store.initialize()

    docs = [
        (
            "Math_Report.pdf",
            build_text_pdf_bytes(
                [
                    "Term 1 Mathematics Report\nAlgebra score: 88 out of 100. Geometry score: 91 out of 100.\nTeacher note: Strong accuracy on linear equations.",
                    "Trigonometry Feedback\nNeeds extra practice on trigonometric identities, sine and cosine ratios, and inverse tangent problems before finals.",
                ]
            ),
        ),
        (
            "Science_Syllabus.pdf",
            build_text_pdf_bytes(
                [
                    "Grade 10 Biology Unit\nCovers cell structure, chlorophyll, photosynthesis light reactions, and cellular respiration ATP synthesis.",
                    "Grade 10 Physics Unit\nCovers kinematics, Newton's three laws of motion, friction, momentum conservation, and force diagrams.",
                ]
            ),
        ),
        (
            "Exam_Schedule.txt",
            (
                "Midterm Examination Schedule and Rules\n"
                "Mathematics Midterm: October 18, 2026 from 09:00 AM to 11:00 AM in Room 204.\n"
                "Science Midterm: October 21, 2026 from 09:00 AM to 11:00 AM in Room 108.\n"
                "Calculator Policy: Non-programmable scientific calculators are permitted for Mathematics and Physics exams."
            ).encode("utf-8"),
        ),
    ]

    for name, payload in docs:
        stored = storage.save_stream(io.BytesIO(payload), original_filename=name)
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
        _, chunked = process_document_chunks(
            document_id=stored.document_id,
            db=db,
            storage=storage,
            settings=settings,
        )
        index_document(
            document_id=stored.document_id,
            db=db,
            vector_store=store,
            settings=settings,
            embedder=embedder,
            chunked_document=chunked,
        )

    return settings, db, store, embedder


def test_end_to_end_academic_retrieval_evaluation_with_real_bge_model(tmp_path):
    try:
        settings, db, store, embedder = _build_corpus_and_index(tmp_path)
    except EmbeddingError as exc:
        if exc.code == "embedding_model_unavailable":
            pytest.skip("Local BAAI/bge-small-en-v1.5 model cache not available.")
        raise

    try:
        # Collect raw top similarity score per query (threshold=0.0) to inspect separation & calibration.
        rel_hits = 0
        rel_total = 0
        irrel_rejected = 0
        irrel_total = 0
        rel_scores: list[float] = []
        irrel_scores: list[float] = []

        for case in EVAL_CASES:
            unfiltered = retrieve_relevant_context(
                query=case.query,
                db=db,
                vector_store=store,
                settings=settings,
                embedder=embedder,
                min_similarity=0.0,
            )
            top_sim = unfiltered.parents[0].best_similarity_score if unfiltered.parents else 0.0

            filtered = retrieve_relevant_context(
                query=case.query,
                db=db,
                vector_store=store,
                settings=settings,
                embedder=embedder,
                min_similarity=settings.rag_min_similarity,
            )
            built = build_rag_context(filtered, max_context_chars=settings.rag_max_context_chars)

            if case.expected_doc is not None:
                rel_total += 1
                rel_scores.append(top_sim)
                if built.has_sufficient_evidence:
                    top_cite = built.citations[0]
                    if top_cite.document_name == case.expected_doc and top_cite.page_number == case.expected_page:
                        rel_hits += 1
                    assert built.total_chars <= settings.rag_max_context_chars
                    assert "<<<SOURCE 1 START:" in built.context_text
            else:
                irrel_total += 1
                irrel_scores.append(top_sim)
                if not built.has_sufficient_evidence:
                    irrel_rejected += 1

        # Strong separation: every relevant query must score higher than every irrelevant query.
        assert min(rel_scores) > max(irrel_scores), (
            f"Expected separation: min_rel={min(rel_scores):.3f} vs max_irrel={max(irrel_scores):.3f}"
        )
        assert rel_hits == rel_total
        assert irrel_rejected == irrel_total
    finally:
        store.close()
