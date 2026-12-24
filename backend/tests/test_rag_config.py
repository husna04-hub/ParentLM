"""Tests for Phase 1 RAG configuration management and Option A parent-child invariants."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.app.config import PROJECT_ROOT, Settings, load_settings_from_env

from .conftest import FAKE_TEST_KEY


def test_rag_defaults_match_approved_option_a():
    settings = Settings()

    assert settings.rag_enabled is True
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.rag_embedding_max_tokens == 512
    assert settings.rag_child_chunk_tokens == 400
    assert settings.rag_child_chunk_overlap_tokens == 80
    assert settings.rag_parent_chunk_tokens == 1_000
    assert settings.rag_top_k == 6
    assert settings.rag_candidate_k >= settings.rag_top_k
    assert settings.max_upload_file_bytes == 20 * 1024 * 1024
    assert settings.max_pdf_pages == 300
    assert settings.data_dir == (PROJECT_ROOT / "data").resolve()
    assert settings.uploads_dir == settings.data_dir / "uploads"
    assert settings.database_path == settings.data_dir / "parentlm.db"
    assert settings.chroma_dir == settings.data_dir / "chroma"


def test_child_chunk_cannot_exceed_embedding_model_max_tokens():
    with pytest.raises(ValidationError, match="CHUNK_SIZE_CHILD_TOKENS"):
        Settings(rag_embedding_max_tokens=512, rag_child_chunk_tokens=600, rag_parent_chunk_tokens=1_000)


def test_child_overlap_must_be_smaller_than_child_chunk():
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP_CHILD_TOKENS"):
        Settings(rag_child_chunk_tokens=400, rag_child_chunk_overlap_tokens=400)


def test_parent_chunk_must_be_at_least_child_chunk():
    with pytest.raises(ValidationError, match="CHUNK_SIZE_PARENT_TOKENS"):
        Settings(rag_child_chunk_tokens=400, rag_parent_chunk_tokens=300)


def test_candidate_k_must_be_at_least_top_k():
    with pytest.raises(ValidationError, match="RAG_CANDIDATE_K"):
        Settings(rag_top_k=8, rag_candidate_k=4)


def test_invalid_embedding_model_and_collection_names_rejected():
    with pytest.raises(ValidationError):
        Settings(embedding_model="../bad-model")

    with pytest.raises(ValidationError):
        Settings(embedding_model="model with spaces")

    with pytest.raises(ValidationError):
        Settings(chroma_collection_name="x")

    with pytest.raises(ValidationError):
        Settings(chroma_collection_name="bad name!")


def test_similarity_bounds_and_invalid_data_dir_rejected():
    with pytest.raises(ValidationError):
        Settings(rag_min_similarity=-0.1)

    with pytest.raises(ValidationError):
        Settings(rag_min_similarity=1.2)

    with pytest.raises(ValidationError):
        Settings(data_dir="bad\x00dir")


def test_env_loading_reads_rag_settings_and_preserves_secret_redaction(tmp_path, monkeypatch):
    custom_data_dir = tmp_path / "rag_data"
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                f"GEMINI_API_KEY={FAKE_TEST_KEY}",
                "RAG_ENABLED=true",
                f"DATA_DIR={custom_data_dir}",
                "MAX_UPLOAD_FILE_BYTES=10485760",
                "MAX_PDF_PAGES=150",
                "EMBEDDING_MODEL=BAAI/bge-small-en-v1.5",
                "CHUNK_SIZE_CHILD_TOKENS=350",
                "CHUNK_OVERLAP_CHILD_TOKENS=70",
                "CHUNK_SIZE_PARENT_TOKENS=900",
                "RAG_TOP_K=5",
                "RAG_CANDIDATE_K=10",
                "RAG_MIN_SIMILARITY=0.6",
            ]
        ),
        encoding="utf-8",
    )
    for var in [
        "GEMINI_API_KEY",
        "RAG_ENABLED",
        "DATA_DIR",
        "MAX_UPLOAD_FILE_BYTES",
        "MAX_PDF_PAGES",
        "EMBEDDING_MODEL",
        "CHUNK_SIZE_CHILD_TOKENS",
        "CHUNK_OVERLAP_CHILD_TOKENS",
        "CHUNK_SIZE_PARENT_TOKENS",
        "RAG_TOP_K",
        "RAG_CANDIDATE_K",
        "RAG_MIN_SIMILARITY",
    ]:
        monkeypatch.delenv(var, raising=False)

    settings = load_settings_from_env(env_file=env_file)
    assert settings.data_dir == custom_data_dir.resolve()
    assert settings.max_upload_file_bytes == 10_485_760
    assert settings.max_pdf_pages == 150
    assert settings.rag_child_chunk_tokens == 350
    assert settings.rag_child_chunk_overlap_tokens == 70
    assert settings.rag_parent_chunk_tokens == 900
    assert settings.rag_top_k == 5
    assert settings.rag_candidate_k == 10
    assert settings.rag_min_similarity == 0.6
    assert FAKE_TEST_KEY not in repr(settings)
    assert FAKE_TEST_KEY not in settings.model_dump_json()


def test_invalid_rag_bool_env_raises_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_ENABLED", "maybe")
    with pytest.raises(ValueError, match="RAG_ENABLED"):
        load_settings_from_env(env_file=tmp_path / "missing.env")
