"""Shared FastAPI dependency providers for RAG storage, database, and vector services."""

from __future__ import annotations

from typing import Optional

from fastapi import Depends, Request

from .config import Settings, get_settings
from .db import DocumentDatabase
from .services.chroma_service import ChromaVectorStore
from .services.chunking_service import TokenCounter
from .services.embedding_service import EmbeddingProvider
from .services.storage_service import LocalFileStorage


def get_document_db(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> DocumentDatabase:
    """Return the app-scoped DocumentDatabase, initializing schema lazily on first use."""
    db: Optional[DocumentDatabase] = getattr(request.app.state, "document_db", None)
    if db is None:
        db = DocumentDatabase(settings.database_path)
        db.initialize()
        request.app.state.document_db = db
    elif not db.db_path.exists():
        db.initialize()
    return db


def get_optional_document_db(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> Optional[DocumentDatabase]:
    """Return DocumentDatabase if already injected or present on disk, without creating files."""
    db: Optional[DocumentDatabase] = getattr(request.app.state, "document_db", None)
    if db is not None:
        return db
    if settings.database_path.exists():
        db = DocumentDatabase(settings.database_path)
        db.initialize()
        request.app.state.document_db = db
        return db
    return None


def get_file_storage(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> LocalFileStorage:
    """Return the app-scoped LocalFileStorage instance."""
    storage: Optional[LocalFileStorage] = getattr(request.app.state, "file_storage", None)
    if storage is None:
        storage = LocalFileStorage(
            settings.uploads_dir,
            max_upload_file_bytes=settings.max_upload_file_bytes,
            max_pdf_pages=settings.max_pdf_pages,
        )
        request.app.state.file_storage = storage
    return storage


def get_vector_store(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> ChromaVectorStore:
    """Return the app-scoped persistent ChromaVectorStore instance."""
    store: Optional[ChromaVectorStore] = getattr(request.app.state, "vector_store", None)
    if store is None:
        store = ChromaVectorStore(
            settings.chroma_dir,
            collection_name=settings.chroma_collection_name,
        )
        request.app.state.vector_store = store
    return store


def get_embedder(request: Request) -> Optional[EmbeddingProvider]:
    """Return an optional injected EmbeddingProvider (defaults to local cached model)."""
    return getattr(request.app.state, "embedder", None)


def get_token_counter(request: Request) -> Optional[TokenCounter]:
    """Return an optional injected TokenCounter (defaults to local HF tokenizer)."""
    return getattr(request.app.state, "token_counter", None)
