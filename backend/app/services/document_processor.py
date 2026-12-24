"""Milestone 3 extraction and parent-child chunking orchestrator (no embeddings yet)."""

from __future__ import annotations

import logging
from typing import Optional

from ..config import Settings
from ..db import DocumentDatabase
from ..schemas.documents import DocumentRecord
from .chunking_service import (
    ChunkedDocument,
    ChunkingConfig,
    TokenCounter,
    chunk_document_parent_child,
    load_token_counter,
    validate_chunked_document,
)
from .pdf_extractor import DocumentExtractionError, extract_document_text
from .storage_service import LocalFileStorage, StorageError

logger = logging.getLogger(__name__)


def _build_chunking_config(settings: Settings) -> ChunkingConfig:
    return ChunkingConfig(
        child_chunk_tokens=settings.rag_child_chunk_tokens,
        child_chunk_overlap_tokens=settings.rag_child_chunk_overlap_tokens,
        parent_chunk_tokens=settings.rag_parent_chunk_tokens,
        embedding_max_tokens=settings.rag_embedding_max_tokens,
    )


def process_document_chunks(
    *,
    document_id: str,
    db: DocumentDatabase,
    storage: LocalFileStorage,
    settings: Settings,
    token_counter: Optional[TokenCounter] = None,
) -> tuple[DocumentRecord, ChunkedDocument]:
    """Extract page-aware text, build parent-child chunks, and persist atomically to SQLite.

    Uses the exact tokenizer associated with ``settings.embedding_model`` by default
    (no silent word/character approximation fallback). Embeddings and ChromaDB indexing
    are intentionally deferred to Milestone 4. On success, document metadata and chunk
    rows are committed in one SQLite transaction with ``stage='embedding'`` and
    ``status='pending'`` (ready for embedding). On failure, partial chunk rows are
    removed and the document is marked ``status='failed'`` atomically.
    """
    doc = db.get_document(document_id)
    if doc is None:
        raise ValueError(f"Document '{document_id}' was not found.")

    chunk_config = _build_chunking_config(settings)

    try:
        if token_counter is not None:
            counter = token_counter
        else:
            try:
                counter = load_token_counter(
                    settings.embedding_model,
                    local_files_only=True,
                    fallback_to_simple=False,
                )
            except Exception as exc:
                raise DocumentExtractionError(
                    f"Tokenizer for embedding model '{settings.embedding_model}' is unavailable locally.",
                    code="tokenizer_unavailable",
                    status_code=503,
                ) from exc

        db.update_document_status(
            doc.id,
            status="processing",
            stage="extracting",
        )
        file_path = storage.resolve_path(doc.stored_name)
        extracted = extract_document_text(
            file_path,
            document_id=doc.id,
            document_name=doc.original_name,
            file_ext=doc.file_ext,
            max_pdf_pages=settings.max_pdf_pages,
        )

        db.update_document_status(
            doc.id,
            status="processing",
            stage="chunking",
            page_count=extracted.page_count,
        )
        chunked = chunk_document_parent_child(
            extracted,
            config=chunk_config,
            token_counter=counter,
        )
        validate_chunked_document(chunked, chunk_config, counter)

        updated = db.commit_processed_chunks(
            doc.id,
            parent_chunks=chunked.parents,
            child_chunks=chunked.children,
            page_count=extracted.page_count,
            embedding_model=settings.embedding_model,
            child_chunk_tokens=chunk_config.child_chunk_tokens,
            child_chunk_overlap_tokens=chunk_config.child_chunk_overlap_tokens,
            parent_chunk_tokens=chunk_config.parent_chunk_tokens,
            status="pending",
            stage="embedding",
        )
        if updated is None:
            raise ValueError(f"Document '{doc.id}' was deleted during processing.")

        logger.info(
            "Extracted and chunked document id=%s pages=%d parents=%d children=%d",
            doc.id,
            extracted.page_count,
            len(chunked.parents),
            len(chunked.children),
        )
        return updated, chunked

    except (DocumentExtractionError, StorageError) as exc:
        db.fail_document_processing(
            doc.id,
            error_code=exc.code,
            error_message=exc.message,
        )
        logger.warning(
            "Document chunking failed id=%s code=%s",
            doc.id,
            exc.code,
        )
        raise

    except Exception:
        db.fail_document_processing(
            doc.id,
            error_code="chunking_error",
            error_message="An unexpected error occurred while processing this document.",
        )
        logger.exception("Unexpected error while extracting/chunking document id=%s", doc.id)
        raise
