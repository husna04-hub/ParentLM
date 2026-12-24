"""Idempotent embedding generation and persistent ChromaDB indexing pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from ..config import Settings
from ..db import DocumentDatabase, utc_now_iso, validate_document_id
from ..schemas.documents import ChildChunkRecord, DocumentRecord, ParentChunkRecord
from .chroma_service import ChromaStoreError, ChromaVectorStore, build_vector_id
from .chunking_service import (
    ChunkedDocument,
    ChunkingConfig,
    chunk_document_parent_child,
    load_token_counter,
)
from .embedding_service import EmbeddingError, EmbeddingProvider, LocalEmbeddingService
from .pdf_extractor import DocumentExtractionError, extract_document_text
from .storage_service import LocalFileStorage, StorageError

logger = logging.getLogger(__name__)


class IndexingError(Exception):
    """Typed error raised during document embedding or ChromaDB indexing."""

    def __init__(self, message: str, *, code: str = "indexing_error", status_code: int = 500) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class IndexingResult:
    """Structured result returned after verifying document indexing in ChromaDB."""

    document: DocumentRecord
    vector_count: int
    parent_chunk_count: int
    child_chunk_count: int
    embedding_model: str
    embedding_dimension: int
    reindexed: bool
    stale_vectors_removed: int


def _compact_whitespace(text: str) -> str:
    return " ".join(text.split())


def _validate_sqlite_chunk_relationships(
    doc: DocumentRecord,
    parents: Sequence[ParentChunkRecord],
    children: Sequence[ChildChunkRecord],
    *,
    embedding_max_tokens: int,
) -> dict[str, ParentChunkRecord]:
    if not parents or not children:
        raise IndexingError(
            "Document has no persisted parent/child chunks available for indexing.",
            code="missing_chunks",
            status_code=422,
        )

    parent_by_id: dict[str, ParentChunkRecord] = {}
    for parent in parents:
        if parent.id in parent_by_id:
            raise IndexingError(
                f"Duplicate parent chunk ID '{parent.id}' detected in SQLite.",
                code="invalid_chunks",
                status_code=500,
            )
        if parent.document_id != doc.id:
            raise IndexingError(
                f"Parent chunk '{parent.id}' does not belong to document '{doc.id}'.",
                code="invalid_chunks",
                status_code=500,
            )
        parent_by_id[parent.id] = parent

    seen_child_ids: set[str] = set()
    for child in children:
        if child.id in seen_child_ids:
            raise IndexingError(
                f"Duplicate child chunk ID '{child.id}' detected in SQLite.",
                code="invalid_chunks",
                status_code=500,
            )
        seen_child_ids.add(child.id)
        if child.document_id != doc.id:
            raise IndexingError(
                f"Child chunk '{child.id}' does not belong to document '{doc.id}'.",
                code="invalid_chunks",
                status_code=500,
            )
        parent = parent_by_id.get(child.parent_chunk_id)
        if parent is None:
            raise IndexingError(
                f"Child chunk '{child.id}' references missing parent '{child.parent_chunk_id}'.",
                code="invalid_chunks",
                status_code=500,
            )
        if child.page_number != parent.page_number:
            raise IndexingError(
                f"Child chunk '{child.id}' page ({child.page_number}) does not match parent page ({parent.page_number}).",
                code="invalid_chunks",
                status_code=500,
            )
        if child.token_count > embedding_max_tokens:
            raise IndexingError(
                f"Child chunk '{child.id}' exceeds embedding token limit ({child.token_count} > {embedding_max_tokens}).",
                code="embedding_input_too_long",
                status_code=422,
            )

    return parent_by_id


def _resolve_child_texts(
    doc: DocumentRecord,
    children: Sequence[ChildChunkRecord],
    parent_by_id: Mapping[str, ParentChunkRecord],
    *,
    settings: Settings,
    chunked_document: Optional[ChunkedDocument] = None,
    chunk_texts: Optional[Mapping[str, str]] = None,
    storage: Optional[LocalFileStorage] = None,
) -> dict[str, str]:
    """Resolve exact full text for each child chunk without modifying SQLite schema."""
    expected_ids = [c.id for c in children]

    # Priority A: Caller passed exact text map or in-memory ChunkedDocument from Milestone 3.
    if chunk_texts is not None:
        resolved = {}
        for child_id in expected_ids:
            text = chunk_texts.get(child_id)
            if not text or not text.strip():
                raise IndexingError(
                    f"Missing full text for child chunk '{child_id}'.",
                    code="missing_child_content",
                    status_code=422,
                )
            resolved[child_id] = text
        return resolved

    if chunked_document is not None:
        by_id = {c.id: c.content for c in chunked_document.children if c.document_id == doc.id}
        if set(expected_ids).issubset(by_id.keys()):
            resolved = {}
            for child_id in expected_ids:
                text = by_id[child_id]
                if not text or not text.strip():
                    raise IndexingError(
                        f"Child chunk '{child_id}' has empty content.",
                        code="missing_child_content",
                        status_code=422,
                    )
                resolved[child_id] = text
            return resolved
        raise IndexingError(
            "Supplied chunked_document does not match SQLite child chunk IDs.",
            code="chunk_mismatch",
            status_code=422,
        )

    # Priority B: Re-extract and re-chunk deterministically from the securely stored file.
    if storage is not None:
        file_path = storage.resolve_path(doc.stored_name)
        if file_path.is_file():
            chunk_config = ChunkingConfig(
                child_chunk_tokens=doc.child_chunk_tokens or settings.rag_child_chunk_tokens,
                child_chunk_overlap_tokens=(
                    doc.child_chunk_overlap_tokens
                    if doc.child_chunk_overlap_tokens is not None
                    else settings.rag_child_chunk_overlap_tokens
                ),
                parent_chunk_tokens=doc.parent_chunk_tokens or settings.rag_parent_chunk_tokens,
                embedding_max_tokens=settings.rag_embedding_max_tokens,
            )
            try:
                token_counter = load_token_counter(
                    settings.embedding_model,
                    local_files_only=True,
                    fallback_to_simple=False,
                )
            except Exception as exc:
                raise IndexingError(
                    f"Tokenizer for '{settings.embedding_model}' is unavailable locally.",
                    code="tokenizer_unavailable",
                    status_code=503,
                ) from exc

            extracted = extract_document_text(
                file_path,
                document_id=doc.id,
                document_name=doc.original_name,
                file_ext=doc.file_ext,
                max_pdf_pages=settings.max_pdf_pages,
            )
            rechunked = chunk_document_parent_child(
                extracted,
                config=chunk_config,
                token_counter=token_counter,
            )
            by_id = {c.id: c.content for c in rechunked.children}
            if not set(expected_ids).issubset(by_id.keys()):
                raise IndexingError(
                    "Stored file chunks no longer match persisted SQLite child chunk IDs.",
                    code="chunk_mismatch",
                    status_code=409,
                )
            return {cid: by_id[cid] for cid in expected_ids}

    # Priority C: Verified parent-content slice when offsets match text_preview exactly.
    resolved_from_parents: dict[str, str] = {}
    for child in children:
        parent = parent_by_id[child.parent_chunk_id]
        if 0 <= child.char_start < child.char_end <= len(parent.content):
            candidate = parent.content[child.char_start : child.char_end]
            preview_prefix = child.text_preview.rstrip("…").strip()
            if candidate.strip() and (
                not preview_prefix or _compact_whitespace(candidate).startswith(preview_prefix[:40])
            ):
                resolved_from_parents[child.id] = candidate
                continue
        raise IndexingError(
            f"Full text for child chunk '{child.id}' could not be reconstructed safely without stored file.",
            code="missing_child_content",
            status_code=422,
        )
    return resolved_from_parents


def _build_child_metadata(
    doc: DocumentRecord,
    child: ChildChunkRecord,
    *,
    embedding_model: str,
) -> dict[str, str | int | float | bool]:
    return {
        "document_id": doc.id,
        "document_name": doc.original_name,
        "child_chunk_id": child.id,
        "parent_chunk_id": child.parent_chunk_id,
        "page_number": int(child.page_number),
        "child_index": int(child.child_index),
        "owner_id": doc.owner_id,
        "workspace_id": doc.workspace_id,
        "embedding_model": embedding_model,
    }


def _safe_rollback_chroma(
    vector_store: ChromaVectorStore,
    document_id: str,
    *,
    owner_id: str,
    workspace_id: str,
) -> None:
    try:
        vector_store.delete_document_vectors(
            document_id,
            owner_id=owner_id,
            workspace_id=workspace_id,
        )
    except Exception:
        logger.exception(
            "Failed compensating ChromaDB rollback document_id=%s",
            document_id,
        )


def _safe_mark_failed(
    db: DocumentDatabase,
    document_id: str,
    *,
    error_code: str,
    error_message: str,
) -> None:
    try:
        db.update_document_status(
            document_id,
            status="failed",
            stage="failed",
            error_code=error_code,
            error_message=error_message,
        )
    except Exception:
        logger.exception(
            "Failed to record failure status in SQLite document_id=%s code=%s",
            document_id,
            error_code,
        )


def index_document(
    *,
    document_id: str,
    db: DocumentDatabase,
    vector_store: ChromaVectorStore,
    settings: Settings,
    embedder: Optional[EmbeddingProvider] = None,
    storage: Optional[LocalFileStorage] = None,
    chunked_document: Optional[ChunkedDocument] = None,
    chunk_texts: Optional[Mapping[str, str]] = None,
    owner_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> IndexingResult:
    """Embed child chunks and upsert idempotently into persistent ChromaDB with verification.

    Parent chunks stay in SQLite only. Because SQLite and ChromaDB do not share a
    distributed transaction, this pipeline explicitly verifies ChromaDB before updating
    SQLite to ``ready`` and attempts compensating vector rollback if a failure occurs
    during embedding, upsert, verification, or the final SQLite status update.
    """
    doc_id = validate_document_id(document_id)
    doc = db.get_document(doc_id, owner_id=owner_id, workspace_id=workspace_id)
    if doc is None:
        raise IndexingError(
            f"Document '{doc_id}' was not found.",
            code="document_not_found",
            status_code=404,
        )

    batch_size = settings.embedding_batch_size
    embedding_service: EmbeddingProvider = embedder or LocalEmbeddingService(
        settings.embedding_model,
        device="cpu",
        local_files_only=True,
        max_input_tokens=settings.rag_embedding_max_tokens,
    )

    previously_ready = doc.status == "ready"
    try:
        parents = db.list_parent_chunks(doc.id)
        children = db.list_child_chunks(doc.id)
        parent_by_id = _validate_sqlite_chunk_relationships(
            doc,
            parents,
            children,
            embedding_max_tokens=settings.rag_embedding_max_tokens,
        )
        resolved_texts = _resolve_child_texts(
            doc,
            children,
            parent_by_id,
            settings=settings,
            chunked_document=chunked_document,
            chunk_texts=chunk_texts,
            storage=storage,
        )

        # Record embedding stage in SQLite while preserving existing parent/child rows.
        db.update_document_status(
            doc.id,
            status="processing",
            stage="embedding",
            parent_chunk_count=len(parents),
            child_chunk_count=len(children),
        )

        existing_status = vector_store.get_document_indexing_status(
            doc.id,
            owner_id=doc.owner_id,
            workspace_id=doc.workspace_id,
        )
        existing_ids = set(existing_status["vector_ids"])
        reindexed = previously_ready or bool(existing_ids)

        expected_ids: list[str] = []
        embedding_dim: Optional[int] = None

        # Process child chunks strictly in configured batches.
        for start in range(0, len(children), batch_size):
            batch_children = children[start : start + batch_size]
            batch_docs = [resolved_texts[c.id] for c in batch_children]
            batch_vectors = embedding_service.embed_texts(batch_docs, batch_size=batch_size)
            if len(batch_vectors) != len(batch_children):
                raise IndexingError(
                    "Embedding provider returned unexpected vector count for batch.",
                    code="embedding_count_mismatch",
                    status_code=500,
                )
            if embedding_dim is None and batch_vectors:
                embedding_dim = len(batch_vectors[0])

            batch_ids = [build_vector_id(c.id) for c in batch_children]
            batch_metas = [
                _build_child_metadata(doc, c, embedding_model=embedding_service.model_name)
                for c in batch_children
            ]
            vector_store.upsert_vectors(
                ids=batch_ids,
                embeddings=batch_vectors,
                documents=batch_docs,
                metadatas=batch_metas,
            )
            expected_ids.extend(batch_ids)

        # Remove stale vectors from earlier indexing runs whose IDs are no longer present.
        stale_ids = sorted(existing_ids.difference(expected_ids))
        stale_removed = vector_store.delete_vectors_by_ids(stale_ids) if stale_ids else 0

        # Verify persisted ChromaDB state before marking document ready in SQLite.
        verified = vector_store.verify_document_vectors(
            doc.id,
            expected_ids=expected_ids,
            expected_model=embedding_service.model_name,
            owner_id=doc.owner_id,
            workspace_id=doc.workspace_id,
        )
        if not verified:
            raise IndexingError(
                "ChromaDB vector verification failed after upsert.",
                code="chroma_verification_failed",
                status_code=500,
            )
    except (IndexingError, EmbeddingError, ChromaStoreError, DocumentExtractionError, StorageError) as exc:
        _safe_rollback_chroma(
            vector_store,
            doc.id,
            owner_id=doc.owner_id,
            workspace_id=doc.workspace_id,
        )
        _safe_mark_failed(db, doc.id, error_code=exc.code, error_message=exc.message)
        logger.warning("Indexing failed document_id=%s code=%s", doc.id, exc.code)
        raise
    except Exception:
        _safe_rollback_chroma(
            vector_store,
            doc.id,
            owner_id=doc.owner_id,
            workspace_id=doc.workspace_id,
        )
        _safe_mark_failed(
            db,
            doc.id,
            error_code="indexing_error",
            error_message="An unexpected error occurred while indexing this document.",
        )
        logger.exception("Unexpected error while indexing document_id=%s", doc.id)
        raise

    # Explicit SQLite finalization with compensating ChromaDB rollback on failure.
    try:
        updated = db.update_document_status(
            doc.id,
            status="ready",
            stage="completed",
            parent_chunk_count=len(parents),
            child_chunk_count=len(children),
            embedding_model=embedding_service.model_name,
            indexed_at=utc_now_iso(),
            error_code=None,
            error_message=None,
        )
        if updated is None:
            raise IndexingError(
                f"Document '{doc.id}' disappeared before SQLite indexing status update.",
                code="document_not_found",
                status_code=404,
            )
    except Exception as exc:
        logger.exception(
            "SQLite status update failed after ChromaDB upsert document_id=%s; rolling back vectors.",
            doc.id,
        )
        _safe_rollback_chroma(
            vector_store,
            doc.id,
            owner_id=doc.owner_id,
            workspace_id=doc.workspace_id,
        )
        if isinstance(exc, IndexingError):
            raise
        _safe_mark_failed(
            db,
            doc.id,
            error_code="sqlite_status_update_failed",
            error_message="Vectors were rolled back because SQLite status update failed.",
        )
        raise IndexingError(
            "Failed to update document status in SQLite after vector indexing.",
            code="sqlite_status_update_failed",
            status_code=500,
        ) from exc

    logger.info(
        "Indexed document id=%s vectors=%d model=%s dim=%d reindexed=%s stale_removed=%d",
        doc.id,
        len(expected_ids),
        embedding_service.model_name,
        embedding_dim or embedding_service.embedding_dimension,
        reindexed,
        stale_removed,
    )
    return IndexingResult(
        document=updated,
        vector_count=len(expected_ids),
        parent_chunk_count=len(parents),
        child_chunk_count=len(children),
        embedding_model=embedding_service.model_name,
        embedding_dimension=embedding_dim or embedding_service.embedding_dimension,
        reindexed=reindexed,
        stale_vectors_removed=stale_removed,
    )


def reindex_document(
    *,
    document_id: str,
    db: DocumentDatabase,
    vector_store: ChromaVectorStore,
    settings: Settings,
    embedder: Optional[EmbeddingProvider] = None,
    storage: Optional[LocalFileStorage] = None,
    chunked_document: Optional[ChunkedDocument] = None,
    chunk_texts: Optional[Mapping[str, str]] = None,
    owner_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> IndexingResult:
    """Delete all existing ChromaDB vectors for a document and rebuild its index cleanly."""
    doc_id = validate_document_id(document_id)
    doc = db.get_document(doc_id, owner_id=owner_id, workspace_id=workspace_id)
    if doc is None:
        raise IndexingError(
            f"Document '{doc_id}' was not found.",
            code="document_not_found",
            status_code=404,
        )

    vector_store.delete_document_vectors(
        doc.id,
        owner_id=doc.owner_id,
        workspace_id=doc.workspace_id,
    )
    result = index_document(
        document_id=doc.id,
        db=db,
        vector_store=vector_store,
        settings=settings,
        embedder=embedder,
        storage=storage,
        chunked_document=chunked_document,
        chunk_texts=chunk_texts,
        owner_id=doc.owner_id,
        workspace_id=doc.workspace_id,
    )
    return IndexingResult(
        document=result.document,
        vector_count=result.vector_count,
        parent_chunk_count=result.parent_chunk_count,
        child_chunk_count=result.child_chunk_count,
        embedding_model=result.embedding_model,
        embedding_dimension=result.embedding_dimension,
        reindexed=True,
        stale_vectors_removed=result.stale_vectors_removed,
    )


def delete_document_index(
    *,
    document_id: str,
    vector_store: ChromaVectorStore,
    owner_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> int:
    """Delete all ChromaDB vectors belonging to a document."""
    doc_id = validate_document_id(document_id)
    return vector_store.delete_document_vectors(
        doc_id,
        owner_id=owner_id,
        workspace_id=workspace_id,
    )


def recover_interrupted_indexing(
    *,
    db: DocumentDatabase,
    vector_store: ChromaVectorStore,
) -> int:
    """Clean partial ChromaDB vectors for interrupted documents and reset them in SQLite."""
    interrupted = [
        *db.list_documents(status="processing"),
        *db.list_documents(status="pending"),
    ]
    for doc in interrupted:
        try:
            vector_store.delete_document_vectors(
                doc.id,
                owner_id=doc.owner_id,
                workspace_id=doc.workspace_id,
            )
        except Exception:
            logger.exception(
                "Could not remove partial vectors for interrupted document_id=%s",
                doc.id,
            )
    return db.recover_interrupted_documents()


def check_index_consistency(
    *,
    db: DocumentDatabase,
    vector_store: ChromaVectorStore,
    owner_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Report SQLite-ready documents whose ChromaDB vector count disagrees with child_chunk_count."""
    drifts: list[dict[str, Any]] = []
    ready_docs = db.list_documents(
        owner_id=owner_id,
        workspace_id=workspace_id,
        status="ready",
    )
    for doc in ready_docs:
        actual = vector_store.count_document_vectors(
            doc.id,
            owner_id=doc.owner_id,
            workspace_id=doc.workspace_id,
        )
        if actual != doc.child_chunk_count:
            drifts.append(
                {
                    "document_id": doc.id,
                    "expected_vectors": doc.child_chunk_count,
                    "actual_vectors": actual,
                }
            )
    return drifts
