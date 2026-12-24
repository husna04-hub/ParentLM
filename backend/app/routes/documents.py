"""Document upload, indexing orchestration, status, listing, and deletion endpoints."""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status
from fastapi.responses import JSONResponse

from ..config import Settings, get_settings
from ..db import (
    DEFAULT_OWNER_ID,
    DEFAULT_WORKSPACE_ID,
    DocumentDatabase,
    validate_document_id,
    validate_scope_id,
)
from ..dependencies import (
    get_document_db,
    get_embedder,
    get_file_storage,
    get_token_counter,
    get_vector_store,
)
from ..schemas.chat import ErrorResponse
from ..schemas.documents import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentStatus,
    DocumentSummary,
    DocumentUploadResponse,
)
from ..services.chroma_service import ChromaStoreError, ChromaVectorStore
from ..services.chunking_service import TokenCounter
from ..services.document_processor import process_document_chunks
from ..services.embedding_service import EmbeddingError, EmbeddingProvider
from ..services.indexing_service import (
    IndexingError,
    delete_document_index,
    index_document,
    reindex_document,
)
from ..services.pdf_extractor import DocumentExtractionError
from ..services.storage_service import LocalFileStorage, StorageError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["documents"])


def _error_response(
    status_code: int,
    detail: str,
    code: str,
    retryable: bool = False,
) -> JSONResponse:
    payload = ErrorResponse(detail=detail, code=code, retryable=retryable)
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def _safe_scope_params(owner_id: str, workspace_id: str) -> tuple[str, str]:
    safe_owner = validate_scope_id(owner_id, field_name="owner_id")
    safe_workspace = validate_scope_id(workspace_id, field_name="workspace_id")
    return safe_owner, safe_workspace


def _run_processing_and_indexing(
    *,
    document_id: str,
    db: DocumentDatabase,
    storage: LocalFileStorage,
    vector_store: ChromaVectorStore,
    settings: Settings,
    embedder: Optional[EmbeddingProvider],
    token_counter: Optional[TokenCounter],
    force_reindex: bool = False,
):
    """Execute extract -> chunk -> SQLite -> embed -> ChromaDB -> verify -> ready."""
    _, chunked = process_document_chunks(
        document_id=document_id,
        db=db,
        storage=storage,
        settings=settings,
        token_counter=token_counter,
    )
    if force_reindex:
        return reindex_document(
            document_id=document_id,
            db=db,
            vector_store=vector_store,
            settings=settings,
            embedder=embedder,
            storage=storage,
            chunked_document=chunked,
        )
    return index_document(
        document_id=document_id,
        db=db,
        vector_store=vector_store,
        settings=settings,
        embedder=embedder,
        storage=storage,
        chunked_document=chunked,
    )


def _safe_delete_temp_stored_file(storage: LocalFileStorage, stored_name: str) -> None:
    try:
        storage.delete_file(stored_name)
    except Exception:
        logger.warning("Failed to remove redundant stored file after duplicate/error cleanup.")


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        200: {"model": DocumentUploadResponse},
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def upload_document(
    file: UploadFile = File(...),
    owner_id: str = Form(default=DEFAULT_OWNER_ID),
    workspace_id: str = Form(default=DEFAULT_WORKSPACE_ID),
    settings: Settings = Depends(get_settings),
    db: DocumentDatabase = Depends(get_document_db),
    storage: LocalFileStorage = Depends(get_file_storage),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
    embedder: Optional[EmbeddingProvider] = Depends(get_embedder),
    token_counter: Optional[TokenCounter] = Depends(get_token_counter),
) -> DocumentUploadResponse | JSONResponse:
    """Upload, validate, deduplicate, extract, chunk, embed, index, and verify a document."""
    try:
        safe_owner, safe_workspace = _safe_scope_params(owner_id, workspace_id)
    except ValueError as exc:
        return _error_response(400, str(exc), "invalid_scope")

    filename = file.filename or ""
    try:
        stored = storage.save_stream(file.file, original_filename=filename)
    except StorageError as exc:
        return _error_response(exc.status_code, exc.message, exc.code)
    finally:
        await file.close()

    # Duplicate detection via SHA-256 within the same owner/workspace scope.
    existing = db.find_document_by_hash(
        stored.sha256_hash,
        owner_id=safe_owner,
        workspace_id=safe_workspace,
    )
    if existing is not None:
        _safe_delete_temp_stored_file(storage, stored.stored_name)

        if existing.status == "ready":
            try:
                vector_count = vector_store.count_document_vectors(
                    existing.id,
                    owner_id=safe_owner,
                    workspace_id=safe_workspace,
                )
            except ChromaStoreError:
                vector_count = existing.child_chunk_count
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content=DocumentUploadResponse(
                    document=DocumentSummary.from_record(existing),
                    duplicate=True,
                    vector_count=vector_count,
                    message="This document has already been uploaded and indexed.",
                ).model_dump(),
            )

        if existing.status == "failed":
            # Retry processing & indexing on the existing failed document record.
            try:
                result = _run_processing_and_indexing(
                    document_id=existing.id,
                    db=db,
                    storage=storage,
                    vector_store=vector_store,
                    settings=settings,
                    embedder=embedder,
                    token_counter=token_counter,
                    force_reindex=True,
                )
            except (
                DocumentExtractionError,
                StorageError,
                IndexingError,
                EmbeddingError,
                ChromaStoreError,
            ) as exc:
                return _error_response(
                    exc.status_code,
                    exc.message,
                    exc.code,
                    retryable=exc.status_code in {503, 504},
                )
            except Exception:
                logger.exception("Unexpected error retrying failed document id=%s", existing.id)
                return _error_response(
                    500,
                    "Failed to process and index this document.",
                    "processing_failed",
                )

            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content=DocumentUploadResponse(
                    document=DocumentSummary.from_record(result.document),
                    duplicate=True,
                    vector_count=result.vector_count,
                    message="Previously failed document was re-processed and indexed successfully.",
                ).model_dump(),
            )

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=DocumentUploadResponse(
                document=DocumentSummary.from_record(existing),
                duplicate=True,
                vector_count=0,
                message="This document is already queued or processing.",
            ).model_dump(),
        )

    # Create metadata record before running extraction/chunking/indexing.
    try:
        record = db.create_document(
            document_id=stored.document_id,
            original_name=stored.original_name,
            stored_name=stored.stored_name,
            content_type=stored.content_type,
            file_ext=stored.file_ext,
            file_size_bytes=stored.file_size_bytes,
            sha256_hash=stored.sha256_hash,
            owner_id=safe_owner,
            workspace_id=safe_workspace,
            page_count=stored.page_count,
            status="pending",
            stage="queued",
        )
    except Exception:
        _safe_delete_temp_stored_file(storage, stored.stored_name)
        logger.exception("Failed to create document record in SQLite.")
        return _error_response(
            500,
            "Failed to save document metadata.",
            "db_error",
        )

    try:
        result = _run_processing_and_indexing(
            document_id=record.id,
            db=db,
            storage=storage,
            vector_store=vector_store,
            settings=settings,
            embedder=embedder,
            token_counter=token_counter,
            force_reindex=False,
        )
    except (
        DocumentExtractionError,
        StorageError,
        IndexingError,
        EmbeddingError,
        ChromaStoreError,
    ) as exc:
        return _error_response(
            exc.status_code,
            exc.message,
            exc.code,
            retryable=exc.status_code in {503, 504},
        )
    except Exception:
        logger.exception("Unexpected error processing document id=%s", record.id)
        return _error_response(
            500,
            "An unexpected error occurred while processing this document.",
            "processing_failed",
        )

    return DocumentUploadResponse(
        document=DocumentSummary.from_record(result.document),
        duplicate=False,
        vector_count=result.vector_count,
        message="Document uploaded and indexed successfully.",
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    responses={400: {"model": ErrorResponse}},
)
async def list_documents(
    owner_id: str = Query(default=DEFAULT_OWNER_ID),
    workspace_id: str = Query(default=DEFAULT_WORKSPACE_ID),
    status_filter: Optional[DocumentStatus] = Query(default=None, alias="status"),
    db: DocumentDatabase = Depends(get_document_db),
) -> DocumentListResponse | JSONResponse:
    """List documents scoped strictly to owner_id and workspace_id."""
    try:
        safe_owner, safe_workspace = _safe_scope_params(owner_id, workspace_id)
    except ValueError as exc:
        return _error_response(400, str(exc), "invalid_scope")

    records = db.list_documents(
        owner_id=safe_owner,
        workspace_id=safe_workspace,
        status=status_filter,
    )
    summaries = [DocumentSummary.from_record(record) for record in records]
    return DocumentListResponse(documents=summaries, total=len(summaries))


@router.get(
    "/{document_id}",
    response_model=DocumentSummary,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
    },
)
async def get_document(
    document_id: str,
    owner_id: str = Query(default=DEFAULT_OWNER_ID),
    workspace_id: str = Query(default=DEFAULT_WORKSPACE_ID),
    db: DocumentDatabase = Depends(get_document_db),
) -> DocumentSummary | JSONResponse:
    """Return status and metadata for a single document within scope."""
    try:
        safe_doc_id = validate_document_id(document_id)
        safe_owner, safe_workspace = _safe_scope_params(owner_id, workspace_id)
    except ValueError as exc:
        return _error_response(400, str(exc), "invalid_identifier")

    record = db.get_document(
        safe_doc_id,
        owner_id=safe_owner,
        workspace_id=safe_workspace,
    )
    if record is None:
        return _error_response(404, "Document not found.", "document_not_found")
    return DocumentSummary.from_record(record)


@router.post(
    "/{document_id}/reindex",
    response_model=DocumentUploadResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def reindex_existing_document(
    document_id: str,
    owner_id: str = Query(default=DEFAULT_OWNER_ID),
    workspace_id: str = Query(default=DEFAULT_WORKSPACE_ID),
    settings: Settings = Depends(get_settings),
    db: DocumentDatabase = Depends(get_document_db),
    storage: LocalFileStorage = Depends(get_file_storage),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
    embedder: Optional[EmbeddingProvider] = Depends(get_embedder),
    token_counter: Optional[TokenCounter] = Depends(get_token_counter),
) -> DocumentUploadResponse | JSONResponse:
    """Re-process and cleanly rebuild ChromaDB vectors for an existing document."""
    try:
        safe_doc_id = validate_document_id(document_id)
        safe_owner, safe_workspace = _safe_scope_params(owner_id, workspace_id)
    except ValueError as exc:
        return _error_response(400, str(exc), "invalid_identifier")

    record = db.get_document(
        safe_doc_id,
        owner_id=safe_owner,
        workspace_id=safe_workspace,
    )
    if record is None:
        return _error_response(404, "Document not found.", "document_not_found")

    try:
        result = _run_processing_and_indexing(
            document_id=record.id,
            db=db,
            storage=storage,
            vector_store=vector_store,
            settings=settings,
            embedder=embedder,
            token_counter=token_counter,
            force_reindex=True,
        )
    except (
        DocumentExtractionError,
        StorageError,
        IndexingError,
        EmbeddingError,
        ChromaStoreError,
    ) as exc:
        return _error_response(
            exc.status_code,
            exc.message,
            exc.code,
            retryable=exc.status_code in {503, 504},
        )
    except Exception:
        logger.exception("Unexpected error re-indexing document id=%s", record.id)
        return _error_response(
            500,
            "An unexpected error occurred while re-indexing this document.",
            "processing_failed",
        )

    return DocumentUploadResponse(
        document=DocumentSummary.from_record(result.document),
        duplicate=False,
        vector_count=result.vector_count,
        message="Document re-indexed successfully.",
    )


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def delete_document(
    document_id: str,
    owner_id: str = Query(default=DEFAULT_OWNER_ID),
    workspace_id: str = Query(default=DEFAULT_WORKSPACE_ID),
    db: DocumentDatabase = Depends(get_document_db),
    storage: LocalFileStorage = Depends(get_file_storage),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> DocumentDeleteResponse | JSONResponse:
    """Delete a document and clean up ChromaDB vectors, SQLite chunks, and stored file."""
    try:
        safe_doc_id = validate_document_id(document_id)
        safe_owner, safe_workspace = _safe_scope_params(owner_id, workspace_id)
    except ValueError as exc:
        return _error_response(400, str(exc), "invalid_identifier")

    record = db.get_document(
        safe_doc_id,
        owner_id=safe_owner,
        workspace_id=safe_workspace,
    )
    if record is None:
        return _error_response(404, "Document not found.", "document_not_found")

    try:
        vectors_deleted = delete_document_index(
            document_id=record.id,
            vector_store=vector_store,
            owner_id=safe_owner,
            workspace_id=safe_workspace,
        )
    except ChromaStoreError as exc:
        return _error_response(exc.status_code, exc.message, exc.code)

    deleted = db.delete_document(
        record.id,
        owner_id=safe_owner,
        workspace_id=safe_workspace,
    )
    file_deleted = False
    try:
        file_deleted = storage.delete_file(record.stored_name)
    except StorageError:
        logger.warning("Failed to delete stored file for document id=%s", record.id)

    return DocumentDeleteResponse(
        id=record.id,
        deleted=deleted,
        vectors_deleted=vectors_deleted,
        file_deleted=file_deleted,
    )
