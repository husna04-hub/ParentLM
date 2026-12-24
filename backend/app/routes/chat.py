"""Chat endpoint integrating grounded RAG retrieval and Gemini safely."""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from ..config import Settings, get_settings
from ..db import DocumentDatabase, validate_document_id, validate_scope_id
from ..dependencies import get_embedder, get_optional_document_db, get_vector_store
from ..schemas.chat import ChatRequest, ChatResponse, ErrorResponse
from ..schemas.retrieval import BuiltContext, CitationMetadata
from ..services.chroma_service import ChromaStoreError, ChromaVectorStore
from ..services.context_builder import build_rag_context
from ..services.embedding_service import EmbeddingError, EmbeddingProvider
from ..services.gemini_service import GeminiService, GeminiServiceError
from ..services.retrieval_service import RetrievalError, retrieve_relevant_context

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


def get_gemini_service(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> GeminiService:
    """Build or retrieve the Gemini service instance."""
    transport = getattr(request.app.state, "gemini_transport", None)
    sleep_fn = getattr(request.app.state, "gemini_sleep_fn", None)
    return GeminiService(settings, transport=transport, sleep_fn=sleep_fn)


def _error_response(status_code: int, detail: str, code: str, retryable: bool = False) -> JSONResponse:
    payload = ErrorResponse(detail=detail, code=code, retryable=retryable)
    return JSONResponse(status_code=status_code, content=payload.model_dump())


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
async def chat(
    payload: ChatRequest,
    settings: Settings = Depends(get_settings),
    gemini_service: GeminiService = Depends(get_gemini_service),
    db: Optional[DocumentDatabase] = Depends(get_optional_document_db),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
    embedder: Optional[EmbeddingProvider] = Depends(get_embedder),
) -> ChatResponse | JSONResponse:
    """Handle academic Q&A using retrieved RAG context and/or attached document context via Gemini."""
    # Enforce configurable server-side limits (never trust client-side validation alone).
    if len(payload.message) > settings.max_message_chars:
        return _error_response(
            413,
            f"Message exceeds the maximum allowed length of {settings.max_message_chars} characters.",
            "message_too_long",
        )

    if len(payload.history) > settings.max_history_messages:
        return _error_response(
            413,
            f"Conversation history exceeds the maximum of {settings.max_history_messages} messages. Please clear the chat to continue.",
            "history_too_long",
        )

    if len(payload.documents) > settings.max_documents:
        return _error_response(
            413,
            f"Too many documents attached. Maximum allowed is {settings.max_documents}.",
            "too_many_documents",
        )

    total_doc_chars = 0
    for doc in payload.documents:
        doc_len = len(doc.content)
        if doc_len > settings.max_document_chars:
            return _error_response(
                413,
                f"Document '{doc.name}' exceeds the maximum allowed size of {settings.max_document_chars} characters.",
                "document_too_large",
            )
        total_doc_chars += doc_len

    if total_doc_chars > settings.max_total_document_chars:
        return _error_response(
            413,
            f"Combined document content exceeds the maximum allowed size of {settings.max_total_document_chars} characters.",
            "documents_total_too_large",
        )

    # Validate scope and optional document_ids filter.
    try:
        safe_owner = validate_scope_id(payload.owner_id, field_name="owner_id")
        safe_workspace = validate_scope_id(payload.workspace_id, field_name="workspace_id")
        safe_doc_ids: Optional[list[str]] = None
        if payload.document_ids is not None:
            safe_doc_ids = sorted({validate_document_id(doc_id) for doc_id in payload.document_ids})
    except ValueError as exc:
        return _error_response(400, str(exc), "invalid_identifier")

    # Determine whether RAG retrieval should execute for this request.
    built_context: Optional[BuiltContext] = None
    citations: list[CitationMetadata] = []
    rag_used = False
    has_sufficient_evidence: Optional[bool] = None
    rag_searched_no_evidence = False

    should_attempt_rag = settings.rag_enabled and payload.use_rag is not False and db is not None
    if should_attempt_rag and db is not None:
        has_scope_docs = False
        if safe_doc_ids is not None:
            has_scope_docs = len(safe_doc_ids) > 0
        else:
            ready_count = db.count_documents(
                owner_id=safe_owner,
                workspace_id=safe_workspace,
                status="ready",
            )
            has_scope_docs = ready_count > 0

        if has_scope_docs:
            try:
                retrieval_result = retrieve_relevant_context(
                    query=payload.message,
                    db=db,
                    vector_store=vector_store,
                    settings=settings,
                    embedder=embedder,
                    owner_id=safe_owner,
                    workspace_id=safe_workspace,
                    document_ids=safe_doc_ids,
                )
                built_context = build_rag_context(
                    retrieval_result,
                    max_context_chars=settings.rag_max_context_chars,
                )
                rag_used = True
                has_sufficient_evidence = built_context.has_sufficient_evidence
                citations = list(built_context.citations)
                if not built_context.has_sufficient_evidence:
                    rag_searched_no_evidence = True
            except (RetrievalError, EmbeddingError, ChromaStoreError) as exc:
                logger.warning("RAG retrieval failed code=%s status=%d", exc.code, exc.status_code)
                return _error_response(
                    exc.status_code,
                    exc.message,
                    exc.code,
                    retryable=exc.status_code in {503, 504},
                )

    try:
        reply_text, attempts = await gemini_service.generate_reply(
            message=payload.message,
            history=payload.history,
            documents=payload.documents,
            retrieved_context=built_context,
            rag_searched_no_evidence=rag_searched_no_evidence,
        )
    except GeminiServiceError as exc:
        return _error_response(
            exc.status_code,
            exc.message,
            exc.code,
            retryable=exc.retryable,
        )

    return ChatResponse(
        reply=reply_text,
        model=settings.gemini_model,
        attempts=attempts,
        citations=citations,
        rag_used=rag_used,
        has_sufficient_evidence=has_sufficient_evidence,
    )
