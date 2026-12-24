"""Chat endpoint proxying Gemini requests safely through the backend."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from ..config import Settings, get_settings
from ..schemas.chat import ChatRequest, ChatResponse, ErrorResponse
from ..services.gemini_service import GeminiService, GeminiServiceError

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
) -> ChatResponse | JSONResponse:
    """Handle academic Q&A using uploaded document context via Gemini."""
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

    try:
        reply_text, attempts = await gemini_service.generate_reply(
            message=payload.message,
            history=payload.history,
            documents=payload.documents,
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
    )
