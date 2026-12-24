"""FastAPI application entrypoint and factory for ParentLM 2.0."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from .config import PROJECT_ROOT, Settings, get_settings
from .db import DocumentDatabase
from .routes import chat, documents, health
from .schemas.chat import ErrorResponse
from .services.chroma_service import ChromaVectorStore
from .services.chunking_service import TokenCounter
from .services.embedding_service import EmbeddingProvider
from .services.indexing_service import recover_interrupted_indexing
from .services.storage_service import LocalFileStorage

logger = logging.getLogger(__name__)


class _SecretRedactingFilter(logging.Filter):
    """Defense-in-depth logging filter that redacts configured secrets."""

    def __init__(self, secrets: list[str]) -> None:
        super().__init__()
        self._secrets = [secret for secret in secrets if secret and len(secret) >= 6]

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._secrets:
            return True
        message = record.getMessage()
        redacted = message
        for secret in self._secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, "[REDACTED]")
        if redacted != message:
            record.msg = redacted
            record.args = ()
        return True


def _configure_logging(settings: Settings) -> None:
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, settings.log_level, logging.INFO))

    if not root_logger.handlers:
        logging.basicConfig(
            level=getattr(logging, settings.log_level, logging.INFO),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )

    # Remove any prior secret filters attached by create_app to prevent buildup.
    root_logger.filters = [
        f for f in root_logger.filters if not isinstance(f, _SecretRedactingFilter)
    ]
    api_key = settings.get_gemini_api_key()
    if api_key:
        root_logger.addFilter(_SecretRedactingFilter([api_key]))


def create_app(
    settings: Optional[Settings] = None,
    *,
    gemini_transport: Optional[httpx.AsyncBaseTransport] = None,
    gemini_sleep_fn: Optional[Callable[[float], Awaitable[None]]] = None,
    index_path: Optional[Path] = None,
    document_db: Optional[DocumentDatabase] = None,
    file_storage: Optional[LocalFileStorage] = None,
    vector_store: Optional[ChromaVectorStore] = None,
    embedder: Optional[EmbeddingProvider] = None,
    token_counter: Optional[TokenCounter] = None,
) -> FastAPI:
    """Create and configure a ParentLM FastAPI application instance."""
    resolved_settings = settings or get_settings()
    _configure_logging(resolved_settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Recover documents left pending/processing by an unexpected crash without creating new data dirs.
        db = document_db
        store = vector_store
        if db is None and resolved_settings.database_path.exists():
            db = DocumentDatabase(resolved_settings.database_path)
            db.initialize()
        if db is not None and db.db_path.exists():
            if store is None:
                store = ChromaVectorStore(
                    resolved_settings.chroma_dir,
                    collection_name=resolved_settings.chroma_collection_name,
                )
            try:
                recovered = recover_interrupted_indexing(db=db, vector_store=store)
                if recovered > 0:
                    logger.warning("Recovered %d interrupted document(s) on startup.", recovered)
            except Exception:
                logger.exception("Failed to run startup recovery for interrupted documents.")
        yield

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )

    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: resolved_settings

    app.state.gemini_transport = gemini_transport
    app.state.gemini_sleep_fn = gemini_sleep_fn
    app.state.document_db = document_db
    app.state.file_storage = file_storage
    app.state.vector_store = vector_store
    app.state.embedder = embedder
    app.state.token_counter = token_counter

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next: Callable) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        # Return concise validation errors without echoing potentially sensitive input payloads.
        first_error = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first_error.get("loc", []) if part != "body")
        msg = first_error.get("msg", "Invalid request payload.")
        detail = f"{loc}: {msg}" if loc else msg
        payload = ErrorResponse(detail=detail, code="validation_error", retryable=False)
        return JSONResponse(status_code=422, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error on path=%s", request.url.path)
        payload = ErrorResponse(
            detail="An unexpected server error occurred. Please try again.",
            code="internal_error",
            retryable=False,
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(chat.router)

    resolved_index = index_path or (PROJECT_ROOT / "index.html")

    @app.get("/", include_in_schema=False)
    async def serve_frontend() -> Response:
        if resolved_index.is_file():
            return FileResponse(resolved_index, media_type="text/html; charset=utf-8")
        return JSONResponse(
            status_code=404,
            content={"detail": "Frontend index.html was not found.", "code": "not_found"},
        )

    if not resolved_settings.gemini_configured:
        logger.warning(
            "GEMINI_API_KEY is not configured. /api/health will report gemini_configured=false "
            "and /api/chat will return HTTP 503 until configured in .env."
        )

    return app


app = create_app()
