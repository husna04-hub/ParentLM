"""Application configuration loaded safely from environment variables."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

_PLACEHOLDER_KEY_VALUES = {
    "",
    "your_gemini_api_key_here",
    "your-gemini-api-key-here",
    "your_api_key_here",
    "replace_me",
    "changeme",
}

_MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]+$")
_EMBEDDING_MODEL_RE = re.compile(r"^[a-zA-Z0-9._/-]+$")
_COLLECTION_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,61}[a-zA-Z0-9]$")
_DEFAULT_CORS_ORIGINS = [
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "http://127.0.0.1:8000",
    "http://localhost:8000",
]


def _parse_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer.") from exc


def _parse_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number.") from exc


def _parse_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Environment variable {name} must be a boolean (true/false).")


def _parse_data_dir(raw: Optional[str]) -> Path:
    if not raw or not raw.strip():
        return (PROJECT_ROOT / "data").resolve()
    cleaned = raw.strip()
    if "\x00" in cleaned:
        raise ValueError("Environment variable DATA_DIR contains null bytes.")
    candidate = Path(cleaned)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def _parse_origins(raw: Optional[str]) -> list[str]:
    if not raw or not raw.strip():
        return list(_DEFAULT_CORS_ORIGINS)
    origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    return origins or list(_DEFAULT_CORS_ORIGINS)


class Settings(BaseModel):
    """Validated runtime settings for the ParentLM backend."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    app_name: str = "ParentLM API"
    app_version: str = "2.0.0-phase1-m2"

    gemini_api_key: Optional[SecretStr] = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_api_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_system_prompt: Optional[str] = Field(default=None, max_length=10_000)

    gemini_timeout_seconds: float = Field(default=30.0, ge=1.0, le=120.0)
    gemini_max_retries: int = Field(default=3, ge=0, le=5)
    gemini_retry_base_delay: float = Field(default=1.0, ge=0.0, le=10.0)
    gemini_retry_max_delay: float = Field(default=16.0, ge=0.0, le=60.0)

    max_documents: int = Field(default=20, ge=1, le=100)
    max_document_chars: int = Field(default=200_000, ge=100, le=1_000_000)
    max_total_document_chars: int = Field(default=400_000, ge=100, le=2_000_000)
    max_message_chars: int = Field(default=4_000, ge=1, le=20_000)
    max_history_messages: int = Field(default=40, ge=0, le=200)

    # Phase 1 RAG storage, limits, embedding, and parent-child chunking settings
    rag_enabled: bool = True
    data_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "data")
    max_upload_file_bytes: int = Field(default=20 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024)
    max_pdf_pages: int = Field(default=300, ge=1, le=2_000)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    rag_embedding_max_tokens: int = Field(default=512, ge=64, le=8_192)
    rag_child_chunk_tokens: int = Field(default=400, ge=50, le=8_192)
    rag_child_chunk_overlap_tokens: int = Field(default=80, ge=0, le=4_096)
    rag_parent_chunk_tokens: int = Field(default=1_000, ge=100, le=8_192)
    chroma_collection_name: str = "parentlm_chunks"
    rag_top_k: int = Field(default=6, ge=1, le=50)
    rag_candidate_k: int = Field(default=12, ge=1, le=100)
    rag_min_similarity: float = Field(default=0.55, ge=0.0, le=1.0)
    rag_max_context_chars: int = Field(default=12_000, ge=500, le=100_000)

    cors_origins: list[str] = Field(default_factory=lambda: list(_DEFAULT_CORS_ORIGINS))
    log_level: str = "INFO"

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def normalize_api_key(cls, value: Optional[str | SecretStr]) -> Optional[SecretStr]:
        if value is None:
            return None
        raw = value.get_secret_value() if isinstance(value, SecretStr) else str(value)
        cleaned = raw.strip()
        if cleaned.lower() in _PLACEHOLDER_KEY_VALUES:
            return None
        return SecretStr(cleaned)

    @field_validator("gemini_system_prompt", mode="before")
    @classmethod
    def normalize_system_prompt(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = str(value).replace("\x00", "").strip()
        return cleaned or None

    @field_validator("gemini_model")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not _MODEL_NAME_RE.match(cleaned):
            raise ValueError("GEMINI_MODEL contains invalid characters.")
        return cleaned

    @field_validator("gemini_api_base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"https", "http"} or not parsed.netloc:
            raise ValueError("GEMINI_API_BASE_URL must be a valid HTTP(S) URL.")
        if parsed.query or parsed.fragment:
            raise ValueError("GEMINI_API_BASE_URL must not contain query parameters or fragments.")
        return cleaned

    @field_validator("cors_origins")
    @classmethod
    def validate_cors_origins(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for origin in value:
            item = origin.strip().rstrip("/")
            if not item:
                continue
            if item == "*":
                raise ValueError("CORS_ORIGINS must specify explicit origins, not '*'.")
            parsed = urlparse(item)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError(f"Invalid CORS origin: {item}")
            cleaned.append(f"{parsed.scheme}://{parsed.netloc}")
        return cleaned or list(_DEFAULT_CORS_ORIGINS)

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        level = value.strip().upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("LOG_LEVEL must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL.")
        return level

    @field_validator("data_dir", mode="before")
    @classmethod
    def normalize_data_dir(cls, value: str | Path) -> Path:
        if isinstance(value, Path):
            raw = str(value)
        else:
            raw = str(value).strip()
        if not raw or "\x00" in raw:
            raise ValueError("DATA_DIR must be a valid non-empty path.")
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        return candidate.resolve()

    @field_validator("embedding_model")
    @classmethod
    def validate_embedding_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or ".." in cleaned or not _EMBEDDING_MODEL_RE.match(cleaned):
            raise ValueError("EMBEDDING_MODEL contains invalid characters.")
        return cleaned

    @field_validator("chroma_collection_name")
    @classmethod
    def validate_collection_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not _COLLECTION_NAME_RE.match(cleaned):
            raise ValueError("CHROMA_COLLECTION_NAME must be 3-63 chars using letters, digits, '.', '_', or '-'.")
        return cleaned

    @model_validator(mode="after")
    def validate_cross_fields(self) -> "Settings":
        if self.gemini_retry_max_delay < self.gemini_retry_base_delay:
            raise ValueError("GEMINI_RETRY_MAX_DELAY must be >= GEMINI_RETRY_BASE_DELAY.")
        if self.max_total_document_chars < self.max_document_chars:
            raise ValueError("MAX_TOTAL_DOCUMENT_CHARS must be >= MAX_DOCUMENT_CHARS.")
        if self.rag_child_chunk_tokens > self.rag_embedding_max_tokens:
            raise ValueError(
                "CHUNK_SIZE_CHILD_TOKENS must be <= RAG_EMBEDDING_MAX_TOKENS so embedding inputs are never truncated."
            )
        if self.rag_child_chunk_overlap_tokens >= self.rag_child_chunk_tokens:
            raise ValueError("CHUNK_OVERLAP_CHILD_TOKENS must be < CHUNK_SIZE_CHILD_TOKENS.")
        if self.rag_parent_chunk_tokens < self.rag_child_chunk_tokens:
            raise ValueError("CHUNK_SIZE_PARENT_TOKENS must be >= CHUNK_SIZE_CHILD_TOKENS.")
        if self.rag_candidate_k < self.rag_top_k:
            raise ValueError("RAG_CANDIDATE_K must be >= RAG_TOP_K.")
        return self

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "parentlm.db"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def gemini_configured(self) -> bool:
        return self.gemini_api_key is not None and bool(self.gemini_api_key.get_secret_value())

    def get_gemini_api_key(self) -> Optional[str]:
        if self.gemini_api_key is None:
            return None
        return self.gemini_api_key.get_secret_value()


def load_settings_from_env(env_file: Optional[Path] = ENV_FILE) -> Settings:
    """Load settings from optional .env file and current process environment."""
    if env_file is not None and env_file.exists():
        # Never override explicit environment variables set by the host/shell.
        load_dotenv(dotenv_path=env_file, override=False)

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        gemini_api_base_url=os.getenv(
            "GEMINI_API_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta",
        ),
        gemini_system_prompt=os.getenv("GEMINI_SYSTEM_PROMPT"),
        gemini_timeout_seconds=_parse_float("GEMINI_TIMEOUT_SECONDS", 30.0),
        gemini_max_retries=_parse_int("GEMINI_MAX_RETRIES", 3),
        gemini_retry_base_delay=_parse_float("GEMINI_RETRY_BASE_DELAY", 1.0),
        gemini_retry_max_delay=_parse_float("GEMINI_RETRY_MAX_DELAY", 16.0),
        max_documents=_parse_int("MAX_DOCUMENTS", 20),
        max_document_chars=_parse_int("MAX_DOCUMENT_CHARS", 200_000),
        max_total_document_chars=_parse_int("MAX_TOTAL_DOCUMENT_CHARS", 400_000),
        max_message_chars=_parse_int("MAX_MESSAGE_CHARS", 4_000),
        max_history_messages=_parse_int("MAX_HISTORY_MESSAGES", 40),
        rag_enabled=_parse_bool("RAG_ENABLED", True),
        data_dir=_parse_data_dir(os.getenv("DATA_DIR")),
        max_upload_file_bytes=_parse_int("MAX_UPLOAD_FILE_BYTES", 20 * 1024 * 1024),
        max_pdf_pages=_parse_int("MAX_PDF_PAGES", 300),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        embedding_batch_size=_parse_int("EMBEDDING_BATCH_SIZE", 32),
        rag_embedding_max_tokens=_parse_int("RAG_EMBEDDING_MAX_TOKENS", 512),
        rag_child_chunk_tokens=_parse_int("CHUNK_SIZE_CHILD_TOKENS", 400),
        rag_child_chunk_overlap_tokens=_parse_int("CHUNK_OVERLAP_CHILD_TOKENS", 80),
        rag_parent_chunk_tokens=_parse_int("CHUNK_SIZE_PARENT_TOKENS", 1_000),
        chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", "parentlm_chunks"),
        rag_top_k=_parse_int("RAG_TOP_K", 6),
        rag_candidate_k=_parse_int("RAG_CANDIDATE_K", 12),
        rag_min_similarity=_parse_float("RAG_MIN_SIMILARITY", 0.55),
        rag_max_context_chars=_parse_int("RAG_MAX_CONTEXT_CHARS", 12_000),
        cors_origins=_parse_origins(os.getenv("CORS_ORIGINS")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings dependency for FastAPI routes."""
    return load_settings_from_env()
